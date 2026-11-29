"""EL project state: the marks, the per-cell offsets, and how they persist.

The on-disk format is the standalone tool's `.session_state.json`, unchanged, so
a folder marked with either tool can be reopened by the other. Everything the
app adds on top - debounced autosave, undo/redo, recent sessions - lives around
that file rather than in it.
"""
from __future__ import annotations

import copy
import json
import os
from dataclasses import dataclass, field
from pathlib import Path

from PyQt5.QtCore import QObject, QTimer, pyqtSignal

from annotation_tool.data.el_defects import grid_name
from annotation_tool.data.preferences import prefs
from annotation_tool.data.recent_sessions import load_recent, save_recent
from annotation_tool.data.io import atomic_write_json

STATE_FILENAME = ".session_state.json"
IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".gif", ".tiff")
DEFAULT_GRID = 30


def cell_key(row: int, col: int, part: str = "") -> str:
    """Key of a cell (or a split part of one) in grid_data / cell_splits."""
    return f"{row}_{col}{part}"


@dataclass
class ELProject:
    """Everything one EL marking session knows."""

    input_folder: Path
    output_folder: Path | None = None
    image_files: list[str] = field(default_factory=list)
    grid_rows: int = DEFAULT_GRID
    grid_cols: int = DEFAULT_GRID
    current_index: int = 0

    # image name -> "row_col" -> {status, defect_type, defect_age, row, col}
    grid_data: dict[str, dict[str, dict]] = field(default_factory=dict)
    # image name -> "row_col" -> {x, y}  (offsets in ORIGINAL image pixels)
    cell_offsets: dict[str, dict[str, dict]] = field(default_factory=dict)
    # image name -> "Pass" | "Fail"
    module_status: dict[str, str] = field(default_factory=dict)
    # image name -> "row_col<part>" -> {axis: "x"|"y", at: 0..1 fraction of that part}
    # A cell splits into halves "a" and "b"; halves split again by appending a
    # letter, so parts are "" (whole), "a", "b", "aa", "ab", ...
    cell_splits: dict[str, dict[str, dict]] = field(default_factory=dict)

    @property
    def current_image(self) -> str | None:
        if not self.image_files or self.current_index >= len(self.image_files):
            return None
        return self.image_files[self.current_index]

    @property
    def current_image_path(self) -> Path | None:
        name = self.current_image
        return self.input_folder / name if name else None

    @property
    def state_path(self) -> Path:
        return self.input_folder / STATE_FILENAME

    # ── marks ────────────────────────────────────────────────────────────────

    def marks(self, image: str | None = None) -> dict[str, dict]:
        image = image or self.current_image or ""
        return self.grid_data.get(image, {})

    def set_cell(self, row: int, col: int, defect_type: str, defect_age: str, part: str = "") -> None:
        image = self.current_image
        if not image:
            return
        self.grid_data.setdefault(image, {})[cell_key(row, col, part)] = {
            "status": "Fail",
            "defect_type": defect_type,
            "defect_age": defect_age,
            "row": row,
            "col": col,
            "part": part,
        }

    def clear_cell(self, row: int, col: int, part: str = "") -> None:
        """A cell marked Pass carries no information, so it is removed."""
        image = self.current_image
        if image and image in self.grid_data:
            self.grid_data[image].pop(cell_key(row, col, part), None)

    # ── splits ───────────────────────────────────────────────────────────────

    def split(self, row: int, col: int, part: str, axis: str, at: float) -> None:
        """Cut a (part of a) cell in two at `at` (0..1 along `axis`).

        A mark on the part being cut is carried onto both halves; the part
        itself stops being a unit, so its own mark goes.
        """
        image = self.current_image
        if not image:
            return
        at = min(0.95, max(0.05, at))
        self.cell_splits.setdefault(image, {})[cell_key(row, col, part)] = {"axis": axis, "at": at}
        existing = self.grid_data.get(image, {}).pop(cell_key(row, col, part), None)
        if existing:
            for half in ("a", "b"):
                self.set_cell(row, col, existing["defect_type"], existing.get("defect_age", "New"), part + half)

    def leaves(self, row: int, col: int, image: str | None = None) -> list[str]:
        """Parts of this cell that are units to mark: [""] when never split."""
        image = image or self.current_image or ""
        splits = self.cell_splits.get(image, {})
        out, stack = [], [""]
        while stack:
            part = stack.pop()
            if cell_key(row, col, part) in splits:
                stack += [part + "b", part + "a"]
            else:
                out.append(part)
        return out

    def cell_name(self, row: int, col: int, part: str = "", image: str | None = None) -> str:
        """Export label: A1 for a whole cell; pieces of a split cell are A1-1, A1-2, ... in
        reading order (left to right, top to bottom)."""
        name = grid_name(row, col)
        if not part:
            return name
        leaves = self.leaves(row, col, image)
        index = leaves.index(part) + 1 if part in leaves else part
        return f"{name}-{index}"

    def part_rect(self, row: int, col: int, part: str, size: tuple[int, int], image: str | None = None):
        """(x, y, w, h) of a cell part in original-image pixels, unclamped.

        Offsets stack down the split tree: nudging a whole cell moves every
        piece, nudging one piece moves that piece (and anything it is later
        cut into) alone.
        """
        image = image or self.current_image or ""
        width, height = size
        w, h = width / self.grid_cols, height / self.grid_rows
        off_x, off_y = self.offset(row, col, image)
        x, y = col * w + off_x, row * h + off_y
        splits = self.cell_splits.get(image, {})
        for i, half in enumerate(part):
            split = splits.get(cell_key(row, col, part[:i]))
            if not split:
                break
            off_x, off_y = self.offset(row, col, image, part[: i + 1])
            x, y = x + off_x, y + off_y
            at = float(split["at"])
            if split["axis"] == "x":
                if half == "a":
                    w *= at
                else:
                    x, w = x + w * at, w * (1 - at)
            else:
                if half == "a":
                    h *= at
                else:
                    y, h = y + h * at, h * (1 - at)
        return x, y, w, h

    def clear_image(self) -> None:
        image = self.current_image
        if image:
            self.grid_data[image] = {}

    # ── per-cell offsets ─────────────────────────────────────────────────────

    def offset(self, row: int, col: int, image: str | None = None, part: str = "") -> tuple[float, float]:
        """This cell's (or piece's) own offset; a piece also inherits its ancestors', see part_rect."""
        image = image or self.current_image or ""
        entry = self.cell_offsets.get(image, {}).get(cell_key(row, col, part))
        if not entry:
            return 0.0, 0.0
        return float(entry.get("x", 0.0)), float(entry.get("y", 0.0))

    def nudge(self, cells, dx: float, dy: float) -> None:
        """Shift cells by original-image pixels, so zoom does not change the result."""
        image = self.current_image
        if not image:
            return
        offsets = self.cell_offsets.setdefault(image, {})
        for cell in cells:
            entry = offsets.setdefault(cell_key(*cell), {"x": 0.0, "y": 0.0})
            entry["x"] += dx
            entry["y"] += dy

    def reset_offsets(self, cells) -> None:
        image = self.current_image
        if not image:
            return
        offsets = self.cell_offsets.setdefault(image, {})
        for cell in cells:
            offsets[cell_key(*cell)] = {"x": 0.0, "y": 0.0}

    def cell_bbox(self, row: int, col: int, size: tuple[int, int], image: str | None = None, part: str = ""):
        """Cell (or split part) rectangle in original-image pixels, offsets included and clamped."""
        width, height = size
        x, y, w, h = self.part_rect(row, col, part, size, image)
        x1, y1 = int(x), int(y)
        x2, y2 = int(x1 + w), int(y1 + h)

        clamp = lambda v, hi: max(0, min(v, hi))  # noqa: E731
        return clamp(x1, width), clamp(y1, height), clamp(x2, width), clamp(y2, height)

    # ── stats ────────────────────────────────────────────────────────────────

    def defect_counts(self, image: str | None = None) -> dict[str, int]:
        counts: dict[str, int] = {}
        for cell in self.marks(image).values():
            if cell.get("status") == "Fail":
                counts[cell["defect_type"]] = counts.get(cell["defect_type"], 0) + 1
        return counts

    def failed_cells(self, image: str | None = None) -> int:
        return sum(1 for c in self.marks(image).values() if c.get("status") == "Fail")

    @property
    def total_cells(self) -> int:
        return self.grid_rows * self.grid_cols

    # ── persistence ──────────────────────────────────────────────────────────

    def to_state(self) -> dict:
        return {
            "current_image_index": self.current_index,
            "grid_rows": self.grid_rows,
            "grid_cols": self.grid_cols,
            "grid_data": self.grid_data,
            "individual_cell_offsets": self.cell_offsets,
            "module_status_data": self.module_status,
            "cell_splits": self.cell_splits,
            "output_folder": str(self.output_folder) if self.output_folder else "",
        }

    def apply_state(self, state: dict) -> None:
        self.current_index = int(state.get("current_image_index", 0) or 0)
        self.grid_rows = int(state.get("grid_rows", DEFAULT_GRID) or DEFAULT_GRID)
        self.grid_cols = int(state.get("grid_cols", DEFAULT_GRID) or DEFAULT_GRID)
        self.grid_data = state.get("grid_data", {}) or {}
        self.cell_offsets = state.get("individual_cell_offsets", {}) or {}
        self.module_status = state.get("module_status_data", {}) or {}
        self.cell_splits = state.get("cell_splits", {}) or {}

        output = state.get("output_folder") or ""
        if output and Path(output).is_dir():
            self.output_folder = Path(output)

        # A saved index can outlive the folder it pointed into.
        if self.current_index >= len(self.image_files):
            self.current_index = 0


def scan_images(folder: Path) -> list[str]:
    """Image files in the folder, in a stable order."""
    try:
        names = os.listdir(folder)
    except OSError:
        return []
    return sorted(n for n in names if n.lower().endswith(IMAGE_EXTENSIONS))


def read_state(folder: Path) -> dict | None:
    """Previous session for this folder, or None. Never raises."""
    path = folder / STATE_FILENAME
    try:
        return json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return None


def load_project(input_folder: Path, resume: bool = True) -> ELProject:
    project = ELProject(input_folder=Path(input_folder))
    project.image_files = scan_images(project.input_folder)
    if resume:
        state = read_state(project.input_folder)
        if state:
            project.apply_state(state)
    return project


class ELSessionManager(QObject):
    """Autosave and undo/redo for an EL session.

    Mirrors the thermography SessionManager: a debounced write so a burst of
    marking does not hammer the disk, and an undo stack bounded by the same
    preference. EL has no expensive second save stage - the state file is a few
    hundred KB at worst - so there is only one timer here.
    """

    saved = pyqtSignal()

    def __init__(self, project: ELProject, parent=None):
        super().__init__(parent)
        self.project = project
        self._undo: list[dict] = []
        self._redo: list[dict] = []

        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.timeout.connect(self.save)

    # ── history ──────────────────────────────────────────────────────────────

    def _snapshot(self) -> dict:
        return {
            "grid_data": copy.deepcopy(self.project.grid_data),
            "cell_offsets": copy.deepcopy(self.project.cell_offsets),
            "module_status": copy.deepcopy(self.project.module_status),
            "cell_splits": copy.deepcopy(self.project.cell_splits),
        }

    def _restore(self, snapshot: dict) -> None:
        self.project.grid_data = copy.deepcopy(snapshot["grid_data"])
        self.project.cell_offsets = copy.deepcopy(snapshot["cell_offsets"])
        self.project.module_status = copy.deepcopy(snapshot["module_status"])
        self.project.cell_splits = copy.deepcopy(snapshot.get("cell_splits", {}))

    def checkpoint(self) -> None:
        """Record the state *before* a change, so it can be undone."""
        depth = int(prefs.get("undo_depth") or 500)
        self._undo.append(self._snapshot())
        del self._undo[:-depth]
        self._redo.clear()

    def can_undo(self) -> bool:
        return bool(self._undo)

    def can_redo(self) -> bool:
        return bool(self._redo)

    def undo(self) -> bool:
        if not self._undo:
            return False
        self._redo.append(self._snapshot())
        self._restore(self._undo.pop())
        self.mark_dirty()
        return True

    def redo(self) -> bool:
        if not self._redo:
            return False
        self._undo.append(self._snapshot())
        self._restore(self._redo.pop())
        self.mark_dirty()
        return True

    # ── saving ───────────────────────────────────────────────────────────────

    def mark_dirty(self) -> None:
        self._timer.start(int(prefs.get("save_fast_ms") or 500))

    def save(self) -> None:
        """Write the session state. Best effort: never interrupt marking."""
        self._timer.stop()
        try:
            atomic_write_json(self.project.state_path, self.project.to_state())
        except OSError as exc:
            print(f"EL autosave failed: {exc}")
            return
        self.remember()
        self.saved.emit()

    def remember(self) -> None:
        """Keep this folder in the app's recent list, alongside thermography ones."""
        try:
            save_recent(
                {
                    "type": "el",
                    # save_recent() dedupes on this key, so an EL session needs
                    # one too - its input folder identifies it.
                    "output_geojson": str(self.project.state_path),
                    "input_folder": str(self.project.input_folder),
                    "output_folder": str(self.project.output_folder or ""),
                    "images": len(self.project.image_files),
                    "grid": f"{self.project.grid_rows}x{self.project.grid_cols}",
                }
            )
        except Exception:  # noqa: BLE001 - a recent-list failure must not stop a save
            pass


def recent_el_sessions() -> list[dict]:
    return [entry for entry in load_recent() if entry.get("type") == "el"]
