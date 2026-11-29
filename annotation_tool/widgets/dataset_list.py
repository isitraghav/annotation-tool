"""The training screens' one input: a list of dataset folders.

Folders arrive by drag-and-drop, by Ctrl+V of a newline-separated block of
paths, or through a file dialog. Each one is scanned on a background thread
(``scan_dataset``) and shown with its image/label/class counts, so the operator
sees what they are about to train on before starting a run that takes hours.

A "dataset folder" is a ``training_dataset/`` export (see
``data/training_exporter.py``) or an ``obb_dataset/`` — both hold
``images/train`` + ``labels/train``. Dropping a parent folder works too;
``ai.obb_dataset.resolve_dataset_dir`` looks one level in.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from PyQt5.QtCore import Qt, QThread, pyqtSignal
from PyQt5.QtGui import QColor, QKeySequence
from PyQt5.QtWidgets import (
    QApplication, QFileDialog, QHBoxLayout, QLabel, QListWidget,
    QListWidgetItem, QPushButton, QVBoxLayout, QWidget,
)

from annotation_tool.ai.obb_dataset import (
    IMAGE_SUFFIXES, SPLITS, label_pairs, parse_polygons, resolve_dataset_dir,
)


@dataclass
class DatasetInfo:
    path: str
    resolved: Path | None = None
    n_images: int = 0
    n_labels: int = 0
    n_boxes: int = 0
    classes: dict = field(default_factory=dict)   # class name -> count
    error: str = ""

    @property
    def ok(self) -> bool:
        return not self.error


def _class_names(dataset_dir: Path) -> dict:
    """{index: name} from classes.txt, else from data.yaml/dataset.yaml names."""
    txt = dataset_dir / "classes.txt"
    if txt.is_file():
        names = [ln.strip() for ln in txt.read_text(encoding="utf-8",
                                                    errors="replace").splitlines()
                 if ln.strip()]
        if names:
            return dict(enumerate(names))
    for yml in ("data.yaml", "dataset.yaml"):
        p = dataset_dir / yml
        if not p.is_file():
            continue
        out: dict = {}
        for ln in p.read_text(encoding="utf-8", errors="replace").splitlines():
            ln = ln.strip()
            if ln[:1].isdigit() and ":" in ln:
                idx, _, name = ln.partition(":")
                try:
                    out[int(idx)] = name.strip()
                except ValueError:
                    pass
        if out:
            return out
    return {}


def scan_dataset(path) -> DatasetInfo:
    """Count what a folder holds. Pure filesystem work — safe off the GUI thread."""
    info = DatasetInfo(path=str(path))
    p = Path(path)
    if not p.is_dir():
        info.error = "folder not found"
        return info
    d = resolve_dataset_dir(p)
    if d is None:
        info.error = "not a dataset folder (needs images/train + labels/train)"
        return info
    info.resolved = d

    for split in SPLITS:
        img_dir = d / "images" / split
        if img_dir.is_dir():
            info.n_images += sum(1 for f in img_dir.iterdir()
                                 if f.suffix in IMAGE_SUFFIXES)

    names = _class_names(d)
    for _split, _img, lbl in label_pairs(d):
        try:
            text = lbl.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        polys = parse_polygons(text)
        if not polys:
            continue
        info.n_labels += 1
        info.n_boxes += len(polys)
        for line in text.splitlines():
            head = line.split(" ", 1)[0]
            try:
                idx = int(head)
            except ValueError:
                continue
            name = names.get(idx, f"class {idx}")
            info.classes[name] = info.classes.get(name, 0) + 1

    if info.n_boxes == 0:
        info.error = "no labelled boxes in this folder"
    return info


class _ScanThread(QThread):
    scanned = pyqtSignal(str, object)

    def __init__(self, paths: list[str], parent=None):
        super().__init__(parent)
        self._paths = paths

    def run(self):
        for p in self._paths:
            try:
                info = scan_dataset(p)
            except Exception as e:  # noqa: BLE001
                info = DatasetInfo(path=p, error=str(e))
            self.scanned.emit(p, info)


class _DropList(QListWidget):
    """List that takes dropped folders and Ctrl+V-pasted path blocks."""

    paths_added = pyqtSignal(list)
    delete_requested = pyqtSignal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAcceptDrops(True)
        self.setSelectionMode(QListWidget.ExtendedSelection)
        self.setAlternatingRowColors(True)

    def keyPressEvent(self, event):
        if event.matches(QKeySequence.Paste):
            lines = [ln.strip().strip('"')
                     for ln in QApplication.clipboard().text().splitlines()]
            self.paths_added.emit([ln for ln in lines if ln])
            return
        if event.key() == Qt.Key_Delete:
            self.delete_requested.emit()
            return
        super().keyPressEvent(event)

    def dragEnterEvent(self, event):
        if event.mimeData().hasUrls():
            event.acceptProposedAction()
        else:
            super().dragEnterEvent(event)

    def dragMoveEvent(self, event):
        if event.mimeData().hasUrls():
            event.acceptProposedAction()
        else:
            super().dragMoveEvent(event)

    def dropEvent(self, event):
        if not event.mimeData().hasUrls():
            super().dropEvent(event)
            return
        self.paths_added.emit([u.toLocalFile() for u in event.mimeData().urls()])
        event.acceptProposedAction()


class DatasetListWidget(QWidget):
    """Folder list + live per-folder summary. Emits ``changed`` on every edit."""

    changed = pyqtSignal()

    def __init__(self, hint: str = "", parent=None):
        super().__init__(parent)
        self._infos: dict[str, DatasetInfo] = {}
        self._threads: list[_ScanThread] = []

        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(6)

        if hint:
            lbl = QLabel(hint)
            lbl.setWordWrap(True)
            lbl.setStyleSheet("color:#888; font-size:10px;")
            lay.addWidget(lbl)

        self._list = _DropList()
        self._list.setMinimumHeight(130)
        self._list.paths_added.connect(self.add_paths)
        self._list.delete_requested.connect(self._remove_selected)
        self._list.setToolTip("Drag folders here, paste paths with Ctrl+V, "
                              "or use Add folders… — Delete removes a row.")
        lay.addWidget(self._list, stretch=1)

        row = QHBoxLayout()
        b_add = QPushButton("Add folders…"); b_add.clicked.connect(self._browse)
        b_rem = QPushButton("Remove selected"); b_rem.clicked.connect(self._remove_selected)
        b_clr = QPushButton("Clear"); b_clr.clicked.connect(self.clear)
        row.addWidget(b_add); row.addWidget(b_rem); row.addWidget(b_clr)
        row.addStretch()
        self._summary = QLabel("No datasets yet.")
        self._summary.setStyleSheet("color:#aaaaaa;")
        row.addWidget(self._summary)
        lay.addLayout(row)

    # ── contents ─────────────────────────────────────────────────────────────
    def paths(self) -> list[str]:
        """Folders that scanned clean — what training should actually read."""
        return [p for p in self._all_paths()
                if p in self._infos and self._infos[p].ok]

    def infos(self) -> list[DatasetInfo]:
        return [self._infos[p] for p in self._all_paths() if p in self._infos]

    def has_valid(self) -> bool:
        return bool(self.paths())

    def is_scanning(self) -> bool:
        return any(t.isRunning() for t in self._threads)

    def _all_paths(self) -> list[str]:
        return [self._list.item(i).data(Qt.UserRole) for i in range(self._list.count())]

    def add_paths(self, paths):
        existing = set(self._all_paths())
        fresh = []
        for raw in paths:
            p = str(Path(raw)) if raw else ""
            if p and p not in existing:
                existing.add(p)
                fresh.append(p)
                item = QListWidgetItem(f"⋯  {Path(p).name} — scanning…")
                item.setData(Qt.UserRole, p)
                item.setToolTip(p)
                self._list.addItem(item)
        if not fresh:
            return
        self._start_scan(fresh)
        self.changed.emit()

    def clear(self):
        self._list.clear()
        self._infos.clear()
        self._refresh_summary()
        self.changed.emit()

    def _remove_selected(self):
        for item in self._list.selectedItems():
            self._infos.pop(item.data(Qt.UserRole), None)
            self._list.takeItem(self._list.row(item))
        # A row rejected as a duplicate may be the only copy left now.
        stale = [p for p, i in self._infos.items() if i.error.startswith("same dataset as")]
        for p in stale:
            self._infos.pop(p, None)
        if stale:
            self._start_scan(stale)
        self._refresh_summary()
        self.changed.emit()

    def _browse(self):
        # Qt's native directory dialog is single-select; the list takes drops
        # and pasted blocks for the many-folders case.
        d = QFileDialog.getExistingDirectory(self, "Select dataset folder")
        if d:
            self.add_paths([d])

    # ── scanning ─────────────────────────────────────────────────────────────
    def _start_scan(self, paths: list[str]):
        t = _ScanThread(paths, self)
        t.scanned.connect(self._on_scanned)
        t.finished.connect(lambda: self._threads.remove(t) if t in self._threads else None)
        self._threads.append(t)
        t.start()

    def _on_scanned(self, path: str, info: DatasetInfo):
        # Two rows can point at the same export (a folder and its parent);
        # counting it twice would silently double the dataset.
        if info.ok:
            dup = next((p for p, other in self._infos.items()
                        if p != path and other.ok and other.resolved == info.resolved), None)
            if dup is not None:
                info.error = f"same dataset as {Path(dup).name}"
        self._infos[path] = info
        for i in range(self._list.count()):
            item = self._list.item(i)
            if item.data(Qt.UserRole) != path:
                continue
            if info.ok:
                item.setText(f"✔  {Path(path).name} — {info.n_images:,} images · "
                             f"{info.n_boxes:,} labels")
                item.setForeground(QColor("#8fd18f"))
                breakdown = ", ".join(f"{n}: {c:,}" for n, c in
                                      sorted(info.classes.items(), key=lambda kv: -kv[1]))
                item.setToolTip(f"{info.resolved}\n{breakdown}" if breakdown else str(info.resolved))
            else:
                item.setText(f"✘  {Path(path).name} — {info.error}")
                item.setForeground(QColor("#e06060"))
                item.setToolTip(path)
            break
        self._refresh_summary()
        self.changed.emit()

    def _refresh_summary(self):
        good = [i for i in self.infos() if i.ok]
        if not good:
            pending = self._list.count() - len(self._infos)
            self._summary.setText("Scanning…" if pending > 0 else "No usable datasets yet.")
            return
        images = sum(i.n_images for i in good)
        boxes = sum(i.n_boxes for i in good)
        merged: dict = {}
        for i in good:
            for name, c in i.classes.items():
                merged[name] = merged.get(name, 0) + c
        top = ", ".join(f"{n} {c:,}" for n, c in
                        sorted(merged.items(), key=lambda kv: -kv[1])[:4])
        self._summary.setText(
            f"{len(good)} dataset{'s' if len(good) != 1 else ''} · {images:,} images · "
            f"{boxes:,} labels" + (f" · {top}" if top else ""))

    def stop(self):
        for t in self._threads:
            t.requestInterruption()
            t.wait(2000)
