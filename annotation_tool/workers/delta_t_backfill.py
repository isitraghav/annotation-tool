"""Recalculate ΔT for annotations that were saved without one.

ΔT comes from the DJI Thermal SDK when a fault is marked. If the SDK was not
loaded at the time (DLL missing, VC++ runtime missing) or a photo failed to
decode, the fault was still saved, with ΔT 0 (or None from an AI scan), and
nothing ever went back for it: ProjectionWorker's retry refreshes its cache,
not the saved annotations.

DeltaTBackfill finds every such record and fills it in on a background thread,
one thermal decode per photo, whenever annotations change (which includes
resuming a session). It is built not to loop or fight the operator:

  * a value is written only if the record still has no ΔT and still has the
    polygon the value was computed from. Anything the operator touched in the
    meantime is looked at again on the next pass, never overwritten;
  * an attempt that gives nothing (photo not in the folder, panel off the
    thermal frame, unreadable file) is remembered by record and polygon, and
    not repeated this session unless the polygon changes;
  * with no SDK it does nothing, and says so once.
"""

from __future__ import annotations

import copy
import math
from pathlib import Path

from PyQt5.QtCore import QObject, QThread, QTimer, pyqtSignal

from annotation_tool.data.projection_cache import sdk_available

# Lets a burst of changes (a session load, an AI scan) settle into one pass.
DEBOUNCE_MS = 400

# Workers that outlived stop()'s wait. A QThread destroyed while its thread
# still runs aborts the whole process, so they are kept referenced until done.
_ORPHANS: list[QThread] = []


def delta_t_missing(value) -> bool:
    """True if a stored ΔT means "never measured".

    0 counts as missing: it is what the panel and the session loader store when
    no ΔT was available, and max - min over a real panel's box is never exactly
    0. The panel already treats 0 as unset for the same reason.
    """
    if value is None:
        return True
    try:
        v = float(value)
    except (TypeError, ValueError):
        return True
    return not math.isfinite(v) or v == 0.0


def _coords_key(coords) -> int:
    """Fingerprint of a polygon ([(u, v), ..., None, ...], or JSON lists)."""
    if not coords:
        return 0
    try:
        return hash(tuple(None if p is None else (float(p[0]), float(p[1])) for p in coords))
    except (TypeError, ValueError, IndexError):
        return hash(repr(coords))


def compute_delta_t_for_image(image_path: Path, wanted: dict, project, cache) -> dict[int, float]:
    """ΔT for the records ``wanted`` on one photo, {shp_index: polygon or None}.

    A record's own polygon is used when it has one (the operator may have moved
    it off the projected outline), otherwise the projected outline. One thermal
    decode covers every record on the photo. Returns only real measurements.
    """
    from annotation_tool.data.projection_cache import _compute_delta_t
    from annotation_tool.workers.projection_worker import _intr_wh_for_image

    coords = {idx: c for idx, c in wanted.items() if c}
    unprojected = [idx for idx in wanted if idx not in coords]
    if unprojected and cache is not None:
        try:
            pixel_dict, _ = cache.get_or_compute(image_path)
        except Exception as e:  # noqa: BLE001 - the records with polygons can still go
            print(f"delta_t backfill: projection failed for {image_path.name}: {e}")
            pixel_dict = {}
        for idx in unprojected:
            if pixel_dict.get(idx):
                coords[idx] = pixel_dict[idx]
    if not coords:
        return {}

    out: dict[int, float] = {}
    _compute_delta_t(image_path, coords, out,
                     getattr(project, "drone_model", "M3T"),
                     _intr_wh_for_image(project, image_path))
    return {idx: v for idx, v in out.items() if idx in wanted and not delta_t_missing(v)}


class _Worker(QThread):
    """Works through the photos of one pass, nearest the current photo first."""

    image_done = pyqtSignal(str, object)  # image name, {shp_index: ΔT}

    def __init__(self, jobs: list, project, cache):
        super().__init__()
        self._jobs = jobs  # [(image name, Path, {shp_index: polygon or None})]
        self._project = project
        self._cache = cache
        self._stop = False

    def stop(self) -> None:
        self._stop = True

    def run(self) -> None:
        for name, path, wanted in self._jobs:
            if self._stop:
                return
            try:
                values = compute_delta_t_for_image(path, wanted, self._project, self._cache)
            except Exception as e:  # noqa: BLE001 - one bad photo must not end the pass
                print(f"delta_t backfill failed for {name}: {e}")
                values = {}
            if self._stop:
                return
            self.image_done.emit(name, values)


class DeltaTBackfill(QObject):
    """Keeps every saved annotation's ΔT filled in.

    Call request() whenever annotations may have changed (it is debounced and
    cheap when nothing is missing), and stop() before the screen goes away.
    All state lives on the GUI thread; the worker only computes.
    """

    progress = pyqtSignal(int, int)   # photos done, photos in this pass
    filled = pyqtSignal(str, object)  # image name, {shp_index: ΔT} just written
    pass_done = pyqtSignal(int, int)  # records filled this pass, records still without ΔT

    def __init__(self, project, cache, session, parent=None):
        super().__init__(parent)
        self._project = project
        self._cache = cache
        self._session = session
        self._paths = {p.name: p for p in project.image_paths}
        self._order = {p.name: i for i, p in enumerate(project.image_paths)}
        self._worker: _Worker | None = None
        # This pass: {image name: {shp_index: polygon key}}.
        self._attempts: dict[str, dict[int, int]] = {}
        # (shp_index, image name, polygon key) that gave no value this session.
        self._gave_up: set[tuple[int, str, int]] = set()
        self._rerun = False
        self._stopped = False
        self._sdk: bool | None = None
        self._done = self._total = self._filled = 0

        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(DEBOUNCE_MS)
        self._timer.timeout.connect(self._start)

    # ── Public ────────────────────────────────────────────────────────────────

    @property
    def running(self) -> bool:
        return self._worker is not None

    def request(self) -> None:
        if not self._stopped:
            self._timer.start()

    def stop(self, timeout_ms: int = 10_000) -> None:
        self._stopped = True
        self._timer.stop()
        w, self._worker = self._worker, None
        if w is None:
            return
        w.stop()
        for sig in (w.image_done, w.finished):
            try:
                sig.disconnect()
            except (TypeError, RuntimeError):
                pass
        if not w.wait(timeout_ms):
            _ORPHANS.append(w)

    # ── Internal ──────────────────────────────────────────────────────────────

    def _start(self) -> None:
        if self._stopped:
            return
        if self._worker is not None:
            self._rerun = True  # picked up when the current pass ends
            return
        if getattr(self._project, "image_type", "thermal") != "thermal":
            return
        if self._sdk is None:
            self._sdk = sdk_available()
            if not self._sdk:
                print("delta_t backfill: DJI Thermal SDK not loaded, "
                      "missing delta_t can't be recalculated")
        if not self._sdk:
            return

        jobs = self._collect()
        if not jobs:
            return
        self._done, self._total, self._filled = 0, len(jobs), 0
        w = self._worker = _Worker(jobs, self._project, self._cache)
        w.image_done.connect(self._on_image_done)
        w.finished.connect(self._on_finished)
        w.start(QThread.LowPriority)
        self.progress.emit(0, self._total)

    def _collect(self) -> list:
        """Photos with records missing ΔT, current photo first, then outwards."""
        by_image: dict[str, dict[int, list | None]] = {}
        self._attempts = {}
        for idx, rec in list(self._project.annotations.items()):
            name = rec.image_name
            if not name or not delta_t_missing(rec.delta_t):
                continue
            ck = _coords_key(rec.pixel_coords)
            if (idx, name, ck) in self._gave_up:
                continue
            if name not in self._paths:
                self._gave_up.add((idx, name, ck))  # photo is not in this folder
                continue
            by_image.setdefault(name, {})[idx] = (
                copy.deepcopy(rec.pixel_coords) if rec.pixel_coords else None)
            self._attempts.setdefault(name, {})[idx] = ck
        cur = self._project.current_image_idx
        names = sorted(by_image, key=lambda n: abs(self._order[n] - cur))
        return [(n, self._paths[n], by_image[n]) for n in names]

    def _still_wanted(self, idx: int, name: str, ck: int) -> bool:
        rec = self._project.annotations.get(idx)
        return (rec is not None and rec.image_name == name
                and delta_t_missing(rec.delta_t)
                and _coords_key(rec.pixel_coords) == ck)

    def _on_image_done(self, name: str, values: dict) -> None:
        if self._stopped:
            return
        self._done += 1
        tried = self._attempts.pop(name, {})
        for idx, ck in tried.items():
            if idx not in values:
                self._gave_up.add((idx, name, ck))
        apply = {idx: v for idx, v in values.items()
                 if idx in tried and self._still_wanted(idx, name, tried[idx])}
        if apply:
            self._session.backfill_delta_t(apply)
            self._filled += len(apply)
            self.filled.emit(name, apply)
        self.progress.emit(self._done, self._total)

    def _on_finished(self) -> None:
        w, self._worker = self._worker, None
        if w is not None:
            w.wait()  # finished is emitted just before the thread actually ends
        if self._stopped:
            return
        if self._filled:
            self._session.mark_dirty()  # one save for the whole pass
        left = sum(1 for r in self._project.annotations.values()
                   if r.image_name and delta_t_missing(r.delta_t))
        self.pass_done.emit(self._filled, left)
        if self._rerun:
            self._rerun = False
            self._start()
