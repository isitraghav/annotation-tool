"""SessionManager: undo/redo stack, auto-save, resume."""

from __future__ import annotations

import contextlib
import itertools
import json
import threading
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from PyQt5.QtCore import QObject, QTimer, pyqtSignal

from annotation_tool.data.io import SaveError, atomic_write_json
from annotation_tool.data.project import AnnotationRecord, ProjectState
from annotation_tool.data.geojson_writer import GeoJSONWriter
from annotation_tool.data.image_exporter import export_annotated_images
from annotation_tool.data.training_exporter import TrainingExporter, UnmappedAnomalyError
from annotation_tool.data.csv_exporter import export_csv
from annotation_tool.data.preferences import prefs as _prefs
from annotation_tool.data.anomaly_types import NORMAL_FOLDER


# How long to wait before retrying a save that failed (disk full, file locked
# by OneDrive or a virus scanner). Long enough not to spin, short enough that a
# transient lock clears itself without the operator doing anything.
_RETRY_MS = 5000


@dataclass
class HistoryEntry:
    shp_index: int
    before: Optional[AnnotationRecord]
    after: Optional[AnnotationRecord]
    # Entries sharing a group id are one user action (an AI scan, a merge, a
    # defect key on a multi-selection) and undo/redo together.
    group: Optional[int] = None


class SessionManager(QObject):
    changed = pyqtSignal()        # emitted after any undo/redo/push
    saved = pyqtSignal(str)       # emitted with status message after save
    # True while edits are on disk, False while a save is outstanding. The
    # screen keeps a banner up on False - a transient status line is not
    # enough warning that a day's work is unwritten.
    save_state = pyqtSignal(bool, str)

    def __init__(self, project: ProjectState, cache, parent=None):
        super().__init__(parent)
        self._project = project
        self._cache = cache
        self._undo_stack: list[HistoryEntry] = []
        self._redo_stack: list[HistoryEntry] = []
        self._dirty = False
        self._group_ids = itertools.count(1)
        self._open_group: Optional[int] = None

        # Fast save: JSON + CSV only
        self._fast_save_timer = QTimer(self)
        self._fast_save_timer.setSingleShot(True)
        self._fast_save_timer.setInterval(_prefs.get("save_fast_ms"))
        self._fast_save_timer.timeout.connect(self._fast_save)

        # Slow save: image export + training
        self._slow_save_timer = QTimer(self)
        self._slow_save_timer.setSingleShot(True)
        self._slow_save_timer.setInterval(_prefs.get("save_slow_ms"))
        self._slow_save_timer.timeout.connect(self._slow_save)

        _prefs.changed.connect(self._on_prefs_changed)

        # Track which annotations changed since last image export
        self._image_dirty_indices: set[int] = set()
        # One slow save at a time; see _slow_save.
        self._slow_thread: threading.Thread | None = None

        training_dir = project.output_geojson.parent / "training_dataset"
        self._training_exporter = TrainingExporter(training_dir)
        self._image_paths_by_name: dict[str, Path] = {
            p.name: p for p in project.image_paths
        }
        self._feedback_log_path = training_dir / "feedback_log.jsonl"

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def push(self, entry: HistoryEntry, record_feedback: bool = True):
        """Record a new annotation action and clear redo stack.

        record_feedback=False for structural moves (e.g. merging polygons)
        where a prior AI annotation disappears for reasons unrelated to it
        being wrong, so this shouldn't count as a correction.
        """
        if record_feedback:
            self._maybe_record_feedback(entry)
        if entry.group is None:
            entry.group = self._open_group

        # Apply the 'after' state to project annotations
        if entry.after is None:
            self._project.annotations.pop(entry.shp_index, None)
        else:
            self._project.annotations[entry.shp_index] = entry.after

        self._undo_stack.append(entry)
        self._redo_stack.clear()
        self._trim_undo()
        self._image_dirty_indices.add(entry.shp_index)
        self.mark_dirty()
        self.changed.emit()

    @contextlib.contextmanager
    def group(self):
        """Every push inside the block is one undo step. Nested blocks join the outer one."""
        if self._open_group is not None:
            yield self._open_group
            return
        self._open_group = next(self._group_ids)
        try:
            yield self._open_group
        finally:
            self._open_group = None

    def _trim_undo(self):
        # Depth counts user actions (groups), and a group is never cut in half.
        depth = _prefs.get("undo_depth")
        while self._undo_stack and self._steps(self._undo_stack) > depth:
            first = self._undo_stack[0].group
            self._undo_stack.pop(0)
            while first is not None and self._undo_stack and self._undo_stack[0].group == first:
                self._undo_stack.pop(0)

    @staticmethod
    def _steps(stack: list[HistoryEntry]) -> int:
        n, prev = 0, object()
        for e in stack:
            if e.group is None or e.group != prev:
                n += 1
            prev = e.group
        return n

    def _apply(self, entry: HistoryEntry, rec: Optional[AnnotationRecord]):
        if rec is None:
            self._project.annotations.pop(entry.shp_index, None)
        else:
            self._project.annotations[entry.shp_index] = rec
        self._image_dirty_indices.add(entry.shp_index)

    def undo_step(self) -> list[HistoryEntry]:
        """Undo the last user action (a whole group). Returns its entries, newest first."""
        if not self._undo_stack:
            return []
        out = [self._undo_stack.pop()]
        g = out[0].group
        while g is not None and self._undo_stack and self._undo_stack[-1].group == g:
            out.append(self._undo_stack.pop())
        for e in out:  # newest first, so the oldest 'before' wins
            self._apply(e, e.before)
        self._redo_stack.extend(out)
        self.mark_dirty()
        self.changed.emit()
        return out

    def redo_step(self) -> list[HistoryEntry]:
        """Redo the last undone user action. Returns its entries, oldest first."""
        if not self._redo_stack:
            return []
        out = [self._redo_stack.pop()]
        g = out[0].group
        while g is not None and self._redo_stack and self._redo_stack[-1].group == g:
            out.append(self._redo_stack.pop())
        for e in out:
            self._apply(e, e.after)
        self._undo_stack.extend(out)
        self.mark_dirty()
        self.changed.emit()
        return out

    def undo(self) -> Optional[HistoryEntry]:
        """Undo one user action; returns its first entry (kept for older callers)."""
        out = self.undo_step()
        return out[-1] if out else None

    def redo(self) -> Optional[HistoryEntry]:
        out = self.redo_step()
        return out[0] if out else None

    def can_undo(self) -> bool:
        return bool(self._undo_stack)

    def can_redo(self) -> bool:
        return bool(self._redo_stack)

    @property
    def has_unsaved_changes(self) -> bool:
        return self._dirty

    def save(self) -> bool:
        """Force a full save (metadata + images). Returns True if it landed.

        Called on shutdown, so it must not rely on the debounce timers - they
        never fire once the event loop is tearing down.
        """
        self._fast_save_timer.stop()
        self._slow_save_timer.stop()
        self._fast_save()
        # blocking: the slow save normally runs on a daemon thread, which the
        # interpreter kills on exit - during shutdown it has to finish inline.
        self._slow_save(blocking=True)
        return not self._dirty

    def _on_prefs_changed(self, key: str):
        if key in ("save_fast_ms", ""):
            self._fast_save_timer.setInterval(_prefs.get("save_fast_ms"))
        if key in ("save_slow_ms", ""):
            self._slow_save_timer.setInterval(_prefs.get("save_slow_ms"))

    def _fast_save(self):
        """Save GeoJSON + session JSON + CSV only (no image I/O).

        A failure here means the operator's work is only in memory, so it
        re-arms the timer and holds the banner up rather than emitting one
        status line that scrolls away unnoticed.
        """
        try:
            GeoJSONWriter.write(
                self._project.annotations,
                self._project.gdf,
                self._project.output_geojson,
            )
            self._save_session_json()
            csv_path = self._project.output_geojson.with_suffix(".csv")
            export_csv(self._project.annotations, csv_path)
            self._dirty = False
            n = len(self._project.annotations)
            self.saved.emit(
                f"Saved {n} annotation(s) → {self._project.output_geojson.name}"
                + f"  |  CSV: {csv_path.name}"
            )
            self.save_state.emit(True, "")
        except (SaveError, OSError, ValueError) as e:
            self._dirty = True
            self._fast_save_timer.start(_RETRY_MS)
            self.saved.emit(f"Save failed: {e}")
            self.save_state.emit(False, str(e))

    def _slow_save(self, blocking: bool = False):
        """Export annotated images + training dataset (runs on 5 s debounce).

        Off the GUI thread: this re-encodes a JPEG per touched annotation and
        rebuilds the whole training_dataset export, which on a site with a few
        hundred marks froze the window every time the debounce fired. Only one
        runs at a time - if edits land while one is in flight, the timer simply
        re-arms and the next pass picks up the accumulated dirty set.

        ``blocking`` is for shutdown, where there is no event loop left to
        deliver the result on.
        """
        if blocking:
            self._run_slow_save()
            return
        if self._slow_thread is not None and self._slow_thread.is_alive():
            self._slow_save_timer.start(_prefs.get("save_slow_ms"))
            return
        # The dirty set is handed over and cleared here, on the GUI thread, so
        # the worker never races the editor for it.
        pending = set(self._image_dirty_indices)
        self._image_dirty_indices.clear()
        self._slow_thread = threading.Thread(
            target=self._run_slow_save, args=(pending,), daemon=True)
        self._slow_thread.start()

    def _run_slow_save(self, pending: set[int] | None = None):
        """Body of the slow save. Runs on a worker thread unless shutting down."""
        if pending is None:
            pending = set(self._image_dirty_indices)
            self._image_dirty_indices.clear()
        try:
            n_img = export_annotated_images(self._project, self._cache, pending)
            try:
                self._training_exporter.export(
                    self._project.annotations,
                    self._image_paths_by_name,
                    self._cache,
                    self._project.feedback,
                )
            except UnmappedAnomalyError as te:
                # The export still wrote everything it could; this is a real
                # gap in the training data, so it goes to the operator.
                self.saved.emit(str(te))
                self.save_state.emit(False, "anomaly type missing from training export")
            except Exception as te:  # noqa: BLE001
                print(f"Training export warning: {te}")
            if n_img:
                self.saved.emit(f"{n_img} image(s) exported to annotated_images/")
        except Exception as e:  # noqa: BLE001
            # Images and training crops are derived artifacts - the annotations
            # themselves are already safe in _fast_save - so a failure here is
            # logged, not raised at the operator mid-edit. The indices go back
            # in the dirty set so the next pass retries them.
            self._image_dirty_indices |= pending
            print(f"Image export error: {e}")
    def load_session(self, session_path: Path) -> bool:
        """Restore annotations from a session .json file. Returns True on success."""
        try:
            with open(session_path) as f:
                data = json.load(f)
            annotations = {}
            for k, v in data.get("annotations", {}).items():
                rec = AnnotationRecord.from_dict(v)
                annotations[rec.shp_index] = rec
            self._project.annotations = annotations
            self._project.feedback = data.get("feedback", {})
            self._project.reviewed = set(data.get("reviewed", []))
            self._project.current_image_idx = int(data.get("last_image_idx", 0))
            self._undo_stack.clear()
            self._redo_stack.clear()
            self.changed.emit()
            return True
        except Exception as e:
            print(f"Failed to load session: {e}")
            return False

    def load_geojson(self, geojson_path: Path) -> bool:
        """Import annotations from an existing GeoJSON report via spatial join."""
        try:
            import geopandas as gpd
            import shapely

            imported = gpd.read_file(geojson_path)
            if imported.crs is None or imported.crs.to_epsg() != 4326:
                try:
                    imported = imported.set_crs(epsg=4326, allow_override=True)
                except Exception:
                    pass

            gdf = self._project.gdf
            annotations = {}

            for _, feat in imported.iterrows():
                # Match to shapefile polygon by spatial overlap
                centroid = feat.geometry.centroid
                candidates = list(self._project.sindex.query(
                    shapely.box(
                        centroid.x - 0.0001, centroid.y - 0.0001,
                        centroid.x + 0.0001, centroid.y + 0.0001,
                    ),
                    predicate="intersects"
                ))
                best_idx = None
                best_overlap = 0.0
                for ci in candidates:
                    try:
                        overlap = feat.geometry.intersection(gdf.geometry.iloc[ci]).area
                        if overlap > best_overlap:
                            best_overlap = overlap
                            best_idx = int(ci)
                    except Exception:
                        continue

                if best_idx is None:
                    continue

                props = feat if not hasattr(feat, "to_dict") else feat
                lon = float(props.get("Longitude", 0) or 0)
                lat = float(props.get("Latitude", 0) or 0)
                try:
                    lon = float(props["Longitude"])
                    lat = float(props["Latitude"])
                except Exception:
                    cent = gdf.geometry.iloc[best_idx].centroid
                    lon, lat = cent.x, cent.y

                rec = AnnotationRecord(
                    shp_index=best_idx,
                    anomaly=str(props.get("Anomaly", "")),
                    rack=str(props.get("Rack", "")),
                    panel=str(props.get("Panel", "")),
                    module=str(props.get("Module", "")),
                    row=str(props.get("row", "")),
                    col=str(props.get("col", "")),
                    image_name=str(props.get("Image name", props.get("image_name", ""))),
                    date=str(props.get("Date", "")),
                    time=str(props.get("Time", "")),
                    delta_t=float(props.get("Hotspot", props.get("delta_t", 0)) or 0),
                    longitude=lon,
                    latitude=lat,
                    block=str(props.get("Block", "")),
                    panel_id_full=str(props.get("ID", props.get("panel_id_full", ""))),
                )
                annotations[best_idx] = rec

            self._project.annotations = annotations
            self._undo_stack.clear()
            self._redo_stack.clear()
            self.changed.emit()
            return True
        except Exception as e:
            print(f"Failed to import GeoJSON: {e}")
            return False

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def set_reviewed(self, image_name: str, reviewed: bool = True) -> bool:
        """Mark/unmark one photo as reviewed. Returns True if that changed anything."""
        have = image_name in self._project.reviewed
        if have == reviewed:
            return False
        (self._project.reviewed.add if reviewed else self._project.reviewed.discard)(image_name)
        self.mark_dirty()
        self.changed.emit()
        return True

    def backfill_delta_t(self, values: dict[int, float]) -> None:
        """Write ΔT recovered for records that were saved without one.

        Not an undo step: it repairs data rather than recording an operator's
        choice, and undoing it would only bring the hole back. The record is
        updated in place, so history entries that hold it keep the value too.

        It only flags the session unsaved; the caller saves once when the run
        is over (see DeltaTBackfill). Restarting the 500 ms debounce on every
        photo of a long run would keep postponing the save of the operator's
        own edits, and saving on every photo would rewrite the whole report
        hundreds of times. Closing the app still flushes it, via _dirty.
        """
        for idx, value in values.items():
            rec = self._project.annotations.get(idx)
            if rec is not None:
                rec.delta_t = value
        if values:
            self._dirty = True

    def mark_dirty(self):
        self._dirty = True
        # Explicit intervals: a failed save restarts the fast timer with the
        # retry delay, and QTimer.start(ms) keeps whatever it was last given.
        self._fast_save_timer.start(_prefs.get("save_fast_ms"))
        self._slow_save_timer.start(_prefs.get("save_slow_ms"))

    def _maybe_record_feedback(self, entry: HistoryEntry):
        """Keep project.feedback in sync with the human's LATEST net verdict
        on an AI-scan annotation — not every intermediate edit along the way.

        Two things count as feedback: an AI-made annotation was deleted (the
        module is actually Normal) or its anomaly type was changed (the AI
        picked the wrong class). Written to project.feedback (a persisted
        override map so training always includes the correction, rather than
        leaving it to the ~20% random Normal-sampling in TrainingExporter)
        and appended to feedback_log.jsonl as an audit trail.

        Reconciliation: `entry.before` only reflects the AI's own record on
        the *first* action taken on it — a delete leaves nothing in
        project.annotations, so on the *next* action `before` is None and the
        "this came from AI" context would otherwise be lost. An existing
        feedback entry for this module is used to recover it. This also
        means a human backing out of their own correction (e.g. deleting an
        AI mark, then reconsidering and re-adding the same anomaly the AI
        originally gave it) removes the earlier feedback entry instead of
        leaving a false "AI was wrong" record — that delete was the human's
        own mistake, corrected by the human themselves, not a real defect in
        the AI's call.
        """
        shp_idx = entry.shp_index
        image_name = (entry.after.image_name if entry.after else None) \
            or (entry.before.image_name if entry.before else None)
        if not image_name:
            return
        key = f"{image_name}::{shp_idx}"
        existing = self._project.feedback.get(key)

        if entry.before is not None and getattr(entry.before, "source", "manual") in ("ai", "ai_corrected"):
            predicted = existing["predicted"] if existing is not None else entry.before.anomaly
        elif existing is not None:
            predicted = existing["predicted"]
        else:
            return  # no AI lineage on this module — nothing to reconcile

        final_anomaly = entry.after.anomaly if entry.after is not None else NORMAL_FOLDER

        if final_anomaly == predicted:
            # The human's net result matches what the AI originally said —
            # any earlier correction logged for this module was itself
            # since corrected back; drop it so it can't train the next
            # round on a "this was wrong" signal that isn't true anymore.
            if existing is not None:
                del self._project.feedback[key]
            return

        pixel_coords = (entry.after.pixel_coords if entry.after is not None
                        else (entry.before.pixel_coords if entry.before is not None else None))
        record = {
            "image_name": image_name,
            "shp_index": shp_idx,
            "predicted": predicted,
            "corrected": final_anomaly,
            "pixel_coords": pixel_coords or [],
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
        self._project.feedback[key] = record
        self._append_feedback_log(record)

    def _append_feedback_log(self, record: dict):
        try:
            self._feedback_log_path.parent.mkdir(parents=True, exist_ok=True)
            with open(self._feedback_log_path, "a") as f:
                f.write(json.dumps(record) + "\n")
        except Exception as e:
            print(f"Feedback log write failed: {e}")

    def _save_session_json(self):
        data = {
            "version": 1,
            "image_dir": str(self._project.image_dir),
            "shapefile": str(self._project.shapefile),
            "dem": str(self._project.dem_path),
            "cameras_xml": str(self._project.cameras_xml),
            "output_geojson": str(self._project.output_geojson),
            "last_image_idx": self._project.current_image_idx,
            "annotations": {
                str(k): v.to_dict()
                for k, v in self._project.annotations.items()
            },
            "feedback": self._project.feedback,
            "reviewed": sorted(self._project.reviewed),
        }
        atomic_write_json(self._project.session_file, data)
