"""Main annotation workspace screen.

This module is the orchestrator: it wires signals between the canvas, panel,
navigator, and session manager. Complex polygon operations are delegated to
PolygonController (polygon_ops.py) so this file stays focused on:

  - Layout and widget wiring
  - Keyboard shortcut setup
  - Image navigation and projection lifecycle
  - Undo/redo dispatch
  - Session load/resume
"""

from __future__ import annotations

from pathlib import Path

from PyQt5.QtCore import Qt, QTimer, QEvent, pyqtSignal
from PyQt5.QtWidgets import (
    QWidget, QHBoxLayout, QVBoxLayout, QShortcut, QMessageBox,
    QStatusBar, QSplitter, QLabel, QApplication, QLineEdit, QAbstractSpinBox,
)
from PyQt5.QtGui import QKeySequence

from annotation_tool.canvas.image_canvas import ImageCanvas
from annotation_tool.data.project import ProjectState, AnnotationRecord, MANUAL_POLYGON_BASE
from annotation_tool.data.preferences import prefs, SHORTCUT_REGISTRY
from annotation_tool.data.projection_cache import ProjectionCache
from annotation_tool.data.session import SessionManager, HistoryEntry
from annotation_tool.screens.polygon_ops import PolygonController
from annotation_tool.utils.image_utils import extract_exif_datetime
from annotation_tool.widgets.annotation_panel import AnnotationPanel
from annotation_tool.widgets.image_navigator import ImageNavigator
from annotation_tool.widgets.image_list_panel import ImageListPanel
from annotation_tool.workers.projection_worker import ProjectionWorker, ProjectionPrefetcher
from annotation_tool.workers.delta_t_backfill import DeltaTBackfill
from annotation_tool.canvas import polygon_style
from annotation_tool.screens import shortcut_map

# Read-ahead around the current photo (projection + decode), nearest first.
PREFETCH_AHEAD = 3
PREFETCH_BEHIND = 1


class AnnotationScreen(QWidget):
    """Main annotation workspace.

    Layout::

        [ ImageNavigator  ── top bar ──────────────────── ]
        [ ImageListPanel | ImageCanvas | AnnotationPanel  ]
        [ StatusBar  ──────────────────────────────────── ]

    Signal flow:
      Canvas polygon click → _on_polygon_clicked → panel.load_polygon
      Panel save           → _on_annotation_saved → canvas.update_polygon_state
      Navigator nav        → _navigate_to          → ProjectionWorker
      Projection done      → _on_projection_done   → canvas.populate_polygons
    """

    back_to_setup = pyqtSignal()

    def __init__(self, project: ProjectState, parent=None):
        super().__init__(parent)
        self._project = project
        self._cache = ProjectionCache(project)
        self._session = SessionManager(project, self._cache, parent=self)
        self._session.saved.connect(self._on_saved)
        self._session.save_state.connect(self._on_save_state)

        # Per-image projection state (populated by _on_projection_done)
        self._current_pixel_dict: dict = {}
        self._current_delta_t_dict: dict = {}

        # Background projection: the on-screen photo's worker, workers for
        # photos already navigated away from (left to finish, results ignored),
        # and a prefetcher for the photos around the current one.
        self._worker: ProjectionWorker | None = None
        self._retired_workers: list[ProjectionWorker] = []
        self._prefetcher = ProjectionPrefetcher(self._cache)
        self._index_by_name: dict[str, int] = {
            p.name: i for i, p in enumerate(project.image_paths)}

        self._setup_ui()
        self._setup_shortcuts()
        self._canvas.viewport().installEventFilter(self)
        prefs.changed.connect(self._on_shortcut_pref_changed)

        # Mode-specific configuration
        image_type = getattr(project, "image_type", "thermal")
        self._canvas.set_image_type(image_type)
        self._panel.configure_for_image_type(image_type)

        # Polygon CRUD controller
        self._poly_ctrl = PolygonController(
            canvas=self._canvas,
            project=project,
            session=self._session,
            panel=self._panel,
            navigator=self._navigator,
        )

        self._session.changed.connect(self._on_session_changed)

        # Faults saved without ΔT (SDK not loaded at the time, photo failed to
        # decode) get it recalculated in the background. Any change to the
        # annotations re-checks, and resuming a session is one of those.
        self._delta_t_backfill = DeltaTBackfill(project, self._cache, self._session, parent=self)
        self._delta_t_backfill.progress.connect(self._on_backfill_progress)
        self._delta_t_backfill.filled.connect(self._on_backfill_filled)
        self._delta_t_backfill.pass_done.connect(self._on_backfill_done)
        self._session.changed.connect(self._delta_t_backfill.request)

        if project.image_paths:
            self._image_list.set_images(project.image_paths)
            self._refresh_all_list_states()
            self._navigate_to(project.current_image_idx)
        self._delta_t_backfill.request()

    # ── Public ────────────────────────────────────────────────────────────────

    def apply_session(self, session_info):
        """Load annotations from a saved session or GeoJSON import."""
        if session_info is None:
            return
        kind, path = session_info
        if kind == "session":
            ok = self._session.load_session(path)
            if ok:
                self._refresh_all_list_states()
                idx = self._project.current_image_idx
                self._navigate_to(min(idx, len(self._project.image_paths) - 1))
                self._status_bar.showMessage(
                    f"Resumed session: {len(self._project.annotations)} annotations loaded."
                )
        elif kind == "geojson":
            ok = self._session.load_geojson(path)
            if ok:
                self._status_bar.showMessage(
                    f"Imported {len(self._project.annotations)} annotations from GeoJSON."
                )
            self._refresh_canvas_annotations()
            self._refresh_all_list_states()

    # ── UI setup ──────────────────────────────────────────────────────────────

    def _setup_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        self._navigator = ImageNavigator(self)
        self._navigator.navigate.connect(self._navigate_to)
        self._navigator.draw_polygon_toggled.connect(self._on_draw_toggled)
        layout.addWidget(self._navigator)

        self._splitter = QSplitter(Qt.Horizontal)
        self._splitter.setContentsMargins(0, 0, 0, 0)

        self._image_list = ImageListPanel(self)
        self._image_list.navigate.connect(self._navigate_to)
        self._splitter.addWidget(self._image_list)

        self._canvas = ImageCanvas(self)
        self._canvas.polygon_clicked.connect(self._on_polygon_clicked)
        self._canvas.polygon_modified.connect(self._on_polygon_modified)
        self._canvas.manual_polygon_drawn.connect(self._on_manual_polygon_drawn)
        self._canvas.draw_mode_cancelled.connect(self._on_draw_cancelled)
        self._canvas.multi_selection_changed.connect(self._on_multi_selection_changed)
        self._navigator.toggle_markings.connect(self._toggle_markings)
        self._splitter.addWidget(self._canvas)

        self._panel = AnnotationPanel(self)
        self._panel.annotation_saved.connect(self._on_annotation_saved)
        self._panel.annotation_cleared.connect(self._on_annotation_cleared)
        self._canvas.selection_cleared.connect(self._panel.clear_selection)
        self._splitter.addWidget(self._panel)

        self._splitter.setSizes([200, 900, 360])
        self._splitter.setStretchFactor(1, 1)
        layout.addWidget(self._splitter, stretch=1)

        self._status_bar = QStatusBar(self)
        # Permanent widget, so a failed save stays visible instead of being
        # overwritten by the next transient showMessage().
        self._save_warning = QLabel("")
        self._save_warning.setStyleSheet(
            "color: white; background: #b00020; padding: 2px 8px; font-weight: bold;")
        self._save_warning.hide()
        self._status_bar.addPermanentWidget(self._save_warning)
        # Always-visible save state: "Unsaved" while edits wait for the
        # debounced autosave, "Saved" once they are on disk.
        self._save_state_label = QLabel("")
        self._save_state_label.setStyleSheet("padding: 0 8px; color: #aaa;")
        self._status_bar.addPermanentWidget(self._save_state_label)
        # Progress of the background ΔT recalculation; hidden when idle.
        self._backfill_label = QLabel("")
        self._backfill_label.setStyleSheet("padding: 0 8px; color: #aaa;")
        self._backfill_label.hide()
        self._status_bar.addPermanentWidget(self._backfill_label)
        layout.addWidget(self._status_bar)
        self._status_bar.showMessage("Ready. Click a panel polygon to annotate.")

    # ── Shortcuts ─────────────────────────────────────────────────────────────

    # Maps action_id → (anomaly display name, extra fixed key strings)
    _FIXED_ANNOTATION_ACTIONS: dict[str, tuple[str, list[str]]] = {
        "annotate_cell":      ("Cell",                   []),
        "annotate_multicell": ("Multi Cell",             []),
        "annotate_bypass":    ("Bypass Diode",           []),
        "annotate_mod_off":   ("Module Offline",         []),
        "annotate_mod_miss":  ("Module Missing",         []),
        "annotate_part_str":  ("Partial String Offline", []),
        "annotate_phys_dmg":  ("Physical Damage",        []),
        "annotate_shading":   ("Shading",                []),
        "annotate_short":     ("Short Circuit",          []),
        "annotate_str_off":   ("String Offline",         []),
        "annotate_short_s":   ("Short Circuit",          []),
        "annotate_veg":       ("Vegetation",             []),
        "annotate_dust":      ("Dust",                   []),
    }

    def _annotation_actions(self) -> dict[str, tuple[str, list[str]]]:
        """Fixed annotate-by-key actions plus any local custom thermal/visual
        defects added in Preferences (Thermography Defects tab)."""
        from annotation_tool.data import anomaly_types as at
        actions = dict(self._FIXED_ANNOTATION_ACTIONS)
        for action_id, name, _default, _group in at.THERMAL_REGISTRY_SHORTCUT_REGISTRY:
            actions[action_id] = (name, [])
        for d in at.custom_defects():
            actions[at.custom_action_id(d["name"])] = (d["name"], [])
        return actions

    def _action_slots(self) -> dict:
        """Every action this screen can run from a key, by action id."""
        slots = {
            "next_image": self._next_image,
            "prev_image": self._prev_image,
            "mark_reviewed": self._mark_reviewed,
            "unmark_reviewed": self._unmark_reviewed,
            "swap_visual": self._swap_visual,
            "save_now": self._save_now,
            "fit_view": self._canvas.fit_view,
            "toggle_markings": self._toggle_markings,
            "zoom_in": lambda: self._canvas.scale(1.15, 1.15),
            "zoom_out": lambda: self._canvas.scale(1 / 1.15, 1 / 1.15),
            "undo": self._undo,
            "redo": self._redo,
            "clear_selected": self._clear_selected,
            "deselect": self._deselect,
            "scan_anomalies": self._scan_anomalies,
            "scan_hotspot": self._scan_hotspot,
            "merge_or_prev": self._m_key_action,
            "copy_polygon": self._copy_selected,
            "paste_polygon": self._paste_polygon,
        }
        for action_id, (anomaly, _extra) in self._annotation_actions().items():
            slots[action_id] = (lambda a=anomaly: lambda: self._annotate_type(a))()
        return slots

    def _setup_shortcuts(self):
        self._shortcut_objs: list[QShortcut] = []
        self._key_actions: dict = {}
        self._last_clashes: tuple = ()
        # Rebuilt after the event loop turns, not inside prefs.changed: adding a
        # custom defect emits that signal before its registry entry exists.
        self._shortcut_rebuild = QTimer(self)
        self._shortcut_rebuild.setSingleShot(True)
        self._shortcut_rebuild.setInterval(0)
        self._shortcut_rebuild.timeout.connect(self._install_shortcuts)
        self._install_shortcuts()

    def _install_shortcuts(self):
        """Bind every key to exactly one action (see shortcut_map): two
        QShortcuts on one key make Qt fire neither."""
        for s in self._shortcut_objs:
            s.setEnabled(False)
            s.deleteLater()
        self._shortcut_objs = []
        self._key_actions = {}

        slots = self._action_slots()
        entries = [e for e in shortcut_map.thermal_entries(SHORTCUT_REGISTRY, prefs)
                   if e[0] in slots]
        keymap, clashes = shortcut_map.resolve(entries)
        for key, action_id in keymap.items():
            s = QShortcut(QKeySequence(key), self)
            s.activated.connect(slots[action_id])
            self._shortcut_objs.append(s)
            self._key_actions[key] = slots[action_id]
        self._report_clashes(clashes)

    def _report_clashes(self, clashes: list):
        sig = tuple(clashes)
        if sig == self._last_clashes:
            return
        self._last_clashes = sig
        if not clashes:
            return
        label = lambda aid: shortcut_map.label_of(aid, SHORTCUT_REGISTRY)  # noqa: E731
        parts = [
            f'"{key}" belongs to the menu, so "{label(lost)}" has no key' if kept == "menu"
            else f'"{key}" is set for both "{label(kept)}" and "{label(lost)}", it does "{label(kept)}"'
            for key, kept, lost in clashes
        ]
        text = "Shortcut clash: " + "; ".join(parts) + ". Change it in Preferences (Ctrl+,)."
        print(text)
        self._status_bar.showMessage(text, 20000)

    def _on_shortcut_pref_changed(self, pref_key: str):
        if pref_key == "" or pref_key.startswith("shortcut_") or pref_key == "thermal_custom_defects":
            self._shortcut_rebuild.start()

    def _dispatch_key(self, event) -> bool:
        """Run the action bound to a key event that no QShortcut took (some
        keyboards send numpad digits only as key events). True if one ran."""
        if event.key() in (Qt.Key_Shift, Qt.Key_Control, Qt.Key_Alt, Qt.Key_Meta,
                           Qt.Key_AltGr, Qt.Key_unknown):
            return False
        mods = int(event.modifiers()) & ~int(Qt.KeypadModifier)
        slot = self._key_actions.get(shortcut_map.norm(QKeySequence(mods | event.key())))
        if slot is None:
            return False
        slot()
        return True

    def eventFilter(self, obj, event):
        if obj is self._canvas.viewport() and event.type() == QEvent.KeyPress:
            return self._dispatch_key(event)
        return False

    def keyPressEvent(self, event):
        if self._dispatch_key(event):
            event.accept()
            return
        super().keyPressEvent(event)

    # ── Draw tool ─────────────────────────────────────────────────────────────

    def _on_draw_toggled(self, active: bool):
        if active:
            self._canvas.start_draw_mode()
        else:
            self._canvas.cancel_draw_mode()

    def _on_draw_cancelled(self):
        self._navigator.set_draw_mode(False)
        self._status_bar.showMessage("Draw mode cancelled.")

    def _on_manual_polygon_drawn(self, coords: list):
        msg = self._poly_ctrl.finish_drawn_polygon(coords, self._current_pixel_dict)
        self._status_bar.showMessage(msg)

    # ── Markings toggle ───────────────────────────────────────────────────────

    def _toggle_markings(self):
        self._canvas.toggle_markings()
        self._navigator.set_toggle_state(self._canvas.markings_visible)

    # ── Navigation ────────────────────────────────────────────────────────────

    def _navigate_to(self, idx: int):
        if not self._project.image_paths:
            return
        idx = max(0, min(idx, len(self._project.image_paths) - 1))
        self._project.current_image_idx = idx
        img_path = self._project.image_paths[idx]

        # The previous photo's projection is not waited for (that froze the UI
        # for up to half a second per step): it is disconnected and left to
        # finish into the cache, so stepping back to it is instant.
        self._retire_worker()

        self._canvas.load_image(img_path)
        self._panel.clear_selection()
        self._update_navigator()
        self._image_list.set_current(idx)

        self._worker = ProjectionWorker(img_path, self._cache, parent=self)
        self._worker.finished.connect(self._on_projection_done)
        self._worker.error.connect(self._on_projection_error)
        self._worker.start()

        self._launch_prefetch(idx)
        self._update_legend()

    def _next_image(self):
        self._navigate_to(self._project.current_image_idx + 1)

    def _prev_image(self):
        self._navigate_to(self._project.current_image_idx - 1)

    def _launch_prefetch(self, idx: int):
        """Project and decode the photos around ``idx`` in the background,
        nearest first in both directions (ahead before behind)."""
        paths = self._project.image_paths
        order = []
        for k in range(1, PREFETCH_AHEAD + 1):
            if idx + k < len(paths):
                order.append(paths[idx + k])
            if k <= PREFETCH_BEHIND and idx - k >= 0:
                order.append(paths[idx - k])
        self._prefetcher.set_window(order)
        self._canvas.prefetch([paths[idx]] + order)

    def _retire_worker(self):
        w = self._worker
        self._worker = None
        if w is not None and w.isRunning():
            for sig in (w.finished, w.error):
                try:
                    sig.disconnect()
                except (TypeError, RuntimeError):
                    pass
            self._retired_workers.append(w)
        self._retired_workers = [r for r in self._retired_workers if r.isRunning()]

    def stop_workers(self) -> None:
        """Cleanly stop projection threads before the widget is destroyed.

        Prevents Qt's "QThread: Destroyed while thread is still running" on exit.
        """
        self._delta_t_backfill.stop()
        self._prefetcher.stop()
        self._image_list.stop_workers()
        for w in [self._worker, *self._retired_workers]:
            if w and w.isRunning():
                try:
                    w.finished.disconnect()
                    w.error.disconnect()
                except (TypeError, RuntimeError):
                    pass
                w.quit()
                w.wait(2000)

    def flush(self) -> bool:
        """Write any pending edits now. Returns True if everything landed.

        The autosave timers never fire once the app is closing, so shutdown has
        to drive the save itself rather than trusting the debounce.
        """
        return self._session.save()

    @property
    def has_unsaved_changes(self) -> bool:
        return self._session.has_unsaved_changes

    def closeEvent(self, event):
        self.stop_workers()
        super().closeEvent(event)

    # ── Projection result ─────────────────────────────────────────────────────

    def _on_projection_done(self, stem: str, pixel_dict: dict, delta_t_dict: dict):
        current_img = self._project.image_paths[self._project.current_image_idx]
        if stem != current_img.stem:
            return

        # Restore any manually-adjusted pixel coords saved in annotations
        for shp_idx, rec in self._project.annotations.items():
            if rec.image_name == current_img.name and getattr(rec, "pixel_coords", None):
                if shp_idx in pixel_dict:
                    pixel_dict[shp_idx] = rec.pixel_coords

        self._current_pixel_dict = pixel_dict
        self._current_delta_t_dict = delta_t_dict
        self._canvas.populate_polygons(pixel_dict, self._project.annotations)

        sel = self._panel.selected_shp_index
        if sel is not None and sel in delta_t_dict:
            self._panel.update_delta_t(delta_t_dict[sel])

        n = len(pixel_dict)
        self._status_bar.showMessage(
            f"{current_img.name} — {n} panel(s) visible"
        )

    def _on_projection_error(self, stem: str, msg: str):
        current_stem = self._project.image_paths[self._project.current_image_idx].stem
        if stem == current_stem:
            self._status_bar.showMessage(f"Projection error: {msg}")

    # ── Polygon selection & modification ──────────────────────────────────────

    def _on_polygon_clicked(self, shp_idx: int):
        coords = self._current_pixel_dict.get(shp_idx, [])
        existing_rec = self._project.annotations.get(shp_idx)
        img_path = self._project.image_paths[self._project.current_image_idx]

        date_str, time_str = extract_exif_datetime(img_path)
        delta_t = self._current_delta_t_dict.get(shp_idx)

        lon, lat = 0.0, 0.0
        auto_rack = auto_panel = auto_module = auto_row = auto_col = ""

        if shp_idx < MANUAL_POLYGON_BASE:
            try:
                geom = self._project.gdf.geometry.iloc[shp_idx]
                lon, lat = geom.centroid.x, geom.centroid.y
                row = self._project.gdf.iloc[shp_idx]
                auto_rack   = str(row["Rack"])   if "Rack"   in row.index else ""
                auto_panel  = str(row["Panel"])  if "Panel"  in row.index else ""
                auto_module = str(row["Module"]) if "Module" in row.index else ""
                auto_row    = str(row["row"])    if "row"    in row.index else ""
                auto_col    = str(row["col"])    if "col"    in row.index else ""
            except Exception:
                pass

        self._panel.load_polygon(
            shp_index=shp_idx,
            pixel_coords=coords,
            existing_rec=existing_rec,
            auto_date=date_str,
            auto_time=time_str,
            auto_delta_t=delta_t,
            auto_lon=lon,
            auto_lat=lat,
            auto_rack=auto_rack,
            auto_panel=auto_panel,
            auto_module=auto_module,
            auto_row=auto_row,
            auto_col=auto_col,
        )
        self._status_bar.showMessage(
            f"Selected panel #{shp_idx} — fill in properties and press Enter or a number key."
        )

    def _on_polygon_modified(self, shp_idx: int, new_coords: list):
        """Update state after a polygon is dragged or a vertex is moved."""
        self._current_pixel_dict[shp_idx] = new_coords
        img_path = self._project.image_paths[self._project.current_image_idx]
        is_thermal = getattr(self._project, "image_type", "thermal") == "thermal"

        if is_thermal:
            import copy
            temp_dict = copy.deepcopy(self._current_delta_t_dict)
            try:
                from annotation_tool.data.projection_cache import _compute_delta_t
                from annotation_tool.workers.projection_worker import _intr_wh_for_image
                intr_wh = _intr_wh_for_image(self._project, img_path)
                _compute_delta_t(
                    img_path, {shp_idx: new_coords}, temp_dict,
                    getattr(self._project, "drone_model", "M3T"),
                    intr_wh,
                )
                self._current_delta_t_dict[shp_idx] = temp_dict.get(shp_idx)
            except Exception as e:
                print(f"Failed to recompute delta_t: {e}")

        rec = self._project.annotations.get(shp_idx)
        if rec:
            rec.pixel_coords = new_coords
            if is_thermal:
                rec.delta_t = self._current_delta_t_dict.get(shp_idx, rec.delta_t)
            self._project.annotations[shp_idx] = rec
            self._session.mark_dirty()
            self._delta_t_backfill.request()  # in case the recompute above failed

        if self._canvas.get_selected_shp_index() == shp_idx:
            self._on_polygon_clicked(shp_idx)

    # ── Annotation save / clear ───────────────────────────────────────────────

    def _on_annotation_saved(self, rec: AnnotationRecord):
        img_path = self._project.image_paths[self._project.current_image_idx]
        rec.image_name = img_path.name

        before = self._project.annotations.get(rec.shp_index)
        # Provenance: the panel always builds a fresh record defaulting to
        # source="manual", which would silently erase "this started as an AI
        # prediction" the moment a human touches it. Stamp the real lineage
        # instead — "ai" only survives a re-save that didn't change the
        # anomaly (e.g. a metadata-only edit); any actual value change on an
        # AI-descended record becomes "ai_corrected" so training can tell a
        # human-verified correction apart from an untouched AI guess and from
        # a module the AI never touched at all.
        if before is not None and getattr(before, "source", "manual") in ("ai", "ai_corrected"):
            rec.source = before.source if rec.anomaly == before.anomaly else "ai_corrected"

        self._session.push(HistoryEntry(shp_index=rec.shp_index, before=before, after=rec))

        self._canvas.update_polygon_state(rec.shp_index, rec.anomaly)
        self._update_navigator()
        self._status_bar.showMessage(
            f"Annotated panel #{rec.shp_index} as '{rec.anomaly}'. "
            f"Total: {len(self._project.annotations)}"
        )

    def _on_annotation_cleared(self, shp_idx: int):
        before = self._project.annotations.get(shp_idx)
        if before is None:
            return
        self._session.push(HistoryEntry(shp_index=shp_idx, before=before, after=None))
        self._canvas.update_polygon_state(shp_idx, None)
        self._panel.clear_selection()
        self._canvas.deselect()
        self._update_navigator()
        self._status_bar.showMessage(f"Cleared annotation for panel #{shp_idx}.")

    def _clear_selected(self):
        multi = self._canvas.get_multi_selected()
        if multi:
            n = self._poly_ctrl.clear_many(multi)
            self._after_bulk_edit()
            self._status_bar.showMessage(f"Cleared {n} of {len(multi)} selected panel(s).")
            return
        shp_idx = self._canvas.get_selected_shp_index()
        if shp_idx is not None:
            self._on_annotation_cleared(shp_idx)

    def _deselect(self):
        if self._leave_text_field():
            return
        self._canvas.deselect()
        self._panel.clear_selection()

    def _annotate_type(self, anomaly_type: str):
        multi = self._canvas.get_multi_selected()
        if multi:
            # A defect key on a box / Shift+click selection marks all of them.
            n = self._poly_ctrl.annotate_many(
                multi, anomaly_type, self._current_pixel_dict, self._current_delta_t_dict)
            self._after_bulk_edit()
            self._status_bar.showMessage(
                f"Marked {n} selected panel(s) as '{anomaly_type}'. "
                f"Total: {len(self._project.annotations)}")
            return
        if self._panel.set_anomaly_by_type(anomaly_type):
            if self._canvas.get_selected_shp_index() is not None:
                self._panel.trigger_save()

    def _after_bulk_edit(self):
        self._update_navigator()

    def _on_multi_selection_changed(self, indices: list):
        if indices:
            self._status_bar.showMessage(
                f"{len(indices)} panel(s) selected — press a defect key to mark all, "
                f"Del to clear, M to merge, Esc to deselect.")

    # ── Review / visual twin / save ───────────────────────────────────────────

    def _focus_in_field(self) -> bool:
        """Enter in a text field confirms that field (as on the platform bench)
        instead of marking the photo reviewed."""
        fw = QApplication.focusWidget()
        if isinstance(fw, (QLineEdit, QAbstractSpinBox)):
            in_panel = self._panel.isAncestorOf(fw)
            fw.clearFocus()
            self._canvas.setFocus()
            if in_panel and self._panel.selected_shp_index is not None:
                self._panel.trigger_save()
            return True
        return False

    def _leave_text_field(self) -> bool:
        """Esc in a text field (panel, image search) hands the keyboard back
        to the photo, so the single-key shortcuts work again."""
        fw = QApplication.focusWidget()
        if isinstance(fw, (QLineEdit, QAbstractSpinBox)):
            fw.clearFocus()
            self._canvas.setFocus()
            return True
        return False

    def _mark_reviewed(self):
        if self._focus_in_field() or not self._project.image_paths:
            return
        idx = self._project.current_image_idx
        name = self._project.image_paths[idx].name
        self._session.set_reviewed(name, True)
        reviewed = len(self._project.reviewed)
        nxt = self._image_list.next_in_filter(idx)
        if nxt is None:
            nxt = idx + 1 if idx + 1 < len(self._project.image_paths) else None
        if nxt is not None:
            self._navigate_to(nxt)
        self._status_bar.showMessage(
            f"{name} reviewed ({reviewed}/{len(self._project.image_paths)})."
            + ("" if nxt is not None else " That was the last photo."))

    def _unmark_reviewed(self):
        if not self._project.image_paths:
            return
        name = self._project.image_paths[self._project.current_image_idx].name
        if self._session.set_reviewed(name, False):
            self._status_bar.showMessage(f"{name} is no longer marked reviewed.")

    def _visual_twin(self, path: Path) -> Path | None:
        """The paired visual photo DJI writes next to a thermal one
        (…_T.JPG <-> …_V.JPG, also _W wide), if it is on disk."""
        stem = path.stem
        if len(stem) < 2 or stem[-2] != "_" or stem[-1].upper() != "T":
            return None
        for suffix in ("V", "W"):
            for ext in (path.suffix, ".JPG", ".jpg", ".jpeg", ".JPEG"):
                cand = path.with_name(f"{stem[:-1]}{suffix}{ext}")
                if cand.exists():
                    return cand
        return None

    def _swap_visual(self):
        if not self._project.image_paths:
            return
        if self._canvas.showing_twin is not None:
            self._canvas.show_twin(None)
            self._status_bar.showMessage("Back to the thermal photo.")
            return
        img = self._project.image_paths[self._project.current_image_idx]
        twin = self._visual_twin(img)
        if twin is None:
            self._status_bar.showMessage(f"No paired visual photo for {img.name} in this folder.")
            return
        self._canvas.show_twin(twin)
        self._status_bar.showMessage(
            f"{twin.name} — paired visual photo, outlines hidden (frames differ). T: back to thermal.")

    def _save_now(self):
        ok = self._session.save()
        self._save_state_label.setText("Saved" if ok else "Unsaved")
        if ok:
            self._status_bar.showMessage(
                f"Saved {len(self._project.annotations)} annotation(s) and exports.")

    def _on_session_changed(self):
        if self._session.has_unsaved_changes:
            self._save_state_label.setText("Unsaved")
        if self._project.image_paths:
            self._refresh_list_state(self._project.current_image_idx)

    # ── Polygon CRUD (delegated to PolygonController) ─────────────────────────

    def _copy_selected(self):
        msg = self._poly_ctrl.copy_selected(self._current_pixel_dict)
        self._status_bar.showMessage(msg)

    def _paste_polygon(self):
        msg = self._poly_ctrl.paste_polygon(self._current_pixel_dict)
        self._status_bar.showMessage(msg)

    def _m_key_action(self):
        if len(self._canvas.get_multi_selected()) >= 2:
            msg = self._poly_ctrl.merge_selected(
                self._current_pixel_dict, self._current_delta_t_dict
            )
            if msg:
                self._session.mark_dirty()
                self._update_navigator()
                self._status_bar.showMessage(msg)
        else:
            self._prev_image()

    def _scan_anomalies(self):
        model_path = prefs.get("model_path")
        count, err = self._poly_ctrl.scan_modules(
            self._current_pixel_dict, self._current_delta_t_dict, model_path
        )
        if err:
            self._status_bar.showMessage(err)
            return
        if count == 0:
            self._status_bar.showMessage("No anomalies detected in current image.")
            return
        self._session.mark_dirty()
        self._update_navigator()
        self._status_bar.showMessage(
            f"AI scan: marked {count} anomalous module(s). Edit to refine."
        )

    def _scan_hotspot(self):
        model_path = prefs.get("hotspot_model_path")
        count, err = self._poly_ctrl.scan_modules_hotspot(
            self._current_pixel_dict, self._current_delta_t_dict, model_path
        )
        if err:
            self._status_bar.showMessage(err)
            return
        if count == 0:
            self._status_bar.showMessage("No anomalies detected in current image.")
            return
        self._session.mark_dirty()
        self._update_navigator()
        self._status_bar.showMessage(
            f"Hotspot scan: marked {count} anomalous module(s). Edit to refine."
        )

    # ── Undo / redo ───────────────────────────────────────────────────────────

    def _undo(self):
        entries = self._session.undo_step()
        if entries:
            self._refresh_after_history(entries)
            self._status_bar.showMessage(f"Undo: {self._describe(entries)}")

    def _redo(self):
        entries = self._session.redo_step()
        if entries:
            self._refresh_after_history(entries)
            self._status_bar.showMessage(f"Redo: {self._describe(entries)}")

    @staticmethod
    def _describe(entries: list[HistoryEntry]) -> str:
        ids = sorted({e.shp_index for e in entries})
        return f"panel #{ids[0]}" if len(ids) == 1 else f"{len(ids)} panels"

    def _refresh_after_history(self, entries: list[HistoryEntry]):
        touched = {e.shp_index for e in entries}
        for idx in touched:
            rec = self._project.annotations.get(idx)
            self._canvas.update_polygon_state(idx, rec.anomaly if rec else None)
        sel = self._panel.selected_shp_index
        if sel is not None and sel in touched:
            self._on_polygon_clicked(sel)
        # Records on other photos changed too (an undone scan elsewhere).
        names = {e.after.image_name for e in entries if e.after} | \
                {e.before.image_name for e in entries if e.before}
        for n in names:
            i = self._index_by_name.get(n)
            if i is not None:
                self._refresh_list_state(i)
        self._update_navigator()

    # ── State sync helpers ────────────────────────────────────────────────────

    def _refresh_canvas_annotations(self):
        """Redraw all polygon states from current project.annotations."""
        for shp_idx, rec in self._project.annotations.items():
            self._canvas.update_polygon_state(shp_idx, rec.anomaly)
        self._update_navigator()

    def _update_navigator(self):
        idx = self._project.current_image_idx
        total = len(self._project.image_paths)
        filename = self._project.image_paths[idx].name if self._project.image_paths else ""
        self._navigator.set_state(
            current=idx,
            total=total,
            filename=filename,
            annotated=len(self._project.annotations),
            reviewed=len(self._project.reviewed),
            is_reviewed=filename in self._project.reviewed,
        )
        if self._project.image_paths:
            self._refresh_list_state(idx)
        self._update_legend()

    @staticmethod
    def _defect_hex(anomaly: str) -> str:
        s = polygon_style.get()
        line, _fill = polygon_style.defect_colors(anomaly, s.annotated_line, s.annotated_fill)
        return line.name()

    def _types_on(self, image_name: str) -> dict[str, int]:
        out: dict[str, int] = {}
        for r in self._project.annotations.values():
            if r.image_name == image_name and r.anomaly and r.anomaly != "None":
                out[r.anomaly] = out.get(r.anomaly, 0) + 1
        return out

    def _refresh_list_state(self, idx: int):
        name = self._project.image_paths[idx].name
        types = self._types_on(name)
        count = sum(1 for r in self._project.annotations.values() if r.image_name == name)
        self._image_list.set_image_state(
            idx, count, name in self._project.reviewed,
            [self._defect_hex(t) for t in sorted(types)])

    def _refresh_all_list_states(self):
        """Counts, ticks and defect dots for every photo (start / resume / import)."""
        per: dict[str, dict[str, int]] = {}
        counts: dict[str, int] = {}
        for r in self._project.annotations.values():
            counts[r.image_name] = counts.get(r.image_name, 0) + 1
            if r.anomaly and r.anomaly != "None":
                d = per.setdefault(r.image_name, {})
                d[r.anomaly] = d.get(r.anomaly, 0) + 1
        for i, p in enumerate(self._project.image_paths):
            types = per.get(p.name, {})
            self._image_list.set_image_state(
                i, counts.get(p.name, 0), p.name in self._project.reviewed,
                [self._defect_hex(t) for t in sorted(types)])

    def _update_legend(self):
        if not self._project.image_paths:
            return
        name = self._project.image_paths[self._project.current_image_idx].name
        types = self._types_on(name)
        self._canvas.set_legend(
            [(t, self._defect_hex(t), n) for t, n in sorted(types.items(), key=lambda kv: -kv[1])])

    def _on_saved(self, msg: str):
        self._status_bar.showMessage(msg)

    # ── Background ΔT recalculation ───────────────────────────────────────────

    def _on_backfill_progress(self, done: int, total: int):
        self._backfill_label.setText(f"Recalculating ΔT: {done}/{total} photo(s)")
        self._backfill_label.show()

    def _on_backfill_filled(self, image_name: str, values: dict):
        self._save_state_label.setText("Unsaved")
        if not self._project.image_paths:
            return
        current = self._project.image_paths[self._project.current_image_idx]
        if image_name != current.name:
            return
        sel = self._panel.selected_shp_index
        if sel in values:
            self._panel.update_delta_t(values[sel])

    def _on_backfill_done(self, filled: int, left: int):
        self._backfill_label.hide()
        if filled:
            msg = f"ΔT recalculated for {filled} fault(s)."
            if left:
                msg += f" {left} still without ΔT (photo missing or panel outside the thermal frame)."
            self._status_bar.showMessage(msg)

    def _on_save_state(self, ok: bool, error: str):
        self._save_state_label.setText("Saved" if ok else "Unsaved")
        if ok:
            self._save_warning.hide()
        else:
            self._save_warning.setText(f"UNSAVED — {error}")
            self._save_warning.show()
