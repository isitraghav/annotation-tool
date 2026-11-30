"""User preferences — persisted to ~/.config/thermal-annotation/preferences.json."""

from __future__ import annotations

import json
import os
from pathlib import Path

try:
    from PyQt5.QtCore import QObject, pyqtSignal
except ImportError:
    # Headless callers (e.g. train_hotspot.py, run in an isolated `uv run`
    # subprocess without PyQt5 declared) only ever need prefs.get() — reading
    # a project through load_project/ProjectionCache pulls this module in
    # transitively for one cache-size lookup. No signal-emission semantics
    # are needed outside the GUI process, so a plain no-op stands in.
    QObject = object

    class _NullSignal:
        def emit(self, *a, **k):
            pass

        def connect(self, *a, **k):
            pass

    def pyqtSignal(*a, **k):
        return _NullSignal()

from annotation_tool.data.el_defects import EL_SHORTCUT_REGISTRY
from annotation_tool.data.anomaly_types import (
    THERMAL_CUSTOM_SHORTCUT_REGISTRY, THERMAL_REGISTRY_SHORTCUT_REGISTRY,
)
from annotation_tool.data.io import SaveError, atomic_write_json

_FIXED_SHORTCUTS = [
    # (action_id, display_label, default_key, group)
    ("scan_anomalies",    "Scan & mark anomalies (AI)",  "P",     "Annotation"),
    ("scan_hotspot",      "Scan & mark anomalies (hotspot pattern)", "O", "Annotation"),
    ("next_image",        "Next image",                "Space",   "Navigation"),
    ("prev_image",        "Previous image",            "Left",    "Navigation"),
    ("mark_reviewed",     "Mark image reviewed + next", "Return", "Navigation"),
    ("unmark_reviewed",   "Unmark image reviewed",     "Shift+Return", "Navigation"),
    ("swap_visual",       "Thermal <-> paired visual photo", "T", "View"),
    ("save_now",          "Save now",                  "Ctrl+S",  "Editing"),
    ("fit_view",          "Fit to window",             "F",       "View"),
    ("toggle_markings",   "Toggle markings",           "Q",       "View"),
    ("zoom_in",           "Zoom in",                   "+",       "View"),
    ("zoom_out",          "Zoom out",                  "-",       "View"),
    ("undo",              "Undo",                      "Ctrl+Z",  "Editing"),
    ("redo",              "Redo",                      "Ctrl+Y",  "Editing"),
    ("clear_selected",    "Clear selected",            "Del",     "Editing"),
    ("deselect",          "Deselect",                  "Esc",     "Editing"),
    ("annotate_cell",     "Annotate: Cell",            "1",       "Annotation"),
    ("annotate_multicell","Annotate: Multi Cell",      "2",       "Annotation"),
    ("annotate_bypass",   "Annotate: Bypass Diode",    "3",       "Annotation"),
    ("annotate_mod_off",  "Annotate: Module Offline",  "4",       "Annotation"),
    ("annotate_mod_miss", "Annotate: Module Missing",  "5",       "Annotation"),
    ("annotate_part_str", "Annotate: Partial String",  "6",       "Annotation"),
    ("annotate_phys_dmg", "Annotate: Physical Damage", "7",       "Annotation"),
    ("annotate_shading",  "Annotate: Shading",         "8",       "Annotation"),
    ("annotate_short",    "Annotate: Short Circuit",   "9",       "Annotation"),
    ("annotate_str_off",  "Annotate: String Offline",  "0",       "Annotation"),
    ("annotate_short_s",  "Annotate: Short Circuit (s)","s",      "Annotation"),
    ("annotate_veg",      "Annotate: Vegetation",      "v",       "Annotation"),
    ("annotate_dust",     "Annotate: Dust",            "d",       "Annotation"),
]

# The live shortcut list. Kept as one list object mutated in place (never
# reassigned) so every `from preferences import SHORTCUT_REGISTRY` importer
# sees new/renamed/removed EL and custom-thermal defects immediately.
SHORTCUT_REGISTRY: list = []


def rebuild_shortcut_registry() -> None:
    """Recompute SHORTCUT_REGISTRY from the fixed list plus the live EL and
    custom-thermal defect registries. Call after either defect list changes."""
    SHORTCUT_REGISTRY[:] = [
        *_FIXED_SHORTCUTS, *EL_SHORTCUT_REGISTRY,
        *THERMAL_REGISTRY_SHORTCUT_REGISTRY, *THERMAL_CUSTOM_SHORTCUT_REGISTRY,
    ]


rebuild_shortcut_registry()

DEFAULTS: dict = {
    # Polygon colors [R, G, B, A]
    "color_unannotated_fill":        [255, 255, 255,  50],
    "color_unannotated_line":        [255, 255, 255, 230],
    "color_annotated_fill":          [200,  30,  30, 100],
    "color_annotated_line":          [160,   0,   0, 255],
    "color_annotated_selected_fill": [220,  40,  40, 150],
    "color_selected_fill":           [  0, 220, 255,  40],
    "color_selected_line":           [  0, 220, 255, 255],
    "color_vertex_fill":             [255, 255, 255, 255],
    "color_vertex_border":           [  0, 180, 230, 255],
    "color_vertex_hover":            [255, 220,   0, 255],
    "color_rot_fill":                [  0, 220, 255, 255],
    "color_rot_border":              [255, 255, 255, 255],
    "color_rot_line":                [  0, 220, 255, 180],
    "color_centroid":                [255, 220,   0, 255],
    "color_canvas_bg":               [ 30,  30,  30, 255],
    # Export overlay color [R, G, B, A]
    "color_export_border": [255, 0, 0, 255],
    # Line widths
    "lw_normal":    1.5,
    "lw_annotated": 3.0,
    "lw_selected":  2.5,
    "lw_export":         3,
    "lw_export_visual":  6,
    # Handle sizes (px)
    "vertex_radius":     6,
    "rot_handle_radius": 8,
    "rot_handle_offset": 18,
    # Behavior
    "zoom_factor": 1.15,
    "undo_depth":  500,
    # Performance
    "cache_size":    10,
    "thumb_workers":  4,
    "save_fast_ms":  500,
    "save_slow_ms": 5000,
    # Session
    "max_recent": 10,
    # Each shapefile module is only drawn on the one overlapping photo where
    # its centroid projects into this centered window (percent of frame
    # width/height, 1-100) — avoids the same physical module being annotated
    # redundantly across every consecutive overlapping drone photo that also
    # sees it. 100 disables the gate (every visible module drawn on every
    # image that sees it, redundancy included).
    "projection_center_pct": 60,
    # Model settings — empty falls back to the bundled anomaly classifier
    # (annotation_tool/models/anomaly_clf.onnx); set a path to override.
    "model_path": "",
    # Module/shapefile detector (YOLO-OBB) — empty falls back to the bundled
    # detector (annotation_tool/models/pv_s1024.pt); set a path to override.
    # Distinct from "model_path", which is the anomaly classifier.
    "detector_model_path": "",
    # Non-YOLO tabular anomaly classifier (small MLP over hotspot numeric
    # features, see ai/hotspot_classifier.py) — a .npz from
    # tools/export_models.py. Empty disables it (no bundled default).
    # Press O to scan with this model.
    "hotspot_model_path": "",
    # Shrink each module polygon toward its centroid by this percent per
    # side before either classifier scans it (0 = disabled) — pulls the crop
    # boundary back inside the real panel edge when polygons run a bit past
    # it onto the dark inter-panel gap line, so the model isn't scoring gap/
    # neighbor-module pixels. Inference-only: does not affect training crops
    # or the stored polygon geometry. See ai/preprocess.inset_poly.
    "inference_crop_inset_pct": 8,
    # Minimum confidence before a scan marks a module anomalous (per model —
    # tune independently since the two classifiers score differently).
    "classifier_conf": 0.5,   # YOLO anomaly classifier (P key)
    "hotspot_conf": 0.5,      # hotspot pattern classifier (O key)
    "detector_conf": 0.3,     # module detector (shapefile generation)
    # EL defect vocabulary override: [{"name","color"}, ...]. Empty means
    # "use el_defects.DEFAULT_DEFECT_TYPES" (see el_defects.load_from_prefs).
    "el_defects": [],
    # Local, annotation-only thermal/visual defects added in Preferences:
    # [{"name","category","color"}, ...]. See anomaly_types.py.
    "thermal_custom_defects": [],
    # Per-defect canvas colour override for thermal/visual anomaly types
    # (registry-provided or custom): {name: "#RRGGBB"}. Absent = use the
    # regular annotated fill/line colours above.
    "thermal_defect_colors": {},
    # Shortcuts (primary configurable key per action)
    **{f"shortcut_{sid}": default for sid, _, default, _ in SHORTCUT_REGISTRY},
}


class _Signals(QObject):
    """The Qt half of PreferencesManager, held separately so it can be replaced.

    Preferences are plain data and outlive any particular Qt session; a QObject
    does not. This one is parentless and created at import time, so Qt destroys
    its C++ object when the QApplication goes away - and every later
    ``prefs.changed.connect(...)`` or ``.emit(...)`` then raises
    "wrapped C/C++ object ... has been deleted", from code that is only trying
    to read a setting.

    Keeping the signal in a throwaway object means PreferencesManager can hand
    out a live one instead of dying with the old one.
    """

    changed = pyqtSignal(str)   # key that changed; "" means full reset


class PreferencesManager:
    """Singleton preferences manager. Import `prefs` from this module."""

    def __init__(self):
        self._signals = _Signals()
        self._data: dict = dict(DEFAULTS)
        self._load()

    # ------------------------------------------------------------------
    @property
    def changed(self):
        """The `changed(str)` signal, guaranteed to be attached to a live object.

        Callers use this exactly like a normal pyqtSignal. Connections made to
        a previous instance are gone, which is correct: they belonged to
        widgets that were destroyed alongside it.
        """
        try:
            self._signals.objectName()   # cheap probe; raises if the C++ half died
        except RuntimeError:
            self._signals = _Signals()
        except AttributeError:
            pass                          # headless stand-in, nothing to probe
        return self._signals.changed

    def get(self, key):
        return self._data.get(key, DEFAULTS.get(key))

    def set(self, key, value):
        self._data[key] = value
        self._save()
        self.changed.emit(key)

    def reset_to_defaults(self):
        self._data = dict(DEFAULTS)
        self._save()
        self.changed.emit("")

    # ------------------------------------------------------------------
    def _path(self) -> Path:
        """Where preferences live.

        THERMAL_ANNOTATION_CONFIG_DIR redirects it: the test suite points it at
        a temp directory so running the tests cannot overwrite the preferences
        of whoever is running them.
        """
        override = os.environ.get("THERMAL_ANNOTATION_CONFIG_DIR")
        base = Path(override) if override else Path.home() / ".config" / "thermal-annotation"
        return base / "preferences.json"

    def _load(self):
        p = self._path()
        if p.exists():
            try:
                stored = json.loads(p.read_text())
                self._data.update(stored)
            except Exception:
                pass

    def _save(self):
        # Preferences are a convenience, not the operator's work: a failed
        # write here must never take down the settings dialog mid-edit.
        try:
            atomic_write_json(self._path(), self._data)
        except SaveError as exc:
            print(f"Could not save preferences: {exc}")


prefs = PreferencesManager()

# Apply any saved EL/custom-thermal defect list now that `prefs` exists (both
# modules were imported above with empty/shipped-default registries to avoid
# a circular import - this is the first point both they and `prefs` exist).
from annotation_tool.data import el_defects as _el_defects
from annotation_tool.data import anomaly_types as _anomaly_types
_el_defects.load_from_prefs(prefs)
_anomaly_types.reload_custom_defects(prefs)
