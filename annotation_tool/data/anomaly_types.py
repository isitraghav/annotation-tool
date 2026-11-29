"""Anomaly vocabulary — fetched from the centralized Sylo API registry.

Kept free of geopandas/rasterio/torch so the AI package and offline training
scripts can import the class list without pulling in geospatial or ML stacks.
``project.py`` and ``training_exporter.py`` re-export from here.

The registry (server-bun ``AnomalyType`` table, service=THERMOGRAPHY) is the
single source of truth for defect names, split into THERMAL vs VISUAL
categories. This module fetches both lists once at import time via the
unauthenticated ``/api/anomaly-types/public`` endpoint, caching the result to
disk so the tool still starts (with the last-known-good list) if the API is
unreachable.
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from pathlib import Path
from annotation_tool.data.io import atomic_write_text

# Production default. This used to be http://localhost:9000, which meant every
# shipped build silently failed its fetch and ran off the disk cache or the
# emergency list below - the "centralized registry" never actually reached a
# field machine. SYLO_API_URL still overrides it for local development.
API_BASE_URL = os.environ.get("SYLO_API_URL", "https://sylo.cloud")
_CACHE_PATH = Path.home() / ".config" / "thermal-annotation" / "anomaly_types_cache.json"
_TIMEOUT_SECONDS = 3

# Used only if the API has never been reached even once on this machine
# (no disk cache yet either) — keeps the tool usable on first offline run.
_EMERGENCY_FALLBACK = {
    "THERMAL": [
        "Cell", "Multi Cell", "Bypass Diode", "Module Offline", "Module Missing",
        "Partial String Offline", "Physical Damage", "Shading", "Short Circuit",
        "String Offline", "Vegetation", "Dust",
    ],
    "VISUAL": ["Physical Damage", "Crack", "Cell Discolour", "Snail Trail"],
}


def _fetch(category: str) -> list[str] | None:
    url = f"{API_BASE_URL}/api/anomaly-types/public?service=THERMOGRAPHY&category={category}"
    try:
        with urllib.request.urlopen(url, timeout=_TIMEOUT_SECONDS) as resp:
            body = json.loads(resp.read())
        return body["data"] if body.get("success") else None
    except (urllib.error.URLError, TimeoutError, ValueError, KeyError, OSError):
        return None


def _load_cache() -> dict:
    try:
        return json.loads(_CACHE_PATH.read_text())
    except (OSError, ValueError):
        return {}


def _save_cache(cache: dict) -> None:
    try:
        _CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_text(_CACHE_PATH, json.dumps(cache))
    except OSError:
        pass


def _load_category(category: str) -> list[str]:
    fetched = _fetch(category)
    cache = _load_cache()
    if fetched is not None:
        cache[category] = fetched
        _save_cache(cache)
        return fetched
    return cache.get(category) or _EMERGENCY_FALLBACK[category]


THERMAL_ANOMALY_TYPES = ["None"] + _load_category("THERMAL")
VISUAL_ANOMALY_TYPES = ["None"] + _load_category("VISUAL")

# Backward-compat alias (thermal is the default/historical mode)
ANOMALY_TYPES = THERMAL_ANOMALY_TYPES

# ── Local, annotation-only custom defects ──────────────────────────────────
# The registry above is the single source of truth for names that feed the
# frozen SEG_CLASSES training-label format (see training_exporter.py - an
# unmapped name there is a hard error, by design). A site sometimes wants to
# flag something specific to their own install without touching that shared,
# append-only contract. Custom defects fill that gap: they're stored in
# preferences.json (Preferences > Thermography Defects), appended to the
# picker lists below, and deliberately excluded from the training export
# (see training_exporter.py's use of custom_defect_names()) instead of ever
# reaching CLASS_TO_IDX.
_BASE_THERMAL = list(THERMAL_ANOMALY_TYPES)
_BASE_VISUAL = list(VISUAL_ANOMALY_TYPES)

THERMAL_CUSTOM_SHORTCUT_REGISTRY: list[tuple[str, str, str, str]] = []

# ── Shortcut coverage for the *registry* (non-custom) vocabulary ──────────
# The 12 thermal names already have a rebindable shortcut each, wired up
# long before Preferences grew a proper defect list (the "annotate_*" ids
# in preferences.py's _FIXED_SHORTCUTS, group "Annotation"). Reused as-is
# here rather than duplicated, so existing keybindings survive. Visual-only
# names (Crack, Cell Discolour, Snail Trail - anything not also a thermal
# name) never got one; this fills that gap the same way custom defects get
# theirs, so every registry type - thermal or visual - is rebindable from
# Preferences > Thermography Defects, same as EL Defects gives every EL
# defect a shortcut.
_LEGACY_ACTION_BY_NAME = {
    "Cell": "annotate_cell", "Multi Cell": "annotate_multicell",
    "Bypass Diode": "annotate_bypass", "Module Offline": "annotate_mod_off",
    "Module Missing": "annotate_mod_miss", "Partial String Offline": "annotate_part_str",
    "Physical Damage": "annotate_phys_dmg", "Shading": "annotate_shading",
    "Short Circuit": "annotate_short", "String Offline": "annotate_str_off",
    "Vegetation": "annotate_veg", "Dust": "annotate_dust",
}

THERMAL_REGISTRY_SHORTCUT_REGISTRY: list[tuple[str, str, str, str]] = []


def registry_action_id(name: str) -> str:
    """The shortcut action id for a registry (non-custom) defect name -
    the existing legacy id if there is one, else a fresh one."""
    return _LEGACY_ACTION_BY_NAME.get(name) or f"thermal_registry_{_slug(name)}"


def registry_defect_names() -> list[str]:
    """Every server-provided thermal/visual name (both categories, deduped,
    "None" excluded) - what Preferences > Thermography Defects lists."""
    return list(dict.fromkeys([n for n in _BASE_THERMAL + _BASE_VISUAL if n != "None"]))


def _rebuild_registry_shortcut_registry() -> None:
    THERMAL_REGISTRY_SHORTCUT_REGISTRY[:] = [
        (registry_action_id(n), n, "", "Thermography Registry")
        for n in registry_defect_names()
        if n not in _LEGACY_ACTION_BY_NAME  # already covered by _FIXED_SHORTCUTS
    ]


def _load_custom_defects(prefs=None) -> list[dict]:
    if prefs is None:
        from annotation_tool.data.preferences import prefs as _p
        prefs = _p
    return prefs.get("thermal_custom_defects") or []


def custom_defects(prefs=None) -> list[dict]:
    """[{"name", "category" ("THERMAL"/"VISUAL"), "color"}, ...] as saved."""
    return _load_custom_defects(prefs)


def custom_defect_names() -> set[str]:
    """Names the training exporter must skip quietly instead of erroring on."""
    return {d["name"] for d in _load_custom_defects()}


def _slug(name: str) -> str:
    return "".join(c.lower() if c.isalnum() else "_" for c in name).strip("_") or "defect"


def custom_action_id(name: str) -> str:
    return f"thermal_custom_{_slug(name)}"


_rebuild_registry_shortcut_registry()


def _rebuild_custom_registry(defects: list[dict]) -> None:
    THERMAL_CUSTOM_SHORTCUT_REGISTRY[:] = [
        (custom_action_id(d["name"]), d["name"], "", "Thermography Custom")
        for d in defects
    ]


def reload_custom_defects(prefs=None) -> None:
    """Rebuild the picker lists + shortcut registry from saved custom defects.

    Called once at startup (after the prefs singleton exists) and again any
    time the custom list is edited in Preferences.
    """
    defects = _load_custom_defects(prefs)
    _rebuild_custom_registry(defects)
    thermal_extra = [d["name"] for d in defects if d.get("category", "THERMAL") == "THERMAL"]
    visual_extra = [d["name"] for d in defects if d.get("category") == "VISUAL"]
    THERMAL_ANOMALY_TYPES[:] = _BASE_THERMAL + thermal_extra
    VISUAL_ANOMALY_TYPES[:] = _BASE_VISUAL + visual_extra
    from annotation_tool.data import preferences
    preferences.rebuild_shortcut_registry()


def _save_custom_defects(defects: list[dict], prefs=None) -> None:
    if prefs is None:
        from annotation_tool.data.preferences import prefs as _p
        prefs = _p
    prefs.set("thermal_custom_defects", defects)
    reload_custom_defects(prefs)


def add_custom_defect(name: str, category: str = "THERMAL", color: str = "#808080") -> bool:
    name = name.strip()
    if not name or category not in ("THERMAL", "VISUAL"):
        return False
    defects = _load_custom_defects()
    if any(d["name"] == name for d in defects) or name in THERMAL_ANOMALY_TYPES or name in VISUAL_ANOMALY_TYPES:
        return False
    defects.append({"name": name, "category": category, "color": color})
    _save_custom_defects(defects)
    return True


def remove_custom_defect(name: str) -> bool:
    defects = _load_custom_defects()
    kept = [d for d in defects if d["name"] != name]
    if len(kept) == len(defects):
        return False
    _save_custom_defects(kept)
    return True


def rename_custom_defect(old: str, new: str) -> bool:
    new = new.strip()
    if not new:
        return False
    defects = _load_custom_defects()
    if any(d["name"] == new for d in defects) or new in THERMAL_ANOMALY_TYPES or new in VISUAL_ANOMALY_TYPES:
        return False
    found = False
    for d in defects:
        if d["name"] == old:
            d["name"] = new
            found = True
    if not found:
        return False
    _save_custom_defects(defects)
    # thermal_defect_colors is keyed by name - migrate the entry so the
    # canvas keeps using the same colour under the new name.
    from annotation_tool.data.preferences import prefs
    colors = dict(prefs.get("thermal_defect_colors") or {})
    if old in colors:
        colors[new] = colors.pop(old)
        prefs.set("thermal_defect_colors", colors)
    return True


def set_custom_defect_color(name: str, color: str) -> bool:
    defects = _load_custom_defects()
    found = False
    for d in defects:
        if d["name"] == name:
            d["color"] = color
            found = True
    if not found:
        return False
    _save_custom_defects(defects)
    return True


_SHORTCUT_KEYS = ["1", "2", "3", "4", "5", "6", "7", "8", "9", "0"]


def _key_map(types: list[str]) -> dict[str, str]:
    """Bind the first ten anomaly types to the digit keys.

    zip() stops at the shorter sequence, so an eleventh type added to the
    registry is pickable from the dropdown but has no keyboard shortcut. That
    is the intended degradation - there are only ten digits - not an oversight.
    """
    non_none = [t for t in types if t != "None"]
    return dict(zip(_SHORTCUT_KEYS, non_none))


KEY_TO_ANOMALY: dict[str, str] = _key_map(THERMAL_ANOMALY_TYPES)
KEY_TO_VISUAL_ANOMALY: dict[str, str] = _key_map(VISUAL_ANOMALY_TYPES)

# ── Segmentation-label vocabulary (the tool's training_dataset export format) ──
# Class-index order is FIXED — it matches labels already written to disk, so the
# dataset builder can decode historical exports. Do not reorder. This is a frozen
# training-data format, independent of the (API-backed) picker vocabulary above.
SEG_CLASSES = [
    "cell",
    "multi_cell",
    "bypass_diode",
    "module_offline",
    "module_missing",
    "partial_string_offline",
    "physical_damage",
    "shading",
    "short_circuit",
    "string_offline",
    "vegetation",
    "dust",
]

ANOMALY_TO_CLASS_IDX: dict[str, int] = {
    "Cell": 0,
    "Multi Cell": 1,
    "Bypass Diode": 2,
    "Module Offline": 3,
    "Module Missing": 4,
    "Partial String Offline": 5,
    "Physical Damage": 6,
    "Shading": 7,
    "Short Circuit": 8,
    "String Offline": 9,
    "Vegetation": 10,
    "Dust": 11,
}

# Normal (healthy module) is appended as the highest index so existing anomaly
# label indices are never disturbed. The app export writes Normal-labeled
# modules at this index so the export is self-sufficient for classifier training.
NORMAL_CLASS_IDX = len(SEG_CLASSES)  # 12
NORMAL_FOLDER = "Normal"
