"""EL defect vocabulary.

Names and colours shipped here are copied verbatim from the standalone EL
marking tool: they are what its exports, its saved sessions and the reports
built on top of them already contain, so changing a shipped name silently
orphans existing data. The list itself is user-editable from here on
(Preferences > EL Defects) - edits are stored in preferences.json and
override these shipped defaults, not replace them in code.
"""
from __future__ import annotations

DEFAULT_DEFECT_TYPES: dict[str, str] = {
    "Dark Area /Dark Spots": "#000000",
    "Finger Interruption": "#800080",
    "Cell Scratch": "#006400",
    "Cross Crack": "#8B0000",
    "Micro crack": "#FF0000",
    "Branch Cracks (Tree Crack, Spider Crack)": "#FFA500",
    "Poor Soldering": "#FFD700",
    "Dead Cell/Short circuit Cell": "#0000FF",
    "Dark Area due to cell chipping / broken": "#00BFFF",
    "Current Mismatch/ Different Brightness": "#FF69B4",
    "Firing Belt marks": "#8B4513",
    "Cell Pollution": "#008080",
    "Black Heart cell": "#009080",
    "Dark Edge": "#008B8B",
}

# An old defect is drawn black whatever its type: the colour is what tells a
# reviewer "this one is new".
OLD_DEFECT_COLOR = "#000000"

AGES = ("Old", "New")

# The live vocabulary. Kept as one dict object mutated in place (never
# reassigned) so every `from el_defects import DEFECT_TYPES` importer sees
# edits immediately without needing to re-import.
DEFECT_TYPES: dict[str, str] = dict(DEFAULT_DEFECT_TYPES)


def defect_color(defect_type: str, defect_age: str = "New") -> str:
    """Outline colour for a marked cell."""
    if defect_age == "Old":
        return OLD_DEFECT_COLOR
    return DEFECT_TYPES.get(defect_type, OLD_DEFECT_COLOR)


def row_to_letter(row_index: int) -> str:
    """0 -> A, 25 -> Z, 26 -> AA."""
    result = ""
    row_index += 1
    while row_index > 0:
        row_index -= 1
        result = chr(row_index % 26 + ord("A")) + result
        row_index //= 26
    return result


def grid_name(row: int, col: int) -> str:
    """Cell label as it appears in every export: A1, B2, AA13.

    Pieces of a split cell are named by ELProject.cell_name (A1-1, A1-2, ...).
    """
    return f"{row_to_letter(row)}{col + 1}"


# Keyboard shortcuts for marking. Digits first because they are what a marker's
# hand finds without looking; the next four spill onto the QWER row rather than
# onto modifiers, which would slow the common case down. Defects added beyond
# these 14 slots are unbound by default - the user assigns a key in
# Preferences > EL Defects, same as rebinding any other shortcut.
SHORTCUT_KEYS = ("1", "2", "3", "4", "5", "6", "7", "8", "9", "0", "W", "E", "R", "T")

# (action_id, label, default_key, group) — merged into the preferences
# shortcut registry so the settings dialog can edit them like any other key.
# Q stays off the defect list: it toggles the grid, as it does on the
# thermography screen. Rebuilt (in place) whenever the defect list changes,
# so this stays the SAME list object other modules already hold a reference
# to - see preferences.py's _rebuild_shortcut_registry().
EL_SHORTCUT_REGISTRY: list[tuple[str, str, str, str]] = []


def _slug(name: str) -> str:
    return "".join(c.lower() if c.isalnum() else "_" for c in name).strip("_") or "defect"


def action_id(name: str) -> str:
    return f"el_defect_{_slug(name)}"


def _rebuild_shortcut_registry() -> None:
    keys = list(SHORTCUT_KEYS) + [""] * len(DEFECT_TYPES)
    EL_SHORTCUT_REGISTRY[:] = [
        (action_id(defect), defect, key, "EL Testing")
        for defect, key in zip(DEFECT_TYPES, keys)
    ] + [("el_toggle_grid", "Toggle grid", "Q", "EL Testing")]


def _sync_preferences() -> None:
    """Push the rebuilt registry into preferences.SHORTCUT_REGISTRY.

    Local import: preferences.py imports this module at load time, so the
    reverse import can only happen lazily, once both modules already exist.
    """
    from annotation_tool.data import preferences
    preferences.rebuild_shortcut_registry()


def load_from_prefs(prefs=None) -> None:
    """Rebuild DEFECT_TYPES from the saved override, or the shipped defaults.

    Called once at startup (after the prefs singleton exists) and again any
    time the defect list is edited in Preferences.
    """
    if prefs is None:
        from annotation_tool.data.preferences import prefs as _p
        prefs = _p
    stored = prefs.get("el_defects")
    DEFECT_TYPES.clear()
    if stored:
        for entry in stored:
            DEFECT_TYPES[entry["name"]] = entry["color"]
    else:
        DEFECT_TYPES.update(DEFAULT_DEFECT_TYPES)
    _rebuild_shortcut_registry()


def _save(prefs=None) -> None:
    if prefs is None:
        from annotation_tool.data.preferences import prefs as _p
        prefs = _p
    prefs.set("el_defects", [{"name": n, "color": c} for n, c in DEFECT_TYPES.items()])
    _rebuild_shortcut_registry()
    _sync_preferences()


def add_defect(name: str, color: str = "#808080") -> bool:
    name = name.strip()
    if not name or name in DEFECT_TYPES:
        return False
    DEFECT_TYPES[name] = color
    _save()
    return True


def remove_defect(name: str) -> bool:
    if name not in DEFECT_TYPES:
        return False
    del DEFECT_TYPES[name]
    _save()
    return True


def rename_defect(old: str, new: str) -> bool:
    new = new.strip()
    if not new or old not in DEFECT_TYPES or (new in DEFECT_TYPES and new != old):
        return False
    reordered = {(new if n == old else n): c for n, c in DEFECT_TYPES.items()}
    DEFECT_TYPES.clear()
    DEFECT_TYPES.update(reordered)
    _save()
    return True


def set_color(name: str, color: str) -> bool:
    if name not in DEFECT_TYPES:
        return False
    DEFECT_TYPES[name] = color
    _save()
    return True


def shortcuts() -> dict[str, str]:
    """key -> defect type, honouring user rebinds. Unbound defects are absent."""
    from annotation_tool.data.preferences import prefs

    out: dict[str, str] = {}
    for defect in DEFECT_TYPES:
        key = prefs.get(f"shortcut_{action_id(defect)}")
        if key:
            out[key] = defect
    return out


def defect_shortcut() -> dict[str, str]:
    """defect type -> key, for labelling the palette."""
    return {defect: key for key, defect in shortcuts().items()}


_rebuild_shortcut_registry()
