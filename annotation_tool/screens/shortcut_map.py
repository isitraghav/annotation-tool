"""One key, one action.

Qt fires NEITHER shortcut when two QShortcuts in the same scope share a key
(it emits activatedAmbiguously instead). That is how keys used to die without
a word:

  * the S / V / D defect keys were registered twice, as "s" and "S" - the same
    key to Qt - so none of the three ever worked;
  * a defect rebound to N, A, Right, PgUp, ... collided with the spare keys of
    next / previous image, and both stopped working;
  * the settings dialog compared key text case-sensitively and ignored those
    spare keys, and its "Save anyway" kept the collision.

Everything that decides which action a key belongs to lives here, so the
annotation screen, the EL screen and the settings dialog agree. The screens
build one QShortcut per resolved key, never two for the same key.
"""

from __future__ import annotations

from PyQt5.QtGui import QKeySequence

# Keys the main window's menu owns (app_window.py). A screen shortcut on one of
# them would make both ambiguous.
WINDOW_KEYS: dict[str, str] = {
    "Ctrl+,": "Preferences", "Ctrl+N": "New Session", "Ctrl+Q": "Quit",
    "?": "Keyboard Shortcuts",
}

# Thermography screen: spare keys that also trigger a rebindable action. They
# give way to any key the operator binds explicitly.
THERMAL_ALIASES: dict[str, tuple[str, ...]] = {
    "next_image": ("N", "Right", "PgDown"),
    "prev_image": ("A", "PgUp"),
    "mark_reviewed": ("Enter",),
    "zoom_in": ("=",),
    "redo": ("Ctrl+Shift+Z",),
    "clear_selected": ("Backspace",),
}

# Thermography screen: keys with no preference behind them. (action id, key, label)
THERMAL_FIXED: tuple[tuple[str, str, str], ...] = (
    ("merge_or_prev", "M", "Merge selected / previous image"),
    ("copy_polygon", "Ctrl+C", "Copy polygon"),
    ("paste_polygon", "Ctrl+V", "Paste polygon"),
)

# EL screen keys that are not rebindable (el_annotation_screen._install_shortcuts).
EL_FIXED: dict[str, str] = {
    "Space": "Clear selected cells", "P": "Module Pass", "L": "Module Fail",
    "O": "Default age: Old", "N": "Default age: New", "Left": "Previous image",
    "Right": "Next image", "Esc": "Deselect", "Ctrl+A": "Select all",
    "Shift+Up": "Nudge grid", "Shift+Down": "Nudge grid",
    "Shift+Left": "Nudge grid", "Shift+Right": "Nudge grid",
    "Ctrl+Z": "Undo", "Ctrl+Shift+Z": "Redo", "Ctrl+S": "Save and export",
}

EL_GROUP = "EL Testing"

# Binding strength: a key the operator chose beats a default, a default beats a spare.
SET_BY_USER, DEFAULT, ALIAS = 0, 1, 2


def norm(key) -> str:
    """Canonical form of a key, "" if it is not a usable key.

    "s", "S" and QKeySequence("s") all give "S"; "Return" stays "Return".
    """
    if key is None or key == "":
        return ""
    try:
        seq = key if isinstance(key, QKeySequence) else QKeySequence(key)
    except Exception:  # noqa: BLE001 - a corrupt preference must not stop the screen
        return ""
    if seq.isEmpty():
        return ""
    return seq.toString(QKeySequence.PortableText)


def thermal_entries(registry, prefs) -> list[tuple[str, str, int]]:
    """Every (action id, key, strength) the thermography screen binds.

    An empty preference means "use the default", as it always has on this screen.
    """
    out: list[tuple[str, str, int]] = []
    for aid, _label, default, group in registry:
        if group == EL_GROUP:
            continue
        val = prefs.get(f"shortcut_{aid}") or ""
        key = val or default
        out.append((aid, key, SET_BY_USER if val and norm(val) != norm(default) else DEFAULT))
        for alias in THERMAL_ALIASES.get(aid, ()):
            out.append((aid, alias, ALIAS))
    for aid, key, _label in THERMAL_FIXED:
        out.append((aid, key, DEFAULT))
    return out


def resolve(entries, reserved=WINDOW_KEYS):
    """Give every key to exactly one action.

    entries: [(action id, key, strength)], in priority order for ties.
    Returns ({key: action id}, [(key, kept action, dropped action)]), where the
    list holds the real clashes only: a spare key giving way is expected, and
    one action reached by two spellings of the same key is no clash at all.
    """
    reserved_n = {norm(k) for k in reserved}
    best: dict[str, tuple[int, int, str]] = {}
    clashes: list[tuple[str, str, str]] = []
    for order, (aid, key, strength) in enumerate(entries):
        k = norm(key)
        if not k:
            continue
        if k in reserved_n:
            if strength != ALIAS:
                clashes.append((k, "menu", aid))
            continue
        cur = best.get(k)
        if cur is None:
            best[k] = (strength, order, aid)
            continue
        if cur[2] == aid:
            if strength < cur[0]:
                best[k] = (strength, cur[1], aid)
            continue
        if (strength, order) < (cur[0], cur[1]):
            best[k] = (strength, order, aid)
            loser, loser_strength = cur[2], cur[0]
        else:
            loser, loser_strength = aid, strength
        if loser_strength != ALIAS:
            clashes.append((k, best[k][2], loser))
    return {k: v[2] for k, v in best.items()}, clashes


def label_of(action_id: str, registry) -> str:
    if action_id == "menu":
        return "the menu"
    for aid, label, _d, _g in registry:
        if aid == action_id:
            return label
    for aid, _k, label in THERMAL_FIXED:
        if aid == action_id:
            return label
    return action_id


def find_conflict(action_id: str, new_key: str, registry, prefs):
    """What already uses ``new_key`` where ``action_id`` lives, or None.

    Returns (kind, other action id or None, label): kind is "action" for another
    rebindable action (the two can swap keys), "spare" for a spare key that
    will give way, or "fixed" for a key that cannot be taken.
    """
    k = norm(new_key)
    if not k:
        return None
    is_el = any(aid == action_id and g == EL_GROUP for aid, _l, _d, g in registry)
    for key, label in WINDOW_KEYS.items():
        if norm(key) == k:
            return ("fixed", None, f"{label} (menu)")
    if is_el:
        for key, label in EL_FIXED.items():
            if norm(key) == k:
                return ("fixed", None, label)
        for aid, label, _default, group in registry:
            # EL keys: an empty preference means unbound (el_defects.shortcuts).
            if group == EL_GROUP and aid != action_id and norm(prefs.get(f"shortcut_{aid}")) == k:
                return ("action", aid, label)
        return None
    for aid, key, label in THERMAL_FIXED:
        if norm(key) == k:
            return ("fixed", None, label)
    for aid, label, default, group in registry:
        if group == EL_GROUP or aid == action_id:
            continue
        if norm(prefs.get(f"shortcut_{aid}") or default) == k:
            return ("action", aid, label)
    for aid, aliases in THERMAL_ALIASES.items():
        if aid != action_id and any(norm(a) == k for a in aliases):
            return ("spare", aid, label_of(aid, registry))
    return None
