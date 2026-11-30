"""Self-check: EL defect keys are prefs-driven and rebindable.

Asserts against DEFAULTS, not whatever the machine's preferences.json happens
to hold — the point is the wiring, not one user's bindings.
"""
from annotation_tool.data import el_defects as d
from annotation_tool.data.preferences import DEFAULTS, SHORTCUT_REGISTRY, prefs


def test_el_shortcuts() -> None:
    first = next(iter(d.DEFECT_TYPES))
    # every defect plus the grid toggle
    assert len(d.EL_SHORTCUT_REGISTRY) == len(d.DEFECT_TYPES) + 1
    el = [r for r in SHORTCUT_REGISTRY if r[3] == "EL Testing"]
    assert len(el) == len(d.DEFECT_TYPES) + 1
    assert DEFAULTS["shortcut_el_toggle_grid"] == "Q"
    # Q belongs to the grid toggle alone
    assert "Q" not in d.SHORTCUT_KEYS
    assert len({r[2] for r in el}) == len(el), "duplicate default keys"
    # every defect has a default key, and it is the one the registry declares
    for defect, key in zip(d.DEFECT_TYPES, d.SHORTCUT_KEYS):
        assert DEFAULTS[f"shortcut_{d.action_id(defect)}"] == key, defect

    old = prefs.get(f"shortcut_{d.action_id(first)}")
    try:
        prefs.set(f"shortcut_{d.action_id(first)}", "Z")
        assert d.shortcuts()["Z"] == first
        assert d.defect_shortcut()[first] == "Z"
        prefs.set(f"shortcut_{d.action_id(first)}", "")
        assert first not in d.defect_shortcut()   # unbound, not crashed
    finally:
        prefs.set(f"shortcut_{d.action_id(first)}", old)
    print("ok")


if __name__ == "__main__":
    test_el_shortcuts()
