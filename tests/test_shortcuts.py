"""Every shortcut fires its action, from wherever the keyboard focus is.

Two QShortcuts on one key make Qt fire neither, which is how S / V / D never
worked (registered as both "s" and "S"), and how a defect rebound to N killed
next-image too. The image search box also used to swallow every key once
clicked. These drive the real annotation screen offscreen and press the keys.
"""

from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("PyQt5")
pytest.importorskip("geopandas")

from PyQt5.QtCore import Qt  # noqa: E402
from PyQt5.QtTest import QTest  # noqa: E402
from PyQt5.QtWidgets import QApplication, QMainWindow  # noqa: E402

from annotation_tool.data.preferences import SHORTCUT_REGISTRY, prefs  # noqa: E402
from annotation_tool.screens import shortcut_map as sm  # noqa: E402

# ── The rules ─────────────────────────────────────────────────────────────────


def test_case_and_spelling_do_not_make_a_different_key() -> None:
    assert sm.norm("s") == sm.norm("S") == "S"
    assert sm.norm("Return") == "Return"
    assert sm.norm("") == sm.norm(None) == ""
    assert sm.norm("ctrl+z") == sm.norm("Ctrl+Z")


def test_one_action_on_one_key_twice_is_not_a_clash() -> None:
    keymap, clashes = sm.resolve([("dust", "d", sm.DEFAULT), ("dust", "D", sm.ALIAS)])
    assert keymap == {"D": "dust"} and clashes == []


def test_the_key_the_operator_set_wins_and_is_reported() -> None:
    keymap, clashes = sm.resolve([
        ("short_s", "s", sm.DEFAULT),
        ("dust", "s", sm.SET_BY_USER),
    ])
    assert keymap["S"] == "dust"
    assert clashes == [("S", "dust", "short_s")]


def test_a_spare_key_gives_way_quietly() -> None:
    keymap, clashes = sm.resolve([
        ("next_image", "N", sm.ALIAS),
        ("my_defect", "n", sm.SET_BY_USER),
    ])
    assert keymap["N"] == "my_defect" and clashes == []


def test_menu_keys_are_never_taken() -> None:
    keymap, clashes = sm.resolve([("x", "Ctrl+N", sm.SET_BY_USER)])
    assert "Ctrl+N" not in keymap and clashes == [("Ctrl+N", "menu", "x")]


def test_default_thermal_keys_have_no_clash() -> None:
    _, clashes = sm.resolve(sm.thermal_entries(SHORTCUT_REGISTRY, prefs))
    assert clashes == []


def test_settings_check_sees_case_spares_and_fixed_keys() -> None:
    reg = SHORTCUT_REGISTRY
    assert sm.find_conflict("annotate_cell", "S", reg, prefs)[:2] == ("action", "annotate_short_s")
    assert sm.find_conflict("annotate_cell", "n", reg, prefs)[:2] == ("spare", "next_image")
    assert sm.find_conflict("annotate_cell", "m", reg, prefs)[0] == "fixed"
    assert sm.find_conflict("annotate_cell", "Ctrl+Q", reg, prefs)[0] == "fixed"
    assert sm.find_conflict("annotate_cell", "1", reg, prefs) is None  # its own key
    assert sm.find_conflict("annotate_cell", "k", reg, prefs) is None
    el = next(r[0] for r in reg if r[3] == sm.EL_GROUP and r[0] != "el_toggle_grid")
    assert sm.find_conflict(el, "p", reg, prefs)[0] == "fixed"   # EL Module Pass
    assert sm.find_conflict(el, "S", reg, prefs) is None         # thermal keys are another screen


# ── The real screen ───────────────────────────────────────────────────────────

_SLOTS = [
    "_next_image", "_prev_image", "_mark_reviewed", "_unmark_reviewed", "_swap_visual",
    "_save_now", "_toggle_markings", "_undo", "_redo", "_clear_selected", "_scan_anomalies",
    "_scan_hotspot", "_m_key_action", "_copy_selected", "_paste_polygon",
]

# key, modifiers, what it must do
EXPECTED = [
    (Qt.Key_Space, Qt.NoModifier, "_next_image"),
    (Qt.Key_N, Qt.NoModifier, "_next_image"),
    (Qt.Key_Right, Qt.NoModifier, "_next_image"),
    (Qt.Key_PageDown, Qt.NoModifier, "_next_image"),
    (Qt.Key_Left, Qt.NoModifier, "_prev_image"),
    (Qt.Key_A, Qt.NoModifier, "_prev_image"),
    (Qt.Key_PageUp, Qt.NoModifier, "_prev_image"),
    (Qt.Key_Return, Qt.NoModifier, "_mark_reviewed"),
    (Qt.Key_Return, Qt.ShiftModifier, "_unmark_reviewed"),
    (Qt.Key_T, Qt.NoModifier, "_swap_visual"),
    (Qt.Key_S, Qt.ControlModifier, "_save_now"),
    (Qt.Key_Q, Qt.NoModifier, "_toggle_markings"),
    (Qt.Key_Z, Qt.ControlModifier, "_undo"),
    (Qt.Key_Y, Qt.ControlModifier, "_redo"),
    (Qt.Key_Delete, Qt.NoModifier, "_clear_selected"),
    (Qt.Key_P, Qt.NoModifier, "_scan_anomalies"),
    (Qt.Key_O, Qt.NoModifier, "_scan_hotspot"),
    (Qt.Key_M, Qt.NoModifier, "_m_key_action"),
    (Qt.Key_C, Qt.ControlModifier, "_copy_selected"),
    (Qt.Key_V, Qt.ControlModifier, "_paste_polygon"),
    (Qt.Key_1, Qt.NoModifier, "annotate:Cell"),
    (Qt.Key_2, Qt.NoModifier, "annotate:Multi Cell"),
    (Qt.Key_3, Qt.NoModifier, "annotate:Bypass Diode"),
    (Qt.Key_4, Qt.NoModifier, "annotate:Module Offline"),
    (Qt.Key_5, Qt.NoModifier, "annotate:Module Missing"),
    (Qt.Key_6, Qt.NoModifier, "annotate:Partial String Offline"),
    (Qt.Key_7, Qt.NoModifier, "annotate:Physical Damage"),
    (Qt.Key_8, Qt.NoModifier, "annotate:Shading"),
    (Qt.Key_9, Qt.NoModifier, "annotate:Short Circuit"),
    (Qt.Key_0, Qt.NoModifier, "annotate:String Offline"),
    (Qt.Key_S, Qt.NoModifier, "annotate:Short Circuit"),
    (Qt.Key_V, Qt.NoModifier, "annotate:Vegetation"),
    (Qt.Key_D, Qt.NoModifier, "annotate:Dust"),
    (Qt.Key_1, Qt.KeypadModifier, "annotate:Cell"),
]


@pytest.fixture
def screen(monkeypatch, tmp_path: Path):
    import geopandas as gpd
    from PIL import Image
    from shapely.geometry import Polygon

    from annotation_tool.data.project import ProjectState
    from annotation_tool.screens import annotation_screen as AS

    app = QApplication.instance()
    if not isinstance(app, QApplication):
        pytest.skip("needs a widget QApplication (see conftest)")

    hits: list[str] = []
    for name in _SLOTS:
        monkeypatch.setattr(AS.AnnotationScreen, name,
                            lambda self, *a, _n=name, **k: hits.append(_n))
    monkeypatch.setattr(AS.AnnotationScreen, "_annotate_type",
                        lambda self, a: hits.append("annotate:" + a))

    for n in ("a.jpg", "b.jpg"):
        Image.new("RGB", (64, 64)).save(tmp_path / n)
    gdf = gpd.GeoDataFrame({"Rack": ["1"]}, geometry=[Polygon([(0, 0), (0, 1), (1, 1)])],
                           crs="EPSG:4326")
    out = tmp_path / "r.geojson"
    project = ProjectState(
        image_dir=tmp_path, shapefile=tmp_path / "p.shp", dem_path=tmp_path / "d.tif",
        cameras_xml=tmp_path / "c.xml", output_geojson=out,
        session_file=out.with_suffix(".session.json"), gdf=gdf, geoms=gdf.geometry.values,
        image_paths=[tmp_path / "a.jpg", tmp_path / "b.jpg"],
    )
    win = QMainWindow()
    scr = AS.AnnotationScreen(project, parent=win)
    win.setCentralWidget(scr)
    win.resize(1400, 900)
    win.show()
    app.processEvents()
    scr.hits = hits
    yield scr
    scr.stop_workers()
    for w in [scr._worker, *scr._retired_workers]:
        if w is not None:
            w.wait(5000)
    win.close()
    for sid, _l, default, _g in SHORTCUT_REGISTRY:
        if prefs.get(f"shortcut_{sid}") != default:
            prefs.set(f"shortcut_{sid}", default)
    # Delete the window now, while the QApplication is alive: left to Python's
    # shutdown it is destroyed after the app and takes the process down.
    win.deleteLater()
    from PyQt5.QtCore import QCoreApplication, QEvent
    QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
    app.processEvents()


def _press(scr, key, mods=Qt.NoModifier) -> list[str]:
    app = QApplication.instance()
    scr.hits.clear()
    QTest.keyClick(app.focusWidget() or scr, key, mods)
    app.processEvents()
    return list(scr.hits)


def _focus(w) -> None:
    w.setFocus()
    QApplication.instance().processEvents()


@pytest.mark.parametrize("where", ["canvas", "image list", "status filter", "next button", "panel"])
def test_every_key_fires_once_from_anywhere_but_a_text_box(screen, where) -> None:
    if where == "panel":
        screen._panel.load_polygon(shp_index=0, pixel_coords=[], existing_rec=None)
        QApplication.instance().processEvents()  # focus lands on a defect radio button
    else:
        _focus({
            "canvas": screen._canvas,
            "image list": screen._image_list,
            "status filter": screen._image_list._status,
            "next button": screen._navigator._btn_next,
        }[where])
    wrong = []
    for key, mods, want in EXPECTED:
        got = _press(screen, key, mods)
        if got != [want]:
            wrong.append((int(key), int(mods), want, got))
    assert not wrong, wrong


def test_search_box_types_and_esc_or_enter_give_the_keys_back(screen) -> None:
    search = screen._image_list._search
    _focus(search)
    for key in (Qt.Key_N, Qt.Key_1, Qt.Key_S, Qt.Key_Space):
        assert _press(screen, key) == [], "typing in the search box must not run shortcuts"
    assert search.text() == "n1s "
    assert _press(screen, Qt.Key_PageDown) == ["_next_image"]
    assert _press(screen, Qt.Key_Escape) == []
    assert QApplication.instance().focusWidget() is screen._canvas
    assert _press(screen, Qt.Key_N) == ["_next_image"]

    _focus(search)
    assert _press(screen, Qt.Key_Return) == ["_mark_reviewed"]  # stubbed: real one leaves the box


def test_esc_leaves_a_panel_field_and_keys_work_again(screen) -> None:
    screen._panel.load_polygon(shp_index=0, pixel_coords=[], existing_rec=None)
    _focus(screen._panel._ed_rack)
    assert _press(screen, Qt.Key_1) == []  # typed into the field
    assert _press(screen, Qt.Key_Escape) == []
    assert QApplication.instance().focusWidget() is screen._canvas
    assert _press(screen, Qt.Key_1) == ["annotate:Cell"]


def test_rebinding_takes_effect_at_once_and_old_key_is_freed(screen) -> None:
    _focus(screen._canvas)
    prefs.set("shortcut_annotate_dust", "k")
    QApplication.instance().processEvents()
    assert _press(screen, Qt.Key_K) == ["annotate:Dust"]
    assert _press(screen, Qt.Key_D) == []


def test_a_defect_on_a_spare_key_keeps_next_image_on_its_other_keys(screen) -> None:
    _focus(screen._canvas)
    prefs.set("shortcut_annotate_dust", "n")
    QApplication.instance().processEvents()
    assert _press(screen, Qt.Key_N) == ["annotate:Dust"]
    assert _press(screen, Qt.Key_Space) == ["_next_image"]
    assert _press(screen, Qt.Key_Right) == ["_next_image"]


def test_two_defects_on_one_key_still_leave_the_key_working(screen) -> None:
    """Old preference files can hold a clash; it must not kill the key."""
    _focus(screen._canvas)
    prefs.set("shortcut_annotate_dust", "s")  # Short Circuit (s) has S by default
    QApplication.instance().processEvents()
    assert _press(screen, Qt.Key_S) == ["annotate:Dust"]


def test_reset_to_defaults_rebinds_without_a_restart(screen) -> None:
    _focus(screen._canvas)
    prefs.set("shortcut_next_image", "k")
    QApplication.instance().processEvents()
    assert _press(screen, Qt.Key_K) == ["_next_image"]
    prefs.reset_to_defaults()
    QApplication.instance().processEvents()
    assert _press(screen, Qt.Key_K) == []
    assert _press(screen, Qt.Key_Space) == ["_next_image"]


def test_a_new_custom_defect_gets_its_key_without_a_restart(screen) -> None:
    from annotation_tool.data import anomaly_types as at

    _focus(screen._canvas)
    assert at.add_custom_defect("Hot Junction Box")
    try:
        prefs.set(f"shortcut_{at.custom_action_id('Hot Junction Box')}", "j")
        QApplication.instance().processEvents()
        assert _press(screen, Qt.Key_J) == ["annotate:Hot Junction Box"]
    finally:
        at.remove_custom_defect("Hot Junction Box")


def test_el_defect_on_a_fixed_el_key_does_not_kill_it(tmp_path: Path) -> None:
    """An EL defect rebound to P (Module Pass) must leave P on Module Pass, and
    two defects on "w" / "W" must leave the key working for one of them."""
    from PIL import Image

    from annotation_tool.data import el_defects as d
    from annotation_tool.data.el_project import ELProject
    from annotation_tool.screens.el_annotation_screen import ELAnnotationScreen

    if not isinstance(QApplication.instance(), QApplication):
        pytest.skip("needs a widget QApplication (see conftest)")
    for name in ("a.png", "b.png"):
        Image.new("RGB", (90, 90), "black").save(tmp_path / name)
    first, second, third = list(d.DEFECT_TYPES)[:3]
    keys = {x: prefs.get(f"shortcut_{d.action_id(x)}") for x in (first, second, third)}
    try:
        prefs.set(f"shortcut_{d.action_id(first)}", "p")
        prefs.set(f"shortcut_{d.action_id(second)}", "w")
        prefs.set(f"shortcut_{d.action_id(third)}", "W")
        screen = ELAnnotationScreen(ELProject(
            input_folder=tmp_path, output_folder=tmp_path / "out",
            image_files=["a.png", "b.png"], grid_rows=3, grid_cols=3))
        bound = [sm.norm(s.key()) for s in screen._defect_shortcuts]
        assert "P" not in bound, "P stays on Module Pass"
        assert bound.count("W") == 1, "one of the two W defects keeps the key"
        assert len(bound) == len(set(bound)), "no key bound twice"
        screen.deleteLater()
    finally:
        for x, k in keys.items():
            prefs.set(f"shortcut_{d.action_id(x)}", k)
