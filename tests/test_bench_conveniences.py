"""Bench conveniences ported from the platform annotation app.

Grouped undo (an AI scan / bulk mark is one Ctrl+Z), the per-photo reviewed
set and its persistence, box selection by coverage, the one-decode photo path,
and the projection cache's single computation under concurrent callers.
"""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path

import pytest

pytest.importorskip("PyQt5")
pytest.importorskip("geopandas")

from PyQt5.QtWidgets import QApplication  # noqa: E402

from annotation_tool.data.project import AnnotationRecord, ProjectState  # noqa: E402
from annotation_tool.data.session import HistoryEntry, SessionManager  # noqa: E402


@pytest.fixture(scope="module")
def qt_app():
    return QApplication.instance() or QApplication([])


def _rec(idx: int, anomaly: str = "Cell", image: str = "a.jpg") -> AnnotationRecord:
    return AnnotationRecord(
        shp_index=idx, anomaly=anomaly, rack="", panel="", module="", row="", col="",
        image_name=image, date="", time="", delta_t=1.0, longitude=0.0, latitude=0.0,
        pixel_coords=[[0, 0], [10, 0], [10, 10]],
    )


def _project(tmp_path: Path) -> ProjectState:
    import geopandas as gpd
    from shapely.geometry import Polygon

    gdf = gpd.GeoDataFrame(
        {"Rack": ["1"] * 3},
        geometry=[Polygon([(i, 0), (i, 1), (i + 1, 1), (i + 1, 0)]) for i in range(3)],
        crs="EPSG:4326",
    )
    out = tmp_path / "report.geojson"
    return ProjectState(
        image_dir=tmp_path, shapefile=tmp_path / "p.shp", dem_path=tmp_path / "d.tif",
        cameras_xml=tmp_path / "c.xml", output_geojson=out,
        session_file=out.with_suffix(".session.json"),
        gdf=gdf, geoms=gdf.geometry.values,
    )


# ── grouped undo ─────────────────────────────────────────────────────────────

def test_a_group_undoes_and_redoes_as_one_step(qt_app, tmp_path: Path) -> None:
    project = _project(tmp_path)
    s = SessionManager(project, cache=None)
    s.push(HistoryEntry(0, None, _rec(0, "Cell")))
    with s.group():
        for i in (1, 2):
            s.push(HistoryEntry(i, None, _rec(i, "Shading")), record_feedback=False)

    undone = s.undo_step()
    assert {e.shp_index for e in undone} == {1, 2}
    assert set(project.annotations) == {0}, "the whole scan goes back at once"

    redone = s.redo_step()
    assert {e.shp_index for e in redone} == {1, 2}
    assert set(project.annotations) == {0, 1, 2}

    s.undo_step()
    s.undo_step()
    assert project.annotations == {}, "the single edit before it is its own step"


def test_group_with_the_same_module_twice_restores_the_oldest_state(qt_app, tmp_path: Path) -> None:
    project = _project(tmp_path)
    s = SessionManager(project, cache=None)
    s.push(HistoryEntry(0, None, _rec(0, "Cell")))
    with s.group():
        s.push(HistoryEntry(0, project.annotations[0], _rec(0, "Shading")))
        s.push(HistoryEntry(0, project.annotations[0], _rec(0, "Vegetation")))
    s.undo_step()
    assert project.annotations[0].anomaly == "Cell"
    s.redo_step()
    assert project.annotations[0].anomaly == "Vegetation"


def test_undo_depth_counts_actions_and_never_splits_a_group(qt_app, tmp_path: Path) -> None:
    from annotation_tool.data.preferences import prefs
    project = _project(tmp_path)
    old = prefs.get("undo_depth")
    prefs.set("undo_depth", 2)
    try:
        s = SessionManager(project, cache=None)
        with s.group():
            for i in range(3):
                s.push(HistoryEntry(i, None, _rec(i)), record_feedback=False)
        s.push(HistoryEntry(0, project.annotations[0], _rec(0, "Shading")))
        s.push(HistoryEntry(1, project.annotations[1], _rec(1, "Shading")))
        # Three actions with depth 2: the whole 3-entry group is dropped, not one entry of it.
        assert [e.group for e in s._undo_stack].count(None) == 2
        assert len(s._undo_stack) == 2
    finally:
        prefs.set("undo_depth", old)


# ── reviewed photos ──────────────────────────────────────────────────────────

def test_reviewed_photos_are_saved_and_resumed(qt_app, tmp_path: Path) -> None:
    project = _project(tmp_path)
    s = SessionManager(project, cache=None)
    assert s.set_reviewed("a.jpg") is True
    assert s.set_reviewed("a.jpg") is False, "no change, no dirty flag churn"
    s._fast_save()
    data = json.loads(project.session_file.read_text())
    assert data["reviewed"] == ["a.jpg"]

    fresh = _project(tmp_path)
    SessionManager(fresh, cache=None).load_session(project.session_file)
    assert fresh.reviewed == {"a.jpg"}


def test_old_session_files_without_reviewed_still_load(qt_app, tmp_path: Path) -> None:
    project = _project(tmp_path)
    project.session_file.write_text(json.dumps({"annotations": {}, "last_image_idx": 0}))
    assert SessionManager(project, cache=None).load_session(project.session_file)
    assert project.reviewed == set()


# ── box selection ────────────────────────────────────────────────────────────

def test_box_selects_outlines_it_covers_by_at_least_one_percent(qt_app) -> None:
    from PyQt5.QtCore import QRectF
    from annotation_tool.canvas.image_canvas import ImageCanvas

    canvas = ImageCanvas()
    canvas.populate_polygons({
        1: [[0, 0], [100, 0], [100, 100], [0, 100]],
        2: [[200, 0], [300, 0], [300, 100], [200, 100]],
        3: [[400, 0], [500, 0], [500, 100], [400, 100]],
    }, {})
    got = []
    canvas.multi_selection_changed.connect(lambda ids: got.append(list(ids)))

    # Covers all of #1, 5 % of #2 (>= 1 %), none of #3.
    picked = canvas._polygons_in(QRectF(-10, -10, 215, 120))
    assert sorted(picked) == [1, 2]
    # 0.5 % of #2 only: below the threshold.
    assert canvas._polygons_in(QRectF(299.5, 0, 10, 100)) == []

    canvas.set_multi_selected(picked)
    assert sorted(canvas.get_multi_selected()) == [1, 2]
    canvas.set_multi_selected([3], additive=True)
    assert sorted(canvas.get_multi_selected()) == [1, 2, 3]
    assert got[-1] and sorted(got[-1]) == [1, 2, 3]


# ── photo decode ─────────────────────────────────────────────────────────────

def test_photo_decodes_straight_to_pixels_and_prefetch_fills_the_cache(qt_app, tmp_path: Path) -> None:
    from PIL import Image
    from annotation_tool.canvas import image_canvas as ic

    path = tmp_path / "DJI_0001_T.JPG"
    Image.new("RGB", (64, 48), (200, 10, 10)).save(path, quality=100)

    img = ic._decode_qimage(path)
    assert img is not None and (img.width(), img.height()) == (64, 48)
    c = img.pixelColor(10, 10)
    assert c.red() > 180 and c.green() < 40, "pixels come through unchanged (no JPEG re-encode)"

    ic.prefetch_photos([path])
    key = ic._cache_key(path, False)
    for _ in range(100):
        with ic._qimage_lock:
            if key in ic._qimage_cache:
                break
        time.sleep(0.02)
    with ic._qimage_lock:
        assert key in ic._qimage_cache
    px = ic._load_pixmap(path)
    assert (px.width(), px.height()) == (64, 48)


# ── projection cache ─────────────────────────────────────────────────────────

def test_concurrent_projection_of_one_photo_computes_once(tmp_path: Path) -> None:
    from annotation_tool.data.projection_cache import ProjectionCache

    class _P:
        image_dir = tmp_path
        model = None

    cache = ProjectionCache(_P())
    calls = []

    def slow_compute(path):
        calls.append(path.stem)
        time.sleep(0.2)
        return {1: [[0, 0], [1, 0], [1, 1]]}, {1: 2.5}

    cache.compute = slow_compute
    out = []
    threads = [threading.Thread(target=lambda: out.append(cache.get_or_compute(tmp_path / "x.jpg")))
               for _ in range(3)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert calls == ["x"]
    assert len(out) == 3 and all(o[1] == {1: 2.5} for o in out)
    assert cache.is_cached("x")
