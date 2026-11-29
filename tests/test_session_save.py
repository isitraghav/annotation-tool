"""A save that fails must keep saying so, and shutdown must not drop edits.

Autosave is debounced, so both of these used to lose work quietly: a failed
write emitted one status line that scrolled away and then nothing ever retried,
and closing the window inside the debounce window never flushed at all.
"""

from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("PyQt5")
pytest.importorskip("geopandas")

from PyQt5.QtCore import QCoreApplication  # noqa: E402

from annotation_tool.data.project import AnnotationRecord, ProjectState  # noqa: E402
from annotation_tool.data.session import SessionManager  # noqa: E402


@pytest.fixture(scope="module")
def qt_app():
    return QCoreApplication.instance() or QCoreApplication([])


def _project(tmp_path: Path) -> ProjectState:
    import geopandas as gpd
    from shapely.geometry import Polygon

    gdf = gpd.GeoDataFrame(
        {"Rack": ["1"], "Panel": ["1"], "Module": ["1"]},
        geometry=[Polygon([(0, 0), (0, 1), (1, 1), (1, 0)])],
        crs="EPSG:4326",
    )
    out = tmp_path / "report.geojson"
    return ProjectState(
        image_dir=tmp_path, shapefile=tmp_path / "p.shp", dem_path=tmp_path / "d.tif",
        cameras_xml=tmp_path / "c.xml", output_geojson=out,
        session_file=out.with_suffix(".session.json"),
        gdf=gdf, geoms=gdf.geometry.values,
        annotations={0: AnnotationRecord(
            shp_index=0, anomaly="Cell", rack="1", panel="1", module="1",
            row="1", col="1", image_name="a.jpg", date="", time="", delta_t=1.0,
            longitude=0.5, latitude=0.5, block="", panel_id_full="",
            pixel_coords=[[0, 0], [10, 0], [10, 10]],
        )},
    )


def test_successful_save_clears_the_dirty_flag(qt_app, tmp_path: Path) -> None:
    session = SessionManager(_project(tmp_path), cache=None)
    states: list[tuple[bool, str]] = []
    session.save_state.connect(lambda ok, err: states.append((ok, err)))

    session.mark_dirty()
    session._fast_save()

    assert not session.has_unsaved_changes
    assert states and states[-1][0] is True
    assert (tmp_path / "report.geojson").exists()
    assert (tmp_path / "report.csv").exists()


def test_failed_save_stays_dirty_and_rearms(qt_app, tmp_path: Path) -> None:
    project = _project(tmp_path)
    session = SessionManager(project, cache=None)
    states: list[tuple[bool, str]] = []
    session.save_state.connect(lambda ok, err: states.append((ok, err)))

    # A directory where the report has to go: the write cannot succeed.
    project.output_geojson.mkdir()
    session.mark_dirty()
    session._fast_save()

    assert session.has_unsaved_changes, "a failed save must not report success"
    assert states and states[-1][0] is False
    assert session._fast_save_timer.isActive(), "nothing would ever retry"


def test_recovers_once_the_write_can_land(qt_app, tmp_path: Path) -> None:
    project = _project(tmp_path)
    session = SessionManager(project, cache=None)
    project.output_geojson.mkdir()
    session.mark_dirty()
    session._fast_save()
    assert session.has_unsaved_changes

    project.output_geojson.rmdir()
    session._fast_save()
    assert not session.has_unsaved_changes


def test_debounce_interval_survives_a_retry(qt_app, tmp_path: Path) -> None:
    """The retry restarts the timer with a longer delay; the next ordinary edit
    must go back to the fast debounce rather than inheriting it."""
    from annotation_tool.data.preferences import prefs

    project = _project(tmp_path)
    session = SessionManager(project, cache=None)
    project.output_geojson.mkdir()
    session._fast_save()
    assert session._fast_save_timer.interval() != prefs.get("save_fast_ms")

    project.output_geojson.rmdir()
    session.mark_dirty()
    assert session._fast_save_timer.interval() == prefs.get("save_fast_ms")


def test_save_returns_whether_the_work_landed(qt_app, tmp_path: Path) -> None:
    """closeEvent decides whether to warn the operator on this return value."""
    project = _project(tmp_path)
    session = SessionManager(project, cache=None)
    assert session.save() is True

    project.output_geojson.unlink()
    project.output_geojson.mkdir()
    session.mark_dirty()
    assert session.save() is False
