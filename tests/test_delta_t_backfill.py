"""Faults saved without ΔT get it recalculated, without touching anything else.

When the DJI SDK failed to load (pc2: libdirp.dll missing), every fault marked
was saved with ΔT 0 and nothing went back for it. The backfill must fill those
in, leave real values and operator edits alone, and stop retrying what it
cannot measure.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("PyQt5")
pytest.importorskip("geopandas")

from PyQt5.QtCore import QCoreApplication, QEventLoop, QTimer  # noqa: E402

import dji_thermal  # noqa: E402
from annotation_tool.data.project import AnnotationRecord, ProjectState  # noqa: E402
from annotation_tool.data.session import SessionManager  # noqa: E402
from annotation_tool.workers import delta_t_backfill as bf  # noqa: E402

BOX = [(2, 2), (6, 2), (6, 6), (2, 6)]  # thermal[2:7, 2:7]


@pytest.fixture(scope="module")
def qt_app():
    return QCoreApplication.instance() or QCoreApplication([])


@pytest.fixture
def thermal(monkeypatch):
    """A fake radiometric read: 20 °C everywhere, a 31.5 °C hotspot at (4, 4)."""
    arr = np.full((16, 16), 20.0, dtype=np.float32)
    arr[4, 4] = 31.5
    reads: list[str] = []

    def fake(path, drone_model="M3T"):
        reads.append(Path(path).name)
        if Path(path).name == "broken.jpg":
            raise RuntimeError("not a radiometric JPEG")
        return arr

    monkeypatch.setattr(dji_thermal, "get_thermal_array", fake)
    monkeypatch.setattr(bf, "sdk_available", lambda: True)
    return reads


def _rec(idx: int, image: str, delta_t, coords=BOX) -> AnnotationRecord:
    return AnnotationRecord(
        shp_index=idx, anomaly="Cell", rack="1", panel="1", module=str(idx),
        row="1", col="1", image_name=image, date="", time="", delta_t=delta_t,
        longitude=0.0, latitude=0.0, pixel_coords=list(coords) if coords else [],
    )


def _project(tmp_path: Path, annotations: dict) -> ProjectState:
    out = tmp_path / "report.geojson"
    return ProjectState(
        image_dir=tmp_path, shapefile=tmp_path / "p.shp", dem_path=tmp_path / "d.tif",
        cameras_xml=tmp_path / "c.xml", output_geojson=out,
        session_file=out.with_suffix(".session.json"),
        image_paths=[tmp_path / n for n in ("a.jpg", "b.jpg", "broken.jpg")],
        annotations=annotations,
    )


def _run_pass(backfill: bf.DeltaTBackfill, timeout_ms: int = 5000) -> tuple[int, int]:
    """request() and spin the event loop until the pass reports back."""
    result: list[tuple[int, int]] = []
    loop = QEventLoop()
    backfill.pass_done.connect(lambda f, left: (result.append((f, left)), loop.quit()))
    QTimer.singleShot(timeout_ms, loop.quit)
    backfill.request()
    loop.exec_()
    backfill.pass_done.disconnect()
    assert result, "the backfill never finished a pass"
    return result[-1]


def test_zero_and_none_count_as_missing() -> None:
    for v in (None, 0, 0.0, "", "None", float("nan")):
        assert bf.delta_t_missing(v), v
    for v in (0.01, 3.2, "4.5", -1.0):
        assert not bf.delta_t_missing(v), v


def test_fills_missing_and_leaves_measured_values(qt_app, thermal, tmp_path) -> None:
    project = _project(tmp_path, {
        1: _rec(1, "a.jpg", 0.0),      # saved while the SDK was down
        2: _rec(2, "a.jpg", None),     # AI scan with no ΔT
        3: _rec(3, "b.jpg", 7.25),     # measured: must not change
        4: _rec(4, "gone.jpg", 0.0),   # photo not in this folder
    })
    session = SessionManager(project, cache=None)
    backfill = bf.DeltaTBackfill(project, None, session)

    filled, left = _run_pass(backfill)

    assert project.annotations[1].delta_t == pytest.approx(11.5)
    assert project.annotations[2].delta_t == pytest.approx(11.5)
    assert project.annotations[3].delta_t == 7.25
    assert project.annotations[4].delta_t == 0.0
    assert (filled, left) == (2, 1)
    assert thermal == ["a.jpg"], "one decode per photo, and only photos that need it"
    assert session.has_unsaved_changes, "the recovered values have to be saved"
    backfill.stop()


def test_what_cannot_be_measured_is_not_retried(qt_app, thermal, tmp_path) -> None:
    project = _project(tmp_path, {
        1: _rec(1, "broken.jpg", 0.0),
        2: _rec(2, "b.jpg", 0.0, coords=[(40, 40), (50, 40), (50, 50)]),  # off the frame
    })
    session = SessionManager(project, cache=None)
    backfill = bf.DeltaTBackfill(project, None, session)

    assert _run_pass(backfill) == (0, 2)
    reads = len(thermal)

    # Another change elsewhere re-checks, but does not decode the same photos again.
    backfill._start()
    assert not backfill.running
    assert len(thermal) == reads

    # Moving the polygon onto the frame makes it worth another try.
    project.annotations[2].pixel_coords = list(BOX)
    assert _run_pass(backfill) == (1, 1)
    assert project.annotations[2].delta_t == pytest.approx(11.5)
    backfill.stop()


def test_operator_edit_during_a_pass_wins(qt_app, thermal, tmp_path) -> None:
    """A value computed for a record the operator changed meanwhile is dropped."""
    project = _project(tmp_path, {1: _rec(1, "a.jpg", 0.0)})
    session = SessionManager(project, cache=None)
    backfill = bf.DeltaTBackfill(project, None, session)
    backfill._sdk = True
    backfill._collect()  # snapshot taken with the original polygon...

    project.annotations[1].delta_t = 2.0  # ...then the operator types an override
    backfill._on_image_done("a.jpg", {1: 11.5})
    assert project.annotations[1].delta_t == 2.0

    project.annotations[1].delta_t = 0.0
    backfill._collect()
    project.annotations[1].pixel_coords = [(0, 0), (1, 0), (1, 1)]  # polygon moved
    backfill._on_image_done("a.jpg", {1: 11.5})
    assert project.annotations[1].delta_t == 0.0, "value was for the old polygon"
    backfill.stop()


def test_without_sdk_it_does_nothing(qt_app, monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(bf, "sdk_available", lambda: False)
    project = _project(tmp_path, {1: _rec(1, "a.jpg", 0.0)})
    session = SessionManager(project, cache=None)
    backfill = bf.DeltaTBackfill(project, None, session)
    backfill._start()
    assert not backfill.running
    assert project.annotations[1].delta_t == 0.0
    assert not session.has_unsaved_changes


def test_visual_projects_are_left_alone(qt_app, thermal, tmp_path) -> None:
    project = _project(tmp_path, {1: _rec(1, "a.jpg", 0.0)})
    project.image_type = "visual"
    backfill = bf.DeltaTBackfill(project, None, SessionManager(project, cache=None))
    backfill._start()
    assert not backfill.running and thermal == []


def test_stop_mid_pass_writes_nothing_more(qt_app, thermal, tmp_path) -> None:
    project = _project(tmp_path, {1: _rec(1, "a.jpg", 0.0), 2: _rec(2, "b.jpg", 0.0)})
    session = SessionManager(project, cache=None)
    backfill = bf.DeltaTBackfill(project, None, session)
    backfill._start()
    backfill.stop()
    QCoreApplication.processEvents()  # deliver anything the worker queued
    assert not backfill.running
    for r in project.annotations.values():
        assert r.delta_t == 0.0
