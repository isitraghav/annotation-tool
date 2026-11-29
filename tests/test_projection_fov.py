"""A lens whose distortion polynomial folds must not pull far-away panels into the photo.

Same fixture as annotation_qgis (metashape.check.ts and the proj.rs test), so the three stay in step.
"""

from types import SimpleNamespace

import numpy as np
import pytest

from extractor import CameraPose, Intrinsics, MetashapeModel, fov_r2, lla_to_ecef, make_gps_fallback_projector, make_metashape_projector

LAT, LON, AGL = 13.1, 80.1, 277.0
M_LON = 111320.0 * np.cos(np.radians(LAT))
FOLD = dict(k1=-3.5405, k2=15.0149, k3=-783.1833)
PLAIN = dict(k1=-0.1, k2=0.02, k3=0.0)


def intr(**k):
    return Intrinsics(width=1280, height=1024, f=10034.7, cx=0.0, cy=0.0, b1=0.0, b2=0.0, p1=0.0, p2=0.0, **k)


def nadir(i):
    la, lo = np.radians(LAT), np.radians(LON)
    cam = np.asarray(lla_to_ecef(np.float64(LAT), np.float64(LON), np.float64(AGL)))
    up = cam / np.linalg.norm(cam)
    east = np.array([-np.sin(lo), np.cos(lo), 0.0])
    north = np.array([-np.sin(la) * np.cos(lo), -np.sin(la) * np.sin(lo), np.cos(la)])
    pose = CameraPose(label="x", sensor_id=0, R_cl=np.stack([east, -north, -up], axis=1), t_cl=cam)
    return make_metashape_projector(pose, i, MetashapeModel(R_chunk=np.eye(3), t_chunk=np.zeros(3), s_chunk=1.0, sensors={0: i}, cameras={}))


def test_limit_is_the_fold_or_the_old_ceiling():
    assert fov_r2(**FOLD) == pytest.approx(0.0493, abs=5e-4)
    assert fov_r2(**PLAIN) == 0.15


@pytest.mark.parametrize("make", [nadir, lambda i: make_gps_fallback_projector(LAT, LON, AGL, 0.0, i)])
def test_folded_ground_is_not_in_the_photo(make):
    project = make(intr(**FOLD))
    u, v, front = project(np.array([LON + 86 / M_LON, LON + 17 / M_LON]), np.array([LAT, LAT + 13 / 111320.0]), np.zeros(2))
    assert 0 <= u[0] < 1280 and 0 <= v[0] < 1024, "the fixture must fold into the frame"
    assert not front[0], "86 m away is outside this lens"
    assert front[1], "near the frame corner stays visible"


def test_only_a_folding_lens_invalidates_the_cache(tmp_path):
    from annotation_tool.data.projection_cache import ProjectionCache, _prefs
    cache = lambda **k: ProjectionCache(SimpleNamespace(image_dir=tmp_path, model=SimpleNamespace(sensors={0: intr(**k)})))  # noqa: E731
    old = (_prefs.get("projection_center_pct"),)
    assert cache(**PLAIN)._stamp() == old
    assert cache(**FOLD)._stamp() != old
    assert ProjectionCache(SimpleNamespace(image_dir=tmp_path, model=None))._stamp() == old
