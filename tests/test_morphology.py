"""ai/_morphology must be indistinguishable from the scipy calls it replaced.

hotspot_features.py feeds these into a trained model, so a connectivity or
edge-handling difference would not crash - it would quietly shift every feature
the model was trained on.

The fixture tests below always run. The differential tests need scipy, which
the app itself no longer installs (it is training-only), so they skip where it
is absent and are the real check wherever it is present - CI included.
"""

from __future__ import annotations

import numpy as np
import pytest

from annotation_tool.ai import _morphology as morph


def _ndimage():
    return pytest.importorskip("scipy.ndimage", reason="scipy is training-only")


def _partitions(labels: np.ndarray, count: int):
    """Label numbering is arbitrary; the grouping it induces is not."""
    return sorted(
        tuple(sorted(map(tuple, np.argwhere(labels == i))))
        for i in range(1, count + 1)
    )


# ── fixtures: the cases a naive implementation gets wrong ────────────────────

def test_label_on_empty_mask() -> None:
    labels, count = morph.label(np.zeros((4, 4), dtype=bool))
    assert count == 0
    assert not labels.any()
    assert morph.component_sizes(labels, 0).size == 0
    assert morph.centers_of_mass(labels, 0) == []


def test_diagonal_pixels_are_separate_components() -> None:
    """4-connectivity, matching scipy's default - diagonals do not join."""
    _labels, count = morph.label(np.array([[1, 0], [0, 1]], dtype=bool))
    assert count == 2


def test_u_shape_merges_through_its_base() -> None:
    """What a single-pass scan gets wrong: two arms joined only at the bottom."""
    mask = np.array([
        [1, 0, 1],
        [1, 0, 1],
        [1, 1, 1],
    ], dtype=bool)
    _labels, count = morph.label(mask)
    assert count == 1


def test_labels_are_contiguous_from_one() -> None:
    """Callers index sizes with range(1, count + 1), so gaps would silently
    misalign every per-blob statistic."""
    mask = np.array([
        [1, 0, 1, 0, 1],
        [0, 0, 0, 0, 0],
        [1, 0, 1, 0, 1],
    ], dtype=bool)
    labels, count = morph.label(mask)
    assert sorted(np.unique(labels[labels > 0])) == list(range(1, count + 1))


def test_erosion_removes_border_pixels() -> None:
    """Outside the array counts as background, so a full mask erodes inward."""
    eroded = morph.binary_erosion(np.ones((4, 4), dtype=bool), iterations=1)
    assert eroded.tolist() == [
        [False, False, False, False],
        [False, True, True, False],
        [False, True, True, False],
        [False, False, False, False],
    ]


def test_centroid_of_a_single_block() -> None:
    mask = np.zeros((5, 5), dtype=bool)
    mask[1:4, 2:4] = True
    labels, count = morph.label(mask)
    assert count == 1
    (row, col), = morph.centers_of_mass(labels, count)
    assert (row, col) == pytest.approx((2.0, 2.5))


# ── differential: the same answers scipy gives ──────────────────────────────

@pytest.mark.parametrize("seed", range(25))
def test_label_matches_scipy(seed: int) -> None:
    ndimage = _ndimage()
    rng = np.random.default_rng(seed)
    h, w = rng.integers(3, 25, 2)
    mask = rng.random((h, w)) < rng.uniform(0.1, 0.7)

    ref_labels, ref_n = ndimage.label(mask)
    got_labels, got_n = morph.label(mask)

    assert got_n == ref_n
    assert _partitions(got_labels, got_n) == _partitions(ref_labels, ref_n)


@pytest.mark.parametrize("seed", range(25))
def test_sizes_and_centroids_match_scipy(seed: int) -> None:
    ndimage = _ndimage()
    rng = np.random.default_rng(100 + seed)
    mask = rng.random((20, 18)) < 0.4

    ref_labels, ref_n = ndimage.label(mask)
    got_labels, got_n = morph.label(mask)
    if ref_n == 0:
        pytest.skip("empty mask")

    ref_sizes = ndimage.sum(mask, ref_labels, index=range(1, ref_n + 1))
    assert np.allclose(sorted(ref_sizes),
                       sorted(morph.component_sizes(got_labels, got_n)))

    ref_com = sorted(ndimage.center_of_mass(mask, ref_labels, index=range(1, ref_n + 1)))
    got_com = sorted(morph.centers_of_mass(got_labels, got_n))
    assert np.allclose(np.array(ref_com), np.array(got_com))


@pytest.mark.parametrize("iterations", [1, 2, 3])
@pytest.mark.parametrize("seed", range(10))
def test_dilation_and_erosion_match_scipy(seed: int, iterations: int) -> None:
    ndimage = _ndimage()
    rng = np.random.default_rng(200 + seed)
    mask = rng.random((15, 15)) < 0.35

    assert (morph.binary_dilation(mask, iterations)
            == ndimage.binary_dilation(mask, iterations=iterations)).all()
    assert (morph.binary_erosion(mask, iterations)
            == ndimage.binary_erosion(mask, iterations=iterations)).all()
