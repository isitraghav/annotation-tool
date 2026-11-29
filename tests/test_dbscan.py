"""ai/_dbscan must label points the way sklearn's DBSCAN did.

This decides which modules get merged into one reported defect, so a
disagreement here changes what the maintenance crew is sent to fix.
"""

from __future__ import annotations

import numpy as np
import pytest

from annotation_tool.ai._dbscan import NOISE, dbscan_labels


def _partitions(labels: np.ndarray):
    """Cluster ids are arbitrary; the grouping and the noise set are not."""
    clusters = sorted(
        tuple(sorted(np.flatnonzero(labels == c).tolist()))
        for c in sorted(set(labels.tolist()) - {NOISE})
    )
    return clusters, sorted(np.flatnonzero(labels == NOISE).tolist())


def test_empty_input() -> None:
    assert dbscan_labels(np.empty((0, 2)), eps=3.0, min_samples=2).size == 0


def test_two_groups_and_one_outlier() -> None:
    points = np.array([
        [0.0, 0.0], [1.0, 0.0], [0.0, 1.0],     # cluster
        [50.0, 50.0], [51.0, 50.0],             # cluster
        [200.0, 200.0],                         # isolated
    ])
    clusters, noise = _partitions(dbscan_labels(points, eps=3.0, min_samples=2))
    assert clusters == [(0, 1, 2), (3, 4)]
    assert noise == [5]


def test_min_samples_rejects_a_lone_pair() -> None:
    points = np.array([[0.0, 0.0], [1.0, 0.0]])
    labels = dbscan_labels(points, eps=3.0, min_samples=3)
    assert (labels == NOISE).all()


def test_chain_of_points_is_one_cluster() -> None:
    """Density-reachability is transitive: the ends are far apart but joined."""
    points = np.array([[float(i), 0.0] for i in range(10)])
    clusters, noise = _partitions(dbscan_labels(points, eps=1.5, min_samples=2))
    assert clusters == [tuple(range(10))]
    assert noise == []


def test_border_point_joins_without_extending_the_cluster() -> None:
    """A non-core point in reach of a core point belongs to it, but must not
    pull in its own far neighbours - the classic DBSCAN detail to get wrong."""
    points = np.array([
        [0.0, 0.0], [0.4, 0.0], [0.8, 0.0],  # dense: all three are core points
        [1.8, 0.0],                          # border: 2 neighbours, under min
        [2.9, 0.0],                          # 1.1 away, so only the border
    ])                                       # point could ever reach it
    labels = dbscan_labels(points, eps=1.0, min_samples=3)
    assert labels[3] == labels[0]
    assert labels[4] == NOISE


@pytest.mark.parametrize("seed", range(30))
def test_matches_sklearn(seed: int) -> None:
    sklearn_cluster = pytest.importorskip(
        "sklearn.cluster", reason="scikit-learn is training-only")
    rng = np.random.default_rng(seed)
    points = rng.normal(scale=5.0, size=(rng.integers(2, 60), 2))
    eps = float(rng.uniform(0.5, 4.0))
    min_samples = int(rng.integers(2, 5))

    ref = sklearn_cluster.DBSCAN(eps=eps, min_samples=min_samples).fit(points).labels_
    got = dbscan_labels(points, eps=eps, min_samples=min_samples)
    assert _partitions(np.asarray(ref)) == _partitions(got)
