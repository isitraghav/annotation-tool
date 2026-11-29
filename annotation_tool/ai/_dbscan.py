"""Minimal DBSCAN over 2D points, so the app does not carry scikit-learn.

The app used ``sklearn.cluster.DBSCAN`` in exactly one interactive place -
grouping same-anomaly modules that sit next to each other on the array - on a
few hundred points at a time. scikit-learn (plus the scipy it drags in) is
~200MB of the shipped bundle for that one call, and the general algorithm is
about twenty lines.

This is the textbook DBSCAN with a brute-force O(n^2) neighbour scan. At the
sizes it is used on that is microseconds; ``generate/detect.py`` still uses
scikit-learn's version for the tens-of-thousands-of-detections layout
reconstruction, and that code only ever runs in the `uv run` subprocess.

# ponytail: O(n^2) neighbourhood scan; swap in a grid index if this is ever
# handed more than a few thousand points.
"""

from __future__ import annotations

import numpy as np

NOISE = -1


def dbscan_labels(points: np.ndarray, eps: float, min_samples: int) -> np.ndarray:
    """Cluster (N, 2) ``points``. Returns an (N,) int array of labels.

    Labels are 0-based and contiguous; ``NOISE`` (-1) marks points that are
    neither core points nor reachable from one - the same convention
    scikit-learn uses, so callers are interchangeable.
    """
    pts = np.asarray(points, dtype=float)
    n = len(pts)
    if n == 0:
        return np.empty(0, dtype=int)

    # Squared distances avoid n^2 square roots; eps is squared to match.
    diff = pts[:, None, :] - pts[None, :, :]
    within = (diff * diff).sum(axis=2) <= eps * eps

    # A core point has at least min_samples neighbours counting itself, which
    # is what sklearn means by min_samples.
    is_core = within.sum(axis=1) >= min_samples

    labels = np.full(n, NOISE, dtype=int)
    cluster = 0
    for seed in range(n):
        if labels[seed] != NOISE or not is_core[seed]:
            continue
        # Breadth-first expansion: a border point joins the cluster that
        # reaches it but never extends the frontier itself.
        labels[seed] = cluster
        frontier = [seed]
        while frontier:
            current = frontier.pop()
            for neighbour in np.flatnonzero(within[current]):
                if labels[neighbour] != NOISE:
                    continue
                labels[neighbour] = cluster
                if is_core[neighbour]:
                    frontier.append(int(neighbour))
        cluster += 1
    return labels
