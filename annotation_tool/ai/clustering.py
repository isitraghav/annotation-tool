"""Group same-anomaly, spatially-adjacent modules into shared cluster ids.

Anomalies like Vegetation, Shading, Dust and (Partial) String Offline are
physically contiguous — they span a run of neighboring modules rather than
one module in isolation. Left alone, each affected module becomes its own
disconnected AnnotationRecord. This groups them by real-world proximity so
training exports and reported results can treat the group as one extended
defect. Uses the same DBSCAN-on-local-meters approach as generate/detect.py's
multi-image detection fusion, against the app's own small DBSCAN (ai/_dbscan)
rather than scikit-learn - this runs interactively, and the point counts here
are in the hundreds.
"""

from __future__ import annotations

# Anomaly types that are physically contiguous across adjacent modules rather
# than a single-module electrical/physical defect.
CLUSTERABLE_ANOMALIES = frozenset({
    "Vegetation", "Shading", "Dust", "String Offline", "Partial String Offline",
})

# Adjacency threshold in meters — roughly 1-2 module widths/row gaps.
DEFAULT_EPS_M = 3.0
MIN_CLUSTER_SIZE = 2


def _slug(anomaly: str) -> str:
    return anomaly.lower().replace(" ", "_")


def cluster_same_class(
    items: dict[int, tuple[str, tuple[float, float]]],
    eps_m: float = DEFAULT_EPS_M,
    min_size: int = MIN_CLUSTER_SIZE,
) -> dict[int, str]:
    """Group same-anomaly, spatially-adjacent indices into shared cluster ids.

    Args:
        items: {index: (anomaly_name, (lon, lat))}. Entries whose anomaly
               isn't in CLUSTERABLE_ANOMALIES are ignored.
        eps_m: max real-world distance (meters) between cluster neighbors.
        min_size: minimum same-class neighbors to form a cluster.

    Returns {index: cluster_id} only for indices that landed in a group of
    >= min_size same-class neighbors. Isolated indices are omitted (their
    caller should leave cluster_id as None).
    """
    by_anomaly: dict[str, list[int]] = {}
    for idx, (anomaly, _) in items.items():
        if anomaly in CLUSTERABLE_ANOMALIES:
            by_anomaly.setdefault(anomaly, []).append(idx)

    result: dict[int, str] = {}
    for anomaly, indices in by_anomaly.items():
        if len(indices) < min_size:
            continue

        import numpy as np

        from annotation_tool.ai._dbscan import dbscan_labels
        from annotation_tool.ai.geo_utils import lonlat_to_local_meters

        coords = np.array([items[i][1] for i in indices], dtype=float)
        xy_m = lonlat_to_local_meters(coords)
        labels = dbscan_labels(xy_m, eps=eps_m, min_samples=min_size)

        groups: dict[int, list[int]] = {}
        for idx, lab in zip(indices, labels):
            if lab == -1:
                continue
            groups.setdefault(int(lab), []).append(idx)

        for members in groups.values():
            if len(members) < min_size:
                continue
            cluster_id = f"{_slug(anomaly)}_{min(members)}"
            for idx in members:
                result[idx] = cluster_id

    return result
