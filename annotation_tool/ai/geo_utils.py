"""Tiny lon/lat <-> local-meters helper shared by every DBSCAN-on-real-world-
distance clustering step in the app (module-view fusion in generate/detect.py,
anomaly clustering in ai/clustering.py). Kept dependency-light (numpy only)
so importing it doesn't pull in anything heavier.
"""

from __future__ import annotations

import numpy as np

M_PER_DEG = 111320.0


def lonlat_to_local_meters(coords: np.ndarray) -> np.ndarray:
    """Project an (N, 2) array of [lon, lat] points to local flat-earth
    meters, centered on nothing in particular — only relative distances
    between points in the same call are meaningful (e.g. as DBSCAN input),
    not absolute position. Longitude is scaled by cos(mean latitude) to
    account for meridians converging away from the equator.
    """
    latc = np.radians(coords[:, 1].mean())
    scale = np.array([M_PER_DEG * np.cos(latc), M_PER_DEG])
    return coords * scale
