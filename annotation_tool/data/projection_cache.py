"""Per-image polygon projection cache (disk .npz + in-memory LRU)."""

from __future__ import annotations

import pickle
import threading

from annotation_tool.data.io import atomic_write_bytes
from collections import OrderedDict
from pathlib import Path
from math import cos, radians

from annotation_tool.data.preferences import prefs as _prefs

import numpy as np

DENSIFY = 8  # ring interpolation factor (matches extractor.py)


class ProjectionCache:
    """Cache projected pixel coordinates for each image.

    Results are stored as:
      - In-memory LRU dict (size from preferences)
      - Disk .pkl file per image in <image_dir>/.projection_cache/

    Each cache entry is a tuple of two dicts:
      pixel_dict:   {shp_index: [(u, v), ...]}   (screen pixel coords)
      delta_t_dict: {shp_index: float}            (ΔT in Celsius, may be empty)
    """

    def __init__(self, project):
        self._project = project
        self._cache_dir = project.image_dir / ".projection_cache"
        self._cache_dir.mkdir(exist_ok=True)
        self._memory: OrderedDict[str, tuple[dict, dict]] = OrderedDict()
        # The bench projects the current photo while a pool prefetches its
        # neighbours: one lock for the LRU, and one in-flight marker per photo
        # so the same projection is never computed twice at once.
        self._lock = threading.RLock()
        self._inflight: dict[str, threading.Event] = {}

    def _stamp(self):
        """Snapshot of what changes which pixels a cached projection is valid
        for. Bumping projection_center_pct in Settings must invalidate
        every previously-cached (memory or disk) projection — otherwise the
        new setting silently has no effect on any image visited before the
        change, since get() would keep returning the stale result forever.

        A lens that folds (extractor.fov_r2 below its 0.15 ceiling) adds its
        limit: entries cached before that limit existed hold panels that are
        not in the photo. Other plants' stamps, and so their caches, are
        unchanged."""
        from extractor import fov_r2
        model = getattr(self._project, "model", None)
        limits = {fov_r2(s.k1, s.k2, s.k3) for s in model.sensors.values()} if model else set()
        return (_prefs.get("projection_center_pct"), *sorted(v for v in limits if v < 0.15))

    def get(self, stem: str) -> tuple[dict, dict] | None:
        stamp = self._stamp()
        with self._lock:
            hit = self._memory.get(stem)
            if hit is not None:
                self._memory.move_to_end(stem)
        if hit is not None:
            pixel_dict, delta_t_dict, cached_stamp = hit
            return (pixel_dict, delta_t_dict) if cached_stamp == stamp else None
        disk_path = self._cache_dir / f"{stem}.pkl"
        if disk_path.exists():
            try:
                with open(disk_path, "rb") as f:
                    loaded = pickle.load(f)
                # Legacy on-disk entries (written before the stamp existed)
                # are 2-tuples — treat as unstamped/always-stale so they get
                # recomputed once and rewritten in the current format.
                if len(loaded) == 3:
                    pixel_dict, delta_t_dict, cached_stamp = loaded
                else:
                    pixel_dict, delta_t_dict, cached_stamp = (*loaded, None)
                self._put_memory(stem, pixel_dict, delta_t_dict, cached_stamp)
                return (pixel_dict, delta_t_dict) if cached_stamp == stamp else None
            except Exception:
                disk_path.unlink(missing_ok=True)
        return None

    def put(self, stem: str, pixel_dict: dict, delta_t_dict: dict):
        stamp = self._stamp()
        self._put_memory(stem, pixel_dict, delta_t_dict, stamp)
        disk_path = self._cache_dir / f"{stem}.pkl"
        try:
            atomic_write_bytes(
                disk_path, pickle.dumps((pixel_dict, delta_t_dict, stamp), protocol=4))
        except Exception as exc:  # noqa: BLE001
            # The cache is an optimisation, so a failure must not stop the scan
            # - but silence here reads as "the app is just slow forever", with
            # nothing to point at a full disk or a locked directory.
            print(f"Projection cache write failed for {stem}: {exc}")

    def _put_memory(self, stem: str, pixel_dict: dict, delta_t_dict: dict, stamp: tuple):
        with self._lock:
            self._memory[stem] = (pixel_dict, delta_t_dict, stamp)
            self._memory.move_to_end(stem)
            while len(self._memory) > _prefs.get("cache_size"):
                self._memory.popitem(last=False)

    def is_cached(self, stem: str) -> bool:
        """Cheap check (memory only) used to skip prefetching a photo twice."""
        with self._lock:
            hit = self._memory.get(stem)
        return hit is not None and hit[2] == self._stamp()

    def get_or_compute(self, image_path: Path) -> tuple[dict, dict]:
        """The cached projection, else compute and cache it. Concurrent callers
        for the same photo wait for the one computation instead of repeating it."""
        stem = image_path.stem
        while True:
            hit = self.get(stem)
            if hit is not None:
                return hit
            with self._lock:
                ev = self._inflight.get(stem)
                mine = ev is None
                if mine:
                    ev = self._inflight[stem] = threading.Event()
            if not mine:
                ev.wait()
                continue  # the owner cached it (or failed: then we try ourselves)
            try:
                pixel_dict, delta_t_dict = self.compute(image_path)
                self.put(stem, pixel_dict, delta_t_dict)
                return pixel_dict, delta_t_dict
            finally:
                with self._lock:
                    self._inflight.pop(stem, None)
                ev.set()

    def compute(self, image_path: Path) -> tuple[dict, dict]:
        """Project all visible polygons for image_path. Returns (pixel_dict, delta_t_dict)."""
        project = self._project
        model = project.model
        dem = project.dem
        geoms = project.geoms
        sindex = project.sindex

        from extractor import (
            make_metashape_projector, DemSampler,
            _camera_position_lla, _compute_footprint_bbox, _centroid_in_mask,
        )

        pose = model.cameras.get(image_path.stem) if model else None
        if pose is None:
            return {}, {}

        intr = model.sensors.get(pose.sensor_id)
        if intr is None:
            return {}, {}

        # Use vertical_offset=0.0 to match extractor.py's metashape path (line 659)
        dem_for_image = DemSampler(
            dem.array, dem.transform, dem.nodata, dem.mean_fallback,
            vertical_offset=0.0
        )

        projector = make_metashape_projector(pose, intr, model)
        cam_lat, cam_lon, cam_alt = _camera_position_lla(pose, model)

        footprint = _compute_footprint_bbox(projector, cam_lat, cam_lon, cam_alt, dem_for_image)
        candidate_idx = sindex.query(footprint, predicate="intersects")

        center_frac = _prefs.get("projection_center_pct") / 100.0

        pixel_dict: dict[int, list[tuple[float, float]]] = {}

        for arr_idx in candidate_idx:
            geom = geoms[arr_idx]
            if not _centroid_in_mask(geom, projector, dem_for_image, frac=center_frac):
                continue

            polys = [geom] if geom.geom_type == "Polygon" else list(geom.geoms)
            all_px: list[tuple[float, float]] = []
            for poly in polys:
                px = _densify_ring_to_px(poly.exterior.coords, projector, dem_for_image)
                if px and len(px) >= 3:
                    all_px.extend(px)
                    all_px.append(None)  # sentinel to separate sub-polygons

            if all_px:
                pixel_dict[int(arr_idx)] = all_px

        # ΔT computation (thermal only; requires DJI SDK — graceful fallback)
        delta_t_dict: dict[int, float] = {}
        if getattr(project, "image_type", "thermal") == "thermal":
            try:
                _compute_delta_t(image_path, pixel_dict, delta_t_dict,
                                 getattr(project, "drone_model", "M3T"),
                                 (intr.width, intr.height))
            except Exception as e:
                print(f"delta_t compute failed for {image_path.name}: {e}")

        return pixel_dict, delta_t_dict


def _densify_ring_to_px(ring_coords, projector, dem) -> list[tuple[float, float]] | None:
    """Densify ring and project to pixel coords. Returns None if any vertex is behind camera."""
    pts = list(ring_coords)
    if len(pts) < 2:
        return None
    lons_list, lats_list = [], []
    for i in range(len(pts) - 1):
        x0, y0 = pts[i]
        x1, y1 = pts[i + 1]
        for k in range(DENSIFY):
            t = k / DENSIFY
            lons_list.append(x0 + t * (x1 - x0))
            lats_list.append(y0 + t * (y1 - y0))
    lons_a = np.array(lons_list, dtype=np.float64)
    lats_a = np.array(lats_list, dtype=np.float64)
    hs = dem(lons_a, lats_a)
    u, v, front = projector(lons_a, lats_a, hs)
    if not front.any():
        return None
    if not front.all():
        return None
    return list(zip(u.tolist(), v.tolist()))


_DELTA_T_RES_LOGGED = False
_EMPTY_MASK_LOGGED = False


def _dji_thermal():
    """The repo-root ``dji_thermal`` wrapper (it is not inside the package)."""
    import sys
    ROOT = Path(__file__).parents[2]
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    import dji_thermal
    return dji_thermal


def sdk_available() -> bool:
    """True if the DJI Thermal SDK loaded, i.e. ΔT can be read at all. The
    library is loaded once, at import, so the answer holds for the session."""
    try:
        return _dji_thermal().libdirp is not None
    except Exception:  # noqa: BLE001 - no wrapper means no SDK
        return False


def _compute_delta_t(image_path: Path, pixel_dict: dict, delta_t_dict: dict,
                     drone_model: str = "M3T",
                     intr_wh: tuple[int, int] | None = None):
    """Compute ΔT for each panel the way DJI Thermal Analysis Tool measures a rectangle.

    ΔT = max − min of the raw radiometric temperatures over the panel's
    axis-aligned bounding box in thermal space: no inset, no polygon mask, no
    averaging or percentile baseline.

    intr_wh: (width, height) from cameras.xml intrinsics. When provided and
    different from the thermal array resolution, pixel coords are uniformly
    rescaled into thermal space first.
    """
    thermal = _dji_thermal().get_thermal_array(str(image_path), drone_model)
    H, W = thermal.shape

    import math

    sx, sy = 1.0, 1.0
    if intr_wh is not None and (intr_wh[0], intr_wh[1]) != (W, H):
        sx = W / intr_wh[0]
        sy = H / intr_wh[1]

    global _DELTA_T_RES_LOGGED
    if not _DELTA_T_RES_LOGGED:
        _DELTA_T_RES_LOGGED = True
        intr_str = f"{intr_wh[0]}x{intr_wh[1]}" if intr_wh else "unknown"
        scale_str = f"scaling by ({sx:.3f}, {sy:.3f})" if (sx, sy) != (1.0, 1.0) else "no scaling"
        print(f"delta_t: intr {intr_str} -> thermal {W}x{H}, {scale_str} (drone={drone_model})")

    for shp_idx, coords in pixel_dict.items():
        try:
            pts = [p for p in coords if p is not None]
            if len(pts) < 3:
                continue
            x0 = max(0, int(math.floor(min(p[0] for p in pts) * sx)))
            x1 = min(W - 1, int(math.floor(max(p[0] for p in pts) * sx)))
            y0 = max(0, int(math.floor(min(p[1] for p in pts) * sy)))
            y1 = min(H - 1, int(math.floor(max(p[1] for p in pts) * sy)))
            if x1 < x0 or y1 < y0:
                global _EMPTY_MASK_LOGGED
                if not _EMPTY_MASK_LOGGED:
                    _EMPTY_MASK_LOGGED = True
                    print(f"delta_t: empty box for panel {shp_idx} (thermal {W}x{H}, scale=({sx:.3f},{sy:.3f}))")
                continue
            box = thermal[y0:y1 + 1, x0:x1 + 1].astype(np.float64)
            delta_t_dict[shp_idx] = round(float(box.max() - box.min()), 2)
        except Exception as e:
            print(f"  delta_t panel {shp_idx} failed: {e}")
            continue
