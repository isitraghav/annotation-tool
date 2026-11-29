"""Extract classifier crops straight from a georeferenced pmtiles orthomosaic + geojson report.

For sites where only a delivered thermal-ortho pmtiles + anomaly geojson exist (no
per-image drone photos + camera poses to project through), this reprojects each
geojson polygon directly into the pmtiles' Web Mercator tile-pixel space and crops
it via the same canonical ``crop_module_rgb`` used everywhere else, so the output
folder-crop dataset (``<out>/<ClassName>/*.jpg``) drops straight into
``ai.dataset.build_classify_dataset`` alongside any other source.

Tiles are colorized thermal (RGBA/webp), not raw grayscale — converted to 'L' on
decode so the pixel distribution matches drone-photo-sourced crops.
"""

from __future__ import annotations

import io
import json
import math
import random
import threading
from collections import OrderedDict
from pathlib import Path

import numpy as np
from PIL import Image

from annotation_tool.ai import classes
from annotation_tool.ai.preprocess import PAD, DIM_BG, crop_module, crop_module_rgb

TILE_SIZE = 256

try:
    # OpenCV defaults to its own internal thread pool (TBB/OpenMP) per call. With
    # extraction already parallelized across a Python ThreadPoolExecutor, every
    # worker thread's cv2 call additionally spawns OpenCV's own worker threads —
    # e.g. 8 Python threads x 8 cv2-internal threads on an 8-core box — and that
    # double layer of threading caused real multi-minute stalls (confirmed: CPU
    # time kept climbing while zero new crops completed) during extraction runs.
    # Single-threaded cv2 calls, parallelized only at the Python level, is correct.
    import cv2
    cv2.setNumThreads(1)
except ImportError:
    pass


def _lonlat_to_px(lon: float, lat: float, zoom: int) -> tuple[float, float]:
    """Web Mercator lon/lat -> global pixel coords at `zoom` (standard XYZ tiling)."""
    n = 2 ** zoom
    x = (lon + 180.0) / 360.0 * n * TILE_SIZE
    lat_rad = math.radians(max(min(lat, 85.05112878), -85.05112878))
    y = (1.0 - math.log(math.tan(lat_rad) + 1.0 / math.cos(lat_rad)) / math.pi) / 2.0 * n * TILE_SIZE
    return x, y


def _px_to_lonlat(x: float, y: float, zoom: int) -> tuple[float, float]:
    """Inverse of _lonlat_to_px -- global pixel coords at `zoom` -> Web Mercator lon/lat.

    Used by inference (detect_pmtiles.py): a trained detector finds panels
    in chip pixel space, and those pixels need to become real lon/lat before
    they mean anything as a shapefile -- exact algebraic inverse of the
    standard XYZ tiling formula, no iteration needed (unlike the camera-model
    pixel->world path in generate/cam_model.py, which has to invert lens
    distortion + intersect a DEM).
    """
    n = 2 ** zoom
    lon = x / (n * TILE_SIZE) * 360.0 - 180.0
    y_frac = y / (n * TILE_SIZE)
    lat_rad = math.atan(math.sinh(math.pi * (1.0 - 2.0 * y_frac)))
    lat = math.degrees(lat_rad)
    return lon, lat


class PMTilesOrtho:
    """One or more pmtiles files treated as a single logical ortho.

    Multiple paths let a source that's sharded into parts (e.g. a visual
    orthomosaic split into lat-band files because of a size/tile-count limit)
    be addressed as one archive: bounds are the union of all parts, and a tile
    is looked up by trying each part in turn (Web Mercator z/x/y addressing is
    global, so exactly one part — if any — has a given tile).
    """

    def __init__(self, paths: Path | list[Path], color: bool = False):
        from pmtiles.reader import Reader, MmapSource
        if isinstance(paths, (str, Path)):
            paths = [paths]
        self._color = color
        self._files = []
        self._readers = []
        self._bounds: list[tuple[float, float, float, float]] = []
        min_zooms, max_zooms = [], []
        for p in paths:
            f = open(Path(p), "rb")
            r = Reader(MmapSource(f))
            h = r.header()
            self._files.append(f)
            self._readers.append(r)
            self._bounds.append((
                h["min_lon_e7"] / 1e7, h["min_lat_e7"] / 1e7,
                h["max_lon_e7"] / 1e7, h["max_lat_e7"] / 1e7,
            ))
            min_zooms.append(h["min_zoom"])
            max_zooms.append(h["max_zoom"])
        self.min_lon = min(b[0] for b in self._bounds)
        self.min_lat = min(b[1] for b in self._bounds)
        self.max_lon = max(b[2] for b in self._bounds)
        self.max_lat = max(b[3] for b in self._bounds)
        self.min_zoom = min(min_zooms)
        self.max_zoom = max(max_zooms)
        # FIFO-bounded: an unbounded cache here grew without limit over a long
        # extraction run (thousands of distinct z22 tiles across two thermal
        # archives + a 12-part visual mega-archive) and on this machine's tight
        # memory budget (3.3GB free out of 7.7GB total) that self-inflicted
        # memory pressure caused progressively worse OS-level paging/thrashing
        # as a run went on — confirmed via climbing process WorkingSet while
        # throughput degraded. Each 256x256 uint8 tile is 64KB, so this caps
        # each PMTilesOrtho instance at ~256MB.
        self._cache: "OrderedDict[tuple[int, int, int], np.ndarray | None]" = OrderedDict()
        self._cache_max = 4000
        self._lock = threading.Lock()

    def contains(self, lon: float, lat: float) -> bool:
        return any(
            blo <= lon <= bhi and bla <= lat <= bha
            for blo, bla, bhi, bha in self._bounds
        )

    def _raw_tile(self, z: int, x: int, y: int) -> np.ndarray | None:
        """Decoded tile pixels straight from the archive, no fallback. Cached.

        The whole fetch — not just the cache read/write — holds the lock.
        A single `pmtiles.reader.Reader.get()` call touching a shared mmap
        isn't documented as thread-safe, and concurrent calls from multiple
        worker threads reproduced a deterministic hang partway through a real
        extraction run every time, while a fully single-threaded pass over the
        exact same 2174 features never hung once. Serializing all reads here
        trades some raw I/O parallelism for correctness — decode of a single
        256x256 tile is fast (<10ms warm) so this isn't the bottleneck.
        """
        key = (z, x, y)
        with self._lock:
            if key in self._cache:
                return self._cache[key]
            arr = None
            for reader in self._readers:
                data = reader.get(z, x, y)
                if data is not None:
                    mode = "RGB" if self._color else "L"
                    arr = np.asarray(Image.open(io.BytesIO(data)).convert(mode))
                    break
            self._cache[key] = arr
            if len(self._cache) > self._cache_max:
                self._cache.popitem(last=False)  # evict oldest (FIFO)
        return arr

    def _tile_gray(self, z: int, x: int, y: int) -> np.ndarray | None:
        """Tile at (z, x, y), overzooming from the nearest ancestor when this
        exact tile is missing — this archive is a sparse pyramid (~22k tiles
        total across z10-22), so most locations have no z22 tile and would
        otherwise be silently dropped. Falls back to whatever coarser zoom
        actually has data, upscaled (nearest) to TILE_SIZE.
        """
        arr = self._raw_tile(z, x, y)
        if arr is not None or z <= self.min_zoom:
            return arr
        parent = self._tile_gray(z - 1, x // 2, y // 2)
        if parent is None:
            return None
        half = TILE_SIZE // 2
        qx, qy = x % 2, y % 2
        sub = parent[qy * half:(qy + 1) * half, qx * half:(qx + 1) * half]
        return np.asarray(
            Image.fromarray(sub).resize((TILE_SIZE, TILE_SIZE), Image.NEAREST)
        )  # Image.fromarray handles both 2D (grayscale) and HxWx3 (color) input

    def mosaic_crop(
        self, px_bbox: tuple[float, float, float, float], zoom: int
    ) -> tuple[np.ndarray, float, float] | None:
        """Stitch just the tiles covering `px_bbox` (global pixel space at `zoom`).

        Returns (gray_canvas, origin_x, origin_y) in that same pixel space, or
        None if none of the covering tiles exist.
        """
        xmin, ymin, xmax, ymax = px_bbox
        tx0, ty0 = int(xmin // TILE_SIZE), int(ymin // TILE_SIZE)
        tx1, ty1 = int(xmax // TILE_SIZE), int(ymax // TILE_SIZE)
        shape = ((ty1 - ty0 + 1) * TILE_SIZE, (tx1 - tx0 + 1) * TILE_SIZE)
        if self._color:
            shape = shape + (3,)
        canvas = np.zeros(shape, dtype=np.uint8)
        any_tile = False
        for ty in range(ty0, ty1 + 1):
            for tx in range(tx0, tx1 + 1):
                tile = self._tile_gray(zoom, tx, ty)
                if tile is None:
                    continue
                any_tile = True
                oy, ox = (ty - ty0) * TILE_SIZE, (tx - tx0) * TILE_SIZE
                canvas[oy:oy + TILE_SIZE, ox:ox + TILE_SIZE] = tile
        if not any_tile:
            return None
        return canvas, float(tx0 * TILE_SIZE), float(ty0 * TILE_SIZE)

    def close(self):
        for f in self._files:
            f.close()


def _feature_lonlat_ring(feature: dict) -> list[tuple[float, float]] | None:
    """First exterior ring of a Polygon/MultiPolygon feature as [(lon, lat), ...]."""
    geom = feature.get("geometry") or {}
    coords = geom.get("coordinates")
    if not coords:
        return None
    gtype = geom.get("type")
    try:
        if gtype == "MultiPolygon":
            ring = coords[0][0]
        elif gtype == "Polygon":
            ring = coords[0]
        else:
            return None
        return [(float(p[0]), float(p[1])) for p in ring]
    except (IndexError, TypeError, ValueError):
        return None


def _snap_to_panel(
    canvas: np.ndarray, poly_local: list, search_pad: int = 15, min_score: float = 0.55,
) -> list:
    """Nudge a module polygon onto the nearest strong rectangular edge nearby.

    Projected geojson polygons can drift a bit off the real panel edge. A
    panel is a strong, distinctive rectangle in both thermal and visual tiles
    (sharp panel-vs-background contrast), so this looks for the best-matching
    rectangle in a small window around the polygon's current position and
    translates (never resizes/rotates) the polygon to center on it.

    Only ever *shifts* — it can't invent geometry that isn't there — and backs
    off to the original polygon whenever no confident match is found or the
    match would move it further than a plausible drift, so a false detection
    can't yank a correctly-placed polygon away from its real position.
    """
    import cv2

    xs = [p[0] for p in poly_local]
    ys = [p[1] for p in poly_local]
    x0, y0, x1, y1 = min(xs), min(ys), max(xs), max(ys)
    w, h = x1 - x0, y1 - y0
    if w < 4 or h < 4:
        return poly_local

    wx0, wy0 = max(0, int(x0 - search_pad)), max(0, int(y0 - search_pad))
    wx1 = min(canvas.shape[1], int(x1 + search_pad))
    wy1 = min(canvas.shape[0], int(y1 + search_pad))
    window = canvas[wy0:wy1, wx0:wx1]
    if window.size == 0:
        return poly_local

    edges = cv2.Canny(window, 40, 120)
    # RETR_EXTERNAL (outer contours only, no nested fragments) + a hard cap:
    # messy/textured backgrounds (soil, gravel, vegetation) can blow Canny up
    # into thousands of tiny noisy contours where a clean panel edge would
    # give a handful — each one costs a cv2.contourArea/minAreaRect call, and
    # this loop crawled to ~50x slower per-crop on such areas (0.3/min vs the
    # ~15/min a clean panel-edge crop takes) before this cap was added.
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if len(contours) > 200:
        return poly_local  # too noisy to trust any match here
    target_area = w * h
    target_aspect = max(w, h) / max(1.0, min(w, h))

    best_center, best_score = None, 0.0
    for c in contours:
        area = cv2.contourArea(c)
        if area < 0.3 * target_area or area > 3.0 * target_area:
            continue
        (cx, cy), (rw, rh), _angle = cv2.minAreaRect(c)
        if rw < 4 or rh < 4:
            continue
        aspect = max(rw, rh) / max(1.0, min(rw, rh))
        aspect_score = 1.0 - min(1.0, abs(aspect - target_aspect) / target_aspect)
        area_score = 1.0 - min(1.0, abs(area - target_area) / target_area)
        score = 0.5 * aspect_score + 0.5 * area_score
        if score > best_score:
            best_score, best_center = score, (cx + wx0, cy + wy0)

    if best_center is None or best_score < min_score:
        return poly_local

    cx0, cy0 = x0 + w / 2, y0 + h / 2
    dx, dy = best_center[0] - cx0, best_center[1] - cy0
    if (dx * dx + dy * dy) ** 0.5 > 0.6 * max(w, h):
        return poly_local  # implausibly large jump — don't trust it
    return [[px + dx, py + dy] for px, py in poly_local]


def _fused_crop(
    t_canvas: np.ndarray, v_canvas: np.ndarray | None, poly_local: list,
) -> "Image.Image | None":
    """Channel-packed thermal+visual crop: R=thermal, G=visual, B=blend.

    Falls back to thermal-replicated-to-RGB (the original single-modality
    behavior) when no visual coverage exists at this location, so mixed
    thermal-only/thermal+visual sites both work. Goes through the same
    canonical crop_module used everywhere else — crop_module is mode-agnostic
    (crop/mask/composite all operate per-band), so an RGB input frame gets the
    identical bbox+pad+square+background-dim treatment as a thermal-only 'L'
    frame, just with three source bands instead of one.
    """
    if v_canvas is None:
        return crop_module_rgb(Image.fromarray(t_canvas, mode="L"), poly_local)
    if v_canvas.shape != t_canvas.shape:
        return crop_module_rgb(Image.fromarray(t_canvas, mode="L"), poly_local)
    blend = ((t_canvas.astype(np.uint16) + v_canvas.astype(np.uint16)) // 2).astype(np.uint8)
    fused = Image.merge("RGB", (
        Image.fromarray(t_canvas), Image.fromarray(v_canvas), Image.fromarray(blend),
    ))
    return crop_module(fused, poly_local, PAD, DIM_BG)


def _subdivide_string(
    ring: list[tuple[float, float]], module_lon: float, module_lat: float,
    max_samples: int = 8,
) -> list[list[tuple[float, float]]]:
    """Split a string-spanning polygon into module-scale boxes along its length.

    Assumes a roughly horizontal run (true for this site's rack layout); each
    sub-box is sized like a real module (fixes the scale-mismatch bug — string
    anomalies were getting one giant bbox squeezed to the same input size as a
    tight single-module crop) and centered on the ring's lat midpoint.

    Capped at `max_samples` evenly-spaced positions across the full string
    regardless of how many module-widths it actually spans — a 30-module string
    would otherwise emit 30 sub-crops per feature and make that one class
    massively over-represented (this site's String_Offline: 265 features would
    become ~7000+ crops).
    """
    lons = [p[0] for p in ring]
    lats = [p[1] for p in ring]
    lon_min, lon_max = min(lons), max(lons)
    lat_c = (min(lats) + max(lats)) / 2
    span = lon_max - lon_min
    n_modules = max(1, round(span / module_lon))
    n = min(max_samples, n_modules)
    half_lon, half_lat = module_lon / 2, module_lat / 2
    # Evenly space `n` sample centers across the full span (not one per module
    # pitch) so a long string is covered end-to-end even when capped.
    step = span / n
    boxes = []
    for i in range(n):
        cx = lon_min + step * (i + 0.5)
        boxes.append([
            (cx - half_lon, lat_c - half_lat), (cx + half_lon, lat_c - half_lat),
            (cx + half_lon, lat_c + half_lat), (cx - half_lon, lat_c + half_lat),
        ])
    return boxes


def _crop_and_save(
    ortho: PMTilesOrtho,
    visual_ortho: "PMTilesOrtho | None",
    ring: list[tuple[float, float]],
    zoom: int,
    dst: Path,
    snap: bool = True,
) -> bool:
    import time
    _t0 = time.perf_counter()

    def _mark(stage):
        dt = time.perf_counter() - _t0
        if dt > 2.0:
            print(f"[slow] {stage}: {dt:.1f}s dst={dst.name}", flush=True)

    pts_px = [_lonlat_to_px(lon, lat, zoom) for lon, lat in ring]
    xs = [p[0] for p in pts_px]
    ys = [p[1] for p in pts_px]
    pad = 10
    bbox = (min(xs) - pad, min(ys) - pad, max(xs) + pad, max(ys) + pad)
    result = ortho.mosaic_crop(bbox, zoom)
    _mark("thermal mosaic_crop")
    if result is None:
        return False
    canvas, ox, oy = result
    poly_local = [[x - ox, y - oy] for x, y in pts_px]

    # Tiles the pmtiles archive doesn't have decode to nothing and are left as
    # the canvas's zero-initialized fill (see PMTilesOrtho.mosaic_crop) — a
    # point that lands in one of these gaps (common for randomly-scattered
    # synthetic Normal boxes) still passes the bounds check but produces a
    # solid-black, contentless crop. Reject it here rather than saving bogus
    # training data — checked over the polygon's own footprint, not the
    # padded canvas, since real data can exist at the padding edges while the
    # feature itself sits on a gap.
    lxs = [p[0] for p in poly_local]
    lys = [p[1] for p in poly_local]
    px0, py0 = max(0, int(min(lxs))), max(0, int(min(lys)))
    px1, py1 = min(canvas.shape[1], int(max(lxs)) + 1), min(canvas.shape[0], int(max(lys)) + 1)
    region = canvas[py0:py1, px0:px1]
    if region.size == 0 or (region == 0).mean() > 0.6:
        return False

    v_canvas = None
    if visual_ortho is not None:
        v_result = visual_ortho.mosaic_crop(bbox, zoom)
        _mark("visual mosaic_crop")
        if v_result is not None:
            v_canvas = v_result[0]  # same bbox+zoom => identical origin as `ortho`

    if snap:
        try:
            poly_local = _snap_to_panel(v_canvas if v_canvas is not None else canvas, poly_local)
            _mark("snap")
        except Exception:
            pass  # edge detection is a best-effort refinement, never fatal

    out = _fused_crop(canvas, v_canvas, poly_local)
    _mark("fused_crop")
    if out is None:
        return False
    dst.parent.mkdir(parents=True, exist_ok=True)
    out.save(dst, quality=95)
    return True


def build_from_pmtiles(
    geojson_path: Path,
    pmtiles_paths: list[Path],
    out_dir: Path,
    visual_pmtiles_paths: list[Path] | None = None,
    zoom: int | None = None,
    normal_count: int | None = None,
    seed: int = 42,
    max_workers: int = 16,
    snap: bool = True,
) -> dict[str, int]:
    """Build a folder-crop dataset (``out_dir/<Class>/*.jpg``) from geojson + pmtiles.

    Args:
        geojson_path:   anomaly report (same schema as the tool's output_geojson).
        pmtiles_paths:  one or more georeferenced thermal-ortho pmtiles archives;
                        each feature is routed to whichever archive's bounds
                        contain its centroid.
        out_dir:        destination folder-crop dataset dir.
        visual_pmtiles_paths: optional visual-ortho pmtiles (any number of parts —
                        all addressed as one combined archive, see PMTilesOrtho).
                        When a feature's location has visual coverage, the crop is
                        channel-packed (R=thermal, G=visual, B=blend) instead of
                        thermal-replicated-to-RGB; some anomalies (Vegetation,
                        Module Missing) are near-invisible thermally but obvious
                        visually, others (Bypass Diode) are the reverse, so a
                        single 3-channel classifier gets to learn which band
                        matters per class instead of only ever seeing thermal.
        zoom:           tile zoom to crop at; defaults to each archive's max_zoom
                        (finest available resolution).
        normal_count:   how many synthetic "Normal" crops to sample (random points
                        away from every annotated centroid, sized like the median
                        anomaly crop). The geojson report only lists annotated
                        modules, so without this the classifier never sees a
                        healthy example. Defaults to matching the anomaly count.
        max_workers:    thread pool size for tile fetch/decode + crop/save
                        (I/O + webp-decode bound, so threads — not processes —
                        parallelize this well).
        snap:           nudge each polygon onto the nearest strong rectangular
                        edge nearby before cropping, correcting small projection
                        drift (geojson polygon landing a bit off the real panel).
                        Shift-only, backs off whenever no confident edge match
                        is found — see _snap_to_panel.

    Returns per-class crop counts.
    """
    from concurrent.futures import ThreadPoolExecutor, as_completed

    features = json.loads(Path(geojson_path).read_text(encoding="utf-8"))["features"]

    orthos = [PMTilesOrtho(p) for p in pmtiles_paths]
    visual_ortho = PMTilesOrtho(visual_pmtiles_paths) if visual_pmtiles_paths else None
    try:
        counts: dict[str, int] = {}
        skipped_unrouted = skipped_unmapped = skipped_failed = 0
        fused_n = 0
        string_subdivided_n = 0
        centroids: list[tuple[float, float]] = []
        ring_lon_spans: list[float] = []
        ring_lat_spans: list[float] = []

        # First pass: resolve each feature to its ortho/visual pair and record its
        # footprint size, deferring job creation until the module-scale (median)
        # footprint is known.
        resolved: list[tuple[dict, list, str, object, PMTilesOrtho, "PMTilesOrtho | None"]] = []
        for i, feat in enumerate(features):
            ring = _feature_lonlat_ring(feat)
            if not ring:
                continue
            lon = sum(p[0] for p in ring) / len(ring)
            lat = sum(p[1] for p in ring) / len(ring)

            props = feat.get("properties") or {}
            anomaly = classes.normalize_to_anomaly(str(props.get("Anomaly", "")))
            if anomaly is None:
                skipped_unmapped += 1
                continue

            ortho = next((o for o in orthos if o.contains(lon, lat)), None)
            if ortho is None:
                skipped_unrouted += 1
                continue

            v = visual_ortho if (visual_ortho and visual_ortho.contains(lon, lat)) else None
            centroids.append((lon, lat))
            ring_lon_spans.append(max(p[0] for p in ring) - min(p[0] for p in ring))
            ring_lat_spans.append(max(p[1] for p in ring) - min(p[1] for p in ring))
            # Always the loop index, never the report's own "fid" property:
            # that field is external/untrusted (this report's fid is null for
            # many features and duplicated across others — using it collapsed
            # hundreds of distinct crops onto the same output filename,
            # silently overwriting all but the last write to reach disk).
            fid = i
            resolved.append((feat, ring, anomaly, fid, ortho, v))

        module_lon = float(np.median(ring_lon_spans)) if ring_lon_spans else 0.00003
        module_lat = float(np.median(ring_lat_spans)) if ring_lat_spans else 0.00003

        # Second pass: build jobs, subdividing any feature whose footprint is
        # much wider than a single module (string-level anomalies like
        # String_Offline/Short_Circuit mark the whole run of modules — cropping
        # that as one squeezed-square bbox and resizing to the same input size
        # as a tight single-module crop destroys the scale consistency every
        # other class relies on) into module-scale crops sampled along its length.
        jobs: list[tuple[PMTilesOrtho, "PMTilesOrtho | None", list[tuple[float, float]], Path]] = []
        for feat, ring, anomaly, fid, ortho, v in resolved:
            folder = classes.anomaly_to_folder(anomaly)
            lon_span = max(p[0] for p in ring) - min(p[0] for p in ring)

            if lon_span > 2.5 * module_lon:
                string_subdivided_n += 1
                for j, sub_ring in enumerate(_subdivide_string(ring, module_lon, module_lat)):
                    dst = out_dir / folder / f"{fid}_{j}.jpg"
                    jobs.append((ortho, v, sub_ring, dst))
                    fused_n += v is not None
            else:
                dst = out_dir / folder / f"{fid}.jpg"
                jobs.append((ortho, v, ring, dst))
                fused_n += v is not None

        if normal_count is None:
            normal_count = len(jobs)
        if normal_count > 0 and centroids:
            jobs.extend(
                _sample_normal_jobs(
                    orthos, visual_ortho, centroids, normal_count, out_dir, seed,
                    module_lon, module_lat,
                )
            )

        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            zoom_by_ortho = {o: (zoom or o.max_zoom) for o in orthos}
            # Snapping is meaningless for synthetic Normal boxes (there's no real
            # panel to align to — the random point IS the sample) and it's also
            # where messy/textured backgrounds made cv2 contour-scoring pathologically
            # slow, so it's always off for them regardless of the `snap` argument.
            futures = {
                pool.submit(
                    _crop_and_save, ortho, v, ring, zoom_by_ortho[ortho], dst,
                    snap and dst.parent.name != classes.NORMAL,
                ): dst
                for ortho, v, ring, dst in jobs
            }
            for fut in as_completed(futures):
                dst = futures[fut]
                ok = False
                try:
                    ok = fut.result()
                except Exception:
                    ok = False
                if ok:
                    counts[dst.parent.name] = counts.get(dst.parent.name, 0) + 1
                else:
                    skipped_failed += 1

        print(
            f"pmtiles extract: {sum(counts.values())} crops written "
            f"({fused_n} thermal+visual fused, {len(jobs) - fused_n} thermal-only), "
            f"{string_subdivided_n} string-scale feature(s) split into module-scale crops, "
            f"{skipped_unmapped} unrecognized-anomaly, {skipped_unrouted} out-of-bounds, "
            f"{skipped_failed} failed (off-tile/too-small)."
        )
        return counts
    finally:
        for o in orthos:
            o.close()
        if visual_ortho is not None:
            visual_ortho.close()


def _sample_normal_jobs(
    orthos: list[PMTilesOrtho],
    visual_ortho: "PMTilesOrtho | None",
    centroids: list[tuple[float, float]],
    count: int,
    out_dir: Path,
    seed: int,
    module_lon_deg: float,
    module_lat_deg: float,
    min_sep_deg: float = 0.00006,  # ~6-7m — clear of any annotated module
) -> list[tuple[PMTilesOrtho, "PMTilesOrtho | None", list[tuple[float, float]], Path]]:
    """Random lon/lat points inside the pmtiles bounds, away from every annotated
    centroid, boxed to the same footprint as a real module (median span of the
    annotated features) — the geojson report only lists annotated (anomalous)
    modules, so these stand in for the missing healthy class.

    min_sep_deg is a proximity *exclusion* radius (stay clear of annotated
    modules), unrelated to box size — it must never influence the crop's
    footprint, or Normal crops end up a different scale than every anomaly
    class (confirmed: min_sep_deg's ~6-7m exceeds a real ~2m module, so a
    naive max(module_span, min_sep) box sizing silently produced 220x220
    Normal crops next to ~85x85 real ones).
    """
    rng = random.Random(seed)
    cxs = np.array([c[0] for c in centroids])
    cys = np.array([c[1] for c in centroids])
    half_lon, half_lat = module_lon_deg / 2, module_lat_deg / 2

    jobs = []
    attempts = 0
    while len(jobs) < count and attempts < count * 20:
        attempts += 1
        ortho = orthos[rng.randrange(len(orthos))]
        lon = rng.uniform(ortho.min_lon, ortho.max_lon)
        lat = rng.uniform(ortho.min_lat, ortho.max_lat)
        d2 = (cxs - lon) ** 2 + (cys - lat) ** 2
        if d2.min() < min_sep_deg ** 2:
            continue
        ring = [
            (lon - half_lon, lat - half_lat), (lon + half_lon, lat - half_lat),
            (lon + half_lon, lat + half_lat), (lon - half_lon, lat + half_lat),
        ]
        v = visual_ortho if (visual_ortho and visual_ortho.contains(lon, lat)) else None
        dst = out_dir / classes.NORMAL / f"synth_{len(jobs)}.jpg"
        jobs.append((ortho, v, ring, dst))
    return jobs
