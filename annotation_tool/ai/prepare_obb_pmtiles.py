"""Headless build of a YOLO-OBB detection dataset from a pmtiles ortho + a
panel-layout shapefile — no raw drone photos, no cameras.xml/DEM.

ai/prepare_obb.py builds OBB training data by projecting a reference
shapefile onto raw drone photos via the camera model; that needs per-photo
poses. Some sites instead only have a finished, georeferenced pmtiles
orthomosaic (see ai/pmtiles_source.py, which does the same "no camera poses"
trick for classifier crops) plus a shapefile of panel outlines with no
per-image association at all. This module is the OBB-training equivalent:
it cuts the ortho into a grid of fixed-size training-image chips and, for
every shapefile polygon whose oriented box lands fully inside a chip, writes
a YOLO-OBB label — same single "module" class, same label format, same
downstream train_obb.py, as prepare_obb.py's photo-based path.

Chips overlap slightly (default 15%) so a panel that would be truncated at
one chip's edge has a reasonable chance of landing fully inside a
neighboring chip instead of being silently dropped everywhere.
"""

from __future__ import annotations

import os
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np


class Cancelled(Exception):
    """Raised when should_cancel() returns True."""


@dataclass
class Callbacks:
    stage: callable = lambda idx, total, name: None
    progress: callable = lambda pct, detail, eta_s: None
    log: callable = lambda line: None
    should_cancel: callable = lambda: False


def _estimate_global_offset(
    ortho, poly_px_geoms: list, zoom: int,
    n_samples: int = 40, search_mult: float = 1.5, min_score: float = 0.4, seed: int = 0,
) -> tuple[float, float]:
    """Site-wide (dx, dy) pixel shift (at `zoom`) that best aligns the
    shapefile's panel footprint to what the ortho imagery actually shows.

    A shapefile surveyed independently of the ortho can be off by a
    *constant* amount across the whole site — confirmed on plant 248/urja,
    where every polygon sat about one row-pitch off the real panel beneath
    it, consistently, site-wide. That's too large for _snap_to_panel's
    per-polygon local search to correct (it deliberately caps corrections at
    a fraction of one panel's own size, to avoid snapping onto the wrong
    nearby object), but it's exactly what a single whole-site rigid shift
    fixes in one step.

    An earlier version of this function FFT-cross-correlated the *whole*
    site's rasterized footprint against the ortho's dark-panel mask in one
    shot. That reliably picked the wrong answer: a solar array is a strongly
    periodic pattern (identical rows/columns repeating every panel-pitch),
    so the correlation surface has many nearly-as-strong peaks at multiples
    of that pitch, and the true (small) offset kept losing to a spurious,
    much larger alias.

    This version avoids that entirely by never correlating over a distance
    long enough to reach a second row/column: for `n_samples` random
    polygons, it template-matches *that one polygon's own shape* (filled
    mask) against a small local window around its current position (sized
    to `search_mult` x its own footprint — enough to catch the true drift,
    not enough to jump to a neighboring panel), takes the best-scoring
    location per polygon via cv2.matchTemplate, and returns the median shift
    across all confident matches. Validated on plant 248/urja: 40/40 random
    samples agreed on (-79.6, -79.5) px at zoom 22 (~2.6m) with near-perfect
    match scores, and applying that shift visibly snapped the labels onto
    the real panels.
    """
    import cv2

    rng = random.Random(seed)
    sample = rng.sample(poly_px_geoms, min(n_samples, len(poly_px_geoms)))
    dxs, dys = [], []

    for poly in sample:
        cxp, cyp = poly.centroid.x, poly.centroid.y
        local = [(px - cxp, py - cyp) for px, py in poly.exterior.coords[:-1]]
        xs = [p[0] for p in local]
        ys = [p[1] for p in local]
        x0, y0, x1, y1 = min(xs), min(ys), max(xs), max(ys)
        w, h = int(x1 - x0) + 1, int(y1 - y0) + 1
        if w < 4 or h < 4:
            continue

        pad = int(max(w, h) * search_mult)
        result = ortho.mosaic_crop(
            (cxp + x0 - pad, cyp + y0 - pad, cxp + x1 + pad, cyp + y1 + pad), zoom,
        )
        if result is None:
            continue
        canvas, ox, oy = result
        window_w, window_h = w + 2 * pad, h + 2 * pad
        window = canvas[0:window_h, 0:window_w]
        if window.shape[0] != window_h or window.shape[1] != window_w or not window.any():
            continue
        gray = cv2.cvtColor(window, cv2.COLOR_RGB2GRAY) if window.ndim == 3 else window

        tmpl = np.zeros((h, w), dtype=np.uint8)
        tmpl_pts = np.array([[px - x0, py - y0] for px, py in local], dtype=np.int32)
        cv2.fillPoly(tmpl, [tmpl_pts], 255)

        # Panels are dark; invert so the template's bright fill matches the
        # imagery's dark panel pixels under normalized cross-correlation.
        res = cv2.matchTemplate(255 - gray, tmpl, cv2.TM_CCOEFF_NORMED)
        _, score, _, (match_x, match_y) = cv2.minMaxLoc(res)
        if score < min_score:
            continue
        # match position is the template's top-left in `window`; window's
        # own top-left corresponds to (cxp+x0-pad, cyp+y0-pad), so the
        # matched box's top-left in the *original* pixel frame is:
        matched_x0 = (cxp + x0 - pad) + match_x
        matched_y0 = (cyp + y0 - pad) + match_y
        dxs.append(matched_x0 - (cxp + x0))
        dys.append(matched_y0 - (cyp + y0))

    if len(dxs) < max(5, n_samples // 4):
        return 0.0, 0.0  # too few confident matches to trust a global shift
    return float(np.median(dxs)), float(np.median(dys))


def build_obb_from_pmtiles(
    *,
    shapefile,
    pmtiles_paths: list,
    chip_size: int = 1024,
    overlap: float = 0.15,
    zoom: int | None = None,
    val_split: float = 0.2,
    min_area_px: float = 20.0,
    snap: bool = True,
    seed: int = 42,
    out_dir=None,
    callbacks: Callbacks | None = None,
) -> dict:
    """Build a YOLO-OBB dataset by gridding a pmtiles ortho and labelling
    every shapefile polygon that lands fully inside each chip.

    Returns ``{"data_yaml": Path, "dataset_dir": Path, "n_images": int,
    "n_boxes": int}``, matching prepare_obb.build_obb_export's contract so
    both feed train_obb.py identically.
    """
    import geopandas as gpd
    import shapely
    import tempfile
    from PIL import Image
    from shapely.strtree import STRtree

    from annotation_tool.ai.pmtiles_source import PMTilesOrtho, _lonlat_to_px, _snap_to_panel
    from annotation_tool.ai.prepare_obb import _obb_corners

    cb = callbacks or Callbacks()
    pmtiles_paths = [Path(p) for p in pmtiles_paths]

    cb.stage(1, 3, "Loading shapefile + pmtiles")
    cb.progress(0, "Loading panel-layout shapefile…", None)
    # Shapefiles handed off between machines/tools frequently arrive missing
    # their .shx index (the .shp geometry file alone is what people tend to
    # copy) -- GDAL can rebuild it from the .shp itself, it just needs to be
    # told that's OK instead of hard-erroring. This is a GDAL-wide config
    # option, not a per-call one, so it has to go through the environment.
    os.environ.setdefault("SHAPE_RESTORE_SHX", "YES")
    gdf = gpd.read_file(Path(shapefile))
    if gdf.empty:
        raise RuntimeError(f"No geometries found in {shapefile}")

    ortho = PMTilesOrtho(pmtiles_paths, color=True)
    zoom = zoom or ortho.max_zoom

    # Every panel polygon's corners, once, in the fixed global pixel space at
    # `zoom` — reused for every chip instead of reprojected per-chip.
    poly_px_geoms = []
    for geom in gdf.geometry:
        if geom is None or geom.is_empty:
            continue
        ring = list(geom.exterior.coords) if geom.geom_type == "Polygon" else (
            list(geom.geoms[0].exterior.coords) if geom.geom_type == "MultiPolygon" else None
        )
        if not ring:
            continue
        pts = [_lonlat_to_px(lon, lat, zoom) for lon, lat in ring]
        poly_px_geoms.append(shapely.geometry.Polygon(pts))
    if not poly_px_geoms:
        raise RuntimeError("No usable panel polygons in shapefile")

    cb.progress(2, "Estimating shapefile-vs-ortho alignment…", None)
    dx, dy = _estimate_global_offset(ortho, poly_px_geoms, zoom)
    if dx or dy:
        cb.log(f"global alignment: shifting every panel by ({dx:+.1f}, {dy:+.1f}) px at zoom {zoom} "
               f"to match the ortho imagery (shapefile-vs-ortho registration offset)")
        poly_px_geoms = [
            shapely.geometry.Polygon([(x + dx, y + dy) for x, y in g.exterior.coords])
            for g in poly_px_geoms
        ]
    else:
        cb.log("global alignment: no shift needed (or none found)")

    tree = STRtree(poly_px_geoms)

    # Grid extent: shapefile footprint in pixel space at `zoom`, since that's
    # what needs coverage — the ortho itself may extend beyond the surveyed
    # panels (or vice versa; chips with no tile data are simply skipped).
    all_x = [c[0] for g in poly_px_geoms for c in g.exterior.coords]
    all_y = [c[1] for g in poly_px_geoms for c in g.exterior.coords]
    x0, x1 = min(all_x), max(all_x)
    y0, y1 = min(all_y), max(all_y)

    stride = int(chip_size * (1.0 - overlap))
    xs = list(range(int(x0), int(x1) + 1, stride)) or [int(x0)]
    ys = list(range(int(y0), int(y1) + 1, stride)) or [int(y0)]
    total_chips = len(xs) * len(ys)
    cb.log(f"pmtiles OBB grid: {len(xs)}x{len(ys)} = {total_chips} candidate chips "
           f"at zoom {zoom}, chip_size={chip_size}, stride={stride}")

    tmp_out = Path(out_dir) if out_dir else Path(tempfile.mkdtemp(prefix="train_obb_pmtiles_"))
    dataset_dir = tmp_out / "obb_dataset"
    for sub in ("images/train", "images/val", "labels/train", "labels/val"):
        (dataset_dir / sub).mkdir(parents=True, exist_ok=True)

    rng = random.Random(seed)
    n_boxes = 0
    n_labelled_images = 0
    n_done = 0

    cb.stage(2, 3, "Cutting ortho into chips + labelling panels")
    import time as _time
    t0 = _time.time()

    for cy in ys:
        for cx in xs:
            n_done += 1
            if cb.should_cancel():
                raise Cancelled()

            bbox = (cx, cy, cx + chip_size, cy + chip_size)
            result = ortho.mosaic_crop(bbox, zoom)
            if result is not None:
                canvas, ox, oy = result
                chip = canvas[0:chip_size, 0:chip_size]
                if chip.shape[0] == chip_size and chip.shape[1] == chip_size and chip.any():
                    # _snap_to_panel does its edge detection via cv2.Canny,
                    # which needs a single-channel image -- our chip is RGB
                    # (unlike pmtiles_source.build_from_pmtiles's grayscale
                    # thermal/visual tiles), so hand it a grayscale view for
                    # that purpose only; the saved training image stays RGB.
                    chip_gray = np.asarray(Image.fromarray(chip, mode="RGB").convert("L")) if snap else None
                    query_box = shapely.geometry.box(cx, cy, cx + chip_size, cy + chip_size)
                    lines = []
                    for idx in tree.query(query_box, predicate="intersects"):
                        poly = poly_px_geoms[idx]
                        local = [(px - cx, py - cy) for px, py in poly.exterior.coords[:-1]]
                        if snap:
                            local = _snap_to_panel(chip_gray, local)
                        box = _obb_corners(local, chip_size, chip_size, min_area_px)
                        if box is None:
                            continue
                        lines.append("0 " + " ".join(f"{c:.6f}" for c in box))

                    if lines:
                        split = "val" if rng.random() < val_split else "train"
                        stem = f"chip_{cx}_{cy}"
                        dst_img = dataset_dir / f"images/{split}/{stem}.jpg"
                        dst_lbl = dataset_dir / f"labels/{split}/{stem}.txt"
                        Image.fromarray(chip, mode="RGB").save(dst_img, quality=95)
                        dst_lbl.write_text("\n".join(lines) + "\n", encoding="utf-8")
                        n_boxes += len(lines)
                        n_labelled_images += 1

            if n_done % 20 == 0 or n_done == total_chips:
                frac = n_done / total_chips
                el = _time.time() - t0
                eta = (el / n_done * (total_chips - n_done)) if n_done else None
                cb.progress(5 + int(80 * frac),
                            f"Chips {n_done}/{total_chips} — {n_labelled_images} labelled, "
                            f"{n_boxes} boxes so far", eta)

    ortho.close()

    if n_labelled_images == 0:
        raise RuntimeError(
            "No chips with both ortho coverage and panel labels were produced. "
            "Verify the shapefile and pmtiles cover the same area.")

    cb.stage(3, 3, "Writing dataset config")
    cb.progress(90, "Writing data.yaml…", None)
    val_has = any((dataset_dir / "images/val").iterdir())
    val_path = "images/val" if val_has else "images/train"
    data_yaml = dataset_dir / "data.yaml"
    data_yaml.write_text(
        f"path: {dataset_dir.as_posix()}\n"
        f"train: images/train\n"
        f"val: {val_path}\n"
        f"names:\n  0: module\n",
        encoding="utf-8",
    )
    cb.progress(100, f"OBB dataset ready — {n_boxes} boxes / {n_labelled_images} images", 0.0)
    cb.log(f"obb_dataset written -> {dataset_dir}")

    return {
        "data_yaml": data_yaml,
        "dataset_dir": dataset_dir,
        "n_images": n_labelled_images,
        "n_boxes": n_boxes,
    }
