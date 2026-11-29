"""Run a trained YOLO-OBB panel detector over a pmtiles ortho and write a
shapefile of the detections -- no camera poses, no existing panel layout.

The counterpart to ai/prepare_obb_pmtiles.py: that module builds *training*
labels by projecting a *known* shapefile's panels onto pmtiles chips. This
module goes the other way -- there is no shapefile yet, so it grids the
whole ortho the same way, runs the trained detector on every chip instead of
reading ground-truth labels, and converts each detected oriented box back to
real lon/lat (an exact algebraic inverse of the Web Mercator tiling math --
pmtiles chips are already georeferenced, so no camera model / DEM / lens
distortion is needed the way generate/detect.py's photo-based pipeline
requires).

Chips overlap (matching prepare_obb_pmtiles's default), so the same panel is
typically detected in more than one chip near the overlap seam. A greedy
NMS pass (highest confidence first, drop anything overlapping an
already-kept box past `nms_iou`) collapses those duplicates before writing
output -- done in the shared pixel-grid space, not lon/lat, since box
overlap is what pixel coordinates are naturally good at measuring.

This does not attempt the rack/row/column layout reconstruction
generate/detect.py's photo-based "NO-DMY" mode does (clustering detections
into racks, fitting a plane per rack, filling in gaps) -- it writes one
polygon per confirmed detection, which is enough to sanity-check that the
detector + coordinate math are right before building anything fancier on
top of it.
"""

from __future__ import annotations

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


def _iou(a: "np.ndarray", b: "np.ndarray") -> float:
    """Intersection-over-union of two convex quadrilaterals (4x2 arrays), via shapely."""
    from shapely.geometry import Polygon

    pa, pb = Polygon(a), Polygon(b)
    if not pa.is_valid or not pb.is_valid or pa.area == 0 or pb.area == 0:
        return 0.0
    inter = pa.intersection(pb).area
    union = pa.area + pb.area - inter
    return inter / union if union > 0 else 0.0


def _greedy_nms(dets: list[dict], iou_thresh: float) -> list[dict]:
    """Highest-confidence-first NMS over dets (each {"corners_px": 4x2, "conf": float, ...}).

    A dense site's raw per-chip detection count (overlapping chips near
    every seam) runs tens of thousands, not the low-thousands "confirmed
    unique panel" count -- comparing every candidate against every kept box
    (a plain double loop) is O(n^2) shapely calls and measured in the tens
    of minutes to hours at that scale. A first pass through this used an
    STRtree rebuilt periodically as boxes were accepted, but repeatedly
    rebuilding a tree over a kept-list that grows into the thousands turned
    out to dominate the runtime just as badly (confirmed: still hadn't
    finished after several minutes on 34k raw detections).

    A uniform spatial hash grid instead needs no rebuilding at all: each
    kept box is filed once, by its centroid cell, into a plain dict; each
    candidate only ever checks the 3x3 neighborhood of cells around its own
    centroid. Cell size is set to comfortably exceed the largest detection's
    own bounding box, so no true overlap can span more than one cell gap.
    """
    if not dets:
        return []
    dets = sorted(dets, key=lambda d: d["conf"], reverse=True)

    def _bbox_span(corners: "np.ndarray") -> float:
        return float(max(corners[:, 0].max() - corners[:, 0].min(),
                          corners[:, 1].max() - corners[:, 1].min()))

    cell_size = max(32.0, 2.0 * float(np.median([_bbox_span(d["corners_px"]) for d in dets])))

    def _cell(corners: "np.ndarray") -> tuple[int, int]:
        cx, cy = corners[:, 0].mean(), corners[:, 1].mean()
        return int(cx // cell_size), int(cy // cell_size)

    grid: dict[tuple[int, int], list[int]] = {}
    kept: list[dict] = []

    for d in dets:
        gx, gy = _cell(d["corners_px"])
        is_dup = False
        for nx in (gx - 1, gx, gx + 1):
            for ny in (gy - 1, gy, gy + 1):
                for idx in grid.get((nx, ny), ()):
                    if _iou(d["corners_px"], kept[idx]["corners_px"]) >= iou_thresh:
                        is_dup = True
                        break
                if is_dup:
                    break
            if is_dup:
                break
        if not is_dup:
            kept.append(d)
            grid.setdefault((gx, gy), []).append(len(kept) - 1)
    return kept


def detect_panels_from_pmtiles(
    *,
    pmtiles_paths: list,
    model_path,
    chip_size: int = 1024,
    overlap: float = 0.15,
    zoom: int | None = None,
    conf: float = 0.3,
    nms_iou: float = 0.3,
    device: str | int | None = None,
    out_dir=None,
    overview_zoom_offset: int = 4,
    callbacks: Callbacks | None = None,
) -> dict:
    """Detect panels across an entire pmtiles ortho with no prior shapefile.

    Returns ``{"shapefile": Path, "geojson": Path, "overview_png": Path,
    "n_detections": int}``.
    """
    import geopandas as gpd
    from PIL import Image, ImageDraw
    from shapely.geometry import Polygon
    from ultralytics import YOLO

    from annotation_tool.ai.pmtiles_source import PMTilesOrtho, _lonlat_to_px, _px_to_lonlat

    cb = callbacks or Callbacks()
    pmtiles_paths = [Path(p) for p in pmtiles_paths]

    cb.stage(1, 3, "Loading model + pmtiles")
    cb.progress(0, "Loading detector weights…", None)
    model = YOLO(str(model_path))

    ortho = PMTilesOrtho(pmtiles_paths, color=True)
    zoom = zoom or ortho.max_zoom

    x0, y0 = _lonlat_to_px(ortho.min_lon, ortho.max_lat, zoom)
    x1, y1 = _lonlat_to_px(ortho.max_lon, ortho.min_lat, zoom)
    stride = int(chip_size * (1.0 - overlap))
    xs = list(range(int(x0), int(x1) + 1, stride)) or [int(x0)]
    ys = list(range(int(y0), int(y1) + 1, stride)) or [int(y0)]
    total_chips = len(xs) * len(ys)
    cb.log(f"pmtiles detect grid: {len(xs)}x{len(ys)} = {total_chips} chips "
           f"at zoom {zoom}, chip_size={chip_size}, stride={stride}, conf>={conf}")

    all_dets: list[dict] = []
    n_done = 0
    cb.stage(2, 3, "Scanning ortho for panels")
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
                    # ultralytics treats a bare numpy array as OpenCV-style BGR (see
                    # LoadPilAndNumpy._single_check) and un-swaps it back to RGB
                    # internally -- our canvas is already true RGB (PIL-decoded), so
                    # without this reversal it gets its channels swapped before ever
                    # reaching the model, silently tanking every detection's
                    # confidence below threshold (confirmed: 0/225 chips detected
                    # anything on plant 251 before this fix).
                    preds = model.predict(chip[..., ::-1], conf=conf, device=device, verbose=False)[0]
                    if preds.obb is not None and len(preds.obb) > 0:
                        corners = preds.obb.xyxyxyxy.cpu().numpy()  # (N, 4, 2), chip-local px
                        confs = preds.obb.conf.cpu().numpy()
                        for quad, score in zip(corners, confs):
                            global_quad = quad + np.array([cx, cy])
                            all_dets.append({"corners_px": global_quad, "conf": float(score)})

            if n_done % 20 == 0 or n_done == total_chips:
                frac = n_done / total_chips
                el = _time.time() - t0
                eta = (el / n_done * (total_chips - n_done)) if n_done else None
                cb.progress(5 + int(70 * frac),
                            f"Chips {n_done}/{total_chips} — {len(all_dets)} raw detections so far",
                            eta)

    cb.log(f"{len(all_dets)} raw detections across all chips before NMS")
    kept = _greedy_nms(all_dets, nms_iou)
    cb.log(f"{len(kept)} detections after NMS (iou>={nms_iou})")

    if not kept:
        ortho.close()
        raise RuntimeError("No panels detected anywhere in the ortho -- check the model "
                            "path / confidence threshold, or that the pmtiles actually "
                            "shows a solar array.")

    cb.stage(3, 3, "Writing shapefile + overview")
    cb.progress(80, "Converting detections to lon/lat…", None)
    polys, confs = [], []
    for d in kept:
        ring = [_px_to_lonlat(px, py, zoom) for px, py in d["corners_px"]]
        polys.append(Polygon(ring))
        confs.append(d["conf"])

    out_dir = Path(out_dir) if out_dir else Path.cwd()
    out_dir.mkdir(parents=True, exist_ok=True)
    gdf = gpd.GeoDataFrame({"confidence": confs}, geometry=polys, crs="EPSG:4326")
    shapefile_path = out_dir / "detected_panels.shp"
    geojson_path = out_dir / "detected_panels.geojson"
    gdf.to_file(shapefile_path, driver="ESRI Shapefile")
    gdf.to_file(geojson_path, driver="GeoJSON")

    cb.progress(90, "Rendering overview preview…", None)
    overview_png = _render_overview(ortho, kept, zoom, overview_zoom_offset, out_dir)
    ortho.close()

    cb.progress(100, f"Done — {len(kept)} panels detected", 0.0)
    cb.log(f"shapefile -> {shapefile_path}")
    cb.log(f"overview  -> {overview_png}")

    return {
        "shapefile": shapefile_path,
        "geojson": geojson_path,
        "overview_png": overview_png,
        "n_detections": len(kept),
    }


def _render_overview(ortho, kept: list[dict], zoom: int, zoom_offset: int, out_dir: Path) -> Path:
    """One low-zoom overview PNG of the whole site with every kept detection
    drawn on top, for a fast visual sanity check without opening a GIS tool.

    Rendered `zoom_offset` levels coarser than the detection zoom (each level
    halves both dimensions) so the whole ortho fits as one in-memory image
    instead of the multi-gigapixel canvas the full-resolution zoom would need.
    """
    from PIL import Image, ImageDraw

    from annotation_tool.ai.pmtiles_source import _lonlat_to_px

    overview_zoom = max(ortho.min_zoom, zoom - zoom_offset)
    scale = 2.0 ** (zoom - overview_zoom)

    x0, y0 = _lonlat_to_px(ortho.min_lon, ortho.max_lat, overview_zoom)
    x1, y1 = _lonlat_to_px(ortho.max_lon, ortho.min_lat, overview_zoom)
    result = ortho.mosaic_crop((x0, y0, x1, y1), overview_zoom)
    if result is None:
        raise RuntimeError("Could not render an overview -- no tile coverage at any zoom.")
    canvas, ox, oy = result

    img = Image.fromarray(canvas, mode="RGB")
    draw = ImageDraw.Draw(img)
    for d in kept:
        pts = [((px / scale) - ox, (py / scale) - oy) for px, py in d["corners_px"]]
        draw.polygon(pts, outline=(255, 0, 0), width=2)

    out_path = out_dir / "detected_panels_overview.png"
    img.save(out_path)
    return out_path
