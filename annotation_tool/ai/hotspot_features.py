"""Numeric hotspot/pattern features for the non-YOLO tabular anomaly classifier.

An alternative to the YOLO-cls image classifier (ai/classifier.py): instead of
feeding pixels to a CNN, this reduces each module to a small vector of
physically-meaningful numbers derived from its raw absolute-temperature crop —
the same DJI-SDK Celsius array the tool's own ΔT hotspot metric is computed
from (see data/projection_cache._compute_delta_t) — plus the shape/position of
its hottest region. A classical classifier (see hotspot_classifier.py) trained
on these numbers can run on CPU with no GPU/torch dependency at all.

Three things beyond "hottest pixel in this one module" that matter for telling
issues apart:

  1. Magnitude relative to the array, not just to the module's own pixels — a
     module that's uniformly 8 deg C hotter than every neighboring module (a
     module-level fault) has near-zero *internal* contrast, so a metric that
     only looks inside the module (hot_frac, delta_t) misses it entirely.
     rel_mean_t / rel_peak_t compare against an array-wide baseline the caller
     computes once per image (see array_baseline_mean_t) across every module
     visible in that frame, sibling panels included.

  2. Hot-region *shape*, not just its existence — a compact round blob (a
     single cell), a filled rectangular band spanning close to the module's
     full width/height (a bypass diode substring, or a cracked-cell string
     segment), and scattered small blobs (multi-cell) are different issues
     with the same "there's a hotspot" signal but different geometry.
     blob_elong (aspect ratio) + blob_fill_ratio (how rectangular/filled vs.
     round or ragged) together separate these.

  2b. The *population* of blobs, not just the largest one — n_blobs alone
      doesn't distinguish "several similar-sized hot cells scattered around
      the module" (Multi_Cell) from "one large irregular hot patch plus a
      little sensor noise" (Physical_Damage), because both can report the
      same n_blobs count once tiny noise specks are included. Three extra
      features look at the blobs as a group: blob_area_frac_total (all hot
      area, not just the biggest blob — high when several blobs are each
      contributing real area, not just one dominant one), blob_size_cv (the
      coefficient of variation of blob sizes — low when blobs are similarly
      sized to each other, as scattered multi-cell hotspots tend to be; high
      when one blob dominates and the rest are noise-sized), and
      blob_centroid_spread (how spread out the blobs' centers are across the
      module — scattered multi-cell faults spread across the module, a
      single damage site stays localized).

  3. Reflections/glare aren't thermal anomalies — sun-glint off a frame edge
     or glass shows up as a small, very sharply-bounded hot pixel cluster,
     because it's a step change in reflected radiation, not heat that
     diffused through the panel. A real thermal fault's boundary is smooth
     (conduction blurs it over several pixels). edge_sharpness measures how
     abrupt the hot region's boundary is, relative to its own prominence, so
     the trained classifier can learn to discount spiky, reflection-shaped
     "hotspots" instead of treating every bright pixel as a defect.

FEATURE_NAMES fixes the column order a saved model expects; extract_features()
always returns values in that order.
"""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw

PAD = 6            # pixels of context padding around the module bbox
MIN_SIDE = 8        # skip modules smaller than this (too little signal)
HOT_SIGMA = 1.5      # hot-pixel threshold: mean + HOT_SIGMA * std

FEATURE_NAMES: list[str] = [
    "delta_t",         # module max-min temperature (deg C) -- the app's own hotspot metric
    "mean_t",          # module mean temperature
    "std_t",           # module temperature spread
    "p90_t",           # 90th-percentile temperature (robust "how hot is the hot part")
    "hot_frac",        # fraction of module pixels in the hot mask (mean + HOT_SIGMA*std)
    "n_blobs",         # connected components in the hot mask
    "blob_area_frac",  # largest hot blob's area / module area
    "blob_elong",      # largest blob's bounding-box aspect ratio (long/short side)
    "blob_fill_ratio", # blob area / its own bounding box area (band/rect vs round vs ragged)
    "blob_cx",         # largest blob centroid, normalized 0..1 across module bbox
    "blob_cy",
    "blob_edge_dist",  # normalized distance from blob centroid to nearest module edge
    "rel_mean_t",      # module mean_t minus the array-wide baseline (whole-module fault signal)
    "rel_peak_t",      # hot blob's p90 minus the array-wide baseline (worst-point-vs-array signal)
    "edge_sharpness",  # hot blob boundary abruptness, normalized -- high = reflection-like
    "blob_area_frac_total",  # ALL hot blobs' combined area / module area (vs. just the largest)
    "blob_size_cv",          # coefficient of variation of blob sizes (low = similarly-sized blobs)
    "blob_centroid_spread",  # normalized spread of blob centroids across the module
]


def _crop_mask(
    thermal: np.ndarray, poly_px: list, pad: int = PAD,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Bounding-box crop of `thermal` around poly_px, plus a boolean mask of
    the polygon interior within that crop. Returns (crop, mask) or None."""
    pts = [p for p in (poly_px or []) if p is not None]
    if len(pts) < 3:
        return None

    h, w = thermal.shape
    xs = [float(p[0]) for p in pts]
    ys = [float(p[1]) for p in pts]
    xmin = max(0, int(min(xs)) - pad)
    ymin = max(0, int(min(ys)) - pad)
    xmax = min(w, int(max(xs)) + pad)
    ymax = min(h, int(max(ys)) + pad)
    if xmax - xmin < MIN_SIDE or ymax - ymin < MIN_SIDE:
        return None

    crop = thermal[ymin:ymax, xmin:xmax]
    mask_img = Image.new("L", (xmax - xmin, ymax - ymin), 0)
    draw = ImageDraw.Draw(mask_img)
    draw.polygon([(x - xmin, y - ymin) for x, y in zip(xs, ys)], outline=255, fill=255)
    mask = np.asarray(mask_img, dtype=bool)
    if not mask.any():
        return None
    return crop, mask


def _module_mean_t(thermal: np.ndarray, poly_px: list) -> float | None:
    got = _crop_mask(thermal, poly_px)
    if got is None:
        return None
    crop, mask = got
    temps = crop[mask]
    if temps.size < 4:
        return None
    return float(temps.astype(np.float64).mean())


def array_baseline_mean_t(thermal: np.ndarray, polys: list) -> float:
    """Median module mean-temperature across every given module polygon in
    one frame. Callers compute this once per image (over every visible
    module, not just the suspect one) and pass it into extract_features so
    rel_mean_t/rel_peak_t can tell "this panel is hotter than its neighbors"
    apart from "this panel is hotter than a summer afternoon" — an intra-
    module-only metric can't see the difference. Returns 0.0 (features
    degrade to absolute values) if nothing was croppable.
    """
    means = [_module_mean_t(thermal, poly) for poly in polys]
    means = [m for m in means if m is not None]
    return float(np.median(means)) if means else 0.0


def _largest_blob_stats(
    hot_mask: np.ndarray, crop: np.ndarray,
) -> tuple[int, float, float, float, float, float, float, float, np.ndarray | None, float, float, float]:
    """(n_blobs, area_frac, elong, fill_ratio, cx, cy, edge_dist, peak_t, blob_mask,
    area_frac_total, size_cv, centroid_spread) -- the first nine describe the
    largest connected component of hot_mask; the last three summarize the
    *population* of all blobs (see module docstring, §2b), used to tell
    scattered same-sized hotspots (Multi_Cell) apart from one dominant patch
    plus noise-sized specks (Physical_Damage, Cell). Neutral defaults (no
    hotspot found, blob_mask=None) when hot_mask is empty."""
    h, w = hot_mask.shape
    if not hot_mask.any():
        return 0, 0.0, 1.0, 1.0, 0.5, 0.5, 0.5, float(crop.mean()), None, 0.0, 0.0, 0.0

    from annotation_tool.ai import _morphology as morph

    labels, n_blobs = morph.label(hot_mask)
    sizes = morph.component_sizes(labels, n_blobs)
    biggest = int(np.argmax(sizes)) + 1
    blob = labels == biggest

    ys, xs = np.nonzero(blob)
    blob_area = float(blob.sum())
    area_frac = blob_area / float(hot_mask.size)
    bw = float(xs.max() - xs.min() + 1)
    bh = float(ys.max() - ys.min() + 1)
    elong = max(bw, bh) / max(1.0, min(bw, bh))
    fill_ratio = blob_area / max(1.0, bw * bh)
    cy_px, cx_px = float(ys.mean()), float(xs.mean())
    cx = cx_px / max(1, w - 1)
    cy = cy_px / max(1, h - 1)
    # distance to nearest edge of the crop, normalized so 0=edge, 0.5=center
    edge_dist = min(cx, 1 - cx, cy, 1 - cy)
    peak_t = float(np.percentile(crop[blob], 90))

    area_frac_total = float(sizes.sum()) / float(hot_mask.size)
    size_cv = float(sizes.std() / sizes.mean()) if n_blobs > 1 and sizes.mean() > 0 else 0.0
    if n_blobs > 1:
        centroids = morph.centers_of_mass(labels, n_blobs)
        ccy = np.array([c[0] for c in centroids]) / max(1, h - 1)
        ccx = np.array([c[1] for c in centroids]) / max(1, w - 1)
        diag = float(np.hypot(1.0, 1.0))
        centroid_spread = float(np.hypot(ccx.std(), ccy.std()) / diag)
    else:
        centroid_spread = 0.0

    return (n_blobs, area_frac, elong, fill_ratio, cx, cy, edge_dist, peak_t, blob,
            area_frac_total, size_cv, centroid_spread)


def _edge_sharpness(crop: np.ndarray, mask: np.ndarray, blob: np.ndarray,
                     peak_t: float, mean_t: float) -> float:
    """How abruptly the hot blob's temperature drops at its own boundary,
    relative to how prominent the blob is. Real thermal anomalies diffuse
    through conduction (smooth falloff over several pixels); reflections/
    glare are a near step-function (in with the reflection, out without it).
    ~0 = smooth/gradual (thermal-like), ~1 = a near-total drop in one ring
    step (reflection-like)."""
    from annotation_tool.ai import _morphology as morph

    inner_ring = blob & ~morph.binary_erosion(blob, iterations=1)
    outer_ring = morph.binary_dilation(blob, iterations=2) & mask & ~blob
    if not inner_ring.any() or not outer_ring.any():
        return 0.0
    inner_t = float(crop[inner_ring].mean())
    outer_t = float(crop[outer_ring].mean())
    span = max(1e-6, peak_t - mean_t)
    return float(max(0.0, min(1.0, (inner_t - outer_t) / span)))


def features_from_crop(
    crop: np.ndarray, mask: np.ndarray, baseline_mean_t: float = 0.0,
) -> list[float] | None:
    """Compute the FEATURE_NAMES vector from an already-cropped (crop, mask)
    pair — e.g. one obtained by batch_crop_and_baseline(). Skips the
    crop/mask step (the expensive part: numpy slicing + a PIL polygon-fill
    rasterize), so callers that need the crop for more than one purpose
    (typically: once to build the array baseline, once per module for its
    own feature vector) don't pay for it twice.
    """
    temps = crop[mask].astype(np.float64)
    if temps.size < 4:
        return None

    mean_t, std_t = float(temps.mean()), float(temps.std())
    delta_t = float(temps.max() - temps.min())
    p90_t = float(np.percentile(temps, 90))

    hot_mask = mask & (crop >= (mean_t + HOT_SIGMA * std_t))
    hot_frac = float(hot_mask.sum()) / float(mask.sum())
    (n_blobs, area_frac, elong, fill_ratio, cx, cy, edge_dist, peak_t, blob,
     area_frac_total, size_cv, centroid_spread) = _largest_blob_stats(hot_mask, crop)

    sharpness = _edge_sharpness(crop, mask, blob, peak_t, mean_t) if blob is not None else 0.0

    rel_mean_t = mean_t - baseline_mean_t
    rel_peak_t = peak_t - baseline_mean_t

    return [
        delta_t, mean_t, std_t, p90_t, hot_frac,
        float(n_blobs), area_frac, elong, fill_ratio, cx, cy, edge_dist,
        rel_mean_t, rel_peak_t, sharpness,
        area_frac_total, size_cv, centroid_spread,
    ]


def extract_features(
    thermal: np.ndarray, poly_px: list, baseline_mean_t: float = 0.0,
) -> list[float] | None:
    """Compute the FEATURE_NAMES vector for one module. None if uncroppable.

    baseline_mean_t: array-wide baseline from array_baseline_mean_t()/
    batch_crop_and_baseline(), used for the rel_mean_t/rel_peak_t magnitude-
    vs-neighbors features. Defaults to 0.0 (those two features degrade to
    absolute temperatures) when the caller has no array context — e.g. a
    single ad-hoc module lookup.

    Prefer batch_crop_and_baseline() + features_from_crop() when computing
    features for many modules from the same frame (the normal case — a scan
    always covers every module in one image) — it crops each module once
    instead of once for the baseline pass and once here.
    """
    got = _crop_mask(thermal, poly_px)
    if got is None:
        return None
    return features_from_crop(*got, baseline_mean_t=baseline_mean_t)


def batch_crop_and_baseline(
    thermal: np.ndarray, polys_by_key: dict,
) -> tuple[dict, float]:
    """Crop+mask every polygon once. Returns ({key: (crop, mask)}, baseline)
    — baseline is the median module mean-temperature across everything that
    cropped successfully. Feed each (crop, mask) to features_from_crop()
    instead of re-cropping via extract_features()."""
    cropped: dict = {}
    means: list[float] = []
    for key, poly in polys_by_key.items():
        got = _crop_mask(thermal, poly)
        if got is None:
            continue
        crop, mask = got
        temps = crop[mask]
        if temps.size < 4:
            continue
        cropped[key] = (crop, mask)
        means.append(float(temps.astype(np.float64).mean()))
    baseline = float(np.median(means)) if means else 0.0
    return cropped, baseline
