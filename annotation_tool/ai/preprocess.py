"""Canonical per-module crop preprocessing.

This is the ONLY place a module crop is produced. Training (dataset builder),
the in-editor scan, and the offline detector all call ``crop_module`` so the
pixels the model sees at inference are identical to those it trained on.

Pipeline, given a module polygon in image pixels:
  1. square bounding box with a small pad,
  2. crop from the thermal grayscale frame,
  3. dim everything outside the polygon to ``DIM_BG`` intensity so the target
     panel dominates while a little context remains.

Dependencies are intentionally light (PIL + numpy). Thermal decoding lives in
``load_thermal_gray`` and imports the DJI SDK lazily so callers that already
hold a grayscale frame never pay for it.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

# Absolute-temperature window mapped to 0-255 grayscale. Must match everywhere.
MIN_T, MAX_T = 15.0, 80.0

_SDK_READY = False


def _ensure_sdk_path() -> None:
    """Register the DJI Thermal SDK library dir before importing dji_thermal.

    The GUI does this in main.py; standalone offline callers (train.py,
    extract_dataset.py, detect_anomalies.py) need it too so thermal decoding
    works instead of silently falling back to a plain grayscale decode.
    Idempotent.
    """
    global _SDK_READY
    if _SDK_READY:
        return
    root = Path(__file__).resolve().parents[2]
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    if sys.platform == "win32":
        sdk_dir = str(root / "dji_thermal_sdk_v1.8_20250829/tsdk-core/lib/windows/release_x64")
        if hasattr(os, "add_dll_directory") and Path(sdk_dir).exists():
            try:
                os.add_dll_directory(sdk_dir)
            except OSError:
                pass
        if sdk_dir not in os.environ.get("PATH", ""):
            os.environ["PATH"] = sdk_dir + os.pathsep + os.environ.get("PATH", "")
    else:
        sdk_dir = str(root / "dji_thermal_sdk_v1.8_20250829/tsdk-core/lib/linux/release_x64")
        existing = os.environ.get("LD_LIBRARY_PATH", "")
        if sdk_dir not in existing:
            os.environ["LD_LIBRARY_PATH"] = sdk_dir + (os.pathsep + existing if existing else "")
    _SDK_READY = True

PAD = 10           # pixels of context padding around the module bbox
MIN_SIDE = 12      # skip modules smaller than this (too little signal)
DIM_BG = 0.3       # background (outside polygon) intensity multiplier
DEFAULT_IMGSZ = 64  # classifier input size


def load_thermal_gray(image_path: Path | str) -> tuple[Image.Image, int, int]:
    """Load an image as a normalized thermal grayscale ('L') frame.

    Tries the DJI thermal SDK to recover absolute temperatures and quantizes
    ``[MIN_T, MAX_T]`` -> ``[0, 255]``. Falls back to a plain grayscale decode
    when the SDK is unavailable or the file has no thermal payload.

    Returns ``(pil_L, width, height)``.
    """
    image_path = Path(image_path)
    try:
        _ensure_sdk_path()
        from dji_thermal import get_thermal_array
        arr = get_thermal_array(str(image_path))
        norm = np.clip((arr - MIN_T) / (MAX_T - MIN_T) * 255.0, 0, 255).astype(np.uint8)
        img = Image.fromarray(norm, mode="L")
    except Exception:
        img = Image.open(image_path).convert("L")
    return img, img.width, img.height


def scale_poly(poly_px: list, src_wh: tuple, dst_wh: tuple) -> list:
    """Rescale a pixel polygon from one image resolution to another.

    Module polygons are projected in the camera-intrinsics (display) resolution,
    but the thermal frame the model crops from may have a different resolution.
    This maps the polygon into the thermal frame's pixel space. A no-op when the
    resolutions match. Mirrors the delta-T scaling in projection_cache.
    """
    sw, sh = src_wh
    dw, dh = dst_wh
    # Projection polygons may carry None sentinels between sub-rings; drop them.
    pts = [p for p in poly_px if p is not None]
    if not sw or not sh or (sw, sh) == (dw, dh):
        return pts
    sx, sy = dw / sw, dh / sh
    return [[p[0] * sx, p[1] * sy] for p in pts]


def inset_poly(poly_px: list, pct: float) -> list:
    """Shrink a polygon toward its own centroid by `pct` percent per side.

    Inference-only tool: module polygons sometimes run a bit past the real
    panel edge onto the dark inter-panel gap line or the neighboring module,
    so the crop the classifier sees is contaminated with pixels that aren't
    this module. Scaling every vertex toward the centroid pulls the crop
    boundary back inside the true panel before the gap line, without needing
    to know exactly where that line is.

    Deliberately NOT used by crop_module/crop_module_rgb (the shared
    training+inference crop) — retraining on a different crop geometry than
    what's live would need every existing model retrained to match, whereas
    this is meant to be tunable/toggleable per scan without touching what
    a model was actually trained on. Callers apply it to the polygon before
    it reaches crop_module, only at inference time.
    """
    pts = [p for p in (poly_px or []) if p is not None]
    if pct <= 0 or len(pts) < 3:
        return poly_px
    cx = sum(p[0] for p in pts) / len(pts)
    cy = sum(p[1] for p in pts) / len(pts)
    scale = max(0.0, 1.0 - pct / 100.0)
    return [[cx + (p[0] - cx) * scale, cy + (p[1] - cy) * scale] for p in pts]


def crop_module(
    gray: Image.Image,
    poly_px: list,
    pad: int = PAD,
    dim_bg: float = DIM_BG,
) -> Image.Image | None:
    """Crop and background-dim a single module from a grayscale frame.

    Args:
        gray:     full thermal grayscale ('L') frame.
        poly_px:  module polygon as [[x, y], ...] in image pixels.
        pad:      context padding around the polygon bbox.
        dim_bg:   intensity multiplier for pixels outside the polygon.

    Returns the square crop, or ``None`` if the module is off-frame or too small.
    """
    pts = [p for p in (poly_px or []) if p is not None]
    if len(pts) < 3:
        return None

    w, h = gray.width, gray.height
    xs = [float(p[0]) for p in pts]
    ys = [float(p[1]) for p in pts]

    xmin = max(0, int(min(xs)) - pad)
    ymin = max(0, int(min(ys)) - pad)
    xmax = min(w, int(max(xs)) + pad)
    ymax = min(h, int(max(ys)) + pad)
    if xmax - xmin < MIN_SIDE or ymax - ymin < MIN_SIDE:
        return None

    # Square the box (centered) to avoid distortion when the model resizes.
    side = max(xmax - xmin, ymax - ymin)
    cx, cy = (xmin + xmax) // 2, (ymin + ymax) // 2
    xmin, xmax = cx - side // 2, cx - side // 2 + side
    ymin, ymax = cy - side // 2, cy - side // 2 + side

    crop = gray.crop((xmin, ymin, xmax, ymax))

    # Dim everything outside the module polygon so the target panel dominates.
    mask = Image.new("L", crop.size, 0)
    draw = ImageDraw.Draw(mask)
    draw.polygon([(x - xmin, y - ymin) for x, y in zip(xs, ys)], outline=255, fill=255)
    bg = crop.point(lambda p, _d=dim_bg: int(p * _d))
    return Image.composite(crop, bg, mask)


def crop_module_rgb(
    gray: Image.Image,
    poly_px: list,
    pad: int = PAD,
    dim_bg: float = DIM_BG,
) -> Image.Image | None:
    """``crop_module`` replicated to RGB (R=G=B=thermal grayscale). Returns RGB or None.

    This is the canonical input for the classifier: training, the in-editor
    scan, and the offline detector must all build the crop here so the pixels
    are identical everywhere.
    """
    crop = crop_module(gray, poly_px, pad, dim_bg)
    if crop is None:
        return None
    return Image.merge("RGB", (crop, crop, crop))
