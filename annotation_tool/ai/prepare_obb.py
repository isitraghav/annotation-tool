"""Headless build of a YOLO-OBB detection dataset from raw project inputs.

Turns a folder of images + reference shapefile + DEM + cameras.xml into a
YOLO oriented-bounding-box dataset (images/{train,val} + labels/{train,val} +
data.yaml), WITHOUT any Qt or torch dependency. That dataset trains — or
fine-tunes — the module-detection model that ``generate.detect`` runs to write
shapefiles, so training boxes match in-editor projection exactly.

Pipeline:
  1. load_project(...)                 — shapefile + DEM + camera model
  2. project every reference module    — ProjectionCache gives per-image pixel
                                         polygons; each becomes one OBB label
  3. write images/ + labels/ + data.yaml (seeded train/val split)

Single class ("module"). Only modules whose oriented box is fully inside the
frame are kept, so labels stay clean.
"""

from __future__ import annotations

import random
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path


class Cancelled(Exception):
    """Raised when should_cancel() returns True."""


@dataclass
class Callbacks:
    stage: callable = lambda idx, total, name: None
    progress: callable = lambda pct, detail, eta_s: None
    log: callable = lambda line: None
    should_cancel: callable = lambda: False


def _obb_corners(points, W: int, H: int, min_area_px: float):
    """Min-rotated-rect of ``points`` (list of (u,v)) as 4 normalised corners.

    Returns None when the box is degenerate, too small, or not fully inside the
    [0,W]x[0,H] frame (partial modules make noisy labels)."""
    import shapely
    from shapely.geometry import MultiPoint

    pts = [(float(x), float(y)) for x, y in points]
    if len(pts) < 3:
        return None
    rect = shapely.minimum_rotated_rectangle(MultiPoint(pts))
    if rect.geom_type != "Polygon" or rect.area < min_area_px:
        return None
    corners = list(rect.exterior.coords)[:4]
    for u, v in corners:
        if u < -1.0 or u > W + 1.0 or v < -1.0 or v > H + 1.0:
            return None
    out = []
    for u, v in corners:
        out.append(min(max(u / W, 0.0), 1.0))
        out.append(min(max(v / H, 0.0), 1.0))
    return out


def build_obb_export(
    *,
    image_dir,
    shapefile,
    dem_path,
    cameras_xml,
    drone_model: str = "M3T",
    image_type: str = "thermal",
    val_split: float = 0.2,
    min_area_px: float = 20.0,
    seed: int = 42,
    out_dir=None,
    callbacks: Callbacks | None = None,
) -> dict:
    """Build a YOLO-OBB dataset from raw project inputs.

    Returns ``{"data_yaml": Path, "dataset_dir": Path, "n_images": int,
    "n_boxes": int}``. Raises Cancelled on abort, RuntimeError on bad inputs.
    """
    from annotation_tool.data.project import load_project
    from annotation_tool.data.projection_cache import ProjectionCache
    from PIL import Image

    cb = callbacks or Callbacks()
    image_dir = Path(image_dir)
    shapefile = Path(shapefile)
    dem_path = Path(dem_path)
    cameras_xml = Path(cameras_xml)

    # ---- STAGE 1: load project ----
    cb.stage(1, 3, "Loading project")
    cb.progress(0, "Loading shapefile, DEM and camera model…", None)

    tmp_out = Path(out_dir) if out_dir else Path(tempfile.mkdtemp(prefix="train_obb_"))
    tmp_out.mkdir(parents=True, exist_ok=True)
    placeholder_geojson = tmp_out / "_prep.geojson"

    project = load_project(
        image_dir, shapefile, dem_path, cameras_xml, placeholder_geojson,
        drone_model=drone_model, image_type=image_type,
    )
    if not project.image_paths:
        raise RuntimeError(f"No JPG images found in {image_dir}")

    # ---- STAGE 2: project modules onto every image ----
    cb.stage(2, 3, "Projecting modules onto images")
    cache = ProjectionCache(project)
    images = list(project.image_paths)
    total = len(images)

    dataset_dir = tmp_out / "obb_dataset"
    for sub in ("images/train", "images/val", "labels/train", "labels/val"):
        (dataset_dir / sub).mkdir(parents=True, exist_ok=True)

    rng = random.Random(seed)
    n_boxes = 0
    n_labelled_images = 0
    import time as _time
    t0 = _time.time()

    for i, img in enumerate(images, start=1):
        if cb.should_cancel():
            raise Cancelled()
        try:
            cached = cache.get(img.stem)
            pixel_dict = cached[0] if cached is not None else None
            if pixel_dict is None:
                pixel_dict, delta_t = cache.compute(img)
                cache.put(img.stem, pixel_dict, delta_t)
        except Exception as e:  # noqa: BLE001
            cb.log(f"projection failed for {img.name}: {e}")
            pixel_dict = {}

        if pixel_dict:
            try:
                with Image.open(img) as im:
                    W, H = im.size
            except Exception as e:  # noqa: BLE001
                cb.log(f"could not read {img.name}: {e}")
                W = H = 0

            lines: list[str] = []
            if W and H:
                for coords in pixel_dict.values():
                    pts = [p for p in coords if p is not None]
                    box = _obb_corners(pts, W, H, min_area_px)
                    if box is None:
                        continue
                    lines.append("0 " + " ".join(f"{c:.6f}" for c in box))

            if lines:
                split = "val" if rng.random() < val_split else "train"
                dst_img = dataset_dir / f"images/{split}/{img.name}"
                dst_lbl = dataset_dir / f"labels/{split}/{img.stem}.txt"
                try:
                    shutil.copy2(img, dst_img)
                    dst_lbl.write_text("\n".join(lines) + "\n", encoding="utf-8")
                    n_boxes += len(lines)
                    n_labelled_images += 1
                except Exception as e:  # noqa: BLE001
                    cb.log(f"write failed for {img.name}: {e}")

        frac = i / total
        el = _time.time() - t0
        eta = (el / i * (total - i)) if i else None
        cb.progress(5 + int(80 * frac),
                    f"Projecting modules — {i}/{total} images", eta)

    if n_labelled_images == 0:
        raise RuntimeError(
            "No modules could be projected onto any image. Verify the "
            "cameras.xml matches these images and the shapefile covers the site.")

    # ---- STAGE 3: write data.yaml ----
    cb.stage(3, 3, "Writing dataset config")
    cb.progress(90, "Writing data.yaml…", None)

    # Ensure val is non-empty so training can validate; fall back to train.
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
