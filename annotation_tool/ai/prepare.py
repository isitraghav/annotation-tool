"""Headless build of a classifier training export from raw project inputs.

Turns a folder of images + reference shapefile + DEM + cameras.xml + an existing
annotation GeoJSON into the tool's ``training_dataset/`` export (images + polygon
labels), WITHOUT any Qt or torch dependency. That export is then fed to
``ai.dataset.build_classify_dataset`` / ``train.py`` for GPU training.

Pipeline:
  1. load_project(...)                       — shapefile + DEM + camera model
  2. import_geojson_annotations(...)         — anomaly label per module (spatial join)
  3. project referenced images               — fills each annotated module's pixel
                                               polygon + seeds Normal samples
  4. TrainingExporter.export(...)            — writes training_dataset/

Driven by ``Callbacks`` so a QThread/UI can show staged progress + a live log.
The projection step reuses ProjectionCache exactly like the annotation editor, so
training pixels match in-editor inference.
"""

from __future__ import annotations

import tempfile
from dataclasses import dataclass
from pathlib import Path

from annotation_tool.data.project import AnnotationRecord, load_project
from annotation_tool.data.projection_cache import ProjectionCache
from annotation_tool.data.training_exporter import TrainingExporter


class Cancelled(Exception):
    """Raised when should_cancel() returns True."""


@dataclass
class Callbacks:
    stage: callable = lambda idx, total, name: None       # (1-based idx, total, name)
    progress: callable = lambda pct, detail, eta_s: None  # overall 0-100, text, seconds or None
    log: callable = lambda line: None
    should_cancel: callable = lambda: False


def import_geojson_annotations(project, geojson_path: Path) -> dict:
    """Import anomaly labels from an existing GeoJSON report via spatial join.

    Standalone (Qt-free) port of SessionManager.load_geojson: matches each report
    feature to the nearest reference-shapefile polygon and returns
    ``{shp_index: AnnotationRecord}``. Records carry the report's image name; the
    projection step fills their pixel polygons.
    """
    import geopandas as gpd
    import shapely

    imported = gpd.read_file(geojson_path)
    if imported.crs is None or imported.crs.to_epsg() != 4326:
        try:
            imported = imported.set_crs(epsg=4326, allow_override=True)
        except Exception:
            pass

    gdf = project.gdf
    annotations: dict[int, AnnotationRecord] = {}

    for _, feat in imported.iterrows():
        if feat.geometry is None or feat.geometry.is_empty:
            continue
        centroid = feat.geometry.centroid
        if centroid.is_empty:
            continue
        candidates = list(project.sindex.query(
            shapely.box(
                centroid.x - 0.0001, centroid.y - 0.0001,
                centroid.x + 0.0001, centroid.y + 0.0001,
            ),
            predicate="intersects",
        ))
        best_idx = None
        best_overlap = 0.0
        for ci in candidates:
            try:
                overlap = feat.geometry.intersection(gdf.geometry.iloc[ci]).area
                if overlap > best_overlap:
                    best_overlap = overlap
                    best_idx = int(ci)
            except Exception:
                continue
        if best_idx is None:
            continue

        props = feat
        try:
            lon = float(props["Longitude"])
            lat = float(props["Latitude"])
        except Exception:
            cent = gdf.geometry.iloc[best_idx].centroid
            lon, lat = cent.x, cent.y

        rec = AnnotationRecord(
            shp_index=best_idx,
            anomaly=str(props.get("Anomaly", "")),
            rack=str(props.get("Rack", "")),
            panel=str(props.get("Panel", "")),
            module=str(props.get("Module", "")),
            row=str(props.get("row", "")),
            col=str(props.get("col", "")),
            image_name=str(props.get("Image name", props.get("image_name", ""))),
            date=str(props.get("Date", "")),
            time=str(props.get("Time", "")),
            delta_t=float(props.get("Hotspot", props.get("delta_t", 0)) or 0),
            longitude=lon,
            latitude=lat,
            block=str(props.get("Block", "")),
            panel_id_full=str(props.get("ID", props.get("panel_id_full", ""))),
        )
        annotations[best_idx] = rec

    return annotations


def _referenced_images(project, annotations: dict) -> list[Path]:
    """Image files named by the annotations, in project order (deduped)."""
    wanted = {rec.image_name for rec in annotations.values() if rec.image_name}
    return [p for p in project.image_paths if p.name in wanted]


def build_training_export(
    *,
    image_dir,
    shapefile,
    dem_path,
    cameras_xml,
    geojson,
    drone_model: str = "M3T",
    image_type: str = "thermal",
    out_dir=None,
    callbacks: Callbacks | None = None,
) -> dict:
    """Build a ``training_dataset/`` export from raw project inputs + a report.

    Returns ``{"training_dir": Path, "n_annotations": int, "n_images": int}``.
    Raises Cancelled on abort, or ValueError/RuntimeError on bad inputs.
    """
    cb = callbacks or Callbacks()

    if image_type != "thermal":
        raise ValueError(
            "Training only supports thermal imagery — the anomaly class "
            "vocabulary and classifier are thermal-only.")

    image_dir = Path(image_dir)
    shapefile = Path(shapefile)
    dem_path = Path(dem_path)
    cameras_xml = Path(cameras_xml)
    geojson = Path(geojson)

    # ---- STAGE 1: load project + import labels ----
    cb.stage(1, 3, "Loading project + labels")
    cb.progress(0, "Loading shapefile, DEM and camera model…", None)

    # output_geojson only seeds a session-file path; use a temp location so we
    # never touch the user's report.
    tmp_out = Path(out_dir) if out_dir else Path(tempfile.mkdtemp(prefix="train_prep_"))
    tmp_out.mkdir(parents=True, exist_ok=True)
    placeholder_geojson = tmp_out / "_prep.geojson"

    project = load_project(
        image_dir, shapefile, dem_path, cameras_xml, placeholder_geojson,
        drone_model=drone_model, image_type=image_type,
    )
    if not project.image_paths:
        raise RuntimeError(f"No JPG images found in {image_dir}")

    cb.progress(5, "Importing annotations from GeoJSON…", None)
    annotations = import_geojson_annotations(project, geojson)
    if not annotations:
        raise RuntimeError(
            "No annotations matched the reference shapefile. Check that the "
            "GeoJSON report and the shapefile cover the same site.")
    cb.log(f"imported {len(annotations)} labelled module(s) from {geojson.name}")

    if cb.should_cancel():
        raise Cancelled()

    # ---- STAGE 2: project referenced images ----
    cb.stage(2, 3, "Projecting modules onto images")
    cache = ProjectionCache(project)
    images = _referenced_images(project, annotations)
    if not images:
        raise RuntimeError(
            "None of the report's image names were found in the image folder. "
            "Point the image folder at the same images the report was built from.")

    total = len(images)
    px_by_stem: dict[str, dict] = {}
    import time as _time
    t0 = _time.time()
    for i, img in enumerate(images, start=1):
        if cb.should_cancel():
            raise Cancelled()
        try:
            cached = cache.get(img.stem)
            if cached is not None:
                pixel_dict = cached[0]
            else:
                pixel_dict, delta_t = cache.compute(img)
                cache.put(img.stem, pixel_dict, delta_t)
        except Exception as e:
            cb.log(f"projection failed for {img.name}: {e}")
            pixel_dict = {}
        px_by_stem[img.stem] = pixel_dict or {}
        frac = i / total
        el = _time.time() - t0
        eta = (el / i * (total - i)) if i else None
        cb.progress(5 + int(70 * frac),
                    f"Projecting modules — {i}/{total} images", eta)

    # Fill each annotated module's pixel polygon from its report image.
    filled = 0
    for rec in annotations.values():
        stem = Path(rec.image_name).stem if rec.image_name else ""
        coords = px_by_stem.get(stem, {}).get(rec.shp_index)
        if coords:
            rec.pixel_coords = coords
            filled += 1
    cb.log(f"filled pixel polygons for {filled}/{len(annotations)} labelled modules")
    if filled == 0:
        raise RuntimeError(
            "Could not project any labelled module onto its image. Verify the "
            "cameras.xml matches these images (same capture/reconstruction).")

    if cb.should_cancel():
        raise Cancelled()

    # ---- STAGE 3: write training_dataset export ----
    cb.stage(3, 3, "Writing training dataset")
    cb.progress(80, "Cropping modules + writing labels…", None)
    training_dir = tmp_out / "training_dataset"
    exporter = TrainingExporter(training_dir)
    image_paths_by_name = {p.name: p for p in project.image_paths}
    exporter.export(annotations, image_paths_by_name, cache)
    cb.progress(100, f"Training export ready — {filled} labelled modules", 0.0)
    cb.log(f"training_dataset written -> {training_dir}")

    return {
        "training_dir": training_dir,
        "n_annotations": filled,
        "n_images": total,
    }
