"""generate_prerequisites.py — build cameras.xml + DEM.tif from thermal images alone.

Runs inside Agisoft Metashape Professional (needs an activated license). Given a
folder of DJI thermal R-JPEGs, it reconstructs the photogrammetry solution and
writes the two prerequisites the annotation tool consumes, in the exact
coordinate conventions extractor.py / project.py expect:

  * cameras.xml  — camera labels == image file stems, chunk transform in a
                   WGS84-based CRS (local -> ECEF), so lla_to_ecef() is valid.
  * DEM.tif      — exported in EPSG:4326 (lon/lat). project.py samples the DEM
                   with raw lon/lat and never reprojects it, so a UTM DEM would
                   read wrong elevations. Ellipsoidal height -> matches the
                   vertical_offset=0.0 assumption on the metashape path.

The shapefile (panel polygon layout) is NOT generated here — it is plant
as-built data and cannot come from imagery. Supply it separately or draw
polygons manually in the tool.

Run headless:
    metashape.exe -r generate_prerequisites.py --image-dir "C:\\path\\to\\Image"

Or with the standalone licensed module:
    python generate_prerequisites.py --image-dir "C:\\path\\to\\Image"

Outputs land in the image folder by default (so "Auto-detect from folder" in the
setup screen finds cameras.xml + DEM.tif automatically).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

try:
    import Metashape
except ImportError:
    sys.exit(
        "ERROR: this script must run inside Agisoft Metashape "
        "(metashape.exe -r generate_prerequisites.py ...) or with the licensed "
        "Metashape python module on PATH."
    )

# DJI thermal R-JPEG extensions
IMAGE_EXTS = (".jpg", ".jpeg", ".JPG", ".JPEG")

# Quality knobs. downscale: lower = finer/slower. 1 = full res align (thermal is
# low-res, so full res is cheap and helps weak-texture matching).
ALIGN_DOWNSCALE = 1        # matchPhotos accuracy: 0=highest,1=high,2=medium...
DEPTH_DOWNSCALE = 2        # buildDepthMaps quality: 1=ultra,2=high,4=medium...


def _find_images(image_dir: Path) -> list[str]:
    seen: dict[str, str] = {}
    for ext in IMAGE_EXTS:
        for p in image_dir.glob(f"*{ext}"):
            seen.setdefault(str(p).lower(), str(p))
    return sorted(seen.values())


def _build_point_cloud(chunk) -> object:
    """Handle the 1.8 (DenseCloud) vs 2.x (PointCloud) API split."""
    if hasattr(chunk, "buildPointCloud"):          # Metashape 2.x
        chunk.buildDepthMaps(downscale=DEPTH_DOWNSCALE,
                             filter_mode=Metashape.MildFiltering)
        chunk.buildPointCloud()
        return Metashape.PointCloudData
    # Metashape 1.8
    chunk.buildDepthMaps(downscale=DEPTH_DOWNSCALE,
                        filter_mode=Metashape.MildFiltering)
    chunk.buildDenseCloud()
    return Metashape.DenseCloudData


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--image-dir", required=True,
                    help="Folder of DJI thermal R-JPEGs")
    ap.add_argument("--output-dir", default=None,
                    help="Where to write cameras.xml + DEM.tif "
                         "(default: same as --image-dir)")
    ap.add_argument("--project", default=None,
                    help="Metashape .psx project path to save (default: "
                         "<output-dir>/reconstruction.psx)")
    ap.add_argument("--dem-name", default="DEM.tif")
    ap.add_argument("--cameras-name", default="cameras.xml")
    args = ap.parse_args()

    image_dir = Path(args.image_dir)
    if not image_dir.is_dir():
        sys.exit(f"ERROR: image-dir not found: {image_dir}")
    out_dir = Path(args.output_dir) if args.output_dir else image_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    photos = _find_images(image_dir)
    if not photos:
        sys.exit(f"ERROR: no JPEG images in {image_dir}")
    print(f"Found {len(photos)} images")

    wgs84 = Metashape.CoordinateSystem("EPSG::4326")

    doc = Metashape.Document()
    psx = Path(args.project) if args.project else (out_dir / "reconstruction.psx")
    doc.save(str(psx))
    chunk = doc.addChunk()

    # --- Load + reference. DJI R-JPEGs carry WGS84 GPS in EXIF; Metashape reads
    #     it as the reference, which georeferences the whole solve. ------------
    chunk.addPhotos(photos)
    chunk.crs = wgs84
    print(f"Added {len(chunk.cameras)} cameras; CRS = {chunk.crs}")

    # --- Sparse: match + align. reference_preselection uses GPS to cut the
    #     match search — big speedup and more robust on low-contrast thermal. --
    chunk.matchPhotos(
        downscale=ALIGN_DOWNSCALE,
        generic_preselection=True,
        reference_preselection=True,
    )
    chunk.alignCameras()
    aligned = sum(1 for c in chunk.cameras if c.transform is not None)
    print(f"Aligned {aligned}/{len(chunk.cameras)} cameras")
    if aligned == 0:
        sys.exit("ERROR: alignment produced zero cameras — thermal contrast or "
                 "overlap too low. Pre-stretch images or raise overlap.")
    doc.save()

    # --- Dense + DEM ----------------------------------------------------------
    source = _build_point_cloud(chunk)
    doc.save()
    chunk.buildDem(source_data=source, crs=wgs84)
    doc.save()

    # --- Export in the exact conventions the annotation tool expects ----------
    cameras_out = out_dir / args.cameras_name
    dem_out = out_dir / args.dem_name

    chunk.exportCameras(str(cameras_out), format=Metashape.CamerasFormatXML)
    print(f"Wrote {cameras_out}")

    chunk.exportRaster(
        str(dem_out),
        source_data=Metashape.ElevationData,
        image_format=Metashape.ImageFormatTIFF,
        crs=wgs84,                       # MUST be 4326 — project.py samples lon/lat
    )
    print(f"Wrote {dem_out}")

    doc.save()
    print("\nDone. In the annotation tool: pick this image folder, click "
          "'Auto-detect from folder' — cameras.xml + DEM.tif are found. "
          "Supply or draw the panel shapefile separately.")


if __name__ == "__main__":
    main()
