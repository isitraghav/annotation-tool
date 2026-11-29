# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "ultralytics",
#   "torch",
#   "torchvision",
#   "Pillow>=10.0",
#   "numpy>=1.26",
#   "geopandas>=0.14",
#   "shapely>=2.0",
#   "pyogrio>=0.7",
#   "pmtiles>=3.2",
# ]
#
# [tool.uv]
# extra-index-url = ["https://download.pytorch.org/whl/cu128"]
# ///
"""Detect solar panels across a pmtiles ortho with a trained OBB model --
no shapefile, no camera poses -- and write the detections as a shapefile
+ GeoJSON + a quick-look overview PNG.

Usage:
    uv run detect_pmtiles.py panel_detector.pt ortho1.pmtiles [ortho2.pmtiles ...] \\
        --out detected_251

Writes <out>/detected_panels.shp, detected_panels.geojson, and
detected_panels_overview.png (whole site, low-zoom, detections outlined
in red) to the given --out directory.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from annotation_tool.ai.detect_pmtiles import Callbacks, detect_panels_from_pmtiles


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("model", type=Path, help="Trained YOLO-OBB panel detector (.pt)")
    p.add_argument("pmtiles", type=Path, nargs="+", help="One or more ortho .pmtiles files (sharded parts OK)")
    p.add_argument("--out", type=Path, default=Path("detected_panels_out"), help="Output directory")
    p.add_argument("--chip-size", type=int, default=1024)
    p.add_argument("--overlap", type=float, default=0.15)
    p.add_argument("--zoom", type=int, default=None, help="Defaults to the ortho's max zoom")
    p.add_argument("--conf", type=float, default=0.3, help="Detection confidence threshold")
    p.add_argument("--nms-iou", type=float, default=0.3, help="Overlap threshold for collapsing "
                                                               "duplicate detections from overlapping chips")
    p.add_argument("--device", default=None, help="'0' for first GPU, 'cpu' to force CPU; "
                                                    "defaults to whatever ultralytics picks")
    args = p.parse_args()

    def _log(line: str):
        print(line, flush=True)

    def _progress(pct, detail, eta):
        eta_s = f" eta={eta:.0f}s" if eta is not None else ""
        print(f"  [{pct:3d}%] {detail}{eta_s}", flush=True)

    cb = Callbacks(
        stage=lambda idx, total, name: print(f"\n== stage {idx}/{total}: {name} ==", flush=True),
        progress=_progress,
        log=_log,
        should_cancel=lambda: False,
    )

    info = detect_panels_from_pmtiles(
        pmtiles_paths=args.pmtiles,
        model_path=args.model,
        chip_size=args.chip_size,
        overlap=args.overlap,
        zoom=args.zoom,
        conf=args.conf,
        nms_iou=args.nms_iou,
        device=args.device,
        out_dir=args.out,
        callbacks=cb,
    )

    print(f"\n{info['n_detections']} panels detected")
    print(f"shapefile -> {info['shapefile']}")
    print(f"geojson   -> {info['geojson']}")
    print(f"overview  -> {info['overview_png']}")


if __name__ == "__main__":
    main()
