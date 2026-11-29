# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "pmtiles>=3.2",
#   "Pillow>=10.0",
#   "numpy>=1.26",
#   "geopandas>=0.14",
#   "shapely>=2.0",
#   "pyogrio>=0.7",
#   "opencv-python-headless>=4.8",
# ]
# ///
"""Build a YOLO-OBB module-detection dataset from a pmtiles ortho + shapefile.

For sites with only a finished, georeferenced pmtiles orthomosaic and a
panel-layout shapefile (no raw drone photos + cameras.xml + DEM to project
through — see ai/prepare_obb.py for that path instead), this cuts the ortho
into a grid of overlapping training-image chips and writes a YOLO-OBB label
for every shapefile panel that lands fully inside a chip. Output feeds
train_obb.py exactly like ai/prepare_obb.py's dataset does.

Usage:
    uv run build_obb_pmtiles_dataset.py panels.shp ortho1.pmtiles [ortho2.pmtiles ...] \\
        --out obb_dataset

    uv run train_obb.py obb_dataset/data.yaml --model models/pv_s1024.pt --epochs 100
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from annotation_tool.ai.prepare_obb_pmtiles import Callbacks, build_obb_from_pmtiles


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("shapefile", type=Path, help="Panel-layout shapefile (.shp)")
    p.add_argument("pmtiles", type=Path, nargs="+", help="One or more ortho .pmtiles files (sharded parts OK)")
    p.add_argument("--out", type=Path, default=Path("obb_pmtiles_dataset"), help="Output dataset directory")
    p.add_argument("--chip-size", type=int, default=1024, help="Training image chip size (px)")
    p.add_argument("--overlap", type=float, default=0.15, help="Fractional overlap between adjacent chips")
    p.add_argument("--zoom", type=int, default=None, help="Tile zoom (defaults to the ortho's max zoom)")
    p.add_argument("--val-split", type=float, default=0.2)
    p.add_argument("--min-area-px", type=float, default=20.0, help="Discard panels smaller than this in a chip")
    p.add_argument("--no-snap", action="store_false", dest="snap", default=True,
                   help="Disable nudging each panel polygon onto the nearest strong rectangular "
                        "edge before labelling -- on by default, since a shapefile surveyed "
                        "separately from the ortho commonly has a small but consistent geo-"
                        "registration drift, and training on unsnapped labels teaches the "
                        "detector that exact same offset (confirmed on plant 248/urja: every "
                        "label sat off the real panel by the same few meters).")
    p.add_argument("--seed", type=int, default=42)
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

    info = build_obb_from_pmtiles(
        shapefile=args.shapefile,
        pmtiles_paths=args.pmtiles,
        chip_size=args.chip_size,
        overlap=args.overlap,
        zoom=args.zoom,
        val_split=args.val_split,
        min_area_px=args.min_area_px,
        snap=args.snap,
        seed=args.seed,
        out_dir=args.out,
        callbacks=cb,
    )

    print(f"\nDataset ready: {info['n_images']} images, {info['n_boxes']} boxes")
    print(f"data.yaml -> {info['data_yaml']}")


if __name__ == "__main__":
    main()
