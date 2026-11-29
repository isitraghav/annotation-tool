# /// script
# requires-python = ">=3.11"
# dependencies = ["pmtiles>=3.2", "Pillow>=10.0", "numpy>=1.26", "opencv-python-headless>=4.8"]
# ///
"""Extract a classification crop dataset from a geojson report + pmtiles orthomosaic(s).

For sites delivered as a georeferenced thermal-ortho pmtiles + an anomaly geojson
(no per-image drone photos + camera poses), this skips the projection step
entirely and crops modules straight out of the ortho tiles.

Usage:
    uv run extract_pmtiles_dataset.py report.geojson ortho1.pmtiles [ortho2.pmtiles ...] \\
        --out yolo_dataset

Output is a standard folder-crop dataset (<out>/<ClassName>/*.jpg) — pass it as a
source to train.py same as any other, e.g.:

    uv run train.py yolo_dataset other_training_dataset --epochs 60
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from annotation_tool.ai.pmtiles_source import build_from_pmtiles


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("geojson", type=Path, help="Anomaly report geojson")
    p.add_argument("pmtiles", type=Path, nargs="+", help="One or more thermal-ortho .pmtiles files")
    p.add_argument("--visual", type=Path, nargs="+", default=None,
                   help="Visual-ortho .pmtiles file(s) (any number of sharded parts — "
                        "addressed as one combined archive). When a feature falls inside "
                        "visual coverage, its crop is channel-packed thermal+visual "
                        "(R=thermal, G=visual, B=blend) instead of thermal-only.")
    p.add_argument("--out", type=Path, default=Path("pmtiles_dataset"),
                   help="Output folder-crop dataset dir")
    p.add_argument("--zoom", type=int, default=None,
                   help="Tile zoom to crop at (default: each archive's max_zoom)")
    p.add_argument("--normal-count", type=int, default=None,
                   help="Synthetic Normal crops to sample (default: matches anomaly count)")
    p.add_argument("--workers", type=int, default=16, help="Tile-fetch/crop thread pool size")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--no-snap", action="store_true",
                   help="Disable edge-alignment snapping (by default each polygon is nudged "
                        "onto the nearest strong rectangle nearby, correcting small "
                        "geojson-projection drift off the real panel)")
    args = p.parse_args()

    if not args.geojson.exists():
        print(f"Error: geojson not found: {args.geojson}", file=sys.stderr)
        sys.exit(1)
    missing = [pt for pt in args.pmtiles if not pt.exists()]
    if args.visual:
        missing += [pt for pt in args.visual if not pt.exists()]
    if missing:
        print(f"Error: pmtiles not found: {missing}", file=sys.stderr)
        sys.exit(1)

    counts = build_from_pmtiles(
        geojson_path=args.geojson,
        pmtiles_paths=args.pmtiles,
        out_dir=args.out.resolve(),
        visual_pmtiles_paths=args.visual,
        zoom=args.zoom,
        normal_count=args.normal_count,
        seed=args.seed,
        max_workers=args.workers,
        snap=not args.no_snap,
    )
    if not counts:
        print("No crops produced.", file=sys.stderr)
        sys.exit(1)

    print(f"\n{sum(counts.values())} crops across {len(counts)} class(es) -> {args.out.resolve()}")
    for cls in sorted(counts):
        print(f"  {cls:<28} {counts[cls]:>6}")


if __name__ == "__main__":
    main()
