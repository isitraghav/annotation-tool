# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "numpy>=1.26",
#   "geopandas>=0.14",
#   "shapely>=2.0",
#   "rasterio>=1.3",
#   "pyproj>=3.6",
#   "pyogrio>=0.7",
#   "ultralytics",
#   "scikit-learn>=1.3",
#   "scipy>=1.11",
#   "torch",
#   "torchvision",
# ]
#
# # GPU (CUDA) torch — SAFE here because this runs as its own process, with no
# # Qt/GDAL loaded. The main app pins CPU torch (CUDA c10.dll fails DLL init
# # inside the Qt/GDAL process, WinError 1114); this isolated CLI sidesteps that
# # so YOLO-OBB detection can use the GPU.
# [tool.uv.sources]
# torch = { index = "pytorch-cu124" }
# torchvision = { index = "pytorch-cu124" }
#
# [[tool.uv.index]]
# name = "pytorch-cu124"
# url = "https://download.pytorch.org/whl/cu124"
# explicit = true
# ///
"""Isolated GPU detection worker.

Run by pipeline.py in a separate process (via `uv run`) so YOLO-OBB can use CUDA
torch without loading it inside the crash-prone Qt/GDAL app process. Emits machine
lines on stdout that the parent parses:

    @PROGRESS <done> <total>
    @RESULT   <n_modules>

Everything else on stdout is forwarded to the parent's log.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Make the repo's annotation_tool package importable when run as a bare script.
_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from annotation_tool.generate import detect  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--images", required=True)
    ap.add_argument("--cameras", required=True)
    ap.add_argument("--dem", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--imgsz", type=int, default=1024)
    ap.add_argument("--conf", type=float, default=0.3)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--reuse", action="store_true")
    a = ap.parse_args()

    def prog(done, total):
        print(f"@PROGRESS {done} {total}", flush=True)

    def log(msg):
        print(msg, flush=True)

    # Report the actual device chosen (falls back to cpu if CUDA absent).
    try:
        import torch
        log(f"torch {torch.__version__}  cuda_available={torch.cuda.is_available()}")
    except Exception as e:
        log(f"torch import note: {e}")

    n = detect.detect_to_shapefile(
        a.weights, a.images, a.cameras, a.dem, a.out,
        conf=a.conf, imgsz=a.imgsz, device=a.device, reuse=a.reuse,
        progress_cb=prog, log=log,
    )
    print(f"@RESULT {n}", flush=True)


if __name__ == "__main__":
    main()
