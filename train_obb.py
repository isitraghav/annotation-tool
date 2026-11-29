# /// script
# requires-python = ">=3.11"
# dependencies = ["ultralytics", "torch", "torchvision", "Pillow>=10.0", "numpy>=1.26"]
#
# [tool.uv]
# extra-index-url = ["https://download.pytorch.org/whl/cu128"]
# ///
"""Train the YOLO-OBB module detector that generate.detect turns into shapefiles.

Trains — or fine-tunes — an oriented-bounding-box detector on a dataset built by
annotation_tool.ai.prepare_obb (images/ + labels/ + data.yaml, single "module"
class). The produced best.pt is the same format generate.detect loads.

Usage:
    uv run train_obb.py <data.yaml> [options]

    uv run train_obb.py obb_dataset/data.yaml --model yolo11s-obb.pt --epochs 100
    uv run train_obb.py obb_dataset/data.yaml --model models/pv_s1024.pt   # fine-tune
    uv run train_obb.py --resume runs/obb/pv_detector/weights/last.pt
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from annotation_tool.ai.train_markers import EMIT as _EMIT, marker as _marker


def main() -> None:
    p = argparse.ArgumentParser(
        description="Train the YOLO-OBB module detector.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("data", nargs="?", type=Path, help="Path to data.yaml")
    p.add_argument("--model", default="yolo11n-obb.pt",
                   help="Starting weights (auto-downloaded if absent)")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--imgsz", type=int, default=1024)
    p.add_argument("--batch", type=int, default=16, help="-1 for auto")
    p.add_argument("--workers", type=int, default=2,
                   help="Dataloader worker processes. Each one re-imports torch/CUDA "
                        "in its own process, so ultralytics' default of 8 can exceed a "
                        "constrained machine's page file (WinError 1455) — keep this low "
                        "on small/low-memory boxes.")
    p.add_argument("--plots", action="store_true", default=False,
                   help="Generate training-batch/label preview images. Off by default: "
                        "on a low-memory box, the background thumbnail-plotting thread "
                        "competing with training for RAM/VRAM is a real OOM risk for no "
                        "training-quality benefit — it's a visualization convenience only.")
    p.add_argument("--name", default="pv_detector",
                   help="Run name saved under runs/obb/")
    p.add_argument("--out", type=Path, help="Copy best.pt here after training")
    p.add_argument("--resume", type=Path, metavar="LAST_PT",
                   help="Resume from a last.pt checkpoint (ignores data)")
    args = p.parse_args()

    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

    # ── resume path ───────────────────────────────────────────────────────────
    if args.resume:
        ckpt = args.resume.resolve()
        if not ckpt.exists():
            print(f"Error: checkpoint not found: {ckpt}", file=sys.stderr)
            sys.exit(1)
        from ultralytics import YOLO
        print(f"Resuming from {ckpt}\n")
        YOLO(str(ckpt)).train(resume=True)
        print("\nDone.")
        return

    if not args.data or not args.data.exists():
        print("No data.yaml. Pass the dataset config built by prepare_obb.",
              file=sys.stderr)
        sys.exit(1)
    data_yaml = args.data.resolve()

    import torch
    from ultralytics import YOLO

    device = 0 if torch.cuda.is_available() else "cpu"
    print(f"Data  : {data_yaml}")
    print(f"Model : {args.model}")
    print(f"Epochs: {args.epochs}   Imgsz: {args.imgsz}   "
          f"Batch: {'auto' if args.batch == -1 else args.batch}   Device: {device}")
    print(f"Run   : runs/obb/{args.name}\n")
    _marker(f"@TOTAL {args.epochs} 1")

    model = YOLO(args.model)

    if _EMIT:
        def _epoch_marker(trainer):
            cur = int(getattr(trainer, "epoch", 0)) + 1
            tot = int(getattr(trainer, "epochs", args.epochs))
            _marker(f"@EPOCH {cur} {tot}")
        model.add_callback("on_fit_epoch_end", _epoch_marker)

    model.train(
        data=str(data_yaml),
        task="obb",
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        workers=args.workers,
        name=args.name,
        project=str(_HERE / "runs" / "obb"),
        device=device,
        amp=True,
        cache="disk",
        cos_lr=True,
        exist_ok=True,
        plots=args.plots,
    )

    best_pt = _HERE / "runs" / "obb" / args.name / "weights" / "best.pt"
    if args.out and best_pt.is_file():
        try:
            import shutil
            args.out.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(best_pt, args.out)
            print(f"Weights copied -> {args.out}")
        except Exception as e:  # noqa: BLE001
            print(f"WARN could not copy weights to {args.out}: {e}", file=sys.stderr)

    print("\nDone.")
    print(f"Weights -> {best_pt}")
    _marker(f"@RESULT {best_pt}")


if __name__ == "__main__":
    main()
