# /// script
# requires-python = ">=3.11"
# dependencies = ["ultralytics", "torch", "torchvision", "Pillow>=10.0", "numpy>=1.26"]
#
# [tool.uv]
# extra-index-url = ["https://download.pytorch.org/whl/cu128"]
# ///
"""Train the per-module thermal anomaly classifier (YOLO-cls).

The model classifies one solar module at a time as Normal or a specific anomaly.
It is trained on module crops built from any mix of:

  * folder-crop datasets   — <dir>/<ClassName>/*.jpg  (e.g. extract_dataset.py output)
  * app training exports    — <dir>/{images,labels}/train  (the tool's export format)

Both are merged into a single classification dataset via the shared
crop_module preprocessing, so training pixels match in-editor inference exactly.

Usage:
    uv run train.py <source> [<source> ...] [options]

    uv run train.py yolo_dataset
    uv run train.py /projects/siteA/training_dataset /projects/siteB/yolo_dataset --epochs 60
    uv run train.py --paths-file datasets.txt --model yolo11s-cls.pt --imgsz 96
    uv run train.py --resume runs/classify/thermal_anomaly_clf/weights/last.pt
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
from pathlib import Path

# Make the annotation_tool package + sibling helpers importable when run standalone.
_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from annotation_tool.ai.train_markers import EMIT as _EMIT, marker as _marker


def _read_paths_file(paths_file: Path) -> list[Path]:
    out: list[Path] = []
    for raw in paths_file.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if (line[0] in "\"'") and line[-1] == line[0]:
            line = line[1:-1].strip()
        out.append(Path(line))
    return out


def main() -> None:
    p = argparse.ArgumentParser(
        description="Train the per-module thermal anomaly classifier.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("sources", nargs="*", type=Path,
                   help="Folder-crop dirs and/or app training_dataset exports")
    p.add_argument("--paths-file", type=Path, metavar="FILE",
                   help="Text file of source paths, one per line (quotes optional)")
    p.add_argument("--out", type=Path, default=None,
                   help="Where to build the merged classification dataset "
                        "(default: a system-temp dir, NOT the repo — this repo "
                        "lives under OneDrive, and OneDrive's sync/AV scanning "
                        "on the thousands of small cached files here has caused "
                        "real slowdowns and file corruption; keep it out of any "
                        "synced folder)")
    p.add_argument("--model", default="yolo11n-cls.pt",
                   help="Starting weights (auto-downloaded if absent)")
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--imgsz", type=int, default=64)
    p.add_argument("--batch", type=int, default=64, help="-1 for auto")
    p.add_argument("--val-split", type=float, default=0.2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--name", default="thermal_anomaly_clf",
                   help="Run name saved under runs/classify/")
    p.add_argument("--resume", type=Path, metavar="LAST_PT",
                   help="Resume training from a last.pt checkpoint (ignores sources)")
    p.add_argument("--keep-dataset", action="store_true",
                   help="Keep the built dataset dir after training")
    p.add_argument("--rebuild", action="store_true",
                   help="Delete and rebuild the dataset dir if it exists")
    p.add_argument("--dry-run", action="store_true",
                   help="Build the dataset and report counts, skip training")
    p.add_argument("--include-unreviewed-ai", action="store_true",
                   help="Include raw AI-scan predictions that were never confirmed "
                        "or corrected by a human (default: excluded — training on "
                        "the model's own unreviewed guesses is circular)")
    args = p.parse_args()
    if args.out is None:
        import tempfile
        args.out = Path(tempfile.gettempdir()) / "sylo_train_cache" / f"{args.name}_classify_dataset"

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

    # ── gather sources ────────────────────────────────────────────────────────
    sources: list[Path] = list(args.sources)
    if args.paths_file:
        sources.extend(_read_paths_file(args.paths_file))
    sources = [s.resolve() for s in sources if s.exists()]
    if not sources:
        print("No valid sources. Pass folder-crop dirs and/or training_dataset "
              "exports, or --paths-file.", file=sys.stderr)
        sys.exit(1)

    print(f"Sources ({len(sources)}):")
    for s in sources:
        print(f"  {s}")

    # ── build merged classification dataset ───────────────────────────────────
    from annotation_tool.ai.dataset import build_classify_dataset

    out_dir = args.out.resolve()
    if args.rebuild and out_dir.exists():
        shutil.rmtree(out_dir)

    print(f"\nBuilding classification dataset -> {out_dir}")
    counts = build_classify_dataset(
        sources, out_dir, args.val_split, args.seed,
        include_unreviewed_ai=args.include_unreviewed_ai,
    )
    if not counts:
        print("No crops produced from the given sources.", file=sys.stderr)
        sys.exit(1)

    total = sum(counts.values())
    _marker(f"@TOTAL {total} {len(counts)}")
    print(f"\n{total} crops across {len(counts)} class(es):")
    for cls in sorted(counts):
        print(f"  {cls:<28} {counts[cls]:>6}")
    if "Normal" not in counts:
        print("\nWarning: no Normal samples — classifier can't learn the healthy "
              "class. Add a folder-crop dataset that includes a Normal/ folder.",
              file=sys.stderr)

    if args.dry_run:
        print("\nDry run — skipping training.")
        return

    # ── train ─────────────────────────────────────────────────────────────────
    import torch
    from ultralytics import YOLO

    device = 0 if torch.cuda.is_available() else "cpu"
    print(f"\nModel : {args.model}")
    print(f"Epochs: {args.epochs}   Imgsz: {args.imgsz}   "
          f"Batch: {'auto' if args.batch == -1 else args.batch}   Device: {device}")
    print(f"Run   : runs/classify/{args.name}\n")

    model = YOLO(args.model)
    if getattr(model, "task", None) not in (None, "classify"):
        print(
            f"\nError: '{args.model}' is a {model.task} checkpoint, not a "
            "classifier. Point --model at a *-cls.pt (e.g. yolo11n-cls.pt, "
            "the default) or a previous run's runs/classify/*/weights/best.pt.",
            file=sys.stderr,
        )
        sys.exit(1)

    if _EMIT:
        def _epoch_marker(trainer):
            cur = int(getattr(trainer, "epoch", 0)) + 1
            tot = int(getattr(trainer, "epochs", args.epochs))
            _marker(f"@EPOCH {cur} {tot}")
        model.add_callback("on_fit_epoch_end", _epoch_marker)

    model.train(
        data=str(out_dir),
        task="classify",
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        name=args.name,
        device=device,
        amp=True,
        cache="ram",
        cos_lr=True,
        fliplr=0.5,
        exist_ok=True,
        plots=True,
        # workers=0: dataset is already RAM-cached in the main process; spawning
        # worker processes on Windows re-pickles it to each child over the spawn
        # mechanism (no fork), which is what was crashing with
        # "OSError: [Errno 22] Invalid argument" / truncated pickle. Not needed
        # for speed anyway at 64px images — the GPU is the bottleneck, not I/O.
        workers=0,
    )

    if not args.keep_dataset:
        shutil.rmtree(out_dir, ignore_errors=True)

    best_pt = _HERE / "runs" / "classify" / args.name / "weights" / "best.pt"

    # The app loads ONNX, not .pt (ai/classifier.py runs onnxruntime so the
    # shipped bundle carries no PyTorch). Exporting here - inside the training
    # subprocess, which already has torch and ultralytics loaded - is what
    # makes a freshly trained model usable without a separate conversion step.
    try:
        from ultralytics import YOLO as _YOLO

        best_onnx = Path(_YOLO(str(best_pt)).export(
            format="onnx", imgsz=args.imgsz, opset=17, dynamic=True))
    except Exception as exc:  # noqa: BLE001
        best_onnx = None
        print(f"ONNX export failed: {exc}", file=sys.stderr)
        print("The .pt is still on disk, but the app cannot load it until it "
              "is converted - run tools/export_models.py.", file=sys.stderr)

    print("Done.")
    print(f"Weights -> runs/classify/{args.name}/weights/best.pt")
    if best_onnx:
        print(f"ONNX    -> {best_onnx}")
    # @RESULT is what the app copies to the user's chosen output path, so it
    # names the ONNX whenever there is one.
    _marker(f"@RESULT {best_onnx or best_pt}")


if __name__ == "__main__":
    main()
