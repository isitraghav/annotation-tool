# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "geopandas>=0.14",
#     "rasterio>=1.3",
#     "shapely>=2.0",
#     "numpy>=1.26",
#     "scipy>=1.11",
#     "scikit-learn>=1.3",
#     "torch",
#     "Pillow>=10.0",
#     "piexif>=1.1",   # extractor.py (via load_project -> extractor)
#     "tqdm>=4.0",     # extractor.py
#     "matplotlib>=3.7",  # report PNGs (confusion matrix, feature correlation, training curve)
# ]
#
# [tool.uv]
# extra-index-url = ["https://download.pytorch.org/whl/cu128"]
# ///
"""Train the non-YOLO hotspot/pattern anomaly classifier. GPU required.

An alternative to the YOLO-cls image classifier (train.py): reduces each
annotated module to a small numeric feature vector — delta-T, temperature
statistics, and the shape/position of its hottest region (see
annotation_tool/ai/hotspot_features.py) — and fits a small MLP over those
numbers. Training requires CUDA (refuses to run on CPU — this is a tiny
network so training is fast on any GPU; the point is to keep results
reproducible and not silently train a materially different model on
whatever hardware happens to be free). Inference is CPU-only and cheap (see
ai/hotspot_classifier.py) — this is a second, independent diagnostic signal
the app can run alongside the image classifier (bound to the O key, set its
path under Settings -> Model -> Hotspot Pattern Classifier).

Usage:
    uv run train_hotspot.py --images DIR --shapefile modules.shp \\
        --dem DEM.tif --cameras cameras.xml --geojson report.geojson \\
        --out hotspot_model.pt
"""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from annotation_tool.ai import classes
from annotation_tool.ai.hotspot_features import (
    FEATURE_NAMES, batch_crop_and_baseline, features_from_crop,
)
from annotation_tool.ai.prepare import import_geojson_annotations
from annotation_tool.ai.train_markers import marker as _marker
from annotation_tool.data.project import load_project


# A class with fewer real samples than this is flagged as statistically
# unreliable (its precision/recall in the report is noise, not signal).
MIN_CLASS_SAMPLES = 20

# Train-split classes below this get filled up to it with jittered
# duplicates (Gaussian noise scaled by each feature's own std, same idea as
# ai/dataset.py's image-augmentation oversampling for the YOLO classifier,
# adapted to tabular features). Val stays real-samples-only — it must not be
# inflated with synthetic points or the reported accuracy would be a lie.
MIN_CLASS_TRAIN = 30


def _oversample_minority(X_train, y_train, feat_std, min_count: int, seed: int):
    """Fill each train-split class below min_count with jittered duplicates
    of its own real rows. Returns (X_train, y_train) with extras appended."""
    import numpy as np
    rng = np.random.default_rng(seed)
    extra_X, extra_y = [], []
    for c in np.unique(y_train):
        idx = np.where(y_train == c)[0]
        deficit = min_count - len(idx)
        if deficit <= 0:
            continue
        for i in range(deficit):
            src = X_train[idx[i % len(idx)]]
            noise = rng.normal(0.0, 0.08, size=src.shape) * feat_std
            extra_X.append(src + noise)
            extra_y.append(c)
    if not extra_X:
        return X_train, y_train
    return np.vstack([X_train, np.array(extra_X)]), np.concatenate([y_train, np.array(extra_y)])


def _intr_wh(project, img_path: Path) -> tuple[int, int] | None:
    """Resolution the projected polygons are expressed in (camera intrinsics,
    falling back to the image file's own pixel size)."""
    try:
        pose = project.model.cameras.get(img_path.stem)
        intr = project.model.sensors.get(pose.sensor_id)
        return int(intr.width), int(intr.height)
    except Exception:
        pass
    try:
        from PIL import Image
        with Image.open(img_path) as im:
            return im.width, im.height
    except Exception:
        return None


def _thermal_array(img_path: Path, drone_model: str):
    from annotation_tool.ai.preprocess import _ensure_sdk_path
    _ensure_sdk_path()
    from dji_thermal import get_thermal_array
    return get_thermal_array(str(img_path), drone_model)


def _idx_to_folder() -> dict:
    """Training-export class index -> classification folder name (same
    mapping ai/dataset.py's _idx_to_folder uses, so extra_sources here read
    the exact label vocabulary the app's training_dataset/ export writes)."""
    from annotation_tool.data.anomaly_types import ANOMALY_TO_CLASS_IDX, NORMAL_CLASS_IDX
    idx_to_anomaly = {v: k for k, v in ANOMALY_TO_CLASS_IDX.items()}
    mapping = {i: classes.anomaly_to_folder(a) for i, a in idx_to_anomaly.items()}
    mapping[NORMAL_CLASS_IDX] = classes.NORMAL
    return mapping


def _load_provenance(training_dir: Path) -> dict:
    """{"<image_stem>::<line_index>": source_tag}, or {} if this export
    predates provenance tracking. See data/training_exporter.py's
    _write_provenance and AnnotationRecord.source."""
    p = training_dir / "provenance.json"
    if not p.is_file():
        return {}
    try:
        import json
        return json.loads(p.read_text())
    except Exception:
        return {}


def extra_source_samples(
    training_dir: Path, drone_model: str = "M3T", include_unreviewed_ai: bool = False,
) -> tuple[list[list[float]], list[str]]:
    """Pull hotspot-feature samples straight from an existing training_dataset/
    export (images/train + labels/train, YOLO polygon-label format — the same
    export the app's own anomaly-classifier trainer produces/consumes, see
    data/training_exporter.py and screens/train_screen.py's "Extra crop
    datasets" list).

    No shapefile/DEM/cameras.xml needed here: the export's images/train/*.jpg
    are full source images (not pre-cropped — the classify-time crop only
    happens later, in ai/dataset.py's _export_items) and labels/train/*.txt
    already carries each polygon in that image's own normalized pixel space,
    so this reads the raw thermal frame directly and rescales its labels into
    absolute pixel coords instead of projecting through a camera model.

    include_unreviewed_ai: when False (the default), skips label lines whose
    provenance.json tag is a raw, never-human-reviewed AI-scan prediction —
    training on the model's own unreviewed guesses is circular. Lines with
    no provenance entry (exports predating this feature) are still included.
    """
    img_dir = training_dir / "images" / "train"
    lbl_dir = training_dir / "labels" / "train"
    X: list[list[float]] = []
    y: list[str] = []
    if not img_dir.is_dir() or not lbl_dir.is_dir():
        print(f"  skip (not a training_dataset/ folder — expected images/train + "
              f"labels/train): {training_dir}")
        return X, y

    idx_to_folder = _idx_to_folder()
    provenance = _load_provenance(training_dir)
    skipped_unreviewed = 0
    label_files = sorted(lbl_dir.glob("*.txt"))
    for i, lbl_path in enumerate(label_files, start=1):
        if lbl_path.stat().st_size == 0:
            continue
        img_path = next(
            (img_dir / (lbl_path.stem + ext) for ext in (".jpg", ".JPG", ".jpeg", ".png")
             if (img_dir / (lbl_path.stem + ext)).exists()),
            None,
        )
        if img_path is None:
            continue
        try:
            thermal = _thermal_array(img_path, drone_model)
        except Exception as e:
            print(f"  [{i}/{len(label_files)}] {img_path.name}: thermal decode failed ({e}), skipping")
            continue
        th, tw = thermal.shape

        cls_by_line: dict[int, int] = {}
        poly_by_line: dict[int, list] = {}
        for line_idx, line in enumerate(lbl_path.read_text().splitlines()):
            parts = line.split()
            if len(parts) < 7:
                continue
            try:
                cls_idx = int(parts[0])
                norm_coords = [float(v) for v in parts[1:]]
            except ValueError:
                continue
            poly_by_line[line_idx] = [[norm_coords[j] * tw, norm_coords[j + 1] * th]
                                       for j in range(0, len(norm_coords), 2)]
            cls_by_line[line_idx] = cls_idx

        # Crop+mask every module once and get the array-wide baseline (over
        # every module in this image, not just labeled ones, matching
        # build_dataset) in the same pass, instead of cropping once for the
        # baseline and again per module.
        cropped, baseline = batch_crop_and_baseline(thermal, poly_by_line)

        n_before = len(X)
        for line_idx, (crop, mask) in cropped.items():
            label = idx_to_folder.get(cls_by_line[line_idx])
            if label is None:
                continue
            if not include_unreviewed_ai:
                tag = provenance.get(f"{lbl_path.stem}::{line_idx}")
                if tag == "ai":
                    skipped_unreviewed += 1
                    continue
            feats = features_from_crop(crop, mask, baseline_mean_t=baseline)
            if feats is None:
                continue
            X.append(feats)
            y.append(label)
        print(f"  [{i}/{len(label_files)}] {img_path.name}: {len(X) - n_before} samples")

    if skipped_unreviewed:
        print(f"  skipped {skipped_unreviewed} never-reviewed AI-scan prediction(s) "
              f"(--include-unreviewed-ai to keep them)")

    return X, y


def build_dataset(
    image_dir: Path, shapefile: Path, dem_path: Path, cameras_xml: Path,
    geojson: Path, drone_model: str = "M3T", normal_keep_pct: int = 20,
    seed: int = 42,
) -> tuple[list[list[float]], list[str]]:
    """Walk every image the report references, project its modules, and turn
    each labeled (and a sample of unlabeled/healthy) module into a feature
    row. Returns (X, y) ready for a scikit-learn classifier."""
    from annotation_tool.data.projection_cache import ProjectionCache

    placeholder_geojson = image_dir / "_train_hotspot_placeholder.geojson"
    project = load_project(
        image_dir, shapefile, dem_path, cameras_xml, placeholder_geojson,
        drone_model=drone_model, image_type="thermal",
    )
    annotations = import_geojson_annotations(project, geojson)
    if not annotations:
        raise RuntimeError(
            "No annotations matched the reference shapefile. Check that the "
            "GeoJSON report and the shapefile cover the same site.")

    by_image: dict[str, list] = {}
    for rec in annotations.values():
        if rec.image_name:
            by_image.setdefault(rec.image_name, []).append(rec)

    wanted_names = set(by_image)
    images = [p for p in project.image_paths if p.name in wanted_names]
    if not images:
        raise RuntimeError(
            "None of the report's image names were found in the image folder.")

    cache = ProjectionCache(project)
    rng = random.Random(seed)
    X: list[list[float]] = []
    y: list[str] = []
    n_img = len(images)

    for i, img_path in enumerate(images, start=1):
        cached = cache.get(img_path.stem)
        pixel_dict = cached[0] if cached is not None else cache.compute(img_path)[0]
        if not pixel_dict:
            print(f"[{i}/{n_img}] {img_path.name}: no projected modules, skipping")
            continue
        try:
            thermal = _thermal_array(img_path, drone_model)
        except Exception as e:
            print(f"[{i}/{n_img}] {img_path.name}: thermal decode failed ({e}), skipping")
            continue

        th, tw = thermal.shape
        wh = _intr_wh(project, img_path)
        sx = (tw / wh[0]) if wh else 1.0
        sy = (th / wh[1]) if wh else 1.0

        scaled_by_idx = {
            shp_idx: [[p[0] * sx, p[1] * sy] if p is not None else None for p in coords]
            for shp_idx, coords in pixel_dict.items()
        }
        # Crop+mask every module once and get the array-wide baseline (over
        # every module projected onto this image, not just the labeled ones,
        # so rel_mean_t/rel_peak_t reflect the whole array) in the same pass,
        # instead of cropping once for the baseline and again per module.
        cropped, baseline = batch_crop_and_baseline(thermal, scaled_by_idx)

        recs_by_idx = {r.shp_index: r for r in by_image.get(img_path.name, [])}
        n_before = len(X)
        for shp_idx, (crop, mask) in cropped.items():
            rec = recs_by_idx.get(shp_idx)
            if rec is not None:
                if rec.anomaly in ("None", ""):
                    continue
                label = classes.anomaly_to_folder(rec.anomaly)
            else:
                if rng.random() * 100 >= normal_keep_pct:
                    continue
                label = classes.NORMAL

            feats = features_from_crop(crop, mask, baseline_mean_t=baseline)
            if feats is None:
                continue
            X.append(feats)
            y.append(label)

        print(f"[{i}/{n_img}] {img_path.name}: {len(X) - n_before} samples")

    return X, y


def _save_report(
    *, out_path: Path, model, device, feat_mean, feat_std, class_list: list[str],
    X, y, counts: dict, cm, history: dict, report_text: str, cm_text: str,
    best_val_acc: float, X_val, y_val, seed: int,
) -> Path:
    """Write a <out_stem>_report/ folder next to the saved model: confusion
    matrix, feature-correlation matrix, training curve, class-balance chart
    and permutation feature-importance as PNGs, a text summary, and a copy
    of the weights — everything needed to sanity-check a run without
    re-deriving it from the console log."""
    import numpy as np
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import shutil as _shutil
    import torch as _torch

    report_dir = out_path.with_name(out_path.stem + "_report")
    report_dir.mkdir(parents=True, exist_ok=True)

    # ── confusion matrix ──
    fig, ax = plt.subplots(figsize=(1.4 * len(class_list) + 2, 1.4 * len(class_list) + 1))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(class_list))); ax.set_xticklabels(class_list, rotation=45, ha="right")
    ax.set_yticks(range(len(class_list))); ax.set_yticklabels(class_list)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    ax.set_title(f"Confusion matrix (val, best_acc={best_val_acc:.3f})")
    thresh = cm.max() / 2 if cm.max() else 0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(report_dir / "confusion_matrix.png", dpi=150)
    plt.close(fig)

    # ── feature correlation matrix ──
    X_arr = np.asarray(X, dtype=np.float64)
    corr = np.corrcoef(X_arr, rowvar=False)
    fig, ax = plt.subplots(figsize=(9, 8))
    im = ax.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(len(FEATURE_NAMES))); ax.set_xticklabels(FEATURE_NAMES, rotation=90)
    ax.set_yticks(range(len(FEATURE_NAMES))); ax.set_yticklabels(FEATURE_NAMES)
    ax.set_title("Feature correlation matrix (Pearson, all samples)")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(report_dir / "feature_correlation.png", dpi=150)
    plt.close(fig)

    # ── training curve (loss + val accuracy) ──
    fig, ax1 = plt.subplots(figsize=(8, 5))
    ax1.plot(history["epoch"], history["loss"], color="tab:red", label="train loss")
    ax1.set_xlabel("epoch"); ax1.set_ylabel("loss", color="tab:red")
    ax1.tick_params(axis="y", labelcolor="tab:red")
    ax2 = ax1.twinx()
    ax2.plot(history["epoch"], history["val_acc"], color="tab:blue", label="val accuracy")
    ax2.set_ylabel("val accuracy", color="tab:blue")
    ax2.tick_params(axis="y", labelcolor="tab:blue")
    ax2.set_ylim(0, 1)
    fig.suptitle("Training curve")
    fig.tight_layout()
    fig.savefig(report_dir / "training_curve.png", dpi=150)
    plt.close(fig)

    # ── class balance (total samples per class) ──
    fig, ax = plt.subplots(figsize=(8, 5))
    names = sorted(counts, key=lambda c: -counts[c])
    ax.bar(names, [counts[c] for c in names], color="tab:green")
    ax.set_ylabel("total samples"); ax.set_title("Class balance (before oversampling)")
    ax.tick_params(axis="x", rotation=45)
    for i, c in enumerate(names):
        ax.text(i, counts[c], str(counts[c]), ha="center", va="bottom", fontsize=8)
    fig.tight_layout()
    fig.savefig(report_dir / "class_balance.png", dpi=150)
    plt.close(fig)

    # ── permutation feature importance (model-agnostic — the MLP has no
    #    built-in importances like a tree model would) ──
    try:
        from sklearn.base import BaseEstimator
        from sklearn.inspection import permutation_importance

        class _TorchScorer(BaseEstimator):
            # permutation_importance requires a fit()-implementing,
            # BaseEstimator-derived object (checked, never actually called
            # here) — this model is already trained, so fit() is a no-op
            # that just satisfies sklearn's estimator protocol.
            def fit(self, Xq, yq=None):
                return self

            def predict(self, Xq):
                with _torch.no_grad():
                    xt = _torch.tensor((Xq - feat_mean) / feat_std, dtype=_torch.float32, device=device)
                    return model(xt).argmax(dim=1).cpu().numpy()

        perm = permutation_importance(
            _TorchScorer(), np.asarray(X_val), np.asarray(y_val),
            n_repeats=15, random_state=seed, scoring="accuracy",
        )
        order = np.argsort(perm.importances_mean)[::-1]
        fig, ax = plt.subplots(figsize=(8, 6))
        ax.barh([FEATURE_NAMES[i] for i in order][::-1],
               perm.importances_mean[order][::-1],
               xerr=perm.importances_std[order][::-1], color="tab:purple")
        ax.set_xlabel("accuracy drop when shuffled (val set)")
        ax.set_title("Permutation feature importance")
        fig.tight_layout()
        fig.savefig(report_dir / "feature_importance.png", dpi=150)
        plt.close(fig)
        importance_text = "\n".join(
            f"  {FEATURE_NAMES[i]:<16} {perm.importances_mean[i]:.4f} ± {perm.importances_std[i]:.4f}"
            for i in order
        )
    except Exception as e:  # noqa: BLE001
        importance_text = f"  (skipped: {e})"

    # ── weights copy + text summary ──
    _shutil.copy2(out_path, report_dir / out_path.name)
    summary = (
        f"Hotspot classifier training report\n"
        f"{'=' * 40}\n"
        f"Model: {out_path.name}\n"
        f"Best validation accuracy: {best_val_acc:.4f}\n"
        f"Classes: {class_list}\n"
        f"Total samples per class: {dict(counts)}\n\n"
        f"{cm_text}\n\n"
        f"Validation report:\n{report_text}\n"
        f"Permutation feature importance (val set, sorted):\n{importance_text}\n"
    )
    (report_dir / "report.txt").write_text(summary, encoding="utf-8")

    return report_dir


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--images", type=Path, help="Image folder")
    p.add_argument("--shapefile", type=Path, help="Reference module shapefile (.shp)")
    p.add_argument("--dem", type=Path, help="Digital elevation model (.tif)")
    p.add_argument("--cameras", type=Path, help="Camera poses (cameras.xml)")
    p.add_argument("--geojson", type=Path, help="Annotation report supplying labels")
    p.add_argument("--extra-sources", type=Path, nargs="+", default=[],
                   help="Existing training_dataset/ folder(s) (images/train + "
                        "labels/train) to fold in alongside, or instead of, "
                        "--images/--shapefile/--dem/--cameras/--geojson")
    p.add_argument("--drone-model", default="M3T", choices=["M3T", "M4T"])
    p.add_argument("--normal-pct", type=int, default=20,
                   help="Percent of unlabeled projected modules sampled as Normal")
    p.add_argument("--hidden", type=int, default=64, help="MLP hidden layer width")
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--val-split", type=float, default=0.2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", type=Path, default=Path("hotspot_model.pt"))
    p.add_argument("--include-unreviewed-ai", action="store_true",
                   help="Include raw AI-scan predictions from --extra-sources that "
                        "were never confirmed or corrected by a human (default: "
                        "excluded). Has no effect on --images/--geojson mode, whose "
                        "labels come straight from the GeoJSON report and carry no "
                        "provenance to filter on.")
    args = p.parse_args()

    primary_fields = {"images": args.images, "shapefile": args.shapefile, "dem": args.dem,
                       "cameras": args.cameras, "geojson": args.geojson}
    use_primary = any(v is not None for v in primary_fields.values())
    if use_primary:
        missing_field = [k for k, v in primary_fields.items() if v is None]
        if missing_field:
            print(f"Error: --images/--shapefile/--dem/--cameras/--geojson must all be "
                  f"given together (missing: {', '.join(missing_field)}) — or omit all "
                  f"five and use --extra-sources only.", file=sys.stderr)
            sys.exit(1)
        for label, path in primary_fields.items():
            if not path.exists():
                print(f"Error: {label} not found: {path}", file=sys.stderr)
                sys.exit(1)
    missing_extra = [s for s in args.extra_sources if not s.is_dir()]
    if missing_extra:
        print(f"Error: extra source folder(s) not found: {missing_extra}", file=sys.stderr)
        sys.exit(1)
    if not use_primary and not args.extra_sources:
        print("Error: give --images/--shapefile/--dem/--cameras/--geojson, "
              "--extra-sources, or both.", file=sys.stderr)
        sys.exit(1)

    import torch
    if not torch.cuda.is_available():
        print(
            "Error: no CUDA GPU detected. This trainer is GPU-only by design "
            "(keeps results reproducible across machines instead of silently "
            "training on whatever hardware is free). Inference stays CPU-only "
            "and cheap — see ai/hotspot_classifier.py.",
            file=sys.stderr,
        )
        sys.exit(1)

    X: list[list[float]] = []
    y: list[str] = []
    if use_primary:
        print("Building feature dataset from Training Data...")
        px, py = build_dataset(
            args.images, args.shapefile, args.dem, args.cameras, args.geojson,
            drone_model=args.drone_model, normal_keep_pct=args.normal_pct, seed=args.seed,
        )
        X += px; y += py
    for src in args.extra_sources:
        print(f"Building feature dataset from extra source {src}...")
        ex, ey = extra_source_samples(
            src, drone_model=args.drone_model,
            include_unreviewed_ai=args.include_unreviewed_ai,
        )
        X += ex; y += ey

    if len(X) < 10:
        print(f"Error: only {len(X)} samples collected — not enough to train.", file=sys.stderr)
        sys.exit(1)
    _marker(f"@TOTAL {len(X)}")

    import numpy as np
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import classification_report, confusion_matrix
    from sklearn.utils.class_weight import compute_class_weight

    from annotation_tool.ai.hotspot_model import build_mlp

    X = np.array(X, dtype=np.float64)
    y = np.array(y)
    class_list = sorted(set(y.tolist()))
    label_to_idx = {c: i for i, c in enumerate(class_list)}
    y_idx = np.array([label_to_idx[c] for c in y], dtype=np.int64)
    print(f"\n{len(X)} samples, {len(FEATURE_NAMES)} features, classes: {class_list}")

    counts = {c: int((y == c).sum()) for c in class_list}
    for c, n in sorted(counts.items(), key=lambda kv: kv[1]):
        if n < MIN_CLASS_SAMPLES:
            print(f"  WARNING: class {c!r} has only {n} total sample(s) — far too few "
                  f"for a reliable model (want {MIN_CLASS_SAMPLES}+). Its precision/"
                  f"recall in the report below is not trustworthy; annotate more "
                  f"examples of this class before relying on it.")
    stratify = y_idx if min(counts.values()) >= 2 else None
    X_train, X_val, y_train, y_val = train_test_split(
        X, y_idx, test_size=args.val_split, random_state=args.seed, stratify=stratify)

    feat_mean = X_train.mean(axis=0)
    feat_std = X_train.std(axis=0)
    feat_std[feat_std < 1e-6] = 1.0

    train_counts = {int(c): int((y_train == c).sum()) for c in np.unique(y_train)}
    n_oversampled = sum(max(0, MIN_CLASS_TRAIN - n) for n in train_counts.values())
    if n_oversampled:
        print(f"  oversampling {n_oversampled} jittered duplicate(s) for train-split "
              f"classes below {MIN_CLASS_TRAIN} real samples (val stays real-only)")
        X_train, y_train = _oversample_minority(
            X_train, y_train, feat_std, MIN_CLASS_TRAIN, args.seed)

    device = torch.device("cuda")
    Xt_train = torch.tensor((X_train - feat_mean) / feat_std, dtype=torch.float32, device=device)
    yt_train = torch.tensor(y_train, dtype=torch.long, device=device)
    Xt_val = torch.tensor((X_val - feat_mean) / feat_std, dtype=torch.float32, device=device)
    yt_val = torch.tensor(y_val, dtype=torch.long, device=device)

    class_weights = compute_class_weight("balanced", classes=np.arange(len(class_list)), y=y_train)
    class_weights_t = torch.tensor(class_weights, dtype=torch.float32, device=device)

    model = build_mlp(len(FEATURE_NAMES), len(class_list), args.hidden).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    loss_fn = torch.nn.CrossEntropyLoss(weight=class_weights_t)

    n = Xt_train.shape[0]
    best_val_acc, best_state = -1.0, None
    history = {"epoch": [], "loss": [], "val_acc": []}
    for epoch in range(1, args.epochs + 1):
        model.train()
        perm = torch.randperm(n, device=device)
        total_loss = 0.0
        for start in range(0, n, args.batch):
            idx = perm[start:start + args.batch]
            optimizer.zero_grad()
            out = model(Xt_train[idx])
            loss = loss_fn(out, yt_train[idx])
            loss.backward()
            optimizer.step()
            total_loss += float(loss.detach()) * len(idx)

        model.eval()
        with torch.no_grad():
            val_pred = model(Xt_val).argmax(dim=1)
            val_acc = float((val_pred == yt_val).float().mean())
        history["epoch"].append(epoch)
        history["loss"].append(total_loss / n)
        history["val_acc"].append(val_acc)
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if epoch % 20 == 0 or epoch == args.epochs:
            print(f"  epoch {epoch:>4}/{args.epochs}  loss={total_loss / n:.4f}  val_acc={val_acc:.3f}")
        _marker(f"@EPOCH {epoch} {args.epochs}")

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        val_pred = model(Xt_val).argmax(dim=1).cpu().numpy()
    print(f"\nBest validation accuracy: {best_val_acc:.3f}")
    report_text = classification_report(
        y_val, val_pred, labels=np.arange(len(class_list)), target_names=class_list, zero_division=0
    )
    print("Validation report:")
    print(report_text)

    cm = confusion_matrix(y_val, val_pred, labels=np.arange(len(class_list)))
    name_w = max(len(c) for c in class_list)
    cm_text_lines = ["Confusion matrix (rows = true class, columns = predicted class):",
                     " " * (name_w + 2) + "".join(f"{c[:8]:>9}" for c in class_list)]
    for i, c in enumerate(class_list):
        cm_text_lines.append(f"  {c:<{name_w}}" + "".join(f"{cm[i, j]:>9d}" for j in range(len(class_list))))
    print("\n".join(cm_text_lines))

    bundle = {
        "state_dict": {k: v.cpu() for k, v in best_state.items()},
        "feature_names": FEATURE_NAMES,
        "classes": class_list,
        "hidden": args.hidden,
        "feat_mean": feat_mean,
        "feat_std": feat_std,
    }
    torch.save(bundle, args.out)
    print(f"\nSaved -> {args.out.resolve()}")

    # The app reads the .npz, not the torch checkpoint: ai/hotspot_model.py
    # evaluates this network in numpy, so the shipped bundle carries no torch.
    # The .pt stays as the resumable training checkpoint.
    npz_path = args.out.with_suffix(".npz")
    np.savez(
        npz_path,
        **{f"w_{k}": v.numpy() for k, v in bundle["state_dict"].items()},
        feat_mean=np.asarray(feat_mean, dtype=np.float32),
        feat_std=np.asarray(feat_std, dtype=np.float32),
        feature_names=np.asarray(FEATURE_NAMES, dtype=object),
        classes=np.asarray(class_list, dtype=object),
    )
    print(f"Saved -> {npz_path.resolve()}  (this is what the app loads)")

    report_dir = _save_report(
        out_path=args.out, model=model, device=device,
        feat_mean=feat_mean, feat_std=feat_std, class_list=class_list,
        X=X, y=y, counts=counts, cm=cm, history=history,
        report_text=report_text, cm_text="\n".join(cm_text_lines),
        best_val_acc=best_val_acc, X_val=X_val, y_val=y_val, seed=args.seed,
    )
    print(f"Report (confusion matrix, feature correlation, training curve, "
          f"class balance, feature importance, weights copy) -> {report_dir}")
    _marker(f"@RESULT {npz_path.resolve()}")


if __name__ == "__main__":
    main()
