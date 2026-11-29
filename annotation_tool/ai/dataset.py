"""Build a YOLO classification dataset from mixed annotation sources.

Two source types are auto-detected and merged into one classification dataset
(``<out>/train/<class>/*.jpg`` + ``<out>/val/<class>/*.jpg``):

  1. Folder-crop datasets  — ``<dir>/<ClassName>/*.jpg`` (already-cropped panels,
     e.g. produced by ``extract_dataset.py``). Copied as-is.

  2. App training exports   — ``<dir>/{images,labels}/train`` in the tool's
     polygon-label format. Each label polygon is rendered into a module crop via
     the shared ``crop_module`` so it matches folder crops pixel-for-pixel.

Note: app exports only contain *annotated* (anomalous) modules, so they never
contribute Normal samples. Include at least one folder-crop dataset (which does
carry a Normal/ folder) for the classifier to learn the healthy class.
"""

from __future__ import annotations

import random
from pathlib import Path

from annotation_tool.ai import classes
from annotation_tool.ai.preprocess import crop_module_rgb, load_thermal_gray

_IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


def _idx_to_folder() -> dict:
    """Map training-export class indices -> classification folder names."""
    from annotation_tool.data.anomaly_types import (
        ANOMALY_TO_CLASS_IDX, NORMAL_CLASS_IDX, NORMAL_FOLDER,
    )
    idx_to_anomaly = {v: k for k, v in ANOMALY_TO_CLASS_IDX.items()}
    mapping = {i: classes.anomaly_to_folder(a) for i, a in idx_to_anomaly.items()}
    mapping[NORMAL_CLASS_IDX] = NORMAL_FOLDER
    return mapping


def is_training_export(d: Path) -> bool:
    return (d / "images" / "train").is_dir() and (d / "labels" / "train").is_dir()


def is_folder_dataset(d: Path) -> bool:
    """A dir with at least one class subfolder containing images."""
    if is_training_export(d):
        return False
    for sub in d.iterdir():
        if sub.is_dir() and any(p.suffix.lower() in _IMG_EXTS for p in sub.glob("*")):
            return True
    return False


def _parse_label(line: str) -> tuple[int, list] | None:
    """Parse a YOLO polygon label line -> (class_idx, [(nx, ny), ...])."""
    parts = line.split()
    if len(parts) < 7:
        return None
    try:
        cls = int(parts[0])
        coords = [float(v) for v in parts[1:]]
    except ValueError:
        return None
    pts = list(zip(coords[0::2], coords[1::2]))
    if len(pts) < 3:
        return None
    return cls, pts


def _load_provenance(training_dir: Path) -> dict:
    """{"<image_stem>::<line_index>": source_tag}, or {} if this export
    predates provenance tracking (data/training_exporter.py._write_provenance).
    Missing entries are treated as included — provenance is a trust filter,
    not a requirement, so older exports without it don't silently lose data.
    """
    p = training_dir / "provenance.json"
    if not p.is_file():
        return {}
    try:
        import json
        return json.loads(p.read_text())
    except Exception:
        return {}


# An item to be written: (folder, filename, writer) where writer(dst_path) saves it.
def _export_items(training_dir: Path, prefix: str, include_unreviewed_ai: bool = False) -> list:
    """Render every export label polygon into a pending crop item.

    include_unreviewed_ai: when False (the default), label lines whose
    provenance is a raw, never-human-reviewed AI-scan prediction ("ai") are
    skipped — training the next round of a model on its own unreviewed
    guesses is circular and can reinforce whatever it already gets wrong.
    Human-authored ("manual"), human-corrected ("ai_corrected"), and the
    "normal_sampled" healthy fill are always included; lines with no
    provenance entry at all (exports predating this feature) are included
    too, since there's nothing to distrust them on.
    """
    idx_to_folder = _idx_to_folder()
    img_dir = training_dir / "images" / "train"
    lbl_dir = training_dir / "labels" / "train"
    provenance = _load_provenance(training_dir)
    items: list = []
    skipped_unreviewed = 0

    for lbl_path in sorted(lbl_dir.glob("*.txt")):
        if lbl_path.stat().st_size == 0:
            continue
        img_path = next(
            (img_dir / (lbl_path.stem + ext) for ext in (".jpg", ".JPG", ".jpeg", ".png")
             if (img_dir / (lbl_path.stem + ext)).exists()),
            None,
        )
        if img_path is None:
            continue
        gray, _, _ = load_thermal_gray(img_path)
        for i, line in enumerate(lbl_path.read_text().splitlines()):
            parsed = _parse_label(line)
            if parsed is None:
                continue
            cls, norm_pts = parsed
            folder = idx_to_folder.get(cls)
            if folder is None:
                continue
            if not include_unreviewed_ai:
                tag = provenance.get(f"{lbl_path.stem}::{i}")
                if tag == "ai":
                    skipped_unreviewed += 1
                    continue
            poly_px = [[nx * gray.width, ny * gray.height] for nx, ny in norm_pts]
            rgb = crop_module_rgb(gray, poly_px)
            if rgb is None:
                continue
            name = f"{prefix}{lbl_path.stem}_{i}.jpg"
            items.append((folder, name, lambda dst, im=rgb: im.save(dst, quality=95)))
    if skipped_unreviewed:
        print(f"  {training_dir}: skipped {skipped_unreviewed} never-reviewed AI-scan "
              f"prediction(s) (--include-unreviewed-ai to keep them)")
    return items


def _folder_items(src: Path, prefix: str) -> list:
    """Collect pre-cropped class-folder images as pending items."""
    from PIL import Image
    items: list = []

    def _repack(dst, s):
        with Image.open(s) as im:
            im.convert("L").convert("RGB").save(dst, quality=95)

    for cls_dir in sorted(p for p in src.iterdir() if p.is_dir()):
        folder = cls_dir.name
        for img in sorted(cls_dir.glob("*")):
            if img.suffix.lower() not in _IMG_EXTS:
                continue
            name = f"{prefix}{Path(img.name).stem}.jpg"
            items.append((folder, name, lambda dst, s=img: _repack(dst, s)))
    return items


def _split_indices(n: int, val_split: float, rng: random.Random) -> set:
    """Stratified within one class: which item indices go to val.

    Guarantees both splits are non-empty when the class has >= 2 samples so
    every class appears in train AND val (YOLO classification requires the val
    set to contain all training classes). A single-sample class goes to both.
    """
    if n <= 0 or val_split <= 0:
        return set()
    if n == 1:
        return {0}  # duplicated into both splits by the caller
    order = list(range(n))
    rng.shuffle(order)
    n_val = max(1, min(n - 1, round(n * val_split)))
    return set(order[:n_val])


# Classes with fewer train-split samples than this get augmented duplicates
# (flip/rotate/brightness-jittered copies of their own images) so they aren't
# statistically drowned out by classes with thousands of samples — a class
# with 2 samples out of 6000 total gets ~0 gradient signal per epoch otherwise.
MIN_CLASS_TRAIN = 80

# Classes with more train-split samples than this get randomly subsampled
# down to it. A class that's 30-40% of the whole dataset (e.g. this site's
# Shading at 2172/6852) dominates gradient updates enough that the model
# defaults to it under any ambiguity — confirmed in the confusion matrix as a
# catch-all sink pulling real Module_Missing/Module_Offline/Multi_Cell
# predictions. Downsampling the majority class, not just upsampling minority
# ones, is needed to actually break that bias.
MAX_CLASS_TRAIN = 800


def build_classify_dataset(
    sources: list[Path],
    out_dir: Path,
    val_split: float = 0.2,
    seed: int = 42,
    include_unreviewed_ai: bool = False,
) -> dict:
    """Merge all sources into ``out_dir`` (train/ + val/ class folders).

    Uses a stratified per-class split so every class is present in both train
    and val. Train-split classes smaller than MIN_CLASS_TRAIN are topped up with
    augmented duplicates (val is left untouched — it must stay real examples
    only). Returns per-class *real* sample counts (oversampled duplicates aren't
    counted). ``out_dir`` is the value to pass as the YOLO classification
    ``data=`` argument.

    include_unreviewed_ai: forwarded to _export_items — by default, training-
    export sources skip label lines that are raw unreviewed AI-scan
    predictions (never confirmed or corrected by a human), so retraining
    doesn't feed the model its own unverified guesses. Folder-crop sources
    (_folder_items) have no provenance concept and are unaffected either way.
    """
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Collect all pending items across sources, grouped by class folder.
    by_folder: dict[str, list] = {}
    for i, src in enumerate(sources):
        src = Path(src)
        prefix = f"s{i:03d}_"
        if is_training_export(src):
            items = _export_items(src, prefix, include_unreviewed_ai=include_unreviewed_ai)
        elif is_folder_dataset(src):
            items = _folder_items(src, prefix)
        else:
            print(f"  skip (unrecognized layout): {src}")
            continue
        for folder, name, writer in items:
            by_folder.setdefault(folder, []).append((name, writer))

    # 2. Stratified split + write, per class.
    rng = random.Random(seed)
    totals: dict = {}
    for folder, entries in sorted(by_folder.items()):
        val_idx = _split_indices(len(entries), val_split, rng)
        single = len(entries) == 1

        train_idx = set() if single else {j for j in range(len(entries)) if j not in val_idx}
        if len(train_idx) > MAX_CLASS_TRAIN:
            dropped = len(train_idx) - MAX_CLASS_TRAIN
            train_idx = set(rng.sample(sorted(train_idx), MAX_CLASS_TRAIN))
            print(f"  capped {folder}: dropped {dropped} train samples "
                  f"(kept {MAX_CLASS_TRAIN} of {len(entries)})")

        train_names = []
        for j, (name, writer) in enumerate(entries):
            splits = ["train", "val"] if single else (
                (["val"] if j in val_idx else []) + (["train"] if j in train_idx else [])
            )
            for split in splits:
                dst_dir = out_dir / split / folder
                dst_dir.mkdir(parents=True, exist_ok=True)
                dst = dst_dir / name
                if not dst.exists():
                    writer(dst)
                if split == "train":
                    train_names.append(name)
        totals[folder] = len(entries)

        if train_names and len(train_names) < MIN_CLASS_TRAIN:
            n_added = _oversample_class(out_dir / "train" / folder, train_names, MIN_CLASS_TRAIN, rng)
            print(f"  oversampled {folder}: {len(train_names)} real -> "
                  f"+{n_added} augmented train copies")
    return totals


def _oversample_class(
    train_dir: Path, names: list[str], target: int, rng: random.Random,
) -> int:
    """Fill `train_dir` up to `target` images with flip/rotate/brightness-jittered
    duplicates of its own (real) images, cycled round-robin. Returns count added.
    """
    from PIL import Image, ImageEnhance

    deficit = target - len(names)
    if deficit <= 0 or not names:
        return 0
    for i in range(deficit):
        src = train_dir / names[i % len(names)]
        try:
            with Image.open(src) as im:
                img = im.convert("RGB")
        except Exception:
            continue
        if rng.random() < 0.5:
            img = img.transpose(Image.FLIP_LEFT_RIGHT)
        img = img.rotate(rng.uniform(-12, 12), resample=Image.BILINEAR, fillcolor=(0, 0, 0))
        img = ImageEnhance.Brightness(img).enhance(rng.uniform(0.85, 1.15))
        img.save(train_dir / f"{Path(names[i % len(names)]).stem}_aug{i}.jpg", quality=95)
    return deficit
