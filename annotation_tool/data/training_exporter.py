"""Incremental per-module training dataset exporter.

Writes one polygon label per annotated module, plus a sampled set of Normal
(healthy) modules pulled from the projection cache, so the export is a
self-sufficient classification training source (see annotation_tool/ai/dataset.py).
"""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path
from typing import Optional

from annotation_tool.data.project import AnnotationRecord
from annotation_tool.data.anomaly_types import (
    SEG_CLASSES, ANOMALY_TO_CLASS_IDX, NORMAL_CLASS_IDX, NORMAL_FOLDER,
    custom_defect_names,
)

class UnmappedAnomalyError(RuntimeError):
    """Raised after a full export that had to skip an unencodable anomaly type.

    Raised at the end, not on encounter: everything that CAN be written is
    written first, so one unknown type never costs the operator the rest of
    the export.
    """

    def __init__(self, names: list[str]) -> None:
        self.names = names
        super().__init__(
            "These anomaly types have no training-label class and were left out "
            "of training_dataset/: " + ", ".join(names)
            + ". Add them to SEG_CLASSES/ANOMALY_TO_CLASS_IDX in "
              "data/anomaly_types.py (append only - never reorder)."
        )


# Classes listed in dataset.yaml / classes.txt, with Normal at NORMAL_CLASS_IDX.
_CLASSES = SEG_CLASSES + [NORMAL_FOLDER.lower()]
_CLASS_TO_IDX = ANOMALY_TO_CLASS_IDX

# Fraction of Normal modules kept per image (deterministic per module) to keep
# the healthy class from swamping the anomalies.
_NORMAL_KEEP_PCT = 20


def _keep_normal(image_name: str, idx: int) -> bool:
    """Stable ~_NORMAL_KEEP_PCT% sampling, identical across repeated saves."""
    digest = hashlib.md5(f"{image_name}:{idx}".encode()).hexdigest()
    return int(digest[:8], 16) % 100 < _NORMAL_KEEP_PCT


class TrainingExporter:
    """Writes/updates training_dataset/ after each save.

    Layout (next to output_geojson):
        training_dataset/
        ├── dataset.yaml
        ├── classes.txt
        ├── images/train/<name>.jpg   (copied once, never overwritten)
        └── labels/train/<name>.txt   (rewritten each save for current session images)
    """

    CLASSES = _CLASSES
    CLASS_TO_IDX = _CLASS_TO_IDX

    def __init__(self, training_dir: Path) -> None:
        self._dir = training_dir
        self._images_dir = training_dir / "images" / "train"
        self._labels_dir = training_dir / "labels" / "train"
        self._size_cache: dict[str, tuple[int, int]] = {}

    def export(
        self,
        annotations: dict[int, AnnotationRecord],
        image_paths_by_name: dict[str, Path],
        projection_cache=None,
        feedback: Optional[dict] = None,
    ) -> None:
        """Write labels for annotated modules and sampled Normal modules.

        Args:
            annotations:          {shp_index: AnnotationRecord}.
            image_paths_by_name:  {image_name: source path}.
            projection_cache:     optional ProjectionCache; when supplied, its
                                  per-image projections seed Normal-class labels
                                  for unannotated modules so the export can train
                                  the healthy class on its own.
            feedback:             optional {"image::shp_index": {...}} map of
                                  human corrections to AI-scan mistakes (see
                                  SessionManager._record_feedback). Each entry
                                  is written deterministically — as its
                                  corrected class — instead of being left to
                                  the random Normal sampling below, so a
                                  confirmed AI error always reaches the next
                                  training round.
        """
        self._images_dir.mkdir(parents=True, exist_ok=True)
        self._labels_dir.mkdir(parents=True, exist_ok=True)

        by_image: dict[str, list[AnnotationRecord]] = {}
        for rec in annotations.values():
            if rec.image_name:
                by_image.setdefault(rec.image_name, []).append(rec)

        feedback_by_image = self._group_feedback_by_image(feedback)
        for image_name in feedback_by_image:
            by_image.setdefault(image_name, [])

        # Explicit per-label-line provenance ("manual" / "ai" / "ai_corrected"
        # / "normal_sampled" / "cluster"), rebuilt fully on every export.
        # Keyed by "<image_stem>::<line_index>" — the same positional index
        # ai/dataset.py's _export_items() already uses when it walks each
        # label file (enumerate(...)), so it's a direct join with no need to
        # change the YOLO label line format itself. See data/project.py's
        # AnnotationRecord.source docstring for what each tag means.
        provenance: dict[str, str] = {}
        unmappable: set[str] = set()

        for image_name, recs in by_image.items():
            src_path = image_paths_by_name.get(image_name)

            dst_img = self._images_dir / image_name
            if src_path and src_path.exists() and not dst_img.exists():
                shutil.copy2(src_path, dst_img)

            w, h = self._get_image_size_cached(image_name, src_path, dst_img)

            label_path = self._labels_dir / (Path(image_name).stem + ".txt")
            tagged: list[tuple[str, str]] = []
            annotated_idx: set[int] = set()
            for rec in recs:
                annotated_idx.add(rec.shp_index)
                if not rec.pixel_coords:
                    continue
                if rec.anomaly == "None":
                    continue
                class_idx = self.CLASS_TO_IDX.get(rec.anomaly)
                if class_idx is None:
                    # Local, annotation-only custom defects (Preferences >
                    # Thermography Defects) are deliberately excluded from the
                    # frozen training format - skip them without complaint.
                    if rec.anomaly in custom_defect_names():
                        continue
                    # Otherwise SEG_CLASSES is a frozen on-disk format and an
                    # anomaly type added to the registry since has no index
                    # here. Dropping it silently means the operator annotates
                    # work that never reaches training and never hears about it.
                    unmappable.add(rec.anomaly)
                    continue
                if w is None or h is None:
                    continue
                normalized = self._normalize_coords(
                    self._first_ring(rec.pixel_coords), w, h)
                if len(normalized) < 6:
                    continue
                coords_str = " ".join(f"{v:.6f}" for v in normalized)
                tagged.append((f"{class_idx} {coords_str}", getattr(rec, "source", "manual")))

            tagged.extend(self._feedback_lines(
                feedback_by_image.get(image_name, []), annotated_idx, w, h
            ))

            tagged.extend(self._normal_lines(
                image_name, annotated_idx, projection_cache, w, h
            ))

            tagged.extend((line, "cluster") for line in self._cluster_lines(recs, w, h))

            lines = [line for line, _src in tagged]
            label_path.write_text("\n".join(lines) + ("\n" if lines else ""))

            stem = Path(image_name).stem
            for i, (_line, src) in enumerate(tagged):
                provenance[f"{stem}::{i}"] = src

        self._write_dataset_yaml()
        self._write_classes_txt()
        self._write_provenance(provenance)

        if unmappable:
            raise UnmappedAnomalyError(sorted(unmappable))

    @staticmethod
    def _group_feedback_by_image(feedback: Optional[dict]) -> dict[str, list[dict]]:
        grouped: dict[str, list[dict]] = {}
        for record in (feedback or {}).values():
            image_name = record.get("image_name")
            if image_name:
                grouped.setdefault(image_name, []).append(record)
        return grouped

    def _feedback_lines(
        self,
        records: list[dict],
        annotated_idx: set,
        w: Optional[int],
        h: Optional[int],
    ) -> list[tuple[str, str]]:
        """Deterministic label lines for confirmed AI-scan corrections.

        Skipped when the module has since been re-annotated (annotated_idx
        already covers it — that record is the current ground truth) so a
        stale correction can't fight a fresher one. A feedback entry is by
        definition a human-confirmed correction of an AI misprediction —
        tagged "ai_corrected", same trust tier as a live corrected record.
        """
        if w is None or h is None:
            return []
        out: list[tuple[str, str]] = []
        for record in records:
            shp_idx = record.get("shp_index")
            if shp_idx in annotated_idx:
                continue
            annotated_idx.add(shp_idx)
            corrected = record.get("corrected")
            coords = record.get("pixel_coords") or []
            ring = self._first_ring(coords)
            if len(ring) < 3:
                continue
            normalized = self._normalize_coords(ring, w, h)
            if len(normalized) < 6:
                continue
            coords_str = " ".join(f"{v:.6f}" for v in normalized)
            if corrected == NORMAL_FOLDER:
                out.append((f"{NORMAL_CLASS_IDX} {coords_str}", "ai_corrected"))
            else:
                class_idx = self.CLASS_TO_IDX.get(corrected)
                if class_idx is not None:
                    out.append((f"{class_idx} {coords_str}", "ai_corrected"))
        return out

    def _normal_lines(
        self,
        image_name: str,
        annotated_idx: set,
        projection_cache,
        w: Optional[int],
        h: Optional[int],
    ) -> list[tuple[str, str]]:
        """Build sampled Normal-class label lines from projections.

        Tagged "normal_sampled" — nobody actually reviewed these, they're
        just modules nothing flagged, a weaker signal than an explicit
        human/AI-corrected Normal verdict.
        """
        if projection_cache is None or w is None or h is None:
            return []
        cached = projection_cache.get(Path(image_name).stem)
        if not cached:
            return []
        pixel_dict = cached[0] or {}

        out: list[tuple[str, str]] = []
        for idx, coords in pixel_dict.items():
            if idx in annotated_idx:
                continue
            if not _keep_normal(image_name, idx):
                continue
            ring = self._first_ring(coords)
            if len(ring) < 3:
                continue
            normalized = self._normalize_coords(ring, w, h)
            if len(normalized) < 6:
                continue
            coords_str = " ".join(f"{v:.6f}" for v in normalized)
            out.append((f"{NORMAL_CLASS_IDX} {coords_str}", "normal_sampled"))
        return out

    def _cluster_lines(
        self, recs: list[AnnotationRecord], w: Optional[int], h: Optional[int]
    ) -> list[str]:
        """One extra label line per cluster: the union of its member polygons.

        Clustered anomalies (Vegetation, Shading, Dust, String Offline, ...;
        see ai/clustering.py) span multiple adjacent modules. Each member
        already gets its own per-module crop line above; this adds one more
        crop of the whole cluster's merged footprint so the classifier also
        sees the anomaly's real spatial extent, not just isolated modules.
        """
        if w is None or h is None:
            return []
        from shapely.geometry import Polygon as ShapelyPoly
        from shapely.ops import unary_union

        # Clusters are recomputed here rather than read off rec.cluster_id.
        # cluster_id is only ever stamped by the two AI scans, so hand-marked
        # contiguous defects - the highest-trust annotations in the export -
        # never produced a merged footprint, and a member whose class a human
        # corrected kept a cluster_id that no longer described it.
        by_cluster = self._group_clusters(recs)

        lines: list[str] = []
        for members in by_cluster.values():
            if len(members) < 2:
                continue
            class_idx = self.CLASS_TO_IDX.get(members[0].anomaly)
            if class_idx is None:
                continue
            polys = []
            for rec in members:
                ring = self._first_ring(rec.pixel_coords or [])
                if len(ring) >= 3:
                    try:
                        polys.append(ShapelyPoly(ring))
                    except Exception:
                        pass
            if len(polys) < 2:
                continue
            merged = unary_union(polys)
            if merged.is_empty:
                continue
            hull = merged if merged.geom_type == "Polygon" else merged.convex_hull
            ring = [[x, y] for x, y in hull.exterior.coords[:-1]]
            normalized = self._normalize_coords(ring, w, h)
            if len(normalized) < 6:
                continue
            coords_str = " ".join(f"{v:.6f}" for v in normalized)
            lines.append(f"{class_idx} {coords_str}")
        return lines

    @staticmethod
    def _group_clusters(recs: list[AnnotationRecord]) -> dict[str, list[AnnotationRecord]]:
        """Same-class, spatially-adjacent records in one image, grouped.

        Grouping is by (anomaly, real-world proximity), so every member of a
        returned group carries the same anomaly by construction - which is why
        the caller can take members[0].anomaly as the group's class.
        """
        from annotation_tool.ai.clustering import cluster_same_class

        located = {
            i: (rec.anomaly, (rec.longitude, rec.latitude))
            for i, rec in enumerate(recs)
            if rec.anomaly and rec.longitude is not None and rec.latitude is not None
        }
        if not located:
            return {}
        grouped: dict[str, list[AnnotationRecord]] = {}
        for i, cluster_id in cluster_same_class(located).items():
            grouped.setdefault(cluster_id, []).append(recs[i])
        return grouped

    @staticmethod
    def _first_ring(coords: list) -> list:
        """Outer ring only — cache polygons use None sentinels between rings."""
        ring = []
        for pt in coords:
            if pt is None:
                break
            ring.append(pt)
        return ring

    def _get_image_size_cached(
        self, key: str, src_path: Optional[Path], dst_path: Path
    ) -> tuple[Optional[int], Optional[int]]:
        if key in self._size_cache:
            return self._size_cache[key]
        w, h = self._get_image_size(src_path)
        if (w is None or h is None) and dst_path.exists():
            w, h = self._get_image_size(dst_path)
        if w is not None and h is not None:
            self._size_cache[key] = (w, h)
        return w, h

    def _get_image_size(
        self, img_path: Optional[Path]
    ) -> tuple[Optional[int], Optional[int]]:
        if img_path is None or not img_path.exists():
            return None, None
        try:
            from PIL import Image
            with Image.open(img_path) as img:
                return img.width, img.height
        except Exception:
            return None, None

    def _normalize_coords(
        self, pixel_coords: list, w: int, h: int
    ) -> list[float]:
        result: list[float] = []
        for pt in pixel_coords:
            if pt is None:
                continue
            u, v = float(pt[0]), float(pt[1])
            result.append(max(0.0, min(1.0, u / w)))
            result.append(max(0.0, min(1.0, v / h)))
        return result

    def _write_dataset_yaml(self) -> None:
        abs_path = str(self._dir.resolve())
        names_block = "\n".join(
            f"  {i}: {name}" for i, name in enumerate(self.CLASSES)
        )
        content = (
            f"path: {abs_path}\n"
            f"train: images/train\n"
            f"val: images/train  # same dir, split manually if needed\n"
            f"names:\n"
            f"{names_block}\n"
        )
        (self._dir / "dataset.yaml").write_text(content)

    def _write_classes_txt(self) -> None:
        (self._dir / "classes.txt").write_text("\n".join(self.CLASSES) + "\n")

    def _write_provenance(self, provenance: dict[str, str]) -> None:
        """{"<image_stem>::<line_index>": "manual"|"ai"|"ai_corrected"|
        "normal_sampled"|"cluster"}, rebuilt fully on every export — keyed by
        the same 0-based per-image label-line index ai/dataset.py's
        _export_items() enumerates. Training code (ai/dataset.py,
        train_hotspot.py) reads this to weight/filter samples by how
        trustworthy each label actually is — see AnnotationRecord.source."""
        (self._dir / "provenance.json").write_text(json.dumps(provenance, indent=0))
