"""PolygonController: polygon creation, copy/paste, merge, and YOLO scan.

This class owns the polygon manipulation operations that previously lived
inline in AnnotationScreen. Extracting them here:

  1. Keeps AnnotationScreen as a pure orchestrator (navigation + signals).
  2. Makes the polygon operations independently readable and testable.
  3. Gives a single home for the manual-polygon ID counter and clipboard state.

AnnotationScreen creates one instance and delegates to it::

    self._poly_ctrl = PolygonController(
        canvas=self._canvas,
        project=self._project,
        session=self._session,
        panel=self._panel,
        navigator=self._navigator,
    )
"""

from __future__ import annotations

from pathlib import Path

from annotation_tool.canvas.image_canvas import ImageCanvas
from annotation_tool.canvas.polygon_item import PolygonItem
from annotation_tool.data.project import (
    ProjectState, AnnotationRecord, MANUAL_POLYGON_BASE,
)
from annotation_tool.data.preferences import prefs
from annotation_tool.data.session import SessionManager, HistoryEntry
from annotation_tool.utils.image_utils import extract_exif_datetime
from annotation_tool.widgets.annotation_panel import AnnotationPanel
from annotation_tool.widgets.image_navigator import ImageNavigator


class PolygonController:
    """Handles polygon CRUD operations on behalf of AnnotationScreen.

    The controller mutates the caller-owned pixel_dict and delta_t_dict in
    place, mirroring the project.annotations dict managed by SessionManager.

    All methods return a human-readable status string for the caller to display.
    """

    def __init__(
        self,
        canvas: ImageCanvas,
        project: ProjectState,
        session: SessionManager,
        panel: AnnotationPanel,
        navigator: ImageNavigator,
    ):
        self._canvas = canvas
        self._project = project
        self._session = session
        self._panel = panel
        self._navigator = navigator

        # Monotonically increasing counter for manually-created polygon IDs.
        # Starts above MANUAL_POLYGON_BASE so it never collides with shapefile indices.
        self.next_manual_id: int = MANUAL_POLYGON_BASE

        # Loaded classifiers, cached across scans (P/O) within this session.
        # Reloading a model from disk on every scan was the dominant cost of
        # scanning each image in a project one at a time — rebuilding the
        # YOLO graph/state_dict repeatedly for no reason since the model
        # path essentially never changes mid-session. Keyed by the resolved
        # path so a Settings change picks up the new model on the next scan.
        self._clf = None
        self._clf_path: str | None = None
        self._hotspot_clf = None
        self._hotspot_clf_path: str | None = None

        # Copy/paste clipboard
        self._clipboard_coords: list | None = None
        self._clipboard_rec: AnnotationRecord | None = None

    # ── Draw tool ─────────────────────────────────────────────────────────────

    def finish_drawn_polygon(self, coords: list, pixel_dict: dict) -> str:
        """Register a manually-drawn polygon and open it in the annotation panel.

        Args:
            coords:      list of 4 [u, v] scene-coordinate points
            pixel_dict:  current image's pixel coordinate dict (mutated in place)

        Returns:
            Status message for the status bar.
        """
        self._navigator.set_draw_mode(False)
        shp_idx = self._next_id()

        pixel_dict[shp_idx] = coords
        item = PolygonItem(shp_index=shp_idx, pixel_coords=coords, annotated=False)
        self._canvas.add_polygon(shp_idx, item)
        self._canvas.select_polygon(shp_idx)

        img_path = self._current_image_path()
        date_str, time_str = extract_exif_datetime(img_path)
        self._panel.load_polygon(
            shp_index=shp_idx,
            pixel_coords=coords,
            existing_rec=None,
            auto_date=date_str,
            auto_time=time_str,
            auto_delta_t=None,
            auto_lon=0.0,
            auto_lat=0.0,
        )
        return f"Manual polygon #{shp_idx} created — fill in properties."

    # ── Copy / paste ──────────────────────────────────────────────────────────

    def copy_selected(self, pixel_dict: dict) -> str:
        """Copy the currently selected polygon to the internal clipboard.

        Returns a status message.
        """
        shp_idx = self._canvas.get_selected_shp_index()
        if shp_idx is None:
            return "Nothing selected to copy."
        coords = pixel_dict.get(shp_idx)
        if not coords:
            return "Selected polygon has no coordinates."

        self._clipboard_coords = [list(pt) for pt in coords if pt is not None]
        self._clipboard_rec = (
            self._project.annotations.get(shp_idx)
            or (
                self._panel.get_current_record()
                if self._panel.selected_shp_index == shp_idx
                else None
            )
        )
        return f"Copied polygon #{shp_idx}."

    def paste_polygon(self, pixel_dict: dict) -> str:
        """Paste a copy of the clipboard polygon centered on the current cursor.

        Returns a status message.
        """
        if self._clipboard_coords is None:
            return "Nothing to paste — copy a polygon first (Ctrl+C)."

        from PyQt5.QtGui import QCursor
        cursor_scene = self._canvas.mapToScene(self._canvas.mapFromGlobal(QCursor.pos()))
        cx = sum(pt[0] for pt in self._clipboard_coords) / len(self._clipboard_coords)
        cy = sum(pt[1] for pt in self._clipboard_coords) / len(self._clipboard_coords)
        dx = cursor_scene.x() - cx
        dy = cursor_scene.y() - cy
        pasted_coords = [[pt[0] + dx, pt[1] + dy] for pt in self._clipboard_coords]

        shp_idx = self._next_id()
        pixel_dict[shp_idx] = pasted_coords

        item = PolygonItem(shp_index=shp_idx, pixel_coords=pasted_coords, annotated=False)
        self._canvas.add_polygon(shp_idx, item)
        self._canvas.deselect()
        self._canvas.select_polygon(shp_idx)

        img_path = self._current_image_path()
        date_str, time_str = extract_exif_datetime(img_path)
        src = self._clipboard_rec

        if src:
            pre_rec = AnnotationRecord(
                shp_index=shp_idx,
                anomaly=src.anomaly,
                rack=src.rack,
                panel=src.panel,
                module=src.module,
                row=src.row,
                col=src.col,
                image_name="",
                date=date_str,
                time=time_str,
                delta_t=src.delta_t,
                longitude=src.longitude,
                latitude=src.latitude,
                block=src.block,
                panel_id_full=src.panel_id_full,
                pixel_coords=pasted_coords,
            )
            self._panel.load_polygon(
                shp_index=shp_idx,
                pixel_coords=pasted_coords,
                existing_rec=pre_rec,
                auto_date=date_str,
                auto_time=time_str,
                auto_delta_t=None,
                auto_lon=src.longitude,
                auto_lat=src.latitude,
            )
        else:
            self._panel.load_polygon(
                shp_index=shp_idx,
                pixel_coords=pasted_coords,
                existing_rec=None,
                auto_date=date_str,
                auto_time=time_str,
                auto_delta_t=None,
                auto_lon=0.0,
                auto_lat=0.0,
            )
        return f"Pasted as polygon #{shp_idx} — confirm or edit annotation."

    # ── Merge ─────────────────────────────────────────────────────────────────

    def merge_selected(self, pixel_dict: dict, delta_t_dict: dict) -> str:
        """Union all Shift-selected polygons into a single new manual polygon.

        Removes original polygons from the canvas and their annotations from the
        session history. Pre-fills the panel from the first-selected polygon.

        Returns a status message, or "" if merge was not possible.
        """
        from shapely.geometry import Polygon as ShapelyPoly
        from shapely.ops import unary_union

        multi = self._canvas.get_multi_selected()
        if len(multi) < 2:
            return "Shift+click 2+ polygons, then press M to merge."

        pixel_polys = []
        for idx in multi:
            coords = pixel_dict.get(idx, [])
            pts = [[pt[0], pt[1]] for pt in coords if pt is not None]
            if len(pts) >= 3:
                try:
                    pixel_polys.append(ShapelyPoly(pts))
                except Exception:
                    pass

        if len(pixel_polys) < 2:
            return "Not enough valid polygon geometry to merge."

        merged = unary_union(pixel_polys)
        if merged.is_empty:
            return "Merge produced empty geometry."

        if merged.geom_type == "Polygon":
            merged_coords = [[x, y] for x, y in merged.exterior.coords[:-1]]
        else:
            merged_coords = [[x, y] for x, y in merged.convex_hull.exterior.coords[:-1]]

        # Geographic centroid from any shapefile-sourced polygons in the selection
        lon, lat = 0.0, 0.0
        sf_indices = [i for i in multi if i < MANUAL_POLYGON_BASE]
        if sf_indices:
            try:
                from shapely.ops import unary_union as _uu
                geo_polys = [self._project.gdf.geometry.iloc[i] for i in sf_indices]
                geo_merged = _uu(geo_polys)
                c = geo_merged.centroid
                lon, lat = c.x, c.y
            except Exception:
                pass

        shp_idx = self._next_id()

        # Remove originals from canvas and push undo entries (one undo step)
        with self._session.group():
            for orig_idx in multi:
                if orig_idx in self._project.annotations:
                    before = self._project.annotations[orig_idx]
                    self._session.push(
                        HistoryEntry(shp_index=orig_idx, before=before, after=None),
                        record_feedback=False,
                    )
                self._canvas.remove_polygon(orig_idx)
                pixel_dict.pop(orig_idx, None)
                delta_t_dict.pop(orig_idx, None)

        self._canvas.clear_multi_select()

        # Add merged polygon
        pixel_dict[shp_idx] = merged_coords
        item = PolygonItem(shp_index=shp_idx, pixel_coords=merged_coords, annotated=False)
        self._canvas.add_polygon(shp_idx, item)
        self._canvas.select_polygon(shp_idx)

        # Pre-fill panel from first-selected polygon's properties
        img_path = self._current_image_path()
        date_str, time_str = extract_exif_datetime(img_path)
        first_rec = self._project.annotations.get(multi[0])

        if first_rec is None and multi[0] < MANUAL_POLYGON_BASE:
            auto_rack = auto_panel = auto_module = auto_row = auto_col = ""
            try:
                row = self._project.gdf.iloc[multi[0]]
                auto_rack   = str(row["Rack"])   if "Rack"   in row.index else ""
                auto_panel  = str(row["Panel"])  if "Panel"  in row.index else ""
                auto_module = str(row["Module"]) if "Module" in row.index else ""
                auto_row    = str(row["row"])    if "row"    in row.index else ""
                auto_col    = str(row["col"])    if "col"    in row.index else ""
            except Exception:
                pass
            self._panel.load_polygon(
                shp_index=shp_idx, pixel_coords=merged_coords, existing_rec=None,
                auto_date=date_str, auto_time=time_str, auto_delta_t=None,
                auto_lon=lon, auto_lat=lat,
                auto_rack=auto_rack, auto_panel=auto_panel, auto_module=auto_module,
                auto_row=auto_row, auto_col=auto_col,
            )
        else:
            pre_rec = None
            if first_rec:
                pre_rec = AnnotationRecord(
                    shp_index=shp_idx,
                    anomaly=first_rec.anomaly,
                    rack=first_rec.rack,
                    panel=first_rec.panel,
                    module=first_rec.module,
                    row=first_rec.row,
                    col=first_rec.col,
                    image_name="",
                    date=date_str,
                    time=time_str,
                    delta_t=first_rec.delta_t,
                    longitude=lon,
                    latitude=lat,
                    block=first_rec.block,
                    panel_id_full=first_rec.panel_id_full,
                    pixel_coords=merged_coords,
                )
            self._panel.load_polygon(
                shp_index=shp_idx, pixel_coords=merged_coords, existing_rec=pre_rec,
                auto_date=date_str, auto_time=time_str, auto_delta_t=None,
                auto_lon=lon, auto_lat=lat,
            )

        return f"Merged {len(multi)} polygons → #{shp_idx}. Fill in annotation."

    # ── AI module classification ──────────────────────────────────────────────

    def scan_modules(
        self, pixel_dict: dict, delta_t_dict: dict, model_path: str
    ) -> tuple[int, str]:
        """Classify each shapefile module in the current image and mark anomalies.

        For every shapefile-sourced polygon projected onto the current image the
        model predicts Normal or a specific anomaly. Anomalous modules get an
        AnnotationRecord (metadata pulled from the shapefile row); Normal modules
        and modules the user already annotated are left untouched.

        Args:
            pixel_dict:    current image's {shp_index: pixel polygon} dict.
            delta_t_dict:  current image's {shp_index: delta_t} dict.
            model_path:    path to the .onnx classification model from preferences.

        Returns:
            (count, error_message) - count marked, error_message != "" on failure.
        """
        from annotation_tool.ai.classifier import ModuleClassifier
        from annotation_tool.ai.preprocess import load_thermal_gray, scale_poly
        from annotation_tool.generate.weights import resolve_classifier

        def prepare(img_path, candidates):
            """Grayscale frame + polygons rescaled into that frame's resolution."""
            gray, gw, gh = load_thermal_gray(img_path)
            ref_wh = self._display_wh(img_path)
            if not ref_wh:
                return gray, candidates
            return gray, {
                idx: scale_poly(coords, ref_wh, (gw, gh))
                for idx, coords in candidates.items()
            }

        return self._scan(
            pixel_dict, delta_t_dict,
            classifier_cls=ModuleClassifier,
            resolve=lambda: resolve_classifier(model_path),
            cache_attr="_clf",
            prepare=prepare,
            conf_key="classifier_conf",
            no_model_msg="No classifier model available. Set one in Preferences -> Model.",
        )

    def scan_modules_hotspot(
        self, pixel_dict: dict, delta_t_dict: dict, model_path: str
    ) -> tuple[int, str]:
        """Classify modules with the non-YOLO tabular (hotspot-feature) model.

        Same shape and behaviour as scan_modules, but predicts from numeric
        hotspot features (delta-T, temperature stats, hot-region shape and
        position - see ai/hotspot_features.py) computed on the raw
        absolute-temperature frame, instead of from what the crop looks like as
        a picture. An independent second opinion; both run on CPU.
        """
        from annotation_tool.ai.hotspot_classifier import HotspotClassifier
        from annotation_tool.generate.weights import resolve_hotspot_classifier

        def prepare(img_path, candidates):
            """Raw Celsius frame + polygons rescaled into that frame's resolution."""
            from annotation_tool.ai.preprocess import _ensure_sdk_path

            _ensure_sdk_path()
            from dji_thermal import get_thermal_array

            thermal = get_thermal_array(
                str(img_path), getattr(self._project, "drone_model", "M3T"))
            th, tw = thermal.shape
            ref_wh = self._display_wh(img_path)
            if not ref_wh or (ref_wh[0], ref_wh[1]) == (tw, th):
                return thermal, candidates
            sx, sy = tw / ref_wh[0], th / ref_wh[1]
            return thermal, {
                idx: [[p[0] * sx, p[1] * sy] for p in coords if p is not None]
                for idx, coords in candidates.items()
            }

        return self._scan(
            pixel_dict, delta_t_dict,
            classifier_cls=HotspotClassifier,
            resolve=lambda: resolve_hotspot_classifier(model_path),
            cache_attr="_hotspot_clf",
            prepare=prepare,
            conf_key="hotspot_conf",
            no_model_msg="No hotspot model set. Set one in Preferences -> Model.",
        )

    def _scan(
        self, pixel_dict: dict, delta_t_dict: dict, *,
        classifier_cls, resolve, cache_attr: str, prepare,
        conf_key: str, no_model_msg: str,
    ) -> tuple[int, str]:
        """Shared body of both AI scans.

        The two scans differ only in which model they load and how the frame
        they score is decoded - one wants an 8-bit grayscale image, the other
        raw Celsius. Everything else (which modules are eligible, the crop
        inset, the clustering, the records that come out) was duplicated
        line-for-line between them and had already started to drift.
        ``prepare`` is the seam.
        """
        from annotation_tool.ai.clustering import cluster_same_class
        from annotation_tool.ai.preprocess import inset_poly

        if getattr(self._project, "image_type", "thermal") != "thermal":
            return 0, "AI scan is available for thermal images only."

        model_path = resolve()
        if not model_path:
            return 0, no_model_msg

        # Models are cached by path: reloading a network for every image was
        # the slowest part of scanning a folder.
        clf = getattr(self, cache_attr, None)
        if clf is None or getattr(self, cache_attr + "_path", None) != model_path:
            clf = classifier_cls()
            ok, err = clf.load(model_path)
            if not ok:
                return 0, f"Failed to load model: {err}"
            setattr(self, cache_attr, clf)
            setattr(self, cache_attr + "_path", model_path)

        # Only shapefile modules (not manual polygons) not already annotated.
        candidates = {
            idx: coords
            for idx, coords in pixel_dict.items()
            if idx < MANUAL_POLYGON_BASE
            and idx not in self._project.annotations
            and coords and len(coords) >= 3
        }
        if not candidates:
            return 0, ""

        img_path = self._current_image_path()
        try:
            frame, scaled = prepare(img_path, candidates)
        except Exception as e:  # noqa: BLE001
            return 0, f"Failed to decode frame: {e}"

        inset_pct = prefs.get("inference_crop_inset_pct")
        if inset_pct:
            scaled = {idx: inset_poly(coords, inset_pct) for idx, coords in scaled.items()}

        predictions = clf.classify_modules(frame, scaled, conf=prefs.get(conf_key))
        if not predictions:
            return 0, ""

        centroids = {
            shp_idx: (anomaly, self._shapefile_centroid(shp_idx))
            for shp_idx, (anomaly, _conf) in predictions.items()
        }
        cluster_ids = cluster_same_class(centroids)

        date_str, time_str = extract_exif_datetime(img_path)
        created = 0
        # Through the history, as one step: Ctrl+Z takes a whole scan back, and the
        # session marks each new record for the annotated-image export.
        with self._session.group():
            for shp_idx, (anomaly, _conf) in predictions.items():
                rack, panel, module, row_v, col_v = self._shapefile_meta(shp_idx)
                lon, lat = centroids[shp_idx][1]

                rec = AnnotationRecord(
                    shp_index=shp_idx,
                    anomaly=anomaly,
                    rack=rack, panel=panel, module=module, row=row_v, col=col_v,
                    image_name=img_path.name,
                    date=date_str,
                    time=time_str,
                    delta_t=delta_t_dict.get(shp_idx),
                    longitude=lon,
                    latitude=lat,
                    block="",
                    panel_id_full="",
                    pixel_coords=candidates[shp_idx],
                    source="ai",
                    cluster_id=cluster_ids.get(shp_idx),
                )
                self._session.push(
                    HistoryEntry(shp_index=shp_idx, before=None, after=rec),
                    record_feedback=False,
                )
                self._canvas.update_polygon_state(shp_idx, anomaly)
                created += 1

        return created, ""

    # ── Multi-selection: one defect / clear for every selected outline ───────

    def annotate_many(
        self, indices: list[int], anomaly: str, pixel_dict: dict, delta_t_dict: dict,
    ) -> int:
        """Mark every outline in ``indices`` as ``anomaly``, as one undo step.

        An existing record keeps its own properties (only the defect changes; an
        AI record that changes defect becomes "ai_corrected", as in the panel).
        A new one is filled from the shapefile row, EXIF and ΔT like a scan's.
        Returns how many records were written.
        """
        import dataclasses
        img_path = self._current_image_path()
        date_str, time_str = extract_exif_datetime(img_path)
        n = 0
        with self._session.group():
            for idx in indices:
                coords = pixel_dict.get(idx)
                if not coords or len(coords) < 3:
                    continue
                before = self._project.annotations.get(idx)
                if before is not None:
                    if before.anomaly == anomaly:
                        continue
                    source = before.source
                    if source in ("ai", "ai_corrected"):
                        source = "ai_corrected"
                    rec = dataclasses.replace(before, anomaly=anomaly, source=source,
                                              image_name=img_path.name)
                else:
                    rack = panel = module = row_v = col_v = ""
                    lon = lat = 0.0
                    if idx < MANUAL_POLYGON_BASE:
                        rack, panel, module, row_v, col_v = self._shapefile_meta(idx)
                        lon, lat = self._shapefile_centroid(idx)
                    rec = AnnotationRecord(
                        shp_index=idx, anomaly=anomaly,
                        rack=rack, panel=panel, module=module, row=row_v, col=col_v,
                        image_name=img_path.name, date=date_str, time=time_str,
                        delta_t=delta_t_dict.get(idx), longitude=lon, latitude=lat,
                        pixel_coords=coords,
                    )
                self._session.push(HistoryEntry(shp_index=idx, before=before, after=rec))
                self._canvas.update_polygon_state(idx, anomaly)
                n += 1
        return n

    def clear_many(self, indices: list[int]) -> int:
        """Remove the annotations of every outline in ``indices``, as one undo step."""
        n = 0
        with self._session.group():
            for idx in indices:
                before = self._project.annotations.get(idx)
                if before is None:
                    continue
                self._session.push(HistoryEntry(shp_index=idx, before=before, after=None))
                self._canvas.update_polygon_state(idx, None)
                n += 1
        return n

    def _shapefile_meta(self, shp_idx: int) -> tuple[str, str, str, str, str]:
        """Pull (rack, panel, module, row, col) from the shapefile row."""
        try:
            r = self._project.gdf.iloc[shp_idx]
            get = lambda k: str(r[k]) if k in r.index else ""
            return get("Rack"), get("Panel"), get("Module"), get("row"), get("col")
        except Exception:
            return "", "", "", "", ""

    def _shapefile_centroid(self, shp_idx: int) -> tuple[float, float]:
        try:
            c = self._project.geoms[shp_idx].centroid
            return float(c.x), float(c.y)
        except Exception:
            return 0.0, 0.0

    def _display_wh(self, img_path: Path) -> tuple[int, int] | None:
        """Resolution the projected polygons are expressed in.

        Camera intrinsics (matches projection_cache) when available, else the
        image file's own pixel dimensions.
        """
        try:
            model = self._project.model
            pose = model.cameras.get(img_path.stem)
            intr = model.sensors.get(pose.sensor_id)
            return int(intr.width), int(intr.height)
        except Exception:
            pass
        try:
            from PIL import Image
            with Image.open(img_path) as im:
                return im.width, im.height
        except Exception:
            return None

    # ── Private helpers ───────────────────────────────────────────────────────

    def _next_id(self) -> int:
        shp_idx = self.next_manual_id
        self.next_manual_id += 1
        return shp_idx

    def _current_image_path(self) -> Path:
        return self._project.image_paths[self._project.current_image_idx]
