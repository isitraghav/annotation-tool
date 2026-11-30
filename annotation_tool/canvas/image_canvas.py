"""ImageCanvas: QGraphicsView with image display, polygon overlay, zoom/pan.

Public polygon API (use these instead of touching private attributes):
    add_polygon(shp_idx, item)    — register and display a PolygonItem
    remove_polygon(shp_idx)       — hide and unregister a PolygonItem
    select_polygon(shp_idx)       — single-select, deselects any previous
    get_selected_shp_index()      — current single-selection (or None)
    get_multi_selected()          — list of shift-selected indices
    deselect()                    — clear single selection
    clear_multi_select()          — clear all shift-selected polygons
    populate_polygons(...)        — bulk-replace polygons for a new image
    update_polygon_state(...)     — update one polygon's annotation color
"""

from __future__ import annotations

from pathlib import Path

from PyQt5.QtCore import Qt, QPointF, QRect, QRectF, QSize, QTimer, pyqtSignal
from PyQt5.QtGui import (
    QPixmap, QColor, QBrush, QWheelEvent,
    QImage, QPen,
)
from PyQt5.QtWidgets import (
    QGraphicsView, QGraphicsScene, QGraphicsPixmapItem,
    QGraphicsTextItem, QGraphicsItem, QGraphicsEllipseItem, QGraphicsLineItem,
    QLabel, QRubberBand,
)
from PyQt5.QtGui import QPolygonF

from annotation_tool.canvas.polygon_item import PolygonItem, PolygonVertex, RotationHandle
from annotation_tool.canvas import polygon_style
from annotation_tool.data.preferences import prefs as _prefs


class ImageCanvas(QGraphicsView):
    """Displays a thermal/visual image with projected polygon overlays.

    Signals:
        polygon_clicked(shp_index)          — user left-clicked a polygon
        polygon_modified(shp_index, coords) — polygon drag/vertex edit finished
        selection_cleared()                 — user clicked empty canvas area
        manual_polygon_drawn(coords)        — 4-point draw tool completed
        draw_mode_cancelled()               — Escape or explicit cancel in draw mode
        multi_selection_changed(indices)    — rubber band / Shift+click changed the multi-selection
    """

    polygon_clicked = pyqtSignal(int)
    polygon_modified = pyqtSignal(int, list)
    selection_cleared = pyqtSignal()
    manual_polygon_drawn = pyqtSignal(list)
    draw_mode_cancelled = pyqtSignal()
    multi_selection_changed = pyqtSignal(list)

    # A rubber band picks every outline it covers by at least this share of the
    # outline's area (the platform bench uses the same 1%).
    BAND_MIN_COVER = 0.01

    def __init__(self, parent=None):
        super().__init__(parent)
        self._scene = QGraphicsScene(self)
        self.setScene(self._scene)

        from PyQt5.QtGui import QPainter
        self.setRenderHint(QPainter.SmoothPixmapTransform, True)
        self.setDragMode(QGraphicsView.NoDrag)
        self.setTransformationAnchor(QGraphicsView.AnchorUnderMouse)
        self.setResizeAnchor(QGraphicsView.AnchorViewCenter)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setBackgroundBrush(QBrush(QColor(*_prefs.get("color_canvas_bg"))))
        _prefs.changed.connect(self._on_prefs_changed)

        self._pixmap_item: QGraphicsPixmapItem | None = None
        self._polygon_items: dict[int, PolygonItem] = {}
        self._selected_shp_index: int | None = None
        self._multi_selected_indices: list[int] = []

        self._panning = False
        self._pan_start = QPointF()
        self._user_zoomed = False

        self._loading_text: QGraphicsTextItem | None = None
        self._markings_visible = True
        self._prefer_native_jpeg = False

        # 4-point draw tool
        self._draw_mode = False
        self._draw_points: list[QPointF] = []
        self._draw_temp_items: list[QGraphicsItem] = []

        # Rubber-band multi-select (left-drag on empty photo)
        self._band = QRubberBand(QRubberBand.Rectangle, self.viewport())
        self._band_origin = None
        self._band_additive = False

        # Showing the paired visual photo (T): outlines hidden, view kept
        self._image_path: Path | None = None
        self._showing_twin: Path | None = None

        # Defect legend for the photo on screen (top-left overlay)
        self._legend = QLabel(self.viewport())
        self._legend.setAttribute(Qt.WA_TransparentForMouseEvents)
        self._legend.setStyleSheet(
            "QLabel { background: rgba(20,20,20,190); color: #eee; padding: 4px 6px;"
            " border-radius: 4px; font-size: 11px; }")
        self._legend.hide()

    # ── Public polygon management API ─────────────────────────────────────────

    def add_polygon(self, shp_idx: int, item: PolygonItem) -> None:
        """Register and display a PolygonItem on the canvas."""
        item.setVisible(self._markings_visible)
        item.setFlag(QGraphicsItem.ItemIsMovable, True)
        self._scene.addItem(item)
        self._polygon_items[shp_idx] = item

    def remove_polygon(self, shp_idx: int) -> None:
        """Remove a polygon from the scene and internal registry."""
        item = self._polygon_items.pop(shp_idx, None)
        if item and self._scene:
            self._scene.removeItem(item)

    def select_polygon(self, shp_idx: int) -> None:
        """Single-select a polygon, deselecting any currently selected polygon."""
        if self._selected_shp_index is not None and self._selected_shp_index != shp_idx:
            prev = self._polygon_items.get(self._selected_shp_index)
            if prev:
                prev.set_selected(False)
        self._selected_shp_index = shp_idx
        item = self._polygon_items.get(shp_idx)
        if item:
            item.set_selected(True)

    # ── Read-only accessors ───────────────────────────────────────────────────

    @property
    def markings_visible(self) -> bool:
        return self._markings_visible

    @property
    def draw_mode(self) -> bool:
        return self._draw_mode

    def get_selected_shp_index(self) -> int | None:
        return self._selected_shp_index

    def get_multi_selected(self) -> list[int]:
        return list(self._multi_selected_indices)

    # ── Selection helpers ─────────────────────────────────────────────────────

    def deselect(self):
        if self._selected_shp_index is not None:
            item = self._polygon_items.get(self._selected_shp_index)
            if item:
                item.set_selected(False)
            self._selected_shp_index = None

    def clear_multi_select(self):
        for idx in self._multi_selected_indices:
            item = self._polygon_items.get(idx)
            if item:
                item.set_multi_selected(False)
        self._multi_selected_indices = []

    def set_multi_selected(self, indices: list[int], additive: bool = False) -> None:
        """Replace (or extend) the multi-selection and announce it."""
        if not additive:
            self.clear_multi_select()
        if self._selected_shp_index is not None:
            self.deselect()
            self.selection_cleared.emit()
        for idx in indices:
            item = self._polygon_items.get(idx)
            if item is not None and idx not in self._multi_selected_indices:
                self._multi_selected_indices.append(idx)
                item.set_multi_selected(True)
        self.multi_selection_changed.emit(list(self._multi_selected_indices))

    def visible_indices(self) -> list[int]:
        return list(self._polygon_items)

    def toggle_markings(self):
        self._markings_visible = not self._markings_visible
        self._sync_outline_visibility()

    def _sync_outline_visibility(self):
        show = self._markings_visible and self._showing_twin is None
        for item in self._polygon_items.values():
            item.setVisible(show)

    # ── Image type ────────────────────────────────────────────────────────────

    def set_image_type(self, image_type: str):
        """Use native JPEG decoder for visual ortho images (faster, ~60% less RAM)."""
        self._prefer_native_jpeg = image_type == "visual"

    # ── 4-point draw tool ─────────────────────────────────────────────────────

    def start_draw_mode(self):
        self._draw_mode = True
        self._draw_points.clear()
        self._clear_draw_preview()
        self.setCursor(Qt.CrossCursor)
        self._show_loading_text("Draw mode: click 4 points to create polygon  [Esc = cancel]")

    def cancel_draw_mode(self):
        self._draw_mode = False
        self._draw_points.clear()
        self._clear_draw_preview()
        self.setCursor(Qt.ArrowCursor)
        self._hide_loading_text()
        self.draw_mode_cancelled.emit()

    def _clear_draw_preview(self):
        for item in self._draw_temp_items:
            if self._scene:
                self._scene.removeItem(item)
        self._draw_temp_items.clear()

    def _update_draw_preview(self):
        self._clear_draw_preview()
        pts = self._draw_points
        dot_pen = QPen(QColor(255, 80, 80, 230), 1.5)
        dot_brush = QBrush(QColor(255, 255, 255, 200))
        line_pen = QPen(QColor(255, 80, 80, 180), 1.5, Qt.DashLine)
        line_pen.setCosmetic(True)

        for i, p in enumerate(pts):
            dot = QGraphicsEllipseItem(p.x() - 5, p.y() - 5, 10, 10)
            dot.setPen(dot_pen)
            dot.setBrush(dot_brush)
            dot.setZValue(100)
            self._scene.addItem(dot)
            self._draw_temp_items.append(dot)

            if i > 0:
                prev = pts[i - 1]
                line = QGraphicsLineItem(prev.x(), prev.y(), p.x(), p.y())
                line.setPen(line_pen)
                line.setZValue(99)
                self._scene.addItem(line)
                self._draw_temp_items.append(line)

        if len(pts) >= 3:
            close_line = QGraphicsLineItem(pts[-1].x(), pts[-1].y(), pts[0].x(), pts[0].y())
            close_line.setPen(line_pen)
            close_line.setZValue(99)
            self._scene.addItem(close_line)
            self._draw_temp_items.append(close_line)

    # ── Image loading ─────────────────────────────────────────────────────────

    def load_image(self, image_path: Path):
        """Display the image; clears all polygons. Call populate_polygons() after projection."""
        self._clear_all_polygons()
        self._user_zoomed = False
        self._image_path = image_path
        self._showing_twin = None

        pxmap = _load_pixmap(image_path, prefer_native=self._prefer_native_jpeg)
        if self._pixmap_item is None:
            self._pixmap_item = QGraphicsPixmapItem(pxmap)
            self._pixmap_item.setZValue(0)
            self._scene.addItem(self._pixmap_item)
        else:
            self._pixmap_item.setPixmap(pxmap)

        self._scene.setSceneRect(QRectF(self._pixmap_item.boundingRect()))
        QTimer.singleShot(0, lambda: self.fitInView(self._pixmap_item, Qt.KeepAspectRatio))
        self._show_loading_text("Projecting polygons…")

    def prefetch(self, paths: list[Path]) -> None:
        """Decode these photos in the background so opening them is instant."""
        prefetch_photos(paths, prefer_native=self._prefer_native_jpeg)

    @property
    def showing_twin(self) -> Path | None:
        return self._showing_twin

    def show_twin(self, twin: Path | None) -> None:
        """Swap the photo for its paired visual image (outlines hidden: the two
        cameras' frames differ), or back to the photo when ``twin`` is None.
        The same part of the scene stays in view."""
        if self._pixmap_item is None or self._image_path is None:
            return
        target = twin or self._image_path
        # The visual JPEG is a plain JPEG; the thermal one may be a DJI R-JPEG.
        native = self._prefer_native_jpeg if twin is None else True
        px = _load_pixmap(target, prefer_native=native)
        old = self._pixmap_item.pixmap().size()
        self._pixmap_item.setPixmap(px)
        self._showing_twin = twin
        if px.size() != old:
            sx = px.width() / max(1, old.width())
            centre = self.mapToScene(self.viewport().rect().center())
            self._scene.setSceneRect(QRectF(self._pixmap_item.boundingRect()))
            if self._user_zoomed:
                self.scale(1 / sx, 1 / sx)
                self.centerOn(centre.x() * sx, centre.y() * sx)
            else:
                self.fitInView(self._pixmap_item, Qt.KeepAspectRatio)
        self._sync_outline_visibility()

    def set_legend(self, entries: list[tuple[str, str, int]]) -> None:
        """[(defect, '#rrggbb', count)] for the photo on screen; empty hides it."""
        if not entries:
            self._legend.hide()
            return
        rows = "".join(
            f"<div><span style='color:{c}'>&#9632;</span> {name} "
            f"<span style='color:#999'>{n}</span></div>"
            for name, c, n in entries)
        self._legend.setText(rows)
        self._legend.adjustSize()
        self._legend.move(8, 8)
        self._legend.show()
        self._legend.raise_()

    def fit_view(self):
        if self._pixmap_item:
            self._user_zoomed = False
            self.fitInView(self._pixmap_item, Qt.KeepAspectRatio)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if not self._user_zoomed and self._pixmap_item:
            self.fitInView(self._pixmap_item, Qt.KeepAspectRatio)

    # ── Bulk polygon operations ───────────────────────────────────────────────

    def populate_polygons(
        self,
        pixel_dict: dict,
        annotations: dict,
        selected_shp_index: int | None = None,
    ):
        """Replace all polygons for a new image projection result."""
        self._hide_loading_text()
        self._clear_all_polygons()
        if self._pixmap_item and not self._user_zoomed:
            self.fitInView(self._pixmap_item, Qt.KeepAspectRatio)

        for shp_idx, coords in pixel_dict.items():
            rec = annotations.get(shp_idx)
            item = PolygonItem(
                shp_index=shp_idx,
                pixel_coords=coords,
                annotated=rec is not None,
                anomaly_type=rec.anomaly if rec else None,
            )
            item.setVisible(self._markings_visible)
            item.setFlag(QGraphicsItem.ItemIsMovable, True)
            self._scene.addItem(item)
            self._polygon_items[shp_idx] = item

        if selected_shp_index is not None and selected_shp_index in self._polygon_items:
            self.select_polygon(selected_shp_index)

    def update_polygon_state(self, shp_idx: int, anomaly_type: str | None):
        """Update a single polygon's visual annotation state."""
        item = self._polygon_items.get(shp_idx)
        if item:
            if anomaly_type is None:
                item.set_unannotated()
            else:
                item.set_annotated(anomaly_type)


    # ── Mouse events ──────────────────────────────────────────────────────────

    def mousePressEvent(self, event):
        if event.button() == Qt.MiddleButton or (
            event.button() == Qt.LeftButton and event.modifiers() & Qt.AltModifier
        ):
            self._panning = True
            self._pan_start = event.pos()
            self.setCursor(Qt.ClosedHandCursor)
            event.accept()
            return

        if self._draw_mode and event.button() == Qt.LeftButton:
            scene_pos = self.mapToScene(event.pos())
            self._draw_points.append(scene_pos)
            self._update_draw_preview()
            if len(self._draw_points) == 4:
                coords = [[p.x(), p.y()] for p in self._draw_points]
                self._draw_mode = False
                self._draw_points.clear()
                self._clear_draw_preview()
                self.setCursor(Qt.ArrowCursor)
                self._hide_loading_text()
                self.manual_polygon_drawn.emit(coords)
            event.accept()
            return

        if event.button() == Qt.LeftButton:
            scene_pos = self.mapToScene(event.pos())
            items = self._scene.items(scene_pos)

            # Rotation handle hit-test: ItemIgnoresTransformations breaks scene.items()
            if self._selected_shp_index is not None:
                sel = self._polygon_items.get(self._selected_shp_index)
                if sel is not None and sel._rot_handle is not None:
                    rh_pos = sel.mapToScene(sel._rot_handle.pos())
                    view_scale = self.transform().m11()
                    thresh = (sel._rot_handle._polygon._rot_anchor_pos().y() + 4) / view_scale
                    # Use stored handle radius for threshold
                    s = polygon_style.get()
                    thresh = (s.rot_handle_radius + 4) / view_scale
                    dx = scene_pos.x() - rh_pos.x()
                    dy = scene_pos.y() - rh_pos.y()
                    if dx * dx + dy * dy <= thresh * thresh:
                        super().mousePressEvent(event)
                        return

            if items:
                top_item = items[0]
                if isinstance(top_item, (PolygonVertex, RotationHandle)):
                    super().mousePressEvent(event)
                    return

            clicked_poly = next((i for i in items if isinstance(i, PolygonItem)), None)
            shift_held = bool(event.modifiers() & Qt.ShiftModifier)

            if shift_held and clicked_poly is not None:
                idx = clicked_poly.shp_index()
                if self._selected_shp_index is not None:
                    self.deselect()
                    self.selection_cleared.emit()
                if idx in self._multi_selected_indices:
                    self._multi_selected_indices.remove(idx)
                    clicked_poly.set_multi_selected(False)
                else:
                    self._multi_selected_indices.append(idx)
                    clicked_poly.set_multi_selected(True)
                self.multi_selection_changed.emit(list(self._multi_selected_indices))
                event.accept()
                return

            if clicked_poly is None:
                # Empty photo: start a rubber band (a plain click still just
                # clears the selection; the band only shows once dragged).
                self._band_origin = event.pos()
                self._band_additive = shift_held
                self._band.setGeometry(QRect(event.pos(), QSize()))
                if not shift_held:
                    if self._multi_selected_indices:
                        self.clear_multi_select()
                        self.multi_selection_changed.emit([])
                    self.deselect()
                    self.selection_cleared.emit()
                event.accept()
                return

            if self._multi_selected_indices:
                self.clear_multi_select()
                self.multi_selection_changed.emit([])

            self.deselect()

            if clicked_poly is not None:
                clicked_poly.set_selected(True)
                self._selected_shp_index = clicked_poly.shp_index()
                self.polygon_clicked.emit(self._selected_shp_index)
                super().mousePressEvent(event)
                return
            else:
                self.selection_cleared.emit()

        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if self._band_origin is not None:
            rect = QRect(self._band_origin, event.pos()).normalized()
            if rect.width() > 3 or rect.height() > 3:
                self._band.setGeometry(rect)
                self._band.show()
            event.accept()
            return
        if self._panning:
            delta = event.pos() - self._pan_start
            self._pan_start = event.pos()
            self.horizontalScrollBar().setValue(self.horizontalScrollBar().value() - delta.x())
            self.verticalScrollBar().setValue(self.verticalScrollBar().value() - delta.y())
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.LeftButton and self._band_origin is not None:
            self._band_origin = None
            if self._band.isVisible():
                self._band.hide()
                scene_rect = self.mapToScene(self._band.geometry()).boundingRect()
                picked = self._polygons_in(scene_rect)
                if picked or not self._band_additive:
                    self.set_multi_selected(picked, additive=self._band_additive)
            event.accept()
            return
        if event.button() in (Qt.MiddleButton, Qt.LeftButton) and self._panning:
            self._panning = False
            self.setCursor(Qt.ArrowCursor)
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def keyPressEvent(self, event):
        if self._draw_mode and event.key() == Qt.Key_Escape:
            self.cancel_draw_mode()
            event.accept()
            return
        super().keyPressEvent(event)

    def wheelEvent(self, event: QWheelEvent):
        self._user_zoomed = True
        zf = float(_prefs.get("zoom_factor"))
        self.scale(zf if event.angleDelta().y() > 0 else 1.0 / zf,
                   zf if event.angleDelta().y() > 0 else 1.0 / zf)
        event.accept()

    # ── Preference changes ────────────────────────────────────────────────────

    def _on_prefs_changed(self, key: str):
        if key in ("color_canvas_bg", ""):
            self.setBackgroundBrush(QBrush(QColor(*_prefs.get("color_canvas_bg"))))
        polygon_style.refresh(_prefs)
        for item in self._polygon_items.values():
            item._apply_style()
            item.update()

    # ── Private helpers ───────────────────────────────────────────────────────

    def _polygons_in(self, scene_rect: QRectF) -> list[int]:
        """Outlines the box covers by at least BAND_MIN_COVER of their own area."""
        from shapely.geometry import Polygon as ShapelyPoly, box
        if not self._markings_visible or self._showing_twin is not None:
            return []
        b = box(scene_rect.left(), scene_rect.top(), scene_rect.right(), scene_rect.bottom())
        out = []
        for idx, item in self._polygon_items.items():
            qpoly = item.mapToScene(item.polygon())
            if not qpoly.boundingRect().intersects(scene_rect):
                continue
            pts = [(p.x(), p.y()) for p in qpoly]
            if len(pts) < 3:
                continue
            try:
                poly = ShapelyPoly(pts)
                if not poly.is_valid:
                    poly = poly.buffer(0)
                area = poly.area
                if area > 0 and poly.intersection(b).area / area >= self.BAND_MIN_COVER:
                    out.append(idx)
            except Exception:
                continue
        return out

    def _clear_all_polygons(self):
        for item in self._polygon_items.values():
            self._scene.removeItem(item)
        self._polygon_items.clear()
        self._selected_shp_index = None
        self._multi_selected_indices = []

    def _show_loading_text(self, text: str):
        self._hide_loading_text()
        self._loading_text = QGraphicsTextItem(text)
        self._loading_text.setDefaultTextColor(QColor(255, 255, 100))
        self._loading_text.setZValue(10)
        self._loading_text.setPos(10, 10)
        self._scene.addItem(self._loading_text)

    def _hide_loading_text(self):
        if self._loading_text:
            self._scene.removeItem(self._loading_text)
            self._loading_text = None


# ── Photo cache ───────────────────────────────────────────────────────────────
#
# Decoding is the slow part of switching photos. Two levels:
#   - decoded QImages, filled ahead of time by a background pool for the photos
#     around the current one (QImage, unlike QPixmap, is safe off the GUI thread);
#   - a few QPixmaps for the photos actually shown.

import threading
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor

_PIXMAP_CACHE_SIZE = 3
_QIMAGE_CACHE_SIZE = 8

_pixmap_cache: "OrderedDict[str, QPixmap]" = OrderedDict()
_qimage_cache: "OrderedDict[str, QImage]" = OrderedDict()
_qimage_lock = threading.Lock()
_decode_pool: ThreadPoolExecutor | None = None
_decode_pending: set[str] = set()


def _cache_key(image_path: Path, prefer_native: bool) -> str:
    return f"{image_path}|{int(prefer_native)}"


def _load_pixmap(image_path: Path, prefer_native: bool = False) -> QPixmap:
    """The photo as a QPixmap: from the shown-photo cache, else from a decode the
    read-ahead already did, else decoded now."""
    key = _cache_key(image_path, prefer_native)
    px = _pixmap_cache.get(key)
    if px is not None:
        _pixmap_cache.move_to_end(key)
        return px
    with _qimage_lock:
        qimg = _qimage_cache.get(key)
    if qimg is None:
        qimg = _decode_qimage(image_path, prefer_native)
    px = QPixmap.fromImage(qimg) if qimg is not None else _placeholder()
    _pixmap_cache[key] = px
    while len(_pixmap_cache) > _PIXMAP_CACHE_SIZE:
        _pixmap_cache.popitem(last=False)
    return px


def prefetch_photos(paths: list[Path], prefer_native: bool = False) -> None:
    """Decode these photos in the background (nearest first) so opening them is
    instant. Decodes outside this window are dropped from the cache."""
    global _decode_pool
    if _decode_pool is None:
        _decode_pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="photo-decode")
    keys = [_cache_key(p, prefer_native) for p in paths]
    keep = set(keys)
    with _qimage_lock:
        for k in [k for k in _qimage_cache if k not in keep]:
            del _qimage_cache[k]
        todo = [(p, k) for p, k in zip(paths, keys)
                if k not in _qimage_cache and k not in _decode_pending and k not in _pixmap_cache]
        _decode_pending.update(k for _, k in todo)

    def job(path: Path, key: str):
        try:
            img = _decode_qimage(path, prefer_native)
            if img is not None:
                with _qimage_lock:
                    _qimage_cache[key] = img
                    while len(_qimage_cache) > _QIMAGE_CACHE_SIZE:
                        _qimage_cache.popitem(last=False)
        finally:
            with _qimage_lock:
                _decode_pending.discard(key)

    for path, key in todo:
        _decode_pool.submit(job, path, key)


def _placeholder() -> QPixmap:
    placeholder = QPixmap(640, 480)
    placeholder.fill(QColor(80, 20, 20))
    return placeholder


def _decode_qimage(image_path: Path, prefer_native: bool = False) -> QImage | None:
    """Decode to a QImage. Thread-safe.

    prefer_native=True: Qt's own JPEG decoder - fast and lean for large standard
    JPEGs (visual ortho). Otherwise PIL first: it reads DJI R-JPEGs whose
    proprietary APP segments trip Qt. PIL's pixels go straight into the QImage;
    this used to re-encode them as a quality-95 JPEG for Qt to decode again,
    which cost a second decode plus an encode on every photo switch and
    softened the image.
    """
    if prefer_native:
        qimg = QImage(str(image_path))
        if not qimg.isNull():
            return qimg

    try:
        from PIL import Image
        with Image.open(image_path) as im:
            rgb = im.convert("RGB")
        w, h = rgb.size
        data = rgb.tobytes("raw", "RGB")
        # copy(): the QImage must own its pixels once `data` goes away.
        qimg = QImage(data, w, h, 3 * w, QImage.Format_RGB888).copy()
        if not qimg.isNull():
            return qimg
    except Exception:
        pass

    if not prefer_native:
        qimg = QImage(str(image_path))
        if not qimg.isNull():
            return qimg
    return None
