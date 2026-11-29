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

from PyQt5.QtCore import Qt, QPointF, QRectF, QTimer, pyqtSignal
from PyQt5.QtGui import (
    QPixmap, QColor, QBrush, QWheelEvent,
    QImage, QPen,
)
from PyQt5.QtWidgets import (
    QGraphicsView, QGraphicsScene, QGraphicsPixmapItem,
    QGraphicsTextItem, QGraphicsItem, QGraphicsEllipseItem, QGraphicsLineItem,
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
    """

    polygon_clicked = pyqtSignal(int)
    polygon_modified = pyqtSignal(int, list)
    selection_cleared = pyqtSignal()
    manual_polygon_drawn = pyqtSignal(list)
    draw_mode_cancelled = pyqtSignal()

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

    def toggle_markings(self):
        self._markings_visible = not self._markings_visible
        for item in self._polygon_items.values():
            item.setVisible(self._markings_visible)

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
                event.accept()
                return

            if self._multi_selected_indices:
                self.clear_multi_select()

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
        if self._panning:
            delta = event.pos() - self._pan_start
            self._pan_start = event.pos()
            self.horizontalScrollBar().setValue(self.horizontalScrollBar().value() - delta.x())
            self.verticalScrollBar().setValue(self.verticalScrollBar().value() - delta.y())
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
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


# ── Pixmap cache ──────────────────────────────────────────────────────────────

_pixmap_cache: dict[str, QPixmap] = {}
_pixmap_order: list[str] = []
_PIXMAP_CACHE_SIZE = 3


def _load_pixmap(image_path: Path, prefer_native: bool = False) -> QPixmap:
    """Load image as QPixmap with a small LRU cache (3 entries).

    prefer_native=True: use Qt's built-in JPEG decoder — ~3× faster, ~60% less
    peak RAM. Good for large standard JPEGs (visual ortho).

    prefer_native=False (default): run PIL first to strip DJI RJPEG proprietary
    APP segments cleanly, then fall back to Qt native if PIL fails.
    """
    key = str(image_path)
    if key in _pixmap_cache:
        _pixmap_order.remove(key)
        _pixmap_order.append(key)
        return _pixmap_cache[key]

    px = _decode_pixmap(image_path, prefer_native=prefer_native)
    _pixmap_cache[key] = px
    _pixmap_order.append(key)
    while len(_pixmap_order) > _PIXMAP_CACHE_SIZE:
        _pixmap_cache.pop(_pixmap_order.pop(0), None)
    return px


def _decode_pixmap(image_path: Path, prefer_native: bool = False) -> QPixmap:
    if prefer_native:
        qimg = QImage(str(image_path))
        if not qimg.isNull():
            return QPixmap.fromImage(qimg)

    try:
        from PIL import Image
        import io as _io
        pil_img = Image.open(image_path).convert("RGB")
        buf = _io.BytesIO()
        pil_img.save(buf, format="JPEG", quality=95, subsampling=0)
        buf.seek(0)
        qimg = QImage()
        qimg.loadFromData(buf.read(), "JPEG")
        if not qimg.isNull():
            return QPixmap.fromImage(qimg)
    except Exception:
        pass

    if not prefer_native:
        qimg = QImage(str(image_path))
        if not qimg.isNull():
            return QPixmap.fromImage(qimg)

    placeholder = QPixmap(640, 480)
    placeholder.fill(QColor(80, 20, 20))
    return placeholder
