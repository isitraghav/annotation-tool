"""Left sidebar: scrollable image list with thumbnails, annotation counts,
review ticks and per-photo defect colours, filterable by name and status."""

from __future__ import annotations

from pathlib import Path

import concurrent.futures

from PyQt5.QtCore import Qt, QSize, pyqtSignal, QThread, QMutex
from PyQt5.QtGui import QPixmap, QImage
from PyQt5.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, QListWidget, QListWidgetItem,
    QAbstractItemView, QLineEdit, QComboBox,
)

PANEL_W   = 200
THUMB_W   = 190   # fits inside 200px panel with small margins
THUMB_H   = 152   # 190 * 512/640 — maintains thermal 5:4 aspect ratio
ITEM_H    = THUMB_H + 22   # thumb + name label + spacing


def _load_thumb(idx: int, path: Path) -> tuple[int, QImage] | None:
    """Load a thumbnail in a worker thread; returns (idx, QImage) or None.

    draft() lets the JPEG decoder scale down while decoding (1/2..1/8), so a
    4000 px visual photo is never decoded at full size for a 190 px tile. The
    pixels go straight into a QImage (thread-safe); a QPixmap may only be made
    on the GUI thread, so the conversion happens in the slot."""
    try:
        from PIL import Image
        with Image.open(path) as pil:
            pil.draft("RGB", (THUMB_W * 2, THUMB_H * 2))
            pil = pil.convert("RGB")
        pil.thumbnail((THUMB_W, THUMB_H), Image.BILINEAR)
        w, h = pil.size
        qimg = QImage(pil.tobytes("raw", "RGB"), w, h, 3 * w, QImage.Format_RGB888).copy()
        return (idx, qimg) if not qimg.isNull() else None
    except Exception:
        return None


class ThumbnailLoader(QThread):
    """Background thread pool that loads image thumbnails and emits them."""

    thumbnail_ready = pyqtSignal(int, QImage)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._queue: list[tuple[int, Path]] = []
        self._mutex = QMutex()
        self._running = True

    def enqueue(self, idx: int, path: Path):
        self._mutex.lock()
        self._queue.append((idx, path))
        self._mutex.unlock()

    def stop(self):
        self._running = False

    def run(self):
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            futures: dict[concurrent.futures.Future, None] = {}
            while self._running:
                self._mutex.lock()
                batch, self._queue = self._queue[:], []
                self._mutex.unlock()
                for idx, path in batch:
                    futures[pool.submit(_load_thumb, idx, path)] = None
                done = [f for f in list(futures) if f.done()]
                for f in done:
                    del futures[f]
                    result = f.result()
                    if result:
                        self.thumbnail_ready.emit(*result)
                if not batch and not done:
                    self.msleep(30)
            # Drain remaining futures cleanly before thread exits
            for f in futures:
                f.cancel()


class _SmoothList(QListWidget):
    def wheelEvent(self, event):
        d = event.angleDelta().y()
        self.verticalScrollBar().setValue(
            self.verticalScrollBar().value() - d // 3
        )


class _SearchEdit(QLineEdit):
    """Search box.

    QLineEdit already takes typed characters and its own editing keys ahead of
    the window's single-key shortcuts, so letters, digits and Space type into
    the box. Everything else is left to the shortcuts: this used to swallow
    every key, so after one click here Esc, Enter, PgDown and Ctrl+Z did
    nothing and next-image and the defect keys looked broken. Esc or Enter now
    hands the keyboard back to the photo (AnnotationScreen._deselect /
    _mark_reviewed).
    """


class _ImageItemWidget(QWidget):
    """Single list item: filename label on top, thumbnail below."""

    def __init__(self, name: str):
        super().__init__()
        self._name = name
        layout = QVBoxLayout(self)
        layout.setContentsMargins(3, 3, 3, 2)
        layout.setSpacing(2)

        self._name_lbl = QLabel(name)
        self._name_lbl.setTextFormat(Qt.RichText)
        self._name_lbl.setAlignment(Qt.AlignCenter)
        self._name_lbl.setStyleSheet("font-size: 10px; color: #ccc;")
        self._name_lbl.setFixedHeight(16)
        layout.addWidget(self._name_lbl)

        self._thumb_lbl = QLabel()
        self._thumb_lbl.setAlignment(Qt.AlignCenter)
        self._thumb_lbl.setFixedSize(THUMB_W, THUMB_H)
        self._thumb_lbl.setStyleSheet("background: #1a1a1a;")
        self._raw_px: QPixmap | None = None
        layout.addWidget(self._thumb_lbl)

    def set_pixmap(self, px: QPixmap):
        self._raw_px = px
        w = self._thumb_lbl.width() or THUMB_W
        h = self._thumb_lbl.height() or THUMB_H
        self._thumb_lbl.setPixmap(px.scaled(w, h, Qt.KeepAspectRatio, Qt.SmoothTransformation))

    def set_state(self, count: int, reviewed: bool, colors: list[str]):
        """Name line: a tick once reviewed, the mark count, and a dot per defect
        type on the photo (in that defect's colour, at most six)."""
        tick = "<span style='color:#4caf50'>&#10003;</span> " if reviewed else ""
        cnt = f" <span style='color:#ffb74d'>[{count}]</span>" if count else ""
        dots = "".join(f"<span style='color:{c}'>&#9679;</span>" for c in colors[:6])
        self._name_lbl.setText(f"{tick}{self._name}{cnt} {dots}".strip())

    def set_count(self, count: int):
        self.set_state(count, False, [])


class ImageListPanel(QWidget):
    """Left sidebar showing all images as a scrollable list with thumbnails."""

    navigate = pyqtSignal(int)  # absolute image index

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumWidth(150)
        self._image_paths: list[Path] = []
        self._annotation_counts: dict[int, int] = {}
        self._reviewed: set[int] = set()
        self._item_widgets: list[_ImageItemWidget] = []

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        header = QLabel("Images")
        header.setAlignment(Qt.AlignCenter)
        header.setStyleSheet("font-weight: bold; padding: 4px; background: #2a2a2a;")
        layout.addWidget(header)

        self._search = _SearchEdit()
        self._search.setPlaceholderText("Search images…")
        self._search.setClearButtonEnabled(True)
        self._search.setStyleSheet("padding: 3px; margin: 3px; font-size: 11px;")
        self._search.textChanged.connect(self._apply_filter)

        self._status = QComboBox()
        self._status.addItems(["All", "To do", "Annotated", "Reviewed"])
        self._status.setToolTip("To do = not reviewed yet (Enter marks a photo reviewed)")
        self._status.setStyleSheet("margin: 0 3px 3px 3px; font-size: 11px;")
        self._status.currentIndexChanged.connect(lambda _i: self._apply_filter(self._search.text()))
        self._progress = QLabel("")
        self._progress.setStyleSheet("font-size: 10px; color: #aaa; padding: 0 4px 3px 4px;")
        row = QHBoxLayout()
        row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(self._search, 1)
        layout.addLayout(row)
        layout.addWidget(self._status)
        layout.addWidget(self._progress)

        self._list = _SmoothList()
        self._list.setSpacing(2)
        self._list.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self._list.setVerticalScrollMode(QAbstractItemView.ScrollPerPixel)
        self._list.itemClicked.connect(self._on_item_clicked)
        layout.addWidget(self._list)

        self._loader = ThumbnailLoader(self)
        self._loader.thumbnail_ready.connect(self._on_thumbnail_ready)
        self._loader.start()

    def set_images(self, image_paths: list[Path]):
        self._image_paths = list(image_paths)
        self._annotation_counts.clear()
        self._reviewed.clear()
        self._item_widgets.clear()
        self._list.clear()

        for i, p in enumerate(image_paths):
            widget = _ImageItemWidget(p.name)
            self._item_widgets.append(widget)

            item = QListWidgetItem()
            item.setData(Qt.UserRole, i)
            item.setSizeHint(QSize(PANEL_W, ITEM_H))
            self._list.addItem(item)
            self._list.setItemWidget(item, widget)

            self._loader.enqueue(i, p)

        self._apply_filter(self._search.text())

    def _apply_filter(self, text: str):
        """Hide non-matching rows. Rows stay in place so row index == image index."""
        q = text.strip().lower()
        mode = self._status.currentText() if hasattr(self, "_status") else "All"
        for i, p in enumerate(self._image_paths):
            item = self._list.item(i)
            if not item:
                continue
            hide = bool(q) and q not in p.name.lower()
            if not hide and mode != "All":
                done = i in self._reviewed
                n = self._annotation_counts.get(i, 0)
                hide = not ((mode == "To do" and not done)
                            or (mode == "Annotated" and n > 0)
                            or (mode == "Reviewed" and done))
            item.setHidden(hide)
        self._update_progress()

    def _update_progress(self):
        total = len(self._image_paths)
        if not total:
            self._progress.setText("")
            return
        marked = sum(1 for n in self._annotation_counts.values() if n)
        self._progress.setText(
            f"{len(self._reviewed)}/{total} reviewed · {marked} with marks")

    def set_image_state(self, idx: int, count: int, reviewed: bool, colors: list[str]):
        """Count, review tick and defect colours for one photo's row."""
        if not (0 <= idx < len(self._item_widgets)):
            return
        changed = (self._annotation_counts.get(idx, 0) != count) or ((idx in self._reviewed) != reviewed)
        self._annotation_counts[idx] = count
        (self._reviewed.add if reviewed else self._reviewed.discard)(idx)
        self._item_widgets[idx].set_state(count, reviewed, colors)
        if changed:
            self._apply_filter(self._search.text())

    def next_in_filter(self, idx: int, step: int = 1) -> int | None:
        """The next photo the current filter shows, from idx in direction step."""
        i = idx + step
        while 0 <= i < self._list.count():
            item = self._list.item(i)
            if item is not None and not item.isHidden():
                return i
            i += step
        return None

    def set_current(self, idx: int):
        if 0 <= idx < self._list.count():
            self._list.setCurrentRow(idx)
            item = self._list.item(idx)
            if item:
                self._list.scrollToItem(item)

    def update_annotation_count(self, idx: int, count: int):
        self.set_image_state(idx, count, idx in self._reviewed, [])

    def _on_item_clicked(self, item: QListWidgetItem):
        idx = item.data(Qt.UserRole)
        if idx is not None:
            self.navigate.emit(idx)

    def _on_thumbnail_ready(self, idx: int, img: QImage):
        if 0 <= idx < len(self._item_widgets):
            self._item_widgets[idx].set_pixmap(QPixmap.fromImage(img))

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._relayout_items()

    def _relayout_items(self):
        w = max(80, self.width() - 10)
        h = int(w * THUMB_H / THUMB_W)
        item_h = h + 22
        for i, widget in enumerate(self._item_widgets):
            widget._thumb_lbl.setFixedSize(w, h)
            if widget._raw_px and not widget._raw_px.isNull():
                widget._thumb_lbl.setPixmap(
                    widget._raw_px.scaled(w, h, Qt.KeepAspectRatio, Qt.SmoothTransformation)
                )
            item = self._list.item(i)
            if item:
                item.setSizeHint(QSize(w + 10, item_h))

    def stop_workers(self) -> None:
        """Stop the thumbnail thread. Called by AnnotationScreen.stop_workers:
        closeEvent alone never runs for a widget inside a window, so the thread
        outlived the screen and destroying a running QThread aborts the app."""
        self._loader.stop()
        self._loader.wait(2000)

    def closeEvent(self, event):
        self.stop_workers()
        super().closeEvent(event)
