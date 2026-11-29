"""Home screen: pick which kind of annotation this session is.

Everything downstream differs between the two - inputs, canvas, vocabulary,
exports - so the choice is made once, here, instead of being a mode toggle
buried inside a shared setup form.
"""
from __future__ import annotations

from PyQt5.QtCore import Qt, pyqtSignal
from PyQt5.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from annotation_tool.version import __version__

_CARD = """
QFrame#card {
    background-color: #2b2b2e;
    border: 1px solid #3c3c40;
    border-radius: 8px;
}
QFrame#card:hover {
    border: 1px solid %(accent)s;
    background-color: #313136;
}
"""

_TITLE = "font-size: 17px; font-weight: bold; color: #e8e8e8;"
_BODY = "font-size: 12px; color: #a0a0a8;"
_BULLETS = "font-size: 11px; color: #8a8a92;"


def _card(accent: str, title: str, blurb: str, bullets: list[str], button_text: str) -> tuple[QFrame, QPushButton]:
    frame = QFrame()
    frame.setObjectName("card")
    frame.setStyleSheet(_CARD % {"accent": accent})
    frame.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
    frame.setMinimumSize(320, 300)

    layout = QVBoxLayout(frame)
    layout.setContentsMargins(24, 24, 24, 24)
    layout.setSpacing(12)

    heading = QLabel(title)
    heading.setStyleSheet(_TITLE)

    accent_bar = QFrame()
    accent_bar.setFixedHeight(3)
    accent_bar.setStyleSheet(f"background-color: {accent}; border: none;")

    description = QLabel(blurb)
    description.setStyleSheet(_BODY)
    description.setWordWrap(True)

    detail = QLabel("\n".join(f"•  {b}" for b in bullets))
    detail.setStyleSheet(_BULLETS)
    detail.setWordWrap(True)

    button = QPushButton(button_text)
    button.setCursor(Qt.PointingHandCursor)
    button.setStyleSheet(
        f"background-color: {accent}; color: white; font-weight: bold; "
        "padding: 10px 20px; font-size: 13px; border-radius: 4px;"
    )

    layout.addWidget(heading)
    layout.addWidget(accent_bar)
    layout.addWidget(description)
    layout.addSpacing(4)
    layout.addWidget(detail)
    layout.addStretch(1)
    layout.addWidget(button)
    return frame, button


class HomeScreen(QWidget):
    """Two ways in: thermography (thermal/visual) or EL testing."""

    thermography_selected = pyqtSignal()
    el_selected = pyqtSignal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self._build()

    def _build(self) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(56, 40, 56, 40)
        outer.setSpacing(8)

        title = QLabel("Sylo Annotation Tool")
        title.setStyleSheet("font-size: 26px; font-weight: bold; color: #f0f0f0;")
        title.setAlignment(Qt.AlignCenter)

        subtitle = QLabel("Choose what you are annotating")
        subtitle.setStyleSheet("font-size: 13px; color: #9a9aa2;")
        subtitle.setAlignment(Qt.AlignCenter)

        outer.addWidget(title)
        outer.addWidget(subtitle)
        outer.addSpacing(28)

        cards = QHBoxLayout()
        cards.setSpacing(24)

        thermo_card, thermo_btn = _card(
            "#1a5c8a",
            "Thermography Annotation",
            "Drone thermal or visual imagery, projected onto a plant's module layout.",
            [
                "Thermal and visual ortho modes",
                "Shapefile, DEM and camera projection",
                "AI anomaly scan and hotspot classifier",
            ],
            "Start thermography",
        )
        el_card, el_btn = _card(
            "#7a4bab",
            "EL Testing Annotation",
            "Electroluminescence images marked cell by cell on a configurable grid.",
            [
                "Grid overlay with per-cell alignment",
                "14 defect types, old and new",
                "Excel, CSV and training cutout exports",
            ],
            "Start EL testing",
        )

        thermo_btn.clicked.connect(self.thermography_selected.emit)
        el_btn.clicked.connect(self.el_selected.emit)

        cards.addWidget(thermo_card)
        cards.addWidget(el_card)
        outer.addLayout(cards, 1)

        footer = QLabel(f"v{__version__}")
        footer.setStyleSheet("font-size: 11px; color: #6a6a72;")
        footer.setAlignment(Qt.AlignRight)
        outer.addSpacing(16)
        outer.addWidget(footer)
