"""Shared shell for the four training screens.

Every trainer now takes the same input — a list of dataset folders — so the
screens differ only in their model options, the parameters they hand the
worker, and which worker that is. This base owns the rest: the dataset list,
the environment check, the stage stepper, progress + ETA, the log pane and the
run/cancel wiring.

Subclasses set the class attributes and implement ``_model_options`` (add rows
to the Model box), ``_params`` (dict for the worker, or None after showing why
not) and ``_make_worker``.
"""

from __future__ import annotations

from pathlib import Path

from PyQt5.QtCore import Qt, pyqtSignal
from PyQt5.QtWidgets import (
    QFileDialog, QFormLayout, QGroupBox, QHBoxLayout, QLabel, QLineEdit,
    QMessageBox, QPlainTextEdit, QProgressBar, QPushButton, QSizePolicy,
    QVBoxLayout, QWidget,
)

_STEP_IDLE = "color:#888888; padding:4px 10px;"
_STEP_ACTIVE = ("color:white; background:#1a5c8a; border-radius:4px; "
                "padding:4px 10px; font-weight:bold;")
_STEP_DONE = "color:#8fd18f; padding:4px 10px; font-weight:bold;"

_DATASET_HINT = (
    "Drag folders in, paste a list of paths with Ctrl+V, or use Add folders…. "
    "Each folder is a training_dataset/ export (images/train + labels/train) — "
    "a parent folder containing one works too. Counts appear per folder once "
    "scanned."
)


def repo_root() -> Path:
    # annotation_tool/screens/train_base.py -> repo root is parents[2]
    return Path(__file__).resolve().parents[2]


def fmt_eta(seconds) -> str:
    if seconds is None or seconds < 0:
        return ""
    seconds = int(seconds)
    if seconds < 60:
        return f"~{seconds}s remaining"
    m, s = divmod(seconds, 60)
    if m < 60:
        return f"~{m}m {s:02d}s remaining"
    h, m = divmod(m, 60)
    return f"~{h}h {m:02d}m remaining"


class DatasetTrainScreen(QWidget):
    """Emits training_complete(dict) and back_to_setup()."""

    training_complete = pyqtSignal(dict)
    back_to_setup = pyqtSignal()

    TITLE = "Train"
    SUBTITLE = ""
    DATASET_TITLE = "Training datasets"
    STAGES: list[str] = []          # empty = no stepper (single-phase trainer)
    START_TEXT = "Train →"

    def __init__(self, parent=None):
        super().__init__(parent)
        self._worker = None
        self._setup_ui()
        self._refresh_env_status()
        self._refresh_start_enabled()

    # ── UI ───────────────────────────────────────────────────────────────────
    def _setup_ui(self):
        outer = QVBoxLayout(self)
        outer.setContentsMargins(40, 18, 40, 18)
        outer.setSpacing(10)

        title = QLabel(self.TITLE)
        title.setAlignment(Qt.AlignCenter)
        title.setStyleSheet("font-size: 22px; font-weight: bold; padding: 4px;")
        outer.addWidget(title)

        if self.SUBTITLE:
            sub = QLabel(self.SUBTITLE)
            sub.setAlignment(Qt.AlignCenter)
            sub.setWordWrap(True)
            sub.setStyleSheet("color:#aaaaaa;")
            outer.addWidget(sub)

        # ── Datasets ──
        from annotation_tool.widgets.dataset_list import DatasetListWidget
        dbox = QGroupBox(self.DATASET_TITLE)
        dlay = QVBoxLayout(dbox)
        self._datasets = DatasetListWidget(_DATASET_HINT)
        self._datasets.changed.connect(self._refresh_start_enabled)
        dlay.addWidget(self._datasets)
        outer.addWidget(dbox, stretch=1)

        # ── Model + hyperparameters ──
        mbox = QGroupBox("Model")
        mform = QFormLayout(mbox)
        mform.setSpacing(9)
        self._model_options(mform)
        outer.addWidget(mbox)

        # ── Environment status ──
        self._env_label = QLabel("")
        self._env_label.setWordWrap(True)
        self._env_label.setStyleSheet("padding:2px;")
        outer.addWidget(self._env_label)

        # ── Stage stepper ──
        self._steps: list[QLabel] = []
        if self.STAGES:
            step_row = QHBoxLayout(); step_row.addStretch()
            for i, name in enumerate(self.STAGES):
                lbl = QLabel(name); lbl.setStyleSheet(_STEP_IDLE)
                self._steps.append(lbl); step_row.addWidget(lbl)
                if i < len(self.STAGES) - 1:
                    arrow = QLabel("›"); arrow.setStyleSheet("color:#666666;")
                    step_row.addWidget(arrow)
            step_row.addStretch()
            outer.addLayout(step_row)

        # ── Progress ──
        self._bar = QProgressBar(); self._bar.setRange(0, 100); self._bar.setValue(0)
        outer.addWidget(self._bar)

        stat_row = QHBoxLayout()
        self._detail = QLabel("Idle."); self._detail.setStyleSheet("color:#cccccc;")
        self._eta = QLabel(""); self._eta.setStyleSheet("color:#8fb7d1;")
        self._eta.setAlignment(Qt.AlignRight)
        stat_row.addWidget(self._detail, stretch=1); stat_row.addWidget(self._eta)
        outer.addLayout(stat_row)

        # ── Log ──
        self._btn_log = QPushButton("Show log ▾"); self._btn_log.setFlat(True)
        self._btn_log.setStyleSheet("text-align:left; color:#8fb7d1;")
        self._btn_log.clicked.connect(self._toggle_log)
        outer.addWidget(self._btn_log)
        self._log = QPlainTextEdit(); self._log.setReadOnly(True)
        self._log.setMaximumBlockCount(5000); self._log.setVisible(False)
        self._log.setStyleSheet("font-family: Consolas, monospace; font-size: 11px; "
                                "background:#111; color:#bbb;")
        self._log.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        outer.addWidget(self._log, stretch=1)

        # ── Buttons ──
        btn_row = QHBoxLayout()
        self._btn_back = QPushButton("← Back"); self._btn_back.clicked.connect(self._on_back)
        btn_row.addWidget(self._btn_back); btn_row.addStretch()
        self._btn_cancel = QPushButton("Cancel"); self._btn_cancel.setEnabled(False)
        self._btn_cancel.clicked.connect(self._on_cancel)
        btn_row.addWidget(self._btn_cancel)
        self._btn_start = QPushButton(self.START_TEXT)
        self._btn_start.setStyleSheet("background-color:#2a7a2a; color:white; font-weight:bold; "
                                      "padding:10px 20px; font-size:14px;")
        self._btn_start.clicked.connect(self._on_start)
        btn_row.addWidget(self._btn_start)
        outer.addLayout(btn_row)

    # ── subclass hooks ───────────────────────────────────────────────────────
    def _model_options(self, form: QFormLayout):
        raise NotImplementedError

    def _params(self) -> dict | None:
        raise NotImplementedError

    def _make_worker(self, params: dict):
        raise NotImplementedError

    # ── small builders subclasses use ────────────────────────────────────────
    def _browse_row(self, ed: QLineEdit, cb) -> QWidget:
        w = QWidget(); h = QHBoxLayout(w); h.setContentsMargins(0, 0, 0, 0)
        h.addWidget(ed)
        b = QPushButton("Browse…"); b.setFixedWidth(80); b.clicked.connect(cb)
        h.addWidget(b)
        return w

    def _save_path_row(self, form: QFormLayout, label: str, default: Path,
                       filt: str, ext: str) -> QLineEdit:
        ed = QLineEdit(str(default))
        ed.setPlaceholderText(f"Where to save the trained model ({ext})")

        def pick():
            f, _ = QFileDialog.getSaveFileName(self, "Save trained model as", filter=filt)
            if f:
                ed.setText(f if f.endswith(ext) else f + ext)

        form.addRow(label, self._browse_row(ed, pick))
        return ed

    def _base_weights_row(self, form: QFormLayout, fresh_label: str, fresh_value: str,
                          bundled_label: str, bundled_resolver) -> None:
        """Base-weights picker: fresh / fine-tune the bundled model / browse.

        Sets ``self._resolve_base()`` up for ``_params`` to call.
        """
        from PyQt5.QtWidgets import QComboBox

        row = QWidget(); h = QHBoxLayout(row); h.setContentsMargins(0, 0, 0, 0)
        cmb = QComboBox()
        cmb.addItem(fresh_label, "fresh")
        cmb.addItem(bundled_label, "bundled")
        cmb.addItem("Browse for base weights…", "browse")
        h.addWidget(cmb, stretch=1)
        ed = QLineEdit(); ed.setPlaceholderText("Base .pt (fine-tune source)")
        ed.setVisible(False)
        h.addWidget(ed, stretch=1)
        btn = QPushButton("Browse…"); btn.setFixedWidth(80); btn.setVisible(False)
        h.addWidget(btn)

        def pick():
            f, _ = QFileDialog.getOpenFileName(self, "Select base weights",
                                               filter="PyTorch weights (*.pt)")
            if f:
                ed.setText(f)

        def on_change():
            browse = cmb.currentData() == "browse"
            ed.setVisible(browse); btn.setVisible(browse)

        btn.clicked.connect(pick)
        cmb.currentIndexChanged.connect(on_change)
        form.addRow("Base weights:", row)

        def resolve() -> str:
            kind = cmb.currentData()
            if kind == "fresh":
                return fresh_value          # auto-downloaded by ultralytics
            if kind == "bundled":
                return str(bundled_resolver())
            return ed.text().strip()

        self._resolve_base = resolve
        self._base_needs_file = lambda: cmb.currentData() == "browse"

    def _dataset_paths(self) -> list[str]:
        return self._datasets.paths()

    # ── env status ───────────────────────────────────────────────────────────
    def _refresh_env_status(self):
        import shutil as _sh
        parts = []
        if _sh.which("uv"):
            parts.append("<span style='color:#8fd18f'>✔ uv found</span>")
        else:
            parts.append("<span style='color:#e04040'>✘ uv not found — training requires "
                         "it, will refuse to run</span>")
        try:
            from annotation_tool.generate import hardware
            if hardware.has_nvidia_gpu():
                parts.append("<span style='color:#8fd18f'>✔ NVIDIA GPU detected</span>")
            else:
                parts.append("<span style='color:#e04040'>✘ no NVIDIA GPU — training "
                             "requires GPU, will refuse to run</span>")
        except Exception:
            pass
        self._env_label.setText(" &nbsp; | &nbsp; ".join(parts))

    # ── run control ──────────────────────────────────────────────────────────
    def _refresh_start_enabled(self):
        running = self._worker is not None
        ok = self._datasets.has_valid()
        self._btn_start.setEnabled(ok and not running)
        self._btn_start.setToolTip("" if ok else "Add at least one dataset folder first.")

    def _set_running(self, running: bool):
        self._btn_cancel.setEnabled(running)
        self._btn_back.setEnabled(not running)
        self._refresh_start_enabled()

    def _toggle_log(self):
        vis = not self._log.isVisible()
        self._log.setVisible(vis)
        self._btn_log.setText("Hide log ▴" if vis else "Show log ▾")

    def _on_start(self):
        from annotation_tool.generate import hardware
        if not hardware.gpu_available_for_training():
            QMessageBox.critical(
                self, "GPU required",
                "Training requires an NVIDIA GPU and 'uv' on PATH (to run the "
                "isolated CUDA-torch subprocess).\n\n"
                "No usable GPU was found on this machine — cannot proceed.")
            return
        if not self._datasets.has_valid():
            QMessageBox.warning(self, "Train", "Add at least one dataset folder.")
            return
        params = self._params()
        if params is None:
            return
        params["sources"] = self._dataset_paths()

        self._log.clear(); self._bar.setValue(0); self._reset_steps()
        self._worker = self._make_worker(params)
        if hasattr(self._worker, "stage_changed"):
            self._worker.stage_changed.connect(self._on_stage)
        self._worker.progress.connect(self._on_progress)
        self._worker.log.connect(self._append_log)
        self._worker.finished_ok.connect(self._on_finished)
        self._worker.failed.connect(self._on_failed)
        self._worker.cancelled.connect(self._on_cancelled)
        self._set_running(True)
        self._detail.setText("Starting…")
        self._worker.start()

    def _on_cancel(self):
        if self._worker:
            self._detail.setText("Cancelling…")
            self._btn_cancel.setEnabled(False)
            self._worker.cancel()

    def _on_back(self):
        if self._worker and self._worker.isRunning():
            return
        self.back_to_setup.emit()

    # ── worker callbacks ─────────────────────────────────────────────────────
    def _reset_steps(self):
        for lbl in self._steps:
            lbl.setStyleSheet(_STEP_IDLE)

    def _on_stage(self, idx: int, total: int, name: str):
        for i, lbl in enumerate(self._steps):
            if i < idx - 1:
                lbl.setStyleSheet(_STEP_DONE)
            elif i == idx - 1:
                lbl.setStyleSheet(_STEP_ACTIVE)
            else:
                lbl.setStyleSheet(_STEP_IDLE)

    def _on_progress(self, pct: int, detail: str, eta: float):
        self._bar.setValue(pct)
        self._detail.setText(detail)
        self._eta.setText(fmt_eta(eta if eta >= 0 else None))

    def _append_log(self, line: str):
        self._log.appendPlainText(line)

    def _success_message(self, result: dict) -> str:
        return f"Weights saved to:\n{result.get('saved_model', '?')}"

    def _on_finished(self, result: dict):
        for lbl in self._steps:
            lbl.setStyleSheet(_STEP_DONE)
        self._bar.setValue(100); self._eta.setText("")
        self._detail.setText(f"Done — model saved to {result.get('saved_model', '?')}")
        self._worker = None
        self._set_running(False)
        QMessageBox.information(self, "Training complete", self._success_message(result))
        self.training_complete.emit(result)

    def _on_failed(self, msg: str):
        self._worker = None
        self._set_running(False)
        self._detail.setText("Failed."); self._eta.setText("")
        if not self._log.isVisible():
            self._toggle_log()
        QMessageBox.critical(self, "Training failed", msg)

    def _on_cancelled(self):
        self._worker = None
        self._set_running(False)
        self._reset_steps(); self._bar.setValue(0)
        self._detail.setText("Cancelled."); self._eta.setText("")

    # ── external ─────────────────────────────────────────────────────────────
    def prefill(self, dataset_dir=None):
        """Seed the list with the current project's export, if it exists."""
        if dataset_dir and Path(dataset_dir).is_dir():
            self._datasets.add_paths([str(dataset_dir)])

    def stop_worker(self):
        self._datasets.stop()
        if self._worker and self._worker.isRunning():
            self._worker.cancel()
            self._worker.wait(3000)
