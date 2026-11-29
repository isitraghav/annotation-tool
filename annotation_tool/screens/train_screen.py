"""Anomaly-classifier training screen.

Takes one or more ``training_dataset/`` folders and trains — or fine-tunes —
the per-module anomaly classifier: ``train.py`` crops every labelled module out
of the exported images, builds a YOLO-cls dataset and trains it in an isolated
GPU subprocess. Live progress, an ETA and a scrolling log.

Everything about the UI other than the model options lives in
``screens/train_base.DatasetTrainScreen``.
"""

from __future__ import annotations

from PyQt5.QtWidgets import (
    QDoubleSpinBox, QFormLayout, QHBoxLayout, QLabel, QMessageBox, QSpinBox,
    QWidget,
)

from annotation_tool.generate.weights import default_classifier_checkpoint
from annotation_tool.screens.train_base import DatasetTrainScreen, repo_root


class TrainScreen(DatasetTrainScreen):
    TITLE = "Train / Fine-tune Anomaly Classifier"
    SUBTITLE = ("Crops every labelled module out of the dataset folders below "
                "and trains a YOLO image classifier on them (GPU).")
    DATASET_TITLE = "Training datasets (training_dataset/ exports)"
    STAGES = ["1 · Build crops", "2 · Train model"]

    def _model_options(self, form: QFormLayout):
        # The .pt, not the .onnx the app loads: ultralytics fine-tunes from a
        # torch checkpoint, and ONNX is an inference format. train.py exports
        # the ONNX inside the training subprocess.
        self._base_weights_row(
            form, "Fresh — yolo11n-cls.pt", "yolo11n-cls.pt",
            "Fine-tune bundled classifier (anomaly_clf.pt)",
            default_classifier_checkpoint)

        self._ed_out_model = self._save_path_row(
            form, "Save trained model:",
            repo_root() / "annotation_tool" / "models" / "anomaly_clf_ft.onnx",
            "ONNX model (*.onnx)", ".onnx")

        hp = QWidget(); hl = QHBoxLayout(hp); hl.setContentsMargins(0, 0, 0, 0)
        hl.addWidget(QLabel("Epochs:"))
        self._sp_epochs = QSpinBox(); self._sp_epochs.setRange(1, 1000); self._sp_epochs.setValue(60)
        hl.addWidget(self._sp_epochs)
        hl.addSpacing(12)
        hl.addWidget(QLabel("Image size:"))
        self._sp_imgsz = QSpinBox(); self._sp_imgsz.setRange(32, 640)
        self._sp_imgsz.setSingleStep(16); self._sp_imgsz.setValue(64)
        hl.addWidget(self._sp_imgsz)
        hl.addSpacing(12)
        hl.addWidget(QLabel("Batch:"))
        self._sp_batch = QSpinBox(); self._sp_batch.setRange(-1, 512); self._sp_batch.setValue(64)
        self._sp_batch.setToolTip("-1 = auto")
        hl.addWidget(self._sp_batch)
        hl.addSpacing(12)
        hl.addWidget(QLabel("Val split:"))
        self._sp_val = QDoubleSpinBox(); self._sp_val.setRange(0.0, 0.5)
        self._sp_val.setSingleStep(0.05); self._sp_val.setValue(0.2)
        hl.addWidget(self._sp_val)
        hl.addStretch()
        form.addRow("Hyperparameters:", hp)

    def _params(self) -> dict | None:
        from pathlib import Path

        base = self._resolve_base()
        if self._base_needs_file() and (not base or not Path(base).is_file()):
            QMessageBox.warning(self, "Train", "Base weights (.pt) not found.")
            return None
        out_model = self._ed_out_model.text().strip()
        if not out_model:
            QMessageBox.warning(self, "Train", "Choose where to save the trained model.")
            return None
        return {
            "base_model": base,
            "output_model": out_model,
            "epochs": self._sp_epochs.value(),
            "imgsz": self._sp_imgsz.value(),
            "batch": self._sp_batch.value(),
            "val_split": self._sp_val.value(),
            "name": "thermal_anomaly_clf",
        }

    def _make_worker(self, params: dict):
        from annotation_tool.workers.train_worker import TrainWorker
        return TrainWorker(params, self)

    def _success_message(self, result: dict) -> str:
        return (f"Trained on {result.get('n_crops', '?')} crops.\n\n"
                f"Weights saved to:\n{result.get('saved_model', '?')}")
