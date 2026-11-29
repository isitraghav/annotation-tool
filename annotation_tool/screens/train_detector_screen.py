"""Module-detector (shapefile-generation model) training screen.

Takes one or more dataset folders and trains — or fine-tunes — the YOLO-OBB
module detector that ``generate.detect`` runs to write shapefiles. Every
polygon label in those folders becomes one oriented box of the single "module"
class (``ai/obb_dataset.py``), then YOLO-OBB trains on the merged dataset in an
isolated GPU subprocess.
"""

from __future__ import annotations

from pathlib import Path

from PyQt5.QtWidgets import (
    QDoubleSpinBox, QFormLayout, QHBoxLayout, QLabel, QMessageBox, QSpinBox,
    QWidget,
)

from annotation_tool.generate.weights import default_weights
from annotation_tool.screens.train_base import DatasetTrainScreen, repo_root


class TrainDetectorScreen(DatasetTrainScreen):
    TITLE = "Train / Fine-tune Module Detector"
    SUBTITLE = ("Merges the dataset folders below into one oriented-box dataset "
                "(every label becomes a 'module' box) and trains the detector "
                "that generates shapefiles (GPU).")
    DATASET_TITLE = "Training datasets (training_dataset/ or obb_dataset/ folders)"
    STAGES = ["1 · Merge datasets", "2 · Train model"]

    DEFAULT_OUT = "pv_ft.pt"
    RUN_NAME = "pv_detector"
    DEFAULT_IMGSZ = 1024

    def _model_options(self, form: QFormLayout):
        self._base_weights_row(
            form, "Fresh — yolo11n-obb.pt", "yolo11n-obb.pt",
            "Fine-tune bundled detector (pv_s1024.pt)", default_weights)

        self._ed_out_model = self._save_path_row(
            form, "Save trained model:",
            repo_root() / "annotation_tool" / "models" / self.DEFAULT_OUT,
            "PyTorch weights (*.pt)", ".pt")

        hp = QWidget(); hl = QHBoxLayout(hp); hl.setContentsMargins(0, 0, 0, 0)
        hl.addWidget(QLabel("Epochs:"))
        self._sp_epochs = QSpinBox(); self._sp_epochs.setRange(1, 2000); self._sp_epochs.setValue(100)
        hl.addWidget(self._sp_epochs)
        hl.addSpacing(12)
        hl.addWidget(QLabel("Image size:"))
        self._sp_imgsz = QSpinBox(); self._sp_imgsz.setRange(320, 2048)
        self._sp_imgsz.setSingleStep(32); self._sp_imgsz.setValue(self.DEFAULT_IMGSZ)
        hl.addWidget(self._sp_imgsz)
        hl.addSpacing(12)
        hl.addWidget(QLabel("Batch:"))
        self._sp_batch = QSpinBox(); self._sp_batch.setRange(-1, 128); self._sp_batch.setValue(16)
        self._sp_batch.setToolTip("-1 = auto")
        hl.addWidget(self._sp_batch)
        hl.addSpacing(12)
        hl.addWidget(QLabel("Val split:"))
        self._sp_val = QDoubleSpinBox(); self._sp_val.setRange(0.0, 0.5)
        self._sp_val.setSingleStep(0.05); self._sp_val.setValue(0.2)
        self._sp_val.setToolTip("Only used for folders that have no images/val "
                                "of their own.")
        hl.addWidget(self._sp_val)
        hl.addStretch()
        form.addRow("Hyperparameters:", hp)

    def _params(self) -> dict | None:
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
            "name": self.RUN_NAME,
        }

    def _make_worker(self, params: dict):
        from annotation_tool.workers.train_obb_worker import TrainObbWorker
        return TrainObbWorker(params, self)

    def _success_message(self, result: dict) -> str:
        return (f"Trained on {result.get('n_boxes', '?')} boxes across "
                f"{result.get('n_images', '?')} images.\n\n"
                f"Weights saved to:\n{result.get('saved_model', '?')}")
