"""Hotspot pattern-classifier training screen (non-YOLO).

Takes one or more ``training_dataset/`` folders and reduces every labelled
module to numeric hotspot features (ΔT, temperature stats, hot-region shape and
position) instead of pixels, then trains a small MLP in an isolated GPU
subprocess. A second, independent diagnostic signal alongside the image
classifier — press O in the annotation screen to scan with it.

Reads each image's raw absolute-temperature frame, so the drone model below has
to match the imagery the datasets were exported from.
"""

from __future__ import annotations

from PyQt5.QtWidgets import (
    QButtonGroup, QCheckBox, QDoubleSpinBox, QFormLayout, QHBoxLayout, QLabel,
    QMessageBox, QRadioButton, QSpinBox, QWidget,
)

from annotation_tool.screens.train_base import DatasetTrainScreen, repo_root


class TrainHotspotScreen(DatasetTrainScreen):
    TITLE = "Train Hotspot Pattern Classifier (non-YOLO)"
    SUBTITLE = ("Turns each labelled module into hotspot features and trains a "
                "small MLP on them (GPU).")
    DATASET_TITLE = "Training datasets (training_dataset/ exports)"

    def _model_options(self, form: QFormLayout):
        dt = QWidget(); dl = QHBoxLayout(dt); dl.setContentsMargins(0, 0, 0, 0)
        self._drone_group = QButtonGroup(self)
        self._rb_m3t = QRadioButton("M3T (640×512)")
        self._rb_m4t = QRadioButton("M4T (1280×1024)")
        self._rb_m3t.setChecked(True)
        self._drone_group.addButton(self._rb_m3t)
        self._drone_group.addButton(self._rb_m4t)
        dl.addWidget(self._rb_m3t); dl.addWidget(self._rb_m4t)
        dl.addStretch()
        dt.setToolTip("Which drone shot the images in these datasets — decides "
                      "how the raw thermal frame is decoded.")
        form.addRow("Drone model:", dt)

        # train_hotspot.py writes both: the .pt checkpoint and the .npz the app
        # actually loads (ai/hotspot_classifier.py runs the network in numpy).
        # The path here names the checkpoint; the .npz sits beside it.
        self._ed_out_model = self._save_path_row(
            form, "Save trained model:", repo_root() / "hotspot_model.pt",
            "PyTorch weights (*.pt)", ".pt")

        hp1 = QWidget(); hl1 = QHBoxLayout(hp1); hl1.setContentsMargins(0, 0, 0, 0)
        hl1.addWidget(QLabel("Epochs:"))
        self._sp_epochs = QSpinBox(); self._sp_epochs.setRange(1, 5000); self._sp_epochs.setValue(200)
        hl1.addWidget(self._sp_epochs)
        hl1.addSpacing(12)
        hl1.addWidget(QLabel("Hidden width:"))
        self._sp_hidden = QSpinBox(); self._sp_hidden.setRange(4, 512); self._sp_hidden.setValue(64)
        hl1.addWidget(self._sp_hidden)
        hl1.addSpacing(12)
        hl1.addWidget(QLabel("Batch:"))
        self._sp_batch = QSpinBox(); self._sp_batch.setRange(1, 4096); self._sp_batch.setValue(64)
        hl1.addWidget(self._sp_batch)
        hl1.addStretch()
        form.addRow("Hyperparameters:", hp1)

        hp2 = QWidget(); hl2 = QHBoxLayout(hp2); hl2.setContentsMargins(0, 0, 0, 0)
        hl2.addWidget(QLabel("Learning rate:"))
        self._sp_lr = QDoubleSpinBox(); self._sp_lr.setDecimals(5)
        self._sp_lr.setRange(0.00001, 1.0); self._sp_lr.setSingleStep(0.0001)
        self._sp_lr.setValue(0.001)
        hl2.addWidget(self._sp_lr)
        hl2.addSpacing(12)
        hl2.addWidget(QLabel("Val split:"))
        self._sp_val = QDoubleSpinBox(); self._sp_val.setRange(0.0, 0.5)
        self._sp_val.setSingleStep(0.05); self._sp_val.setValue(0.2)
        hl2.addWidget(self._sp_val)
        hl2.addSpacing(12)
        self._cb_unreviewed = QCheckBox("Include unreviewed AI labels")
        self._cb_unreviewed.setToolTip(
            "Off by default: label lines tagged in provenance.json as raw, "
            "never-human-reviewed AI predictions are skipped — training on the "
            "model's own guesses is circular.")
        hl2.addWidget(self._cb_unreviewed)
        hl2.addStretch()
        form.addRow("", hp2)

    def _params(self) -> dict | None:
        out_model = self._ed_out_model.text().strip()
        if not out_model:
            QMessageBox.warning(self, "Train", "Choose where to save the trained model.")
            return None
        return {
            "output_model": out_model,
            "drone_model": "M4T" if self._rb_m4t.isChecked() else "M3T",
            "hidden": self._sp_hidden.value(),
            "epochs": self._sp_epochs.value(),
            "lr": self._sp_lr.value(),
            "batch": self._sp_batch.value(),
            "val_split": self._sp_val.value(),
            "include_unreviewed_ai": self._cb_unreviewed.isChecked(),
        }

    def _make_worker(self, params: dict):
        from annotation_tool.workers.train_hotspot_worker import TrainHotspotWorker
        return TrainHotspotWorker(params, self)

    def _success_message(self, result: dict) -> str:
        return (f"Trained on {result.get('n_samples', '?')} samples.\n\n"
                f"Model saved to:\n{result.get('saved_model', '?')}")
