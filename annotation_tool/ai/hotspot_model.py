"""Shared architecture for the hotspot/pattern anomaly classifier's tiny MLP.

The network is Linear -> ReLU -> Dropout -> Linear -> ReLU -> Linear, 15
features in and one logit per class out, ~5k parameters. train_hotspot.py
builds it in torch (it trains on GPU); inference does not, because dropout is
the identity at eval time and what remains is three matrix multiplies. Keeping
torch out of the inference path is what lets the app ship without a gigabyte
of PyTorch for a model this size - see ai/classifier.py for the same trade on
the image classifier.

The two implementations are pinned to each other by tests/test_hotspot_mlp.py.
"""

from __future__ import annotations

import numpy as np

# state_dict keys, in forward order. These are nn.Sequential indices, so they
# are part of the saved-model format: renaming a layer breaks every checkpoint.
LAYER_KEYS = ("0", "3", "5")


def build_mlp(n_features: int, n_classes: int, hidden: int = 64):
    """Torch model, for training only. Imports torch lazily."""
    import torch.nn as nn
    return nn.Sequential(
        nn.Linear(n_features, hidden), nn.ReLU(), nn.Dropout(0.2),
        nn.Linear(hidden, hidden), nn.ReLU(),
        nn.Linear(hidden, n_classes),
    )


def forward_numpy(weights: dict[str, np.ndarray], x: np.ndarray) -> np.ndarray:
    """Evaluate the same network on numpy. ``x`` is (N, n_features).

    ``weights`` holds the torch state_dict arrays: "<i>.weight" is (out, in),
    which is why each layer is ``x @ W.T + b``.
    """
    for i, key in enumerate(LAYER_KEYS):
        x = x @ weights[f"{key}.weight"].T + weights[f"{key}.bias"]
        if i < len(LAYER_KEYS) - 1:
            x = np.maximum(x, 0.0)  # ReLU; Dropout is the identity at eval
    return x


def softmax(logits: np.ndarray) -> np.ndarray:
    """Row-wise softmax, shifted by the row max so large logits cannot overflow."""
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=1, keepdims=True)
