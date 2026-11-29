"""The four scipy.ndimage calls the hotspot features need, in numpy.

hotspot_features.py used ``ndimage.label``, ``center_of_mass``,
``binary_erosion`` and ``binary_dilation`` on crops that are a few thousand
pixels each. scipy is ~90MB of the shipped bundle for that, and every one of
these is a handful of lines against a boolean array.

Connectivity matches scipy's defaults exactly - a 4-connected cross, both for
labelling and as the structuring element - so results are identical to the
previous implementation. tests/test_morphology.py pins that against scipy
itself where scipy is installed.

# ponytail: union-find label pass is O(pixels), fine for the ~50x50 crops this
# sees; a full-frame caller would want scipy back.
"""

from __future__ import annotations

import numpy as np

BACKGROUND = 0


def label(mask: np.ndarray) -> tuple[np.ndarray, int]:
    """4-connected connected components. Returns (labels, count).

    Labels are 1..count, with 0 for background - scipy.ndimage.label's
    convention, so callers index sizes with range(1, count + 1).
    """
    mask = np.asarray(mask, dtype=bool)
    h, w = mask.shape
    labels = np.zeros((h, w), dtype=np.int32)

    # Union-find over provisional labels: scan once assigning the smallest
    # neighbour label seen so far, recording equivalences, then flatten.
    parent: list[int] = [0]

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)

    for y in range(h):
        for x in range(w):
            if not mask[y, x]:
                continue
            up = labels[y - 1, x] if y > 0 else BACKGROUND
            left = labels[y, x - 1] if x > 0 else BACKGROUND
            if up and left:
                labels[y, x] = min(up, left)
                union(int(up), int(left))
            elif up or left:
                labels[y, x] = up or left
            else:
                parent.append(len(parent))
                labels[y, x] = len(parent) - 1

    # Flatten equivalences, then renumber to 1..n so there are no gaps.
    roots = np.array([find(i) for i in range(len(parent))], dtype=np.int32)
    flat = roots[labels]
    used = np.unique(flat[flat > 0])
    remap = np.zeros(int(flat.max()) + 1 if flat.size and flat.max() else 1,
                     dtype=np.int32)
    for new, old in enumerate(used, start=1):
        remap[old] = new
    return remap[flat], len(used)


def component_sizes(labels: np.ndarray, count: int) -> np.ndarray:
    """Pixel count per label 1..count, as float (matches ndimage.sum's dtype)."""
    if count == 0:
        return np.zeros(0, dtype=float)
    return np.bincount(labels.ravel(), minlength=count + 1)[1:].astype(float)


def centers_of_mass(labels: np.ndarray, count: int) -> list[tuple[float, float]]:
    """(row, col) centroid per label 1..count - ndimage.center_of_mass order."""
    if count == 0:
        return []
    ys, xs = np.nonzero(labels)
    ids = labels[ys, xs]
    counts = np.bincount(ids, minlength=count + 1)[1:].astype(float)
    sum_y = np.bincount(ids, weights=ys, minlength=count + 1)[1:]
    sum_x = np.bincount(ids, weights=xs, minlength=count + 1)[1:]
    safe = np.where(counts == 0, 1.0, counts)
    return list(zip(sum_y / safe, sum_x / safe))


def _shift_or(mask: np.ndarray) -> np.ndarray:
    """One dilation step with a 4-connected cross."""
    out = mask.copy()
    out[1:, :] |= mask[:-1, :]
    out[:-1, :] |= mask[1:, :]
    out[:, 1:] |= mask[:, :-1]
    out[:, :-1] |= mask[:, 1:]
    return out


def binary_dilation(mask: np.ndarray, iterations: int = 1) -> np.ndarray:
    out = np.asarray(mask, dtype=bool)
    for _ in range(iterations):
        out = _shift_or(out)
    return out


def binary_erosion(mask: np.ndarray, iterations: int = 1) -> np.ndarray:
    """Erosion as the dual of dilation on the complement.

    scipy treats everything past the array edge as background, so a border
    pixel erodes away; complementing with padding would keep it. Dilating the
    complement of a border-padded array reproduces scipy's behaviour.
    """
    out = np.asarray(mask, dtype=bool)
    for _ in range(iterations):
        padded = np.pad(out, 1, mode="constant", constant_values=False)
        out = ~_shift_or(~padded)[1:-1, 1:-1]
    return out
