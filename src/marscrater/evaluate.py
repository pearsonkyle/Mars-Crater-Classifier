"""Matching detections to reference craters, and precision / recall by confidence.

A detection matches a reference crater when its centre lies within ``max_offset`` reference radii
and its diameter is within a factor ``max_ratio``; matching is one-to-one, best score first.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class Circles:
    """Crater circles in pixel coordinates (row, col) with diameters in metres."""

    row: FloatArray
    col: FloatArray
    diameter_m: FloatArray
    score: FloatArray | None = None

    def __len__(self) -> int:
        return int(np.asarray(self.row).size)


def match(
    det: Circles,
    ref: Circles,
    pixel_m: float,
    max_offset: float = 0.5,
    max_ratio: float = 1.5,
    one_to_one: bool = True,
) -> NDArray[np.int64]:
    """For each detection the index of its matched reference crater, or -1.

    With ``one_to_one=False`` every detection gets its closest compatible crater, shared or not
    (labels for training on overlapping candidates).
    """
    out = np.full(len(det), -1, dtype=np.int64)
    if len(det) == 0 or len(ref) == 0:
        return out
    order = np.argsort(-det.score) if det.score is not None else np.arange(len(det))
    taken = np.zeros(len(ref), dtype=bool)
    r_rad = np.asarray(ref.diameter_m) / 2 / pixel_m
    for i in order:
        dist = np.hypot(ref.row - det.row[i], ref.col - det.col[i])
        ratio = np.abs(np.log(det.diameter_m[i] / ref.diameter_m))
        ok = (~taken) & (dist < max_offset * r_rad) & (ratio < np.log(max_ratio))
        if ok.any():
            cand = np.flatnonzero(ok)
            j = cand[np.argmin(dist[cand] / r_rad[cand] + ratio[cand])]
            out[i] = j
            taken[j] = one_to_one
    return out


@dataclass(frozen=True)
class PRCurve:
    threshold: FloatArray
    precision: FloatArray
    recall: FloatArray
    n_ref: int

    def at(self, threshold: float) -> tuple[float, float]:
        """Precision and recall of detections scoring at least ``threshold``."""
        i = int(np.searchsorted(self.threshold, threshold))
        i = min(i, self.threshold.size - 1)
        return float(self.precision[i]), float(self.recall[i])

    def f1_best(self) -> tuple[float, float]:
        """Threshold and F1 at the best F1."""
        f1 = 2 * self.precision * self.recall / np.maximum(self.precision + self.recall, 1e-12)
        i = int(np.argmax(f1))
        return float(self.threshold[i]), float(f1[i])


def pr_curve(scores: FloatArray, matched: NDArray[np.bool_], n_ref: int) -> PRCurve:
    """Precision and recall when keeping detections with score >= each threshold (ascending)."""
    order = np.argsort(scores)
    s, m = np.asarray(scores)[order], np.asarray(matched)[order]
    tp_above = np.cumsum(m[::-1])[::-1]
    n_above = np.arange(s.size, 0, -1)
    return PRCurve(s, tp_above / n_above, tp_above / max(n_ref, 1), n_ref)
