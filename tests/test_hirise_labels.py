"""Helpers of scripts/hirise_labels.py against direct counts and sklearn-free references."""

import importlib.util
import sys
from pathlib import Path

import numpy as np

spec = importlib.util.spec_from_file_location(
    "hirise_labels", Path(__file__).parents[1] / "scripts" / "hirise_labels.py"
)
hl = importlib.util.module_from_spec(spec)
sys.modules["hirise_labels"] = hl
spec.loader.exec_module(hl)


def test_auc_counts_pairs() -> None:
    # Brute force over all crater/non-crater pairs.
    rng = np.random.default_rng(1)
    p = rng.integers(0, 5, 40).astype(float)
    y = rng.integers(0, 2, 40)
    pairs = [(a > b) + 0.5 * (a == b) for a in p[y == 1] for b in p[y == 0]]
    assert np.isclose(hl._auc(p, y), np.mean(pairs))
    assert hl._auc(np.array([3.0, 2, 1]), np.array([1, 0, 0])) == 1.0


def test_dedupe_keeps_one_per_crater() -> None:
    row = np.array([100.0, 101, 100, 300])
    col = np.array([100.0, 100, 100, 300])
    diam = np.array([50.0, 55, 150, 50])
    key = np.array([0.2, 0.9, 0.5, 0.1])
    kept = hl.dedupe(row, col, diam, key)
    # 0 and 1 are one crater (1 wins); 2 is three times larger; 3 is elsewhere.
    assert kept.tolist() == [1, 2, 3]


def test_human_labels_later_files_win(tmp_path: Path) -> None:
    a, b = tmp_path / "a.csv", tmp_path / "b.csv"
    a.write_text("id,label\nESP_016287_2205:1,0\nESP_016287_2205:2,1\n")
    b.write_text("id,label\nESP_016287_2205:1,1\n")
    assert hl.human_labels([a, b]) == {"ESP_016287_2205:1": 1, "ESP_016287_2205:2": 1}
