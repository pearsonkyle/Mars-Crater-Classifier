"""Rules that turn the open landmark sets (tiles with one class each) into crater candidates."""

import importlib.util
import sys
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "open_sets", Path(__file__).parents[1] / "scripts" / "open_sets.py"
)
os_ = importlib.util.module_from_spec(spec)
sys.modules["open_sets"] = os_
spec.loader.exec_module(os_)

from marscrater.detect import Detection  # noqa: E402


def test_crater_tile_gives_its_central_large_detection() -> None:
    # 200 px tile: the crater class means a crater at least a fifth of the width (40 px).
    dets = [
        Detection(100, 100, 60, 0.5, 9),  # central, large: the crater
        Detection(100, 104, 64, 0.4, 9),  # same place, lower score
        Detection(20, 20, 80, 0.9, 9),  # large but off centre: unknown
        Detection(100, 100, 20, 0.95, 9),  # too small for the class: unknown
    ]
    assert os_.tile_candidates(dets, 200, crater_tile=True) == [(0, 1)]


def test_other_tile_gives_every_large_detection_as_not_a_crater() -> None:
    dets = [Detection(100, 100, 60, 0.5, 9), Detection(30, 30, 20, 0.9, 9)]
    assert os_.tile_candidates(dets, 200, crater_tile=False) == [(0, 0)]
    assert os_.tile_candidates([], 200, crater_tile=True) == []


def test_only_original_tiles_are_used() -> None:
    assert os_.is_original("ESP_013049_0950_RED-0067.jpg")
    for aug in ("-fv", "-fh", "-r90", "-r180", "-r270", "-brt"):
        assert not os_.is_original(f"ESP_013049_0950_RED-0067{aug}.jpg")
