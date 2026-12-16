"""Registration helpers of scripts/ctx_coral.py: a known shift and the RDR map's own corners."""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("imagecodecs")
spec = importlib.util.spec_from_file_location(
    "ctx_coral", Path(__file__).parents[1] / "scripts" / "ctx_coral.py"
)
cc = importlib.util.module_from_spec(spec)
sys.modules["ctx_coral"] = cc
spec.loader.exec_module(cc)

LABEL = """
    MAP_PROJECTION_TYPE          = "EQUIRECTANGULAR"
    A_AXIS_RADIUS                = 3387.887658234 <KM>
    CENTER_LATITUDE              = 40.000 <DEG>
    CENTER_LONGITUDE             = 180.000 <DEG>
    MAP_SCALE                    = 0.25 <METERS/PIXEL>
    MAXIMUM_LATITUDE             = 40.177255281819 <DEG>
    MINIMUM_LATITUDE             = 39.915463970632 <DEG>
    LINE_PROJECTION_OFFSET       = 9502692.5 <PIXEL>
    SAMPLE_PROJECTION_OFFSET     = 29815854.5 <PIXEL>
    EASTERNMOST_LONGITUDE        = 15.607949693648 <DEG>
    WESTERNMOST_LONGITUDE        = 15.438997163016 <DEG>
    LINES                        = 61919
    LINE_SAMPLES                 = 30612
"""  # ESP_016287_2205_RED.LBL


def test_rdr_map_matches_the_labels_extent_and_inverts() -> None:
    m = cc.RdrMap(LABEL)
    # The label's extremes are the first and last pixel centres, to a pixel (1e-5 deg ~ 0.6 m).
    lat_top, lon_w = m.latlon(0, 0)
    lat_bot, lon_e = m.latlon(61919 - 1, 30612 - 1)
    assert lat_top == pytest.approx(40.177255281819, abs=1e-5)
    assert lat_bot == pytest.approx(39.915463970632, abs=1e-5)
    assert lon_w == pytest.approx(15.438997163016, abs=1e-5)
    assert lon_e == pytest.approx(15.607949693648, abs=1e-5)
    b = cc.RdrMap(LABEL, factor=15.0)
    r, c = b.pixel(*b.latlon(123.4, 456.7))
    assert (r, c) == pytest.approx((123.4, 456.7))


@pytest.mark.parametrize("dy, dx", [(0, 0), (7, -12), (-20, 15)])
def test_masked_ncc_finds_a_known_shift(dy: int, dx: int) -> None:
    rng = np.random.default_rng(3)
    world = rng.normal(size=(260, 260))
    fixed = world[30:230, 30:230]
    moving = world[30 + dy : 230 + dy, 30 + dx : 230 + dx].copy()
    fmask = np.ones_like(fixed, bool)
    mmask = np.zeros_like(fixed, bool)
    mmask[40:160, 30:170] = True  # the browse covers part of the window only
    moving[~mmask] = 0
    ncc = cc.masked_ncc(fixed, fmask, moving, mmask, 25)
    i, j = np.unravel_index(np.argmax(ncc), ncc.shape)
    assert (i - 25, j - 25) == (dy, dx)
    assert ncc.max() == pytest.approx(1.0, abs=1e-6)
