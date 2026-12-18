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


def test_recentre_finds_a_crater_off_the_guess() -> None:
    """The browse is registered to CTX to tens of metres: the second look searches near the
    guess and must land on the crater (synthetic scene, crater position known)."""
    from marscrater.render import Sun
    from marscrater.synth import make_scene

    sc = make_scene((400, 400), 4.0, Sun(50.0, 250.0), np.array([80.0]), np.array([0.0]), seed=3)
    true = sc.craters[0]
    from marscrater.detect import TEMPLATE_DEGRADATION, Detection
    from marscrater.features import candidate_features

    n_t = len(TEMPLATE_DEGRADATION)
    at_truth = candidate_features(sc.image, 4.0, sc.sun, Detection(true.row, true.col, 80.0, 0, 0))
    for dr, dc in ((4.0, -3.0), (-5.0, 0.0), (0.0, 0.0)):  # pixels (16 to 20 m) off
        f, r, c = cc.recentre(sc.image, sc.pixel_m, sc.sun, true.row + dr, true.col + dc, 80.0)
        # The features tolerate a pixel of the detection scale (2 px here), so the search must
        # end within a fifth of the crater and correlate as well as at the true centre.
        assert np.hypot(r - true.row, c - true.col) * 4.0 <= 16.0
        assert np.nanmax(f[:n_t]) >= np.nanmax(at_truth[:n_t]) - 0.02
    off = candidate_features(
        sc.image, 4.0, sc.sun, Detection(true.row + 4, true.col - 3, 80.0, 0, 0)
    )
    assert np.nanmax(off[:n_t]) < np.nanmax(at_truth[:n_t]) - 0.03  # without the search
    # Search radius: max(20 m, 0.2 D); nothing is looked for outside it.
    assert cc.search_radius_m(80.0) == 20.0 and cc.search_radius_m(300.0) == 60.0


def test_upper_rate_is_the_clopper_pearson_bound() -> None:
    """One-sided 95% upper bound on a share from k of n (scipy's beta quantile as reference;
    k = 0 gives about 3/n, the rule of three)."""
    from scipy.stats import beta

    for k, n in ((0, 222), (2, 282), (10, 50)):
        assert cc.upper_rate(k, n) == pytest.approx(beta.ppf(0.95, k + 1, n - k), rel=1e-6)
    assert cc.upper_rate(0, 300) == pytest.approx(3 / 300, rel=0.01)
    with pytest.raises(ValueError):
        cc.upper_rate(3, 2)


def test_overlapping_images_merge_into_one_site() -> None:
    from ctx_coral import group_sites

    boxes = {
        "a": (41.39, 41.50, 48.70, 48.84),
        "b": (41.40, 41.51, 48.70, 48.78),  # same ground as a
        "c": (41.38, 41.51, 48.70, 48.84),  # same ground as a and b
        "d": (42.12, 42.22, 49.50, 49.64),  # elsewhere
        "e": (42.20, 42.57, 49.63, 49.80),  # touches d at a corner only
    }
    sites = group_sites(boxes, min_overlap=0.3)
    assert sorted(sorted(s) for s in sites) == [["a", "b", "c"], ["d"], ["e"]]


def test_a_crater_seen_in_two_images_counts_once() -> None:
    from ctx_coral import union_craters

    lat, lon = 41.45, 48.75
    k = 180 / np.pi / 3396190.0  # degrees per metre
    craters = [
        (lat, lon, 110.0),
        (lat + 4 * k, lon, 119.0),  # the same crater 4 m away in another image
        (lat + 500 * k, lon, 110.0),  # another crater 500 m north
    ]
    assert len(union_craters(craters)) == 2


def test_band_split_test_is_the_binomial_tail() -> None:
    from ctx_coral import split_p
    from scipy.stats import binomtest

    for k, n, share in ((3, 28, 32.7 / 101.7), (10, 20, 0.5), (0, 5, 0.3)):
        want = binomtest(k, n, share).pvalue
        assert abs(split_p(k, n, share) - want) < 1e-9
