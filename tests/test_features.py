"""Candidate features: length, and independence of the sun's azimuth and the image gain."""

from __future__ import annotations

import numpy as np
import pytest

from marscrater.detect import Detection
from marscrater.features import candidate_features, feature_names
from marscrater.render import Sun
from marscrater.synth import make_scene


def _features(azimuth: float, gain: float = 1.0) -> np.ndarray:
    sun = Sun(55.0, azimuth)
    scene = make_scene(
        shape=(256, 256),
        sun=sun,
        diameters_m=np.array([60.0]),
        kappa_t_over_d2=np.array([0.004]),
        terrain_relief_m=0.0,
        albedo_rms=0.0,
        noise_rms=0.0,
        seed=0,
        edge_margin=2.6,
    )
    c = scene.craters[0]
    det = Detection(c.row, c.col, c.diameter_m, 0.9, 0.004, 20.0)
    return candidate_features(scene.image * gain + 3.0, 1.0, sun, det)


def test_feature_vector_length() -> None:
    assert _features(270.0).shape == (len(feature_names()),)


def test_features_do_not_depend_on_sun_azimuth_or_gain() -> None:
    a = _features(270.0)
    b = _features(0.0, gain=2.5)
    names = feature_names()
    polar = [i for i, n in enumerate(names) if n.startswith("ring") or "contrast" in n]
    assert b[polar] == pytest.approx(a[polar], abs=0.15)
    ncc = [i for i, n in enumerate(names) if n.startswith("ncc")]
    assert b[ncc] == pytest.approx(a[ncc], abs=0.02)


# ---- standardized patch (the rock classifier's preprocessing; scripts/preprocess_check.py) ----


def test_patch_equals_box_mean_then_bilinear_sampling() -> None:
    """Against scipy: the image averaged over a cell-sized box, sampled at the cell centres,
    then standardized as (x - mean) / (1 + std). Away from the edges both agree exactly."""
    from scipy import ndimage

    from marscrater.detect import Detection
    from marscrater.features import PATCH_CELLS, patch_features

    rng = np.random.default_rng(3)
    img = ndimage.gaussian_filter(rng.normal(size=(300, 300)), 2) * 50 + 100
    det = Detection(150.3, 140.7, 120.0, 0.5, 5.0)
    px, w = 2.0, 4.0
    side = w * det.diameter_m / px
    k = int(side / PATCH_CELLS)
    k = k + 1 if k % 2 == 0 else k
    sm = ndimage.uniform_filter(img, size=k, mode="nearest")
    t = np.linspace(-0.5, 0.5, PATCH_CELLS) * side * (1 - 1 / PATCH_CELLS)
    yy, xx = np.meshgrid(t, t, indexing="ij")
    ref = ndimage.map_coordinates(sm, [det.row + yy, det.col + xx], order=1)
    ref = (ref - ref.mean()) / (1 + ref.std())
    got = patch_features(img, px, det, w)
    assert got.shape == (PATCH_CELLS * PATCH_CELLS,)
    np.testing.assert_allclose(got, ref.ravel(), atol=1e-10)


def test_patch_does_not_depend_on_the_pixel_scale() -> None:
    """The same crater rendered at two pixel scales gives nearly the same patch: the window is
    a number of crater diameters, not of pixels."""
    from marscrater.detect import Detection
    from marscrater.features import patch_features
    from marscrater.morphology import crater_dem
    from marscrater.render import Sun, hillshade

    sun = Sun(55.0, 90.0)
    a = hillshade(crater_dem(400, 1.0, 100.0), 1.0, sun)
    b = hillshade(crater_dem(200, 2.0, 100.0), 2.0, sun)
    pa = patch_features(a, 1.0, Detection(199.5, 199.5, 100.0, 1, 1), 4.0)
    pb = patch_features(b, 2.0, Detection(99.5, 99.5, 100.0, 1, 1), 4.0)
    assert np.corrcoef(pa, pb)[0, 1] > 0.98
