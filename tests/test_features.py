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
