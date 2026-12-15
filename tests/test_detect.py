"""Detector on synthetic scenes whose craters are known exactly."""

from __future__ import annotations

import numpy as np
import pytest

from marscrater.detect import (
    crater_template,
    detect_craters,
    estimate_sun_azimuth,
    ncc_map,
)
from marscrater.evaluate import Circles, match, pr_curve
from marscrater.render import Sun
from marscrater.synth import make_scene

DIAMETERS = np.array([30, 40, 50, 60, 80, 100, 130, 160, 200, 250.0])
DEGRADATION = np.tile([0.0, 0.004, 0.012, 0.03, 0.0], 2)


def _scene(seed: int, **kw: object):
    return make_scene(
        shape=(1024, 1024), diameters_m=DIAMETERS, kappa_t_over_d2=DEGRADATION, seed=seed, **kw
    )


def _truth(scene) -> Circles:
    return Circles(
        np.array([c.row for c in scene.craters]),
        np.array([c.col for c in scene.craters]),
        np.array([c.diameter_m for c in scene.craters]),
    )


def test_ncc_is_one_on_the_template_itself() -> None:
    t = crater_template(6.0, Sun(55, 270))
    img = np.zeros((64, 64))
    img[20 : 20 + t.shape[0], 30 : 30 + t.shape[1]] = t
    m = ncc_map(img, t)
    h = t.shape[0] // 2
    assert m[20 + h, 30 + h] == pytest.approx(1.0, abs=1e-9)
    assert m.max() == pytest.approx(1.0, abs=1e-9)


def test_isolated_craters_found_and_sized() -> None:
    """No terrain texture: every crater of 40 m and up is found and sized.

    Sizing is quantised (1/16-octave refinement) and trades off against degradation (a diffused
    crater looks like a slightly smaller fresh one): v0.1 measures a median error of 3 % and a
    worst case of 22 %.
    """
    scene = _scene(5, terrain_relief_m=0.0)
    dets = detect_craters(scene.image, 1.0, scene.sun, d_min_m=25, d_max_m=320, threshold=0.5)
    det = Circles(
        np.array([d.row for d in dets]),
        np.array([d.col for d in dets]),
        np.array([d.diameter_m for d in dets]),
        np.array([d.score for d in dets]),
    )
    truth = _truth(scene)
    m = match(det, truth, 1.0)
    found = np.zeros(len(truth), dtype=bool)
    found[m[m >= 0]] = True
    assert found[truth.diameter_m >= 40].all()
    err = det.diameter_m[m >= 0] / truth.diameter_m[m[m >= 0]]
    assert np.median(np.abs(np.log(err))) < np.log(1.08)
    assert np.all(np.abs(np.log(err)) < np.log(1.25))


def test_brain_coral_terrain_precision_recall() -> None:
    """On brain-coral-like terrain, craters of 80 m and up are separated from the texture.

    v0.1 at a score of 0.6: all 18 craters of 80 m and up found, no false detection; of the
    nine 50-60 m craters only the fresher ones pass (the paper's own counts stop at 50 m because
    cells of brain coral terrain are crater-sized).
    """
    scores, matched, n_ref = [], [], 0
    for seed in range(3):
        scene = _scene(seed)
        dets = detect_craters(scene.image, 1.0, scene.sun, d_min_m=70, d_max_m=320, threshold=0.3)
        det = Circles(
            np.array([d.row for d in dets]),
            np.array([d.col for d in dets]),
            np.array([d.diameter_m for d in dets]),
            np.array([d.score for d in dets]),
        )
        truth = _truth(scene)
        big = truth.diameter_m >= 80
        sub = Circles(truth.row[big], truth.col[big], truth.diameter_m[big])
        m = match(det, sub, 1.0)
        scores += list(det.score)
        matched += list(m >= 0)
        n_ref += len(sub)
    curve = pr_curve(np.array(scores), np.array(matched), n_ref)
    precision, recall = curve.at(0.6)
    assert recall >= 0.95
    assert precision >= 0.9


@pytest.mark.parametrize("azimuth", [270.0, 315.0, 180.0])
def test_sun_azimuth_estimated_from_the_craters(azimuth: float) -> None:
    scene = _scene(2, sun=Sun(55, azimuth), terrain_relief_m=0.4)
    est = estimate_sun_azimuth(scene.image, 1.0, d_min_m=40, d_max_m=300)
    diff = (est - azimuth + 180) % 360 - 180
    assert abs(diff) <= 30


def test_detect_validation() -> None:
    with pytest.raises(ValueError):
        detect_craters(np.zeros((64, 64)), 1.0, Sun(50, 270), d_min_m=100, d_max_m=50)
