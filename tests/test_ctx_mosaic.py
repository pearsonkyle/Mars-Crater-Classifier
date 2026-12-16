"""Tile reader of scripts/ctx_mosaic.py against tifffile reading the whole file."""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

tifffile = pytest.importorskip("tifffile")
pytest.importorskip("imagecodecs")

spec = importlib.util.spec_from_file_location(
    "ctx_mosaic", Path(__file__).parents[1] / "scripts" / "ctx_mosaic.py"
)
cm = importlib.util.module_from_spec(spec)
sys.modules["ctx_mosaic"] = cm
spec.loader.exec_module(cm)


@pytest.fixture()
def mosaic(tmp_path: Path) -> tuple[Path, np.ndarray]:
    rng = np.random.default_rng(0)
    a = rng.integers(1, 255, (700, 900), dtype=np.uint8)
    p = tmp_path / "m.tif"
    tags = [
        (33550, "d", 3, (0.001, 0.001, 0.0)),
        (33922, "d", 6, (0.0, 0.0, 0.0, 20.0, 40.0, 0.0)),
    ]
    tifffile.imwrite(p, a, tile=(256, 256), compression="lzw", extratags=tags)
    return p, a


def test_windows_equal_the_whole_image(mosaic, tmp_path: Path) -> None:
    p, a = mosaic
    m = cm.TiledTiff(str(p), cache=tmp_path / "cache")
    assert m.shape == a.shape
    for r0, r1, c0, c1 in [(0, 10, 0, 10), (200, 600, 250, 899), (650, 700, 800, 900)]:
        assert np.array_equal(m.read(r0, r1, c0, c1), a[r0:r1, c0:c1])
    # Cached tiles give the same pixels.
    assert np.array_equal(m.read(100, 400, 100, 400), a[100:400, 100:400])
    w = m.read(-5, 5, 895, 905)
    assert np.array_equal(w[5:, :5], a[:5, 895:]) and not w[:5].any() and not w[:, 5:].any()


def test_geography(mosaic) -> None:
    p, _ = mosaic
    m = cm.TiledTiff(str(p))
    assert m.pixel(40.0, 20.0) == (0.0, 0.0)
    assert np.allclose(m.pixel(39.9, 20.25), (100.0, 250.0))
    assert np.allclose(m.latlon(*m.pixel(39.5, 20.7)), (39.5, 20.7))
    east, north = m.metres_per_px(0.0)
    assert np.isclose(east, north) and np.isclose(north, 0.001 * np.pi / 180 * 3396190.0)
    img, (r0, c0) = m.window((39.9, 39.8), (20.1, 20.2))
    assert (r0, c0) == (100, 100) and img.shape == (100, 100)
