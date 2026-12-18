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


def test_float_cog_reads_windows_like_tifffile(tmp_path: Path) -> None:
    """MESA's DEM is a 1.4 TB BigTIFF COG (float32, DEFLATE, floating-point predictor): the reader
    takes only the tile-table entries it needs. Checked against tifffile on a small copy."""
    rng = np.random.default_rng(1)
    a = (rng.normal(0, 300, (1100, 1500)) - 3000).astype(np.float32)
    a[:40, :60] = -9999.0
    p = tmp_path / "dem.tif"
    tifffile.imwrite(p, a, tile=(512, 512), compression="deflate", predictor=3, bigtiff=True)
    cog = cm.FloatCog(str(p), shape_hint=a.shape)
    assert cog.shape == a.shape and cog.tile == (512, 512)
    for r0, r1, c0, c1 in ((0, 100, 0, 100), (500, 530, 1000, 1500), (1090, 1105, 1490, 1510)):
        got = cog.read(r0, r1, c0, c1)
        want = np.full((r1 - r0, c1 - c0), np.nan, np.float32)
        rr, cc = min(r1, 1100), min(c1, 1500)
        want[: rr - r0, : cc - c0] = a[r0:rr, c0:cc]
        want[want == -9999.0] = np.nan
        np.testing.assert_array_equal(got, want)


def test_mesa_grid_matches_its_description() -> None:
    """Pixel of a longitude and latitude on MESA's 18 m grid (docs/DATA_DESCRIPTION.md 4):
    col = (lon + 180) / 360 x 1,185,494, row = (90 - lat) / 180 x 592,747 (pixel corners)."""
    r, c = cm.mesa_pixel(40.0, 25.0)
    assert c == pytest.approx((25 + 180) / 360 * 1185494)
    assert r == pytest.approx((90 - 40) / 180 * 592747)
    assert pytest.approx(17.99999925, rel=1e-8) == cm.MESA_PIXEL_M


def test_east_longitudes_wrap_onto_a_mosaic_given_in_negative_degrees() -> None:
    from ctx_mosaic import TiledTiff

    m = TiledTiff.__new__(TiledTiff)  # coordinates only: a mosaic from -170 E, as Erebus Montes
    m.lon0, m.lat0, m.deg_per_px = -170.08, 40.69, (1e-4, 1e-4)
    assert np.allclose(m.pixel(39.0, 191.0), m.pixel(39.0, -169.0))
    lat, lon = m.latlon(*m.pixel(39.0, 191.0))
    assert np.isclose(lat, 39.0) and np.isclose(lon, 191.0)  # east longitudes, 0 to 360
