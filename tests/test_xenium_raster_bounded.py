"""The Xenium converter's raster step rescales the image without full-size float copies.

The step maps the image to 8 bits between its 1st and 99th percentile. Done on the whole plane at once
that costs about ten times the plane in memory; done from a histogram and in row bands it costs the
plane plus the 8-bit image, with the same pixels.
"""

from __future__ import annotations

import tracemalloc

import numpy as np
import pytest

pytest.importorskip("tifffile")
pytest.importorskip("PIL")

from mudm_tools.converters import xenium as xen  # noqa: E402


def _whole_array_reference(raw: np.ndarray) -> np.ndarray:
    """The computation as it was: everything on the whole plane."""
    f = raw.astype(np.float32)
    p_lo, p_hi = np.percentile(f, [1, 99])
    img = np.clip((f - p_lo) / (p_hi - p_lo + 1e-6), 0, 1)
    return (img * 255).astype(np.uint8)


def _image(shape, dtype, seed):
    rng = np.random.default_rng(seed)
    top = np.iinfo(dtype).max
    # a dim background with a bright tail, like a stain image
    img = rng.gamma(2.0, top / 40.0, size=shape)
    return np.clip(img, 0, top).astype(dtype)


@pytest.mark.parametrize("dtype", [np.uint16, np.uint8])
@pytest.mark.parametrize("shape", [(3, 5), (7, 11), (64, 1), (257, 300), (1200, 900)])
@pytest.mark.parametrize("seed", [1, 2, 3])
def test_rescale_equals_the_whole_array_computation(dtype, shape, seed):
    raw = _image(shape, dtype, seed)
    got = xen._rescale_to_uint8(raw)
    assert got.dtype == np.uint8 and got.shape == raw.shape
    np.testing.assert_array_equal(got, _whole_array_reference(raw))


@pytest.mark.parametrize("dtype", [np.uint16, np.uint8])
def test_rescale_of_a_constant_image(dtype):
    raw = np.full((40, 30), 17, dtype=dtype)
    np.testing.assert_array_equal(xen._rescale_to_uint8(raw), _whole_array_reference(raw))


def test_rescale_in_several_bands_equals_one_band(monkeypatch):
    raw = _image((500, 400), np.uint16, 5)
    monkeypatch.setattr(xen, "_RASTER_BAND_PIXELS", 1000)  # 2 rows per band
    np.testing.assert_array_equal(xen._rescale_to_uint8(raw), _whole_array_reference(raw))


@pytest.mark.parametrize("dtype", [np.float32, np.int32])
def test_other_data_types_give_the_same_pixels(dtype):
    raw = _image((120, 90), np.uint16, 9).astype(dtype)
    np.testing.assert_array_equal(xen._rescale_to_uint8(raw), _whole_array_reference(raw))


def test_rescale_peak_memory_is_the_output_plus_bands():
    raw = _image((6000, 6000), np.uint16, 11)  # 72 MB
    tracemalloc.start()
    try:
        out = xen._rescale_to_uint8(raw)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert out.shape == raw.shape
    # the 8-bit image is half the plane; the whole-array computation peaks above four times the plane
    assert peak < 1.5 * raw.nbytes, (
        f"peak {peak / 1e6:.0f} MB for a {raw.nbytes / 1e6:.0f} MB plane"
    )


def _bundle_with_image(tmp_path, raw):
    import tifffile

    data = tmp_path / "bundle"
    (data / "morphology_focus").mkdir(parents=True)
    tifffile.imwrite(data / "morphology_focus" / "ch0000_dapi.ome.tif", raw)
    return data


def test_raster_tiles_hold_the_rescaled_image(tmp_path):
    from PIL import Image

    raw = _image((300, 520), np.uint16, 4)
    data = _bundle_with_image(tmp_path, raw)
    out = tmp_path / "out"
    info, max_zoom = xen.XeniumConverter()._generate_raster(data, out, False, None)
    assert info["image_size_px"] == [520, 300] and max_zoom == 2
    ref = _whole_array_reference(raw)
    for ty in range(2):
        for tx in range(3):
            tile = np.array(Image.open(out / "raster" / "2" / str(tx) / f"{ty}.png"))
            want = np.zeros((256, 256), np.uint8)
            crop = ref[ty * 256 : (ty + 1) * 256, tx * 256 : (tx + 1) * 256]
            want[: crop.shape[0], : crop.shape[1]] = crop
            np.testing.assert_array_equal(tile, want)


def test_skipping_the_raster_reads_no_pixels(tmp_path, monkeypatch):
    import tifffile

    data = _bundle_with_image(tmp_path, _image((300, 520), np.uint16, 4))
    out = tmp_path / "out"
    (out / "raster" / "2").mkdir(parents=True)

    def no_pixels(self, *args, **kwargs):
        raise AssertionError("the skip path must not read the image's pixels")

    monkeypatch.setattr(tifffile.TiffPage, "asarray", no_pixels)
    info, max_zoom = xen.XeniumConverter()._generate_raster(data, out, True, None)
    assert info == {"max_zoom": 2, "image_size_px": [520, 300]} and max_zoom == 2
