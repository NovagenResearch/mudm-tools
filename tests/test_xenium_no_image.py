"""``xenium`` converter on a bundle without a morphology image (invented data).

Such a dataset has no picture tiles, so its metadata lists none; its tile grid comes from the
extent of the data, and its deepest vector zoom is the zoom at which one tile pixel is one
pixel of the frame, which is how a reader places a dataset that has no raster.
"""

from __future__ import annotations

import glob
import json
import math
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import pytest

pl = pytest.importorskip("polars")

from mudm_tools.converters import xenium as xen  # noqa: E402

N_POINTS = 3_000
EXTENT_UM = 40_000.0  # one micrometre per pixel: wider than the 32,768 pixels of a zoom-7 grid


def _bundle(tmp_path: Path, extent: float = EXTENT_UM, pixel_size: float = 1.0) -> Path:
    b = tmp_path / "bundle"
    b.mkdir()
    rng = np.random.default_rng(5)
    x = rng.uniform(0, extent, N_POINTS).astype("float32")
    y = rng.uniform(0, extent * 0.6, N_POINTS).astype("float32")
    x[0], y[0] = extent, extent * 0.6  # the far corner is data too
    pl.DataFrame(
        {
            "x_location": x,
            "y_location": y,
            "feature_name": np.array(["GENE_A", "GENE_B"])[rng.integers(0, 2, N_POINTS)],
        }
    ).write_parquet(b / "transcripts.parquet")
    rows = {"cell_id": [], "vertex_x": [], "vertex_y": []}
    for i, (x0, y0) in enumerate([(100.0, 100.0), (extent - 60.0, extent * 0.6 - 60.0)]):
        for px, py in [(0, 0), (40, 0), (40, 40), (0, 40), (0, 0)]:
            rows["cell_id"].append(str(i + 1))
            rows["vertex_x"].append(x0 + px)
            rows["vertex_y"].append(y0 + py)
    pl.DataFrame(rows).write_parquet(b / "cell_boundaries.parquet")
    (b / "experiment.xenium").write_text(json.dumps({"pixel_size": pixel_size}))
    return b


def _convert(tmp_path: Path, bundle: Path | None = None, **config) -> tuple[Path, dict]:
    out = tmp_path / "out"
    xen.XeniumConverter().convert(
        str(bundle or _bundle(tmp_path)),
        str(out),
        {"temp_dir": str(tmp_path / "t"), "point_zoom_offset": 0, **config},
    )
    return out, json.loads((out / "metadata.json").read_text())


def _features_at(out: Path, layer: str, zoom: int) -> int:
    """Distinct features of a layer at a zoom (one near a tile edge is stored in both tiles)."""
    parts = glob.glob(str(out / "features.parquet" / f"zoom={zoom}" / f"{layer}_*.parquet"))
    ids: set[int] = set()
    for part in parts:
        ids.update(pq.read_table(part, columns=["feature_id"])["feature_id"].to_pylist())
    return len(ids)


def test_no_image_means_no_raster_entry_and_no_raster_folder(tmp_path):
    out, meta = _convert(tmp_path)
    assert "raster" not in meta and "rasters" not in meta
    assert not (out / "raster").exists()


def test_without_an_image_the_grid_holds_all_of_the_data(tmp_path):
    out, meta = _convert(tmp_path)
    deepest = max(layer["max_zoom"] for layer in meta["vectors"]["layers"])
    assert _features_at(out, "transcripts", deepest) == N_POINTS
    assert _features_at(out, "cells", deepest) == 2  # the cell in the far corner included
    assert meta["bounds_um"][2] == pytest.approx(EXTENT_UM, rel=1e-6)


def test_without_an_image_the_deepest_vector_zoom_is_the_frame_zoom(tmp_path):
    """A reader places a dataset without a raster at its deepest vector zoom: one tile pixel there
    is one pixel of the frame, so the frame must fit that zoom's grid and not the one above."""
    _, meta = _convert(tmp_path)
    layers = meta["vectors"]["layers"]
    assert len({layer["max_zoom"] for layer in layers}) == 1
    deepest = layers[0]["max_zoom"]
    frame_px = max(meta["bounds_um"][2], meta["bounds_um"][3]) / meta["um_per_px"]
    assert deepest == math.ceil(math.log2(frame_px / 256))
    assert 256 * 2**deepest >= frame_px > 256 * 2 ** (deepest - 1)
    tilejson = json.loads((Path(tmp_path) / "out" / "vectors" / "metadata.json").read_text())
    assert tilejson["maxzoom"] == deepest


def test_a_given_max_zoom_is_the_deepest_vector_zoom_without_an_image(tmp_path):
    _, meta = _convert(tmp_path, max_zoom=9)
    assert {layer["max_zoom"] for layer in meta["vectors"]["layers"]} == {9}


def test_the_grid_is_sized_in_pixels_not_micrometres(tmp_path):
    # 40,000 micrometres at half a micrometre per pixel are 80,000 pixels: zoom 9, where 40,000 pixels need 8
    out, meta = _convert(tmp_path, _bundle(tmp_path, pixel_size=0.5))
    assert {layer["max_zoom"] for layer in meta["vectors"]["layers"]} == {9}
    assert _features_at(out, "transcripts", 9) == N_POINTS
    assert _features_at(out, "cells", 9) == 2


def test_data_that_ends_exactly_on_a_grid_edge_is_kept(tmp_path):
    # 512 pixels wide: a 512-pixel grid would put the point at x = 512 just outside its last tile
    out, meta = _convert(tmp_path, _bundle(tmp_path, extent=512.0))
    deepest = meta["vectors"]["layers"][0]["max_zoom"]
    assert _features_at(out, "transcripts", deepest) == N_POINTS


def test_a_given_max_zoom_of_zero_is_taken(tmp_path):
    _, meta = _convert(tmp_path, max_zoom=0)
    assert {layer["max_zoom"] for layer in meta["vectors"]["layers"]} == {0}


def _move_transcripts_outside(bundle: Path, n: int) -> None:
    """Move transcripts 1..n to a negative x or y, beyond the tile buffer (row 0 is the far corner)."""
    path = bundle / "transcripts.parquet"
    df = pl.read_parquet(path)
    x = df["x_location"].to_numpy().copy()
    y = df["y_location"].to_numpy().copy()
    for i in range(1, n + 1):
        if i % 2:
            x[i] = -100.0
        else:
            y[i] = -100.0
    df.with_columns(pl.Series("x_location", x), pl.Series("y_location", y)).write_parquet(path)


def _both_layer_lists(out: Path) -> list[dict[str, dict]]:
    """The layers of ``metadata.json`` and of ``vectors/metadata.json``, by id."""
    meta = json.loads((out / "metadata.json").read_text())
    tilejson = json.loads((out / "vectors" / "metadata.json").read_text())
    return [
        {layer["id"]: layer for layer in meta["vectors"]["layers"]},
        {layer["id"]: layer for layer in tilejson["vector_layers"]},
    ]


def test_transcripts_outside_the_grid_are_not_declared_as_stored(tmp_path, capsys):
    bundle = _bundle(tmp_path)
    _move_transcripts_outside(bundle, 7)
    out = tmp_path / "out"
    result = xen.XeniumConverter().convert(
        str(bundle), str(out), {"temp_dir": str(tmp_path / "t"), "point_zoom_offset": 0}
    )
    layers = _both_layer_lists(out)
    deepest = layers[0]["transcripts"]["max_zoom"]
    stored = _features_at(out, "transcripts", deepest)
    assert stored == N_POINTS - 7
    for by_id in layers:
        assert by_id["transcripts"]["feature_count"] == stored
        assert by_id["transcripts"]["dropped_count"] == N_POINTS - stored
        assert by_id["cells"]["feature_count"] == 2
        assert "dropped_count" not in by_id["cells"]
    assert result["layer_counts"] == {"cells": 2, "transcripts": stored}
    assert result["dropped_counts"] == {"transcripts": 7}
    out = capsys.readouterr().out
    assert "\n  7 of 3,000 features are in no tile at the deepest zoom and are not stored\n" in out


def test_a_bundle_with_every_transcript_inside_declares_no_dropped_count(tmp_path, capsys):
    out = tmp_path / "out"
    result = xen.XeniumConverter().convert(
        str(_bundle(tmp_path)), str(out), {"temp_dir": str(tmp_path / "t"), "point_zoom_offset": 0}
    )
    for by_id in _both_layer_lists(out):
        assert by_id["transcripts"]["feature_count"] == N_POINTS
        assert by_id["cells"]["feature_count"] == 2
        assert all("dropped_count" not in layer for layer in by_id.values())
    assert result["layer_counts"] == {"cells": 2, "transcripts": N_POINTS}
    assert "dropped_counts" not in result
    assert "not stored" not in capsys.readouterr().out
