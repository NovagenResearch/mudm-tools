"""A dense point layer gets no coarse zoom levels.

The tiler halves a point layer per level down while a tile covers four times the area, so points per
tile double per level down. The converter therefore starts a point layer at the lowest zoom whose mean
points per tile fits a budget, never lower than ``point_zoom_offset`` allows.
"""

from __future__ import annotations

import glob
import json
from pathlib import Path

import pytest

pytest.importorskip("polars")

import numpy as np  # noqa: E402
import polars as pl  # noqa: E402

from mudm_tools.converters import xenium as xen  # noqa: E402

# An entry of 1.19 billion points on an image of 56,644 x 33,139 px: grid 256 * 2**8, vector zooms 0-9.
BIG = dict(
    n_points=1_185_931_621,
    bounds_px=(0.0, 0.0, 56_644.0, 33_139.0),
    grid_size=65_536.0,
    vector_max_zoom=9,
)


def test_dense_layer_starts_where_a_tile_fits_the_budget():
    # mean per tile: about 10k at zoom 9, 21k at zoom 8, 41k at zoom 7
    assert xen._point_floor_zoom(**BIG, budget=30_000) == 8
    assert xen._point_floor_zoom(**BIG, budget=50_000) == 7
    assert xen._point_floor_zoom(**BIG, budget=15_000) == 9


def test_layer_over_the_budget_at_the_top_zoom_keeps_the_top_zoom():
    assert xen._point_floor_zoom(**BIG, budget=100) == 9


def test_sparse_layer_has_no_floor():
    assert (
        xen._point_floor_zoom(1_000_000, (0.0, 0.0, 30_000.0, 20_000.0), 32_768.0, 8, 30_000) == 0
    )


@pytest.mark.parametrize("budget", [0, None])
def test_no_budget_means_no_floor(budget):
    assert xen._point_floor_zoom(**BIG, budget=budget) == 0


def test_empty_layer_has_no_floor():
    assert xen._point_floor_zoom(0, (0.0, 0.0, 1.0, 1.0), 256.0, 1, 30_000) == 0


def test_tiles_are_counted_over_the_points_bounding_box_only():
    # the same points squeezed into one corner tile of zoom 3 are far denser than spread over the grid
    spread = xen._point_floor_zoom(4_000, (0.0, 0.0, 2047.0, 2047.0), 2048.0, 3, 200)
    corner = xen._point_floor_zoom(4_000, (0.0, 0.0, 255.0, 255.0), 2048.0, 3, 200)
    assert (spread, corner) == (2, 3)


def _bundle(tmp_path: Path, n_points: int = 20_000) -> Path:
    b = tmp_path / "bundle"
    b.mkdir()
    rng = np.random.default_rng(3)
    side = 1000.0
    pl.DataFrame(
        {
            "x_location": rng.uniform(0, side, n_points).astype("float32"),
            "y_location": rng.uniform(0, side, n_points).astype("float32"),
            "feature_name": np.array(["GENE_A", "GENE_B", "GENE_C"])[rng.integers(0, 3, n_points)],
        }
    ).write_parquet(b / "transcripts.parquet")
    rows = {"cell_id": [], "vertex_x": [], "vertex_y": []}
    for i, (x0, y0) in enumerate([(100.0, 100.0), (600.0, 300.0)]):
        for px, py in [(0, 0), (20, 0), (20, 20), (0, 20), (0, 0)]:
            rows["cell_id"].append(str(i + 1))
            rows["vertex_x"].append(x0 + px)
            rows["vertex_y"].append(y0 + py)
    pl.DataFrame(rows).write_parquet(b / "cell_boundaries.parquet")
    (b / "experiment.xenium").write_text(json.dumps({"pixel_size": 1.0}))
    return b


def _convert(tmp_path, **config):
    out = tmp_path / "out"
    xen.XeniumConverter().convert(
        str(_bundle(tmp_path)), str(out), {"max_zoom": 2, "temp_dir": str(tmp_path / "t"), **config}
    )
    meta = json.loads((out / "metadata.json").read_text())
    tilejson = json.loads((out / "vectors" / "metadata.json").read_text())
    floors = {layer["id"]: layer["min_zoom"] for layer in meta["vectors"]["layers"]}
    tile_floors = {layer["id"]: layer["minzoom"] for layer in tilejson["vector_layers"]}
    parts = glob.glob(str(out / "features.parquet" / "zoom=*" / "transcripts_*.parquet"))
    zooms = sorted({int(Path(p).parent.name.split("=")[1]) for p in parts})
    return floors, tile_floors, zooms


def test_converter_default_budget_leaves_an_ordinary_layer_alone(tmp_path):
    # no image: grid 256 * 4 = 1024 px, vector zooms 0-2; 20,000 points are far under the default budget
    floors, tile_floors, zooms = _convert(tmp_path)
    assert floors == {"cells": 0, "transcripts": 0} == tile_floors
    assert zooms == [0, 1, 2]


def test_converter_raises_the_floor_of_a_dense_layer(tmp_path):
    # mean per tile: 20,000 / 16 = 1,250 at zoom 2; 10,000 / 4 = 2,500 at zoom 1; 5,000 / 1 = 5,000 at zoom 0
    floors, tile_floors, zooms = _convert(tmp_path, point_tile_budget=3000)
    assert floors == {"cells": 0, "transcripts": 1} == tile_floors
    assert zooms == [1, 2]


def test_converter_offset_floor_is_never_lowered(tmp_path):
    floors, _, zooms = _convert(tmp_path, point_tile_budget=3000, point_zoom_offset=0)
    assert floors["transcripts"] == 2 and zooms == [2]
