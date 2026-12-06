"""Pin the 2D tiling generator's output: same features, tiles, tags and rows."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from tiling2d_canon import SCENARIOS, digest

PINS = Path(__file__).parent / "fixtures" / "tiling2d_pins.json"


@pytest.mark.parametrize("name", sorted(SCENARIOS))
def test_scenario_reproduces_its_pins(name, tmp_path):
    tiles, rows = SCENARIOS[name](tmp_path)
    got = {"tiles": digest(tiles), "rows": digest(rows), "n_tiles": len(tiles), "n_rows": len(rows)}
    if os.environ.get("MUDM_UPDATE_PINS") == "1":
        pins = json.loads(PINS.read_text()) if PINS.exists() else {}
        pins[name] = got
        PINS.write_text(json.dumps(pins, indent=2, sort_keys=True) + "\n")
    assert json.loads(PINS.read_text())[name] == got


def test_canonical_form_ignores_feature_order_within_a_tile(tmp_path):
    # two runs of "points" in one process give equal canonical tiles
    assert digest(SCENARIOS["points"](tmp_path / "a")[0]) == digest(SCENARIOS["points"](tmp_path / "b")[0])
