"""2D viewer: where a dataset is placed and how its first view is set (source checks).

The rules themselves are tested in node (``descriptor.test.mjs``) and in a browser; these checks
keep the page's script on those rules.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

JS = Path(__file__).parent.parent / "src" / "mudm_tools" / "viewers" / "viewer2d" / "js"


def _function(source: str, name: str) -> str:
    start = source.index(f"function {name}(")
    following = re.search(r"\n(?:async )?function |\n// ---", source[start + 1 :])
    return source[start : start + 1 + following.start()] if following else source[start:]


def test_a_dataset_without_a_raster_is_sized_from_the_origin_of_its_frame():
    raster_of = _function((JS / "main.js").read_text(), "_rasterOf")
    assert "frameSizeFromBounds(" in raster_of
    assert "b[2]-b[0]" not in raster_of.replace(" ", "")


def _statements(body: str) -> str:
    """The code of a function without its comments."""
    return "\n".join(line.split("//")[0] for line in body.splitlines())


def test_the_first_view_is_set_by_one_routine():
    src = (JS / "main.js").read_text()
    load = _function(src, "loadDataset")
    assert "_firstView(dataBounds, mapMaxZoom)" in load
    for call in (
        "map.fitBounds(",
        "map.setZoom(",
        "map.setMinZoom(",
        "map.setMaxBounds(",
        "map.setMaxZoom(",
    ):
        assert call not in _statements(load)


def test_the_previous_limits_are_cleared_before_the_fit_and_nothing_animates():
    view = _statements(_function((JS / "main.js").read_text(), "_firstView"))
    order = [
        "map.setMaxBounds(null)",  # the previous dataset's bounds
        "map.setMinZoom(0)",  # and its lowest zoom: the fit is not clamped to them
        "map.setMaxZoom(mapMaxZoom)",
        "map.options.zoomSnap = 0",  # the fit keeps its fraction, in the view too
        "map.getBoundsZoom(dataBounds)",
        "map.setView(dataBounds.getCenter(), fit, { animate: false })",  # centre and zoom in one step
        "map.setMinZoom(fit)",
        "map.panInsideBounds(",
        "map.setMaxBounds(dataBounds.pad(0.2))",
        "map.options.zoomSnap = snap",
    ]
    places = [view.index(step) for step in order]
    assert places == sorted(places)
    # stop() snaps a fractional zoom with an animation of its own, and the view set after it is then ignored
    assert "map.setZoom(" not in view and "map.stop(" not in view
    # every call that can move the map says that it must not animate
    for call in re.findall(r"map\.(?:setView|panInsideBounds|fitBounds)\([^;]*;", view):
        assert "animate: false" in call, call


def test_a_view_ignored_during_a_zoom_animation_is_set_when_the_animation_ends():
    view = _statements(_function((JS / "main.js").read_text(), "_firstView"))
    retry = view[view.index("if (map.getZoom() !== fit)") : view.index("map.setMinZoom(fit)")]
    assert 'map.once("zoomend"' in retry and "_firstView(dataBounds, mapMaxZoom)" in retry
    assert "call === _firstViews" in retry  # a later dataset's view is not replaced by this one


def test_the_markers_other_code_looks_for_stay_in_the_view_routine():
    # A site builder that packages this viewer checks for these two words as its sign that the
    # zoom is floored at the fit and capped at the data.
    start = (JS / "main.js").read_text().index("function _firstView(")
    block = (JS / "main.js").read_text()[start - 1200 : start]
    assert "muDM-min-zoom" in block and "muDM-cap-maxzoom" in block


def test_a_vector_grid_is_pointed_at_a_new_address_without_a_redraw():
    src = (JS / "main.js").read_text()
    helper = _function(src, "_setVectorUrl")
    assert "setUrl(url, true)" in helper
    assert "_removeAllTiles()" in helper and "_resetView()" in helper
    assert ".redraw(" not in helper
    outside = src.replace(helper, "")
    assert ".setUrl(" not in outside


def test_the_stack_routines_point_their_grids_through_the_helper():
    src = (JS / "main.js").read_text()
    init = _function(src, "_initStackView")
    assert "_setVectorUrl(vectorGridLayer," in init
    controls = _function(src, "_init25DControls")
    assert "_setVectorUrl(vectorGridLayer," in controls
    assert "_setVectorUrl(window._cellExprGrid," in controls


def test_the_helper_redraws_only_a_grid_on_a_map(tmp_path):
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed")
    helper = _function((JS / "main.js").read_text(), "_setVectorUrl")
    script = tmp_path / "helper_run.js"
    script.write_text(
        helper
        + """
function layer(onMap) {
  const calls = [];
  const l = {
    setUrl(u, n) { calls.push(['setUrl', u, n]); return this; },
    _removeAllTiles() { calls.push(['_removeAllTiles']); },
    _resetView() { calls.push(['_resetView']); },
    redraw() { calls.push(['redraw']); },
  };
  if (onMap) l._map = {};
  return [l, calls];
}
const [a, ca] = layer(true), [b, cb] = layer(false);
_setVectorUrl(a, 'u');
_setVectorUrl(b, 'u');
console.log(JSON.stringify([ca, cb]));
"""
    )
    r = subprocess.run([node, str(script)], capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr
    with_map, without_map = json.loads(r.stdout)
    assert with_map == [["setUrl", "u", True], ["_removeAllTiles"], ["_resetView"]]
    assert without_map == [["setUrl", "u", True]]
