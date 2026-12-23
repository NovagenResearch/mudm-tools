"""The catalogue thumbnail of a 3D dataset (scripts/render_3d_thumb.py): an XY and an XZ panel side by side.

Which way a panel's vertical axis runs depends on the data's frame. Image coordinates have Y down, and the
script draws them so by default; a mesh in a Y-up frame is drawn with `--y-up`, else it stands on its head.
"""

import json

import pytest

import render_3d_thumb as thumb


def test_the_xy_panel_runs_down_for_image_coordinates_and_up_for_a_y_up_frame():
    # (horizontal axis, vertical axis, vertical axis drawn downwards)
    assert thumb.panels() == ((0, 1, True), (0, 2, True))
    assert thumb.panels(y_up=False) == ((0, 1, True), (0, 2, True))
    # Y-up: Y points up in the XY panel; the XZ panel keeps Z downwards, the view from above with X to the right.
    assert thumb.panels(y_up=True) == ((0, 1, False), (0, 2, True))


def test_the_arguments_are_the_three_paths_a_count_and_the_frame():
    a = thumb.parse_args(["meshes", "features.json", "out.png"])
    assert (a.meshes_dir, a.features_json, a.out_png, a.max_neurons, a.y_up) == ("meshes", "features.json", "out.png", 1000, False)
    a = thumb.parse_args(["meshes", "features.json", "out.png", "250"])
    assert (a.max_neurons, a.y_up) == (250, False)
    for argv in (["--y-up", "m", "f", "o"], ["m", "f", "o", "--y-up"], ["m", "f", "o", "40", "--y-up"]):
        assert thumb.parse_args(argv).y_up is True
    with pytest.raises(SystemExit):
        thumb.parse_args(["meshes", "features.json"])


def _figure(tmp_path):
    """Two invented meshes: a red one high up (large y, large z) and a blue one at the origin."""
    meshes = tmp_path / "meshes"
    meshes.mkdir()
    grid = [(x / 10, y / 20) for x in range(40) for y in range(20)]          # 4 wide, 1 high
    for stem, (oy, oz) in (("top", (9.0, 5.0)), ("base", (0.0, 0.0))):
        lines = [f"v {x} {oy + y} {oz + y}" for x, y in grid]
        (meshes / f"{stem}.obj").write_text("\n".join(lines) + "\nf 1 2 3\n")
    features = tmp_path / "features.json"
    features.write_text(json.dumps({"features": [
        {"id": "top", "properties": {"color": "#ff0000"}},
        {"id": "base", "properties": {"color": "#0000ff"}},
    ]}))
    return meshes, features


def _rows(png):
    """The mean image row of the red and of the blue pixels, in the left (XY) and in the right (XZ) panel."""
    import matplotlib.pyplot as plt
    import numpy as np

    img = plt.imread(png)
    r, b = img[..., 0], img[..., 2]
    half = img.shape[1] // 2
    out = {}
    for name, cols in (("xy", slice(0, half)), ("xz", slice(half, None))):
        # the dots are small and faint on the dark background: a pixel is red or blue by which channel leads
        red = np.nonzero(r[:, cols] - b[:, cols] > 0.1)[0]
        blue = np.nonzero(b[:, cols] - r[:, cols] > 0.1)[0]
        assert len(red) and len(blue), name
        out[name] = (red.mean(), blue.mean())
    return out


def test_a_y_up_mesh_stands_upright_only_with_the_option(tmp_path):
    pytest.importorskip("matplotlib")
    meshes, features = _figure(tmp_path)

    # The default, image coordinates: larger y is further down the image. Row 0 is the top row.
    thumb.main([str(meshes), str(features), str(tmp_path / "down.png")])
    down = _rows(tmp_path / "down.png")
    assert down["xy"][0] > down["xy"][1]
    assert down["xz"][0] > down["xz"][1]

    # A Y-up frame: the mesh that is high up is at the top of the XY panel; the XZ panel is as before.
    thumb.main([str(meshes), str(features), str(tmp_path / "up.png"), "--y-up"])
    up = _rows(tmp_path / "up.png")
    assert up["xy"][0] < up["xy"][1]
    assert up["xz"][0] > up["xz"][1]
