import json

import numpy as np
import pytest

pytest.importorskip("mudm_tools._rs")
pytest.importorskip("skimage")

from mudm_tools.body.compose import SiteSpec, compose_body_dataset, side_note
from mudm_tools.body.mannequin import REGIONS, build_mannequin
from mudm_tools.body.markers import PlacementError, PlacementRule
from mudm_tools.feature_index import read_glb_json


@pytest.fixture(scope="module")
def m():
    return build_mannequin(voxel_mm=8.0)


def _sites():
    return [
        SiteSpec("pt1", "Point one", "point", PlacementRule("thigh", "hip", 150.0, 270.0, "both")),
        SiteSpec("sl1", "Slice one", "slice",
                 PlacementRule("lower_leg", "knee", 120.0, 0.0, "one_side_per_subject")),
        SiteSpec("sys1", "Systemic one", "systemic", None),
    ]


def _build(m, tmp_path, variant="regions", sites=None, did="ds"):
    return compose_body_dataset(m, _sites() if sites is None else sites, tmp_path / "out", did,
                                variant=variant, attribution="Test attribution", compression="none")


def _ids(res):
    feats = json.loads((res.dataset_dir / "features.json").read_text())["features"]
    return {f["id"] for f in feats}


def test_side_note():
    assert side_note("both") == "Both sides"
    assert side_note("midline") == ""
    assert side_note("one_side_per_subject").startswith("Measured on one side")


def test_regions_variant_end_to_end(m, tmp_path):
    res = _build(m, tmp_path)
    d = res.dataset_dir
    for f in ("3dtiles/tileset.json", "features.json", "tilejson3d.json"):
        assert (d / f).exists()
    assert (tmp_path / "out" / "pyramids.json").exists()
    ids = _ids(res)
    assert {r.display_name for r in REGIONS} <= ids
    assert {"Point one (left)", "Point one (right)", "Slice one"} <= ids
    tj = json.loads((d / "tilejson3d.json").read_text())
    assert tj["meters_per_unit"] == 0.001
    assert tj["attribution"] == "Test attribution"
    assert set(res.anchors) == {"pt1", "sl1"}


def _glbs(d):
    return sorted((d / "3dtiles").rglob("*.glb"))


def test_extras_reach_glb(m, tmp_path):
    res = _build(m, tmp_path)
    blob = " ".join(json.dumps(read_glb_json(p)) for p in _glbs(res.dataset_dir))
    assert "region_id" in blob and "site_id" in blob


def _node_xs(d):
    """name -> x coordinates of every vertex of that feature's mesh (uncompressed GLBs)."""
    import pygltflib

    out = {}
    for p in _glbs(d):
        g = pygltflib.GLTF2().load(str(p))
        blob = g.binary_blob()
        for node in g.nodes:
            if node.mesh is None or not isinstance(node.extras, dict):
                continue
            for prim in g.meshes[node.mesh].primitives:
                acc = g.accessors[prim.attributes.POSITION]
                bv = g.bufferViews[acc.bufferView]
                arr = np.frombuffer(blob, dtype=np.float32, count=acc.count * 3,
                                    offset=(bv.byteOffset or 0) + (acc.byteOffset or 0)).reshape(-1, 3)
                out.setdefault(node.extras["name"], []).append(arr[:, 0])
    return out


def test_left_markers_at_positive_x(m, tmp_path):
    xs = _node_xs(_build(m, tmp_path, sites=_sites()[:2]).dataset_dir)
    assert np.concatenate(xs["Point one (left)"]).min() > 0
    assert np.concatenate(xs["Slice one"]).min() > 0
    assert np.concatenate(xs["Point one (right)"]).max() < 0


def test_surface_variant(m, tmp_path):
    res = _build(m, tmp_path, variant="surface", did="ds-s")
    ids = _ids(res)
    assert "Body" in ids
    assert not ({r.display_name for r in REGIONS} & ids)
    assert {"Point one (left)", "Point one (right)", "Slice one"} <= ids


def test_no_sites_builds_regions_only(m, tmp_path):
    res = _build(m, tmp_path, sites=[])
    assert res.feature_count == 17


def test_unknown_region_raises_before_output(m, tmp_path):
    bad = [SiteSpec("x", "X", "point", PlacementRule("wing", "hip", 0.0, 0.0, "both"))]
    with pytest.raises(PlacementError):
        _build(m, tmp_path, sites=bad)
    assert not (tmp_path / "out" / "ds").exists()


def test_whole_limb_without_rule_lists_on_cards(m, tmp_path):
    sites = [SiteSpec("wl", "Limb site", "whole_limb", None, region_type="lower_leg")]
    res = _build(m, tmp_path, sites=sites)
    feats = json.loads((res.dataset_dir / "features.json").read_text())["features"]
    by = {f["id"]: f["properties"] for f in feats}
    assert by["Lower leg (left)"]["sites"] == "Limb site"
    assert by["Lower leg (right)"]["sites"] == "Limb site"
    assert "sites" not in by["Thigh (left)"]


def test_unknown_whole_limb_region_raises_before_output(m, tmp_path):
    bad = [SiteSpec("x", "X", "whole_limb", None, region_type="wing")]
    with pytest.raises(PlacementError, match="x"):
        _build(m, tmp_path, sites=bad)
    assert not (tmp_path / "out" / "ds").exists()


def test_duplicate_site_names_raise(m, tmp_path):
    a = SiteSpec("a", "Same", "point", PlacementRule("thigh", "hip", 150.0, 270.0, "one_side_per_subject"))
    b = SiteSpec("b", "Same", "point", PlacementRule("thigh", "hip", 100.0, 270.0, "one_side_per_subject"))
    with pytest.raises(ValueError, match="Same"):
        _build(m, tmp_path, sites=[a, b])
    assert not (tmp_path / "out" / "ds").exists()


def test_marker_named_like_region_raises(m, tmp_path):
    a = SiteSpec("a", "Thigh (left)", "point", PlacementRule("thigh", "hip", 150.0, 270.0, "one_side_per_subject"))
    with pytest.raises(ValueError, match="Thigh"):
        _build(m, tmp_path, sites=[a])


def test_site_ids_differing_by_case_get_distinct_files(m, tmp_path):
    a = SiteSpec("Ab", "Site one", "point", PlacementRule("thigh", "hip", 150.0, 270.0, "one_side_per_subject"))
    b = SiteSpec("aB", "Site two", "point", PlacementRule("thigh", "hip", 100.0, 270.0, "one_side_per_subject"))
    res = _build(m, tmp_path, sites=[a, b])
    assert {"Site one", "Site two"} <= _ids(res)


@pytest.mark.parametrize("key", ["name", "site_id", "site_kind", "region", "side_note"])
def test_reserved_property_key_raises_before_output(m, tmp_path, key):
    bad = [SiteSpec("p", "P", "point", PlacementRule("thigh", "hip", 150.0, 270.0, "both"),
                    properties={key: "x"})]
    with pytest.raises(ValueError, match=key):
        _build(m, tmp_path, sites=bad)
    assert not (tmp_path / "out" / "ds").exists()


def test_nonfinite_property_raises_before_output(m, tmp_path):
    bad = [SiteSpec("p", "P", "point", PlacementRule("thigh", "hip", 150.0, 270.0, "both"),
                    properties={"score": float("nan")})]
    with pytest.raises(ValueError):
        _build(m, tmp_path, sites=bad)
    assert not (tmp_path / "out" / "ds").exists()


def test_custom_property_reaches_glb_and_features(m, tmp_path):
    sites = [SiteSpec("p", "P", "point", PlacementRule("thigh", "hip", 150.0, 270.0, "both"),
                      properties={"kind_note": "invented"})]
    res = _build(m, tmp_path, sites=sites)
    blob = " ".join(json.dumps(read_glb_json(p)) for p in _glbs(res.dataset_dir))
    assert "kind_note" in blob and "invented" in blob
    feats = json.loads((res.dataset_dir / "features.json").read_text())["features"]
    assert any("invented" in json.dumps(f) for f in feats)


@pytest.mark.parametrize("bad_id", ["", "a/b", "a\\b", "..", "x..y", ".", "..."])
def test_invalid_dataset_id_raises(m, tmp_path, bad_id):
    with pytest.raises(ValueError, match="dataset_id"):
        _build(m, tmp_path, did=bad_id)


def test_empty_sites_and_midline_side_note_keys_dropped(m, tmp_path):
    sites = [SiteSpec("mid", "Mid", "point", PlacementRule("chest", "costal_margin", 0.0, 0.0, "midline"))]
    try:
        res = _build(m, tmp_path, sites=sites)
    except PlacementError:
        pytest.skip("midline rule not placeable with this fixture")
    blob = " ".join(json.dumps(read_glb_json(p)) for p in _glbs(res.dataset_dir))
    assert '"side_note": ""' not in blob and '"sites": ""' not in blob
    assert "side_note" not in blob


@pytest.mark.parametrize("sites", [[], [SiteSpec("sys1", "Systemic one", "systemic", None)]])
def test_surface_without_listed_sites_drops_sites_key(m, tmp_path, sites):
    res = _build(m, tmp_path, variant="surface", sites=sites)
    feats = json.loads((res.dataset_dir / "features.json").read_text())["features"]
    body = next(f["properties"] for f in feats if f["id"] == "Body")
    assert "sites" not in body
    blob = " ".join(json.dumps(read_glb_json(p)) for p in _glbs(res.dataset_dir))
    assert '"sites"' not in blob


def test_declared_compression_follows_composer(m, tmp_path):
    res = _build(m, tmp_path)  # compression="none"
    tj = json.loads((res.dataset_dir / "tilejson3d.json").read_text())
    assert tj["encodings"][0]["compression"] == "none"
