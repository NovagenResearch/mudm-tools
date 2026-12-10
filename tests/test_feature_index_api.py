import json
import shutil

import mudm_tools.feature_index as fi


def test_script_reexports_package_functions():
    import build_feature_index as bfi
    assert bfi.build_index is fi.build_index and bfi.feature_properties is fi.feature_properties


def test_tilejson_carries_optional_keys():
    tj = fi.build_tilejson({0: 1}, 0, meters_per_unit=0.001, attribution="Demo label", name="Body")
    assert (tj["meters_per_unit"], tj["attribution"], tj["name"]) == (0.001, "Demo label", "Body")


def test_tilejson_omits_optional_keys_by_default():
    assert not {"meters_per_unit", "attribution", "name"} & fi.build_tilejson({0: 1}, 0).keys()


def test_write_feature_index_writes_both_files(tmp_path, two_primitive_glb):
    dest = tmp_path / "t" / "0" / "0" / "0" / "0.glb"
    dest.parent.mkdir(parents=True)
    shutil.copy(two_primitive_glb, dest)
    f, t = fi.write_feature_index(tmp_path / "t", tmp_path, meters_per_unit=0.001)
    assert f.name == "features.json" and json.loads(t.read_text())["meters_per_unit"] == 0.001


def test_tilejson_declares_given_compression():
    assert fi.build_tilejson({0: 1}, 0)["encodings"][0]["compression"] == "meshopt"
    assert fi.build_tilejson({0: 1}, 0, compression="none")["encodings"][0]["compression"] == "none"
