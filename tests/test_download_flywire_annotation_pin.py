"""The FlyWire annotation table is read at one fixed release, never from a moving branch."""

import importlib.util
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent


def _load():
    spec = importlib.util.spec_from_file_location(
        "download_flywire_pin", _ROOT / "scripts" / "download_flywire.py"
    )
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_annotation_release_is_v3_2_0():
    mod = _load()

    assert mod.ANNOT_VERSION == "v3.2.0"
    assert mod.ANNOT_COMMIT == "a83b2776d60d5764cef36b927f5f9679c16c47a2"


def test_annotation_url_points_at_the_pinned_commit():
    mod = _load()

    assert f"/flywire_annotations/{mod.ANNOT_COMMIT}/" in mod._ANNOT_URL
    assert "/main/" not in mod._ANNOT_URL


def test_cached_annotation_file_is_named_after_the_pinned_commit(tmp_path):
    # A copy fetched before the pin (plain file name) must not be picked up as the pinned release.
    mod = _load()

    path = mod.annotations_path(tmp_path)

    assert path.parent == tmp_path
    assert path.name != "Supplemental_file1_neuron_annotations.tsv"
    assert mod.ANNOT_COMMIT[:12] in path.name
