import json
import os
import stat

import mudm

from mudm_tools.pyramids import upsert_pyramid


def _entry(id_, label="x"):
    return {"id": id_, "label": label, "kind": "3d"}


def test_creates_manifest(tmp_path):
    path = upsert_pyramid(tmp_path, _entry("a"))
    assert json.loads(path.read_text()) == {"version": "1.0", "pyramids": [_entry("a")]}


def test_replaces_same_id_keeps_others(tmp_path):
    upsert_pyramid(tmp_path, _entry("a", "old"))
    upsert_pyramid(tmp_path, _entry("b"))
    path = upsert_pyramid(tmp_path, _entry("a", "new"))
    ps = json.loads(path.read_text())["pyramids"]
    assert len(ps) == 2
    assert [p["label"] for p in ps if p["id"] == "a"] == ["new"]


def test_result_validates(tmp_path):
    path = upsert_pyramid(tmp_path, _entry("a"))
    mudm.PyramidJSON.model_validate(json.loads(path.read_text()))


def test_entry_without_id_raises(tmp_path):
    import pytest

    with pytest.raises(ValueError, match="id"):
        upsert_pyramid(tmp_path, {"label": "x", "kind": "3d"})
    assert not (tmp_path / "pyramids.json").exists()


def _mode(path):
    return stat.S_IMODE(os.stat(path).st_mode)


def test_existing_manifest_keeps_its_mode(tmp_path):
    # 0o640 differs from any umask-derived default, so this checks preservation, not the default.
    for mode in (0o644, 0o640):
        path = upsert_pyramid(tmp_path, _entry("a"))
        os.chmod(path, mode)
        upsert_pyramid(tmp_path, _entry("b"))
        assert _mode(path) == mode, f"expected {mode:o}, got {_mode(path):o}"


def test_new_manifest_mode_follows_umask(tmp_path):
    old = os.umask(0o027)
    try:
        path = upsert_pyramid(tmp_path, _entry("a"))
    finally:
        os.umask(old)
    assert _mode(path) == 0o666 & ~0o027
