"""The 2D viewer's gene filter must not read the dropdown's value once per feature.

A browser finds a ``<select>``'s value by scanning its options up to the selected one, so with a panel
of thousands of names a per-feature read turns one filter change into minutes.
"""

import shutil
import subprocess
from pathlib import Path

import pytest

JS = Path(__file__).resolve().parents[1] / "src" / "mudm_tools" / "viewers" / "viewer2d" / "js"


def test_select_value_cache_unit_tests():
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed")
    r = subprocess.run(
        [node, "--test", str(JS / "SelectValueCache.test.mjs")],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert r.returncode == 0, r.stdout + r.stderr


def test_style_rule_reads_the_filter_through_the_cache():
    src = (JS / "main.js").read_text()
    assert 'from "./SelectValueCache.mjs"' in src
    # the element's own value is read by the cache only, never by the per-feature style rule
    assert "geneSelect" + ".value" not in src
