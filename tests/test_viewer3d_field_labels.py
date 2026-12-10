"""3D viewer: one label for each feature property, shared by the info panel, Color by and Filter by.

Static checks on the JS text, and ``fieldLabel`` itself run in JavaScriptCore (skipped without the jsc binary).
"""

import json
import subprocess
from pathlib import Path

import pytest

JS = Path(__file__).resolve().parents[1] / "src" / "mudm_tools" / "viewers" / "viewer3d" / "js"
JSC = Path("/System/Library/Frameworks/JavaScriptCore.framework/Versions/Current/Helpers/jsc")


def _text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def test_every_property_list_labels_through_field_label():
    """`volume_mm3` read "Volume Mm3" in the info panel and Color by, because each
    list humanized the key on its own and only the info panel knew DISPLAY_FIELDS. One module now holds the labels."""
    labels = _text(JS / "fieldLabels.js")
    assert "export const DISPLAY_FIELDS = [" in labels and "export function fieldLabel(key)" in labels
    assert "['volume_mm3', 'Volume (mm³)']," in labels
    info = _text(JS / "InfoPanel.js")
    assert "import { DISPLAY_FIELDS, fieldLabel } from './fieldLabels.js';" in info
    assert "const DISPLAY_FIELDS" not in info and "fieldLabel(key)" in info
    for name in ("main.js", "FeatureSelector.js"):   # Color by; Filter by (the index and the schema branch each)
        src = _text(JS / name)
        assert "import { fieldLabel } from './fieldLabels.js';" in src, name
        assert src.count("const label = fieldLabel(key);") == 2, name
    for name in ("InfoPanel.js", "main.js", "FeatureSelector.js"):
        assert ".replace(/\\b\\w/g" not in _text(JS / name), name   # nobody humanizes on its own


@pytest.mark.skipif(not JSC.exists(), reason="JavaScriptCore's jsc is not available")
def test_field_label_in_jsc(tmp_path):
    driver = tmp_path / "labels.js"
    driver.write_text(
        "const src = read(arguments[0]).replace(/^export /gm, '');\n"
        "const fieldLabel = new Function(src + '\\nreturn fieldLabel;')();\n"
        "print(JSON.stringify(['volume_mm3', 'body_id', 'cell_count', 'size_voxels', 'constructor', 'toString']"
        ".map(k => fieldLabel(k))));\n",
        encoding="utf-8",
    )
    proc = subprocess.run([str(JSC), str(driver), "--", str(JS / "fieldLabels.js")],
                          capture_output=True, text=True, encoding="utf-8", timeout=60)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    # Known fields get their label; any other key is humanized; an Object.prototype name is not a known field.
    assert json.loads(proc.stdout) == [
        "Volume (mm³)", "Body ID", "Cell Count", "Size (voxels)", "Constructor", "ToString",
    ]
