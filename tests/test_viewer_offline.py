"""The packaged 3D viewer must run without internet: no remote code URLs."""

import hashlib
import json
import re
from pathlib import Path

import pytest

VIEWER = Path(__file__).resolve().parents[1] / "src" / "mudm_tools" / "viewers" / "viewer3d"
JS = VIEWER / "js"
VENDOR = JS / "vendor"
ADDONS = VENDOR / "three" / "examples" / "jsm"


def _importmap() -> dict:
    html = (VIEWER / "index.html").read_text(encoding="utf-8")
    m = re.search(r'<script type="importmap">(.*?)</script>', html, re.S)
    assert m, "import map not found in index.html"
    return json.loads(m.group(1))["imports"]


def _app_js():
    return [p for p in JS.rglob("*.js") if VENDOR not in p.parents]


def test_importmap_targets_exist():
    for name, target in _importmap().items():
        assert not target.startswith("http"), f"{name} is remote: {target}"
        assert (VIEWER / target).exists(), f"{name} -> {target} missing"


def test_no_remote_code_urls():
    html = (VIEWER / "index.html").read_text(encoding="utf-8")
    assert not re.findall(r'\b(?:src|href)\s*=\s*["\']https?:', html)
    assert not [v for v in _importmap().values() if v.startswith("http")]
    pats = [
        r"""from\s+['"]https?://""",
        r"""import\(\s*['"]https?://""",
        r"""setDecoderPath\(\s*['"]https?://""",
    ]
    for p in _app_js():
        text = p.read_text(encoding="utf-8")
        for pat in pats:
            assert not re.search(pat, text), f"{p.name} matches {pat}"


def test_addon_imports_resolve():
    specs = set()
    for p in JS.glob("*.js"):
        specs.update(re.findall(r"""['"]three/addons/([^'"]+)['"]""", p.read_text(encoding="utf-8")))
    assert specs, "no three/addons imports found"
    for s in specs:
        assert (ADDONS / s).is_file(), f"missing vendored add-on {s}"


def test_draco_decoder_vendored():
    assert (VENDOR / "draco" / "draco_decoder.wasm").is_file()
    assert (VENDOR / "draco" / "draco_wasm_wrapper.js").is_file()
    for p in (JS / "TileManager.js", JS / "OverviewPanel.js"):
        assert "./js/vendor/draco/" in p.read_text(encoding="utf-8")


def test_manifest_hashes():
    manifest = json.loads((VENDOR / "MANIFEST.json").read_text(encoding="utf-8"))
    assert manifest
    for rel, digest in manifest.items():
        f = VENDOR / rel
        assert f.is_file(), f"{rel} missing"
        assert hashlib.sha256(f.read_bytes()).hexdigest() == digest, rel


def test_smooth_shading_wired():
    tm = (JS / "TileManager.js").read_text(encoding="utf-8")
    main = (JS / "main.js").read_text(encoding="utf-8")
    assert "computeVertexNormals" in tm
    assert "flatShading = false" in tm
    assert "VIEW_PARAMS.get('smooth')" in main


def test_attribution_label_present_and_hidden_by_default():
    html = (VIEWER / "index.html").read_text(encoding="utf-8")
    assert re.search(r'<div id="attribution"[^>]*\bhidden\b', html)
    main = (JS / "main.js").read_text(encoding="utf-8")
    assert "function updateAttribution" in main
    assert "descriptor?.attribution" in main
    # the string comes from a file on disk: textContent only, never innerHTML
    assert "attributionEl.textContent" in main
    assert "attributionEl.innerHTML" not in main
    # screenshot wraps the text instead of cutting it off; refreshed on init and pyramid switch
    assert "function wrapText" in main
    shot = main[main.index("function takeScreenshot"):]
    assert "wrapText(ctx" in shot
    assert main.count("updateAttribution();") >= 2  # calls only; the definition has no semicolon


def test_select_and_click_wiring():
    main = (JS / "main.js").read_text(encoding="utf-8")
    fs = (JS / "FeatureSelector.js").read_text(encoding="utf-8")
    info = (JS / "InfoPanel.js").read_text(encoding="utf-8")
    assert "VIEW_PARAMS.get('select') === 'all'" in main
    # public method defined, called from both init and loadPyramid, after resetCamera()
    assert re.search(r"^\s+selectAllVisible\(\)\s*\{", fs, re.M)
    assert main.count("featureSelector.selectAllVisible()") >= 2
    for name in ("async function loadPyramid", "async function init"):
        body = main[main.index(name):]
        assert body.index("resetCamera();") < body.index("featureSelector.selectAllVisible()")
    # card de-duplication
    assert "if (key === 'color') continue;" in info
    assert "color-swatch" not in info
    assert "key === 'name' && val === title" in info
    assert "key === 'acronym' && val === title" in info
    # drag vs click
    assert "'pointerdown'" in info
    assert "> 4" in info
