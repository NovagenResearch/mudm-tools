"""3D viewer, WebGPU renderer: static text checks that pin the wiring (no browser)."""

from __future__ import annotations

import re
from pathlib import Path

VIEWER = Path(__file__).resolve().parents[1] / "src" / "mudm_tools" / "viewers" / "viewer3d"
JS = VIEWER / "js"


def _text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def test_page_loads_boot_module():
    html = _text(VIEWER / "index.html")
    assert '<script type="module" src="js/boot.js"></script>' in html
    assert 'src="js/main.js"' not in html


def test_boot_versions_every_dynamic_import():
    boot = _text(JS / "boot.js")
    assert "import.meta.url" in boot
    calls = re.findall(r"\bimport\(\s*([^)]*)", boot)
    assert calls and all(c.startswith("withVersion(") for c in calls)
    assert "fallbackUrl(location.href)" in boot


def test_boot_does_not_touch_the_canvas():
    for name in ("boot.js", "GpuBootRules.js"):
        assert "getContext(" not in _text(JS / name)


def test_old_viewer_entry_untouched():
    assert "new THREE.WebGLRenderer({ canvas" in _text(JS / "main.js")


def _new_modules():
    return [p for p in JS.glob("*.js") if p.name == "boot.js" or p.name.startswith("Gpu")]


def test_every_worker_and_dynamic_import_is_versioned():
    for p in _new_modules():
        text = _text(p)
        for m in re.finditer(r"new\s+\w*Worker\w*\(\s*([^\n]*)", text):
            assert "withVersion(" in m.group(1), p.name
        for m in re.finditer(r"\bimport\(\s*([^)]*)", text):
            assert m.group(1).startswith("withVersion("), p.name


def test_worker_imports_only_vendored_files():
    specs = re.findall(r"""^\s*import\s[^'"]*['"]([^'"]+)['"]""", _text(JS / "GpuTileWorker.js"), re.M)
    assert specs and all(s.startswith("./vendor/") for s in specs)


def test_renderer_requests_no_limits_or_features():
    text = _text(JS / "GpuRenderer.js")
    assert "requiredLimits" not in text and "requiredFeatures" not in text


def test_new_viewer_uses_three_for_maths_only():
    banned = ("WebGLRenderer", "GLTFLoader", "DRACOLoader", "BatchedMesh", "new THREE.Scene(", "Material(")
    for p in _new_modules():
        text = _text(p)
        assert not [b for b in banned if b in text], p.name


def test_camera_uses_webgpu_clip_space():
    text = _text(JS / "GpuMain.js")
    assert "THREE.WebGPUCoordinateSystem" in text
    assert text.index("WebGPUCoordinateSystem") < text.index("updateProjectionMatrix()")


def test_fallback_on_device_loss_and_unsupported_tiles():
    text = _text(JS / "GpuMain.js")
    assert "onDeviceLost" in text and "onUnsupported" in text and "fallbackUrl(location.href)" in text


def test_tile_load_hooks_exposed():
    text = _text(JS / "GpuMain.js")
    assert "window._tileLoadCounter" in text and "window._tileLoadIndicator" in text


def test_info_panel_reuses_the_card_rules():
    text = _text(JS / "GpuInfoPanel.js")
    assert "extends InfoPanel" in text and "_showPanel(" in text
    assert "Raycaster" not in text and "innerHTML" not in text


def test_no_cpu_raycast_in_new_viewer():
    for p in _new_modules():
        assert "Raycaster" not in _text(p), p.name


def test_hover_does_not_pick_while_dragging():
    text = _text(JS / "GpuMain.js")
    assert "controls.addEventListener('start'" in text and "controls.addEventListener('end'" in text
    assert "lastPickMs" in text


def test_slice_panel_reused_unchanged():
    text = _text(JS / "GpuMain.js")
    assert "new SlicePlanePanel(" in text and "clipPlane" in text and "helperMesh" in text


def test_shaders_cover_every_primitive_and_the_slice_plane():
    r = _text(JS / "GpuRenderer.js")
    assert "'line-list'" in r and "'point-list'" in r and "'triangle-list'" in r
    assert "depthWriteEnabled: false" in r and "'one-minus-src-alpha'" in r
    assert _text(JS / "GpuShaders.js").count("discard") >= 2      # colour and pick


def test_smooth_reads_the_url_parameter():
    assert "get('smooth') === '1'" in _text(JS / "GpuMain.js")


def test_overview_shares_the_device():
    text = _text(JS / "GpuOverviewPanel.js")
    assert "createView(" in text and "overview/overview.json" in text
    assert "requestAdapter" not in text and "requestDevice" not in text and "getContext('webgl" not in text


def test_overview_has_the_old_public_surface():
    text = _text(JS / "GpuOverviewPanel.js")
    for name in ("initDOM()", "setBounds(", "setAxisPair(", "setRing(", "setSelectedFeatures(",
                 "setFeatureIndex(", "loadTiles()", "loadPosters()", "render()", "resize()"):
        assert name in text, name


def test_only_one_device_is_ever_requested():
    hits = [p.name for p in _new_modules() if "requestDevice(" in _text(p)]
    assert hits == ["GpuRenderer.js"]


def test_main_view_framing_comes_from_the_overview():
    text = _text(JS / "GpuMain.js")
    assert "new GpuOverviewPanel(" in text and "overviewPanel._computeSelectionBox()" in text
    assert "defaultSelectionBox" not in text
    assert "new GpuAxisGizmo(" in text and "axisGizmo.render(camera)" in text


def test_gizmo_draws_without_the_gpu():
    text = _text(JS / "GpuAxisGizmo.js")
    assert "getContext('2d')" in text and "pointerEvents" in text
    assert "getContext('webgpu')" not in text and "createView(" not in text


PARITY = [
    "get('select') === 'all'", "selectAllVisible()", "get('smooth') === '1'",
    "mudm-section-", "case 'r'", "case 'a'", "case 'escape'", "case 's'", "case 'f'",
    "window._tileLoadCounter", "window._tileLoadIndicator", "updateAttribution(",
    "stat-loaded", "stat-visible", "stat-memory", "stat-fps", "gpu-budget-slider", "zoom-slider",
    "opacity-slider", "screenshot-btn", "overview-ring-slider", "datasetUrl(", "needsOldViewer(",
]


def test_new_viewer_parity_wiring():
    text = _text(JS / "GpuMain.js")
    missing = [p for p in PARITY if p not in text]
    assert not missing, missing


def test_colour_by_is_a_copy_not_an_edit():
    assert "populateColorByDropdown" in _text(JS / "GpuColorBy.js")
    assert "function populateColorByDropdown" in _text(JS / "main.js")


def test_bench_hook():
    text = _text(JS / "GpuMain.js")
    for name in ("_viewerBench", "tileLoads", "lastRecolorMs", "longTasks", "spin", "new WheelEvent("):
        assert name in text, name


def test_overview_forgets_a_dataset_without_tiles():
    assert "overviewPanel.clearDataset()" in _text(JS / "GpuMain.js")
    assert "clearDataset() {" in _text(JS / "GpuOverviewPanel.js")


def test_webgpu_is_the_default():
    assert re.search(r"DEFAULT_RENDERER\s*=\s*'webgpu'", _text(JS / "GpuBootRules.js"))


def test_boot_bounds_the_adapter_wait():
    boot = _text(JS / "boot.js")
    assert re.search(r"withTimeout\(\s*navigator\.gpu\.requestAdapter\(\)", boot)
    assert "await navigator.gpu.requestAdapter()" not in boot


def _call_first_args(text: str, pattern: str) -> list[str]:
    """The first argument of every call whose callee and opening bracket match `pattern` (read by bracket depth)."""
    args = []
    for m in re.finditer(pattern, text):
        i = start = m.end()
        depth = 1
        while i < len(text) and depth:
            ch = text[i]
            if ch in "([{":
                depth += 1
            elif ch in ")]}":
                depth -= 1
            elif ch == "," and depth == 1:
                break
            i += 1
        args.append(text[start:i])
    return args


def test_worker_constructor_call_is_versioned():
    args = _call_first_args(_text(JS / "GpuTileLoader.js"), r"new\s+(?:this\.)?\w*Worker\w*\(")
    assert args, "GpuTileLoader.js constructs no worker"
    for arg in args:
        assert "withVersion('./GpuTileWorker.js'" in arg, arg


def test_the_legend_is_in_the_colour_by_section_and_the_ramp_is_the_common_one():
    html = _text(VIEWER / "index.html")
    assert html.count('id="color-legend"') == 1
    section = html[html.index('data-section="color-by"') :]
    section = section[: section.index("</details>")]
    assert 'id="color-legend" class="color-legend"' in section
    # it is part of the sidebar: neither renderer moves it when the sidebar folds
    assert "'color-legend'" not in _text(JS / "GpuMain.js")
    assert "colorLegend.style.left" not in _text(JS / "main.js")
    # numbers are coloured on the ramp the 2D viewer uses too
    for name in ("main.js", "GpuColorBy.js"):
        text = _text(JS / name)
        assert "import { rampHex } from './ValueRamp.js';" in text, name
        assert "function _rampColor(t) { return rampHex(t); }" in text, name
