"""2D viewer: line layers and the dataset properties panel (static checks on the JS and HTML text)."""

import re
import shutil
import subprocess
from pathlib import Path

import pytest

VIEWER = Path(__file__).resolve().parents[1] / "src" / "mudm_tools" / "viewers" / "viewer2d"
JS = VIEWER / "js"


def _text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def _function_body(src: str, signature: str) -> str:
    """The text of a top-level function from its signature to the closing brace at column 0."""
    start = src.index(signature)
    end = src.index("\n}\n", start)
    return src[start:end]


def test_line_style_has_no_fill():
    body = _function_body(_text(JS / "main.js"), "function getLayerStyle(layerDef)")
    m = re.search(r'if \(layerDef\.type === "line"\) \{\s*return \{(.*?)\};\s*\}', body, re.S)
    assert m, "getLayerStyle has no line branch"
    style = m.group(1)
    assert re.search(r"weight:\s*2\b", style)
    assert re.search(r"opacity:\s*0\.9\b", style)
    assert re.search(r"fill:\s*false\b", style)
    assert re.search(r"color:\s*layerDef\.color\b", style)
    assert re.search(r"interactive:\s*true\b", style)
    # the line branch comes before the polygon branch and the polygon and point shapes are unchanged
    assert body.index('"line"') < body.index('"polygon"')
    assert re.search(r'layerDef\.type === "polygon"\) \{\s*return \{\s*weight: 1,\s*color: layerDef\.color,\s*'
                     r"fillOpacity: 0,\s*fill: true,\s*opacity: 0\.8,", body)
    # a point keeps its fill; its radius and outline come from the point-size setting (outline 2 px at full size)
    assert "fillOpacity: 0.7," in body and "}, _pointSize(2));" in body


def test_feature_id_rule_keeps_cell_id_and_counter():
    """getFeatureId is as before the line work: cell_id, else a unique counter. No feature_id sharing, because
    VectorGrid keeps one entry per id per tile (shared ids would break restyleAll and the layer toggle)."""
    src = _text(JS / "main.js")
    m = re.search(r"getFeatureId: \(\(\) => \{(.*?)\}\)\(\),", src, re.S)
    assert m, "getFeatureId factory not found"
    body = m.group(1)
    assert "feature_id" not in body
    assert re.search(r"if \(f\.properties\.cell_id\) \{\s*return f\.properties\.layer_type \+ \"_\" \+ f\.properties\.cell_id;\s*\}", body)
    assert re.search(r'return "_pt_" \+ \(counter\+\+\);', body)


def test_line_hover_highlights_whole_feature():
    src = _text(JS / "main.js")
    assert re.search(r'import \{ matchingIds \} from "\./FeatureGroup\.js";', src)
    over = re.search(r'if \(def\.type === "line" && props\.feature_id != null\) \{\s*'
                     r"highlightLineFeature\(def, props\);\s*\}", src)
    assert over, "mouseover must call highlightLineFeature for line features with a feature_id"
    out = re.search(r'on\("mouseout", \(\) => \{.*?unhighlightLineFeature\(\);.*?\}\);', src, re.S)
    assert out, "mouseout must call unhighlightLineFeature"
    hl = _function_body(src, "function highlightLineFeature(def, props)")
    assert "vectorGridLayer._vectorTiles" in hl and "_features" in hl
    assert "matchingIds(idToProps, props.layer_type, props.feature_id)" in hl
    assert re.search(r"setFeatureStyle\(id, \{\s*weight: 4, opacity: 1, color: def\.color, fill: false, interactive: true,", hl)
    un = _function_body(src, "function unhighlightLineFeature()")
    assert "resetFeatureStyle(id)" in un
    # polygon highlight and its reset are untouched; the hover state is dropped on a dataset switch
    assert 'def.type === "polygon"' in src
    assert "vectorGridLayer.resetFeatureStyle(hoveredFeatureId)" in src
    assert "hoveredLineIds = [];" in _function_body(src, "async function loadDataset(datasetId)")


def test_line_parts_toggle_together():
    """Every part has its own id, so restyleAll (layer toggle) reaches all of them; the hidden-layer branch of
    the style function covers line layers like any other."""
    src = _text(JS / "main.js")
    style = _function_body(src, "function setupVectorLayer(datasetId, imageBounds, maxZoom)")
    assert re.search(r"if \(hiddenLayers\.has\(layerDef\.id\)\) \{\s*return \{ opacity: 0, fillOpacity: 0, radius: 0, weight: 0 \};", style)
    assert "feature_id" not in style.split("getFeatureId:")[1].split("})(),")[0]
    grp = _text(JS / "FeatureGroup.js")
    assert "export function matchingIds(idToProps, layerType, featureId)" in grp
    assert "document" not in grp and "window" not in grp


def test_descriptor_maps_properties():
    src = _text(JS / "descriptor.js")
    fn = _function_body(src, "export function tileModelToMetadata(tj)")
    assert re.search(r'tj\["mudm:properties"\]', fn)
    assert re.search(r"meta\.properties\s*=\s*tj\[\"mudm:properties\"\]", fn)
    # only an object is carried over
    assert re.search(r'typeof tj\["mudm:properties"\] === "object"', fn)
    # the view model passes it on, so a raw metadata.json `properties` reaches the panel too
    assert re.search(r"properties:\s*meta\.properties\b", src)


def test_panel_uses_text_content_only():
    src = _text(JS / "PropertiesPanel.js")
    assert "innerHTML" not in src
    assert "insertAdjacentHTML" not in src
    assert "outerHTML" not in src
    assert "document.write" not in src
    assert src.count("textContent") >= 3
    assert re.search(r"export function propertyRows\(properties\)", src)
    assert re.search(r"export const PropertiesPanel = \{", src)
    # propertyRows stays pure so node can import the module: no DOM at module level or inside it
    rows = _function_body(src, "export function propertyRows(properties)")
    assert "document" not in rows and "window" not in rows


def test_panel_markup():
    html = _text(VIEWER / "index.html")
    m = re.search(r'<div id="properties-panel"([^>]*)>(.*?)</div>\s*(?=<!--|<div|<script)', html, re.S)
    assert m, "#properties-panel not found"
    assert "hidden" in m.group(1).split()
    assert 'id="properties-content"' in html
    assert "#properties-panel" in _text(VIEWER / "css" / "style.css")
    assert re.search(r"\[hidden\]", _text(VIEWER / "css" / "style.css")), "hidden must win over display rules"


def test_cache_buster_bumped():
    html = _text(VIEWER / "leaflet.html")
    m = re.search(r'src="js/main\.js\?v=(\d+)"', html)
    assert m and int(m.group(1)) > 25
    css = re.search(r'href="css/style\.css\?v=(\d+)"', html)  # the stylesheet too: its panel placement changed
    assert css and int(css.group(1)) > 25


def _css_rule(css: str, selector: str) -> dict:
    """The declarations of the rule whose selector is exactly ``selector`` (comments dropped)."""
    css = re.sub(r"/\*.*?\*/", "", css, flags=re.S)
    m = re.search(r"(?m)^" + re.escape(selector) + r"\s*\{(.*?)\}", css, re.S)
    assert m, f"{selector} rule not found"
    return {k.strip(): v.strip() for k, v in (d.split(":", 1) for d in m.group(1).split(";") if ":" in d)}


def test_properties_panel_clear_of_feature_info():
    """Both panels sit at the left; the properties panel (top) must end above the Feature Info panel (bottom) for
    every window height, and start below Leaflet's zoom control."""
    css = _text(VIEWER / "css" / "style.css")
    props, info = _css_rule(css, "#properties-panel"), _css_rule(css, "#info-panel")
    assert props["position"] == info["position"] == "absolute" and props["left"] == info["left"] == "12px"
    assert re.search(r"\*\s*\{[^}]*box-sizing:\s*border-box", css), "max-height must include padding and border"
    top = float(re.fullmatch(r"(\d+)px", props["top"]).group(1))
    span = re.fullmatch(r"calc\((\d+)vh - (\d+)px\)", props["max-height"])
    assert span, props["max-height"]
    span_vh, less_px = float(span.group(1)), float(span.group(2))
    bottom = float(re.fullmatch(r"(\d+)px", info["bottom"]).group(1))
    info_vh = float(re.fullmatch(r"(\d+)vh", info["max-height"]).group(1))
    # properties end at most at top + span_vh*vh - less_px; Feature Info starts at least at 100vh - bottom - info_vh*vh
    assert span_vh + info_vh <= 100
    assert top - less_px + bottom < 0
    assert top >= 74  # Leaflet's zoom control ends at 74px at most (10px margin, 2 x 30px buttons, 2px borders)
    assert (top, span_vh, less_px) == (80, 55, 100)


def test_panel_cleared_on_dataset_switch():
    src = _text(JS / "main.js")
    assert re.search(r'import \{ PropertiesPanel(, propertyRows)? \} from "\./PropertiesPanel\.js";', src)
    body = _function_body(src, "async function loadDataset(datasetId)")
    clear = body.index("PropertiesPanel.clear()")
    show = body.index("PropertiesPanel.show(metadata.properties)")
    assert body.index("currentDatasetId = datasetId") < clear
    # cleared before the first await, so a switch never shows the old dataset's values while the new one loads
    assert clear < body.index("await loadDescriptor")
    assert clear < show
    assert re.search(r"if \(metadata\.properties\) PropertiesPanel\.show\(metadata\.properties\);", body)


def test_stale_descriptor_dropped_after_a_switch():
    """A descriptor that arrives after the user picked another dataset is dropped (load token), so the panel and the
    layers never show the previous dataset; also after the colormap's await, before the layers are built."""
    src = _text(JS / "main.js")
    assert re.search(r"^let datasetLoad = 0;", src, re.M)
    body = _function_body(src, "async function loadDataset(datasetId)")
    token = body.index("const load = ++datasetLoad;")
    awaited = body.index("const vm = await loadDescriptor(BASE_URL, datasetId);")
    guard = body.index("if (load !== datasetLoad) return;", awaited)
    assert body.index("currentDatasetId = datasetId") < token < awaited < guard
    # the guard is the first statement after the await (comments aside): nothing from the descriptor is used before it
    assert all(not line.strip() or line.strip().startswith("//") for line in body[awaited:guard].split("\n")[1:])
    assert guard < body.index("metadata = vm.meta") < body.index("PropertiesPanel.show(metadata.properties)")
    colormap = body.index("gene_colormap.json")
    assert colormap < body.index("if (load !== datasetLoad) return;", colormap) < body.index("const umPerPx")


def test_node_unit_tests():
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed")
    r = subprocess.run([node, "--test", str(JS / "PropertiesPanel.test.mjs"), str(JS / "FeatureGroup.test.mjs")],
                       capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stdout + r.stderr
