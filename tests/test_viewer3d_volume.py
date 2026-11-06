"""3D viewer: the volume layer and its panel (static checks on the JS and HTML text)."""

import re
from pathlib import Path

VIEWER = Path(__file__).resolve().parents[1] / "src" / "mudm_tools" / "viewers" / "viewer3d"
JS = VIEWER / "js"


def _text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def _function_body(src: str, signature: str) -> str:
    """The text of a top-level function from its signature to the closing brace at column 0."""
    start = src.index(signature)
    end = src.index("\n}\n", start)
    return src[start:end]


def _method_body(src: str, signature: str) -> str:
    """The text of a class method from its signature to the closing brace at four spaces of indent."""
    start = src.index(signature)
    end = src.index("\n    }\n", start)
    return src[start:end]


def test_volume_modules_exist_and_are_imported():
    # main.js draws its volumes through the set (several per dataset); the set imports the layer.
    for name in ("VolumeLayer.js", "VolumeSet.js", "VolumePanel.js"):
        assert (JS / name).is_file()
    main = _text(JS / "main.js")
    assert "from './VolumeSet.js'" in main and "from './VolumePanel.js'" in main
    assert "from './VolumeLayer.js'" in _text(JS / "VolumeSet.js")


def test_volume_only_dataset_and_descriptor_name():
    body = _method_body(_text(JS / "TileManager.js"), "async init(featuresData = null, descriptorName = null)")
    assert body.index("descriptorName") < body.index("'tilejson.json'") < body.index("'tilejson3d.json'")
    assert "this.volumeAsset" in body and "this.root = null" in body
    # Every volume asset, in descriptor order; a dataset with any of them and no tileset.json is volume-only.
    assert "this.volumeAssets = " in body and "this.volumeAssets.length > 0" in body
    assert _text(JS / "main.js").count('features: []') >= 2   # both load paths tolerate a missing features.json


def test_volume_layer_contract():
    # The mesh contract (not pickable, drawn after the tiles, far faces, no depth writes, the shader's own
    # clip plane) moved from VolumeLayer.js to VolumeSet.js: since T13 the set owns the one mesh and shader.
    layer = _text(JS / "VolumeLayer.js")
    for word in ("DecompressionStream", "Data3DTexture"):
        assert word in layer
    src = _text(JS / "VolumeSet.js")
    for word in ("raycast = () => {}", "renderOrder = 10", "THREE.BackSide", "depthWrite = false",
                 "depthTest = false", "uniform int mode", "uniform vec4 clip"):
        assert word in src
    assert "clipping_planes" not in src and "clipping_planes" not in layer   # the shader does its own clipping


def test_volume_rays_stop_at_opaque_meshes():
    """Meshes inside volumes: the box mesh's onBeforeRender renders the scene once more without the box into a
    render target with a depth texture, and the shader ends each ray at that depth, carried back to world through the
    camera's clip -> world matrix; the box's own depth test is off (with it on, an opaque mesh in front of a far face
    dropped the whole ray, so meshes looked pasted on top). Meshes made transparent are drawn after the box and blend
    over the volume (before, drawn first and painted over, they vanished)."""
    src = _text(JS / "VolumeSet.js")
    pre = _method_body(src, "_renderDepth(renderer, scene, camera) {")
    for word in ("new THREE.WebGLRenderTarget(", "new THREE.DepthTexture(", "renderer.getDrawingBufferSize(",
                 "this._depthTarget.setSize(width, height)", "mesh.visible = false;", "renderer.render(scene, camera);",
                 "renderer.autoClear = autoClear;", "renderer.setRenderTarget(target);", "mesh.visible = visible;",
                 "} finally {", "u.depthNear.value = camera.near;", "u.depthFar.value = camera.far;",
                 "camera.getWorldDirection(u.viewDir.value);", "u.occlude.value = true;"):
        assert word in pre
    assert pre.index("renderer.setRenderTarget(this._depthTarget);") < pre.index("renderer.render(scene, camera);")
    assert pre.index("renderer.render(scene, camera);") < pre.index("renderer.setRenderTarget(target);")
    # No pass (and no framebuffer switch) while nothing visible writes depth: a volume alone, or only half-transparent meshes.
    assert "scene.traverseVisible(o => { if (o !== mesh && o.material?.depthWrite) occluders = true; });" in pre
    assert pre.index("if (!occluders) {") < pre.index("new THREE.WebGLRenderTarget(")
    assert "mesh.onBeforeRender = (renderer, scene, camera) => this._renderDepth(renderer, scene, camera);" in src
    remove = _method_body(src, "_removeMesh() {")
    for word in ("this._depthTarget?.dispose();", "this._depthTarget = null;", "this._uniforms.sceneDepth.value = null;",
                 "this._uniforms.occlude.value = false;"):
        assert word in remove
    assert "setDepthOcclusion(on) {" in src
    # The shader: the pre-pass's depth at the fragment's own pixel (from its clip position), as the view depth behind it
    # (the projection's near and far; no cancellation as d nears 1), one depth step short, ends the march.
    for word in ("uniform sampler2D sceneDepth;", "uniform float depthNear;", "uniform float depthFar;",
                 "uniform vec3 viewDir;", "uniform bool occlude;", "vClip = gl_Position;",
                 "vec2 uv = vClip.xy / vClip.w * 0.5 + 0.5;", "float d = texture(sceneDepth, uv).r;", "if (d < 1.0) {",
                 "d = max(d - 1.0 / 16777215.0, 0.0);",
                 "float zv = depthNear * depthFar / (depthNear + (1.0 - d) * (depthFar - depthNear));",
                 "tEnd = min(tEnd, zv / dot(rd, viewDir));"):
        assert word in src
    assert "invViewProj" not in src
    assert src.index("tEnd = min(tEnd, zv / dot(rd, viewDir));") < src.index("if (tStart >= tEnd) discard;")
    # Half-transparent meshes are drawn after the box (renderOrder 10) and blend over the volume.
    tm = _text(JS / "TileManager.js")
    assert "const TRANSPARENT_RENDER_ORDER = 20;" in tm
    body = _method_body(tm, "setOpacity(o) {")
    assert "const order = transparent ? TRANSPARENT_RENDER_ORDER : 0;" in body
    assert "batch.renderOrder = order;" in body and "c.renderOrder = order;" in body
    assert "batch.renderOrder = this._opacity < 1 ? TRANSPARENT_RENDER_ORDER : 0;" in tm


def test_panel_controls():
    src = _text(JS / "VolumePanel.js")
    for word in ("channel", "mode", "ramp", "opacity"):
        assert word in src
    assert 'id="volume-panel"' in _text(VIEWER / "index.html")


def test_overview_grids_on_the_tiles_box():
    """The overview grids like TileManager does, on the tiles' root box; the volume's box only when there are
    no tiles. Framing and the slice plane keep the union, so the volume stays framed and cuttable."""
    main = _text(JS / "main.js")
    for signature in ("async function loadPyramid(pyramid)", "async function init()"):
        body = _function_body(main, signature)
        assert "const overviewBounds = tileManager.root?.box3 ?? volumeSet.box3;" in body
        assert "overviewPanel.setBounds(overviewBounds, tileManager.maxZoom, baseUrl)" in body
        assert "sceneBounds()" not in body
    reset = _function_body(main, "function resetCamera()")
    assert "const box = sceneBounds();" in reset and "slicePlanePanel.updateBounds(box);" in reset


def test_channel_overlay_contract():
    # The slot arrays and the visible cap moved from VolumeLayer.js to VolumeSet.js (T13: one shader for every
    # volume, so the cap is scene-wide, and channelCount became slotCount; since T14 the cap is the GPU's
    # texture-unit count, this.maxSlots, and the shader is generated for it); tint and opacity stay per layer.
    src = _text(JS / "VolumeSet.js")
    for word in ("this.maxSlots", "uniform sampler3D volumes[${n}]", "uniform vec3 tints[${n}]",
                 "uniform float opacities[${n}]", "uniform int slotCount", "setChannelVisible(layer, name, on)"):
        assert word in src
    layer = _text(JS / "VolumeLayer.js")
    for word in ("setChannelTint", "setChannelOpacity"):
        assert word in layer
    assert "this.set.setChannelVisible(layer, channel.name," in _text(JS / "VolumePanel.js")


def test_panel_has_channel_rows():
    src = _text(JS / "VolumePanel.js")
    for word in ('type="checkbox"', "swatch", 'type="range"', "palette"):
        assert word in src
    assert "<select" not in src.split("mode")[0]   # no channel select before the mode control


def test_volume_set_contract():
    """One VolumeLayer per volume asset: loaded together, an href starting with '/' used as it is, the
    union box, the clip plane and the display controls in the set's one shader, every layer disposed."""
    src = _text(JS / "VolumeSet.js")
    assert "export class VolumeSet" in src
    assert "href.startsWith('/')" in src or 'href.startsWith("/")' in src
    for word in ("Promise.all", "new VolumeLayer(", "get layers()", "get box3()", "setClipPlane(plane)",
                 "setMode(", "setRamp(", "setOpacity(", "dispose()", "this._token"):
        assert word in src
    assert "this.volumeAssets" in _text(JS / "TileManager.js")
    # Only the first volume fetches a channel at load; the layer's default stays eager (one volume as before).
    assert "{ eager: index === 0, paletteOffset: index }" in src
    assert "{ eager = true, paletteOffset = 0, levelBudgetBytes" in _text(JS / "VolumeLayer.js")
    assert "PALETTE[(paletteOffset + i) % PALETTE.length]" in _text(JS / "VolumeLayer.js")


def test_main_uses_the_volume_set():
    main = _text(JS / "main.js")
    assert "new VolumeSet(scene" in main and "volumeSet.box3" in main
    assert "volumeLayer" not in main   # the single layer is gone: framing, overview and clipping use the set
    load = _function_body(main, "async function loadVolume(baseUrl)")
    assert ("volumeSet.load(baseUrl, tileManager.volumeAssets, tileManager.descriptor, "
            "{ legacy: tileManager.volumeLegacy })") in load
    assert "volumeSet.setClipPlane(" in main
    assert "const volumeBox = volumeSet.box3;" in _function_body(main, "function sceneBounds()")


def test_panel_groups_rows_per_layer():
    """A header per volume (its title, through textContent), then that volume's channel rows; one mode,
    ramp and opacity control for the whole set."""
    src = _text(JS / "VolumePanel.js")
    assert "constructor(container, set, requestRender)" in src
    show = _method_body(src, "show() {")
    assert "this.set.layers" in show and "volume-layer-title" in show and ".textContent = title" in show
    assert "this._channelRow(layer, channel)" in show
    for word in ("this.set.setMode(", "this.set.setRamp(", "this.set.setOpacity("):
        assert word in show


def test_sidebar_sections_fold():
    """T24: every sidebar block is a details element with its heading as the summary, its open state remembered
    per section (localStorage, as the background is; Volume and Slice plane open by default); the mesh sections
    hide on a dataset without mesh tiles; the volume panel is such a section (no fixed height cap: the sidebar
    scrolls) with its controls first and a folding group per volume, open while a channel of it shows."""
    html = _text(VIEWER / "index.html")
    for section in ("feature-section", "color-by-controls", "opacity-controls", "bg-controls", "slice-section", "volume-panel", "lod-controls"):
        assert re.search(r'<details class="section" id="%s" data-section="[a-z-]+"' % section, html), section
    for summary in ("Features", "Color by", "Opacity", "Background", "Slice plane", "Zoom level"):
        assert f"<summary>{summary}</summary>" in html, summary
    assert "details.section > summary" in html and "details.section[hidden] { display: none; }" in html
    assert "#feature-section[hidden] { display: none; }" in html   # the id rule's display: flex would outweigh the attribute
    assert ".volume-group > summary" in html and ".volume-channel {" in html
    assert re.search(r"#volume-panel\s*\{", html) is None   # no height cap of its own
    sidebar = re.search(r"#sidebar\s*\{([^}]*)\}", html).group(1)
    assert "overflow-y: auto" in sidebar
    main = _text(JS / "main.js")
    assert "const SECTION_DEFAULT_OPEN = new Set(['volume', 'slice']);" in main
    assert "localStorage.getItem(key)" in main and "`mudm-section-${section.dataset.section}`" in main
    assert main.count("showSectionsFor(!!tileManager.root);") == 2
    assert "'feature-section', 'color-by-controls', 'opacity-controls', 'lod-controls'" in main
    assert "'Slice Plane'" not in _text(JS / "SlicePlanePanel.js")   # the section's summary is the heading
    panel = _text(JS / "VolumePanel.js")
    show = _method_body(panel, "show() {")
    assert "document.createElement('summary')" in show and "group.className = 'volume-group'" in show
    assert "group.open = layer.channels.some(c => c.visible);" in show
    assert show.index("this._select('Mode'") < show.index("'volume-group'")   # the controls before the groups
    channel_row = _method_body(panel, "_channelRow(layer, channel) {")
    assert "row.className = 'volume-channel';" in channel_row and "return row;" in channel_row
    assert "row.title = channel.name;" in channel_row and "name.title = channel.name;" in channel_row   # the full name on hover


def test_one_ray_through_all_volumes():
    """T13: one mesh over the union box and one GLSL3 ray march that samples every visible (volume, channel)
    slot through its own inverse affine, so the renderer has no per-volume meshes to sort (the flicker).
    Fix round 1: each slot brings its own step (stepLen) and its own span on the ray, so the union box is
    only the raster proxy and its boxMin/boxMax uniforms are gone; the cap is the GPU's texture-unit count (T14)."""
    src = _text(JS / "VolumeSet.js")
    assert "function fragmentShader(n)" in src
    for word in ("uniform mat4 toIndex[${n}]", "uniform vec3 dims[${n}]", "uniform float stepLen[${n}]",
                 "uniform int slotCount", "new THREE.ShaderMaterial(", "THREE.GLSL3", "new THREE.Mesh(",
                 "new THREE.BoxGeometry("):
        assert word in src
    # Every slot's sampler is read by its literal index: one generated line per slot, for the slots whose span holds t (T22).
    assert "if (slotCount > ${i} && tp >= spans[${i}].x && tp <= spans[${i}].y) v[${i}] = sampleSlot(volumes[${i}], toIndex[${i}], dims[${i}], p, hit)" in src
    layer = _text(JS / "VolumeLayer.js")
    assert "ShaderMaterial" not in layer
    assert "new THREE.Mesh" not in layer
    assert "from './VolumeSet.js'" in _text(JS / "main.js")
    main = _text(JS / "main.js")
    assert "new VolumeSet(scene, {" in main
    assert "maxSlots: renderer.capabilities.maxTextures - 2" in main and "max3DTextureSize:" in main   # one unit for the atlas, one for the depth pre-pass
    panel = _text(JS / "VolumePanel.js")
    assert "this.set.maxSlots" in panel and "MAX_SLOTS" not in panel


def test_ray_step_follows_the_shown_levels_voxels():
    """T20: a slot's sample step is SAMPLE_VOXELS (0.5) of the smallest voxel extent of the level in its texture
    (affineOf), the march steps at the finest sample step of the volumes it crosses, and the ramp's alpha is still
    corrected to the reference step stepLen (the full-resolution diagonal / STEPS), so a volume's look does not
    change with the level shown. A fixed diagonal / 256 step was two to three voxels for an MRI series and drew
    bands along the sampling shells through anything one or two voxels thick."""
    src = _text(JS / "VolumeSet.js")
    assert "const SAMPLE_VOXELS = 0.5;" in src
    assert "uniform float sampleLen[${n}]" in src and "uniform float stepLen[${n}]" in src
    assert "finest = min(finest, coarse ? stepLen[s] : sampleLen[s]);" in src   # the sample step at rest (T21: coarse while moving)
    assert "finest = min(finest, stepLen[s]);" not in src
    assert "a = 1.0 - pow(max(1.0 - a, 0.0), delta / stepLen[c]);" in src
    assert "function sampleLength(layer, name)" in src
    body = src[src.index("function sampleLength(layer, name)"):]
    body = body[:body.index("\n}\n")]
    assert "layer.affineOf(name)" in body and "SAMPLE_VOXELS * Math.min(" in body
    assert "u.sampleLen.value[i] = sampleLength(s.layer, s.name);" in src
    assert "u.stepLen.value[i] = stepLength(s.layer);" in src
    assert "sampleLen: { value: new Array(this.maxSlots).fill(1) }" in src


def test_volumes_step_coarse_while_the_camera_moves():
    """T21: the fine sample step costs up to four times the samples per ray, which lagged the orbit on real
    sessions; while the camera moves (the controls' start..end and the damping after, controls.update() true)
    the march steps at the reference steps (coarse), and the frame after the motion settles is drawn fine."""
    src = _text(JS / "VolumeSet.js")
    assert "uniform bool coarse;" in src
    assert "finest = min(finest, coarse ? stepLen[s] : sampleLen[s]);" in src
    assert "coarse: { value: false }" in src
    assert "setCoarse(on) {" in src and "this._uniforms.coarse.value = this.coarse;" in src
    main = _text(JS / "main.js")
    assert "controls.addEventListener('start', () => { _interacting = true; });" in main
    assert "controls.addEventListener('end', () => { _interacting = false; });" in main
    loop = main[main.index("function animate() {"):]
    assert "const coarse = _interacting || moved;" in loop
    assert "volumeSet.setCoarse(coarse);" in loop
    assert "if (!coarse) needsRender = true;" in loop


def test_empty_bricks_are_skipped():
    """T22: the layer hands out the occupancy of the level in a channel's texture, the maximum of each eight-voxel
    cell of its bytes, computed once per texture and again after a refill (occupancyOf, cellMaxima); the set packs
    the shown slots' grids, dilated by one cell, into one nearest-filtered atlas with per-slot offsets and cell
    sizes; the march checks it once per cell it enters, and where every slot's cell is at or below the ramp low it
    reads nothing and jumps to the nearest exit of those cells; setEmptySkipping(false) turns it off. The first
    cut keyed the grid on whole bricks, which skipped nothing on a body-filling volume once dilated."""
    layer = _text(JS / "VolumeLayer.js")
    assert "const OCC_CELL = 8;" in layer
    assert "export function cellMaxima(bytes, [nx, ny, nz], c)" in layer
    body = layer[layer.index("occupancyOf(name) {"):]
    body = body[:body.index("\n    }\n")]
    assert "cellMaxima(texture.image.data, this.dimsOf(name), OCC_CELL)" in body and "cached.texture === texture" in body
    assert layer.count("this._occupancy.delete(name)") == 2   # a refill, a new level
    src = _text(JS / "VolumeSet.js")
    for word in ("uniform sampler3D occ;", "uniform int occOffset[${n}];", "uniform vec3 occCell[${n}];", "uniform bool skipEmpty;",
                 "if (skipEmpty && tp >= tCheck) {", "texelFetch(occ, ivec3(int(cell.x), int(cell.y), occOffset[s] + int(cell.z)), 0).r",
                 "if (m > (mode == 0 ? max(lo, maxV[s]) : lo)) need = true;", "if (!need && exit < 1e29) {",
                 "t = max(t, tp + delta * ceil((exit + 1e-3 * delta) / delta));", "const SKIP_SHARE = 0.2;", "_applySkip() {",
                 "on = empty / this._occCells >= SKIP_SHARE;",
                 "tCheck = tp + exit;", "if (tp < spans[s].x || tp > spans[s].y) continue;", "if (g <= 0.0) continue;",
                 "function dilate(max, [gx, gy, gd])", "function atlasTexture(data, width, height, depth)",
                 "THREE.NearestFilter", "_packOccupancy(shown", "s.layer.occupancyOf(s.name)", "max: dilate(occ.max, occ.grid)",
                 "max: new Uint8Array([255])", "setEmptySkipping(on) {", "skipEmpty: { value: true }"):
        assert word in src, word
    main = _text(JS / "main.js")
    assert "maxSlots: renderer.capabilities.maxTextures - 2" in main   # the atlas and the depth pre-pass take one unit each


def test_raster_zoom_slider_shows_another_level():
    """T23: the panel's "Raster zoom" slider (0..the volumes' finest zoom) re-assembles every shown channel at the
    chosen level (VolumeSet.setZoom -> VolumeLayer.setZoom, each volume clamped to its own max_zoom); a level
    that lands after a newer request is dropped. A check control: the level chosen at load is the finest that
    fits the GPU, and nothing re-chooses it with the camera."""
    layer = _text(JS / "VolumeLayer.js")
    assert "setZoom(zoom) {" in layer and "if (zoom !== this.zoom) return;" in layer
    body = layer[layer.index("setZoom(zoom) {"):]
    body = body[:body.index("\n    }\n")]
    assert "Math.max(0, Math.min(this.maxZoom, Math.round(zoom)))" in body and "this._assembleLevel(name, z)" in body
    src = _text(JS / "VolumeSet.js")
    assert "get maxZoom() {" in src and "get zoom() {" in src and "setZoom(zoom) {" in src
    assert "for (const layer of this._layers) layer.setZoom(zoom);" in src
    panel = _text(JS / "VolumePanel.js")
    assert "this._levelSlider('Raster zoom', this.set.zoom, this.set.maxZoom)" in panel
    assert "this.set.setZoom(parseInt(zoom.value, 10));" in panel


def test_tile_manager_selects_bricks_assets():
    src = _text(JS / "TileManager.js")
    assert "a.role === 'raster'" in src and "application/vnd.mudm.volume-bricks" in src
    assert "volumeLegacy" in src and "a.role === 'volume'" in src


def test_volume_layer_loads_bricks():
    src = _text(JS / "VolumeLayer.js")
    for word in ("function chooseZoom(", "function levelSize(", "function levelMatrix(", "levelBudgetBytes", "max3DTextureSize",
                 "DecompressionStream('gzip')", "range.bin", "dimsOf(name)", "affineOf(name)", "volume_size_vx", "max_zoom",
                 "tile_size", "'mudm:range'", "'mudm:window'", "has the wrong size", "_assembleLevel("):
        assert word in src, word
    assert "volume.json" not in src and "info.dims" not in src
    body = _function_body(src, "function chooseZoom(")
    assert "return 0" in body            # the floor: zoom 0 always loads
    assembly = _method_body(src, "async _assembleLevel(")   # the method itself, not setZoom's calls (T23)
    assert "Math.max(1, this.skipBelow)" in assembly   # bricks with max 0 always skipped (below any floor)
    assert "const IN_FLIGHT = 6;" in src and ": zoom ${zoom} of ${this.maxZoom}" in src


def test_volume_set_groups_and_refuses_legacy():
    src = _text(JS / "VolumeSet.js")
    assert "'mudm:volume'" in src and "transformationMatrix" in src
    assert "the dataset uses the flat volume sidecar; re-import it with the tiled writer" in src
    assert "levelBudgetBytes = 134217728" in src and "max3DTextureSize = 2048" in src
    pack = _method_body(src, "_pack()")
    assert "affineOf(s.name)" in pack and "dimsOf(s.name)" in pack and "info.dims" not in pack


def test_main_passes_gpu_limits_and_shows_errors():
    src = _text(JS / "main.js")
    assert "gl.getParameter(gl.MAX_3D_TEXTURE_SIZE)" in src
    assert "tileManager.volumeAssets.length > 0 || tileManager.volumeLegacy" in src and "volumePanel.showError(" in src
    assert "volumeSet.onChange = requestRender" in src
    assert "volumeBudget" in src and "levelBudgetBytes" in src


def test_panel_show_error():
    assert "showError(message)" in _text(JS / "VolumePanel.js")


def test_volume_layer_skips_below_the_floor_and_refills():
    src = _text(JS / "VolumeLayer.js")
    for word in ("skipBelow", "setSkipBelow(value)", "_refill(name)", "Math.max(1, this.skipBelow)", "needsUpdate = true",
                 "bricks refilled", "refill of"):
        assert word in src, word
    assembly = _method_body(src, "async _assembleLevel(")   # the method itself, not setZoom's calls (T23)
    assert "skipBelow" in assembly and "> 0" not in assembly.split("todo.push")[0].split("ranges[")[-1]


def test_volume_set_derives_the_floor_from_the_ramp():
    src = _text(JS / "VolumeSet.js")
    assert "MIP_FLOOR" not in src and "Math.floor(this.ramp[0] * 255) + 1" in src
    assert "this._applyFloor()" in _method_body(src, "setRamp(lo, hi) {")
    assert "setSkipBelow(this._floor())" in src


def test_volume_layer_reads_shards_by_byte_ranges():
    src = _text(JS / "VolumeLayer.js")
    assert "export const SHARD_MEDIA_TYPE = 'application/vnd.mudm.volume-shard';" in src
    assert "const RUN_BYTES = 8 * 1024 * 1024;" in src and "const SKIP_FETCH_BYTES = 4096;" in src
    assert "_fetchDirectory(" in src and "_fetchRange" not in src
    directory = _method_body(src, "async _fetchDirectory(")
    assert "Range: `bytes=0-${24 + 14 * n - 1}`" in directory
    assert "resp.status !== 206" in directory and "range requests not supported" in directory
    assert "has the wrong grid" in directory and "range.bin" in directory
    fetch_into = _method_body(src, "async _fetchInto(")
    assert "Range: `bytes=${start}-${end}`" in fetch_into
    assert "status !== 206" in fetch_into and "range requests not supported" in fetch_into
    assert "truncated" in fetch_into and "this._runs(" in fetch_into
    runs = _method_body(src, "    _runs(bricks")
    assert "SKIP_FETCH_BYTES" in runs and "RUN_BYTES" in runs
    assert "DecompressionStream('gzip')" in fetch_into or "_gunzip(" in fetch_into
    assert "shard: asset.media_type === SHARD_MEDIA_TYPE" in src
    assert "length === 0" in runs and "offset - start" in fetch_into
    load = _method_body(src, "    loadTexture(name)")
    assert "ch.shard" in load and "this._fetchDirectory(ch, 0)" in load and "this._fetchInto(ch, 0, [[0, 0, 0]]" in load


def test_both_media_types_are_accepted():
    tm = _text(JS / "TileManager.js")
    assert "application/vnd.mudm.volume-shard" in tm
    assert "a.media_type === BRICKS_MEDIA_TYPE || a.media_type === SHARD_MEDIA_TYPE" in tm
