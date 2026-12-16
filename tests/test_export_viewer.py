"""Tests for export_viewer: copying a packaged viewer for publishing, with a version token."""

import json
import re

import pytest

from mudm_tools.serve import export_viewer, get_viewer_dir

SRC3D = get_viewer_dir("3d")


def test_export_copies_everything_and_lists_it(tmp_path):
    out = tmp_path / "v3"
    listing = export_viewer("3d", out)
    data = json.loads(listing.read_text())
    assert listing == out / "viewer-files.json" and data["viewer"] == "3d" and data["version"] is None
    on_disk = sorted(p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file() and p.name != "viewer-files.json")
    assert data["files"] == on_disk
    assert "index.html" in on_disk and "js/boot.js" in on_disk
    assert (out / "js" / "GpuMain.js").read_bytes() == (SRC3D / "js" / "GpuMain.js").read_bytes()


def test_unversioned_export_is_byte_identical(tmp_path):
    out = tmp_path / "v"
    export_viewer("3d", out)
    for p in SRC3D.rglob("*"):
        if p.is_file() and "__pycache__" not in p.parts and not p.name.startswith("."):
            assert (out / p.relative_to(SRC3D)).read_bytes() == p.read_bytes()


def test_file_list_names_every_on_demand_module(tmp_path):
    names = re.search(r"ON_DEMAND_MODULES\s*=\s*\[([^\]]*)\]", (SRC3D / "js" / "GpuBootRules.js").read_text()).group(1)
    wanted = [f"js/{n}" for n in re.findall(r"'([^']+)'", names)]
    files = json.loads(export_viewer("3d", tmp_path / "v").read_text())["files"]
    assert wanted and all(w in files for w in wanted)
    assert all((SRC3D / w).is_file() for w in wanted)


def test_on_demand_list_matches_the_code():
    loaded = set()
    for p in (SRC3D / "js").glob("*.js"):
        if p.name == "boot.js" or p.name.startswith("Gpu"):
            loaded |= set(re.findall(r"withVersion\(\s*'\./([^']+)'", p.read_text()))
    names = re.search(r"ON_DEMAND_MODULES\s*=\s*\[([^\]]*)\]", (SRC3D / "js" / "GpuBootRules.js").read_text()).group(1)
    assert loaded == set(re.findall(r"'([^']+)'", names))


def test_version_token_applied(tmp_path):
    out = tmp_path / "v"
    export_viewer("3d", out, version="1783633612")
    assert '<script type="module" src="js/boot.js?v=1783633612"></script>' in (out / "index.html").read_text()
    main = (out / "js" / "GpuMain.js").read_text()
    assert "from './GpuRenderer.js?v=1783633612'" in main and "from './GpuRenderer.js'" not in main
    assert "from 'three'" in main                                   # bare specifiers untouched
    assert '"three": "./js/vendor/three/build/three.module.js"' in (out / "index.html").read_text()


def test_vendor_files_and_source_untouched(tmp_path):
    before = {p: p.read_bytes() for p in SRC3D.rglob("*") if p.is_file()}
    out = tmp_path / "v"
    export_viewer("3d", out, version="7")
    for p in (SRC3D / "js" / "vendor").rglob("*"):
        if p.is_file():
            assert (out / p.relative_to(SRC3D)).read_bytes() == p.read_bytes()
    assert all(p.read_bytes() == b for p, b in before.items())
    worker = (out / "js" / "GpuTileWorker.js").read_text()
    assert "?v=7" not in worker                                     # its only imports are vendored


def test_two_d_viewer_and_exclusions(tmp_path):
    files = json.loads(export_viewer("2d", tmp_path / "v2", version="7").read_text())["files"]
    assert "index.html" in files and not [f for f in files if f.endswith(".test.mjs")]


@pytest.mark.parametrize("version", ["a b", '1"><script>', "", "v/1"])
def test_bad_version_rejected(tmp_path, version):
    with pytest.raises(ValueError):
        export_viewer("3d", tmp_path / "v", version=version)
    assert not (tmp_path / "v").exists()


def test_bad_kind_and_occupied_destination(tmp_path):
    with pytest.raises(ValueError):
        export_viewer("4d", tmp_path / "x")
    assert not (tmp_path / "x").exists()
    (tmp_path / "busy").mkdir(); (tmp_path / "busy" / "f").write_text("x")
    with pytest.raises(FileExistsError):
        export_viewer("3d", tmp_path / "busy")
    (tmp_path / "empty").mkdir()
    assert export_viewer("3d", tmp_path / "empty").is_file()


def test_dest_may_be_str_and_parents_are_created(tmp_path):
    listing = export_viewer("3d", str(tmp_path / "a" / "b" / "c"))
    assert listing.is_file()


# Every static import form that occurs in the viewers, checked on a tiny fake viewer.
_FORMS = """\
import A from './a.js';
import { b, c } from "./b.mjs";
import {
    d,
    e,
} from '../d.js';
import * as F from './f.js';
export { g } from './g.js';
export * from './h.js';
import './side.js';
import "./side2.js";
import T from 'three';
import { O } from 'three/addons/controls/OrbitControls.js';
import V from './vendor/x.js';
import Q from './q.js?v=5';
const m = await import('./dyn.js');
const w = new Worker(new URL('./w.js', import.meta.url));
// import X from './comment.js'
 * import Y from './jsdoc.js'
"""


def test_every_static_import_form_is_rewritten(tmp_path, monkeypatch):
    from mudm_tools import serve

    fake = tmp_path / "fake"
    (fake / "js" / "vendor").mkdir(parents=True)
    (fake / "index.html").write_text(
        '<script src="js/vendor/lib.js"></script>\n<script type="module" src="js/m.mjs"></script>\n'
        '<script src="https://x.org/a.js"></script>\n<script src="js/q.js?v=5"></script>\n'
        '<script type="importmap">{"imports": {"three": "./js/t.js"}}</script>\n'
    )
    (fake / "js" / "m.mjs").write_bytes(_FORMS.replace("\n", "\r\n").encode())
    (fake / "js" / "vendor" / "lib.js").write_text("import x from './y.js';\n")
    monkeypatch.setattr(serve, "get_viewer_dir", lambda name: fake)
    out = tmp_path / "out"
    export_viewer("3d", out, version="9")
    got = (out / "js" / "m.mjs").read_bytes().decode()
    assert "\r\n" in got and "\n" not in got.replace("\r\n", "")      # newlines preserved
    for spec in ("./a.js", "./b.mjs", "../d.js", "./f.js", "./g.js", "./h.js", "./side.js", "./side2.js"):
        assert f"{spec}?v=9" in got, spec
    for untouched in ("'three'", "OrbitControls.js'", "./vendor/x.js'", "./q.js?v=5'", "import('./dyn.js')",
                      "new URL('./w.js'", "'./comment.js'", "'./jsdoc.js'"):
        assert untouched in got, untouched
    assert "?v=9" not in got.split("./vendor/x.js")[1].split("\n")[0]
    assert (out / "js" / "vendor" / "lib.js").read_text() == "import x from './y.js';\n"
    html = (out / "index.html").read_text()
    assert 'src="js/m.mjs?v=9"' in html and 'src="js/vendor/lib.js"' in html
    assert 'src="https://x.org/a.js"' in html and 'src="js/q.js?v=9"' in html and '"./js/t.js"' in html


def test_no_module_is_imported_under_two_urls(tmp_path):
    out = tmp_path / "v"
    export_viewer("3d", out, version="123")
    stmt = re.compile(
        r"""^[ \t]*(?:import|export)\b[^;'"`()]*?\bfrom\s*(['"])([^'"\n]+)\1|^[ \t]*import\s*(['"])([^'"\n]+)\3""",
        re.MULTILINE,
    )
    checked = 0
    for p in out.rglob("*"):
        if p.suffix not in (".js", ".mjs") or "vendor" in p.relative_to(out).parts:
            continue
        for m in stmt.finditer(p.read_text()):
            spec = m.group(2) or m.group(4)
            if spec.startswith(("./", "../")) and "vendor/" not in spec:
                assert spec.endswith("?v=123"), f"{p.relative_to(out)}: {spec}"
                checked += 1
    assert checked > 20
    html = (out / "index.html").read_text()
    assert re.search(r'<script type="module" src="[^"]+\?v=123"></script>', html)


def test_two_d_export_stamps_entries_and_not_vendor(tmp_path):
    from mudm_tools.serve import get_viewer_dir

    src2d = get_viewer_dir("2d")
    out = tmp_path / "v2"
    export_viewer("2d", out, version="7")
    html = (out / "index.html").read_text()
    assert 'src="js/deck/main.js?v=7"' in html and "main.js?v=5" not in html
    for tag in ('<script src="js/vendor/deck.gl.min.js"></script>', '<script src="js/vendor/pmtiles.js"></script>'):
        assert tag in html and tag in (src2d / "index.html").read_text()
    leaflet = (out / "leaflet.html").read_text()
    assert '<script type="module" src="js/main.js?v=7"></script>' in leaflet
    assert '<script src="js/vendor/pmtiles.js"></script>' in leaflet
    stmt = re.compile(
        r"""^[ \t]*(?:import|export)\b[^;'"`()]*?\bfrom\s*(['"])([^'"\n]+)\1|^[ \t]*import\s*(['"])([^'"\n]+)\3""",
        re.MULTILINE,
    )
    checked = 0
    for p in (out / "js").rglob("*"):
        if p.suffix not in (".js", ".mjs") or "vendor" in p.relative_to(out).parts:
            continue
        for m in stmt.finditer(p.read_text()):
            spec = m.group(2) or m.group(4)
            if spec.startswith(("./", "../")) and "vendor/" not in spec:
                assert spec.endswith("?v=7"), f"{p.relative_to(out)}: {spec}"
                checked += 1
    assert checked > 5


def test_stamp_html_rules():
    from mudm_tools.serve import _stamp_html

    def one(src, attr="src"):
        return _stamp_html(f'<script {attr}="{src}"></script>', "9")

    assert one("a.js?v=1") == '<script src="a.js?v=9"></script>'
    assert one("a.js?x=1&v=2") == '<script src="a.js?x=1&v=9"></script>'
    assert one("a.js?x=1") == '<script src="a.js?x=1"></script>'
    assert one("a.js") == '<script src="a.js?v=9"></script>'
    for untouched in ("js/vendor/a.js", "js/vendor/a.js?v=1", "/abs/a.js", "http://x.org/a.js",
                      "https://x.org/a.js?v=1", "//cdn.org/a.js", "a.css"):
        assert one(untouched) == f'<script src="{untouched}"></script>', untouched
    assert one("a.js", attr="data-src") == '<script data-src="a.js"></script>'


def test_destination_inside_packaged_viewer_refused():
    bad = SRC3D / "js" / "not-created-by-test"
    with pytest.raises(ValueError):
        export_viewer("3d", bad)
    assert not bad.exists()
    with pytest.raises(ValueError):
        export_viewer("3d", SRC3D)
    assert not (SRC3D / "viewer-files.json").exists()


def test_failure_midway_leaves_nothing(tmp_path, monkeypatch):
    from mudm_tools import serve

    real = serve._stamp_js
    calls = []

    def boom(text, version):
        calls.append(1)
        if len(calls) == 3:
            raise RuntimeError("boom")
        return real(text, version)

    monkeypatch.setattr(serve, "_stamp_js", boom)
    out = tmp_path / "new" / "deep" / "v"
    with pytest.raises(RuntimeError):
        export_viewer("3d", out, version="1")
    assert not (tmp_path / "new").exists()
    empty = tmp_path / "empty"
    empty.mkdir()
    calls.clear()
    with pytest.raises(RuntimeError):
        export_viewer("3d", empty, version="1")
    assert empty.is_dir() and list(empty.iterdir()) == []
    monkeypatch.setattr(serve, "_stamp_js", real)
    assert export_viewer("3d", out, version="1").is_file()
    assert export_viewer("3d", empty, version="1").is_file()
