"""The bundled viewers hold every local file they name.

A page names its scripts, stylesheets and import-map targets, and a script names the modules it imports. A file
that is named but absent from the package makes the viewer fail in the browser only, so `missing_viewer_files`
looks for them and the release smoke test fails on any.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from mudm_tools.serve import get_viewer_dir, missing_viewer_files

REPO = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("kind", ["2d", "3d"])
def test_the_bundled_viewer_holds_every_file_it_names(kind):
    assert missing_viewer_files(kind) == []


def _copy(kind: str, tmp_path: Path) -> Path:
    out = tmp_path / kind
    shutil.copytree(get_viewer_dir(kind), out)
    return out


def test_a_missing_import_map_target_is_reported_for_the_page_and_for_its_importers(tmp_path):
    root = _copy("3d", tmp_path)
    (root / "js/vendor/three/build/three.module.js").unlink()
    missing = missing_viewer_files("3d", root=root)
    assert "index.html: js/vendor/three/build/three.module.js" in missing
    # a script that imports the bare name is told the same file is not there
    assert "js/main.js: three -> js/vendor/three/build/three.module.js" in missing
    assert "js/GpuMain.js: three -> js/vendor/three/build/three.module.js" in missing


def test_a_missing_file_behind_an_import_map_target_is_reported(tmp_path):
    root = _copy("3d", tmp_path)
    (root / "js/vendor/three/build/three.core.js").unlink()
    assert missing_viewer_files("3d", root=root) == ["js/vendor/three/build/three.module.js: ./three.core.js"]


def test_a_missing_module_stylesheet_or_page_script_is_reported(tmp_path):
    root = _copy("2d", tmp_path)
    (root / "js/deck/colorBy.mjs").unlink()
    (root / "css/deck.css").unlink()
    (root / "js/deck/main.js").rename(root / "js/deck/main.txt")
    missing = missing_viewer_files("2d", root=root)
    assert "index.html: css/deck.css" in missing           # the query after the name is not part of the file
    assert "index.html: js/deck/main.js" in missing
    assert "js/deck/LayerSections.js: ./colorBy.mjs" in missing or "js/deck/style.mjs: ./colorBy.mjs" in missing or any(
        m.endswith(": ./colorBy.mjs") for m in missing
    )


def test_a_folder_of_the_import_map_and_an_unmapped_name_are_reported(tmp_path):
    root = _copy("3d", tmp_path)
    shutil.rmtree(root / "js/vendor/three/examples")
    (root / "js/extra.js").write_text("import { x } from 'nowhere';\nimport './gone.js';\nexport { x };\n")
    missing = missing_viewer_files("3d", root=root)
    assert "index.html: js/vendor/three/examples/jsm/" in missing
    assert "js/extra.js: nowhere (not in the page's import map)" in missing
    assert "js/extra.js: ./gone.js" in missing
    assert any(m.startswith("js/main.js: three/addons/controls/OrbitControls.js -> ") for m in missing)


def test_what_is_not_a_local_file_is_left_alone(tmp_path):
    root = tmp_path / "v"
    (root / "js").mkdir(parents=True)
    (root / "index.html").write_text(
        '<link rel="stylesheet" href="https://example.org/a.css">\n'
        '<script src="//example.org/b.js"></script>\n'
        '<script type="module" src="js/a.js?v=3"></script>\n'
    )
    (root / "js/a.js").write_text(
        "// import { gone } from './comment.js';\n"
        "import { b } from './b.js?v=3';\n"
        "const later = () => import('./b.js');\n"
        "const lost = () => import('./lost.js');\n"
        "const text = \"import { x } from './in-a-string.js'\";\n"
        "export { b, later, lost, text };\n"
    )
    (root / "js/b.js").write_text("export const b = 1;\n")
    # a unit test file is not part of the page: its imports of the test runner are not looked at
    (root / "js/a.test.mjs").write_text("import test from 'node:test';\nimport './nothing.js';\n")
    assert missing_viewer_files("2d", root=root) == ["js/a.js: ./lost.js"]


def test_the_release_smoke_test_checks_the_viewer_files():
    text = (REPO / "scripts" / "smoke_test.py").read_text()
    assert "missing_viewer_files" in text
    r = subprocess.run([sys.executable, str(REPO / "scripts" / "smoke_test.py")], capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "2d viewer files OK" in r.stdout and "3d viewer files OK" in r.stdout


def test_the_release_smoke_test_fails_when_a_viewer_file_is_missing():
    """The script is run with a package whose 3D viewer lacks a file: it says which and exits with 1."""
    script = REPO / "scripts" / "smoke_test.py"
    run = (
        "import runpy, sys, mudm_tools.serve as serve\n"
        "serve.missing_viewer_files = lambda kind: ['js/main.js: three -> js/vendor/x.js'] if kind == '3d' else []\n"
        "sys.argv = [sys.argv[1]]\n"
        "runpy.run_path(sys.argv[0], run_name='__main__')\n"
    )
    r = subprocess.run([sys.executable, "-c", run, str(script)], capture_output=True, text=True, timeout=120)
    assert r.returncode == 1, r.stdout + r.stderr
    assert "2d viewer files OK" in r.stdout and "3d viewer files OK" not in r.stdout
    assert "FAIL: the 3d viewer names files the installed package does not hold" in r.stdout
    assert "js/main.js: three -> js/vendor/x.js" in r.stdout
    assert "All checks passed." not in r.stdout


def test_the_vendored_three_build_folder_is_not_ignored():
    """`build/` is ignored as build output; the vendored three.js folder of that name is part of the package."""
    lines = [line.strip() for line in (REPO / ".gitignore").read_text().splitlines()]
    assert "build/" in lines
    keep = "!src/mudm_tools/viewers/viewer3d/js/vendor/three/build/"
    assert keep in lines and lines.index(keep) > lines.index("build/")
