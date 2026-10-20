"""Tests for mudm-serve: loopback default and path containment. No sockets are opened."""

import io
import os
from types import SimpleNamespace

import pytest

from mudm_tools import serve


class _FakeSocket:
    def __init__(self, request: bytes):
        self._in = io.BytesIO(request)
        self.out = bytearray()

    def makefile(self, mode="rb", *args, **kwargs):
        return self._in

    def sendall(self, data):
        self.out += bytes(data)


def _request(handler_cls, path: str, method: str = "GET") -> tuple[int, bytes]:
    sock = _FakeSocket(f"{method} {path} HTTP/1.1\r\nHost: x\r\n\r\n".encode())
    handler_cls(sock, ("127.0.0.1", 0), server=None)
    raw = bytes(sock.out)
    status = int(raw.split(b"\r\n", 1)[0].split()[1])
    return status, raw


@pytest.fixture
def served(tmp_path):
    # Served roots sit two levels below tmp_path and a secret is planted at every ancestor level,
    # so any traversal that escapes a root lands on an existing file.
    base = tmp_path / "a" / "b"
    files = {
        "a/b/viewer/index.html": "<html></html>",
        "a/b/viewer/js/main.js": "//js",
        "a/b/viewer2d/index.html": "<html>2d</html>",
        "a/b/tiles/pyramids.json": "[]",
        "a/b/tiles/ds/features.json": "{}",
        "a/b/tiles/ds/3dtiles/tileset.json": "{}",
        "a/b/tiles/ds/neuroglancer/info": "{}",
        "a/b/tiles2d/a/metadata.json": "{}",
        "secret.txt": "TOPSECRET",
        "a/secret.txt": "TOPSECRET",
        "a/b/secret.txt": "TOPSECRET",
    }
    for rel, text in files.items():
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text)
    names = ("tiles_base", "tiles2d_base", "viewer_dir", "viewer_2d_dir")
    saved = {n: getattr(serve.TileHandler, n) for n in names}
    serve.TileHandler.tiles_base = str(base / "tiles")
    serve.TileHandler.tiles2d_base = str(base / "tiles2d")
    serve.TileHandler.viewer_dir = str(base / "viewer")
    serve.TileHandler.viewer_2d_dir = str(base / "viewer2d")
    yield SimpleNamespace(tiles=base / "tiles", root=base)
    for n, v in saved.items():
        setattr(serve.TileHandler, n, v)


def test_default_host_is_loopback():
    assert serve.build_parser().parse_args(["--tiles-base", "x"]).host == "127.0.0.1"


def test_main_binds_given_host(monkeypatch, served):
    recorded = []

    class FakeServer:
        def __init__(self, address, handler):
            recorded.append(address)

        def serve_forever(self):
            raise KeyboardInterrupt

    monkeypatch.setattr(serve, "HTTPServer", FakeServer)
    argv = ["--tiles-base", str(served.tiles), "--viewer-dir", str(served.root / "viewer")]
    assert serve.main([*argv, "--host", "0.0.0.0", "--port", "9999"]) == 0
    assert recorded == [("0.0.0.0", 9999)]


@pytest.mark.parametrize(
    "path",
    [
        "/tiles/../../secret.txt",
        "/tiles/%2e%2e/%2e%2e/secret.txt",
        "/../secret.txt",
        "/js/..%2f..%2fsecret.txt",
        "/2d/../../secret.txt",
        "/tiles2d/../secret.txt",
        "/neuroglancer/ds/../../../secret.txt",
        "/tiles/ds/..%5c..%5csecret.txt",
    ],
)
def test_traversal_is_refused(served, path):
    status, body = _request(serve.TileHandler, path)
    assert status == 404 and b"TOPSECRET" not in body


@pytest.mark.parametrize("prefix", ["/tiles/ds/", "/neuroglancer/ds/", "/tiles2d/", "/2d/"])
def test_absolute_path_join_is_refused(served, tmp_path, prefix):
    # A double slash makes the rest absolute, and os.path.join then drops the root.
    status, body = _request(serve.TileHandler, prefix + str(tmp_path / "secret.txt"))
    assert status == 404 and b"TOPSECRET" not in body


@pytest.mark.parametrize(
    "path",
    ["/", "/js/main.js", "/tiles/pyramids.json", "/tiles/ds/features.json", "/tiles/ds/tileset.json"],
)
def test_regular_paths_still_served(served, path):
    assert _request(serve.TileHandler, path)[0] == 200


@pytest.fixture
def linked(served, tmp_path):
    # A dataset folder symlinked into tiles_base, with a secret planted next to the link TARGET:
    # the OS resolves '..' after following the link, so an escape lands on that secret.
    real = tmp_path / "elsewhere" / "linked"
    (real / "3dtiles").mkdir(parents=True)
    (real / "sub").mkdir()
    (real / "features.json").write_text("{}")
    (real / "3dtiles" / "tileset.json").write_text("{}")
    (tmp_path / "elsewhere" / "secret.txt").write_text("TOPSECRET")
    os.symlink(real, served.tiles / "linked")
    return served


@pytest.mark.parametrize("path", ["/tiles/linked/features.json", "/tiles/linked/tileset.json"])
def test_symlinked_dataset_dir_is_served(linked, path):
    assert _request(serve.TileHandler, path)[0] == 200


@pytest.mark.parametrize("method", ["GET", "HEAD"])
@pytest.mark.parametrize(
    "path",
    [
        "/tiles/linked/..%2fsecret.txt",
        "/tiles/linked/..%5csecret.txt",
        "/tiles/linked/%2e%2e/secret.txt",
        "/tiles/linked/sub/../../secret.txt",
    ],
)
def test_escape_through_symlinked_dataset_is_refused(linked, capsys, path, method):
    status, body = _request(serve.TileHandler, path, method)
    assert status == 404 and b"TOPSECRET" not in body
    assert "refused" in capsys.readouterr().err


@pytest.mark.parametrize("method", ["GET", "HEAD"])
@pytest.mark.parametrize("path", ["/tiles/ds/%00", "/tiles/ds/a%00b"])
def test_nul_byte_is_refused(served, capsys, path, method):
    assert _request(serve.TileHandler, path, method)[0] == 404
    assert "refused" in capsys.readouterr().err


@pytest.mark.parametrize(
    "path",
    ["/tiles/ds/./features.json", "/tiles/linked/./features.json", "/./js/main.js", "/tiles/ds/"],
)
def test_translate_path_returns_the_normalised_path_it_checks(linked, path):
    handler = serve.TileHandler.__new__(serve.TileHandler)
    fs_path = handler.translate_path(path)
    norm = os.path.normpath(os.path.abspath(fs_path))
    assert fs_path == (norm + os.sep if path.endswith("/") else norm)
    assert handler._is_contained(path)


@pytest.mark.parametrize("name", ["a..b.json", "v1.2.3.json"])
def test_names_containing_dots_still_served(served, name):
    (served.tiles / "ds" / name).write_text("{}")
    assert _request(serve.TileHandler, f"/tiles/ds/{name}")[0] == 200


def test_refusal_is_logged(served, capsys):
    assert _request(serve.TileHandler, "/../secret.txt")[0] == 404
    assert "refused" in capsys.readouterr().err
