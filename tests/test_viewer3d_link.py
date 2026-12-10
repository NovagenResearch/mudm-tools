"""3D viewer: the `link` row in the property card (static checks on the JS text)."""

from pathlib import Path

VIEWER = Path(__file__).resolve().parents[1] / "src" / "mudm_tools" / "viewers" / "viewer3d"
JS = VIEWER / "js"


def _text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def _method_body(src: str, signature: str) -> str:
    """The text of a class method from its signature to the closing brace at four spaces of indent."""
    start = src.index(signature)
    end = src.index("\n    }\n", start)
    return src[start:end]


def test_link_row_is_same_origin_anchor():
    body = _method_body(_text(JS / "InfoPanel.js"), "_showPanel(props) {")
    assert "key === 'link'" in body and "val.startsWith('/')" in body
    assert "!val.startsWith('//')" in body   # protocol-relative is cross-origin
    assert "target = '_blank'" in body or 'target = "_blank"' in body
    assert "rel = 'noopener'" in body or 'rel = "noopener"' in body
    assert "innerHTML" not in body   # no HTML from property values
