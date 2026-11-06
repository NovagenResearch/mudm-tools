"""2D viewer: the cursor readout control (static checks on the JS text)."""

from pathlib import Path

JS = Path(__file__).resolve().parents[1] / "src" / "mudm_tools" / "viewers" / "viewer2d" / "js"


def _text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def test_readout_control_present():
    main = _text(JS / "main.js")
    assert 'coord-readout' in main and ('map.on("mousemove"' in main or "map.on('mousemove'" in main)
    assert "map.project(" in main and "/ 1000" in main and "__curZ" in main
