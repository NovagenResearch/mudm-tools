"""2D viewer: the cursor readout control (static checks on the JS text)."""

import re
from pathlib import Path

JS = Path(__file__).resolve().parents[1] / "src" / "mudm_tools" / "viewers" / "viewer2d" / "js"


def _text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def test_readout_control_present():
    main = _text(JS / "main.js")
    assert 'coord-readout' in main and ('map.on("mousemove"' in main or "map.on('mousemove'" in main)
    assert "map.project(" in main and "/ 1000" in main and "__curZ" in main


def _function(source: str, name: str) -> str:
    """The source of one top-level function."""
    start = source.index(f"function {name}(")
    following = re.search(r"\n(?:async )?function |\n// ---", source[start + 1 :])
    return source[start : start + 1 + following.start()] if following else source[start:]


def test_readout_shows_stored_values_from_memory_only():
    main = _text(JS / "main.js")
    readout = _function(main, "_setupReadout")
    handler = readout[readout.index("_readoutHandler = function") :]
    # with the store carrier, after the millimetres and before the slice, for the channels that are on
    assert handler.index("' mm'") < handler.index(".valueAt(") < handler.index("' \\u00b7 slice '")
    assert "_carrier === 'store'" in handler and "c.on" in handler
    # nothing is fetched: a chunk that is not in memory leaves its channel out
    assert ".chunk(" not in handler and "fetch(" not in handler
    # below full resolution the value is the level's mean, marked `~`
    assert "v.exact ? '' : '~'" in handler
    assert "_storedText(" in handler


def test_stored_values_are_shown_as_integers_or_four_significant_digits():
    shown = _function(_text(JS / "main.js"), "_storedText")
    assert "'float32'" in shown and ".toPrecision(4)" in shown and "String(" in shown
