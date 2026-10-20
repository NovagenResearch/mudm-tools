"""Maintain a ``pyramids.json`` manifest (a mudm ``PyramidJSON``)."""

import json
import os
import stat
import uuid
from pathlib import Path

from mudm import PyramidJSON


def upsert_pyramid(base: Path, entry: dict) -> Path:
    """Add ``entry`` to ``base/pyramids.json``, replacing any entry with the same id.

    Creates the manifest when missing, validates the result and returns its path.
    """
    if not entry.get("id"):
        raise ValueError("pyramid entry needs an 'id'")
    path = Path(base) / "pyramids.json"
    if path.exists():
        manifest = json.loads(path.read_text())
    else:
        manifest = {"version": "1.0", "pyramids": []}
    manifest["pyramids"] = [p for p in manifest["pyramids"] if p.get("id") != entry["id"]]
    manifest["pyramids"].append(entry)
    PyramidJSON.model_validate(manifest)
    mode = stat.S_IMODE(path.stat().st_mode) if path.exists() else None
    tmp = path.parent / f".pyramids-{uuid.uuid4().hex}.tmp"
    # Created like a plain open(): mode 0o666 minus the umask (mkstemp would leave it 0o600).
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o666)
    try:
        with os.fdopen(fd, "w") as f:
            f.write(json.dumps(manifest, indent=2))
        if mode is not None:
            os.chmod(tmp, mode)  # an existing manifest keeps its mode
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise
    return path
