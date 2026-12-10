"""``mudm-pack``: convert a dataset between the per-file and the single-file layouts.

``mudm-pack --3d <dataset dir>...`` packs each dataset's 3D volume bricks into one
shard file per channel and level; ``mudm-pack --3d --unpack <dataset dir>...`` converts
them back to brick files.

``mudm-pack --2d [--keep-tree] [--stacks] <dataset dir>...`` packs each dataset's 2D
raster and vector tile trees into PMTiles archives; ``mudm-pack --2d --unpack
<dataset dir>...`` restores the trees. ``--keep-tree`` leaves the trees beside the archives; ``--stacks``
also packs z-stacks (one archive per slice).

It prints one line per dataset: ``packed: <dir>``, ``unpacked: <dir>`` or
``unchanged: <dir>`` (``failed: <dir> <ExceptionClass>`` for a dataset that could not
be converted, and the exit status is then 1).
"""

from __future__ import annotations

import argparse
from pathlib import Path

from mudm_tools.tiling2d import pack_dataset, unpack_dataset
from mudm_tools.tiling3d import pack_volume, unpack_volume


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="mudm-pack",
        description="Pack a dataset into single files read by byte ranges, or unpack it.",
    )
    what = parser.add_mutually_exclusive_group(required=True)
    what.add_argument("--3d", dest="volume", action="store_true", help="convert the 3D volume bricks")
    what.add_argument("--2d", dest="planar", action="store_true", help="convert the 2D tile pyramids to PMTiles")
    parser.add_argument("--unpack", action="store_true", help="convert back to the per-file layout")
    parser.add_argument("--keep-tree", action="store_true", help="2D: keep the tile trees after packing")
    parser.add_argument("--stacks", action="store_true", help="2D: pack z-stacks too (one archive per slice)")
    parser.add_argument("datasets", nargs="+", metavar="dataset_dir", help="dataset folders")
    args = parser.parse_args(argv)
    if (args.keep_tree or args.stacks) and not (args.planar and not args.unpack):
        parser.error("--keep-tree and --stacks apply to --2d packing only")
    status = 0
    for folder in args.datasets:
        try:
            if args.planar and args.unpack:
                written = unpack_dataset(Path(folder))
            elif args.planar:
                written = pack_dataset(Path(folder), keep_tree=args.keep_tree, stacks=args.stacks)
            else:
                written = (unpack_volume if args.unpack else pack_volume)(Path(folder))
        except Exception as exc:  # noqa: BLE001 - reported by class only
            print(f"failed: {folder} {type(exc).__name__}")
            status = 1
            continue
        word = ("unpacked" if args.unpack else "packed") if written else "unchanged"
        print(f"{word}: {folder}")
    return status


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
