#!/usr/bin/env python3
"""Scan .glb tiles and build a MuDM FeatureCollection index for the viewer.

Reads the JSON chunk from each GLB file to extract feature names and
properties from node extras, then writes a features.json manifest as a
valid MuDM/muDM FeatureCollection.

Output format (MuDM FeatureCollection):
{
  "type": "FeatureCollection",
  "features": [
    {
      "type": "Feature",
      "id": "Caudoputamen",
      "geometry": {
        "type": "TIN",
        "coordinates": [],
        "tiles": ["0/0/0/0", "2/0/0/0", "2/0/0/1", "3/0/0/0", ...]
      },
      "properties": {
        "color": "#98D9AA",
        "acronym": "CP",
        "ccf_id": 672
      }
    },
    ...
  ]
}

A separate tilejson3d.json file contains encoding and zoom metadata.
"""

import argparse
import json
from pathlib import Path

from mudm_tools.feature_index import (  # noqa: F401  (re-exported for scripts and tests)
    _NON_PROPERTY_EXTRAS,
    build_index,
    build_tilejson,
    extract_features,
    feature_properties,
    read_glb_json,
)


def main():
    parser = argparse.ArgumentParser(description="Build feature index for 3D viewer")
    parser.add_argument(
        "--tiles-dir",
        default="data/mouselight/tiles/3dtiles",
        help="3D Tiles directory",
    )
    parser.add_argument(
        "--output", "-o",
        default=None,
        help="Output path for features.json (default: <tiles-dir>/features.json)",
    )
    parser.add_argument(
        "--tilejson-output",
        default=None,
        help="Output path for tilejson3d.json (default: sibling of --output)",
    )
    parser.add_argument(
        "--id-fields",
        nargs="*",
        default=None,
        help="Metadata keys that are identifiers (excluded from filter/color-by)",
    )
    parser.add_argument("--meters-per-unit", type=float, default=None,
                        help="Scene units to meters, written to tilejson3d.json")
    parser.add_argument("--attribution", default=None,
                        help="Attribution text written to tilejson3d.json")
    args = parser.parse_args()

    tiles_dir = Path(args.tiles_dir)
    output = Path(args.output) if args.output else tiles_dir / "features.json"

    index, zoom_counts, max_zoom = build_index(tiles_dir, id_fields=args.id_fields)

    # Write features.json
    output.write_text(json.dumps(index, indent=2))
    print(f"Wrote {output} ({output.stat().st_size / 1024:.1f} KB)")

    # Write tilejson3d.json
    tilejson_path = (
        Path(args.tilejson_output) if args.tilejson_output
        else output.parent / "tilejson3d.json"
    )
    tj = build_tilejson(zoom_counts, max_zoom, id_fields=args.id_fields,
                        meters_per_unit=args.meters_per_unit,
                        attribution=args.attribution)
    tilejson_path.write_text(json.dumps(tj, indent=2))
    print(f"Wrote {tilejson_path} ({tilejson_path.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
