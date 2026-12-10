"""Build a generic example body dataset (invented sites) for viewer QA.

    python -m mudm_tools.body.example --out DIR
"""

from __future__ import annotations

import argparse
from pathlib import Path

from .compose import SiteSpec, compose_body_dataset
from .mannequin import build_mannequin
from .markers import PlacementRule

ATTRIBUTION = "Example body map; invented sites"


def example_sites() -> list[SiteSpec]:
    return [
        SiteSpec("sample-a", "Sample A", "point",
                 PlacementRule("thigh", "hip", 150.0, 270.0, "both"),
                 {"kind": "invented"}),
        SiteSpec("scan-b", "Scan B", "slice",
                 PlacementRule("lower_leg", "knee", 120.0, 0.0, "one_side_per_subject"),
                 {"kind": "invented"}),
        SiteSpec("scan-c", "Scan C", "coverage",
                 PlacementRule("thigh", "hip", 80.0, 0.0, "one_side_per_subject", extent_mm=150.0),
                 {"kind": "invented"}),
        SiteSpec("assay-d", "Assay D", "systemic", None, {"kind": "invented"}),
    ]


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--voxel-mm", type=float, default=4.0)
    args = ap.parse_args(argv)
    m = build_mannequin(voxel_mm=args.voxel_mm)
    for dataset_id, variant in (("body-example", "regions"), ("body-example-surface", "surface")):
        res = compose_body_dataset(m, example_sites(), args.out, dataset_id,
                                   variant=variant, attribution=ATTRIBUTION)
        print(res.dataset_dir)


if __name__ == "__main__":
    main()
