"""Compose the mannequin's region meshes and rule-placed marker glyphs into one muDM 3D dataset."""

from __future__ import annotations

import json
import re
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np

from mudm_tools.converters import convert
from mudm_tools.converters.labelmask import labelmask_to_objs, write_obj
from mudm_tools.feature_index import write_feature_index
from mudm_tools.props import guard_properties
from mudm_tools.pyramids import upsert_pyramid

from .glyphs import coverage_glyph, point_glyph, slice_glyph
from .mannequin import REGIONS, Mannequin
from .markers import Anchor, PlacementError, PlacementRule, resolve

REGION_COLOR = "#d9cfc4"
MARKER_COLORS = {"point": "#c2410c", "slice": "#1d4ed8", "coverage": "#047857"}
_GLYPH_KINDS = ("point", "slice", "coverage")
_NO_GLYPH_KINDS = ("whole_limb", "systemic")
_SIDE_NOTES = {
    "one_side_per_subject": "Measured on one side per subject (shown on the left)",
    "both": "Both sides",
    "midline": "",
}
_ENCODING_COMPRESSION = {"meshopt-q10": "meshopt", "meshopt-q14": "meshopt", "meshopt-q16": "meshopt"}
_RESERVED_KEYS = frozenset({"name", "site_id", "site_kind", "region", "side_note"})


@dataclass
class SiteSpec:
    site_id: str
    name: str
    site_kind: str  # point, slice, coverage, whole_limb or systemic
    rule: PlacementRule | None = None
    properties: dict[str, Any] = field(default_factory=dict)
    region_type: str | None = None  # for whole_limb sites that carry no rule


@dataclass
class ComposeResult:
    dataset_dir: Path
    feature_count: int
    anchors: dict[str, list[Anchor]]


def side_note(side: str) -> str:
    """Card text for a rule's ``side``."""
    try:
        return _SIDE_NOTES[side]
    except KeyError:
        raise ValueError(f"unknown side {side!r}; expected one of {sorted(_SIDE_NOTES)}") from None


def _limb_type(s: SiteSpec) -> str | None:
    return s.region_type or (s.rule.region_type if s.rule else None)


def _safe(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", text)


def _validate_dataset_id(dataset_id: str) -> None:
    if (not dataset_id or "/" in dataset_id or "\\" in dataset_id or ".." in dataset_id
            or not dataset_id.strip(".")):
        raise ValueError(f"invalid dataset_id {dataset_id!r}: must be non-empty, not only dots, "
                         "and without '/', '\\' or '..'")


def _validate(sites: list[SiteSpec]) -> None:
    seen: set[str] = set()
    for s in sites:
        for key in s.properties:
            if key in _RESERVED_KEYS:
                raise ValueError(f"site {s.site_id!r}: property key {key!r} is reserved")
        guard_properties(s.properties)
        if s.site_kind not in _GLYPH_KINDS + _NO_GLYPH_KINDS:
            raise ValueError(f"site {s.site_id!r}: unknown site_kind {s.site_kind!r}")
        if s.site_kind in _GLYPH_KINDS and s.rule is None:
            raise ValueError(f"site {s.site_id!r}: site_kind {s.site_kind!r} needs a placement rule")
        if s.site_kind == "whole_limb":
            rt = _limb_type(s)
            if rt is None:
                raise ValueError(f"site {s.site_id!r}: site_kind 'whole_limb' needs a region_type")
            if rt not in {r.region_type for r in REGIONS}:
                raise PlacementError(f"site {s.site_id!r}: unknown region_type {rt!r}")
        if _safe(s.site_id) in seen:
            raise ValueError(f"duplicate site_id {s.site_id!r}")
        seen.add(_safe(s.site_id))


def compose_body_dataset(
    m: Mannequin,
    sites: list[SiteSpec],
    out_base: Path,
    dataset_id: str,
    *,
    variant: Literal["regions", "surface"],
    attribution: str,
    label: str | None = None,
    compression: str = "meshopt-q14",
) -> ComposeResult:
    """Write ``out_base/dataset_id`` (3D Tiles, features.json, tilejson3d.json) and register it in
    ``out_base/pyramids.json``. Every rule is resolved and every glyph built before anything is
    written to the dataset directory."""
    if variant not in ("regions", "surface"):
        raise ValueError(f"variant must be 'regions' or 'surface', got {variant!r}")
    _validate_dataset_id(dataset_id)
    sites = list(sites)
    _validate(sites)
    out_base = Path(out_base)

    # 1. Resolve rules and build glyphs (nothing is written yet).
    anchors: dict[str, list[Anchor]] = {}
    markers: list[tuple[str, str, SiteSpec, Anchor, np.ndarray, np.ndarray]] = []
    for i, s in enumerate(sites):
        if s.site_kind not in _GLYPH_KINDS:
            continue
        found = resolve(m, s.rule)
        anchors[s.site_id] = found
        for a in found:
            if s.site_kind == "point":
                verts, faces = point_glyph(a)
            elif s.site_kind == "slice":
                verts, faces = slice_glyph(m, a)
            else:
                if s.rule.extent_mm is None:
                    raise PlacementError(f"{s.rule}: a coverage site needs extent_mm")
                verts, faces = coverage_glyph(m, a, s.rule.extent_mm)
            both = len(found) > 1
            name = f"{s.name} ({a.side})" if both else s.name
            markers.append((f"marker-{i:03d}-{_safe(s.site_id)}-{a.side}", name, s, a, verts, faces))

    # Feature names must be unique (the feature id is the name).
    taken = {"Body"} if variant == "surface" else {r.display_name for r in REGIONS}
    for _stem, name, *_rest in markers:
        if name in taken:
            raise ValueError(f"feature name {name!r} is used more than once (sites or regions)")
        taken.add(name)

    # 2. Region card "sites" text.
    by_region: dict[str, list[str]] = {}
    for s in sites:
        if s.site_kind in _GLYPH_KINDS:
            for a in anchors[s.site_id]:
                by_region.setdefault(a.region_id, []).append(s.name)
        elif s.site_kind == "whole_limb":
            for r in REGIONS:
                if r.region_type == _limb_type(s):
                    by_region.setdefault(r.region_id, []).append(s.name)
    all_names = [s.name for s in sites if s.site_kind != "systemic"]

    out_dir = out_base / dataset_id
    out_base.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out_base) as td:
        td = Path(td)
        obj_dir = td / "obj"
        if variant == "regions":
            mask = m.labels
            props = {
                r.label: guard_properties({
                    "name": r.display_name,
                    "region_id": r.region_id,
                    "region_type": r.region_type,
                    "uberon": r.uberon,
                    "laterality": r.laterality,
                    "sites": by_region.get(r.region_id) or None,
                })
                for r in REGIONS
            }
            colors = {r.label: REGION_COLOR for r in REGIONS}
        else:
            mask = (m.labels > 0).astype(np.uint8)
            props = {1: guard_properties({
                "name": "Body", "region_id": "body", "sites": all_names or None,
            })}
            colors = {1: REGION_COLOR}
        tags, _bounds = labelmask_to_objs(
            mask, obj_dir, spacing=m.spacing_mm, smooth_sigma=m.smooth_sigma,
            origin=tuple(float(v) for v in m.origin_mm), properties=props, color=colors,
            name_prefix="region",
        )
        for stem, name, s, a, verts, faces in markers:
            write_obj(obj_dir / f"{stem}.obj", verts, faces)
            tags[stem] = guard_properties({
                "name": name,
                "site_id": s.site_id,
                "site_kind": s.site_kind,
                "region": a.region_id,
                "side_note": side_note(s.rule.side) or None,
                **{k: v for k, v in s.properties.items() if k != "color"},
                "color": s.properties.get("color", MARKER_COLORS[s.site_kind]),
            })

        convert("obj", obj_dir, out_dir, {
            "tags": tags, "max_zoom": 0, "compression": compression,
            "simplify": False, "generate_parquet": False,
        })

    write_feature_index(out_dir / "3dtiles", out_dir, meters_per_unit=0.001,
                        attribution=attribution, name=label,
                        compression=_ENCODING_COMPRESSION.get(compression, compression))
    n = len(json.loads((out_dir / "features.json").read_text())["features"])
    upsert_pyramid(out_base, {
        "id": dataset_id, "label": label or dataset_id, "kind": "3d",
        "tilejson": "tilejson3d.json", "features": "features.json", "feature_count": n,
    })
    return ComposeResult(dataset_dir=out_dir, feature_count=n, anchors=anchors)
