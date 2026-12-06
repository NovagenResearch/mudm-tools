"""Task 1 + 1b — Xenium converter emits a joined facet store; nothing high-card in tiles.

The converter's NEW ``facets`` path moves high-cardinality / multifaceted per-object
metadata (the per-cell gene-expression vector + a derived categorical) OUT of the
vector tiles and into a sibling, object-ID-keyed parquet store joined at view time.
Tiles keep only ``cell_id`` + the cheap ``total_counts`` scalar — NO ``expression``
key anywhere. Contract: ``facet_contract.md``.

Run with the xenium extra:
    uv run --extra xenium pytest tests/test_facet_store.py -x -q
"""

from __future__ import annotations

import glob
import gzip
import json
from pathlib import Path

import pytest

# Exercises the optional [xenium] extra + scipy/pyarrow for the facet store.
pytest.importorskip("polars")
pytest.importorskip("scipy")
pytest.importorskip("pyarrow")

import polars as pl
import pyarrow.parquet as pq

from mudm_tools.converters.xenium import XeniumConverter

# ---------------------------------------------------------------------------
# Tiny bundle: 3 closed-square cells + a 4-gene MEX matrix (nnz == 4)
# ---------------------------------------------------------------------------

# Panel / matrix-row order is DELIBERATELY NOT alphabetical, so a converter that sorted the long-form by
# matrix-row index would leave the `gene` string column unsorted — distinguishing index-sort (wrong) from
# name-sort (right). fieldenums.gene must preserve THIS order (the CSC var axis); expression.parquet must be
# sorted by gene NAME. Row indices (1-based): GENE_C=1, GENE_A=2, GENE_D=3, GENE_B=4.
GENES = ["GENE_C", "GENE_A", "GENE_D", "GENE_B"]
BARCODES = ["1", "2", "3"]

# Non-zeros (1-based MatrixMarket coords, features × cells):
#   cell 1: GENE_A=5, GENE_B=3   (total 8)
#   cell 2: GENE_C=1             (total 1)
#   cell 3: GENE_A=9             (total 9)
# => nnz == 4
NONZEROS = [
    (2, 1, 5),  # GENE_A (row 2), cell 1
    (4, 1, 3),  # GENE_B (row 4), cell 1
    (1, 2, 1),  # GENE_C (row 1), cell 2
    (2, 3, 9),  # GENE_A (row 2), cell 3
]


def _square(cell_id: str, x0: float, y0: float, s: float) -> dict:
    """A closed-square polygon as cell_boundaries vertex rows."""
    ring = [(x0, y0), (x0 + s, y0), (x0 + s, y0 + s), (x0, y0 + s), (x0, y0)]
    return {
        "cell_id": [cell_id] * len(ring),
        "vertex_x": [p[0] for p in ring],
        "vertex_y": [p[1] for p in ring],
    }


def _feature_line(feature) -> str:
    """One features.tsv line from an (id, name[, type]) tuple."""
    return "\t".join(feature) + "\n"


def _build_bundle(tmp_path: Path, features=None, nonzeros=None) -> Path:
    """A tiny bundle. ``features`` are (id, name[, type]) tuples in matrix-row order and ``nonzeros``
    1-based (row, cell, value) triples; the defaults are the 4-gene matrix above."""
    if features is None:
        features = [(f"ENSG_{g[-1]}", g, "Gene Expression") for g in GENES]
    if nonzeros is None:
        nonzeros = NONZEROS
    bundle = tmp_path / "bundle"
    bundle.mkdir()

    # cell_boundaries.parquet — 3 closed squares, ids "1"/"2"/"3"
    rows = {"cell_id": [], "vertex_x": [], "vertex_y": []}
    for cid, (x0, y0) in zip(BARCODES, [(10.0, 10.0), (40.0, 10.0), (10.0, 40.0)]):
        sq = _square(cid, x0, y0, 20.0)
        rows["cell_id"].extend(sq["cell_id"])
        rows["vertex_x"].extend(sq["vertex_x"])
        rows["vertex_y"].extend(sq["vertex_y"])
    pl.DataFrame(rows).write_parquet(bundle / "cell_boundaries.parquet")

    # experiment.xenium — pixel size only
    (bundle / "experiment.xenium").write_text(json.dumps({"pixel_size": 0.2125}))

    # cell_feature_matrix/ MEX triplet (4 genes × 3 cells)
    mtx_dir = bundle / "cell_feature_matrix"
    mtx_dir.mkdir()
    header = (
        "%%MatrixMarket matrix coordinate integer general\n"
        "%\n"
        f"{len(features)} {len(BARCODES)} {len(nonzeros)}\n"
    )
    body = "".join(f"{r} {c} {v}\n" for (r, c, v) in nonzeros)
    with gzip.open(mtx_dir / "matrix.mtx.gz", "wt") as f:
        f.write(header + body)
    with gzip.open(mtx_dir / "barcodes.tsv.gz", "wt") as f:
        f.write("\n".join(BARCODES) + "\n")
    with gzip.open(mtx_dir / "features.tsv.gz", "wt") as f:
        f.write("".join(_feature_line(ft) for ft in features))

    # NO morphology image -> raster auto-skips.
    return bundle


def _all_cells_tags(out: Path) -> list[dict]:
    """Collect every cells_*.parquet tags map across all zoom partitions."""
    tags: list[dict] = []
    leaves = glob.glob(str(out / "features.parquet" / "zoom=*" / "cells_*.parquet"))
    assert leaves, "no cells_*.parquet partitions found"
    for leaf in leaves:
        t = pq.ParquetFile(leaf).read()  # per-leaf avoids hive `zoom` merge
        for row in t.column("tags").to_pylist():
            tags.append(dict(row))
    return tags


# ---------------------------------------------------------------------------
# Task 1 — facets enabled
# ---------------------------------------------------------------------------


@pytest.fixture
def converted(tmp_path):
    bundle = _build_bundle(tmp_path)
    out = tmp_path / "out"
    XeniumConverter().convert(
        str(bundle),
        str(out),
        {"facets": {"enabled": True}, "max_zoom": 1, "temp_dir": str(tmp_path / "t")},
    )
    return out


def test_no_expression_key_total_counts_present_in_every_cells_tag(converted):
    """(a) cells tile tags carry cell_id + total_counts ONLY — never expression."""
    tags = _all_cells_tags(converted)
    assert tags, "expected cells rows"
    for t in tags:
        assert "expression" not in t, f"expression leaked into a cells tag: {t}"
        assert "total_counts" in t, f"total_counts missing from a cells tag: {t}"
        assert "cell_id" in t, f"cell_id missing from a cells tag: {t}"


def test_expression_parquet_sorted_by_gene_nnz_rows(converted):
    """(b) facets/expression.parquet exists, gene non-decreasing, rows == nnz, has cell_id."""
    path = converted / "facets" / "expression.parquet"
    assert path.exists(), "facets/expression.parquet not written"
    table = pq.read_table(path)
    assert table.num_rows == len(NONZEROS), f"rows {table.num_rows} != nnz {len(NONZEROS)}"
    cols = set(table.column_names)
    assert {"cell_id", "gene", "count"} <= cols, f"columns {cols}"
    genes = table.column("gene").to_pylist()
    assert genes == sorted(genes), f"gene column not sorted ascending: {genes}"
    # The four nonzeros: GENE_A appears twice (cells 1 & 3), GENE_B once, GENE_C once.
    assert sorted(genes) == ["GENE_A", "GENE_A", "GENE_B", "GENE_C"]


def test_metadata_facets_block(converted):
    """(c) metadata.json facets block: ordered gene panel, storage=asset, key=cell_id."""
    meta = json.loads((converted / "metadata.json").read_text())
    assert "facets" in meta, "metadata.json missing facets block"
    facets = meta["facets"]
    assert facets["storage"] == "asset"
    assert facets["key"] == "cell_id"
    assert facets["layer"] == "cells"
    assert facets["fieldenums"]["gene"] == GENES
    assert "expr_tier" not in facets["fieldenums"]  # synthetic categorical dropped
    assert facets["fields"] == {"gene": "vector<int>"}
    # Assets: only the numeric-vector (gene) parquet facet, href relative to dataset dir.
    by_href = {a["href"]: a for a in facets["assets"]}
    assert "facets/expression.parquet" in by_href
    assert "facets/categorical.parquet" not in by_href
    expr_asset = by_href["facets/expression.parquet"]
    assert expr_asset["media_type"] == "application/vnd.apache.parquet"
    assert expr_asset["facet"] == "gene"
    assert expr_asset["layout"] == "long"
    assert expr_asset["sorted_by"] == "gene"
    assert expr_asset["rows"] == len(NONZEROS)


def test_no_categorical_parquet(converted):
    """(d) the synthetic expr_tier categorical was dropped — only the numeric-vector (gene) facet is
    emitted. A categorical facet returns when a dataset carries a REAL one (cell type / cluster / etc.).
    """
    assert not (converted / "facets" / "categorical.parquet").exists()


# ---------------------------------------------------------------------------
# Back-compat — no facets key => no facets/ dir, no metadata facets block
# ---------------------------------------------------------------------------


def test_no_facets_key_emits_no_facet_store(tmp_path):
    bundle = _build_bundle(tmp_path)
    out = tmp_path / "out_nofacets"
    XeniumConverter().convert(
        str(bundle),
        str(out),
        {"max_zoom": 1, "temp_dir": str(tmp_path / "t2")},
    )
    assert not (out / "facets").exists(), "facets/ dir written without facets config"
    meta = json.loads((out / "metadata.json").read_text())
    assert "facets" not in meta, "metadata.json gained a facets block without config"


# ---------------------------------------------------------------------------
# Task 1b — Zarr CSC companion (skipped when zarr absent)
# ---------------------------------------------------------------------------


def test_emit_zarr_appends_zarr_asset(tmp_path):
    pytest.importorskip("zarr")
    bundle = _build_bundle(tmp_path)
    out = tmp_path / "out_zarr"
    XeniumConverter().convert(
        str(bundle),
        str(out),
        {
            "facets": {"enabled": True, "emit_zarr": True},
            "max_zoom": 1,
            "temp_dir": str(tmp_path / "t3"),
        },
    )
    assert (out / "facets" / "expression.zarr").exists(), "expression.zarr not written"
    meta = json.loads((out / "metadata.json").read_text())
    media = [a["media_type"] for a in meta["facets"]["assets"]]
    assert "application/zarr" in media, f"no zarr asset declared: {media}"
    zarr_asset = next(a for a in meta["facets"]["assets"] if a["media_type"] == "application/zarr")
    assert zarr_asset["href"] == "facets/expression.zarr"
    assert zarr_asset["layout"] == "csc"


# ---------------------------------------------------------------------------
# Genes and proteins kept apart: one name under both types, and rows of other types
# ---------------------------------------------------------------------------

# Matrix-row order (1-based): two genes, three rows of other non-protein types, two proteins. ALPHA is
# both a gene (row 1) and a protein (row 6). Only rows 1 and 2 have an id of the Ensembl gene form.
MIXED = [
    ("ENSG00000000101", "ALPHA", "Gene Expression"),
    ("ENSG00000000102", "BETA", "Gene Expression"),
    ("NegControlProbe_00001", "NegControlProbe_00001", "Negative Control Probe"),
    ("Intergenic_1", "Intergenic_1", "Genomic Control"),
    ("DeprecatedCodeword_7", "DeprecatedCodeword_7", "Deprecated Codeword"),
    ("PROT_ALPHA", "ALPHA", "Protein Expression"),
    ("PROT_GAMMA", "GAMMA", "Protein Expression"),
]
MIXED_GENES = ["ALPHA", "BETA", "NegControlProbe_00001", "Intergenic_1", "DeprecatedCodeword_7"]
MIXED_PROTEINS = ["ALPHA", "GAMMA"]
MIXED_NONZEROS = [
    (1, 1, 4),  # ALPHA gene, cell 1
    (2, 1, 2),  # BETA, cell 1
    (6, 1, 690),  # ALPHA protein, cell 1
    (3, 2, 1),  # control probe, cell 2
    (5, 2, 3),  # deprecated codeword, cell 2
    (7, 2, 55),  # GAMMA protein, cell 2
    (1, 3, 7),  # ALPHA gene, cell 3
    (6, 3, 1200),  # ALPHA protein, cell 3
]
# Sums over the non-protein rows only.
MIXED_TOTALS = {"1": 6, "2": 4, "3": 7}
ENSEMBL = "https://identifiers.org/ensembl:"


def _emit(tmp_path, features=None, nonzeros=None, cfg=None):
    """Run the facet step alone on a tiny bundle; returns (out_dir, result)."""
    from mudm_tools.converters.xenium import _emit_facet_store

    bundle = _build_bundle(tmp_path, features, nonzeros)
    out = tmp_path / "out"
    out.mkdir()
    return out, _emit_facet_store(bundle / "cell_feature_matrix", out, cfg or {})


@pytest.fixture
def mixed(tmp_path):
    return _emit(tmp_path, MIXED, MIXED_NONZEROS)


def _rows(path, *columns):
    t = pq.read_table(path)
    return list(zip(*(t.column(c).to_pylist() for c in columns)))


def test_gene_store_holds_the_gene_rows_values_only(mixed):
    out, _ = mixed
    rows = _rows(out / "facets" / "expression.parquet", "cell_id", "gene", "count")
    assert [r for r in rows if r[1] == "ALPHA"] == [("1", "ALPHA", 4), ("3", "ALPHA", 7)]
    assert {r[1] for r in rows} == {
        "ALPHA",
        "BETA",
        "NegControlProbe_00001",
        "DeprecatedCodeword_7",
    }
    assert len(rows) == 5


def test_protein_store_holds_the_protein_rows_values_only(mixed):
    out, _ = mixed
    rows = _rows(out / "facets" / "protein.parquet", "cell_id", "protein", "intensity")
    assert rows == [("1", "ALPHA", 690), ("3", "ALPHA", 1200), ("2", "GAMMA", 55)]


def test_gene_store_columns_carry_source_id_and_type(mixed):
    out, _ = mixed
    path = out / "facets" / "expression.parquet"
    assert pq.read_schema(path).names == ["cell_id", "gene", "gene_id", "feature_type", "count"]
    per_gene = set(_rows(path, "gene", "gene_id", "feature_type"))
    assert per_gene == {
        ("ALPHA", "ENSG00000000101", "Gene Expression"),
        ("BETA", "ENSG00000000102", "Gene Expression"),
        ("NegControlProbe_00001", "NegControlProbe_00001", "Negative Control Probe"),
        ("DeprecatedCodeword_7", "DeprecatedCodeword_7", "Deprecated Codeword"),
    }


def test_protein_store_columns(mixed):
    out, _ = mixed
    schema = pq.read_schema(out / "facets" / "protein.parquet")
    assert schema.names == ["cell_id", "protein", "protein_id", "intensity"]
    assert str(schema.field("intensity").type) == "int32"
    ids = set(_rows(out / "facets" / "protein.parquet", "protein", "protein_id"))
    assert ids == {("ALPHA", "PROT_ALPHA"), ("GAMMA", "PROT_GAMMA")}


def test_block_lists_each_name_once_per_store(mixed):
    _, result = mixed
    facets = result["facets"]
    assert facets["fieldenums"] == {"gene": MIXED_GENES, "protein": MIXED_PROTEINS}
    assert facets["fields"] == {"gene": "vector<int>", "protein": "vector<int>"}
    assert "featuretypes" not in facets


def test_two_assets_gene_first_each_describing_itself(mixed):
    out, result = mixed
    gene, protein = result["facets"]["assets"]
    assert (gene["name"], gene["href"], gene["facet"]) == (
        "expression",
        "facets/expression.parquet",
        "gene",
    )
    assert (protein["name"], protein["href"], protein["facet"]) == (
        "protein",
        "facets/protein.parquet",
        "protein",
    )
    for asset, value in ((gene, "count"), (protein, "intensity")):
        assert asset["role"] == "facets"
        assert asset["layer"] == "cells" and asset["key"] == "cell_id" and asset["layout"] == "long"
        assert asset["value"] == value
        assert asset["sorted_by"] == asset["facet"]
        assert asset["fields"] == {asset["facet"]: "vector<int>"}
        assert asset["columns"] == pq.read_schema(out / asset["href"]).names
        assert asset["rows"] == pq.read_metadata(out / asset["href"]).num_rows
    assert "value_metric" not in protein and "value_scale" not in protein


def test_per_name_tables(mixed):
    out, result = mixed
    gene, protein = result["facets"]["assets"]
    assert gene["terms"] == {
        "href": "facets/expression_terms.parquet",
        "media_type": "application/vnd.apache.parquet",
        "key": "gene",
        "columns": ["gene", "gene_id", "feature_type", "uri"],
        "rows": 5,
    }
    assert _rows(out / gene["terms"]["href"], "gene", "gene_id", "feature_type", "uri") == [
        ("ALPHA", "ENSG00000000101", "Gene Expression", ENSEMBL + "ENSG00000000101"),
        ("BETA", "ENSG00000000102", "Gene Expression", ENSEMBL + "ENSG00000000102"),
        ("NegControlProbe_00001", "NegControlProbe_00001", "Negative Control Probe", None),
        ("Intergenic_1", "Intergenic_1", "Genomic Control", None),
        ("DeprecatedCodeword_7", "DeprecatedCodeword_7", "Deprecated Codeword", None),
    ]
    assert protein["terms"]["href"] == "facets/protein_terms.parquet"
    assert protein["terms"]["key"] == "protein"
    assert protein["terms"]["columns"] == ["protein", "protein_id", "feature_type"]
    assert _rows(out / protein["terms"]["href"], "protein", "protein_id", "feature_type") == [
        ("ALPHA", "PROT_ALPHA", "Protein Expression"),
        ("GAMMA", "PROT_GAMMA", "Protein Expression"),
    ]


def test_gene_vocabulary_has_a_term_for_ensembl_ids_only(mixed):
    _, result = mixed
    assert result["facets"]["vocabularies"] == {
        "gene": {
            "namespace": ENSEMBL,
            "terms": {
                "ALPHA": {"uri": ENSEMBL + "ENSG00000000101", "label": "ALPHA"},
                "BETA": {"uri": ENSEMBL + "ENSG00000000102", "label": "BETA"},
            },
        }
    }


def test_no_vocabulary_without_an_ensembl_id(tmp_path):
    _, result = _emit(tmp_path)  # the default matrix: ids like "ENSG_C"
    assert "vocabularies" not in result["facets"]


def test_large_panel_keeps_uris_in_the_table_only(tmp_path, monkeypatch):
    import mudm_tools.converters.xenium as xen

    monkeypatch.setattr(xen, "INLINE_VOCABULARY_MAX", 4)  # the mixed matrix has 5 gene-store names
    out, result = _emit(tmp_path, MIXED, MIXED_NONZEROS)
    assert "vocabularies" not in result["facets"]
    uris = dict(_rows(out / "facets" / "expression_terms.parquet", "gene", "uri"))
    assert uris["ALPHA"] == ENSEMBL + "ENSG00000000101"
    assert result["facets"]["fieldenums"]["gene"] == MIXED_GENES


def test_total_counts_sum_the_gene_rows_only(mixed):
    _, result = mixed
    assert result["total_counts"] == MIXED_TOTALS


def test_converted_cells_carry_gene_only_totals(tmp_path):
    bundle = _build_bundle(tmp_path, MIXED, MIXED_NONZEROS)
    out = tmp_path / "out"
    XeniumConverter().convert(
        str(bundle),
        str(out),
        {"facets": {"enabled": True}, "max_zoom": 1, "temp_dir": str(tmp_path / "t")},
    )
    seen = {t["cell_id"]: int(t["total_counts"]) for t in _all_cells_tags(out)}
    assert seen == MIXED_TOTALS
    meta = json.loads((out / "metadata.json").read_text())
    assert [a["name"] for a in meta["facets"]["assets"]] == ["expression", "protein"]


def test_protein_value_meaning_from_config(tmp_path):
    cfg = {"protein": {"value_metric": "mean intensity", "value_scale": 10}}
    _, result = _emit(tmp_path, MIXED, MIXED_NONZEROS, cfg)
    gene, protein = result["facets"]["assets"]
    assert protein["value_metric"] == "mean intensity" and protein["value_scale"] == 10
    assert "value_metric" not in gene and "value_scale" not in gene


def test_without_protein_rows_only_the_gene_store(tmp_path):
    out, result = _emit(tmp_path)
    facets = result["facets"]
    assert [a["name"] for a in facets["assets"]] == ["expression"]
    assert not (out / "facets" / "protein.parquet").exists()
    assert not (out / "facets" / "protein_terms.parquet").exists()
    assert {
        k: facets[k] for k in ("layer", "key", "storage", "layout", "fields", "fieldenums")
    } == {
        "layer": "cells",
        "key": "cell_id",
        "storage": "asset",
        "layout": "long",
        "fields": {"gene": "vector<int>"},
        "fieldenums": {"gene": GENES},
    }
    assert _rows(out / "facets" / "expression.parquet", "cell_id", "gene", "count") == [
        ("1", "GENE_A", 5),
        ("3", "GENE_A", 9),
        ("1", "GENE_B", 3),
        ("2", "GENE_C", 1),
    ]


def test_two_column_features_file_reads_as_gene_expression(tmp_path):
    features = [(f"ID_{g[-1]}", g) for g in GENES]
    out, result = _emit(tmp_path, features)
    types = {r[0] for r in _rows(out / "facets" / "expression.parquet", "feature_type")}
    assert types == {"Gene Expression"}
    assert result["facets"]["fieldenums"] == {"gene": GENES}


def test_name_twice_among_the_gene_rows_raises(tmp_path):
    features = MIXED[:4] + [("DeprecatedCodeword_7", "BETA", "Deprecated Codeword")] + MIXED[5:]
    with pytest.raises(ValueError, match="'BETA'.*ENSG00000000102.*DeprecatedCodeword_7"):
        _emit(tmp_path, features, MIXED_NONZEROS)


def test_missing_features_file_is_named_in_the_error(tmp_path):
    from mudm_tools.converters.xenium import _emit_facet_store

    bundle = _build_bundle(tmp_path)
    (bundle / "cell_feature_matrix" / "features.tsv.gz").unlink()
    with pytest.raises(FileNotFoundError, match=r"features\.tsv\.gz.*cell_feature_matrix\.h5"):
        _emit_facet_store(bundle / "cell_feature_matrix", tmp_path, {})


def test_sparse_per_cell_loader_uses_gene_rows_only(tmp_path):
    from mudm_tools.converters.xenium import _load_cell_expression_sparse

    bundle = _build_bundle(tmp_path, MIXED, MIXED_NONZEROS)
    got = _load_cell_expression_sparse(bundle / "cell_feature_matrix")
    assert json.loads(got["1"][0]) == {"ALPHA": 4, "BETA": 2}
    assert {cid: int(v[1]) for cid, v in got.items()} == MIXED_TOTALS


def test_dense_per_cell_loader_uses_gene_rows_only(tmp_path):
    from mudm_tools.converters.xenium import _load_xenium_expression_mtx

    bundle = _build_bundle(tmp_path, MIXED, MIXED_NONZEROS)
    by_cell, panel = _load_xenium_expression_mtx(bundle / "cell_feature_matrix", None)
    assert panel == MIXED_GENES
    assert by_cell["1"] == [4, 2, 0, 0, 0]


def test_zarr_companion_holds_the_gene_rows_only(tmp_path):
    zarr = pytest.importorskip("zarr")
    out, result = _emit(tmp_path, MIXED, MIXED_NONZEROS, {"emit_zarr": True})
    root = zarr.open_group(str(out / "facets" / "expression.zarr"), mode="r")
    assert list(root["var"]["gene"][:]) == MIXED_GENES
    assert list(root.attrs["shape"]) == [3, 5]
    asset = next(a for a in result["facets"]["assets"] if a["media_type"] == "application/zarr")
    assert asset["name"] == "expression_zarr" and asset["layer"] == "cells"
    names = [a["name"] for a in result["facets"]["assets"]]
    assert len(names) == len(set(names))


def test_features_line_without_a_name_is_reported(tmp_path):
    features = [("ONLY_AN_ID",)] + [(f"ID_{g[-1]}", g) for g in GENES[1:]]
    with pytest.raises(ValueError, match=r"features\.tsv\.gz, line 1"):
        _emit(tmp_path, features)
