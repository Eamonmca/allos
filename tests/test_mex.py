"""Small synthetic MEX files exercise the native transcript layouts."""

import gzip

import anndata as ad
import numpy as np
import pytest
from scipy import sparse

import allos as al

MATRIX = (
    "%%MatrixMarket matrix coordinate integer general\n% metadata\n3 2 3\n1 2 5\n2 1 4\n2 2 1\n"
)
FEATURES = (
    "unknown_00000\tENST00001.9\tGene Expression\n"
    "ENST00002.3\tSymbol\tGene Expression\n"
    "unknown_00002\tSTRG.1.1\tGene Expression\n"
)


def _write(
    folder, *, prefix="", gz=False, matrix=MATRIX, features=FEATURES, barcodes="001\nCC-1\n"
):
    for name, text in (
        ("matrix.mtx", matrix),
        ("features.tsv", features),
        ("barcodes.tsv", barcodes),
    ):
        if gz:
            (folder / f"{prefix}{name}.gz").write_bytes(gzip.compress(text.encode()))
        else:
            (folder / f"{prefix}{name}").write_text(text, encoding="utf-8")


@pytest.mark.parametrize("gz", [False, True])
def test_wf_single_cell(tmp_path, gz):
    folder = tmp_path / "run.transcript_raw_feature_bc_matrix"
    folder.mkdir()
    _write(folder, gz=gz)
    data = al.io.read_wf_single_cell(folder, sample="s1")
    assert sparse.isspmatrix_csr(data.X)
    np.testing.assert_array_equal(data.X.toarray(), [[0, 4, 0], [5, 1, 0]])
    assert data.obs_names.tolist() == data.obs["barcode"].tolist() == ["001", "CC-1"]
    assert data.obs["sample"].tolist() == ["s1", "s1"]
    assert data.var_names.tolist() == ["ENST00001.9", "ENST00002.3", "STRG.1.1"]
    assert data.var["feature_id"].tolist() == ["unknown_00000", "ENST00002.3", "unknown_00002"]
    assert data.var["feature_name"].tolist() == ["ENST00001.9", "Symbol", "STRG.1.1"]
    assert set(data.var["feature_type"]) == {"Gene Expression"}
    data.write_h5ad(tmp_path / "counts.h5ad")
    assert ad.read_h5ad(tmp_path / "counts.h5ad").var_names.equals(data.var_names)


def test_grouped_isoquant_mtx(tmp_path):
    prefix = "A.transcript_grouped_barcode_counts."
    matrix = MATRIX.replace("integer", "real").replace("1 2 5", "1 2 5.0")
    features = "tx.2\tName\n__ambiguous\t__ambiguous\nnovel.1\tnovel.1\n"
    _write(tmp_path, prefix=prefix, matrix=matrix, features=features)
    path = tmp_path / f"{prefix}matrix.mtx"
    compressed = tmp_path / f"{prefix}matrix.mtx.gz"
    compressed.write_bytes(gzip.compress(path.read_bytes()))
    path.unlink()
    data = al.io.read_isoquant(compressed, sample="lib")
    assert data.obs_names.tolist() == ["001", "CC-1"]
    assert data.var_names.tolist() == ["tx.2", "novel.1"]
    assert data.var["feature_name"].tolist() == ["Name", "novel.1"]
    assert data.obs["sample"].tolist() == ["lib", "lib"]
    assert data.obsm["summary"]["__ambiguous"].tolist() == [4, 1]
    np.testing.assert_array_equal(data.X.toarray(), [[0, 0], [5, 0]])


@pytest.mark.parametrize(
    "change",
    [
        {"barcodes": "one\n"},
        {"barcodes": "one\none\n"},
        {"features": "a\nb\n"},
        {"features": "unknown_00000\nb\nc\n"},
        {"features": FEATURES.replace("STRG.1.1", "ENST00001.9")},
        {"matrix": MATRIX.replace("integer", "real").replace("1 2 5", "1 2 1.5")},
        {"matrix": MATRIX.replace("2 2 1", "2 1 1")},
        {"matrix": MATRIX.replace("coordinate", "array")},
    ],
)
def test_wf_invalid_mex(tmp_path, change):
    _write(tmp_path, **change)
    with pytest.raises(ValueError):
        al.io.read_wf_single_cell(tmp_path)


@pytest.mark.parametrize("kind", ["gene_raw", "transcript_processed", "transcript_normalized"])
def test_wf_rejects_non_counts_by_name(tmp_path, kind):
    with pytest.raises(ValueError, match="raw transcript"):
        al.io.read_wf_single_cell(tmp_path / f"A.{kind}_feature_bc_matrix")


def test_wf_missing_or_ambiguous_sidecar(tmp_path):
    _write(tmp_path, features="a\nb\nc\n")
    labels = tmp_path / "features.tsv"
    (tmp_path / "features.tsv.gz").write_bytes(gzip.compress(labels.read_bytes()))
    with pytest.raises(ValueError, match="both"):
        al.io.read_wf_single_cell(tmp_path)
    (tmp_path / "barcodes.tsv").unlink()
    (tmp_path / "features.tsv.gz").unlink()
    with pytest.raises(FileNotFoundError, match="barcodes"):
        al.io.read_wf_single_cell(tmp_path)
