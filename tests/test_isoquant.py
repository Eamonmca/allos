"""Public IsoQuant reader on a native test output and small grouped examples."""

import gzip
from pathlib import Path

import anndata as ad
import numpy as np
import pytest
from scipy import sparse

import allos as al

MODELS = Path(__file__).parent / "data/isoquant/isoquant.transcript_model_counts.tsv"


def test_isoquant_models_and_summaries(tmp_path):
    ids = [
        "ENST00000467891.5",
        "ENST00000482442.1",
        "ENST00000490169.1",
        "ENST00000622558.4",
        "transcript1.chr22.nic",
        "transcript5.chr22.nnic",
    ]
    # The native count fixture has no annotation. Use synthetic groups for this test.
    symbols = dict.fromkeys(ids[:4], "ExampleA") | dict.fromkeys(ids[4:], "ExampleB")
    adata = al.io.read_isoquant(MODELS, gene_symbols=symbols)
    assert sparse.isspmatrix_csr(adata.X)
    assert adata.obs_names.tolist() == ["sample"]
    assert "sample" not in adata.obs
    assert adata.var_names.tolist() == ids
    assert adata.var["gene_symbol"].to_dict() == symbols
    np.testing.assert_array_equal(adata.X.toarray(), [[1, 230, 4, 40, 52, 72]])
    assert adata.X.sum() == 399
    assert adata.obsm["summary"].loc["sample"].to_dict() == {
        "__ambiguous": 4,
        "__no_feature": 0,
        "__not_aligned": 0,
    }

    path = tmp_path / "models.tsv.gz"
    path.write_bytes(gzip.compress(MODELS.read_bytes()))
    named = al.io.read_isoquant(str(path), sample="sample1", gene_symbols=symbols)
    assert named.obs_names.tolist() == named.obs["sample"].tolist() == ["sample1"]
    assert named.obsm["summary"].index.equals(named.obs_names)
    np.testing.assert_array_equal(named.X.toarray(), adata.X.toarray())


def test_isoquant_grouped_wide_and_linear_match(tmp_path):
    wide = tmp_path / "grouped.tsv"
    wide.write_text(
        "transcript_id\t001\tNA\t000\nTX.2\t3\t0\t0\n__ambiguous\t0\t4\t0\n001\t1\t2\t0\n"
    )
    linear = tmp_path / "grouped.linear.tsv.gz"
    linear.write_bytes(
        gzip.compress(
            b"feature_id\tgroup_id\tcount\nTX.2\t001\t3.00\n__ambiguous\tNA\t4\n"
            b"001\tNA\t2\n001\t001\t1\n001\t000\t0\n"
        )
    )
    symbols = {"001": "Myl6", "TX.2": "Clta"}
    for path in (wide, linear):
        adata = al.io.read_isoquant(path, sample="S1", gene_symbols=symbols)
        assert adata.obs_names.tolist() == ["001", "NA", "000"]
        assert adata.obs["sample"].tolist() == ["S1"] * 3
        assert adata.var_names.tolist() == ["TX.2", "001"]
        assert adata.var["gene_symbol"].tolist() == ["Clta", "Myl6"]
        np.testing.assert_array_equal(adata.X.toarray(), [[3, 1], [0, 2], [0, 0]])
        assert adata.obsm["summary"]["__ambiguous"].tolist() == [0, 4, 0]
    adata.write_h5ad(tmp_path / "grouped.h5ad")
    loaded = ad.read_h5ad(tmp_path / "grouped.h5ad")
    assert loaded.obsm["summary"].equals(adata.obsm["summary"])


def test_isoquant_one_group_without_summaries(tmp_path):
    path = tmp_path / "counts.tsv"
    path.write_text("#feature_id\tgroup-A\nTX1\t0\n")
    adata = al.io.read_isoquant(path, sample="S1", gene_symbols={"TX1": "Myl6"})
    assert adata.obs_names.tolist() == ["group-A"]
    assert adata.X.shape == (1, 1) and adata.X.sum() == 0
    assert "summary" not in adata.obsm


@pytest.mark.parametrize("symbols", [None, {"tx": "Myl6"}])
def test_isoquant_requires_symbol_for_exact_transcript_id(tmp_path, symbols):
    path = tmp_path / "counts.tsv"
    path.write_text("#feature_id\tcount\ntx.1\t1\n")
    with pytest.raises(ValueError, match="gene_symbol"):
        al.io.read_isoquant(path, gene_symbols=symbols)


@pytest.mark.parametrize(
    "contents",
    [
        "feature_id\tcount\n",
        "gene_id\tcount\nG\t1\n",
        "feature_id\tTPM\nA\t10\n",
        "feature_id\tCPM\nA\t100\n",
        "feature_id\tgroup_id\tTPM\nA\tB\t10\n",
        "feature_id\tx\tx\nA\t1\t2\n",
        "feature_id\tx\t\nA\t1\t2\n",
        "feature_id\tcount\nA\t1\nA\t2\n",
        "feature_id\tcount\n\t1\n",
        "feature_id\tcount\nA\t1.5\n",
        "feature_id\tcount\nA\t1.0000000000000001\n",
        "feature_id\tx\ty\nA\t1\n",
        "feature_id\tcount\n__ambiguous\t1\n",
        "feature_id\tcount\nA\t1\n__ambiguous\t2\n__ambiguous\t3\n",
        "feature_id\tcount\nA\t1\n__ambiguous\t-1\n",
        "feature_id\tgroup_id\nA\t1\n",
        "feature_id\tgroup_id\tcount\nA\tx\t0\nA\tx\t2\n",
        "feature_id\tgroup_id\tcount\nA\t\t3\n",
        "feature_id\tgroup_id\tcount\nA\tx\t\n",
        "feature_id\tgroup_id\tcount\nA\tx\t3\n__ambiguous\tx\t0.5\n",
    ],
)
def test_isoquant_invalid_tables(tmp_path, contents):
    path = tmp_path / "counts.tsv"
    path.write_text(contents)
    with pytest.raises(ValueError) as error:
        al.io.read_isoquant(path, gene_symbols={"A": "Myl6", "G": "Clta"})
    assert "gene_symbol" not in str(error.value)


@pytest.mark.parametrize(
    "kind", ["transcript_grouped_barcode_tpm", "gene_counts", "gene_grouped_counts", "normalized"]
)
def test_isoquant_rejects_wrong_input_even_with_integer_values(tmp_path, kind):
    path = tmp_path / f"sample.{kind}.tsv"
    path.write_text("feature_id\tA\tB\ntx\t100\t200\n")
    with pytest.raises(ValueError, match="raw transcript"):
        al.io.read_isoquant(path)
