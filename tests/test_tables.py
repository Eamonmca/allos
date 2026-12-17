"""Offline tests for native SiCeLoRe and FLAMES count tables."""

from importlib.resources import files
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

import allos as al


def test_sicelore_full_section():
    path = files("allos") / "resources/mouse/cbs1/CBS1_isomatrix.txt.gz"
    adata = al.io.read_sicelore(path)
    expected = al.datasets.mouse_spatial(full_section=True)
    assert sparse.isspmatrix_csr(adata.X)
    assert adata.obs_names.equals(expected.obs_names)
    assert adata.obs["barcode"].tolist() == expected.obs_names.tolist()
    pd.testing.assert_frame_equal(adata.var, expected.var)
    assert (adata.X != expected.X).nnz == 0
    unassigned = adata.obsm["unassigned"]
    assert sparse.isspmatrix_csr(unassigned)
    assert list(adata.uns["unassigned_genes"]) == expected.obsm["unassigned"].columns.tolist()
    np.testing.assert_array_equal(unassigned.toarray(), expected.obsm["unassigned"].to_numpy())


def test_sicelore_identifiers_and_multiple_undef_rows(tmp_path, monkeypatch):
    # Force one row per block to check ordering and aggregation across boundaries.
    monkeypatch.setattr("allos.io._tables._BLOCK_VALUES", 2)
    path = tmp_path / "isomatrix.txt"
    path.write_text(
        "geneId\ttranscriptId\t001\tNA\n"
        "Z\tundef\t4\t0\n"
        "NA\t001.01\t2\t0\n"
        "A\tundef\t3\t7\n"
        "Z\tundef\t1\t1\n"
        "001\t001.10\t0\t5.0\n"
    )
    a = al.io.read_sicelore(str(path), sample="sample1")
    assert a.obs_names.tolist() == a.obs["barcode"].tolist() == ["001", "NA"]
    assert a.obs["sample"].tolist() == ["sample1", "sample1"]
    assert a.var_names.tolist() == ["001.01", "001.10"]
    assert a.var["gene_symbol"].tolist() == ["NA", "001"]
    assert "nbExons" not in a.var
    np.testing.assert_array_equal(a.X.toarray(), [[2, 0], [0, 5]])
    a.write_h5ad(tmp_path / "counts.h5ad")
    restored = ad.read_h5ad(tmp_path / "counts.h5ad")
    assert list(restored.uns["unassigned_genes"]) == ["Z", "A"]
    np.testing.assert_array_equal(restored.obsm["unassigned"].toarray(), [[5, 3], [1, 7]])


def test_sicelore_stable_ids_and_unassigned_counts(tmp_path):
    path = tmp_path / "isomatrix.txt"
    gene = "ENSMUSG00000090841"
    path.write_text(f"geneId\ttranscriptId\tcell\n{gene}\tT.1\t2\n{gene}\tundef\t4\n")
    with pytest.raises(ValueError, match="gene_symbols"):
        al.io.read_sicelore(path)
    a = al.io.read_sicelore(path, gene_symbols={"T.1": "Myl6"})
    assert a.var.loc["T.1"].to_dict() == {"gene_id": gene, "gene_symbol": "Myl6"}
    assert a.uns["unassigned_genes"] == [gene]
    assert a.layers["counts"].sum() == 2 and a.obsm["unassigned"].sum() == 4
    a.write_h5ad(tmp_path / "sicelore.h5ad")
    saved = ad.read_h5ad(tmp_path / "sicelore.h5ad")
    genes = al.get.gene_counts(saved, include_unassigned=True)
    assert genes.var.at["Myl6", "gene_id"] == gene
    assert genes.X[0, 0] == 6 and saved.layers["counts"].sum() == 2


def test_flames_native_example():
    path = Path(__file__).parent / "data/flames/transcript_count.csv.gz"
    table = pd.read_csv(path)
    with pytest.raises(ValueError, match="gene_symbol"):
        al.io.read_flames(path)
    # Synthetic symbols for this counts-only fixture, shared within each gene.
    symbols = "Gene" + table.groupby("gene_id").ngroup().astype(str)
    symbols.index = table.transcript_id
    a = al.io.read_flames(path, sample="Lib10", gene_symbols=symbols)
    assert a.shape == (20, 30) and sparse.isspmatrix_csr(a.X)
    assert a.obs_names.tolist() == a.obs["barcode"].tolist() == table.columns[2:].tolist()
    assert a.obs["sample"].eq("Lib10").all()
    assert a.var_names.tolist() == table.transcript_id.tolist()
    assert a.var["gene_symbol"].tolist() == symbols.tolist()
    assert a.var["gene_id"].tolist() == table.gene_id.tolist()
    np.testing.assert_array_equal(a.X.toarray(), table.iloc[:, 2:].to_numpy().T)
    assert a.X.sum() == 839 and (a.X.sum(axis=0) == 0).sum() == 6


def test_flames_plain_string_labels(tmp_path):
    path = tmp_path / "transcript_count.csv"
    path.write_text('transcript_id,gene_id,001,010\n"tx,1",0007,4,0\nNA,NA,2,3\n')
    a = al.io.read_flames(path, gene_symbols={"tx,1": "Clta", "NA": "Myl6"})
    assert a.obs_names.tolist() == ["001", "010"]
    assert a.var_names.tolist() == ["tx,1", "NA"]
    assert a.var["gene_id"].tolist() == ["0007", "NA"]
    assert "unassigned" not in a.obsm
    np.testing.assert_array_equal(a.X.toarray(), [[4, 2], [0, 3]])


@pytest.mark.parametrize("bad", ["", "-1", "inf", "NaN", "1.5", "1.00000000000000001", "x"])
def test_invalid_counts_also_rejected_in_undef(tmp_path, bad):
    path = tmp_path / "test.txt"
    path.write_text(f"geneId\ttranscriptId\tcell\nG\ttx\t1\nG\tundef\t{bad}\n")
    with pytest.raises(ValueError):
        al.io.read_sicelore(path)


@pytest.mark.parametrize(
    "table",
    [
        "geneId\ttranscriptId\ta\ta\nG\ttx\t2\t3\n",
        "geneId\ttranscriptId\ta\nG\ttx\t2\nH\ttx\t1\n",
        "geneId\ttranscriptId\ta\nG\ttx\t1\n \tundef\t3\n",
        "geneId\ttranscriptId\ta\nG\ttx\t1\t2\n",
        "geneId\ttranscriptId\ta\n",
        "geneId\ttranscriptId\nG\ttx\n",
        "tx\tgene\ta\ntx\tG\t1\n",
    ],
)
def test_malformed_tables(tmp_path, table):
    path = tmp_path / "test.txt"
    path.write_text(table)
    with pytest.raises(ValueError):
        al.io.read_sicelore(path)
