"""Small, synthetic H5ADs for the dashboard's read-only data adapter."""

import gzip

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

import allos as al
from allos.dashboard import _data as ds


def example():
    return ad.AnnData(
        X=np.array([[0, 0, 0], [1, 0, 2], [4, 8, 0], [0, 0, 0], [2, 1, 4]]),
        obs=pd.DataFrame({"group": ["A", "A", "B", "B", "B"]}, index=list("abcde")),
        var=pd.DataFrame(
            {"gene_id": ["Alpha", "Beta", "Alpha"], "tx": ["t1", "t2", "t3"]},
            index=["0", "1", "2"],
        ),
        obsm={"X_umap": np.arange(10).reshape(5, 2)},
    )


@pytest.mark.parametrize("layout", [np.array, sparse.csr_matrix, sparse.csc_matrix])
def test_one_gene_counts_and_metadata(tmp_path, monkeypatch, layout):
    path = tmp_path / "data.h5ad"
    a = example()
    a.layers["raw"] = layout(a.X)
    a.X = np.log1p(a.X)
    a.write_h5ad(path)
    original = path.read_bytes()
    monkeypatch.setattr(ds, "_BLOCK", 2)  # exercise CSR blocks split within a row
    info = ds.probe(path)
    assert (info["n_obs"], info["n_vars"]) == a.shape
    assert info["has_x"] and info["layers"] == ["raw"]
    assert info["preview"].index.equals(a.var_names)
    idx = ds.open_index(path, "gene_id", "tx")
    assert idx.genes == ("Alpha", "Beta") and idx.embeddings == ("X_umap",)
    result = ds.load_gene(idx, "Alpha", "raw", basis="X_umap")
    assert result.var_names.tolist() == ["t1", "t3"]
    assert "gene_id" not in result.var and "original_gene_id" in result.var
    np.testing.assert_array_equal(result.layers["counts"].toarray(), example().X[:, [0, 2]])
    np.testing.assert_array_equal(result.obsm["X_umap"], a.obsm["X_umap"])
    pd.testing.assert_frame_equal(result.obs, idx.obs)
    result.X.data[:] = 0
    assert result.layers["counts"].sum() == 13
    with pytest.raises(ValueError, match="Fractional"):
        ds.load_gene(idx, "Alpha")
    assert path.read_bytes() == original


def test_probe_skips_matrices_and_csr_reads_are_bounded(tmp_path, monkeypatch):
    path = tmp_path / "data.h5ad"
    a = example()
    a.layers["raw"] = sparse.csr_matrix(a.X)
    a.write_h5ad(path)
    monkeypatch.setattr(ds, "_BLOCK", 2)
    original = ds.h5py.Dataset.__getitem__
    reads = []

    def inspect(node, selection, *args, **kwargs):
        assert node.name != "/X"
        if node.name in {"/layers/raw/data", "/layers/raw/indices"}:
            assert isinstance(selection, slice) and selection.stop - selection.start <= 2
            reads.append(node.name)
        return original(node, selection, *args, **kwargs)

    monkeypatch.setattr(ds.h5py.Dataset, "__getitem__", inspect)
    ds.probe(path)
    idx = ds.open_index(path, "gene_id")
    assert not reads
    ds.load_gene(idx, "Beta", "raw")
    assert reads.count("/layers/raw/indices") == 4


def test_shared_and_unnamed_genes_stay_separate(tmp_path):
    path = tmp_path / "data.h5ad"
    a = example()
    ids = [f"ENSG{i:011d}.1" for i in range(3)]
    a.var["gene_id"] = ids
    a.var["gene_name"] = ["Shared", "Shared", ids[2].split(".")[0]]
    a.write_h5ad(path)
    idx = ds.open_index(path, "gene_name", "tx")
    assert set(idx.genes) == set(ids) and idx.unresolved == 1
    assert idx.labels[ids[0]] == f"Shared · {ids[0]}"
    assert idx.loci == dict(zip(ids, ids, strict=True))
    with pytest.raises(ValueError, match="No transcripts"):
        ds.load_gene(idx, "Shared")
    for pos, gid in enumerate(ids):
        selected = ds.load_gene(idx, gid)
        assert selected.var_names.tolist() == [f"t{pos + 1}"]
        usage = al.get.isoform_usage(selected, gid, "group")
        assert usage.transcript_count.sum() == a.X[:, pos].sum()


def test_numeric_and_missing_gene_names(tmp_path):
    path = tmp_path / "data.h5ad"
    a = example()
    a.var["gene_id"] = [12, 14, 12]
    a.var["geneId"] = ["Alpha", "42", None]
    a.var["gene_name"] = ["Alpha", "", "Alpha"]
    a.write_h5ad(path)
    idx = ds.open_index(path, "geneId")
    assert (idx.genes, idx.recovered, idx.unresolved) == (("Alpha",), 1, 1)
    assert idx.var.original_gene_id.tolist() == [12, 14, 12]
    assert ds.load_gene(idx, "Alpha").n_vars == 2


def test_partial_ids_and_unnamed_siblings(tmp_path):
    path = tmp_path / "data.h5ad"
    a = example()
    a.var["gene_name"] = a.var["gene_id"]
    a.var["gene_id"] = ["G1", "G2", ""]
    a.write_h5ad(path)
    idx = ds.open_index(path, "gene_name")
    for query in ("G1", "Alpha"):
        assert ds.load_gene(idx, query).var_names.tolist() == ["0", "2"]
    a.var["gene_id"] = ["G1", "G2", "G1"]
    a.var["gene_name"] = ["Alpha", "Beta", ""]
    a.write_h5ad(path)
    idx = ds.open_index(path, "gene_name")
    assert idx.recovered == 1 and ds.load_gene(idx, "Alpha").n_vars == 2


def test_gtf_name_recovery_cache_and_attached_models(tmp_path, monkeypatch):
    path = tmp_path / "data.h5ad"
    a = example()
    a.var["gene_id"] = ["Alpha", "", "Alpha"]
    a.write_h5ad(path)
    gtf = tmp_path / "models.gtf.gz"
    rows = "".join(
        f'1\ts\texon\t{start}\t{start + 12}\t.\t+\t.\ttranscript_id "t{i}"; gene_name "{name}";\n'
        for start in [1, 35]
        for i, name in enumerate(["Alpha", "Beta", "Alpha"], 1)
    )
    gtf.write_bytes(gzip.compress(rows.encode()))
    monkeypatch.setenv("ALLOS_GTF_CACHE", str(tmp_path / "cache"))
    monkeypatch.setattr(ds, "_INDEX_MIN", 1)
    idx = ds.open_index(path, "gene_id", "tx", gtf)
    assert idx.recovered == 1 and idx.genes == ("Alpha", "Beta")
    monkeypatch.setattr(ds, "_gtf_rows", lambda p: pytest.fail("Scanned the GTF twice"))
    result = ds.load_gene(idx, "Alpha", gtf=gtf)
    assert al.get.transcripts(result).transcript_ids.tolist() == ["t1", "t3"]
    out = tmp_path / "annotated.h5ad"
    result.write_h5ad(out)
    assert ds.probe(out)["has_models"]
    restored = ds.load_gene(ds.open_index(out, "gene_symbol"), "Alpha")
    assert al.get.transcripts(restored).transcript_ids.tolist() == ["t1", "t3"]


def test_gtf_gene_version_and_failure_fallback(tmp_path):
    path = tmp_path / "data.h5ad"
    a = example()
    base = "ENSG00000000001"
    a.var["gene_id"] = [base + ".1", "Beta", base + ".1"]
    a.write_h5ad(path)
    idx = ds.open_index(path, "gene_id", "tx")
    gtf = tmp_path / "models.gtf"
    for gid in [base, base + ".2"]:
        gtf.write_text(
            "".join(
                f'1\ts\texon\t1\t12\t.\t+\t.\ttranscript_id "{tid}"; gene_id "{gid}"; gene_name "{base}";\n'
                for tid in ["t1", "t3"]
            )
        )
        if gid == base:
            result = ds.load_gene(idx, base + ".1", gtf=gtf)
            assert len(al.get.transcripts(result, gene=base + ".1")) == 2
        else:
            with pytest.warns(UserWarning, match="Different gene IDs"):
                result = ds.load_gene(idx, base + ".1", gtf=gtf)
            assert (
                "allos_annotation_warning" in result.uns and "allos_transcripts" not in result.varm
            )
            assert result.layers["counts"].sum() == 13


def test_invalid_sources_and_changed_file(tmp_path):
    path = tmp_path / "data.h5ad"
    a = example()
    a.layers["raw"] = a.X
    a.X = None
    a.write_h5ad(path)
    assert not ds.probe(path)["has_x"]
    with pytest.raises(ValueError, match="unique"):
        ds.open_index(path, "gene_id", "gene_id")
    idx = ds.open_index(path, "gene_id")
    with pytest.raises(ValueError, match="No .X"):
        ds.load_gene(idx, "Alpha")
    with pytest.raises(ValueError, match="No count layer"):
        ds.load_gene(idx, "Alpha", "missing")
    a.uns["allos"] = {"feature_type": "junction"}
    a.write_h5ad(path)
    with pytest.raises(ValueError, match="changed"):
        ds.load_gene(idx, "Alpha", "raw")
    with pytest.raises(ValueError, match="junction counts"):
        ds.open_index(path, "gene_id")
