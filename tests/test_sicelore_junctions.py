"""The same intron can have three different sources and count units."""

import gzip

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

import allos as al


def test_sicelore_matches_bam_and_model_coordinates(tmp_path, monkeypatch):
    # Synthetic UMI counts at real minus-strand junctions. Exercise multiple read blocks.
    monkeypatch.setattr("allos.io._tables._BLOCK_VALUES", 2)
    path = tmp_path / "test_juncmatrix.txt.gz"
    with gzip.open(path, "wt") as stream:
        stream.write(
            "junctionId\t001\tNA\n"
            "Myl6:128491033-128491720\t2\t0\n"
            "Myl6:128491764-128492059\t1\t1\n"
            "Myl6:128491033-128492059\t0\t5\n"
        )
    umis = al.io.read_sicelore_junctions(path, sample="demo")
    assert umis.obs_names.tolist() == umis.obs["barcode"].tolist() == ["001", "NA"]
    assert umis.obs["sample"].eq("demo").all()
    assert sparse.isspmatrix_csr(umis.X)
    assert umis.var["junction_id"].iloc[0] == "Myl6:128491033-128491720"
    assert umis.var["gene_symbol"].eq("Myl6").all()
    assert "chrom" not in umis.var and "strand" not in umis.var
    umis.X.data.fill(0)
    umis.write_h5ad(tmp_path / "umis.h5ad")
    umis = ad.read_h5ad(tmp_path / "umis.h5ad")
    np.testing.assert_array_equal(umis.layers["counts"].toarray(), [[2, 1, 0], [0, 1, 5]])

    td = al.io.read_gtf(al.datasets.mouse_gtf())
    bam, cells = al.datasets.mouse_bam()
    reads = al.io.read_bam_junctions(bam, cells, "Myl6", transcript_data=td)
    data = al.datasets.mouse_e18("s190")
    with pytest.warns(UserWarning):
        al.pp.annotate_transcripts(data, td)
        projected = al.get.project_counts(data, "junction", gene="Myl6")
    for result, source, unit, totals in [
        (umis, "sicelore", "umi", [2, 2, 5]),
        (reads, "bam", "read", [23, 24, 38]),
        (projected, "transcript", "assignment", [233, 233, 347]),
    ]:
        meta = result.uns["allos"]
        assert meta["coordinates"] == "0-based half-open"
        assert (meta["feature_type"], meta["source"], meta["unit"]) == ("junction", source, unit)
        aligned = result[:, umis.var_names]
        for col in ("start", "end"):
            np.testing.assert_array_equal(aligned.var[col], umis.var[col])
        np.testing.assert_array_equal(
            np.asarray(aligned.layers["counts"].sum(axis=0)).ravel(), totals
        )
        with pytest.raises(ValueError, match="transcript counts"):
            al.get.gene_counts(result)
        with pytest.raises(ValueError, match="transcript counts"):
            al.get.isoform_usage(result, "Myl6")
        with pytest.raises(ValueError, match="transcript counts"):
            al.get.qc_summary(result)


def test_stable_prefixes_and_empty_matrix(tmp_path):
    path = tmp_path / "matrix.tsv"
    path.write_text("junctionId\tA\n")
    assert al.io.read_sicelore_junctions(path).shape == (1, 0)
    path.write_text("junctionId\tA\nG1:1-3\t2\nG1:2-5\t0\nG2:1-3\t3\n")
    result = al.io.read_sicelore_junctions(path, gene_symbols=pd.Series({"G1": "S", "G2": "S"}))
    assert result.var_names.tolist() == ["G1:1-2", "G1:2-4", "G2:1-2"]
    assert result.var["gene_symbol"].eq("S").all()
    with pytest.raises(ValueError, match="gene_symbol"):
        al.io.read_sicelore_junctions(path, gene_symbols={"G1": "S"})


@pytest.mark.parametrize(
    "table",
    [
        "junctionId\tnbUmis\nA:1-3\t2\n",
        "junctionId\ta\ta\nA:1-3\t1\t2\n",
        "junctionId\ta\nA:1-3\t2\nA:01-03\t1\n",
        "junctionId\ta\nA:0-3\t1\n",
        "junctionId\ta\nA:1-2\t1\n",
        "junctionId\ta\nA:10-4\t2\n",
        "junctionId\ta\nA:1-3\t0.5\n",
        "junctionId\ta\nA:1-3\t-1\n",
        "junctionId\ta\nA:1-3\t\n",
        "junctionId\ta\n:A-B\t1\n",
        "geneId\ta\nA:1-3\t2\n",
    ],
)
def test_bad_input(tmp_path, table):
    path = tmp_path / "invalid.tsv"
    path.write_text(table)
    with pytest.raises(ValueError):
        al.io.read_sicelore_junctions(path)
