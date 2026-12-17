"""Transcript structures travel with the analysis through native H5AD operations."""

import shutil
import subprocess
import sys

import anndata as ad
import numpy as np
import pandas as pd
import pytest

import allos as al


def test_query_and_save_again_without_the_gtf(tmp_path):
    source = al.datasets.mouse_spatial(full_section=True)
    data = source.copy()
    totals = np.asarray(data.X.sum(axis=1)).ravel()
    data.X = data.X.multiply((1e4 / np.maximum(totals, 1))[:, None]).tocsr()
    data.X.data = np.log1p(data.X.data)
    gtf = tmp_path / "temporary.gtf"
    shutil.copyfile(al.datasets.mouse_gtf(), gtf)
    with pytest.warns(UserWarning):
        al.pp.annotate_transcripts(data, gtf)
    data.write_h5ad(tmp_path / "section.h5ad")
    gtf.unlink()

    # Neither a cache in the writer nor a live object in .uns can satisfy this test.
    program = """
import anndata as ad
import allos as al

data = ad.read_h5ad("section.h5ad")
td = al.get.transcripts(data, gene="Myl6")
assert len(td.transcript_ids) == 2
assert td.get_transcript_length("ENSMUST00000164181.1") == 665
data.write_h5ad("again.h5ad")
"""
    subprocess.run([sys.executable, "-I", "-c", program], cwd=tmp_path, check=True, timeout=60)
    restored = ad.read_h5ad(tmp_path / "again.h5ad")
    assert restored.var_names.equals(source.var_names)
    assert (restored.layers["counts"] != source.X).nnz == 0
    assert (restored.X != data.X).nnz == 0
    pd.testing.assert_frame_equal(restored.obs, source.obs)
    pd.testing.assert_frame_equal(restored.obsm["unassigned"], source.obsm["unassigned"])
    np.testing.assert_array_equal(restored.obsm["spatial"], source.obsm["spatial"])
    assert len(al.get.transcripts(restored).transcript_ids) == 23
    assert len(al.get.transcripts(restored, gene="Clta").transcript_ids) == 5
    myl6 = restored[:, restored.var["gene_symbol"] == "Myl6"]
    assert myl6.n_vars == 10 and myl6.layers["counts"].sum() == 9719


def test_reordered_subset_keeps_only_its_models(tmp_path):
    data = al.datasets.mouse_spatial()
    reference = al.io.read_gtf(al.datasets.mouse_gtf())
    al.pp.annotate_transcripts(data, reference)
    ids = data.var_names[data.var["gene_symbol"] == "Clta"][::-2]
    subset = data[:10, ids].copy()
    path = tmp_path / "subset.h5ad"
    subset.write_h5ad(path)
    restored = ad.read_h5ad(path)
    td = al.get.transcripts(restored)
    assert td.transcript_ids.equals(ids)
    assert td.gene_symbols.tolist() == ["Clta"] * 3
    for tid in ids:
        expected, actual = reference.arrays(tid), td.arrays(tid)
        for key in ("exons", "cds", "cds_phase", "junctions"):
            np.testing.assert_array_equal(actual[key], expected[key])
    restored.X.data.fill(0)
    assert (ad.read_h5ad(path).X != subset.X).nnz == 0
