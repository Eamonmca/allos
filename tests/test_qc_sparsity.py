"""One set of detection rules across cell, transcript and gene summaries."""

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

import allos as al
from allos import _qc


@pytest.mark.parametrize("fmt", ["csr", "csc"])
def test_blocked_support_handles_duplicates_empty_rows_and_high_depth(fmt, monkeypatch):
    # A duplicate in the first cell, explicit zeros, a run of empty cells, and
    # a four-transcript cell that exceeds the block size. X is absent.
    high = 2**32
    counts = sparse.csr_matrix(
        (
            [high, 1, 1, 0, 9, 2, 1, 3, 7, 0],
            [2, 0, 2, 1, 0, 1, 2, 3, 1, 2],
            [0, 3, 4, 4, 4, 4, 8, 10, 10],
        ),
        shape=(8, 4),
    ).asformat(fmt)
    before = counts.copy()
    var = pd.DataFrame({"gene_symbol": list("ABAB")}, index=list("wxyz"))
    data = ad.AnnData(var=var, layers={"counts": counts})
    monkeypatch.setattr(_qc, "_BLOCK_NNZ", 2)
    obs, tx = al.pp.calculate_qc_metrics(data)
    assert obs.n_genes_multi_isoform.tolist() == [1, 0, 0, 0, 0, 2, 0, 0]
    assert obs.n_genes_by_counts.tolist() == [1, 0, 0, 0, 0, 2, 1, 0]
    assert obs.n_transcripts_by_counts.tolist() == [2, 0, 0, 0, 0, 4, 1, 0]
    assert tx.n_cells_by_counts.tolist() == [2, 2, 2, 1]
    assert tx.total_counts.tolist() == [10, 9, high + 2, 3]
    preview = al.pp.filter_transcripts(data, min_cells=2, preview=True)
    pd.testing.assert_frame_equal(preview[tx.columns], tx)
    genes = al.pp.filter_genes(data, min_cells=2, preview=True)
    assert genes.total_counts.tolist() == [high + 12, 12]
    assert genes.n_cells_by_counts.tolist() == [2, 2]
    assert genes.n_isoforms_by_counts.tolist() == [2, 2]
    assert genes.keep.all()
    for attr in ("data", "indices", "indptr"):
        np.testing.assert_array_equal(getattr(counts, attr), getattr(before, attr))
