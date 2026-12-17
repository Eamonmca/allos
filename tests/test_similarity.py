"""Splicing similarity uses covered cells, full gene totals and exact transcript IDs."""

import numpy as np
import pandas as pd
import pytest
from scipy import sparse

import allos as al


@pytest.fixture
def data():
    counts = np.array(
        [
            [9, 1, 0, 0, 0],
            [0, 1, 1, 2, 3],
            [0, 0, 0, 2, 3],
            [1, 2, 2, 8, 2],
            [4, 0, 1, 0, 0],
            [0, 100, 0, 0, 0],
        ]
    )
    obs = pd.DataFrame({"region": ["A", "A", "A", "B", "C", None]}, index=list("abcdef"))
    var = pd.DataFrame({"gene_symbol": ["Pkm"] * 3 + ["Clta"] * 2}, index=list("pqrst"))
    return al.io.from_counts(counts, obs=obs, var=var)


@pytest.mark.parametrize("matrix", [np.asarray, sparse.csr_matrix, sparse.csc_matrix])
def test_covered_means_and_hidden_denominator(data, matrix):
    data.X = np.full(data.shape, 0.1)
    data.layers["umi"] = matrix(data.layers.pop("counts").toarray())
    # A has two covered cells per gene. Its pooled p fraction would be 9/12.
    expected = pd.DataFrame(
        {"C": [0.8, 0, np.nan, np.nan], "A": [0.45, 0.3, 0.4, 0.6], "B": [0.2, 0.4, 0.8, 0.2]}
    ).rename_axis(columns="region")
    sim = al.get.isoform_similarity(
        data, "region", transcripts=list("pqst"), groups=["C", "A", "B"], layer="umi"
    )
    pd.testing.assert_frame_equal(sim, expected.corr(method="spearman"))


def test_sparse_clustering_only_densifies_group_summaries(data, monkeypatch):
    original = sparse.csr_matrix.toarray

    def checked(self, *args, **kwargs):
        assert self.shape[0] <= 3
        return original(self, *args, **kwargs)

    monkeypatch.setattr(sparse.csr_matrix, "toarray", checked)
    plain = al.get.isoform_similarity(data, "region")
    ordered = al.get.isoform_similarity(data, "region", cluster=True)
    assert ordered.index.tolist() == ["B", "A", "C"]
    pd.testing.assert_frame_equal(ordered, plain.loc[ordered.index, ordered.index])


def test_roundoff_does_not_break_tied_ranks():
    # A and B have identical mean PSI. Sparse summation can split 0.1 + 0.2 from 0.3.
    counts = np.array([[1, 3, 6], [2, 0, 8], [0, 0, 10], [1, 1, 8]])
    obs = pd.DataFrame({"region": ["A", "A", "A", "B"]}, index=list("abcd"))
    var = pd.DataFrame({"gene_symbol": ["Pkm"] * 3}, index=list("pqr"))
    data = al.io.from_counts(counts, obs=obs, var=var)
    sim = al.get.isoform_similarity(data, "region")
    assert sim.loc["A", "B"] == pytest.approx(1)


def test_undefined_correlations_and_unrecoverable_pseudobulk(data):
    sim = al.get.isoform_similarity(data, "region", transcripts=["s", "t"])
    assert sim.loc["C"].isna().all()
    assert sim.loc["A", "B"] == pytest.approx(-1)
    with pytest.raises(ValueError, match="defined correlations"):
        al.get.isoform_similarity(data, "region", transcripts=["s", "t"], cluster=True)
    with pytest.raises(ValueError, match="pseudobulk"):
        al.get.isoform_similarity(al.get.pseudobulk(data, "region"), "region")


def test_only_selected_genes_and_groups_require_matching_panels(data):
    with pytest.warns(UserWarning, match="Transcript panels differ"):
        combined = al.concat({"one": data[:3], "two": data[3:5, list("pqst")]}, join="outer")
    with pytest.raises(ValueError, match="panels"):
        al.get.isoform_similarity(combined, "region", transcripts=["p", "s"])
    sim = al.get.isoform_similarity(combined, "region", transcripts=["s", "t"])
    assert sim.loc["A", "B"] == pytest.approx(-1)
    subset = al.get.isoform_similarity(combined, "region", groups=["B", "C"])
    pd.testing.assert_frame_equal(
        subset, al.get.isoform_similarity(data[3:5, list("pqst")], "region")
    )
