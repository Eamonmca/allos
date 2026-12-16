"""QC comparisons use the same raw quartiles for separate and joined samples."""

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from allos import _qc
from allos.get import compare_qc


@pytest.fixture
def joined():
    counts = sparse.csr_matrix([[0, 0, 3], [0, 0, 0], [10, 0, 1], [2, 1, 1]])
    data = ad.AnnData(
        np.full(counts.shape, 0.125),
        var=pd.DataFrame({"gene_symbol": list("AAB")}, index=list("xyz")),
        layers={"umi": counts},
    )
    data.obs["sample"] = pd.Categorical(["b", "a", None, "a"], categories=["a", "unused", "b"])
    data.obsm["unassigned"] = pd.DataFrame({"A": [1, 0, 7, 4], "B": 0}, index=data.obs_names)
    return data


@pytest.mark.parametrize("limits", [{}, {"min_counts": 3, "min_transcripts": 2}])
def test_grouped_comparison_reuses_observation_metrics(joined, monkeypatch, limits):
    libraries = {label: joined[joined.obs["sample"] == label].copy() for label in ("a", "b")}
    expected = compare_qc(libraries, layer="umi", **limits)
    calls = []
    metrics = _qc.metrics

    def track(data, *args, **kwargs):
        calls.append(data)
        return metrics(data, *args, **kwargs)

    monkeypatch.setattr(_qc, "metrics", track)
    result = compare_qc(joined, groupby="sample", layer="umi", **limits)
    assert calls == [joined]
    pd.testing.assert_frame_equal(result, expected)
    assert result.n_obs.tolist() == [2, 1]
    assert result.pct_counts_assigned.tolist() == [50, 75]
    for metric, maximum in zip(
        ("counts", "transcripts", "genes", "multi_isoform_genes"), (4, 3, 2, 1), strict=True
    ):
        for q in (25, 75):
            assert result.loc["a", f"q{q}_{metric}"] == maximum * q / 100


@pytest.mark.parametrize("measured_b", [[False, False, True], [True, False, True]])
def test_grouped_comparison_uses_measured_panels(joined, measured_b):
    joined.layers["umi"] = sparse.csr_matrix([[0, 0, 3], [0, 0, 0], [0, 0, 0], [2, 1, 0]])
    joined.uns["allos"] = {"concat_label": "sample"}
    joined.varm["allos_measured"] = pd.DataFrame(
        {"b": measured_b, "a": [True, True, False]}, index=joined.var_names
    )
    with pytest.warns(UserWarning, match="medians and thresholds"):
        result = compare_qc(joined, groupby="sample", layer="umi")
    assert result.n_vars.tolist() == [2, sum(measured_b)]
    joined.obs["batch"] = 1
    result = compare_qc(joined, groupby="batch", layer="umi")
    assert result.index.tolist() == [1] and result.n_vars.tolist() == [3]


def test_grouped_comparison_requires_observed_groups(joined):
    with pytest.raises(ValueError, match="groupby"):
        compare_qc(joined, layer="umi")
    with pytest.raises(ValueError, match="groupby"):
        compare_qc({"a": joined, "b": joined}, groupby="sample", layer="umi")
    joined.obs["sample"] = None
    with pytest.raises(ValueError, match="No observed groups"):
        compare_qc(joined, groupby="sample", layer="umi")
