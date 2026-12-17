"""Detected isoforms are counted by exact transcript ID after pooling."""

import numpy as np
import pandas as pd
import pytest

import allos as al


@pytest.fixture
def panel():
    counts = pd.DataFrame(
        {
            "ENSMUST00000107849.9": [1, 1, 1, 0],
            "ENSMUST00000107849.8": [2, 0, 0, 0],
            "novel": [0, 0, 2, 0],
            "other": [0, 0, 0, 8],
            "absent": [0, 0, 0, 0],
        },
        index=list("abcd"),
    )
    var = pd.DataFrame(
        {
            "gene_symbol": ["Clta", "Clta", "Shared", "Shared", "Zero"],
            "gene_id": ["ENSMUSG00000028478", "", "G2", "G1", "Z"],
        },
        index=counts.columns,
    )
    data = al.io.from_counts(counts, var=var)
    data.obs["group"] = pd.Categorical(["A", "A", "B", None], ["B", "unused", "A"])
    data.X = np.zeros(data.shape)
    return data


def test_pooled_counts_keep_versions_and_unmodelled_transcripts(panel):
    with pytest.warns(UserWarning, match="Matched 1"):
        al.pp.annotate_transcripts(panel, al.datasets.mouse_gtf())
    counts = al.get.isoforms_per_gene(panel)
    assert counts.index.equals(al.get.gene_counts(panel).var_names)
    assert counts.index.tolist() == ["Clta", "G2", "G1", "Zero"]
    assert counts.columns.tolist() == ["All"]
    assert counts["All"].tolist() == [2, 1, 1, 0]


def test_threshold_applies_after_pooling_and_groups_keep_order(panel):
    panel.layers["umi"] = panel.layers.pop("counts")
    by_group = al.get.isoforms_per_gene(panel, "group", layer="umi", min_counts=2)
    assert by_group.columns.tolist() == ["B", "A"]
    # In A, both Clta versions reach two counts, one across two observations.
    np.testing.assert_array_equal(by_group, [[0, 2], [1, 0], [0, 0], [0, 0]])
    ordered = al.get.isoforms_per_gene(panel, "group", layer="umi", groups=["A", "B"])
    assert ordered.columns.tolist() == ["A", "B"]
    assert ordered.loc["Clta"].tolist() == [2, 1]
    with pytest.raises(ValueError, match="counts"):
        al.get.isoforms_per_gene(panel)


@pytest.mark.parametrize(
    "options",
    [{"min_counts": 0}, {"min_counts": 1.5}, {"min_counts": True}, {"groups": ["unused"]}],
)
def test_invalid_selections(panel, options):
    with pytest.raises(ValueError):
        al.get.isoforms_per_gene(panel, "group", **options)
