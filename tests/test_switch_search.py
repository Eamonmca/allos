"""Public contract and numerical checks for pooled SwitchSearch."""

import numpy as np
import pandas as pd
import pytest
from scipy import stats

import allos as al


def _data(counts, labels, symbols):
    obs = pd.DataFrame({"group": labels}, index=[f"c{i}" for i in range(len(labels))])
    var = pd.DataFrame({"gene_symbol": symbols}, index=[f"t{i}.1" for i in range(len(symbols))])
    return al.io.from_counts(np.asarray(counts), obs=obs, var=var)


def _screen(adata, **kwargs):
    return al.tl.switch_search(adata, "group", method="pooled", **kwargs)


def test_residual_counts_and_full_gene_effects_match_usage():
    # A and B have identical residual totals but different minor isoform shares.
    counts = [[40, 4, 7, 3], [24, 16, 3, 3], [20, 64, 3, 13], [999, 999, 0, 0]]
    data = _data(counts, ["A", "A", "B", None], ["Clta"] * 4)
    data.X = np.full(data.shape, 0.1)
    summary = _screen(data)
    assert len(summary) == 1
    row = summary.iloc[0]
    expected = stats.chi2_contingency([[64, 20, 16], [20, 64, 16]], correction=False)
    assert (row.method, row.test, row.n_tested) == ("pooled", "chi2", 2)
    assert row.p_value == pytest.approx(expected.pvalue, abs=0)
    assert row.p_value_adj == pytest.approx(row.p_value, abs=0)
    assert row.delta_pi == pytest.approx(0.51)
    assert row.dominance_switch
    assert (row.dominant_transcript_1, row.dominant_transcript_2) == ("t0.1", "t1.1")
    assert (row.gene_count_1, row.gene_count_2) == (100, 100)
    tx = _screen(data, level="transcript").set_index("transcript_id").loc[data.var_names]
    assert tx.tested.tolist() == [True, True, False, False]
    np.testing.assert_allclose(tx.delta_psi, [0.44, -0.44, 0.07, -0.07])
    usage = al.get.isoform_usage(data, "Clta", groupby="group")
    for side, label in enumerate(["A", "B"], 1):
        ref = usage[usage.group == label].set_index("transcript_id").loc[tx.index]
        np.testing.assert_allclose(tx[f"psi_{side}"], ref.psi)
        np.testing.assert_array_equal(tx[f"count_{side}"], ref.transcript_count)
    np.testing.assert_array_equal(data.layers["counts"].toarray(), counts)
    np.testing.assert_array_equal(data.X, 0.1)
    data.layers["dense"] = np.asarray(counts)
    pd.testing.assert_frame_equal(summary, _screen(data, layer="dense"))


def test_threshold_inclusive_across_groups_and_no_switch_on_a_tie():
    data = _data([[15, 15, 59, 14], [29, 15, 35, 15]], ["A", "B"], ["A", "A", "B", "B"])
    result = _screen(data)
    assert result.gene_symbol.tolist() == ["A"]
    assert pd.isna(result.dominant_transcript_1.iloc[0])
    assert not result.dominance_switch.iloc[0]
    assert _screen(data, min_counts=31).empty


@pytest.mark.filterwarnings("error::RuntimeWarning")
def test_gene_absent_in_one_group_cannot_be_tested():
    data = _data([[40, 35, 38, 32], [0, 0, 34, 36]], ["A", "B"], ["G", "G", "H", "H"])
    result = _screen(data)
    assert result.gene_symbol.tolist() == ["H"]


def test_adjust_once_per_gene_and_contrast_before_expansion():
    counts = [[68, 32, 85, 65, 50], [50, 50, 70, 60, 70], [42, 58, 60, 60, 80]]
    data = _data(counts, ["A", "B", "C"], ["G"] * 5)
    data.var["gene_id"] = ["g1"] * 2 + ["g2"] * 3
    keys = ["gene_id", "group_1", "group_2"]
    genes = _screen(data).set_index(keys).sort_index()
    assert len(genes) == 6 and genes.index.is_unique
    assert set(genes.gene_symbol) == {"G"}
    expected = stats.false_discovery_control(genes.p_value)
    np.testing.assert_allclose(genes.p_value_adj, expected)
    tx = _screen(data, level="transcript").set_index(keys)
    assert len(tx) == 15
    np.testing.assert_allclose(tx.p_value_adj, genes.p_value_adj.reindex(tx.index))


def test_fisher_exact_and_reproducible_monte_carlo_with_reversed_groups():
    data = _data([[30, 0, 32, 4, 0], [0, 3, 1, 1, 1]], ["A", "B"], ["G", "G", "H", "H", "H"])
    options = dict(min_counts=1, seed=123, n_sim=499, level="transcript")
    forward = _screen(data, **options).set_index("transcript_id")
    reverse = _screen(data, groups=["B", "A"], **options).set_index("transcript_id")
    assert (reverse.group_1 == "B").all() and (reverse.group_2 == "A").all()
    assert forward.loc["t0.1", "test"] == "fisher"
    assert forward.loc["t0.1", "p_value"] == pytest.approx(
        stats.fisher_exact([[30, 0], [0, 3]]).pvalue
    )
    assert forward.loc["t2.1", "test"] == "fisher_mc"
    assert 1 / 500 <= forward.loc["t2.1", "p_value"] <= 1
    reverse = reverse.loc[forward.index]
    np.testing.assert_array_equal(reverse.p_value, forward.p_value)
    np.testing.assert_allclose(reverse.delta_psi, -forward.delta_psi)
    np.testing.assert_allclose(reverse.delta_pi, forward.delta_pi)


def test_incomplete_measurement_excludes_only_affected_genes():
    data = _data([[80, 20, 60, 40, 0], [20, 80, 20, 40, 40]], ["A", "B"], ["G"] * 2 + ["H"] * 3)
    with pytest.warns(UserWarning, match="panels differ"):
        joined = al.concat({"one": data[:1, :4].copy(), "two": data[1:].copy()})
    with pytest.warns(UserWarning, match="unmeasured"):
        result = _screen(joined)
    assert result.gene_symbol.tolist() == ["G"]


def test_explicit_method_and_count_input():
    data = _data([[80, 20], [20, 80]], ["A", "B"], ["G"] * 2)
    with pytest.raises(TypeError):
        al.tl.switch_search(data, "group")
    with pytest.raises(ValueError):
        al.tl.switch_search(data, "group", method="auto")
    data.layers["other"] = np.full(data.shape, 0.5)
    with pytest.raises(ValueError, match="Fractional"):
        _screen(data, layer="other")
    del data.layers["counts"]
    with pytest.raises(ValueError, match="counts"):
        _screen(data)


@pytest.mark.parametrize("feature", ["gene", "exon", "junction"])
def test_only_transcript_counts(feature):
    data = _data([[80, 20], [20, 80]], ["A", "B"], ["G"] * 2)
    data.uns["allos"] = {"feature_type": feature}
    with pytest.raises(ValueError, match="transcript"):
        _screen(data)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"level": "cell"},
        {"groups": ["A"]},
        {"groups": ["A", "A"]},
        {"groups": ["B", "Z"]},
        {"min_counts": -1},
        {"min_gene_counts": 3},
        {"n_sim": 0},
        {"seed": -1},
        {"replicate": "donor"},
    ],
)
def test_invalid_options(kwargs):
    data = _data([[80, 20], [20, 80]], ["A", "B"], ["G"] * 2)
    with pytest.raises(ValueError):
        _screen(data, **kwargs)


def test_pooled_null_filter_does_not_select_observed_differences():
    # Identical usage probabilities. Requiring 30 in either group for both
    # isoforms selected 157 genes, each forced to have a >=20 pp change.
    n = 10_000
    first = np.random.default_rng(42).binomial(50, 0.5, (2, n))
    counts = np.stack([first, 50 - first], axis=-1).reshape(2, -1)
    data = _data(counts, ["A", "B"], np.repeat([f"g{i}" for i in range(n)], 2))
    result = _screen(data)
    assert len(result) == n
    assert (result.p_value_adj > 0.05).all()


def test_unequal_depth_uses_conditional_tails():
    # The smallest expectation is 8, yet Pearson overstates the evidence.
    table = [[20, 80], [68, 932]]
    row = _screen(_data(table, ["A", "B"], ["G"] * 2)).iloc[0]
    assert row.test == "fisher"
    assert row.p_value == pytest.approx(stats.fisher_exact(table).pvalue)
    wider = _data([[20, 20, 60], [68, 200, 732]], ["A", "B"], ["G"] * 3)
    assert _screen(wider).iloc[0].test == "fisher_mc"


def test_seed_stable_across_unrelated_genes_and_transcript_permutations():
    data = _data([[28, 42, 3, 0], [41, 29, 1, 0]], ["A", "B"], ["G"] * 3 + ["unused"])
    first = _screen(data)
    assert first.test.tolist() == ["fisher_mc"]
    for ix in [[3, 0, 1, 2], [2, 1, 0], [3, 1, 2, 0]]:
        pd.testing.assert_frame_equal(first, _screen(data[:, ix].copy()))


def test_ignore_only_transcripts_absent_from_every_contributing_library(tmp_path):
    import anndata as ad

    first = _data([[90, 10], [10, 90]], ["A", "B"], ["G", "G"])
    second = _data([[20, 40, 40], [10, 20, 70]], ["A", "B"], ["G"] * 3)
    with pytest.warns(UserWarning, match="panels differ"):
        combined = al.concat({"one": first, "two": second})
    expected = _screen(first, level="transcript")
    single = combined[combined.obs["sample"].eq("one")].copy()
    pd.testing.assert_frame_equal(expected, _screen(single, level="transcript"))
    for data in [single, combined]:
        bulk = al.get.pseudobulk(data, "group")
        path = tmp_path / "panel.h5ad"
        bulk.write_h5ad(path)
        repooled = al.get.pseudobulk(ad.read_h5ad(path), "group")
        if data is single:
            pd.testing.assert_frame_equal(expected, _screen(repooled, level="transcript"))
        else:
            # Partial in both A and B. Intersection alone would hide this feature.
            with pytest.warns(UserWarning, match="unmeasured"):
                assert _screen(repooled).empty
