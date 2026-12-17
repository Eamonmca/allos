"""Check donor-level designs and edgePython result alignment through the public API."""

import numpy as np
import pandas as pd
import pytest
from scipy.stats import false_discovery_control

import allos as al


@pytest.fixture
def data():
    # Split each donor-group vector between two cells. The shifted isoforms
    # are deliberately far apart, and a third rare transcript contributes to PSI.
    counts = np.random.default_rng(42).negative_binomial(10, 0.2, size=(8, 60))
    counts[:4, 0] *= 10
    counts[4:, 30] *= 10
    counts = np.column_stack([counts, np.arange(8) == 0])
    cells = np.vstack([counts // 2, counts - counts // 2])
    obs = pd.DataFrame(
        {"group": list("AAAABBBB") * 2, "donor": list("abcd") * 4},
        index=[f"c{i}" for i in range(16)],
    )
    var = pd.DataFrame(
        {"gene_symbol": [f"g{i % 30}" for i in range(61)]},
        index=[f"t{i}.1" for i in range(61)],
    )
    return al.io.from_counts(cells, obs=obs, var=var)


def _run(data, *, replicate="donor", min_cells=2, **kwargs):
    return al.tl.switch_search(
        data, "group", method="pseudobulk", replicate=replicate, min_cells=min_cells, **kwargs
    )


@pytest.mark.parametrize("paired", [True, False])
def test_real_fit_and_transcript_alignment(data, paired):
    pytest.importorskip("edgepython")
    if not paired:
        data.obs["donor"] = data.obs.group + data.obs.donor
    tx = _run(data, level="transcript").set_index("transcript_id")
    assert tx.index.is_unique and set(tx.index) == set(data.var_names)
    assert tx.paired.eq(paired).all()
    assert tx.n_obs_1.eq(8).all() and tx.n_obs_2.eq(8).all()
    assert tx.n_replicates_1.eq(4).all() and tx.n_replicates_2.eq(4).all()
    bulk = al.get.pseudobulk(data, groupby="group", replicate="donor")
    reused = _run(bulk, level="transcript").set_index("transcript_id")
    pd.testing.assert_frame_equal(tx.sort_index(), reused.sort_index(), rtol=1e-8, atol=0)
    genes = tx.drop_duplicates("gene_symbol").set_index("gene_symbol")
    assert len(genes) == 30 and genes.p_value.idxmin() == "g0"
    assert genes.at["g0", "p_value_adj"] < 0.001
    np.testing.assert_allclose(genes.p_value_adj, false_discovery_control(genes.p_value))
    assert not tx.at["t60.1", "tested"] and pd.isna(tx.at["t60.1", "transcript_p_value"])
    assert tx.at["t60.1", "psi_1"] > 0
    tested = tx.loc[tx.tested]
    assert set(tested.transcript_p_value.nsmallest(2).index) == {"t0.1", "t30.1"}
    np.testing.assert_allclose(
        tested.transcript_p_value_adj, false_discovery_control(tested.transcript_p_value)
    )


def test_require_distinct_complete_replicates(data):
    for replicate in (None, "group"):
        with pytest.raises(ValueError, match="replicate"):
            _run(data, replicate=replicate)
    with pytest.raises(ValueError, match="paired"):
        _run(data, paired=False)
    data.obs.loc["c0", "donor"] = None
    with pytest.raises(ValueError, match="replicate"):
        _run(data)


def test_enough_cells_do_not_replace_biological_replicates(data):
    data.obs["donor"] = list("abcdadef") * 2
    with pytest.warns(UserWarning, match="replicate"):
        assert _run(data, min_replicates=3, paired=True).empty
    with pytest.warns(UserWarning, match="replicate"):
        assert _run(data, min_cells=3).empty
    bulk = al.get.pseudobulk(data, groupby="group", replicate="donor")
    with pytest.warns(UserWarning, match="replicate"):
        assert _run(bulk, min_cells=3).empty


def test_group_totals_cannot_be_relabelled_as_replicates(data):
    pooled = al.get.pseudobulk(data, groupby="group")
    pooled.obs["donor"] = pooled.obs_names
    with pytest.raises(ValueError, match="replicate|pseudobulk|pooled"):
        _run(pooled)


def test_confounded_or_varying_covariates(data):
    data.obs["batch"] = data.obs.group
    with pytest.raises(ValueError, match="rank-deficient"):
        _run(data, covariates=["batch"])
    data.obs.loc["c0", "batch"] = "B"
    with pytest.raises(ValueError, match="constant"):
        _run(data, covariates=["batch"])


def _replace_gene(data, pairs):
    """Provide explicit g0 counts for a,b,c,d in A then a,b,c,d in B."""
    x = data.layers["counts"].toarray()
    x[:, [0, 30, 60]] = 0
    x[:8, [0, 30]] = pairs
    data.layers["counts"] = x


@pytest.mark.parametrize("depth", [10, 500])
@pytest.mark.parametrize("paired", [True, False])
def test_depth_cannot_substitute_for_covered_replicates(data, depth, paired):
    pytest.importorskip("edgepython")
    if not paired:
        data.obs["donor"] = data.obs.group + data.obs.donor
    x = np.zeros((8, 2), dtype=int)
    x[0, 0], x[5, 1] = depth, depth
    _replace_gene(data, x)
    result = _run(data, paired=paired)
    assert "g0" not in set(result.gene_symbol) and len(result) == 29
    assert result.attrs["skipped_coverage"] == [("A", "B", 1)]
    assert result.n_covered_1.eq(4).all() and result.n_covered_2.eq(4).all()
    assert result.n_pairs.eq(4).all() if paired else result.n_pairs.isna().all()


def test_pairing_must_match_covered_donors_by_id(data):
    pytest.importorskip("edgepython")
    # Two covered on each side, zero donors covered in both.
    _replace_gene(data, [[20, 30], [15, 40], [0, 0], [0, 0], [0, 0], [0, 0], [40, 35], [30, 20]])
    assert "g0" not in _run(data, paired=True).gene_symbol.values
    data.obs["donor"] = data.obs.group + data.obs.donor
    assert "g0" in _run(data, paired=False).gene_symbol.values
    assert "g0" not in _run(data, paired=False, min_replicates=3).gene_symbol.values


def test_both_psi_summaries_and_opposite_directions(data, tmp_path):
    import anndata as ad

    pytest.importorskip("edgepython")
    _replace_gene(
        data, [[90, 10], [200, 800], [0, 0], [0, 0], [800, 200], [10, 90], [0, 0], [0, 0]]
    )

    def tx(obj, **kwargs):
        table = _run(obj, paired=True, level="transcript", **kwargs)
        return table[table.gene_symbol == "g0"].set_index("transcript_id")

    result = tx(data)
    row = result.loc["t0.1"]
    assert row.n_replicates_1 == row.n_replicates_2 == 4
    assert row.n_covered_1 == row.n_covered_2 == row.n_pairs == 2
    assert row.psi_1 == pytest.approx(290 / 1100)
    assert row.psi_2 == pytest.approx(810 / 1100)
    assert row.delta_psi == pytest.approx(-520 / 1100)
    assert row.replicate_psi_1 == pytest.approx(0.55)
    assert row.replicate_psi_2 == pytest.approx(0.45)
    assert row.replicate_delta_psi == pytest.approx(0.1)
    assert row.replicate_delta_pi == pytest.approx(0.1)
    assert row.dominant_transcript_1 == row.replicate_dominant_transcript_2 == "t30.1"
    assert row.dominant_transcript_2 == row.replicate_dominant_transcript_1 == "t0.1"
    assert row.dominance_switch and row.replicate_dominance_switch
    np.testing.assert_allclose(
        result[["psi_1", "psi_2", "replicate_psi_1", "replicate_psi_2"]].sum(), 1
    )
    reverse = tx(data, groups=["B", "A"]).loc[result.index]
    np.testing.assert_allclose(result.replicate_delta_psi, -reverse.replicate_delta_psi)
    path = tmp_path / "bulk.h5ad"
    al.get.pseudobulk(data, "group", replicate="donor").write_h5ad(path)
    pd.testing.assert_frame_equal(result, tx(ad.read_h5ad(path)), rtol=1e-8, atol=1e-12)


def test_paired_psi_excludes_one_sided_coverage_and_counts_minor_isoforms(data):
    pytest.importorskip("edgepython")
    _replace_gene(
        data, [[30, 10], [40, 10], [500, 0], [0, 0], [20, 20], [20, 30], [0, 0], [0, 100]]
    )
    data.layers["counts"][0, 60] = 2
    tx = _run(data, paired=True, level="transcript").set_index("transcript_id")
    row = tx.loc["t0.1"]
    assert row.n_covered_1 == row.n_covered_2 == 3 and row.n_pairs == 2
    assert row.psi_1 == pytest.approx(570 / 592)
    assert row.replicate_psi_1 == pytest.approx((30 / 42 + 40 / 50) / 2)
    assert row.replicate_psi_2 == pytest.approx((20 / 40 + 20 / 50) / 2)
    assert not tx.at["t60.1", "tested"]
    assert tx.at["t60.1", "replicate_psi_1"] == pytest.approx(1 / 42)
    assert "g0" not in _run(data, paired=True, min_gene_counts=41).gene_symbol.values


def test_gene_coverage_requires_at_least_one_fitted_transcript(data):
    pytest.importorskip("edgepython")
    x = np.zeros((8, 2), dtype=int)
    x[0] = [20, 30]
    x[4] = [30, 20]
    _replace_gene(data, x)
    data.layers["counts"][[1, 5], 60] = 1
    assert "g0" not in _run(data).gene_symbol.values
    with pytest.raises(ValueError, match="min_gene_counts"):
        _run(data, min_gene_counts=0)


def test_independent_condition_order_and_psi_survive_save(data, tmp_path):
    import anndata as ad

    pytest.importorskip("edgepython")
    data.obs["donor"] = data.obs.group + data.obs.donor
    data.obs["condition"] = data.obs.group.map({"A": "untreated", "B": "treated"})
    data.obs["cell_type"] = "T"
    pb = al.get.pseudobulk(data, "cell_type", replicate="donor", covariates=["condition"])

    def compare(obj):
        return al.tl.switch_search(
            obj,
            "condition",
            method="pseudobulk",
            replicate="donor",
            paired=False,
            min_cells=2,
            level="transcript",
        )

    before = compare(pb)
    assert before.group_1.eq("untreated").all()
    path = tmp_path / "condition.h5ad"
    pb.write_h5ad(path)
    saved = ad.read_h5ad(path)
    pd.testing.assert_frame_equal(before, compare(saved), rtol=1e-8)
    expected = al.get.isoform_usage(data, "g0", "condition", replicate="donor")
    for side, label in enumerate(["untreated", "treated"], 1):
        means = expected[expected.condition == label].groupby("transcript_id").psi.mean()
        actual = before[before.gene_symbol == "g0"].set_index("transcript_id")
        np.testing.assert_allclose(actual[f"replicate_psi_{side}"], means.loc[actual.index])


def test_one_sided_coverage_cannot_drive_the_fit_or_rescue_a_transcript(data):
    pytest.importorskip("edgepython")
    _replace_gene(
        data, [[20, 20], [20, 20], [500, 0], [0, 0], [20, 20], [20, 20], [0, 0], [0, 500]]
    )
    # Coverage in c and d is entirely on one side. The fit for g0 must be
    # identical to fitting on a and b alone, even at very high unmatched depth.
    joint = data[data.obs.donor.isin(["a", "b"])].copy()

    def gene(obj):
        return _run(obj, paired=True, level="transcript").set_index("transcript_id").loc["t0.1"]

    ref = gene(joint)
    row = gene(data)
    assert row.n_pairs == 2 and row.delta_psi > 0.8 and row.replicate_delta_psi == 0
    assert row.p_value == pytest.approx(ref.p_value)
    assert row.transcript_p_value == pytest.approx(ref.transcript_p_value)
    assert row.p_value_adj > 0.05
    # Now the second isoform reaches ten counts only with a one-sided donor.
    data.layers["counts"][[0, 1, 4, 5], 30] = 1
    assert "g0" not in set(_run(data, paired=True).gene_symbol)


def test_non_estimable_subset_does_not_prevent_other_gene_fits(data):
    pytest.importorskip("edgepython")
    _replace_gene(
        data, [[20, 20], [20, 20], [500, 0], [0, 0], [20, 20], [20, 20], [0, 0], [0, 500]]
    )
    data.obs["batch"] = list("abbbbaab") * 2
    with pytest.warns(UserWarning, match="design cannot be estimated"):
        results = _run(data, paired=True, covariates=["batch"])
    assert "g0" not in set(results.gene_symbol) and len(results) == 29
    assert results.attrs["skipped_design"] == [("A", "B", 1)]


@pytest.mark.parametrize("paired", [True, False])
@pytest.mark.parametrize("vary_depth", [True, False])
def test_constant_fitted_usage_is_neutral(paired, vary_depth):
    # With one gene, identical counts once yielded infinite F and p=0.
    obs = pd.DataFrame(
        {"group": list("AAAABBBB"), "donor": np.arange(8) % (4 if paired else 8)},
        index=[f"cell{i}" for i in range(8)],
    )
    var = pd.DataFrame({"gene_symbol": ["g", "g"]}, index=["t1", "t2"])
    counts = np.full((8, 2), 50)
    if vary_depth:
        counts *= np.arange(1, 9)[:, None]
    table = _run(
        al.io.from_counts(counts, obs=obs, var=var), paired=paired, min_cells=1, level="transcript"
    )
    assert len(table) == 2 and table.test.eq("constant_usage").all()
    assert table[["delta_psi", "replicate_delta_psi"]].eq(0).all().all()
    assert (
        table[["p_value", "p_value_adj", "transcript_p_value", "transcript_p_value_adj"]]
        .eq(1)
        .all()
        .all()
    )


def test_constant_gene_kept_in_bh_with_variable_genes(data):
    pytest.importorskip("edgepython")
    data.layers["counts"][:, [1, 31]] = 25
    table = _run(data, paired=True)
    fixed = table.loc[table.gene_symbol == "g1"].iloc[0]
    assert fixed.test == "constant_usage" and fixed.p_value == 1
    assert (table.test == "edgepython_ql").sum() == 29
    np.testing.assert_allclose(table.p_value_adj, false_discovery_control(table.p_value))


@pytest.mark.parametrize("method", ["pooled", "pseudobulk"])
def test_cortex_raw_and_aggregated_match_independent_usage(method):
    extra = {}
    if method == "pseudobulk":
        pytest.importorskip("edgepython")
        extra = {"replicate": "sample", "paired": True}
    cells = al.datasets.mouse_cortex()
    pb = al.get.pseudobulk(cells, "cell_class", replicate="sample")
    opts = dict(groupby="cell_class", groups=["Neuron", "Glia"], method=method, level="transcript")
    result = al.tl.switch_search(cells, **opts, **extra)
    pd.testing.assert_frame_equal(result, al.tl.switch_search(pb, **opts, **extra))
    assert set(result.gene_symbol) == {"Myl6", "Clta", "Mbp", "Snap25"}
    counts = (
        cells.to_df(layer="counts")
        .groupby([cells.obs.cell_class, cells.obs["sample"]], observed=True)
        .sum()
    )
    for symbol, tid, a, b in [
        ("Myl6", "ENSMUST00000164181.1", (344, 407), (68, 298)),
        ("Clta", "ENSMUST00000107851.9", (248, 326), (9, 121)),
    ]:
        tx = result.set_index("transcript_id").loc[tid]
        assert (tx.count_1, tx.gene_count_1) == a
        assert (tx.count_2, tx.gene_count_2) == b
        assert tx.delta_psi == pytest.approx(a[0] / a[1] - b[0] / b[1])
        if method == "pseudobulk":
            psi = counts[tid] / counts.loc[:, cells.var.gene_symbol.eq(symbol)].sum(axis=1)
            differences = psi.loc["Neuron"] - psi.loc["Glia"]
            assert tx.n_pairs == differences.count() == 8
            assert tx.replicate_delta_psi == pytest.approx(differences.mean())


def test_nonfinite_model_statistic_cannot_report_significance(data, monkeypatch):
    splicing = pytest.importorskip("edgepython.splicing")
    original = splicing.diff_splice

    def broken_fit(*args, **kwargs):
        result = original(*args, **kwargs)
        result["gene.F"] = np.full_like(result["gene.F"], np.inf)
        result["gene.p.value"] = np.zeros_like(result["gene.p.value"])
        return result

    monkeypatch.setattr(splicing, "diff_splice", broken_fit)
    with pytest.raises(ValueError, match="Non-finite edgePython F"):
        _run(data, paired=True)
