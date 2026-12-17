"""Numerical, sparse, plotting and design invariants across both switch tests."""

from itertools import product
from io import BytesIO

import anndata as ad
from matplotlib import pyplot as plt
import numba
import numpy as np
import pandas as pd
import pytest
from scipy import sparse
from scipy.stats import chi2_contingency, fisher_exact, random_table, false_discovery_control

from allos import switch_search as ss


def dataset(counts, labels, genes, **obs):
    x = np.asarray(counts)
    return ad.AnnData(
        sparse.csr_matrix(x),
        obs=pd.DataFrame({"cell_type": labels, **obs}, index=[f"c{i}" for i in range(len(x))]),
        var=pd.DataFrame({"geneId": genes}, index=[f"t{i}" for i in range(len(genes))]),
    )


def test_whole_locus_chi2_residuals_and_global_fdr():
    # Interleaved genes expose alignment errors during factorization and joins.
    x = dataset([[90, 51, 10, 49, 3], [10, 50, 90, 50, 1], [27, 42, 73, 58, 4]], list("ABC"), list("ghghg"))
    s = ss.SwitchSearch(x)
    kw = dict(method="chi2", min_expected_count=None, min_reads=8, return_all=True)
    genes = s.find_switches_chi2(**kw)
    tx = s.find_switches_chi2(output_level="transcript", **kw)
    assert len(genes) == 6
    np.testing.assert_allclose(genes.adj_pval, false_discovery_control(genes.p_value))
    for row in genes.itertuples():
        cells = x.obs.cell_type.isin([row.group_1, row.group_2])
        vals = x[cells, x.var.geneId.eq(row.gene_id)].X.toarray()
        ref = chi2_contingency(vals, correction=False)
        assert row.stat == pytest.approx(ref.statistic)
        assert row.p_value == pytest.approx(ref.pvalue)
        assert row.dof == ref.dof
        group = tx[(tx.gene_id == row.gene_id) & (tx.comparison == row.comparison)]
        frac = vals / vals.sum(axis=1, keepdims=True)
        np.testing.assert_allclose(group.avg_psi_group1, frac[0])
        np.testing.assert_allclose(group.delta_psi, frac[0] - frac[1])
        assert group.adj_pval.eq(row.adj_pval).all() and group.transcript_p_value.isna().all()
        assert row.delta_pi == pytest.approx(np.abs(frac[0] - frac[1]).sum() / 2)
        assert row.dominance_switch == (
            vals[0].argmax() != vals[1].argmax()
            and vals[0].max() != vals[0].min()
            and vals[1].max() != vals[1].min()
        )
    assert (tx[tx.transcript_id == "t4"].tested == False).all()
    pd.testing.assert_frame_equal(ss.build_pairwise_switch_matrix(tx), ss.build_pairwise_switch_matrix(genes))


def test_fisher_sparse_fallback_exact_and_rxc_marginal_enumeration():
    x = dataset([[1, 9, 0, 2, 5], [11, 3, 4, 2, 0]], list("AB"), list("gghhh"))
    s = ss.SwitchSearch(x)
    kw = dict(min_reads=1, return_all=True, n_sim=50000, seed=12)
    out = s.find_switches_chi2(method="fisher", **kw).set_index("gene_id")
    assert out.loc["g", "p_value"] == pytest.approx(fisher_exact([[1, 9], [11, 3]]).pvalue)
    assert out.loc["g", "n_sim"] == 0 and out.loc["h", "n_sim"] == 50000
    table = x.X.toarray()[:, 2:]
    cols = table.sum(axis=0)
    null = random_table(table.sum(axis=1), cols)
    obs = null.pmf(table)
    exact = 0.0
    for top in product(*(range(v + 1) for v in cols)):
        if sum(top) != table[0].sum():
            continue
        prob = null.pmf([top, cols - top])
        if prob <= obs + 1e-14:
            exact += prob
    assert out.loc["h", "p_value"] == pytest.approx(exact, abs=0.003)
    rev = s.find_switches_chi2(comparisons=[("B", "A")], method="fisher", **kw).set_index("gene_id")
    np.testing.assert_allclose(out.p_value, rev.p_value)
    np.testing.assert_allclose(out.max_delta, -rev.max_delta)
    assert out.max_delta_transcript.equals(rev.max_delta_transcript)
    assert s.find_switches_chi2(method="auto", **kw).set_index("gene_id").loc["h", "test_used"] == "fisher"
    assert "h" not in set(s.find_switches_chi2(method="chi2", **kw).gene_id)


def test_multiple_shifts_reversal_ties_and_single_contrast():
    d = np.array([0.18, 0.14, 0.08, -0.32, -0.08])
    assert ss.delta_pi_one_gene(d) == pytest.approx(0.40)
    assert ss.delta_pi_one_gene_signed(-d) == pytest.approx(0.40)
    x = dataset([[1, 1], [1, 2], [9, 1]], list("ABC"), ["g", "g"])
    s = ss.SwitchSearch(x)
    kw = dict(comparisons=[("A", "B")], min_reads=1, return_all=True)
    row = s.find_switches_chi2(**kw).iloc[0]
    assert not row.dominance_switch and pd.isna(row.dominant_transcript_1)
    with pytest.raises(ValueError, match="repeated"):
        s.find_switches_chi2(comparisons=[("A", "B"), ("B", "A")])
    assert s.find_switches_chi2(comparisons=[]).empty
    with pytest.raises(ValueError, match="Unknown"):
        s.find_switches_chi2(comparisons=[("A", "missing")])
    empty = s.find_switches_chi2(min_reads=9999, output_level="transcript")
    assert empty.empty and {"adj_pval", "gene_id", "delta_pi", "transcript_p_value"}.issubset(empty)
    assert np.isnan(ss.build_pairwise_switch_matrix(empty).loc["A", "B"])


def test_categorical_prevalence_nested_and_rest_dense_sparse():
    x = dataset(
        [[9, 1], [0, 0], [1, 3], [0, 5], [1, 0], [0, 0]],
        list("AAABBB"),
        ["g", "g"],
        condition=list("xxyxyy"),
    )
    x.obs["cell_type"] = pd.Categorical(x.obs.cell_type, categories=["B", "A", "unused"])
    s = ss.SwitchSearch(x, group_columns=["cell_type", "condition"])
    kw = dict(min_reads=1, return_all=True, output_level="transcript", psi_mode="cell")
    d = s.find_switches_chi2(**kw)
    assert set(d.comparison) == {"A|x__A|y", "B|x__B|y"}
    r = s.find_switches_chi2(**kw, group_vs_rest=True, targets=["A|x"], min_prevalence_pct=50)
    assert r.n_cells_group2.eq(4).all()
    np.testing.assert_allclose(r.avg_psi_group1, [0.9, 0.1])
    np.testing.assert_allclose(r.avg_psi_group2, [1.25 / 3, 1.75 / 3])
    dense = x.copy()
    dense.X = dense.X.toarray()
    pd.testing.assert_frame_equal(
        d, ss.SwitchSearch(dense, group_columns=["cell_type", "condition"]).find_switches_chi2(**kw)
    )
    assert ss.build_gene_metrics_table(x, "cell_type", "condition").shape[0] == 2
    assert "_grp" not in x.obs


def test_replicate_complement_and_covariates(monkeypatch):
    x = dataset(
        [[6, 4, 1], [4, 6, 2], [2, 8, 2], [4, 5, 0], [8, 2, 2], [10, 1, 1]] * 2,
        list("AABBCC") * 2,
        list("ggg"),
        donor=list("121212") * 2,
    )
    seen = []

    def mock(model, design, genes, transcripts, prior, library_sizes):
        seen.append((model, design, library_sizes))
        return {
            "gene.genes": pd.DataFrame({"GeneID": ["g"], "NExons": [3]}),
            "gene.F": [2.0],
            "gene.p.value": [0.25],
            "gene.Simes.p.value": [0.28],
        }

    monkeypatch.setattr(ss, "_fit_edge", mock)
    kw = dict(replicate_col="donor", min_cells=2, min_reads=1, n_jobs=1, return_all=True, verbose=False)
    r = ss.pseudobulk_diff_splice(x, group_vs_rest=True, targets=["A"], **kw)
    mat, design, sizes = seen[0]
    np.testing.assert_array_equal(mat, 2 * np.array([[6, 4, 10, 14], [4, 6, 10, 6], [1, 2, 4, 1]]))
    assert design.shape == (4, 3) and np.linalg.matrix_rank(design) == 3
    assert r.n_replicates_group2.iat[0] == 2 and r.n_cells_group2.iat[0] == 8 and r.paired.iat[0]
    with pytest.raises(ValueError, match="shared replicate"):
        ss.pseudobulk_diff_splice(x, paired=False, **kw)
    x.obs["mixed"] = np.arange(x.n_obs)
    with pytest.raises(ValueError, match="not constant"):
        ss.pseudobulk_diff_splice(x, covariates="mixed", **kw)
    with pytest.raises(ValueError, match="rank-deficient"):
        ss.pseudobulk_diff_splice(x, covariates="cell_type", **kw)
    with pytest.warns(UserWarning, match="biological replicates"):
        assert ss.pseudobulk_diff_splice(x, min_replicates=3, **kw).empty


def test_real_ql_no_densification_or_covariate_leakage(monkeypatch):
    rng = np.random.default_rng(763)
    data = rng.poisson(5, size=(72, 36))
    data[:24, 0] += 23
    data[24:48, 12] += 23
    data[:48, 24] = 0
    data[48:, 24] = 500
    x = dataset(
        data,
        np.repeat(list("ABC"), 24),
        [f"g{i}" for i in range(12)] * 3,
        donor=np.tile(np.repeat(list("1234"), 6), 3),
    )
    original = sparse.csr_matrix.toarray

    def bounded(self, *args, **kw):
        assert self.shape != x.shape, "Full count matrix was densified"
        return original(self, *args, **kw)

    monkeypatch.setattr(sparse.csr_matrix, "toarray", bounded)
    kw = dict(
        replicate_col="donor",
        min_cells=1,
        paired=True,
        comparisons=[("A", "B")],
        min_reads=10,
        min_isoform_fraction=0.01,
        return_all=True,
        verbose=False,
        n_jobs=1,
    )
    before = numba.get_num_threads()
    tx = ss.pseudobulk_diff_splice(x, output_level="transcript", **kw)
    g = ss.pseudobulk_diff_splice(x[:48].copy(), **kw)
    assert numba.get_num_threads() == before
    assert g.iloc[0].gene_id == "g0" and g.iloc[0].adj_pval < 0.05
    np.testing.assert_allclose(tx.drop_duplicates("gene_id").adj_pval, g.adj_pval, rtol=1.0e-10)
    np.testing.assert_allclose(g.adj_pval, false_discovery_control(g.p_value))
    assert tx.loc[~tx.tested, "transcript_id"].tolist() == ["t24"]
    np.testing.assert_allclose(
        tx[tx.tested].transcript_adj_pval, false_discovery_control(tx[tx.tested].transcript_p_value)
    )
    assert tx.transcript_p_value[~tx.tested].isna().all()
    assert tx.avg_psi_group1.groupby(tx.gene_id).sum().round(10).eq(1).all()
    assert set(ss.SwitchSearch(x).find_switches_chi2(min_reads=1, output_level="transcript")).intersection(
        ss._COMMON
    ) == set(ss._COMMON)
    assert set(ss._COMMON + ss._TX).issubset(tx)


def test_visual_safety_no_duplicate_points_missing_vs_zero_and_exports():
    x = dataset([[80, 20], [10, 90], [10, 90]], list("ABC"), ["g", "g"])
    kw = dict(min_reads=5, comparisons=[("A", "B"), ("B", "C")], output_level="transcript")
    s = ss.SwitchSearch(x)
    all_rows = s.find_switches_chi2(return_all=True, **kw)
    hits = s.find_switches_chi2(**kw)
    m = ss.build_pairwise_switch_matrix(hits)
    assert m.loc["A", "B"] == 1 and m.loc["B", "C"] == 0 and np.isnan(m.loc["A", "C"])
    pd.testing.assert_frame_equal(m, ss.build_pairwise_switch_matrix(all_rows))
    with pytest.raises(ValueError, match="stricter"):
        ss.build_pairwise_switch_matrix(hits, fdr_cutoff=0.1)
    fig = ss.volcano_grid(all_rows, show=False, top_n=1, max_log_fdr=12)
    assert len(fig.axes) == 2
    assert sum(len(c.get_offsets()) for ax in fig.axes for c in ax.collections) == 2
    assert any(c.get_label() == "Above range" for c in fig.axes[0].collections)
    for fmt in ["png", "svg", "pdf"]:
        out = BytesIO()
        fig.savefig(out, format=fmt)
        assert len(out.getvalue()) > 1000
        if fmt == "svg":
            assert b"<text" in out.getvalue()
    with pytest.raises(ValueError, match="one comparison"):
        ss.draw_volcano_panel(fig.axes[0], all_rows)
    plt.close(fig)


def test_cell_mode_does_not_mutate_sparse_matrix_and_nested_results_are_deterministic():
    x = dataset(
        np.array([[7.0, 0, 1], [0.0, 3, 7], [0.0, 0.0, 0.0], [1, 4, 0], [1, 0, 9], [0, 9, 1]]),
        list("AABBCC"),
        list("ggg"),
    )
    saved = x.X.copy()
    ss1 = ss.SwitchSearch(x)
    kw = dict(min_reads=1, method="fisher", psi_mode="cell", output_level="transcript", return_all=True)
    reference = ss1.find_switches_chi2(**kw, n_jobs=1)
    actual = ss1.find_switches_chi2(**kw, n_jobs=2)
    pd.testing.assert_frame_equal(reference, actual)
    assert (x.X != saved).nnz == 0
    assert np.allclose(reference.groupby("comparison").avg_psi_group1.sum(), 1)


def test_matrix_handles_reverse_pairs_old_signed_volcano_and_similarity():
    rows = pd.DataFrame(
        dict(
            group_1=["X", "Y", "Y"],
            group_2=["Y", "X", "X"],
            gene_id=["A", "A", "B"],
            adj_pval=[0.01, 0.01, 0.03],
            delta_pi=[-0.2, 0.2, 0.3],
        )
    )
    assert ss.build_pairwise_switch_matrix(rows).loc["X", "Y"] == 2
    fig = ss.volcano_grid(rows, show=False)
    assert all(ax.get_xlim()[0] < 0 for ax in fig.axes)
    plt.close(fig)
    sim = pd.DataFrame([[1, 0.5], [0.5, 1]], index=["X", "Y"], columns=["X", "Y"])
    for func in (ss.plot_as_similarity, ss.plot_as_similarity_ordered):
        fig = func(sim, show=False)
        fig.canvas.draw()
        assert fig.axes[0].collections[0].get_clim() == (-1, 1)
        plt.close(fig)
