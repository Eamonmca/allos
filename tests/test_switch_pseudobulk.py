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
