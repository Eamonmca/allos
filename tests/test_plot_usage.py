"""Numerical checks independent of the renderer and reference annotation."""

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from allos._usage import usage


@pytest.fixture
def data():
    obs = pd.DataFrame(
        {
            "cell_type": ["A", "A", "A", "A", "B", "Z", None],
            "donor": [0, 0, "0", None, "0", 0, 9],
        },
        index=list("abcdefg"),
    )
    var = pd.DataFrame(
        {"gene_symbol": ["Myl6", "Myl6", "Myl6", "Clta"]}, index=["tx.2", "tx.1", "novel", "cl"]
    )
    counts = np.array(
        [
            [1, 1, 18, 30],
            [3, 0, 1, 30],
            [0, 1, 0, 30],
            [0, 0, 0, 30],
            [10, 0, 0, 30],
            [0, 0, 0, 30],
            [0, 90, 0, 30],
        ]
    )
    return ad.AnnData(np.zeros_like(counts), obs=obs, var=var, layers={"counts": counts})


@pytest.mark.parametrize("matrix", [np.asarray, sparse.csr_matrix, sparse.csc_matrix])
def test_pool_before_selecting_and_rank_by_mean_group_psi(data, matrix):
    data.layers["counts"] = matrix(data.layers["counts"])
    result = usage(data, "Myl6", "cell_type")
    assert result.ids == ["tx.2", "novel"]
    assert result.groups == ["A", "B", "Z"]
    np.testing.assert_array_equal(result.codes, [0, 0, 0, 0, 1, 2, -1])
    np.testing.assert_array_equal(result.totals, [20, 4, 1, 0, 10, 0, 90])
    np.testing.assert_array_equal(result.counts[0], [1, 18])
    np.testing.assert_allclose(result.psi, [[4 / 25, 1, np.nan], [19 / 25, 0, np.nan]])
    np.testing.assert_allclose(result.other, [2 / 25, 0, np.nan])
    # Strictly above 5%, with all four A cells in the denominator.
    np.testing.assert_allclose(result.prevalence(0.05), [[0.25, 1, 0], [0.5, 0, 0]])


def test_selectors_orders_and_empty_coverage(data):
    data.obs["cell_type"] = pd.Categorical(data.obs["cell_type"], ["Z", "C", "B", "A"])
    result = usage(data, "Myl6", "cell_type", top_n=None)
    assert result.groups == ["Z", "B", "A"]
    assert result.ids == ["tx.2", "tx.1", "novel"]
    assert result.other is None
    single = usage(data, "Myl6", "cell_type", groups="A", top_n=1)
    assert single.ids == ["novel"]
    empty = usage(data, "Myl6", "cell_type", groups=["Z"])
    assert empty.ids == ["tx.2", "tx.1"]
    assert np.isnan(empty.psi).all() and np.isnan(empty.other).all()
    result = usage(data, "Myl6", "cell_type", groups=["A", "B"], transcripts=["tx.1", "tx.2"])
    assert result.ids == ["tx.1", "tx.2"]
    np.testing.assert_allclose(result.psi, [[2 / 25, 0], [4 / 25, 1]])
    np.testing.assert_array_equal(result.codes, [0, 0, 0, 0, 1, -1, -1])


def test_replicates_keep_identity_and_missing_pairs(data):
    result = usage(data, "Myl6", "cell_type")
    donors = result.replicates(data, "donor")
    assert set(donors) == {0, "0"}
    np.testing.assert_allclose(donors[0], [[4 / 24, np.nan, np.nan], [19 / 24, np.nan, np.nan]])
    np.testing.assert_allclose(donors["0"], [[0, 1, np.nan], [0, 0, np.nan]])
    data.obs["donor"] = None
    with pytest.raises(ValueError, match="replicates"):
        result.replicates(data, "donor")


def test_locus_and_count_contract(data):
    data.var["gene_id"] = ["G1", "G1", "G2", "G3"]
    with pytest.raises(ValueError, match="Multiple gene IDs"):
        usage(data, "Myl6", "cell_type")
    data.layers["raw"] = data.layers.pop("counts")
    result = usage(data, "G1", "cell_type", layer="raw")
    assert result.ids == ["tx.2", "tx.1"]
    np.testing.assert_allclose(result.psi[:, 0], [4 / 6, 2 / 6])
    with pytest.raises(ValueError, match="counts"):
        usage(data, "G1", "cell_type")
    data.layers["counts"] = data.layers["raw"] / 2
    with pytest.raises(ValueError, match="whole"):
        usage(data, "G1", "cell_type")


@pytest.mark.parametrize(
    "options",
    [
        {"transcripts": ["cl"]},
        {"transcripts": ["tx"]},
        {"transcripts": []},
        {"groups": ["B", "B"]},
        {"groups": ["absent"]},
        {"top_n": 0},
        {"top_n": True},
    ],
)
def test_invalid_selections(data, options):
    with pytest.raises(ValueError):
        usage(data, "Myl6", "cell_type", **options)


def test_expression_band_averages_cp10k_per_observation(data):
    result = usage(data, "Myl6", "cell_type")
    # Skip empty libraries. Other genes remain in the library size.
    expected = 1e4 * np.mean([20 / 50, 4 / 34, 1 / 31, 0])
    np.testing.assert_allclose(result.cp10k(data.layers["counts"]), [expected, 2500, 0])
    data.layers["counts"][5] = 0
    assert np.isnan(result.cp10k(sparse.csr_matrix(data.layers["counts"]))[2])
    with pytest.raises(ValueError, match="full-library"):
        result.cp10k(data.layers["counts"][:, :3])


def test_increasing_top_n_preserves_the_order_of_visible_transcripts(data):
    # When top_n reaches the number of measured IDs, keep ranking as before.
    for n in (1, 2, 3, 10):
        result = usage(data, "Myl6", "cell_type", top_n=n)
        assert result.ids == ["tx.2", "novel", "tx.1"][:n]
    assert usage(data, "Myl6", "cell_type", top_n=None).ids == list(data.var_names[:3])
