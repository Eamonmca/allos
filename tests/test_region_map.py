"""Public categorical maps preserve coordinates, section labels and colour assignments."""

import anndata as ad
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from matplotlib.colors import to_rgba

import allos as al


@pytest.fixture
def cells():
    original = set(plt.get_fignums())
    obs = pd.DataFrame(
        {
            "region": pd.Categorical(["B", "B", "A", "A", "B"], categories=["A", "unused", "B"]),
            "section": ["second", "first", "first", "first", "second"],
        },
        index=list("abcde"),
    )
    xy = np.array([[4, 0], [1, 1], [2, 1], [2, 5], [1, 0]])
    result = ad.AnnData(obs=obs, obsm={"X_umap": xy.copy(), "spatial": xy.copy()})
    result.uns["region_colors"] = ["red", "gray", "blue"]
    yield result
    for number in set(plt.get_fignums()) - original:
        plt.close(number)


def test_facets_preserve_points_shared_palette_and_input(cells):
    original = cells.copy()
    fig = al.pl.group_embedding(
        cells, "region", basis="spatial", splitby="section", legend_loc="bottom"
    )
    assert len(fig.axes) == 2
    assert [t.get_text() for t in fig.legends[0].get_texts()] == ["A", "B"]
    for s, ax in zip(["second", "first"], fig.axes, strict=True):
        keep = cells.obs.section.eq(s).to_numpy()
        assert s in ax.get_title() and ax.yaxis_inverted()
        artist = ax.collections[0]
        np.testing.assert_array_equal(artist.get_offsets(), cells.obsm["spatial"][keep])
        np.testing.assert_allclose(
            artist.get_facecolors(),
            [to_rgba("red" if c == "A" else "blue") for c in cells.obs.region[keep]],
        )
    pd.testing.assert_frame_equal(cells.obs, original.obs)
    assert cells.uns == original.uns
    for key in cells.obsm:
        np.testing.assert_array_equal(cells.obsm[key], original.obsm[key])


def test_on_data_resolves_scanpy_basis_and_medians(cells):
    _, ax = plt.subplots()
    out = al.pl.group_embedding(
        cells, "region", labels={"A": "area A"}, size=11, ax=ax, show=False, legend_loc="on data"
    )
    assert out is ax and not ax.yaxis_inverted()
    assert {t.get_text(): t.get_position() for t in ax.texts} == {"area A": (2, 3), "B": (1, 0)}
    np.testing.assert_array_equal(ax.collections[0].get_sizes(), [11])
    assert not ax.figure.legends


def test_more_categories_than_standard_palette():
    n = 13
    a = ad.AnnData(
        obs=pd.DataFrame({"cluster": range(n)}, index=[str(i) for i in range(n)]),
        obsm={"X_umap": np.arange(n * 2).reshape(n, 2)},
    )
    ax = al.pl.group_embedding(a, "cluster", show=False)
    assert len(np.unique(ax.collections[0].get_facecolors(), axis=0)) == n
    plt.close(ax.figure)


@pytest.mark.parametrize(
    ("opts", "match"),
    [
        ({"size": 0}, "size"),
        ({"legend_loc": "invalid"}, "legend_loc"),
        ({"labels": {"A": "B"}}, "distinct"),
        ({"splitby": "bad"}, "Unknown obs"),
        ({"palette": {"A": "red"}}, "palette"),
        ({"figsize": (0.5, 0.2)}, "figsize"),
    ],
)
def test_bad_options(cells, opts, match):
    with pytest.raises(ValueError, match=match):
        al.pl.group_embedding(cells, "region", **opts)


def test_missing_categories_require_explicit_label(cells):
    cells.obs.loc["b", "region"] = None
    with pytest.raises(ValueError, match="missing values"):
        al.pl.group_embedding(cells, "region")
