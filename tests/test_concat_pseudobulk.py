"""Joining independently pooled libraries must preserve original cell counts."""

import anndata as ad
import numpy as np
import pandas as pd
import pytest

import allos as al


@pytest.fixture
def libraries():
    var = pd.DataFrame({"gene_symbol": ["G", "G"]}, index=["t1", "t2"])
    return {
        donor: al.io.from_counts(
            np.asarray([[6, 1], [1, 6]] * 20),
            obs=pd.DataFrame(
                {"group": list("AB") * 20, "donor": [donor] * 40},
                index=[f"c{i}" for i in range(40)],
            ),
            var=var,
        )
        for donor in ["d1", "d2"]
    }


def _pool(data):
    return al.get.pseudobulk(data, "group", replicate="donor")


def test_joined_profiles_preserve_observation_weights_after_reload(libraries, tmp_path):
    def screen(data):
        return al.tl.switch_search(data, "group", method="pooled", level="transcript")

    reference = _pool(al.concat(libraries))
    parts = {k: _pool(data) for k, data in libraries.items()}
    # Mix saved (keys as ndarray) and in-memory (keys as list) pseudobulks.
    path = tmp_path / "profiles.h5ad"
    parts["d1"].write_h5ad(path)
    parts["d1"] = ad.read_h5ad(path)
    joined = al.concat(parts)
    joined.write_h5ad(path)
    saved = ad.read_h5ad(path)
    assert "barcode" not in saved.obs
    assert list(saved.uns["allos"]["pseudobulk"]["keys"]) == ["group", "donor"]
    assert saved.obs.psbulk_cells.tolist() == [20] * 4
    assert _pool(saved).obs.psbulk_cells.sum() == 80
    result = screen(saved)
    assert result.n_obs_1.tolist() == result.n_obs_2.tolist() == [40, 40]
    pd.testing.assert_frame_equal(result, screen(reference))
    with pytest.raises(ValueError, match="individual cells"):
        al.pl.isoform_dotplot(saved, "G", "group")
    with pytest.raises(ValueError, match="membership"):
        al.concat({"nested": saved, "new": parts["d1"]})


def test_inner_join_recomputes_feature_sums(libraries):
    left, right = map(_pool, libraries.values())
    al.pp.calculate_qc_metrics(left, inplace=True)
    with pytest.warns(UserWarning, match="panels differ"):
        joined = al.concat({"d1": left, "d2": right[:, :1]}, join="inner")
    assert joined.obs.psbulk_counts.tolist() == [120, 20, 120, 20]
    np.testing.assert_array_equal(joined.obs.allos_total_counts, joined.obs.psbulk_counts)
    assert left.obs.psbulk_counts.tolist() == right.obs.psbulk_counts.tolist() == [140, 140]


def test_outer_join_preserves_panel_and_condition_order(libraries, tmp_path):
    parts = {}
    for (key, data), condition in zip(libraries.items(), ["untreated", "treated"], strict=True):
        data.obs["condition"] = condition
        parts[key] = al.get.pseudobulk(data, "group", covariates=["condition"])
    parts["d2"] = parts["d2"][:, :1]
    with pytest.warns(UserWarning, match="panels differ"):
        joined = al.concat(parts)
    path = tmp_path / "outer.h5ad"
    joined.write_h5ad(path)
    saved = ad.read_h5ad(path)
    assert saved.obs.condition.cat.categories.tolist() == ["untreated", "treated"]
    assert saved.varm["allos_measured"].loc["t2"].to_dict() == {"d1": True, "d2": False}
    pd.testing.assert_frame_equal(saved.varm["allos_measured_any"], saved.varm["allos_measured"])


def test_no_mixed_or_ambiguous_pseudobulk_joins(libraries):
    a, b = libraries.values()
    left, right = _pool(a), _pool(b)
    b.layers["umi"] = b.layers["counts"].copy()
    for other in (
        b,
        al.get.pseudobulk(b, "group"),
        al.get.pseudobulk(b, "group", replicate="donor", layer="umi"),
    ):
        with pytest.raises(ValueError, match="pseudobulk"):
            al.concat({"d1": left, "d2": other})
    with pytest.raises(ValueError, match="pseudobulk"):
        al.concat({"d1": a, "d2": right})
    incomplete = right.copy()
    del incomplete.obs["donor"]
    with pytest.raises(ValueError, match="grouping keys"):
        al.concat({"d1": left, "d2": incomplete})
    incomplete = right.copy()
    del incomplete.obs["psbulk_cells"]
    with pytest.raises(ValueError, match="psbulk_cells"):
        al.concat({"d1": left, "d2": incomplete})
    right.obs["psbulk_cells"] = 0
    with pytest.raises(ValueError, match="psbulk_cells"):
        al.concat({"d1": left, "d2": right})
    del right.uns["allos"]["pseudobulk"]
    with pytest.raises(ValueError, match="pseudobulk metadata"):
        al.concat({"d1": left, "d2": right})
