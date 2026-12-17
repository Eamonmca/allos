"""Counts implied by transcript structures must stay distinct from read evidence."""

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

import allos as al


@pytest.mark.parametrize("feature", ["junction", "exon"])
def test_myl6_partial_annotation_by_cell(feature, tmp_path):
    data = al.datasets.mouse_e18("s190")
    with pytest.warns(UserWarning, match="Matched"):
        al.pp.annotate_transcripts(data, al.datasets.mouse_gtf())
    data.X.data.fill(0)
    with pytest.warns(UserWarning):
        result = al.get.project_counts(data, feature, gene="Myl6")
    assert result.obs_names.equals(data.obs_names)
    assert result.var_names.is_unique
    assert result.var["gene_symbol"].eq("Myl6").all()
    assert result.var["chrom"].eq("10").all() and result.var["strand"].eq("-").all()
    for matrix in (result.X, result.layers["counts"]):
        assert sparse.isspmatrix_csr(matrix) and matrix.dtype.kind in "iu"
    assert (result.X != result.layers["counts"]).nnz == 0
    result.X.data.fill(0)
    path = tmp_path / "features.h5ad"
    result.write_h5ad(path)
    saved = ad.read_h5ad(path)
    meta = saved.uns["allos"]
    assert meta["feature_type"] == feature and meta["source"] == "transcript"
    assert meta["unit"] == "assignment" and meta["n_unmodelled_counts"] == 15
    with pytest.raises(ValueError):
        al.get.gene_counts(saved)

    raw = data.to_df(layer="counts")
    inc, skip = raw["ENSMUST00000218127.1"], raw["ENSMUST00000164181.1"]
    assert (inc.sum(), skip.sum()) == (233, 347)
    pairs = list(zip(saved.var["start"], saved.var["end"], strict=True))
    expected = inc + skip
    if feature == "junction":
        assert len(set(pairs)) == len(pairs) == 7
        specific = {
            (128491033, 128491719): inc,
            (128491764, 128492058): inc,
            (128491033, 128492058): skip,
        }
    else:
        # The two terminal exons overlap but have distinct boundaries on each end.
        assert len(set(pairs)) == len(pairs) == 9
        specific = {
            (128491719, 128491764): inc,
            (128490860, 128491033): inc,
            (128490859, 128491033): skip,
            (128493808, 128493857): inc,
            (128493808, 128493875): skip,
        }
    assert specific.keys() <= set(pairs)
    for j, pair in enumerate(pairs):
        actual = saved.layers["counts"][:, j].toarray().ravel()
        np.testing.assert_array_equal(actual, specific.get(pair, expected))


def test_shared_symbol_and_single_exon_loci(tmp_path):
    path = tmp_path / "shared.gtf"
    path.write_text(
        '1\t.\texon\t1\t10\t.\t+\t.\ttranscript_id "a"; gene_id "G1";\n'
        '1\t.\texon\t1\t10\t.\t+\t.\ttranscript_id "b"; gene_id "G1";\n'
        '2\t.\texon\t1\t10\t.\t-\t.\ttranscript_id "c"; gene_id "G2";\n'
    )
    var = pd.DataFrame({"gene_symbol": ["Shared"] * 3}, index=["a", "b", "c"])
    raw = sparse.csc_matrix([[250, 12, 3], [0, 0, 2]], dtype=np.uint8)
    data = ad.AnnData(var=var, shape=raw.shape, layers={"umi": raw})
    with pytest.raises(ValueError, match="models"):
        al.get.project_counts(data, "exon", layer="umi")
    al.pp.annotate_transcripts(data, path)
    with pytest.raises(ValueError, match="Multiple gene IDs"):
        al.get.project_counts(data, "exon", gene="Shared", layer="umi")
    exons = al.get.project_counts(data, "exon", layer="umi")
    assert exons.var_names.is_unique and exons.n_vars == 2
    ordered = exons[:, exons.var["gene_id"].argsort().to_numpy()]
    np.testing.assert_array_equal(ordered.X.toarray(), [[262, 3], [0, 2]])
    junctions = al.get.project_counts(data, "junction", gene="G1", layer="umi")
    assert junctions.shape == (2, 0)
    assert sparse.isspmatrix_csr(junctions.X)


def test_exact_membership_and_missing_contributors(tmp_path):
    # A and B share the first intron but have different middle exons. A and C
    # share the middle exon with different flanking junctions. D is unspliced.
    models = {
        "A": [(1, 4), (7, 9), (15, 20)],
        "B": [(1, 4), (7, 10), (15, 20)],
        "C": [(1, 5), (7, 9), (16, 20)],
        "D": [(1, 5), (6, 9)],
    }
    path = tmp_path / "boundaries.gtf"
    path.write_text(
        "".join(
            f'1\t.\texon\t{a}\t{b}\t.\t+\t.\ttranscript_id "{t}"; gene_id "G";\n'
            for t, exons in models.items()
            for a, b in exons
        )
    )

    def library(values):
        return al.io.from_counts(
            pd.DataFrame([values], index=["c"]), gene_symbols=dict.fromkeys(models, "S")
        )

    with pytest.warns(UserWarning, match="panels differ"):
        data = al.concat(
            {"one": library({"A": 1, "C": 4, "D": 8}), "two": library({"B": 2, "A": 1})}
        )
    al.pp.annotate_transcripts(data, path)
    for feature, key, members, values, complete in [
        ("junction", "S:4-6", {"A", "B"}, [1, 3], [False, True]),
        ("exon", "S:6-9", {"A", "C"}, [5, 1], [True, False]),
    ]:
        result = al.get.project_counts(data, feature)
        selected = result[:, [key]]
        ids = np.asarray(selected.uns["allos"]["transcript_ids"])
        assert set(ids[selected.varm["transcript_membership"].indices]) == members
        np.testing.assert_array_equal(selected.layers["counts"].toarray().ravel(), values)
        assert selected.varm["allos_measured"].loc[key].tolist() == complete
        assert (result.var["start"] < result.var["end"]).all()
