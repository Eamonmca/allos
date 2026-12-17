"""Public tutorial objects must retain the measured denominator and exact models."""

import os

import anndata as ad
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

import allos as al


@pytest.mark.parametrize(
    "loader, options, release",
    [
        *(("mouse_e18", {"sample": sample}, "M18") for sample in ["s190", "s951", "umap"]),
        ("mouse_cortex", {}, "M24"),
        ("mouse_brain", {}, "M24"),
        ("mouse_spatial", {}, "M24"),
        *(
            ("mouse_spatial", {"section": section, "panel": panel}, "M24")
            for section in ["CBS1", "CBS2", "MOB"]
            for panel in ["demo", "publication"]
        ),
    ],
)
def test_models_survive_h5ad_and_analysis(loader, options, release, tmp_path):
    load = getattr(al.datasets, loader)
    raw = load(**options)
    data = load(**options, annotate=True)
    assert "allos_transcripts" not in raw.varm
    assert raw.var_names.equals(data.var_names) and raw.obs_names.equals(data.obs_names)
    assert data.uns["annotation_release"] == f"GENCODE {release}"
    assert (data.X != raw.layers["counts"]).nnz == 0
    data.X.data[:] = 0
    data.write_h5ad(tmp_path / "data.h5ad")
    saved = ad.read_h5ad(tmp_path / "data.h5ad")
    assert (saved.layers["counts"] != raw.layers["counts"]).nnz == 0
    assert saved.var.gene_id.str.startswith("ENSMUSG").all()
    models = al.get.transcripts(saved)
    assert models.transcript_ids.equals(saved.var_names)
    symbol = saved.var.gene_symbol.iloc[0]
    stable = saved.var.gene_id.iloc[0]
    assert set(models.get_transcripts_by_gene_id(stable)) == set(
        saved.var_names[saved.var.gene_symbol.eq(symbol)]
    )
    pd.testing.assert_frame_equal(
        al.get.isoform_usage(saved, stable), al.get.isoform_usage(saved, symbol)
    )


def test_same_transcript_can_have_different_coding_evidence():
    tid = "ENSMUST00000133356.7"
    e18 = al.get.transcripts(al.datasets.mouse_e18("s951", annotate=True))
    adult = al.get.transcripts(al.datasets.mouse_spatial(section="CBS1", annotate=True))
    np.testing.assert_array_equal(e18.arrays(tid)["exons"], adult.arrays(tid)["exons"])
    assert not e18.arrays(tid)["cds"].size and adult.arrays(tid)["cds"].size


def test_human_structure_tracks_after_aggregation():
    path = os.environ.get("ALLOS_GEMX_H5AD")
    if not path:
        pytest.skip("Set ALLOS_GEMX_H5AD for the optional GEM-X panel.")
    cells = al.datasets.human_gemx(path)
    pb = al.get.pseudobulk(cells, "cell_line", replicate="sample")
    models = al.get.transcripts(pb, gene="NDUFV3")
    assert len(models) == 4
    ids = ["ENST00000354250", "ENST00000340344"]
    long, short = [models.arrays(t) for t in ids]
    assert len(long["exons"]) == 4 and len(short["exons"]) == 3
    assert np.diff(long["exons"][2]).item() == 1095
    assert [np.diff(row["cds"], axis=1).sum() for row in (long, short)] == [1419, 324]
    fig = al.pl.isoform_replicates(pb, "NDUFV3", "cell_line", "sample", transcripts=ids)
    try:
        labels = {t.get_text() for a in fig.axes for t in a.texts}
        assert set(ids) <= labels and "No GTF match" not in labels
        assert any(len(a.patches) >= 7 for a in fig.axes)
    finally:
        plt.close(fig)
