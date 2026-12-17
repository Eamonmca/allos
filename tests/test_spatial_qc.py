"""Check spatial QC against the count tables and filter preview."""

import sys
from xml.etree import ElementTree

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

import allos as al


def test_scanpy_install_hint(monkeypatch):
    monkeypatch.setitem(sys.modules, "scanpy", None)
    with pytest.raises(ImportError, match=r"allos\[scanpy\]"):
        al.pl.spatial_qc(al.datasets.mouse_spatial())


def test_spatial_filter_decisions_and_alignment(monkeypatch, tmp_path):
    sc = pytest.importorskip("scanpy")
    data = al.datasets.mouse_spatial(full_section=True)
    data.layers["umi"] = data.layers.pop("counts")
    data.X = None
    obs = data.obs.copy()
    xy = data.obsm["spatial"].copy()
    rules = dict(min_counts=5, min_transcripts=3, layer="umi")
    preview = al.pp.filter_cells(data, preview=True, **rules)
    embedding = sc.pl.embedding

    def check_embedding(view, *args, **kwargs):
        assert view.n_vars == 0 and view.X is None
        assert not view.layers and not view.uns
        return embedding(view, *args, **kwargs)

    monkeypatch.setattr(sc.pl, "embedding", check_embedding)
    fig = al.pl.spatial_qc(data, **rules)
    try:
        fig.canvas.draw()
        values = [preview.total_counts, preview.n_transcripts_by_counts, ~preview.keep]
        for ax, expected in zip(fig.axes[:3], values, strict=True):
            assert ax.yaxis_inverted() and ax.get_aspect() == 1
            np.testing.assert_allclose(ax.axis(), fig.axes[0].axis())
            points = ax.collections[0]
            np.testing.assert_array_equal(points.get_offsets(), xy)
            np.testing.assert_array_equal(points.get_array(), expected)
        assert [t.get_text() for t in fig.legends[0].texts] == ["Keep 2,406", "Exclude 154"]
        pd.testing.assert_frame_equal(data.obs, obs)
        np.testing.assert_array_equal(data.obsm["spatial"], xy)
        with mpl.rc_context({"svg.fonttype": "none"}):
            fig.savefig(tmp_path / "qc.svg")
        root = ElementTree.parse(tmp_path / "qc.svg")
        assert root.findall(".//{*}text") and not root.findall(".//{*}image")
    finally:
        plt.close(fig)


def test_spatial_qc_coordinates_and_no_decisions():
    pytest.importorskip("scanpy")
    data = al.datasets.mouse_spatial()
    fig = al.pl.spatial_qc(data)
    try:
        fig.canvas.draw()
        assert len(fig.axes) == 4 and not fig.legends
    finally:
        plt.close(fig)
    data.obsm["spatial"] = np.full((data.n_obs, 2), np.nan)
    with pytest.raises(ValueError, match="finite"):
        al.pl.spatial_qc(data)
    del data.obsm["spatial"]
    with pytest.raises(ValueError, match="spatial"):
        al.pl.spatial_qc(data)
