"""Exercise the local explorer and replay its Python exports on controlled inputs."""

import json
from pathlib import Path

import anndata as ad
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from allos import dashboard

pytest.importorskip("streamlit", minversion="1.56")
pytest.importorskip("scanpy")
AppTest = pytest.importorskip("streamlit.testing.v1").AppTest
APP = Path(dashboard.__file__).with_name("_app.py")


def _start(monkeypatch, tmp_path, **recipe):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("ALLOS_DASHBOARD", json.dumps(recipe))
    app = AppTest.from_file(str(APP), default_timeout=45).run()
    assert not app.exception and not app.error
    return app


def _widget(widgets, label):
    return next(widget for widget in widgets if widget.label == label)


def _replay(app):
    assert not app.exception and not app.error
    namespace = {}
    exec(app.code[0].value, namespace)
    plt.close(namespace["fig"])
    assert "<svg" in Path("allos.svg").read_text(encoding="utf-8")
    shown = next(table.value for table in app.dataframe if "psi" in table.value)
    usage = namespace["usage"]
    expression = namespace["expression"]
    totals = usage.drop_duplicates("cell_type").set_index("cell_type").gene_count
    assert expression.index.tolist() == totals.index.tolist()
    np.testing.assert_array_equal(expression["count"], totals)
    expected = usage.drop(columns="gene_symbol").assign(psi=100 * usage.psi)
    keys = ["cell_type", "transcript_id"]
    pd.testing.assert_frame_equal(
        shown.set_index(keys).sort_index(), expected.set_index(keys).sort_index()
    )
    return usage


def test_example_with_visible_groups(monkeypatch, tmp_path):
    app = _start(monkeypatch, tmp_path, source="e18")
    view = _widget(app.selectbox, "View")
    assert view.value == "Heatmap"
    groups = ["Cycling RG", "Radial glia"]
    # AppTest runs Python only. Apply the selection the browser sends to the dialog.
    app.session_state["groups_e18_cell_type"] = groups
    view.select("Replicates").run()
    usage = _replay(app)
    assert set(usage.gene_symbol) == {"Clta"}
    assert set(usage.cell_type) == set(groups)
    assert "isoform_replicates" in app.code[0].value


def test_legacy_counts_without_coordinates_or_models(monkeypatch, tmp_path):
    path = tmp_path / "mouse's counts.h5ad"
    ad.AnnData(
        np.array([[4, 1, 5, 99], [1, 1, 2, 99], [0, 0, 0, 99], [1, 1, 2, 99]]),
        obs=pd.DataFrame(
            {"cell_type": ["A", "A", "B", "B"], "site": ["north", "south"] * 2},
            index=list("wxyz"),
        ),
        var=pd.DataFrame({"gene_id": ["Clta"] * 3 + ["Myl6"]}, index=["tx1", "tx2", "tx3", "tx4"]),
    ).write_h5ad(path)
    app = _start(
        monkeypatch,
        tmp_path,
        source="h5ad",
        data=str(path),
        layer="X",
        gene_column="gene_id",
        groupby="cell_type",
        gene="Myl6",
        filters={"site": ["north"]},
    )
    options = _widget(app.selectbox, "View").options
    assert "Usage map" not in options and "Transcript structure" not in options
    _widget(app.selectbox, "Gene").select("Clta").run()
    _widget(app.multiselect, "Choose transcripts").select("tx1").run()
    usage = _replay(app)
    assert set(usage.transcript_id) == {"tx1", "tx2", "tx3"}
    # The hidden transcripts still contribute to the denominator. No coverage stays missing.
    selected = usage[usage.transcript_id == "tx1"].set_index("cell_type")
    assert selected.loc["A", "psi"] == pytest.approx(4 / 10)
    assert pd.isna(selected.loc["B", "psi"])
    svg = Path("allos.svg").read_text(encoding="utf-8")
    assert "tx1" in svg and "tx2" not in svg and "tx3" not in svg


def test_gex_normalisation_survives_view_changes(monkeypatch, tmp_path):
    path = tmp_path / "panel.h5ad"
    ad.AnnData(
        np.array([[2, 1], [1, 0], [0, 0]]),
        obs=pd.DataFrame({"cell_type": ["A", "A", "B"], "library": [10, 2, 0]}, index=list("xyz")),
        var=pd.DataFrame({"gene_id": ["Clta", "Clta"]}, index=["tx1", "tx2"]),
    ).write_h5ad(path)
    app = _start(
        monkeypatch,
        tmp_path,
        source="h5ad",
        data=str(path),
        layer="X",
        gene_column="gene_id",
        groupby="cell_type",
        gene="Clta",
        depth_column="library",
    )
    assert "add_gex_band='library'" in app.code[0].value
    _widget(app.selectbox, "View").select("Dot plot").run()
    assert not app.error and not app.exception
    ns = {}
    exec(app.code[0].value, ns)
    plt.close(ns["fig"])
    np.testing.assert_allclose(ns["expression"]["mean"], [4000, np.nan])
    np.testing.assert_allclose(ns["expression"]["detected"], [1, 0])
