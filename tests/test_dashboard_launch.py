"""Test the launcher contract without needing Streamlit or opening a port."""

import json
import os
import sys
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import pytest

from allos import dashboard


@pytest.fixture
def server(monkeypatch):
    calls = []

    def record(command, *, env, check):
        assert check and command[:4] == [sys.executable, "-m", "streamlit", "run"]
        assert Path(command[4]).name == "_app.py"
        assert "--server.address=127.0.0.1" in command
        assert "--browser.gatherUsageStats=false" in command
        assert "--server.enableStaticServing=false" in command
        assert {k for k in env if k.startswith("ALLOS_")} == {"ALLOS_DASHBOARD", "ALLOS_GTF_CACHE"}
        calls.append((json.loads(env["ALLOS_DASHBOARD"]), command, env["ALLOS_GTF_CACHE"]))

    monkeypatch.setattr(dashboard, "find_spec", lambda name: True)
    monkeypatch.setattr(dashboard.subprocess, "run", record)
    return calls


def test_demo_and_local_cli(tmp_path, monkeypatch, server):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("ALLOS_DATA", "stale.h5ad")
    monkeypatch.setenv("ALLOS_GTF_CACHE", str(tmp_path / "cache"))
    dashboard.main(["dashboard"])
    profile, command, cache = server[-1]
    assert profile == {"source": "e18"}
    assert "--server.port=8501" in command
    assert cache == str(tmp_path / "cache")
    assert os.environ["ALLOS_DATA"] == "stale.h5ad"
    dashboard.main(["dashboard", "--example", "cbs1", "--gene", "Myl6"])
    assert server[-1][0] == {"source": "cbs1", "gene": "Myl6"}
    path = tmp_path / "my counts.h5ad"
    gtf = tmp_path / "annotation.gtf.gz"
    path.touch()
    gtf.touch()
    dashboard.main(
        [
            "dashboard",
            path.name,
            "--gtf",
            gtf.name,
            "--layer",
            "counts",
            "--gene-column",
            "symbol",
            "--transcript-column",
            "tid",
            "--groupby",
            "type",
            "--replicate",
            "mouse",
            "--gene",
            "Clta",
            "--port",
            "8912",
        ]
    )
    profile, command, _ = server[-1]
    assert "--server.port=8912" in command
    assert str(path) not in command
    assert profile == dict(
        source="h5ad",
        data=str(path),
        gtf=str(gtf),
        layer="counts",
        gene_column="symbol",
        transcript_column="tid",
        groupby="type",
        replicate="mouse",
        gene="Clta",
    )
    dashboard.main(["dashboard", "--data", path.name])
    assert server[-1][0] == {"source": "h5ad", "data": str(path)}


def test_saved_profile(tmp_path, server):
    (tmp_path / "data.h5ad").touch()
    profile = tmp_path / "example.json"
    profile.write_text(json.dumps({"source": "h5ad", "data": "data.h5ad", "gene": "Clta"}))
    dashboard.main(["dashboard", "--manifest", str(profile)])
    config = server[-1][0]
    assert config["data"] == str(tmp_path / "data.h5ad")
    assert config["gene"] == "Clta"


def test_invalid_input_and_missing_extra(monkeypatch, server, tmp_path):
    with pytest.raises(SystemExit):
        dashboard.main(["dashboard", "--example", "e18", "file.h5ad"])
    with pytest.raises(ValueError, match="port"):
        dashboard.launch(port=65536)
    with pytest.raises(ValueError, match="Choose one"):
        dashboard.launch("file.h5ad", manifest="profile.json")
    with pytest.raises(FileNotFoundError):
        dashboard.launch(tmp_path / "missing.h5ad")
    with pytest.raises(ValueError, match="local dataset"):
        dashboard.launch(example="e18", layer="X")
    monkeypatch.setattr(dashboard, "find_spec", lambda name: None)
    with pytest.raises(ImportError, match=r"allos\[dashboard\]"):
        dashboard.launch()
    assert not server


@pytest.mark.parametrize("interrupt", [False, True])
def test_private_snapshot_cleanup(monkeypatch, server, interrupt):
    source = ad.AnnData(
        np.array([[1], [3]]), obs=pd.DataFrame({"kind": ["a", "a"]}, index=["a", "b"])
    )
    original = source.obs.copy()
    snapshots = []

    def check(profile, port):
        path = Path(profile["data"])
        snapshots.append(path)
        assert not path.parent.stat().st_mode & 0o077
        assert not path.stat().st_mode & 0o077
        assert profile["source"] == "h5ad"
        np.testing.assert_array_equal(ad.read_h5ad(path).X, source.X)
        if interrupt:
            raise KeyboardInterrupt

    monkeypatch.setattr(dashboard, "_serve", check)
    if interrupt:
        with pytest.raises(KeyboardInterrupt):
            dashboard.launch(source)
    else:
        dashboard.launch(source)
    assert not snapshots[0].parent.exists()
    pd.testing.assert_frame_equal(source.obs, original)


def test_backed_data_and_read_gene(tmp_path, server):
    path = tmp_path / "panel.h5ad"
    counts = np.array([[1, 2, 3], [0, 0, 4]])
    ad.AnnData(
        X=counts,
        var=pd.DataFrame(
            {"name": ["A", "B", "A"], "tx": ["a1", "b1", "a2"]}, index=["1", "2", "3"]
        ),
        obsm={"X_umap": np.array([[0, 1], [1, 2]])},
    ).write_h5ad(path)
    backed = ad.read_h5ad(path, backed="r")
    try:
        dashboard.launch(backed)
        assert server[-1][0]["data"] == str(path)
        with pytest.raises(ValueError, match="subset"):
            dashboard.launch(backed[:1])
    finally:
        backed.file.close()
    gene = dashboard.read_gene(
        path, "A", layer="X", gene_column="name", transcript_column="tx", basis="X_umap"
    )
    assert list(gene.var_names) == ["a1", "a2"]
    np.testing.assert_array_equal(gene.layers["counts"].toarray(), counts[:, [0, 2]])
    np.testing.assert_array_equal(gene.obsm["X_umap"], [[0, 1], [1, 2]])
