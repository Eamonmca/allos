"""Loading the human example is offline unless explicitly requested."""

import os
from io import BytesIO

import pytest

import allos as al


def _offline(*args, **kwargs):
    pytest.fail("Unexpected GEM-X download")


def test_gemx_cache_is_opt_in(monkeypatch, tmp_path):
    monkeypatch.setattr("allos._gemx.urlopen", _offline)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    for options, folder in [({}, tmp_path / "allos/gemx"), ({"cache_dir": tmp_path}, tmp_path)]:
        with pytest.raises(FileNotFoundError, match="download=True") as error:
            al.datasets.human_gemx(**options)
        assert str(folder / "wgEncodeGencodeAttrsV32.txt.gz") in str(error.value)
    assert not list(tmp_path.iterdir())
    with pytest.raises(ValueError, match="H5AD"):
        al.datasets.human_gemx(tmp_path / "panel.h5ad", download=True)
    with pytest.raises(TypeError, match="booleans"):
        al.datasets.human_gemx(download="False")


def test_gemx_rejects_bad_download_and_corrupt_cache(monkeypatch, tmp_path):
    monkeypatch.setattr("allos._gemx.urlopen", lambda *a, **k: BytesIO(b"truncated"))
    with pytest.raises(ValueError, match="SHA-256"):
        al.datasets.human_gemx(cache_dir=tmp_path, download=True)
    assert not list(tmp_path.iterdir())

    monkeypatch.setattr("allos._gemx.urlopen", _offline)
    cached = tmp_path / "wgEncodeGencodeAttrsV32.txt.gz"
    cached.write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="SHA-256"):
        al.datasets.human_gemx(cache_dir=tmp_path, download=True)
    assert cached.read_bytes() == b"corrupt"


def test_gemx_verified_panel(monkeypatch, tmp_path):
    path = os.environ.get("ALLOS_GEMX_H5AD")
    if not path:
        pytest.skip("Set ALLOS_GEMX_H5AD to verify the optional public panel.")
    monkeypatch.setattr("allos._gemx.urlopen", _offline)
    data = al.datasets.human_gemx(path, annotate=False)
    assert data.shape == (5578, 72)
    assert data.layers["counts"].sum() == 816904
    assert data.var.gene_id.nunique() == 24
    assert "allos_transcripts" not in data.varm
    data.X.data[:] = 0
    file = tmp_path / "panel.h5ad"
    data[::-1, ::-1].copy().write_h5ad(file)
    restored = al.datasets.human_gemx(file)
    assert (restored.X != data.layers["counts"][::-1, ::-1]).nnz == 0
    assert len(al.get.transcripts(restored)) == 72

    data.layers["counts"].data[0] += 1
    data.write_h5ad(file)
    with pytest.raises(ValueError, match="raw counts"):
        al.datasets.human_gemx(file)
