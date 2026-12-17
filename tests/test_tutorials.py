"""Execute tutorials against the installed package in a fresh IPython process."""

import os
import subprocess
import sys
from pathlib import Path

import nbformat
import pytest

TUTORIALS = Path(__file__).resolve().parents[1] / "docs" / "tutorials"


@pytest.mark.parametrize("path", sorted(TUTORIALS.glob("*.ipynb")), ids=lambda p: p.stem)
def test_tutorial(path, tmp_path, monkeypatch):
    notebook = nbformat.read(path, as_version=4)
    nbformat.validate(notebook)
    if path.stem == "16_switch_gemx":
        source = Path(os.environ.get("ALLOS_GEMX_H5AD", "gemx.h5ad")).expanduser().resolve()
        if "ALLOS_GEMX_H5AD" not in os.environ and not source.is_file():
            pytest.skip("Set ALLOS_GEMX_H5AD to run the optional GEM-X tutorial offline.")
        monkeypatch.setenv("ALLOS_GEMX_H5AD", str(source))
    subprocess.run(
        [sys.executable, "-I", "-m", "IPython", "--quick", "--no-banner", str(path)],
        cwd=tmp_path,
        check=True,
        timeout=90,
    )
