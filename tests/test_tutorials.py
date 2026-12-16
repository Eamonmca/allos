"""Execute tutorials against the installed package in a fresh IPython process."""

import subprocess
import sys
from pathlib import Path

import nbformat
import pytest

TUTORIALS = Path(__file__).resolve().parents[1] / "docs" / "tutorials"


@pytest.mark.parametrize("path", sorted(TUTORIALS.glob("*.ipynb")), ids=lambda p: p.stem)
def test_tutorial(path, tmp_path):
    notebook = nbformat.read(path, as_version=4)
    nbformat.validate(notebook)
    subprocess.run(
        [sys.executable, "-I", "-m", "IPython", "--quick", "--no-banner", str(path)],
        cwd=tmp_path,
        check=True,
        timeout=90,
    )
