"""Make a local human GEM-X benchmark with 24 genes and four biological libraries.

Run python scripts/prepare_gemx.py CACHE OUTPUT.h5ad --download to fetch 94 MB.
Omit --download to reuse the verified inputs offline. Requires installed Allos.

Oxford Nanopore Technologies, https://epi2me.nanoporetech.com/sc-gemx-2025.02/
Raw transcript MEX, wf-single-cell v2.4.1. Data licence CC BY-NC 4.0,
https://registry.opendata.aws/ont-open-data/. Keep data outside the package.
Use for software checks only. Chemistry differs systematically between cell lines.
"""

import argparse
from pathlib import Path

import allos as al


def prepare(cache: Path, output: Path, *, download: bool = False) -> None:
    """Write a portable GEM-X panel with all 72 transcript models."""
    if output.exists():
        raise FileExistsError(output)
    result = al.datasets.human_gemx(cache_dir=cache, download=download)
    result.write_h5ad(output, compression="gzip")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--download", action="store_true", help="Fetch missing inputs")
    args = parser.parse_args()
    prepare(args.cache, args.output, download=args.download)
