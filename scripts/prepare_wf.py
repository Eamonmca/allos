"""Extract a 32-transcript × 24-cell MEX from ONT's Jurkat 2_1 wf-single-cell v2.4.1 output.

Download the three files named in SHA256 from SOURCE into a local directory.
Run python prepare_wf.py INPUT_DIR NEW_DIR. No network access is needed for extraction.

Oxford Nanopore Technologies, https://epi2me.nanoporetech.com/sc-gemx-2025.02/
Data licence CC BY-NC 4.0, https://registry.opendata.aws/ont-open-data/
"""

import argparse
import gzip
import hashlib
from itertools import islice
from pathlib import Path

SOURCE = (
    "https://ont-open-data.s3.amazonaws.com/sc_gemx_2025.02/analysis/basic_outputs/"
    "jurkat/jurkat_2_1/PBC10875_20250123_jurkat_2_1/"
    "PBC10875_20250123_jurkat_2_1.transcript_raw_feature_bc_matrix/"
)
SHA256 = {
    "matrix.mtx.gz": "6b304d56b9a4606020b11a37b9728764a7dede626e3cced503196aac95adaa0e",
    "features.tsv.gz": "93dde79e45da55bf6ea936d4b13eae6896caa146834ab5756d4765b840d84997",
    "barcodes.tsv.gz": "95360dc9629965bc4a6658327ce1687ef878249c3b9ebbab538391630d5935d9",
}


def prepare(source: Path, destination: Path) -> None:
    """Verify the original files, then copy their leading rows and columns."""
    for name, digest in SHA256.items():
        if hashlib.sha256((source / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"SHA-256 mismatch for {name}. Expected the file at {SOURCE}{name}")

    subset = {}
    for name, n in [("features.tsv.gz", 32), ("barcodes.tsv.gz", 24)]:
        with gzip.open(source / name, "rb") as stream:
            subset[name] = b"".join(islice(stream, n))

    with gzip.open(source / "matrix.mtx.gz", "rb") as stream:
        header = next(stream) + next(stream)  # Matrix Market banner and ONT metadata
        next(stream)  # Original dimensions
        entries = []
        for line in stream:
            row, col, _ = line.split()
            if int(row) > 32:  # This specific checked input is sorted by row.
                break
            if int(col) <= 24:
                entries.append(line)
    dims = f"32 24 {len(entries)}\n".encode()
    subset["matrix.mtx.gz"] = header + dims + b"".join(entries)

    destination.mkdir(parents=True, exist_ok=False)
    for name, data in subset.items():
        (destination / name).write_bytes(gzip.compress(data, compresslevel=9, mtime=0))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_dir", type=Path)
    parser.add_argument("new_dir", type=Path)
    args = parser.parse_args()
    prepare(args.input_dir, args.new_dir)
