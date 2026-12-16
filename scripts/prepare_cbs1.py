"""Rebuild the small CBS1 count and position files from two local GEO archives.

Download instructions and source attribution are in docs/counts.md.
Run python scripts/prepare_cbs1.py /path/to/archives /path/to/new/output
"""

import argparse
import gzip
import hashlib
import tarfile
from pathlib import Path

GENES = {b"Myl6", b"Clta", b"Snap25", b"Bin1", b"Gnas", b"Mbp", b"Pkm"}
COUNTS = "GSM4656183_CBS1-SiT.tar.gz"
POSITIONS = "GSM4656180_CBS1-illumina.tar.gz"
SHA256 = {
    COUNTS: "4afdb45de81322931980b5049770d727648e3edbd900e034e99c2b249148e19c",
    POSITIONS: "d51a7cae815673e974cd18c9282b681859808b018e6441e4e6a5f2b521251e86",
}


def source(directory, archive, member):
    path = directory / archive
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != SHA256[archive]:
        raise ValueError(f"Unexpected checksum for {archive}")
    with tarfile.open(path, "r:gz") as tar:
        with tar.extractfile(member) as stream:
            yield from stream


def prepare(directory: Path, output: Path):
    counts = source(directory, COUNTS, "CBS1_isomatrix.txt")
    header = next(counts)
    barcodes = header.rstrip().split(b"\t")[3:]
    rows = [line for line in counts if line.partition(b"\t")[0] in GENES]
    positions = source(
        directory, POSITIONS, "hip142078-spatial-illumina/spatial/tissue_positions_list.csv"
    )
    tissue = [line for line in positions if line.split(b",")[1] == b"1"]
    matched = {line.partition(b",")[0].removesuffix(b"-1") for line in tissue}
    if not (
        len(rows) == 57
        and len(barcodes) == len(tissue) == len(matched) == 2560
        and set(barcodes) == matched
    ):
        raise ValueError("Unexpected CBS1 panel or unmatched positions")
    output.mkdir(parents=True, exist_ok=False)
    for name, lines in [
        ("CBS1_isomatrix.txt.gz", [header, *rows]),
        ("tissue_positions_list.csv.gz", tissue),
    ]:
        with (
            (output / name).open("xb") as raw,
            gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0) as f,
        ):
            f.writelines(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archives", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    prepare(args.archives, args.output)
