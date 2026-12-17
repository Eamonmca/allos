"""Rebuild the small SiT count and position files from two local GEO archives.

Download instructions and source attribution are in docs/counts.md.
Run python scripts/prepare_cbs1.py /path/to/archives /path/to/new/output [--section CBS2]
"""

import argparse
import gzip
import hashlib
import tarfile
from pathlib import Path

GENES = {b"Myl6", b"Clta", b"Snap25", b"Bin1", b"Gnas", b"Mbp", b"Pkm"}
SECTIONS = {
    # SiT counts, Visium coordinates, Visium directory, panel rows, tissue spots.
    "CBS1": ("GSM4656183", "GSM4656180", "hip142078", 57, 2560),
    "CBS2": ("GSM4656182", "GSM4656179", "hip142079", 57, 2500),
    "MOB": ("GSM4656184", "GSM4656181", "mob164315", 49, 918),
}
SHA256 = {
    "GSM4656183": "4afdb45de81322931980b5049770d727648e3edbd900e034e99c2b249148e19c",
    "GSM4656180": "d51a7cae815673e974cd18c9282b681859808b018e6441e4e6a5f2b521251e86",
    "GSM4656182": "c7c49b282c64db808936c44d85e8d521454f4226b9cd7f4fdb7408f00e9a39ba",
    "GSM4656179": "295a70c23ea186650c23de84a1930df78cbd9b59aba87e22b52b17994231cf94",
    "GSM4656184": "0d4d0c0fe7eeea74fe1be8817de43527d1df76677a44b34334a33c0f9c589b59",
    "GSM4656181": "453d113d920a4d8a789044d10654d82a1a34a2ce350018a8a98059161327e3bd",
}


def source(directory, archive, member):
    path = directory / archive
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != SHA256[archive.split("_")[0]]:
        raise ValueError(f"Unexpected checksum for {archive}")
    with tarfile.open(path, "r:gz") as tar:
        with tar.extractfile(member) as stream:
            yield from stream


def prepare(directory: Path, output: Path, section: str = "CBS1"):
    sit, visium, prefix, n_rows, n_spots = SECTIONS[section]
    counts = source(directory, f"{sit}_{section}-SiT.tar.gz", f"{section}_isomatrix.txt")
    header = next(counts)
    barcodes = header.rstrip().split(b"\t")[3:]
    rows = [line for line in counts if line.partition(b"\t")[0] in GENES]
    positions = source(
        directory,
        f"{visium}_{section}-illumina.tar.gz",
        f"{prefix}-spatial-illumina/spatial/tissue_positions_list.csv",
    )
    tissue = [line for line in positions if line.split(b",")[1] == b"1"]
    matched = {line.partition(b",")[0].removesuffix(b"-1") for line in tissue}
    if not (
        len(rows) == n_rows
        and len(barcodes) == len(tissue) == len(matched) == n_spots
        and set(barcodes) == matched
    ):
        raise ValueError(f"Unexpected {section} panel or unmatched positions")
    output.mkdir(parents=True, exist_ok=False)
    for name, lines in [
        (f"{section}_isomatrix.txt.gz", [header, *rows]),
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
    parser.add_argument("--section", choices=SECTIONS, default="CBS1")
    args = parser.parse_args()
    prepare(args.archives, args.output, args.section)
