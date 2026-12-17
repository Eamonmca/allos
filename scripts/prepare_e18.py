"""Rebuild the seven-gene E18 panels from the original SiCeLoRe GEO tables.

See docs/counts.md for the two local inputs, in s190 then s951 order.
"""

import argparse
import gzip
import hashlib
from pathlib import Path

GENES = {b"Myl6", b"Clta", b"Snap25", b"Bin1", b"Gnas", b"Mbp", b"Pkm"}
SHA256 = {
    "s190": "abb7f61975fa4e2d8870cb4a029b3bc89e8ad4dd45b6fed94d6d4c0b8a6f8062",
    "s951": "3215583c8a47c2243798b6c1002b56ba79d7891513a79297926b665d8d694180",
}


def prepare(s190: Path, s951: Path, output: Path):
    """Keep the original header and all rows for the selected gene symbols."""
    panels = {}
    for sample, path in (("s190", s190), ("s951", s951)):
        if hashlib.sha256(path.read_bytes()).hexdigest() != SHA256[sample]:
            raise ValueError(f"Unexpected checksum for {sample} at {path}")
        with gzip.open(path, "rb") as source:
            header = next(source)
            rows = [line for line in source if line.partition(b"\t")[0] in GENES]
            panels[sample] = b"".join([header, *rows])

    output.mkdir(parents=True, exist_ok=False)
    for sample, panel in panels.items():
        (output / f"{sample}.tsv").write_bytes(panel)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("s190", type=Path)
    parser.add_argument("s951", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    prepare(args.s190, args.s951, args.output)
