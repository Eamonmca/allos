"""Rebuild anatomical spot labels from the published GSE153859 Seurat objects.

Run python scripts/prepare_regions.py /tmp/regions.tsv.gz. Read the final 12 MiB of
each double-gzipped RDS (36 MiB total). Use --archives DIR for local copies.
The byte offsets below apply only to these exact archives, verified by SHA-256.
"""

import argparse
import gzip
import hashlib
import re
import struct
import zlib
from io import BytesIO
from pathlib import Path
from urllib.request import Request, urlopen

BASE = "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE153nnn/GSE153859/suppl/"
SIZE = 12 * 1024**2
# Length, SHA-256 of the tail, then byte offset of a DEFLATE block in each layer.
FILES = {
    "CBS1": (
        3182331684,
        "c85ab32ee8f38302c37857513250a6076403a5340b9a77389d21a02552a66404",
        1015,
        781127,
    ),
    "CBS2": (
        3319655763,
        "27c0d1144bc6f1a4dcd9c4eb82c2ef32e258e349ab0647e1a17f0e23d44ff5a3",
        13751,
        570589,
    ),
    "MOB": (
        828582027,
        "27abc6ee926c71b39d0cb59545ad373e2fe348a300b25a6b83e3be171db2b6ff",
        1743,
        959372,
    ),
}
TABLE_SHA256 = "f234570ca6ddf71f879966d1adc873bbd7f4833a1b49338796ae9e4321256c86"


def inflate(data, offset):
    # Shift to a valid block boundary. Discard early content that can reference
    # a missing 32 KiB dictionary. Labels are tens of MiB beyond the restart.
    data = data[offset:]
    stream = zlib.decompressobj(-15, zdict=bytes(32768))
    raw = stream.decompress(data)
    if not stream.eof:
        raise ValueError("Incomplete RDS tail")
    return raw


def labels(section, archives):
    name = f"GSE153859_{section}.rds.gz"
    size, digest, first, second = FILES[section]
    if archives:
        with (archives / name).open("rb") as f:
            f.seek(-SIZE, 2)
            data = f.read()
    else:
        request = Request(BASE + name, headers={"Range": f"bytes={size - SIZE}-{size - 1}"})
        with urlopen(request, timeout=120) as f:
            data = f.read(SIZE)
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"Unexpected RDS tail for {name}")
    raw = inflate(inflate(data, first), second)
    # R serializes the active.ident factor in XDR order. Integer codes are
    # followed by its barcode names and region levels. Verify the final table.
    stream = BytesIO(raw)
    stream.seek(raw.index(b"active.ident") + len(b"active.ident"))

    def integer():
        return struct.unpack(">I", stream.read(4))[0]

    def strings():
        stream.read(8)
        if integer() != 16:
            raise ValueError("Expected a string vector")
        for _ in range(integer()):
            if integer() != 262153:
                raise ValueError("Expected an ASCII string")
            yield stream.read(integer()).decode("ascii")

    if integer() != 781:
        raise ValueError("Expected an R factor")
    codes = [integer() for _ in range(integer())]
    barcodes = list(strings())
    levels = list(strings())
    for name, code in sorted(zip(barcodes, codes, strict=True)):
        if not re.fullmatch(r"[ACGT]{16}-1", name) or not 1 <= code <= len(levels):
            raise ValueError(f"Bad barcode or factor code in {section}")
        yield f"{section}\t{name[:-2]}\t{levels[code - 1]}\n"


def prepare(output, archives=None):
    rows = (line for section in FILES for line in labels(section, archives))
    table = ("section\tbarcode\tregion\n" + "".join(rows)).encode()
    if hashlib.sha256(table).hexdigest() != TABLE_SHA256:
        raise ValueError("The region table differs from the verified barcodes and labels")
    with (
        output.open("xb") as f,
        gzip.GzipFile(filename="", fileobj=f, mode="wb", mtime=0) as archive,
    ):
        archive.write(table)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--archives", type=Path)
    args = parser.parse_args()
    prepare(args.output, args.archives)
