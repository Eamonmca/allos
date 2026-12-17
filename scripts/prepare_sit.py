"""Rebuild the 253-gene panel for Lebrigand et al. (2023), doi:10.1093/nar/gkad169.

Install openpyxl for this script only. Supply the three GSE153859 SiT archives
in one directory, the unmodified supplementary workbook and GENCODE mouse M24.
Run python scripts/prepare_sit.py ARCHIVES "09.Supplementary Tables.xlsx" \
gencode.vM24.annotation.gtf.gz NEW_OUTPUT_DIRECTORY

The separate region labels and Visium coordinates are not rebuilt here.
"""

import argparse
import gzip
import hashlib
from contextlib import closing
from pathlib import Path

import openpyxl
from prepare_cbs1 import SECTIONS, source

TABLES = "4ef246b5aad6978b10d32d1d49b1a67c573f6812b6ccf1bbf6c741fd2d87dc73"
M24 = "20abc839a79b81c1e00c82baf28fa043f32b81bb57b7794bc4af60ffede74dde"


def panel(tables):
    """S5 contains one gene column per section. S3 lists ISS transcript names."""
    with closing(openpyxl.load_workbook(tables, read_only=True, data_only=True)) as book:
        s5 = list(book["Supplementary Table S5"].iter_rows(min_row=20, values_only=True))
        genes = {
            label: {row[i] for row in s5 if row[i]}
            for label, i in [("MOB", 1), ("CBS1", 12), ("CBS2", 23)]
        }
        s7 = list(book["Supplementary Table S7"].iter_rows(min_row=5, values_only=True))
        for i, label in enumerate(["CBS1", "CBS2"]):
            if genes[label] != {row[i] for row in s7 if row[i]}:
                raise ValueError(f"{label} membership differs between S5 and S7")
        s3 = book["Supplementary Table S3"].iter_rows(min_row=5, values_only=True)
        genes["ISS"] = {row[0].rsplit("-", 1)[0] for row in s3}
    return genes


def prepare(archives: Path, tables: Path, gtf: Path, output: Path):
    for path, digest in [(tables, TABLES), (gtf, M24)]:
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                raise ValueError(f"Unexpected checksum for {path.name}")

    groups = panel(tables)
    genes = sorted(set.union(*groups.values()))
    if len(genes) != 253:
        raise ValueError("Unexpected SiT gene panel")
    output.mkdir(parents=True, exist_ok=False)
    with (output / "publication.tsv").open("x", encoding="utf-8", newline="") as out:
        print("gene_symbol", *groups, sep="\t", file=out)
        for gene in genes:
            print(gene, *(int(gene in g) for g in groups.values()), sep="\t", file=out)

    # Keep every selected source row in its original order, including undef.
    selected = {gene.encode() for gene in genes}
    transcripts = set()
    for section, (accession, *_) in SECTIONS.items():
        archive = f"{accession}_{section}-SiT.tar.gz"
        rows = source(archives, archive, f"{section}_isomatrix.txt")
        counts = bytearray(next(rows))
        for row in rows:
            if row.partition(b"\t")[0] in selected:
                counts.extend(row)
                transcripts.add(row.split(b"\t", 2)[1])
        (output / f"{section}.txt.gz").write_bytes(gzip.compress(counts, mtime=0))
    transcripts.discard(b"undef")

    # Retain exact versioned IDs, including all their exon, CDS and UTR records.
    matched = set()
    with (
        gzip.open(gtf, "rb") as records,
        (output / "models.gtf.gz").open("xb") as raw,
        gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0) as out,
    ):
        for line in records:
            tid = line.partition(b'transcript_id "')[2].partition(b'"')[0]
            if tid in transcripts:
                out.write(line)
                if line.split(b"\t", 3)[2] == b"transcript":
                    matched.add(tid)
    if matched != transcripts or len(matched) != 1230:
        raise ValueError("Unexpected transcript panel or missing M24 models")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archives", type=Path)
    parser.add_argument("tables", type=Path)
    parser.add_argument("gtf", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    prepare(args.archives, args.tables, args.gtf, args.output)
