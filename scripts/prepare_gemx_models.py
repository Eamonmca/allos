"""Rebuild human structures from the GEM-X cache and GENCODE 32 (GRCh38).

Run with the verified input cache, gencode.v32.annotation.gff3.gz from
https://ftp.ebi.ac.uk/pub/databases/gencode/Gencode_human/release_32/
and a new GTF path. Preserve the reference versions alongside MEX-compatible IDs.
"""

import argparse
import gzip
import hashlib
import re
from pathlib import Path

DIGEST = "ac30c31f26301a613bf633889f0287357bf58bfa03d2ec6e146749063319c97f"
GENES = set(
    (
        "ACTR10 ACTR8 ATF4 ATP5MD ATP5PD ATP6V0C CD68 CDC20 CDC37 CLTA EEF1E1 HNRNPA3 "
        "HSPA4 MAP2K7 MAPK1 NDUFA6 NDUFA9 NDUFB6 NDUFS4 NDUFV3 RPL18A RPL31 RPS19 TUBB4B"
    ).split()
)
KINDS = {
    "transcript",
    "exon",
    "CDS",
    "start_codon",
    "stop_codon",
    "five_prime_UTR",
    "three_prime_UTR",
}


def prepare(cache, source, output):
    with source.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != DIGEST:
            raise ValueError("Unexpected checksum for GENCODE 32")
    measured = []
    for sample in ("293t_1_1", "293t_2_1", "jurkat_1_1", "jurkat_2_1"):
        with gzip.open(cache / sample / "features.tsv.gz", "rt") as features:
            measured.append({line.split("\t")[1] for line in features})
    selected = set.union(*measured)
    found, seen = {}, set()
    records, stops = [], {}
    lines = ["##source GENCODE 32 GRCh38 / GEM-X versionless transcript IDs\n"]
    match = re.compile(r";gene_name=([^;]+);")
    with gzip.open(source, "rt") as fh:
        for record in fh:
            gene = match.search(record)
            if not gene or gene[1] not in GENES:
                continue
            fields = record.rstrip().split("\t")
            if fields[2] not in KINDS:
                continue
            attrs = dict(item.split("=", 1) for item in fields[8].strip(";").split(";"))
            ref = attrs["transcript_id"]
            tid = ref.partition(".")[0]
            if tid not in selected:
                continue
            if found.setdefault(tid, ref) != ref or not all(tid in panel for panel in measured):
                raise ValueError(f"Ambiguous or unmatched transcript {tid}")
            gid = attrs["gene_id"]
            tags = {"gene_id": gid.partition(".")[0], "transcript_id": tid}
            if fields[2] == "transcript":
                seen.add(gene[1])
                tags.update(source_transcript_id=ref, source_gene_id=gid)
                for key in ("gene_name", "transcript_name", "transcript_type", "protein_id"):
                    if key in attrs:
                        tags[key] = attrs[key]
            fields[8] = " ".join(f'{k} "{v}";' for k, v in tags.items())
            records.append((tid, fields))
            if fields[2] == "stop_codon":
                stops.setdefault(tid, []).append((int(fields[3]), int(fields[4])))
    # GFF3 includes the stop codon in the CDS. GTF records it separately.
    for tid, fields in records:
        if fields[2] == "CDS":
            a, b = int(fields[3]), int(fields[4])
            for start, end in stops.get(tid, []):
                if a <= start <= end <= b:
                    if fields[6] == "+" and b == end:
                        b = start - 1
                    elif fields[6] == "-" and a == start:
                        a = end + 1
                    else:
                        raise ValueError(f"Unexpected stop in {tid}")
            if b < a:
                continue
            fields[3], fields[4] = str(a), str(b)
        lines.append("\t".join(fields) + "\n")
    if len(found) != 72 or seen != GENES:
        raise ValueError("Expected 72 transcripts from all 24 genes.")
    with output.open("x", encoding="utf-8") as out:
        out.writelines(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("cache", "source", "output"):
        parser.add_argument(name, type=Path)
    prepare(**vars(parser.parse_args()))
