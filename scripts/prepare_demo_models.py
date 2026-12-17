"""Rebuild mouse models for the E18 and seven-gene spatial count panels.

Run from a source checkout with the two unmodified GENCODE GRCm38 files::

    python scripts/prepare_demo_models.py gencode.vM18.annotation.gtf.gz \
        gencode.vM24.annotation.gtf.gz NEW_DIRECTORY

Download both files from https://ftp.ebi.ac.uk/pub/databases/gencode/Gencode_mouse/
using release_M18/ for E18 (https://pmc.ncbi.nlm.nih.gov/articles/PMC7423900/)
and release_M24/ for SiT (https://doi.org/10.1093/nar/gkad169). Keep the two
references separate. Some identical Gnas transcript IDs have the same exons
but different coding annotations. M24 also covers the cortical panel.

Keep versioned transcript and protein IDs, source intervals, strand and phase.
Use unprefixed contigs and stable gene IDs to match the cortex table and BAM.
Record the gene version separately. Only transcript rows need model metadata.
"""

import argparse
import gzip
import hashlib
import re
from pathlib import Path

MOUSE = Path(__file__).resolve().parents[1] / "src/allos/resources/mouse"
DIGESTS = {
    "M18": "bb7542435abaf9e776976b96cc9ce52a2e0e5c2954afc969328484f960c96a81",
    "M24": "20abc839a79b81c1e00c82baf28fa043f32b81bb57b7794bc4af60ffede74dde",
}


def measured(paths):
    """Match the original SiCeLoRe transcript axis and check symbols across inputs."""
    targets = {}
    for path in paths:
        opener = gzip.open if path.suffix == ".gz" else open
        with opener(path, "rb") as table:
            next(table)
            for row in table:
                symbol, tid, _ = row.split(b"\t", 2)
                if tid != b"undef" and targets.setdefault(tid, symbol) != symbol:
                    raise ValueError(f"Conflicting gene symbols for {tid!r}")
    return targets


def extract(path, release, targets):
    """Select complete models by exact versioned ID and compact their attributes."""
    with path.open("rb") as source:
        if hashlib.file_digest(source, "sha256").hexdigest() != DIGESTS[release]:
            raise ValueError(f"Unexpected checksum for {release} annotation")
    lines = [f"##source GENCODE {release} GRCm38\n"]
    models, exons = set(), set()
    with gzip.open(path, "rb") as records:
        for record in records:
            tid = record.partition(b'transcript_id "')[2].partition(b'"')[0]
            if tid not in targets:
                continue
            fields = record.decode().removeprefix("chr").split("\t")
            attrs = dict(re.findall(r'(\w+) "([^"]+)"', fields.pop()))
            if attrs["gene_name"].encode() != targets[tid]:
                raise ValueError(f"Unexpected gene symbol for {tid!r}")
            gene, version = attrs["gene_id"].split(".")
            values = {"gene_id": gene, "transcript_id": tid.decode()}
            if fields[2] == "transcript":
                models.add(tid)
                values["gene_version"] = version
                for name in ("gene_name", "transcript_name", "transcript_type", "protein_id"):
                    if name in attrs:
                        values[name] = attrs[name]
            elif fields[2] == "exon":
                exons.add(tid)
            fields.append(" ".join(f'{key} "{value}";' for key, value in values.items()))
            lines.append("\t".join(fields) + "\n")
    if models != targets.keys() or exons != models:
        raise ValueError(f"Missing transcript models or exons in {release}")
    return "".join(lines).encode()


def prepare(m18: Path, m24: Path, output: Path):
    e18 = measured(MOUSE / "e18" / f"{s}.tsv" for s in ("s190", "s951"))
    sit = measured(MOUSE / s.lower() / f"{s}_isomatrix.txt.gz" for s in ("CBS1", "CBS2", "MOB"))
    if (len(e18), len(sit)) != (34, 52):
        raise ValueError("Unexpected count panels")
    early = extract(m18, "M18", e18)
    spatial = extract(m24, "M24", sit)
    output.mkdir(parents=True, exist_ok=False)
    (output / "e18").mkdir()
    (output / "e18/models.gtf").write_bytes(early)
    (output / "supplement.gtf").write_bytes(spatial)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("m18", type=Path)
    parser.add_argument("m24", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    prepare(args.m18, args.m24, args.output)
