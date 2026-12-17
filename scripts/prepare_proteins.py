"""Rebuild the mouse Bin1 example with Allos installed.

Run python scripts/prepare_proteins.py NEW_DIRECTORY. The four pinned inputs
(~32 MB) are downloaded only for this script. Use --cache DIR to reuse them.
GENCODE M24 and Ensembl 99 refer to the same GRCm38.p6 annotation.
See https://www.gencodegenes.org/mouse/releases.html and the data terms at
https://www.ensembl.org/info/about/legal/disclaimer.html and
https://pfam-docs.readthedocs.io/en/latest/pfam.html (Pfam, CC0).
"""

import argparse
import gzip
import hashlib
import json
import uuid
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlretrieve

import pysam

from allos import ProteinAnnotations

GENCODE = "https://ftp.ebi.ac.uk/pub/databases/gencode/Gencode_mouse/release_M24/"
ENSEMBL = "https://ftp.ensembl.org/pub/release-99/mysql/mus_musculus_core_99_38/"
FASTA = "gencode.vM24.pc_translations.fa.gz"
HITS = "protein_feature.txt.gz"
SHA256 = {
    FASTA: "c4ab606fe326a406b37eb0fae6b90000ba7876c9de7518f1dfc31b95ad9a724b",
    "analysis.txt.gz": "060da43ab224f0101d5afd0101534ac71a52ee9a8cd2259469a0e40a906fddcb",
    "translation.txt.gz": "9629d763330696780d69c155b47367fe6eedd4b6ee722a361e6f2f93ef92bad2",
    HITS: "92325c0fde84855a33d284afa3ca617c7cc58f54b36f44a208461feaf3b8f5f0",
}
TRANSCRIPTS = {
    "ENSMUST00000234496.1": "ENSMUSP00000156976.1",
    "ENSMUST00000234857.1": "ENSMUSP00000157259.1",
}
SNAPSHOT = "2026-12-17T17:23:52+00:00"  # Original source acquisition, UTC.


def prepare(cache, output):
    cache.mkdir(parents=True, exist_ok=True)
    for name, digest in SHA256.items():
        path = cache / name
        if not path.exists():
            urlretrieve((GENCODE if name == FASTA else ENSEMBL) + name, path)
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                raise ValueError(f"Checksum mismatch for {path}")

    def rows(name):
        with gzip.open(cache / name, "rt") as stream:
            for line in stream:
                yield line.rstrip("\n").split("\t")

    proteins = ProteinAnnotations()
    hashes = {}
    with pysam.FastxFile(str(cache / FASTA)) as records:
        for record in records:
            pid, tid, *_, name, gene, _length = record.name.split("|")
            if TRANSCRIPTS.get(tid) != pid:
                continue
            p = proteins.add_protein(
                pid,
                record.sequence,
                name=name,
                gene_name=gene,
                taxon_id=10090,
                transcript_ids=[tid],
                transcript_names={tid: name},
                source={
                    "uri": GENCODE + FASTA,
                    "title": "GENCODE mouse translations",
                    "locator": tid,
                    "version": "M24",
                },
            )
            hashes[pid] = p["sequence_sha256"]

    # Join protein_feature.translation_id to exact versioned translations.
    ids = {r[0]: f"{r[6]}.{r[7]}" for r in rows("translation.txt.gz")}
    (analysis,) = (r for r in rows("analysis.txt.gz") if r[2] == "pfam")
    method = f"{analysis[3]} {analysis[4]} via {analysis[6]} {analysis[7]}"
    for r in rows(HITS):
        pid = ids.get(r[1])
        if r[7] != analysis[0] or pid not in hashes:
            continue
        proteins.add_feature(
            pid,
            r[12],
            int(r[2]),
            int(r[3]),
            feature_type="domain",
            sequence_sha256=hashes[pid],
            source={
                "uri": ENSEMBL + HITS,
                "title": "Ensembl mouse Pfam matches",
                "locator": f"protein_feature_id={r[0]}",
                "version": "99",
            },
            evidence={
                "actor": "Allos",
                "reference": pid,
                "taxon_id": 10090,
                "method": method,
                "mapping": "Exact versioned translation. Ensembl seq_start and seq_end are inclusive amino acid positions.",
                "analysis_id": int(r[7]),
                "translation_id": int(r[1]),
                "hit": r[6],
                "evalue": float(r[9]),
                "score": float(r[8]),
            },
        )

    # Keep the original snapshot time and stable IDs across rebuilds.
    payload = json.loads(proteins.dumps())
    if len(hashes) != 2 or len(payload["annotations"]) != 4:
        raise ValueError("Expected two Bin1 proteins and four Pfam hits")
    for p in payload["proteins"]:
        p["created_at"] = SNAPSHOT
    for hit in payload["annotations"]:
        source = hit["source"]
        hit["annotation_id"] = str(
            uuid.uuid5(uuid.NAMESPACE_URL, source["uri"] + "#" + source["locator"])
        )
        hit["history"][0]["time"] = SNAPSHOT
    output.mkdir(parents=True, exist_ok=True)
    ProteinAnnotations.loads(json.dumps(payload)).save(output / "Bin1.protein.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--cache", type=Path)
    args = parser.parse_args()
    with TemporaryDirectory() as tmp:
        prepare(args.cache or Path(tmp), args.output)
