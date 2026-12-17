"""Rebuild visual cortex demo counts from Joglekar et al., NeMO dat-jz78f87 (CC BY 4.0).

Run python scripts/prepare_cortex.py NEW_OUTPUT_DIRECTORY to read eight 32 MiB
ranges from the public ONT AllInfo archives. For offline use pass --archives
DIRECTORY containing the .tar files or their first 32 MiB under the same names.
These are derived counts of matching splice chains in a small panel.
"""

import argparse
import gzip
import hashlib
import io
import re
import tarfile
from collections import Counter, defaultdict
from pathlib import Path
from urllib.request import Request, urlopen

BASE = (
    "https://data.nemoarchive.org/biccn/grant/rf1_tilgner/tilgner/"
    "transcriptome/scell/oxford_nanopore/mouse/processed/other/"
)
GTF = Path(__file__).resolve().parents[1] / "src/allos/resources/mouse/models.gtf"
SIZE = 32 * 1024**2
N_RECORDS = 220_000
# SHA-256 of bytes 0 through 33554431 of each archive.
SHA256 = {
    "P14_SC_M5_VIS": "9130e9911caaf169e17aa88c91bb69ccfb713bfe6255905418bc5b3661e300f8",
    "P14_SC_M6_VIS": "5f9edee9ea34105c99e846e3df510cc2f4a6dd1f392a627d7b227977185b5a6e",
    "P21_SC_M1_VIS": "3cbaaa5eebe5be197ab0c9df59227a5dcf9fb132fb7c861eeff201723d3bc64c",
    "P21_SC_M5_VIS": "61ba4268b3bb08b59da4a915d5f24928399b9d0fb8911fa2262911ead7f9d775",
    "P28_SC_M1_VIS": "d38b0e56225972113c1340a06de1286b221038fcc4d8b89a5db2e259c2ff8c24",
    "P28_SC_M2_VIS": "a1afca554a26f2a2bdfca30b82d95ec16277d04aa69d67348b71bd1dd82e26d6",
    "P56_SC_M8_VIS": "2c6e466882d05927e06e149d2ac7a26e19bbb1d410b6fa3cf1a41c13d9eb74e9",
    "P56_SC_M9_VIS": "7d0d35122fcb3f36eac4f547881beee7696eb66213e22110b1fb03d7a9c7817c",
}


def read_prefix(sample, archives):
    archive = f"{sample}_AllInfo.tsv.tar"
    if archives:
        with (archives / archive).open("rb") as stream:
            data = stream.read(SIZE)
    else:
        request = Request(BASE + archive, headers={"Range": f"bytes=0-{SIZE - 1}"})
        with urlopen(request, timeout=120) as stream:
            data = stream.read(SIZE)
    if hashlib.sha256(data).hexdigest() != SHA256[sample]:
        raise ValueError(f"Unexpected archive prefix for {sample}")
    # Only the start of the first gzip member is needed. Never extract files.
    member = tarfile.TarInfo.frombuf(data[:512], "utf-8", "strict")
    if member.name != f"{sample}_AllInfo/{sample}_AllInfo.tsv.gz" or not member.isfile():
        raise ValueError(f"Unexpected archive layout for {sample}")
    buffer = io.BytesIO(data)
    buffer.seek(512)
    with gzip.GzipFile(fileobj=buffer) as stream:
        for _ in range(N_RECORDS):
            row = stream.readline().rstrip(b"\n").split(b"\t")
            if len(row) != 9:
                raise ValueError(f"Unexpected AllInfo record in {sample}")
            yield row


def models(gtf):
    """Match complete genomic-order intron chains, with one-based inclusive bounds."""
    exons = defaultdict(list)
    for line in gtf.read_text().splitlines():
        if line.startswith("#"):
            continue
        chrom, _, feature, start, end, _, strand, _, attrs = line.split("\t")
        if feature == "exon":
            a = dict(re.findall(r'(\w+) "([^"]+)"', attrs))
            key = a["transcript_id"], a["gene_id"], a["gene_name"], chrom, strand
            exons[key].append((int(start), int(end)))

    panel = {}
    for (tx, gene, symbol, chrom, strand), spans in exons.items():
        spans.sort()
        chain = "".join(
            f";%;chr{chrom}_{left[1] + 1}_{right[0] - 1}_{strand}"
            for left, right in zip(spans[:-1], spans[1:], strict=True)
        )
        key = gene.encode(), chain.encode()
        if not chain or key in panel:
            raise ValueError(f"Absent or ambiguous intron chain for {tx}")
        panel[key] = tx, gene, symbol
    return panel


def sample_counts(sample, panel, archives):
    age, _, mouse, _ = sample.split("_")
    genes = {gene for gene, _ in panel}
    labels = {}
    chains = defaultdict(set)
    for _, gene, annotation, barcode, umi, chain, _, _, _ in read_prefix(sample, archives):
        gene = gene.partition(b".")[0]
        if gene not in genes:
            continue
        if not re.fullmatch(b"[ACGT]{16}", barcode) or not re.fullmatch(b"[ACGT]{12}", umi):
            continue
        if labels.setdefault(barcode, annotation) != annotation:
            raise ValueError(f"Conflicting cell annotations in {sample}")
        chains[barcode, gene, umi].add(chain)

    counts = defaultdict(Counter)
    for (barcode, gene, _), seen in chains.items():
        if len(seen) == 1 and (model := panel.get((gene, next(iter(seen))))):
            counts[barcode][model[0]] += 1
    for barcode in sorted(counts):
        record = labels[barcode].decode().split("::")
        if record[:3] != [age, mouse, "VisCortex"] or len(record) != 6:
            raise ValueError(f"Unexpected cell annotation in {sample}")
        yield [sample, age, *record[3:]], counts[barcode]


def prepare(output, gtf, archives):
    panel = models(gtf)
    variables = list(panel.values())
    rows = []
    for sample in SHA256:
        for labels, counts in sample_counts(sample, panel, archives):
            cell = f"cell{len(rows):04d}"
            rows.append([cell, *labels, *[str(counts[tx]) for tx, _, _ in variables]])
    if len(variables) != 23 or len(rows) != 1838:
        raise ValueError("Unexpected cortex panel size")
    output.mkdir(parents=True, exist_ok=False)
    with (output / "transcripts.tsv").open("x", newline="") as stream:
        stream.write("transcript_id\tgene_id\tgene_symbol\n")
        for variable in variables:
            stream.write("\t".join(variable) + "\n")
    header = ["cell", "sample", "age", "cell_class", "cell_subclass", "cell_type"]
    header += [tx for tx, _, _ in variables]
    with (
        (output / "counts.tsv.gz").open("xb") as raw,
        gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0) as stream,
    ):
        for row in [header, *rows]:
            stream.write(("\t".join(row) + "\n").encode())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--archives", type=Path)
    parser.add_argument("--gtf", type=Path, default=GTF)
    args = parser.parse_args()
    prepare(args.output, args.gtf, args.archives)
