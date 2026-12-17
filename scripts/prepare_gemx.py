"""Make a local human GEM-X benchmark with 24 genes and four biological libraries.

Run python scripts/prepare_gemx.py CACHE OUTPUT.h5ad --download to fetch 94 MB.
Omit --download to reuse the verified inputs offline. Requires installed Allos.

Oxford Nanopore Technologies, https://epi2me.nanoporetech.com/sc-gemx-2025.02/
Raw transcript MEX, wf-single-cell v2.4.1. Data licence CC BY-NC 4.0,
https://registry.opendata.aws/ont-open-data/. Keep data outside the package.
Use for software checks only. Chemistry differs systematically between cell lines.
"""

import argparse
import gzip
import hashlib
from pathlib import Path
from urllib.request import urlopen

import allos as al

SOURCE = "https://ont-open-data.s3.amazonaws.com/sc_gemx_2025.02/analysis/basic_outputs"
ATTRS = "https://hgdownload.soe.ucsc.edu/goldenPath/hg38/database/wgEncodeGencodeAttrsV32.txt.gz"
ATTRS_SHA256 = "e0e5dddf2c2958449809cb5a44b1252d5aa7c5b0314a0cdef8af2939bf5d7a7e"
FILES = ("barcodes.tsv.gz", "features.tsv.gz", "matrix.mtx.gz")
# Use flow cell 1 per biological replicate. Flow cell 2 sequences the same library.
# Values are the run prefix and SHA-256 digests in FILES order.
RUNS = {
    "293t_1_1": (
        "PBC16207_20250123",
        "978c561f54b16029100e58efb51ec916fb362abb7123ae468db93df302f0286c",
        "4dbf6a5ac1ae1b78d544d5b9c718a5449653a7bc077b648411cd14663d2dd284",
        "122ef2f20c4c038755faad817b688567fa91c41007bd39086d8a3960f2d958e3",
    ),
    "293t_2_1": (
        "PBC10682_20250123",
        "0ca5e22262deaf6466d670681f9ec022c27d5a6f26e8f35810aed28e2f27fa9f",
        "529ead00a41702cf8b80748b471d7b8153a5d9496954e1938807cd9ac1aa678c",
        "ad75dd8e952f47c41ba72669a55fd7d4fa59ef2b91b8496098628b8191d0cdf5",
    ),
    "jurkat_1_1": (
        "PBC15320_20250123",
        "ebe2d8f4c30111e779cc1c8cf1c36db14b7f45fd984ee44977e86466a6ad6a98",
        "d72d71d7a11b3855b85ae856ab5fdc9fc089271faf98f19e67a8212f38c41fcf",
        "f0b859f30d278437d22c1bf57af305667ffbe6544e47394632841db6f4e23fe3",
    ),
    "jurkat_2_1": (
        "PBC10875_20250123",
        "95360dc9629965bc4a6658327ce1687ef878249c3b9ebbab538391630d5935d9",
        "93dde79e45da55bf6ea936d4b13eae6896caa146834ab5756d4765b840d84997",
        "6b304d56b9a4606020b11a37b9728764a7dede626e3cced503196aac95adaa0e",
    ),
}
# Keep all reported transcripts of these genes. The four measured sets agree.
GENES = (
    "ACTR10 ACTR8 ATF4 ATP5MD ATP5PD ATP6V0C CD68 CDC20 CDC37 CLTA EEF1E1 HNRNPA3 "
    "HSPA4 MAP2K7 MAPK1 NDUFA6 NDUFA9 NDUFB6 NDUFS4 NDUFV3 RPL18A RPL31 RPS19 TUBB4B"
).split()


def _verify(path: Path, url: str, expected: str, download: bool) -> None:
    if path.exists():
        data = path.read_bytes()
    elif download:
        with urlopen(url, timeout=120) as stream:
            data = stream.read()
    else:
        raise FileNotFoundError(f"Missing {path}. Run with --download or fetch {url}")
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"SHA-256 mismatch for {path}. Expected the original file from {url}")
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)


def prepare(cache: Path, output: Path, *, download: bool = False) -> None:
    """Verify inputs, annotate versionless ENST IDs and save the matched count panel."""
    if output.exists():
        raise FileExistsError(output)
    attrs = cache / "wgEncodeGencodeAttrsV32.txt.gz"
    _verify(attrs, ATTRS, ATTRS_SHA256, download)
    with gzip.open(attrs, "rt", encoding="utf-8") as stream:
        # GENCODE v32 via UCSC. Columns 2 and 5 give gene name and transcript ID.
        symbols = {
            row[4].partition(".")[0]: row[1] for row in (line.split("\t") for line in stream)
        }

    parts = {}
    for sample, (prefix, *digests) in RUNS.items():
        line = sample.split("_")[0]
        run = f"{prefix}_{sample}"
        base = f"{SOURCE}/{line}/{sample}/{run}/{run}.transcript_raw_feature_bc_matrix"
        folder = cache / sample
        for name, digest in zip(FILES, digests, strict=True):
            _verify(folder / name, f"{base}/{name}", digest, download)
        data = al.io.read_wf_single_cell(folder, gene_symbols=symbols)
        panel = data[:, data.var["gene_symbol"].isin(GENES)].copy()
        panel.obs["cell_line"] = "293T" if line == "293t" else "Jurkat"
        panel.obs["chemistry"] = "3prime_v4" if line == "293t" else "5prime_v3"
        parts[sample] = panel
        del data

    result = al.concat(parts)
    if (
        result.shape != (5578, 72)
        or not result.varm["allos_measured"].to_numpy().all()
        or result.layers["counts"].sum() != 816904
    ):
        raise ValueError("Unexpected panel size, coverage or count total")
    result.uns["gemx"] = {
        "source": "Oxford Nanopore Technologies, https://epi2me.nanoporetech.com/sc-gemx-2025.02/",
        "license": "CC BY-NC 4.0, https://creativecommons.org/licenses/by-nc/4.0/",
        "annotation": ATTRS,
        "subset": "24 genes, flow cell 1 from each of four libraries, all barcodes",
        "caution": "Cell line and chemistry are confounded. For software checks only.",
    }
    result.write_h5ad(output, compression="gzip")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--download", action="store_true", help="Fetch missing inputs")
    args = parser.parse_args()
    prepare(args.cache, args.output, download=args.download)
