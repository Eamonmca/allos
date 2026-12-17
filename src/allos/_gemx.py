"""Oxford Nanopore GEM-X tutorial panel. Keep raw CC BY-NC data in a user cache."""

import gzip
import hashlib
import os
from pathlib import Path
from shutil import copyfileobj
from tempfile import TemporaryDirectory
from urllib.request import urlopen

import anndata as ad
import pandas as pd
from scipy import sparse

from . import _genes, pp
from ._concat import concat
from .io import from_counts, read_gtf, read_wf_single_cell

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

# Check saved panels against the original barcodes and counts, independent of
# HDF5 layout, matrix storage, and the ordering of either axis.
_PANEL_SHA256 = "520552664bd9c855e2d4e90c13f0d835f15fecdb4e4508d6cf0553cc6a85837e"


def _verify(path: Path, url: str, expected: str, download: bool) -> None:
    def check(file):
        with file.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                raise ValueError(
                    f"SHA-256 mismatch for {path}. Expected the original file from {url}"
                )

    if path.exists():
        check(path)
        return
    if not download:
        raise FileNotFoundError(f"Missing {path}. Use download=True to fetch the GEM-X inputs.")
    # Never leave a partial or unverified download at the cache path.
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as tmp:
        pending = Path(tmp) / path.name
        with urlopen(url, timeout=120) as stream, pending.open("wb") as target:
            copyfileobj(stream, target)
        check(pending)
        pending.replace(path)


def _labels(sample):
    return ("293T", "3prime_v4") if sample.startswith("293t") else ("Jurkat", "5prime_v3")


def _from_cache(cache, transcripts, download):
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
        data = read_wf_single_cell(folder, gene_symbols=symbols)
        panel = data[:, data.var_names.isin(transcripts)].copy()
        panel.obs["cell_line"], panel.obs["chemistry"] = _labels(sample)
        parts[sample] = panel
        del data

    return concat(parts)


def _validate(data, reference):
    if (
        data.shape != (5578, 72)
        or not data.obs_names.is_unique
        or not data.var_names.is_unique
        or set(data.var_names) != set(reference.index)
    ):
        raise ValueError("Expected the complete GEM-X panel of 5,578 cells and 72 transcripts.")
    for key in ("gene_symbol", "gene_id"):
        if key == "gene_id" and key not in data.var:
            continue
        if key not in data.var or not data.var[key].astype(object).equals(
            reference.loc[data.var_names, key].astype(object)
        ):
            raise ValueError(f"Invalid GEM-X {key} assignments.")
    obs = data.obs
    fields = ["barcode", "sample", "cell_line", "chemistry"]
    if (
        not set(fields).issubset(obs)
        or obs[fields].isna().any().any()
        or set(obs["sample"]) != set(RUNS)
        or not obs.index.equals(
            pd.Index(obs["barcode"].astype(str) + "-" + obs["sample"].astype(str))
        )
    ):
        raise ValueError(
            "Expected all four GEM-X samples with original barcodes and sample labels."
        )
    for sample in RUNS:
        line, chemistry = _labels(sample)
        rows = obs.loc[obs["sample"].eq(sample)]
        if not rows.cell_line.eq(line).all() or not rows.chemistry.eq(chemistry).all():
            raise ValueError(f"Incorrect cell line or chemistry for {sample}.")
    flags = data.varm.get("allos_measured")
    if (
        not isinstance(flags, pd.DataFrame)
        or not flags.columns.is_unique
        or set(flags.columns) != set(RUNS)
        or not flags.eq(True).fillna(False).to_numpy().all()
    ):
        raise ValueError("All GEM-X transcripts must be measured in all four libraries.")
    counts = _genes.count_layer(data, "counts")
    cells = data.obs_names.argsort()
    matrix = sparse.csr_matrix(counts)[cells][:, data.var_names.argsort()]
    matrix.eliminate_zeros()
    matrix.sort_indices()
    digest = hashlib.sha256("\n".join(data.obs_names[cells]).encode())
    for arr in (matrix.indptr, matrix.indices, matrix.data):
        digest.update(arr.astype("<i8", copy=False).tobytes())
    if digest.hexdigest() != _PANEL_SHA256:
        raise ValueError("GEM-X barcodes or raw counts differ from the original panel.")
    return counts


def human_gemx(
    path: str | Path | None = None,
    *,
    cache_dir: str | Path | None = None,
    download: bool = False,
    annotate: bool = True,
) -> ad.AnnData:
    """Load 5,578 human cells from four GEM-X libraries in a 24-gene panel.

    Pass an existing GEM-X panel H5AD as path for an offline load. Otherwise
    use the raw files in cache_dir (default $XDG_CACHE_HOME/allos/gemx or
    ~/.cache/allos/gemx). Set download=True once to fetch missing inputs
    (about 94 MB, Oxford Nanopore data under CC BY-NC 4.0). Each raw file
    is verified before use. A corrupt file must be removed before retrying.

    The returned AnnData has independent raw counts in X and layers["counts"],
    stable gene IDs and GENCODE v32 structures for all 72 measured transcripts.
    Set annotate=False to omit structures. The two 293T samples used 3′ chemistry
    and the two Jurkat samples used 5′ chemistry. Use as a software benchmark.
    """
    if not isinstance(download, bool) or not isinstance(annotate, bool):
        raise TypeError("download and annotate must be booleans.")
    if path is not None and (cache_dir is not None or download):
        raise ValueError("Choose either a local H5AD path or cache_dir and download.")
    models = read_gtf(Path(__file__).parent / "resources" / "human" / "gemx.gtf")
    if path is not None:
        data = ad.read_h5ad(Path(path).expanduser())
    else:
        if cache_dir is None:
            base = os.environ.get("XDG_CACHE_HOME") or "~/.cache"
            cache_dir = Path(base) / "allos" / "gemx"
        data = _from_cache(Path(cache_dir).expanduser(), models.transcript_ids, download)
    counts = _validate(data, models._table)
    # Rebuild the tutorial object from counts, even if X was normalised before saving.
    result = from_counts(counts, obs=data.obs, var=data.var)
    result.var["gene_id"] = models._table["gene_id"]
    result.varm["allos_measured"] = data.varm["allos_measured"].astype(bool)
    result.uns["allos"] = {"concat_label": "sample"}
    result.uns["gemx"] = {
        "source": "Oxford Nanopore Technologies, https://epi2me.nanoporetech.com/sc-gemx-2025.02/",
        "license": "CC BY-NC 4.0, https://creativecommons.org/licenses/by-nc/4.0/",
        "annotation": ATTRS,
        "subset": "24 genes, flow cell 1 from each of four libraries, all barcodes",
        "caution": "Cell line and chemistry are confounded. For software checks only.",
    }
    if annotate:
        pp.annotate_transcripts(result, models)
        result.uns["annotation_release"] = "GENCODE 32"
    return result
