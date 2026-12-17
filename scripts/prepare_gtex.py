"""Rebuild two GTEx v9 long-read bulk examples from public files (about 80 MB).

Run python scripts/prepare_gtex.py /path/to/cache. Existing source files are
checked and reused. Glinos et al. (2022), doi:10.1038/s41586-022-05035-y.
"""

import argparse
import gzip
import hashlib
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen

import pandas as pd

import allos as al

GTEX = "https://storage.googleapis.com/adult-gtex/"
SOURCES = {
    "counts": (
        GTEX + "long-read-data/v9/long-read-RNA-seq/quantification_gencode.counts.txt.gz",
        "2a295abe3e1e6b2016ea18ffc4a1a8fb65f3ab42b645af9de3a567a60f25790b",
    ),
    "samples": (
        GTEX
        + "annotations/v10/metadata-files/GTEx_Analysis_v10_Annotations_SampleAttributesDS.txt",
        "98c246b3855edf62cb050982a7ca50f3069d010624baea47ef84a9465900ca4b",
    ),
    "gtf": (
        "https://ftp.ebi.ac.uk/pub/databases/gencode/Gencode_human/release_26/gencode.v26.annotation.gtf.gz",
        "e84157bb3ddfe6b1dd0b8816ec71b553074ed162ab0940ac48b80375f6cb18bd",
    ),
}
TISSUES = {
    "Brain - Cerebellar Hemisphere": "Cerebellum",
    "Brain - Frontal Cortex (BA9)": "Frontal cortex",
    "Brain - Putamen (basal ganglia)": "Putamen",
    "Heart - Atrial Appendage": "Atrial appendage",
    "Heart - Left Ventricle": "Left ventricle",
    "Muscle - Skeletal": "Skeletal muscle",
    "Lung": "Lung",
    "Liver": "Liver",
}


def source(cache, key):
    url, digest = SOURCES[key]
    path = cache / url.rsplit("/", 1)[1]
    with TemporaryDirectory(dir=cache) as tmp:
        source_file = path if path.is_file() else Path(tmp) / path.name
        if source_file != path:
            with urlopen(url, timeout=180) as src, source_file.open("wb") as out:
                shutil.copyfileobj(src, out)
        with source_file.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != digest:
                raise ValueError(f"Unexpected SHA-256 for {path.name}. Check the source version.")
        if source_file != path:
            source_file.replace(path)
    return path


def prepare(cache):
    cache.mkdir(parents=True, exist_ok=True)
    target = cache / "gtex.h5ad"
    if target.exists():
        raise FileExistsError(target)
    raw = pd.read_table(source(cache, "counts"), index_col="transcript")
    meta = pd.read_table(
        source(cache, "samples"),
        usecols=["SAMPID", "SMTSD", "SMGEBTCHT"],
        index_col="SAMPID",
    )
    # Keep one unsuffixed ONT cDNA library per donor and tissue.
    ids = raw.columns[raw.columns.str.fullmatch("GTEX-[^_]+")]
    meta = meta.loc[ids]
    meta = meta[meta.SMTSD.isin(TISSUES) & meta.SMGEBTCHT.eq("ONT cDNA")]
    tissue = pd.Categorical(meta.SMTSD.map(TISSUES), categories=TISSUES.values(), ordered=True)
    donors = meta.index.str.split("-").str[:2].str.join("-")
    if (
        len(meta) != 49
        or donors.nunique() != 43
        or pd.MultiIndex.from_arrays([donors, tissue]).has_duplicates
    ):
        raise ValueError("Unexpected GTEx sample composition.")
    # Keep all quantified models for both genes, including those with no assigned reads.
    with TemporaryDirectory(dir=cache) as tmp:
        path = Path(tmp) / "panel.gtf"
        with gzip.open(source(cache, "gtf"), "rb") as lines, path.open("wb") as out:
            for line in lines:
                if b'gene_name "CLTB";' in line or b'gene_name "TPM2";' in line:
                    out.write(line)
        reference = al.io.read_gtf(path)
    genes = {
        tid: gene
        for gene in ["CLTB", "TPM2"]
        for tid in reference.get_transcripts_by_gene_name(gene)
        if tid in raw.index
    }
    counts = raw.loc[list(genes), meta.index].T
    counts.index = [f"sample-{i:02}" for i in range(len(meta))]
    var = pd.DataFrame({"gene_symbol": pd.Series(genes)})
    bulk = al.io.from_counts(
        counts, obs=pd.DataFrame({"tissue": tissue}, index=counts.index), var=var
    )
    al.pp.annotate_transcripts(bulk, reference)
    bulk.write_h5ad(target, compression="gzip")
    print(f"{target}: {bulk.n_obs} samples and {bulk.n_vars} transcripts")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    prepare(parser.parse_args().cache)
