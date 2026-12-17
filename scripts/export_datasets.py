"""Write a portable, validated dataset collection to a new directory.

Use --gemx PATH for the original human panel or --download for an explicit
first download. Without either flag all bundled panels are exported offline.
"""

import argparse
import csv
import hashlib
import shutil
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd

import allos as al


def panels(gemx, download, cache):
    for sample in ["s190", "s951", "umap"]:
        yield f"e18_{sample}", al.datasets.mouse_e18(sample, annotate=True)
    yield "cortex", al.datasets.mouse_cortex(annotate=True)
    yield "brain", al.datasets.mouse_brain(annotate=True)
    yield "spatial_crop", al.datasets.mouse_spatial(annotate=True)
    for section in ["CBS1", "CBS2", "MOB"]:
        for panel in ["demo", "publication"]:
            yield (
                f"{section}_{panel}",
                al.datasets.mouse_spatial(section=section, panel=panel, annotate=True),
            )
    if gemx or download:
        yield "gemx", al.datasets.human_gemx(gemx, cache_dir=cache, download=download)


def verify(data, path):
    """Check analysis inputs after a real disk round trip, including unassigned counts."""
    data.write_h5ad(path, compression="gzip")
    saved = ad.read_h5ad(path)
    if not saved.obs_names.equals(data.obs_names) or not saved.var_names.equals(data.var_names):
        raise ValueError(f"Changed identifiers in {path.name}")
    for matrix in (saved.X, saved.layers["counts"]):
        if (matrix != data.layers["counts"]).nnz:
            raise ValueError(f"Changed counts in {path.name}")
    for axis in ("obs", "var"):
        pd.testing.assert_frame_equal(getattr(saved, axis), getattr(data, axis))
    for before, after in ((data.obsm, saved.obsm), (data.varm, saved.varm)):
        if set(before) != set(after):
            raise ValueError(f"Changed annotations in {path.name}")
        for key in before:
            if isinstance(before[key], pd.DataFrame):
                pd.testing.assert_frame_equal(before[key], after[key])
            elif hasattr(before[key], "toarray"):
                if (before[key] != after[key]).nnz:
                    raise ValueError(f"Changed {key} in {path.name}")
            else:
                np.testing.assert_array_equal(before[key], after[key])
    if len(al.get.transcripts(saved)) != saved.n_vars:
        raise ValueError(f"Incomplete models in {path.name}")


def export(folder, *, gemx=None, download=False, cache=None):
    folder.mkdir(parents=True, exist_ok=False)
    rows = []
    for name, data in panels(gemx, download, cache):
        file = folder / f"{name}.h5ad"
        verify(data, file)
        source = data.uns.get("counts_accession") or ", ".join(
            data.uns.get("counts_accessions", {}).values()
        )
        rows.append(
            dict(
                file=file.name,
                observations=data.n_obs,
                transcripts=data.n_vars,
                genes=data.var.gene_symbol.nunique(),
                assigned_counts=int(data.layers["counts"].sum()),
                reference=data.uns["annotation_release"],
                source=source or data.uns["gemx"]["source"],
                gtf_sha256=data.uns["allos"]["gtf_sha256"],
            )
        )
    with (folder / "datasets.csv").open("w", newline="", encoding="utf-8") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    bam, labels = al.datasets.mouse_bam()
    for path in [bam, Path(str(bam) + ".bai")]:
        shutil.copyfile(path, folder / path.name)
    labels.to_csv(folder / "cells.tsv", index=False, sep="\t")
    shutil.copyfile(al.datasets.mouse_gtf(), folder / "models.gtf")
    with (folder / "SHA256SUMS").open("x") as out:
        for path in sorted(folder.iterdir()):
            if path.name != "SHA256SUMS":
                with path.open("rb") as stream:
                    print(
                        hashlib.file_digest(stream, "sha256").hexdigest(), " " + path.name, file=out
                    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--gemx", type=Path)
    group.add_argument("--download", action="store_true")
    parser.add_argument("--cache", type=Path)
    args = parser.parse_args()
    if args.cache and not args.download:
        parser.error("--cache requires --download")
    export(**vars(args))
