"""Load small mouse examples bundled with Allos. All loaders work offline."""

from pathlib import Path

import anndata as ad
import pandas as pd

__all__ = ["mouse_bam", "mouse_gtf", "mouse_spatial"]

# Stable filesystem paths let alignment readers discover the adjacent BAM index.
_MOUSE = Path(__file__).parent / "resources" / "mouse"


def mouse_spatial() -> ad.AnnData:
    """Load spatial mouse brain transcript counts.

    Returns
    -------
    anndata.AnnData
        A fresh object with 120 spots and 19 transcripts. The sparse matrix
        ``.X`` contains raw counts, ``.obsm["spatial"]`` holds spot coordinates,
        and ``.var_names`` contains versioned transcript IDs. In this example,
        ``.var["geneId"]`` contains gene symbols.
    """
    return ad.read_h5ad(_MOUSE / "spatial.h5ad")


def mouse_gtf() -> Path:
    """Locate the small mouse annotation.

    Returns
    -------
    pathlib.Path
        A GTF covering the four genes in the spatial example plus Myl6 and
        Pkm. It is a six-gene subset of the reference annotation.
    """
    return _MOUSE / "models.gtf"


def mouse_bam() -> tuple[Path, pd.DataFrame]:
    """Locate the indexed Myl6 alignments and load their cell labels.

    Returns
    -------
    path : pathlib.Path
        The BAM with an adjacent BAI index. The 62 reads retain their aligned
        coordinates and CIGAR strings. Sequences and qualities were removed.
    cells : pandas.DataFrame
        Fresh labels for 47 cells, indexed by the BAM's CB tag. The original
        barcode, sample and cell type are available as columns.
    """
    cells = pd.read_csv(_MOUSE / "cells.tsv", sep="\t").set_index("barcode", drop=False)
    return _MOUSE / "reads.bam", cells
