"""Load small mouse examples bundled with Allos. All loaders work offline."""

from pathlib import Path

import anndata as ad
import pandas as pd
from scipy.sparse import csr_matrix

__all__ = ["mouse_bam", "mouse_gtf", "mouse_spatial"]

# Stable filesystem paths let alignment readers discover the adjacent BAM index.
_MOUSE = Path(__file__).parent / "resources" / "mouse"


def mouse_spatial(*, full_section: bool = False) -> ad.AnnData:
    """Load raw transcript counts from the CBS1 mouse brain section (GSE153859).

    Parameters
    ----------
    full_section
        Keep all 2,560 tissue spots and the 50 assigned transcripts for seven
        genes. The default example has 120 spots, 19 transcripts and region
        labels. Only the default example has region labels.

    Returns
    -------
    anndata.AnnData
        Sparse counts in ``.X``, full-resolution (x, y) pixel coordinates in
        ``.obsm["spatial"]``, versioned transcript IDs in ``.var_names`` and
        gene symbols in ``.var["geneId"]``. In the full section, counts without
        an isoform assignment are stored by gene in ``.obsm["unassigned"]``.
    """
    if not full_section:
        return ad.read_h5ad(_MOUSE / "spatial.h5ad")

    folder = _MOUSE / "cbs1"
    table = pd.read_csv(folder / "CBS1_isomatrix.txt.gz", sep="\t")
    features = table.iloc[:, :3]
    counts = table.iloc[:, 3:].T.rename_axis("barcode")
    assigned = features["transcriptId"] != "undef"
    var = features.loc[assigned].set_index("transcriptId", drop=False).rename_axis(None)

    # The matched Visium positions use a library suffix absent from the SiT matrix.
    positions = pd.read_csv(
        folder / "tissue_positions_list.csv.gz",
        names=["barcode", "in_tissue", "array_row", "array_col", "y", "x"],
    )
    positions["barcode"] = positions["barcode"].str.removesuffix("-1")
    if not positions["barcode"].is_unique:
        raise ValueError("Duplicate CBS1 position barcodes")
    spots = positions.set_index("barcode").loc[counts.index]
    unassigned = counts.loc[:, ~assigned].copy()
    unassigned.columns = features.loc[~assigned, "geneId"].to_list()
    return ad.AnnData(
        X=csr_matrix(counts.loc[:, assigned].to_numpy()),
        obs=spots[["array_row", "array_col"]].copy(),
        var=var,
        obsm={"spatial": spots[["x", "y"]].to_numpy(), "unassigned": unassigned},
        uns={
            "section": "CBS1",
            "counts_accession": "GSM4656183",
            "positions_accession": "GSM4656180",
        },
    )


def mouse_gtf() -> Path:
    """Locate the small mouse annotation.

    Returns
    -------
    pathlib.Path
        A six-gene GTF covering every transcript in the default spatial
        example plus selected Myl6 and Pkm models. Coverage of the full
        section is partial.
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
