"""Load small mouse examples bundled with Allos. All loaders work offline."""

from pathlib import Path
from warnings import catch_warnings, filterwarnings

import anndata as ad
import pandas as pd

from .io import from_anndata, read_sicelore

__all__ = ["mouse_bam", "mouse_e18", "mouse_gtf", "mouse_spatial"]

# Stable filesystem paths let alignment readers discover the adjacent BAM index.
_MOUSE = Path(__file__).parent / "resources" / "mouse"


def mouse_e18(sample: str = "s190") -> ad.AnnData:
    """Load seven genes of raw E18 mouse brain transcript counts.

    Choose ``"s190"`` (190 cells, 27 transcripts) or ``"s951"`` (951 cells,
    34 transcripts). Each panel keeps all barcodes from its SiCeLoRe table,
    including those with no assigned counts for these seven genes. Panel
    counts describe only the selected genes.

    Choose ``"umap"`` for the 1,121 matched cells across both libraries.
    Coordinates in ``.obsm["X_umap"]`` come from the full gene count matrix.
    Observation names have a sample suffix in this combined panel. Check
    ``.varm["allos_measured"]`` for transcript membership in each input.

    The original barcodes are in ``.obs["barcode"]``. Some recur across
    samples. Versioned transcript IDs are in ``.var_names`` and
    sparse counts are in ``.layers["counts"]`` with a separate copy in ``.X``.
    """
    accessions = {"s190": "GSM3748087", "s951": "GSM3748089"}
    if not isinstance(sample, str) or sample not in (*accessions, "umap"):
        raise ValueError("Choose sample='s190', 's951' or 'umap'.")
    if sample == "umap":
        from ._concat import concat

        xy = pd.read_table(_MOUSE / "e18" / "umap.tsv", index_col="cell")
        panels = {key: mouse_e18(key) for key in accessions}
        with catch_warnings():
            # Seven known IDs are specific to s951. Keep the union and its flags.
            filterwarnings("ignore", r"Transcript panels differ\. Absent transcripts", UserWarning)
            data = concat(panels)
        data = data[xy.index].copy()
        data.obsm["X_umap"] = xy.to_numpy(dtype="float32")
        return data
    data = read_sicelore(_MOUSE / "e18" / f"{sample}.tsv")
    data.uns["counts_accession"] = accessions[sample]
    return data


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
        Sparse counts in ``.layers["counts"]``, an independent copy in ``.X``,
        full-resolution (x, y) pixel coordinates in
        ``.obsm["spatial"]``, versioned transcript IDs in ``.var_names`` and
        gene symbols in ``.var["gene_symbol"]``. In the full section, counts without
        an isoform assignment are stored by gene in ``.obsm["unassigned"]``.
    """
    if not full_section:
        data = ad.read_h5ad(_MOUSE / "spatial.h5ad")
        # The original file repeats its transcript index as a column.
        del data.var["transcriptId"]
        return from_anndata(data, gene_symbols="geneId")

    folder = _MOUSE / "cbs1"
    data = read_sicelore(folder / "CBS1_isomatrix.txt.gz")
    # The matched Visium positions use a library suffix absent from the SiT matrix.
    positions = pd.read_csv(
        folder / "tissue_positions_list.csv.gz",
        names=["barcode", "in_tissue", "array_row", "array_col", "y", "x"],
    )
    positions["barcode"] = positions["barcode"].str.removesuffix("-1")
    if not positions["barcode"].is_unique:
        raise ValueError("Duplicate CBS1 position barcodes")
    spots = positions.set_index("barcode").loc[data.obs_names]
    data.obs = spots[["array_row", "array_col"]].rename_axis("barcode")
    data.obsm["spatial"] = spots[["x", "y"]].to_numpy()
    # Keep the small demo's labelled table for backwards compatibility.
    data.obsm["unassigned"] = pd.DataFrame(
        data.obsm["unassigned"].toarray(),
        index=data.obs_names,
        columns=data.uns.pop("unassigned_genes"),
    )
    data.uns.update(section="CBS1", counts_accession="GSM4656183", positions_accession="GSM4656180")
    return data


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
        Labels for 47 cells, indexed by the BAM's CB tag. The barcode
        column holds aliases such as ``cell000``, specific to this BAM.
        They cannot be joined to the original barcodes in mouse_e18.
    """
    cells = pd.read_csv(_MOUSE / "cells.tsv", sep="\t").set_index("barcode", drop=False)
    return _MOUSE / "reads.bam", cells
