"""Count panels for tutorials. Only human_gemx(download=True) can fetch data."""

from pathlib import Path
from warnings import catch_warnings, filterwarnings

import anndata as ad
import pandas as pd

from ._gemx import human_gemx as human_gemx
from .io import from_anndata, from_counts, read_sicelore

__all__ = [
    "human_gemx",
    "mouse_bam",
    "mouse_brain",
    "mouse_cortex",
    "mouse_e18",
    "mouse_gtf",
    "mouse_spatial",
]

# Stable filesystem paths let alignment readers discover the adjacent BAM index.
_MOUSE = Path(__file__).parent / "resources" / "mouse"


def _with_models(data, panel, annotate):
    """Keep the original counts and require exact annotation for a tutorial panel."""
    if not isinstance(annotate, bool):
        raise TypeError("annotate must be a boolean.")
    if annotate:
        from .io import read_gtf
        from .pp import annotate_transcripts

        models = read_gtf(mouse_gtf(panel=panel))
        missing = data.var_names.difference(models.transcript_ids)
        if len(missing):
            raise ValueError(f"Missing bundled transcript structures: {missing.tolist()}")
        annotate_transcripts(data, models)
        if "gene_id" not in data.var:
            data.var["gene_id"] = models._table.loc[data.var_names, "gene_id"]
        data.uns["annotation_release"] = "GENCODE M18" if panel == "e18" else "GENCODE M24"
    return data


def mouse_e18(sample: str = "s190", *, annotate: bool = False) -> ad.AnnData:
    """Load seven genes of raw E18 mouse brain transcript counts.

    Set annotate=True to attach all measured GENCODE M18 transcript models.
    Choose ``"s190"`` (190 cells, 27 transcripts) or ``"s951"`` (951 cells,
    34 transcripts). Each panel keeps all barcodes from its SiCeLoRe table,
    including those with no assigned counts for these seven genes. Panel
    counts describe only the selected genes.

    Choose ``"umap"`` for the 1,121 matched cells across both libraries.
    The ordered cell types are in ``.obs["cell_type"]``.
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
        data.obs["cell_type"] = pd.Categorical(
            xy.pop("cell_type"),
            categories=[
                "Cycling RG",
                "Radial glia",
                "Interm. prog.",
                "Imm. glut.",
                "Mat. glut.",
                "Imm. GABA",
                "Mat. GABA",
                "Cajal–Retzius",
            ],
            ordered=True,
        )
        data.obsm["X_umap"] = xy.to_numpy(dtype="float32")
        data.uns["counts_accessions"] = accessions
        return _with_models(data, "e18", annotate)
    data = read_sicelore(_MOUSE / "e18" / f"{sample}.tsv")
    data.uns["counts_accession"] = accessions[sample]
    return _with_models(data, "e18", annotate)


def mouse_cortex(*, annotate: bool = False) -> ad.AnnData:
    """Load a six-gene visual cortex panel from eight mice (Joglekar et al., 2024).

    The 1,838 panel-positive cells have sample, age, cell_class, cell_subclass
    and cell_type labels. Pair Neuron and Glia by sample within each mouse.
    Ages P14, P21, P28 and P56 each have two distinct mice.

    Allos deduplicated UMIs with a unique matching intron chain among the
    23 bundled models using a prefix of each NeMO dat-jz78f87 archive.
    Transcript ends remain unresolved. Use this subset for demonstrations
    of usage and paired analysis. The sampling precludes estimating cell
    composition or library-wide QC. Cell names are local aliases.
    Set annotate=True to attach the 23 measured GENCODE M24 models.
    """
    return _with_models(_brain_panel(include_regions=False), "extended", annotate)


def mouse_brain(*, annotate: bool = False) -> ad.AnnData:
    """Load 22 libraries from 12 mice across five regions (Joglekar et al., 2024).

    Extends mouse_cortex with hippocampus, cerebellum, thalamus and striatum.
    Each sample represents one region in one mouse. Use mouse_id to match
    regions within a mouse. The age forms part of the mouse identifier.
    Only cortex and hippocampus span all four ages. At P56 only hippocampus,
    cerebellum and striatum share mice. No mouse spans multiple ages.

    The same six-gene intron-chain matching rules as mouse_cortex apply.
    Only cells with a matching UMI in the sampled records are represented.
    Use for demonstrating analysis of count data and incomplete designs.
    Set annotate=True to attach the 23 measured GENCODE M24 models.
    """
    return _with_models(_brain_panel(include_regions=True), "extended", annotate)


def _brain_panel(*, include_regions: bool) -> ad.AnnData:
    folder = _MOUSE / "cortex"
    table = pd.read_table(folder / "counts.tsv.gz", index_col="cell")
    if include_regions:
        regions = pd.read_table(folder / "regions.tsv.gz", index_col="cell")
        table = pd.concat([table, regions], verify_integrity=True)
        fields = table["sample"].str.split("_", expand=True)
        table["mouse_id"] = table["age"] + "_" + fields[2]
        table["region"] = fields[3].map(
            {
                "VIS": "Visual cortex",
                "HIPP": "Hippocampus",
                "TH": "Thalamus",
                "CEREB": "Cerebellum",
                "STRI": "Striatum",
            }
        )
    var = pd.read_table(folder / "transcripts.tsv", index_col="transcript_id")
    data = from_counts(table[var.index], obs=table.drop(columns=var.index), var=var)
    data.uns.update(counts_accession="dat-jz78f87", assignment="panel intron-chain UMI")
    return data


def mouse_spatial(
    *,
    section: str | None = None,
    full_section: bool = False,
    panel: str = "demo",
    annotate: bool = False,
) -> ad.AnnData:
    """Load raw spatial transcript counts for mouse brain (GSE153859).

    Parameters
    ----------
    section
        Select all tissue spots from a coronal section
        ("CBS1", 2,560 spots or "CBS2", 2,500 spots) or the olfactory
        bulb ("MOB", 918 spots). The default example has 120 spots from
        CBS1, 19 transcripts and region labels. The small example uses the original labels.
    full_section
        With no section supplied, True selects the full CBS1 section.
    panel
        "demo" keeps the existing crop or a seven-gene section. "publication"
        loads the full section (default CBS1) with original anatomical labels
        and all 253 genes selected from Lebrigand et al. Table S5. MOB has
        only unassigned counts for Sept5. The boolean sit_CBS1, sit_CBS2 and
        sit_MOB columns in var mark published gene lists, and sit_ISS marks
        genes targeted for in situ sequencing in Table S3.
    annotate
        Attach all measured GENCODE M24 transcript models to the returned AnnData.

    Returns
    -------
    anndata.AnnData
        Sparse counts in ``.layers["counts"]``, an independent copy in ``.X``,
        full-resolution (x, y) pixel coordinates in
        ``.obsm["spatial"]``, versioned transcript IDs in ``.var_names`` and
        gene symbols in ``.var["gene_symbol"]``. In the full section, counts without
        an isoform assignment are stored by gene in ``.obsm["unassigned"]``.
    """
    if panel not in ("demo", "publication"):
        raise ValueError("Choose panel='demo' or 'publication'.")
    if section is None and not full_section and panel == "demo":
        data = ad.read_h5ad(_MOUSE / "spatial.h5ad")
        # The original file repeats its transcript index as a column.
        del data.var["transcriptId"]
        result = from_anndata(data, gene_symbols="geneId")
        if annotate:
            result.uns.update(
                section="CBS1", counts_accession="GSM4656183", positions_accession="GSM4656180"
            )
        return _with_models(result, "extended", annotate)

    accessions = {
        "CBS1": ("GSM4656183", "GSM4656180"),
        "CBS2": ("GSM4656182", "GSM4656179"),
        "MOB": ("GSM4656184", "GSM4656181"),
    }
    if section is None:
        section = "CBS1"
    if not isinstance(section, str) or section not in accessions:
        raise ValueError("Choose section='CBS1', 'CBS2' or 'MOB'.")
    counts, coordinates = accessions[section]
    folder = _MOUSE / section.lower()
    sit = _MOUSE / "sit"
    path = (
        sit / f"{section}.txt.gz"
        if panel == "publication"
        else folder / f"{section}_isomatrix.txt.gz"
    )
    data = read_sicelore(path)
    # The matched Visium positions use a library suffix absent from the SiT matrix.
    positions = pd.read_csv(
        folder / "tissue_positions_list.csv.gz",
        names=["barcode", "in_tissue", "array_row", "array_col", "y", "x"],
    )
    positions["barcode"] = positions["barcode"].str.removesuffix("-1")
    if not positions["barcode"].is_unique:
        raise ValueError(f"Duplicate {section} position barcodes")
    spots = positions.set_index("barcode").loc[data.obs_names]
    data.obs = spots[["array_row", "array_col"]].rename_axis("barcode")
    data.obsm["spatial"] = spots[["x", "y"]].to_numpy()
    # Keep the small demo's labelled table for backwards compatibility.
    data.obsm["unassigned"] = pd.DataFrame(
        data.obsm["unassigned"].toarray(),
        index=data.obs_names,
        columns=data.uns.pop("unassigned_genes"),
    )
    if panel == "publication":
        labels = pd.read_table(sit / "regions.tsv.gz", index_col=["section", "barcode"]).loc[
            section
        ]
        data.obs["region"] = labels.loc[data.obs_names, "region"].astype("category")
        membership = pd.read_table(sit / "publication.tsv", index_col="gene_symbol")
        for column in membership:
            data.var[f"sit_{column}"] = data.var["gene_symbol"].map(membership[column]).astype(bool)
        data.uns["panel"] = panel
    data.uns.update(section=section, counts_accession=counts, positions_accession=coordinates)
    return _with_models(data, "publication" if panel == "publication" else "extended", annotate)


def mouse_gtf(*, panel: str = "demo") -> Path:
    """Locate the small mouse annotation.

    Returns
    -------
    pathlib.Path
        A six-gene GTF covering every transcript in the default spatial
        example plus selected Myl6 and Pkm models. Coverage of the full
        section is partial. Use panel="extended" for the seven-gene M24
        reference or "e18" for the M18 E18 reference. With panel="publication",
        return all 1,230
        versioned GENCODE M24 models in the three publication sections.
    """
    if panel == "extended":
        return _MOUSE / "supplement.gtf"
    if panel == "e18":
        return _MOUSE / "e18" / "models.gtf"
    if panel == "publication":
        return _MOUSE / "sit" / "models.gtf.gz"
    if panel != "demo":
        raise ValueError("Choose panel='demo', 'e18', 'extended' or 'publication'.")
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
