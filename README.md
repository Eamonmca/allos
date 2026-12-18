<p align="center">
  <img src="docs/images/allos.svg" width="346" alt="Allos">
</p>

<p align="center">
  <strong>Isoform analysis for single-cell and spatial transcriptomics</strong>
</p>

<p align="center">
  <a href="#get-started">Install</a> ·
  <a href="docs/dashboard.md">Dashboard</a> ·
  <a href="#analysis-workflow">Workflow</a> ·
  <a href="docs/gallery.md">Plot gallery</a> ·
  <a href="docs/guide.md#tutorials">Notebooks</a> ·
  <a href="docs/guide.md">Guide</a> ·
  <a href="https://www.biorxiv.org/content/10.64898/2026.03.24.713944v1">Preprint</a>
</p>

**Allos** is a Python package for analysing long-read transcript counts in [AnnData](https://anndata.readthedocs.io/). Compare isoforms across cells and tissues, test for switches across biological replicates and inspect the reads and protein sequences behind a result.

![Two Pkm transcript structures and their usage across eight cell types in the embryonic mouse brain.](docs/images/pkm.png)

In one E18 mouse brain library, the upper *Pkm* transcript accounts for **98%** of assigned *Pkm* counts in radial glia and **14%** in mature glutamatergic neurons. The two transcripts use mutually exclusive exons. [Compare their proteins](#7-connect-exons-to-proteins).

## Get started

### Explore in your browser

Open the [local dashboard](docs/dashboard.md) with five bundled mouse datasets or your own transcript H5AD. Choose a gene, filter the cohort and select **Python** to reproduce the figure in a notebook.

```bash
python -m pip install "allos[dashboard] @ git+https://github.com/Eamonmca/allos.git@dashboard"
allos dashboard
```

### Work in Python

Install Allos with Scanpy and replicate-aware SwitchSearch using **Python 3.11–3.13**.

```bash
pip install "allos[scanpy,switch] @ git+https://github.com/Eamonmca/allos.git@scverse"
```

Try the heatmap above with the bundled mouse data. Each percentage shows the fraction of a gene’s assigned counts belonging to one transcript (PSI).

```python
import allos as al

adata = al.datasets.mouse_e18("umap", annotate=True)
cells = adata[adata.obs["sample"] == "s951"].copy()
fig = al.pl.isoform_heatmap(cells, "Pkm", groupby="cell_type")
```

[View notebook with results](docs/tutorials/21_single_cell_gallery.ipynb) · [Run in Colab](https://colab.research.google.com/github/Eamonmca/allos/blob/scverse/docs/tutorials/21_single_cell_gallery.ipynb) · [Heatmap code](docs/gallery.md#pkm-across-cell-types) · [Use your own data](docs/guide.md#bring-your-own-anndata)

## Analysis workflow

Follow an isoform change from the count matrix to the protein. Each step uses a [published dataset](docs/counts.md) suited to the question. Open a notebook to see the code, plots and tables together.

### 1. Check what filtering would remove

**Single cells · E18 mouse brain**

The two SiCeLoRe libraries measured different sets of transcripts. Compare the 27 shared transcripts first. A ten-count cutoff on this small panel would retain **77%** of labelled cells in one library and **71%** in the other.

![Two SiCeLoRe libraries compared by counts, detected transcripts and the fraction of cells and counts retained.](docs/images/e18-qc.png)

**Spatial data · Coronal mouse brain section**

A filter can also remove whole patches of tissue. Here, requiring 100 assigned counts and 50 detected transcripts would exclude **212 spots** while keeping **98.4%** of assigned counts. Several red clusters fall inside the section.

![Assigned counts, detected transcripts and the locations of spots excluded by the proposed filter in CBS1.](docs/images/spatial-qc.png)

[Library comparison](docs/gallery.md#compare-e18-libraries) · [Spatial filter preview](docs/gallery.md#spatial-quality-control) · [QC notebook](docs/tutorials/07_quality_control.ipynb)

### 2. Compare cell types and individual cells

Across both E18 libraries, the *Clta* transcript with a **54-nucleotide exon** contributes 6% of assigned *Clta* counts in radial glia and 78% in mature glutamatergic neurons. Colour shows pooled usage. Dot size shows how often cells exceed 5% usage.

![A Clta dot plot aligns two transcripts with pooled usage and detection across eight cell types.](docs/images/clta-dotplot.png)

The three UMAPs show the same 1,121 cells. Match each cell type on the left to its isoform usage on the right. Grey cells have fewer than three assigned *Clta* counts.

![Cell types and usage of the two Clta isoforms projected onto the same UMAP.](docs/images/clta-cells.png)

[Dot plot](docs/gallery.md#clta-usage-and-detection) · [Aligned UMAPs](docs/gallery.md#clta-by-cell-type) · [Single-cell notebook](docs/tutorials/21_single_cell_gallery.ipynb)

### 3. Screen for switches in tissue

In the mouse olfactory bulb, **SwitchSearch** ranks *Plp1* first by change in usage. The highlighted transcript accounts for **75%** of assigned *Plp1* counts in the granule cell layer including the rostral migratory stream, compared with **20%** in the olfactory nerve layer.

![SwitchSearch ranks six genes by the difference in transcript usage between two olfactory bulb layers.](docs/images/plp1-switches.png)

The right-hand map shows that same transcript spot by spot. This exploratory screen pools spots from one section. Grey spots have no assigned *Plp1* counts.

<p align="center"><img src="docs/images/plp1-map.png" width="605" alt="Spatial usage of the two Plp1 transcripts in the same olfactory bulb section."></p>

[Screen and effect sizes](docs/gallery.md#switches-in-the-olfactory-bulb) · [Tissue map](docs/gallery.md#plp1-in-tissue) · [SwitchSearch notebook](docs/tutorials/20_switch_plots.ipynb)

### 4. Check a candidate across datasets

*Myl6* also appears in the screen. In the coronal section from step 1, the transcript with the **45-nucleotide exon** accounts for **10%** of assigned *Myl6* counts in hippocampal CA3 and **73%** in the hypothalamus. These fractions come from regional counts. The maps show smoothed density on a shared scale across all 2,532 spots.

![Two Myl6 transcript models above maps of their distinct spatial distributions in the CBS1 section.](docs/images/myl6-spatial.png)

**Does the difference between neurons and glia hold across animals?** In a separate visual cortex dataset, neurons use the exon-skipping transcript more often than glia in **all eight mice**. Each symbol identifies one mouse. The paired differences average **63.3 percentage points**.

![Myl6 exon skipping is higher in neurons than glia in eight paired mouse samples.](docs/images/myl6-replicates.png)

[Spatial density](docs/gallery.md#myl6-in-a-brain-section) · [Paired replicates](docs/gallery.md#myl6-across-eight-mice) · [Pseudobulk notebook](docs/tutorials/14_switch_cortex.ipynb)

### 5. Inspect the reads at the splice junction

An independent E18 mouse brain BAM shows how reads support the two *Myl6* structures. In radial glia, two short arcs flank the 45-nucleotide exon. The longer arc skips it. The numbers count reads spanning each junction.

![Trackplot coverage with numbered junction arcs for three cell types and two Myl6 transcript models.](docs/images/myl6-coverage.png)

<details>
<summary>Show the individual alignments at this locus</summary>

![Individual Myl6 alignments show reads including and skipping the short internal exon.](docs/images/myl6-reads.png)

[Read structure code](docs/gallery.md#myl6-read-structures)

</details>

[Coverage code](docs/gallery.md#myl6-splice-junctions) · [Read evidence notebook](docs/tutorials/10_read_evidence.ipynb) · [BAM and BigWig notebook](docs/tutorials/26_bam_bigwig.ipynb)

### 6. Compare human tissues with bulk RNA-seq

The same plotting functions work with one sample per row. Across **49 GTEx long-read libraries** from 43 donors, the blue *CLTB* transcript contributes **93%** of assigned *CLTB* reads in the cerebellar hemisphere and just **1 of 873** in lung. These bars pool reads by tissue.

![CLTB usage across eight human tissues, with a 54-nucleotide exon marked on the upper transcript.](docs/images/gtex-cltb.png)

<details>
<summary>Compare another gene across the same eight tissues</summary>

The blue *TPM2* transcript accounts for **92%** of assigned *TPM2* reads in lung and **1%** in skeletal muscle.

![TPM2 transcript usage in eight GTEx tissues with complementary profiles in skeletal muscle and lung.](docs/images/gtex-tpm2.png)

[TPM2 code](docs/gallery.md#tpm2-across-tissues)

</details>

[Prepare the GTEx panel](docs/counts.md#human-bulk-tissues) · [Stacked bars](docs/gallery.md#cltb-across-tissues) · [Human single-cell notebook](docs/tutorials/16_switch_gemx.ipynb)

### 7. Connect exons to proteins

Return to *Pkm* from the opening heatmap. Both proteins are **531 amino acids** long, yet they differ at **22 positions**. Ribbons connect coding exons to the protein sequence. The bracket spans the first and last mismatch.

![Two Pkm proteins with equal lengths and 22 sequence differences between residues 389 and 433.](docs/images/pkm-protein.png)

*Bin1* illustrates a different outcome. An extra 72 coding bases add **24 amino acids**, moving the predicted SH3 domain along the protein while preserving its sequence. Dashed outlines mark predicted domains.

![Bin1 transcript models linked to their 410- and 434-amino-acid products with predicted BAR and SH3 domains.](docs/images/bin1-protein.png)

[Compare Pkm sequences](docs/gallery.md#pkm-protein-sequences) · [Map Bin1 domains](docs/gallery.md#bin1-protein-domains) · [Protein annotation notebook](docs/tutorials/25_protein_annotations.ipynb)

## Working with Allos

Allos uses one AnnData object with cells, spots or samples as rows and transcripts as columns. Raw counts stay in `adata.layers["counts"]`, leaving `adata.X` available for [Scanpy](https://scanpy.readthedocs.io/) workflows.

| Module | What you can do |
| --- | --- |
| [`al.datasets`](docs/counts.md) | Load annotated single-cell, spatial and alignment examples. |
| [`al.io`](docs/guide.md#start-from-a-matrix-or-a-pipeline-output) | Read SiCeLoRe, IsoQuant, wf-single-cell and FLAMES counts. [Split BAMs and export BigWigs](docs/tutorials/26_bam_bigwig.ipynb). |
| [`al.pp`](docs/tutorials/07_quality_control.ipynb) | Check quality, filter counts, attach transcript models and [transfer labels or embeddings](docs/tutorials/11_metadata_transfer.ipynb). |
| [`al.get`](docs/guide.md#inspect-isoform-usage) | Calculate transcript fractions, gene totals, pseudobulk counts and [structural differences](docs/tutorials/23_transcript_events.ipynb). |
| [`al.tl`](docs/tutorials/13_switch_search.ipynb) | Screen for differential transcript usage with pooled counts or biological replicates. |
| [`al.pl`](docs/gallery.md) | Plot isoform usage, tissue maps, read alignments and proteins. [Export editable figures](docs/tutorials/24_publication_plots.ipynb). |

[Browse all 17 plot examples](docs/gallery.md) · [Read the 26 notebooks](docs/guide.md#tutorials) · [Data sources and limitations](docs/counts.md)

## Citation

McAndrew E., Diamant A., Vassaux G., Barbry P., Lebrigand K. (2026). [Allos: an integrated Python toolkit for isoform-level single-cell and spatial in-situ transcriptomics](https://www.biorxiv.org/content/10.64898/2026.03.24.713944v1). *bioRxiv*.

For the human bulk data, cite [Glinos et al. (2022)](https://doi.org/10.1038/s41586-022-05035-y). For coverage and read structure plots, please also cite [Trackplot, Zhang et al. (2023)](https://doi.org/10.1371/journal.pcbi.1011477).

[Apache 2.0 license](LICENSE) · [Development and testing](docs/guide.md#development) · [Report an issue](https://github.com/Eamonmca/allos/issues)
