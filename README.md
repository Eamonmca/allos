<p align="center">
  <img src="docs/images/allos.png" width="228" alt="Allos">
</p>

<p align="center">
  <strong>Isoform analysis for single-cell and spatial transcriptomics</strong>
</p>

<p align="center">
  <a href="#get-started">Install</a> ·
  <a href="docs/gallery.md">Gallery</a> ·
  <a href="docs/guide.md">Guide</a> ·
  <a href="docs/guide.md#tutorials">Tutorials</a> ·
  <a href="https://www.biorxiv.org/content/10.64898/2026.03.24.713944v1">Preprint</a>
</p>

**Allos** is a Python package for analysing long-read transcript counts in [AnnData](https://anndata.readthedocs.io/). Compare isoform usage across cell types and tissues, then trace a switch from aligned reads to the protein sequence.

![Two Pkm transcript structures and their usage across eight cell types in the embryonic mouse brain.](docs/images/pkm.png)

The two *Pkm* transcripts use mutually exclusive exons. In this embryonic mouse brain library, the upper transcript accounts for **98%** of assigned *Pkm* counts in radial glia and **14%** in mature glutamatergic neurons.

[Reproduce the heatmap](docs/gallery.md#pkm-across-cell-types) · [Compare the proteins](docs/gallery.md#pkm-protein-sequences)

## Get started

Use **Python 3.11–3.13**. Install Allos with Scanpy for maps and edgePython for replicate-aware SwitchSearch.

```bash
pip install "allos[scanpy,switch] @ git+https://github.com/Eamonmca/allos.git@scverse"
```

Try the bundled E18 mouse brain data. Each heatmap cell shows the fraction of the gene’s counts assigned to a transcript (PSI).

```python
import allos as al

adata = al.datasets.mouse_e18("umap", annotate=True)
cells = adata[adata.obs["sample"] == "s951"].copy()
fig = al.pl.isoform_heatmap(cells, "Pkm", groupby="cell_type")
```

[Run in Colab](https://colab.research.google.com/github/Eamonmca/allos/blob/scverse/docs/tutorials/21_single_cell_gallery.ipynb) · [Use your own AnnData](docs/guide.md#bring-your-own-anndata) · [Load pipeline outputs](docs/guide.md#start-from-a-matrix-or-a-pipeline-output)

## Does the switch hold across mice?

Neurons use the *Myl6* transcript that skips a 45-nucleotide exon more often than glia do. This pattern holds in **all eight mice** in the [visual cortex panel](docs/counts.md#visual-cortex-across-eight-mice). Match the symbols across columns to compare cells from the same mouse.

![Two Myl6 transcripts beside paired neuronal and glial usage measurements for eight mice.](docs/images/myl6-replicates.png)

[Run paired SwitchSearch](docs/tutorials/14_switch_cortex.ipynb) · [Plot the replicates](docs/gallery.md#myl6-across-eight-mice) · [Inspect splice junctions and reads](docs/gallery.md#myl6-splice-junctions)

## Where do the isoforms occur?

In a separate brain section, the *Myl6* transcript with the extra exon accounts for **10%** of assigned *Myl6* counts in hippocampal CA3 and **73%** in the hypothalamus. These fractions come from regional counts. The maps show each transcript’s spatial density relative to its own peak.

![Two full-colour Myl6 transcript models above maps of their distinct distributions across 2,532 tissue spots.](docs/images/myl6-spatial.png)

[Map the two transcripts](docs/gallery.md#myl6-in-a-brain-section) · [Explore three tissue sections](docs/tutorials/22_spatial_gallery.ipynb) · [Compare regions](docs/tutorials/19_switch_regions.ipynb)

## What changes in the protein?

In *Bin1*, an extra 72 coding bases add **24 amino acids**. The predicted SH3 domain shifts along the protein while its sequence stays the same. Ribbons connect coding exons to protein segments. Dashed outlines mark predicted domains.

![Bin1 transcript models linked to their 410- and 434-amino-acid products with predicted BAR and SH3 domains.](docs/images/bin1-protein.png)

[Plot protein domains](docs/gallery.md#bin1-protein-domains) · [Check the sequences](docs/tutorials/25_protein_annotations.ipynb) · [Browse all 12 examples](docs/gallery.md)

## Working with Allos

Allos uses one AnnData object with cells or spots as rows and transcripts as columns. Raw counts stay in `adata.layers["counts"]`, leaving `adata.X` available for [Scanpy](https://scanpy.readthedocs.io/) workflows.

| Module | What you can do |
| --- | --- |
| [`al.datasets`](docs/counts.md) | Load annotated single-cell, spatial and alignment examples. |
| [`al.io`](docs/guide.md#start-from-a-matrix-or-a-pipeline-output) | Read SiCeLoRe, IsoQuant, wf-single-cell and FLAMES counts. [Split BAMs and export BigWigs](docs/tutorials/26_bam_bigwig.ipynb). |
| [`al.pp`](docs/tutorials/07_quality_control.ipynb) | Check quality, filter counts, attach transcript models and [transfer labels or embeddings](docs/tutorials/11_metadata_transfer.ipynb). |
| [`al.get`](docs/guide.md#inspect-isoform-usage) | Calculate transcript fractions, gene totals, pseudobulk counts and [structural differences](docs/tutorials/23_transcript_events.ipynb). |
| [`al.tl`](docs/tutorials/13_switch_search.ipynb) | Screen for differential transcript usage with pooled counts or biological replicates. |
| [`al.pl`](docs/gallery.md) | Plot isoform usage, tissue maps, read alignments and proteins. [Export editable figures](docs/tutorials/24_publication_plots.ipynb). |

The figures use small, selected panels from published mouse datasets. See the [data sources and limitations](docs/counts.md) before interpreting the examples.

## Citation

McAndrew E., Diamant A., Vassaux G., Barbry P., Lebrigand K. (2026). [Allos: an integrated Python toolkit for isoform-level single-cell and spatial in-situ transcriptomics](https://www.biorxiv.org/content/10.64898/2026.03.24.713944v1). *bioRxiv*.

For coverage and read structure plots, please also cite [Trackplot, Zhang et al. (2023)](https://doi.org/10.1371/journal.pcbi.1011477).

[Apache 2.0 license](LICENSE) · [Development and testing](docs/guide.md#development) · [Report an issue](https://github.com/Eamonmca/allos/issues)
