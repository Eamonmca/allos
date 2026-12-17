# Plot gallery

[Allos](../README.md) · [User guide](guide.md) · [Tutorials](guide.md#tutorials) · [Data sources](counts.md)

Open **Show Python** below a plot to reproduce it. The mouse examples use data bundled with Allos. For human bulk RNA-seq, [prepare the GTEx panel](counts.md#human-bulk-tissues) once. The [single-cell](tutorials/21_single_cell_gallery.ipynb) and [spatial](tutorials/22_spatial_gallery.ipynb) notebooks include the rendered results.

| Explore | Plots |
| --- | --- |
| Quality control | [Compare libraries](#compare-e18-libraries) · [Preview a spatial filter](#spatial-quality-control) |
| Single cells | [Heatmap](#pkm-across-cell-types) · [Dot plot](#clta-usage-and-detection) · [UMAP](#clta-in-single-cells) · [Cell types and usage](#clta-by-cell-type) |
| Replicates and tissue | [Paired mice](#myl6-across-eight-mice) · [Spatial density](#myl6-in-a-brain-section) |
| Read evidence | [Coverage](#myl6-splice-junctions) · [Individual alignments](#myl6-read-structures) |
| SwitchSearch | [Effect sizes](#switches-in-the-olfactory-bulb) · [Spatial usage](#plp1-in-tissue) · [Concordance](#agreement-between-sections) |
| Human bulk RNA-seq | [CLTB](#cltb-across-tissues) · [TPM2](#tpm2-across-tissues) |
| Coding sequence | [Predicted domains](#bin1-protein-domains) · [Amino acid differences](#pkm-protein-sequences) |

<details>
<summary><strong>Install Allos and save a figure</strong></summary>

Use Python 3.11–3.13. This command includes the Scanpy and SwitchSearch extras.

```bash
python -m pip install "allos[scanpy,switch] @ git+https://github.com/Eamonmca/allos.git@scverse"
```

Each example produces a Matplotlib figure. To export editable text, wrap the plotting call and the save step in the same context. The gallery uses Arial. Allos falls back to Liberation Sans or DejaVu Sans when Arial is unavailable.

```python
import allos as al

cells = al.datasets.mouse_e18("umap", annotate=True)
with al.pl.figure_style():
    fig = al.pl.isoform_heatmap(cells, "Clta", "cell_type")
    fig.savefig("Clta.svg", bbox_inches="tight")
```

</details>

**Reading the plots.** Transcript usage (PSI) is the fraction of a gene’s assigned counts belonging to one transcript. The default two rows use all measured transcripts of the gene in the denominator. Set `top_n=None` to show every isoform. Exon spacing is schematic unless you set `intron_scale=1`.

## Compare E18 libraries

The two SiCeLoRe libraries measured different transcript sets. Restrict the comparison to their 27 shared transcripts across seven genes. A minimum of ten counts on this small panel would retain **77.4%** of labelled cells in s190 and **71.0%** in s951. This preview leaves the cells unchanged.

![Counts, detected transcripts and retention for two E18 libraries using only the shared transcript IDs.](images/e18-qc.png)

<details>
<summary>Show Python · <code>al.pl.compare_qc</code></summary>

```python
import allos as al

cells = al.datasets.mouse_e18("umap")
shared = cells[:, cells.varm["allos_measured"].all(axis=1)].copy()
fig = al.pl.compare_qc(shared, groupby="sample", min_counts=10, figsize=(9, 2.1))
```

</details>

[Check library quality](tutorials/07_quality_control.ipynb) · [Back to plots](#plot-gallery)

## Spatial quality control

In the CBS1 mouse brain section, requiring at least 100 assigned counts and 50 detected transcripts would remove **212 of 2,532 spots** but keep **98.4%** of assigned counts on this 253-gene panel. Look for red clusters inside the tissue before applying a cutoff. The [density maps](#myl6-in-a-brain-section) retain all 2,532 spots.

![The same mouse brain section coloured by assigned counts, transcript diversity and which spots a filter would exclude.](images/spatial-qc.png)

<details>
<summary>Show Python · <code>al.pl.spatial_qc</code></summary>

```python
import allos as al

spots = al.datasets.mouse_spatial(section="CBS1", panel="publication")
spots = spots[spots.obs["region"] != "Outside"].copy()
limits = dict(min_counts=100, min_transcripts=50)
preview = al.pp.filter_cells(spots, **limits, preview=True)
fig = al.pl.spatial_qc(spots, **limits, figsize=(8.6, 3.25))
```

</details>

[Explore the tissue sections](tutorials/22_spatial_gallery.ipynb) · [Back to plots](#plot-gallery)

## Pkm across cell types

In E18 library s951, the upper transcript accounts for 630 of 641 assigned *Pkm* counts in radial glia and 168 of 1,187 in mature glutamatergic neurons. This panel uses one library because the two E18 libraries measured different sets of *Pkm* transcripts.

![Two Pkm transcript structures and their pooled usage in eight E18 mouse brain cell types.](images/pkm.png)

<details>
<summary>Show Python · <code>al.pl.isoform_heatmap</code></summary>

```python
import allos as al

cells = al.datasets.mouse_e18("umap", annotate=True)
cells = cells[cells.obs["sample"] == "s951"].copy()
cells.obs["cell_type"] = cells.obs["cell_type"].cat.rename_categories(
    lambda s: s.replace(" ", "\n").replace("–", "–\n")
)
fig = al.pl.isoform_heatmap(cells, "Pkm", "cell_type", figsize=(8.2, 3.15))
```

</details>

[Compare both E18 libraries](tutorials/17_switch_e18.ipynb) · [Back to plots](#plot-gallery)

## Clta usage and detection

Colour shows pooled transcript usage. Dot area gives the fraction of all cells in the group with individual usage above 5%. The upper model includes a 54-nt cassette exon. All six measured *Clta* transcripts contribute to the denominator.

![A 54-base cassette exon separates the two Clta models. Dot size and colour vary by cell type.](images/clta-dotplot.png)

<details>
<summary>Show Python · <code>al.pl.isoform_dotplot</code></summary>

```python
import allos as al

cells = al.datasets.mouse_e18("umap", annotate=True)
cells.obs["cell_type"] = cells.obs["cell_type"].cat.rename_categories(
    lambda s: s.replace(" ", "\n").replace("–", "–\n")
)
fig = al.pl.isoform_dotplot(cells, "Clta", "cell_type", label_event="SE", figsize=(8.2, 3.3))
```

</details>

[Compare grouped plots](tutorials/05_isoform_plots.ipynb) · [Back to plots](#plot-gallery)

## Clta by cell type

The same 1,121 cells appear in all three panels. The middle map shows usage of the upper transcript in the [dot plot](#clta-usage-and-detection), and the right map shows the lower transcript. IP denotes intermediate progenitors and CR denotes Cajal–Retzius cells. Grey marks cells with fewer than three assigned *Clta* counts.

![A cell type UMAP alongside two aligned usage maps for Clta transcripts that include or skip a 54-nucleotide exon.](images/clta-cells.png)

<details>
<summary>Show Python · <code>al.pl.group_embedding + al.pl.isoform_embedding</code></summary>

```python
import allos as al
import matplotlib.pyplot as plt

cells = al.datasets.mouse_e18("umap", annotate=True)
fig, axes = plt.subplots(1, 3, figsize=(10.5, 4.65), sharex=True, sharey=True)
fig.subplots_adjust(left=0, right=1, top=0.89, bottom=0.07, wspace=0.04)
al.pl.group_embedding(cells, "cell_type", ax=axes[0], size=10, legend_loc="on data",
                      labels={"Interm. prog.": "IP", "Cajal–Retzius": "CR"})
axes[0].set_title("Cell type", fontsize=11, weight="bold", color="#253444")
for ax, tid, title, colour in [
    (axes[1], "ENSMUST00000107849.9", "With the 54-nt exon", "#0072B2"),
    (axes[2], "ENSMUST00000170241.7", "Without the 54-nt exon", "#AD7100"),
]:
    al.pl.isoform_embedding(
        cells, "Clta", metric="psi", transcripts=[tid], min_gene_counts=3, size=9, ax=ax
    )
    ax.set_title(title, fontsize=11, weight="bold", color=colour)
_, bottom, width, height = axes[1].get_position(original=True).bounds
axes[0].set_position([axes[0].get_position(original=True).x0, bottom, width, height])
```

</details>

[Compare the two transcripts](#clta-in-single-cells) · [Back to plots](#plot-gallery)

## Clta in single cells

Each dot represents the same cell in both maps. Of 1,121 cells, 598 have at least three assigned *Clta* counts. Grey marks cells below that threshold. The embedding was calculated from the full gene count matrix.

<p align="center"><img src="images/clta-umap.png" width="650" alt="Two views of the same single-cell UMAP show complementary patterns of Clta usage."></p>

<details>
<summary>Show Python · <code>al.pl.isoform_embedding</code></summary>

```python
import allos as al

cells = al.datasets.mouse_e18("umap", annotate=True)
fig = al.pl.isoform_embedding(
    cells, "Clta", basis="umap", metric="psi", min_gene_counts=3, compact=True, size=13
)
```

</details>

[Explore the single-cell gallery](tutorials/21_single_cell_gallery.ipynb) · [Back to plots](#plot-gallery)

## Myl6 across eight mice

Match each symbol across the two columns. In all eight mice, visual cortex neurons use the upper, exon-skipping transcript more often than glia. Averaging the eight within-mouse differences gives **63.3 percentage points**. These [sampled long reads](counts.md#visual-cortex-across-eight-mice) were assigned by intron chain. They do not establish the transcript ends.

![Eight pairs of neuronal and glial Myl6 usage measurements aligned with two annotated transcripts.](images/myl6-replicates.png)

<details>
<summary>Show Python · <code>al.pl.isoform_replicates</code></summary>

```python
import allos as al

cells = al.datasets.mouse_cortex(annotate=True)
cells.obs["mouse"] = cells.obs["sample"].str.replace("_SC_", " · ").str.removesuffix("_VIS")
design = dict(groupby="cell_class", replicate="mouse", groups=["Neuron", "Glia"])
results = al.tl.switch_search(cells, **design, method="pseudobulk", paired=True)
fig = al.pl.isoform_replicates(cells, "Myl6", **design, label_event="SE")
```

</details>

[Run paired SwitchSearch](tutorials/14_switch_cortex.ipynb) · [Back to plots](#plot-gallery)

## Myl6 in a brain section

The right-hand transcript includes the 45-nt exon. In section CBS1 it accounts for **10%** of assigned *Myl6* counts in CA3 (54/526) and **73%** in the hypothalamus (308/422). Those fractions come from regional counts. The maps show smoothed transcript densities on a shared colour scale. Each transcript’s counts are normalised to sum to one before smoothing.

![Two Myl6 transcript models above spatial maps of 2,532 spots from mouse brain section CBS1.](images/myl6-spatial.png)

<details>
<summary>Show Python · <code>al.pl.isoform_density</code></summary>

```python
import allos as al

tissue = al.datasets.mouse_spatial(section="CBS1", panel="publication", annotate=True)
tissue = tissue[tissue.obs["region"] != "Outside"].copy()
usage = al.get.isoform_usage(tissue, "Myl6", "region")
fig = al.pl.isoform_density(tissue, "Myl6", basis="spatial", adjust=0.75)
```

</details>

[Explore spatial isoform maps](tutorials/22_spatial_gallery.ipynb) · [Back to plots](#plot-gallery)

## Myl6 splice junctions

Arcs count reads spanning a junction. The two shorter arcs in radial glia flank the 45-nt exon. The long arc skips it. This small, anonymised E18 BAM illustrates alignment evidence separately from the eight-mouse and spatial panels.

![Three depth tracks with numbered splice junction arcs over two Myl6 models.](images/myl6-coverage.png)

<details>
<summary>Show Python · <code>al.pl.coverage</code></summary>

```python
import allos as al

bam, labels = al.datasets.mouse_bam()
models = al.io.read_gtf(al.datasets.mouse_gtf())
groups = ["radial glia", "mature Glutamatergic", "Cajal-Retzius"]
fig = al.pl.coverage(
    labels, "Myl6", bam=bam, transcript_data=models, groupby="cell_type",
    groups=groups, padding=0, figsize=(8.7, 3.65)
)
```

</details>

[Export BAMs and BigWigs](tutorials/26_bam_bigwig.ipynb) · [Back to plots](#plot-gallery)

## Myl6 read structures

Each row is one alignment from the same BAM. Compare the exon in the lower model with the blocks in radial glia. Read counts in these tracks are distinct from UMI assignments in the expression matrix.

![Individual Myl6 alignments show reads including and skipping the short internal exon.](images/myl6-reads.png)

<details>
<summary>Show Python · <code>al.pl.read_structures</code></summary>

```python
import allos as al

bam, labels = al.datasets.mouse_bam()
models = al.io.read_gtf(al.datasets.mouse_gtf())
groups = ["radial glia", "mature Glutamatergic", "Cajal-Retzius"]
fig = al.pl.read_structures(
    labels, "Myl6", bam=bam, transcript_data=models, groupby="cell_type",
    groups=groups, padding=0, figsize=(8.7, 3.65)
)
```

</details>

[Inspect individual reads](tutorials/10_read_evidence.ipynb) · [Back to plots](#plot-gallery)

## Switches in the olfactory bulb

The leading *Plp1* transcript changes between layers. ENSMUST00000033800.12 contributes **75%** of *Plp1* counts in the granule cell layer including the rostral migratory stream and **20%** in the olfactory nerve layer. This exploratory screen pools spots from one section. The q-values refer to genes on the selected panel.

![SwitchSearch ranks six genes by the change in transcript usage between the granule and olfactory nerve layers.](images/plp1-switches.png)

<details>
<summary>Show Python · <code>al.pl.switch_effects</code></summary>

```python
import allos as al

bulb = al.datasets.mouse_spatial(section="MOB", panel="publication", annotate=True)
names = {"Granule Cell Layer (GCL+RMS)": "Granule", "Olfactory Nerve Layer (ONL)": "Olfactory nerve"}
bulb.obs["layer"] = bulb.obs["region"].cat.rename_categories(names)
pair = ("Granule", "Olfactory nerve")
results = al.tl.switch_search(
    bulb, "layer", groups=list(pair), method="pooled", level="transcript", min_counts=30, seed=0
)
fig = al.pl.switch_effects(results, pair=pair, top_n=6, min_delta=0.1)
```

</details>

[Plot the screen and follow a gene](tutorials/20_switch_plots.ipynb) · [Back to plots](#plot-gallery)

## Plp1 in tissue

The right-hand transcript is the one highlighted in the layer comparison. These maps show the same section at spot resolution, including the other three layers. Grey marks spots with no assigned *Plp1* counts.

<p align="center"><img src="images/plp1-map.png" width="710" alt="Spatial distribution of two Plp1 transcripts in the olfactory bulb. The left model is concentrated near the edge."></p>

<details>
<summary>Show Python · <code>al.pl.isoform_embedding</code></summary>

```python
import allos as al

bulb = al.datasets.mouse_spatial(section="MOB", panel="publication", annotate=True)
fig = al.pl.isoform_embedding(bulb, "Plp1", basis="spatial", metric="psi", compact=True)
```

</details>

[Compare anatomical regions](tutorials/19_switch_regions.ipynb) · [Back to plots](#plot-gallery)

## Agreement between sections

Each point compares the same transcript contrast in two coronal sections. The *Ppp3ca* transcript ENSMUST00000056758.8 has higher pooled usage in CA3 than in the dentate gyrus by **73.5** and **71.8** percentage points. Agreement between these sections is descriptive. They are not independent biological replicates.

<p align="center"><img src="images/ppp3ca-concordance.png" width="465" alt="Ppp3ca shows the largest positive CA3 versus dentate gyrus usage change among 46 matched genes in two sections."></p>

<details>
<summary>Show Python · <code>al.pl.switch_concordance</code></summary>

```python
import allos as al

def screen(section):
    spots = al.datasets.mouse_spatial(section=section, panel="publication", annotate=True)
    return al.tl.switch_search(
        spots, "region", groups=["CA3", "DG"], method="pooled",
        level="transcript", min_counts=30, seed=0
    )

fig = al.pl.switch_concordance(
    screen("CBS1"), screen("CBS2"), pair=("CA3", "DG"), labels=("CBS1", "CBS2"), top_n=5
)
```

</details>

[Check cross-section agreement](tutorials/22_spatial_gallery.ipynb) · [Back to plots](#plot-gallery)

## CLTB across tissues

The blue *CLTB* transcript includes a 54-nt exon. It accounts for 2,904 of 3,111 assigned *CLTB* reads in cerebellar hemisphere and just 1 of 873 in lung. These are pooled read fractions from human bulk samples. Tissue composition can contribute to the difference.

![A stacked bar chart shows high usage of the upper CLTB transcript in three brain regions and low usage in the other five tissues.](images/gtex-cltb.png)

<details>
<summary>Show Python · <code>al.pl.isoform_stacked_bar</code></summary>

```python
import allos as al
import anndata as ad

bulk = ad.read_h5ad("data/gtex/gtex.h5ad")
bulk.obs["tissue"] = bulk.obs["tissue"].cat.rename_categories(lambda s: s.replace(" ", "\n"))
pair = ["ENST00000310418.8", "ENST00000345807.6"]
fig = al.pl.isoform_stacked_bar(
    bulk, "CLTB", "tissue", transcripts=pair, label_event="SE", figsize=(9.4, 3.8)
)
```

</details>

[Prepare the GTEx data](counts.md#human-bulk-tissues) · [Back to plots](#plot-gallery)

## TPM2 across tissues

The blue *TPM2* transcript accounts for **91.7%** of assigned *TPM2* reads in lung (7,491/8,166) and **1.05%** in skeletal muscle (3,034/289,809). The grey portion collects all other measured isoforms outside the displayed pair.

![Two TPM2 transcript models beside stacked bars for eight GTEx tissues. The blue transcript predominates in lung and the orange transcript in skeletal muscle.](images/gtex-tpm2.png)

<details>
<summary>Show Python · <code>al.pl.isoform_stacked_bar</code></summary>

```python
import allos as al
import anndata as ad

bulk = ad.read_h5ad("data/gtex/gtex.h5ad")
bulk.obs["tissue"] = bulk.obs["tissue"].cat.rename_categories(lambda s: s.replace(" ", "\n"))
pair = ["ENST00000378292.7", "ENST00000360958.6"]
fig = al.pl.isoform_stacked_bar(
    bulk, "TPM2", "tissue", transcripts=pair, figsize=(9.4, 3.8)
)
```

</details>

[Prepare the GTEx data](counts.md#human-bulk-tissues) · [Back to plots](#plot-gallery)

## Bin1 protein domains

An additional 72 coding bases in *Bin1*-206 add 24 amino acids upstream of the predicted SH3 domain. Its position changes while its matched sequence stays the same. Dashed outlines mark candidate domain annotations.

![Ribbons connect coding exons to 410- and 434-amino-acid Bin1 products. Dashed boxes mark candidate BAR and SH3 domains.](images/bin1-protein.png)

<details>
<summary>Show Python · <code>al.pl.proteins</code></summary>

```python
import allos as al

cells = al.datasets.mouse_cortex(annotate=True)
pair = ["ENSMUST00000234496.1", "ENSMUST00000234857.1"]
ref = al.ProteinAnnotations.example("Bin1")
al.pp.annotate_proteins(cells, ref, taxon_id=10090)
fig = al.pl.proteins(cells, "Bin1", transcripts=pair, layout="linked", include_candidates=True)
```

</details>

[Verify the domain sequences](tutorials/25_protein_annotations.ipynb) · [Back to plots](#plot-gallery)

## Pkm protein sequences

The two transcripts in the opening heatmap use mutually exclusive exons. Both encoded proteins are 531 amino acids long. They differ at 22 positions within residues 389–433. The bracket spans the first and last mismatch and includes unchanged residues.

![The two Pkm proteins both have 531 residues with sequence differences between residues 389 and 433.](images/pkm-protein.png)

<details>
<summary>Show Python · <code>al.pl.proteins</code></summary>

```python
import allos as al

cells = al.datasets.mouse_cortex(annotate=True)
pair = ["ENSMUST00000034834.15", "ENSMUST00000163694.3"]
al.pp.annotate_proteins(cells, al.ProteinAnnotations.example("Pkm"), taxon_id=10090)
fig = al.pl.proteins(cells, "Pkm", transcripts=pair, layout="linked", include_candidates=True)
```

</details>

[Inspect protein differences](tutorials/25_protein_annotations.ipynb) · [Back to plots](#plot-gallery)

## Data and attribution

The [dataset notes](counts.md) describe how these teaching panels were selected and processed. Please cite the original studies when reusing their data. The [protein records](migration.md#14-protein-annotations) document the sequence and domain sources. The alignment panels use [Trackplot](https://doi.org/10.1371/journal.pcbi.1011477).

[Allos](../README.md) · [How to cite](../README.md#citation)
