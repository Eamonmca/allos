# Count data for Allos

## Keep the tutorial datasets on disk

Use `annotate=True` with `mouse_e18`, `mouse_brain`, `mouse_cortex` or `mouse_spatial` to attach the models for every measured transcript. These loaders default to counts with their original metadata. The human loader includes models by default. You can reopen an annotated H5AD without a reference genome or external GTF.

```python
import anndata as ad
import allos as al

cells = al.datasets.mouse_e18("umap", annotate=True)
cells.write_h5ad("e18.h5ad", compression="gzip")
cells = ad.read_h5ad("e18.h5ad")
models = al.get.transcripts(cells, gene="Clta")
fig = al.pl.isoform_heatmap(cells, "Clta", "cell_type", top_n=2)
```

The [single-cell gallery](tutorials/21_single_cell_gallery.ipynb) and [spatial gallery](tutorials/22_spatial_gallery.ipynb) use the public API throughout. For [human GEM-X](tutorials/16_switch_gemx.ipynb) supply the file in the notebook directory or set `ALLOS_GEMX_H5AD` to its path. Otherwise the notebook downloads the source files.

From an installed checkout choose one command and a new output directory.

```bash
python scripts/export_datasets.py mouse-panels
python scripts/export_datasets.py all-panels --gemx gemx.h5ad
python scripts/export_datasets.py downloaded-panels --download --cache gemx-cache
```

The [exporter](../scripts/export_datasets.py) reopens each file and checks the axes, counts, metadata, coordinates and model coverage. It writes 12 mouse H5ADs, the optional human H5AD, an indexed example BAM with matching labels and annotation, `datasets.csv` and `SHA256SUMS`. Run `sha256sum -c SHA256SUMS` inside the new directory. Keep the integer counts in `.layers["counts"]`. Group by `.var["gene_symbol"]` and identify transcripts by `.var_names`. The two E18 libraries contribute to the UMAP, the brain panel includes the cortex subset, and the spatial crops and alternative panels reuse spots. Count each biological sample only once.

The [E18 data](https://pmc.ncbi.nlm.nih.gov/articles/PMC7423900/) use GENCODE M18. The other mouse examples use M24. Two *Gnas* transcripts have identical exon coordinates but different coding annotations across these releases. Use `mouse_gtf(panel="e18")`, `mouse_gtf(panel="extended")` or `mouse_gtf(panel="publication")` for direct access. The default `mouse_gtf()` keeps the compact six-gene reference for the BAM and crop. To rebuild the additional models, use the [mouse extraction script](../scripts/prepare_demo_models.py) with the [M18](https://ftp.ebi.ac.uk/pub/databases/gencode/Gencode_mouse/release_M18/gencode.vM18.annotation.gtf.gz) and [M24](https://ftp.ebi.ac.uk/pub/databases/gencode/Gencode_mouse/release_M24/gencode.vM24.annotation.gtf.gz) releases.

## Spatial publication panel

Load the original regional labels and gene lists from [Lebrigand et al. (2023)](https://doi.org/10.1093/nar/gkad169). The union of the three lists in Supplementary Table S5 contains 253 genes. Table S7 confirms 61 shared between the two coronal sections. Table S3 lists nine genes targeted for in situ sequencing. The four flags in `.var` are gene-level membership indicators, not independent validation of specific models.

```python
import allos as al

bulb = al.datasets.mouse_spatial(section="MOB", panel="publication", annotate=True)
tissue = bulb[bulb.obs.region.ne("Outside")].copy()
screen = al.tl.switch_search(tissue, "region", method="pooled")
fig = al.pl.isoform_heatmap(tissue, "Plp1", "region", top_n=2)
```

| Section | S5 genes | Tissue spots | Anatomical regions | Transcript IDs | Assigned | Unassigned |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| MOB | 36 | 918 | 5 | 1,001 | 214,857 | 87,966 |
| CBS1 | 126 | 2,560 | 12 | 1,168 | 940,481 | 627,594 |
| CBS2 | 166 | 2,500 | 12 | 1,158 | 892,659 | 524,398 |

Every panel retains the source rows for all 253 genes, including each gene's `undef` counts. In MOB, *Sept5* has 376 unassigned UMIs and no measured transcript, so 252 genes appear on the transcript axis. Use `.obsm["unassigned"]` for the full unassigned table. The `sit_MOB`, `sit_CBS1`, `sit_CBS2` and `sit_ISS` columns retain the published lists for represented genes. The complete [membership table](../src/allos/resources/mouse/sit/publication.tsv) is available separately. Matrix IDs retain their versions. The two *Aldoa* IDs in S3 have later versions than the M24 releases in these count files.

The [within-section tutorial](tutorials/19_switch_regions.ipynb) uses the Seurat active identities from the [GEO series files](https://ftp.ncbi.nlm.nih.gov/geo/series/GSE153nnn/GSE153859/suppl/). Barcodes are matched within each section. The 28 CBS1 spots labelled Outside remain in the object and are removed from the anatomical comparisons. All 29 named region totals agree with Table S6. Detection fractions across 1,904 marker rows agree with both published percentages in Table S5 at the reported three decimals. The [across-section tutorial](tutorials/15_switch_spatial.ipynb) uses the full grids and screens only genes with compatible measured transcript sets for each pair.

This targeted panel comes from the same experiment used to select the genes. The paper used regional marker tests and Bonferroni correction. Allos runs pooled usage tests and adjusts the eligible contrasts in each call by Benjamini–Hochberg. Both cell composition and regional biology may contribute to a shift. These examples cannot establish biological replication or a genome-wide error rate.

### Rebuild the spatial panel

Use the three Nanopore archives linked below, the [supplementary workbook](https://pmc-oa-opendata.s3.amazonaws.com/PMC10164556.1/gkad169_supplemental_files.zip) and [GENCODE mouse M24](https://ftp.ebi.ac.uk/pub/databases/gencode/Gencode_mouse/release_M24/gencode.vM24.annotation.gtf.gz). Only the [rebuild script](../scripts/prepare_sit.py) requires openpyxl. It extracts the source transcript rows, the membership table and all 1,230 versioned reference models.

```bash
python scripts/prepare_sit.py /path/to/archives '09.Supplementary Tables.xlsx' gencode.vM24.annotation.gtf.gz /tmp/sit
python scripts/prepare_regions.py /tmp/sit/regions.tsv.gz
```

The [label script](../scripts/prepare_regions.py) reads and verifies the last 12 MiB of each double-compressed Seurat archive, checking both the source digests and the final label table. Pass `--archives /path/to/archives` for local copies. The publication panel shares the original Visium coordinate files with the seven-gene examples.

## Three spatial sections for seven genes

Run `al.datasets.mouse_spatial(full_section=True)` for the [spatial tutorial](tutorials/02_spatial_counts.ipynb). This selects CBS1. The two compressed CBS1 inputs total 82,504 bytes. Keeping the full spot grid lets us draw each measured position without interpolation.

All three sections come from [Lebrigand et al. (2023), *The spatial landscape of gene expression isoforms in tissue sections*](https://doi.org/10.1093/nar/gkad169), [GSE153859](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE153859). The Nanopore measurements supply the isoform counts. The paired Visium file supplies positions only.

| Source | Subset |
| --- | --- |
| [GSM4656183, Nanopore](https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM4656nnn/GSM4656183/suppl/GSM4656183_CBS1-SiT.tar.gz) | All 57 rows of `CBS1_isomatrix.txt` for *Myl6*, *Clta*, *Snap25*, *Bin1*, *Gnas*, *Mbp* and *Pkm*. All 2,560 columns of spot counts remain in the original order. |
| [GSM4656180, Visium](https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM4656nnn/GSM4656180/suppl/GSM4656180_CBS1-illumina.tar.gz) | The 2,560 in-tissue rows of `tissue_positions_list.csv`. The loader removes the Visium barcode suffix `-1` for matching and places full-resolution pixel coordinates in x, y order. |

The sparse `.layers["counts"]` matrix holds 80,679 counts assigned to 50 distinct transcripts. A separate table in `.obsm["unassigned"]` retains 114,850 counts from the seven `undef` rows, one column per gene. Nine spots have no assigned counts for this panel. Keep them to preserve the measured grid. A panel total measures only the selected genes and cannot substitute for whole-library depth.

The original 120-spot example retains its region labels. Tests match it to CBS1 by array row and column, then check every pixel coordinate and all 2,280 counts in the shared panel. The source position table has no region labels. The bundled GTF covers the original 19 transcripts and selected *Myl6* and *Pkm* models. It is incomplete for the expanded panel.

To reproduce the files, put the two linked archives in a local directory outside version control and run the following command from a checkout. The [preparation script](../scripts/prepare_cbs1.py) checks both SHA-256 digests and streams the required members. The archives and histology images stay out of Git.

```bash
python scripts/prepare_cbs1.py /path/to/archives /tmp/cbs1
```

Two further sections retain the same seven genes and every tissue position. The observed transcript sets differ across sections. Treat missing transcript IDs as unmeasured. Use these examples for spatial maps and QC. Spatial spots within a section are not biological replicates.

| `section` | Nanopore counts | Visium positions | Spots | Transcripts | Assigned | Unassigned |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| `CBS2` | [GSM4656182](https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM4656nnn/GSM4656182/suppl/GSM4656182_CBS2-SiT.tar.gz) | [GSM4656179](https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM4656nnn/GSM4656179/suppl/GSM4656179_CBS2-illumina.tar.gz) | 2,500 | 50 | 128,209 | 101,253 |
| `MOB` | [GSM4656184](https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM4656nnn/GSM4656184/suppl/GSM4656184_MOB-SiT.tar.gz) | [GSM4656181](https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM4656nnn/GSM4656181/suppl/GSM4656181_MOB-illumina.tar.gz) | 918 | 42 | 11,466 | 10,379 |

```python
import allos as al

coronal = al.datasets.mouse_spatial(section="CBS2")
bulb = al.datasets.mouse_spatial(section="MOB")
fig = al.pl.spatial_qc(bulb)  # requires allos[scanpy]
```

Rebuild either panel with the two relevant archives and `--section CBS2` or `--section MOB` on the command above. Use a new output directory for each.

## Visual cortex across eight mice

`al.datasets.mouse_cortex()` loads 1,838 cells, 23 transcript models and 1,903 assigned UMIs for *Myl6*, *Clta*, *Pkm*, *Snap25*, *Mbp* and *Bin1*. Use `sample` for the individual mouse. There are two mice per age at P14, P21, P28 and P56. The [SwitchSearch tutorial](tutorials/13_switch_search.ipynb) pairs neurons and glia within the same mouse. Each age uses different animals.

**Source and attribution.** Anoushka Joglekar and Hagen Tilgner (2023), [Single cell isoform expression across mouse brain regions and development](https://assets.nemoarchive.org/dat-jz78f87), NeMO dat-jz78f87, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). See [Joglekar et al. (2024)](https://doi.org/10.1038/s41593-024-01616-4). The derived panel retains the source cell labels and replaces barcodes with local aliases.

**How Allos derived the counts.** The [preparation script](../scripts/prepare_cortex.py) reads the first 220,000 records of each visual cortex ONT AllInfo file. It groups valid barcodes and UMIs by sample, cell, gene and UMI. It counts a UMI once if every observed chain for that key agrees and exactly one bundled gene model matches the full intron chain, coordinates and strand. Only cells with a match remain. This is a deterministic subset with new assignments. The chain match cannot establish transcript ends or rule out alternatives outside the panel. Use it for software demonstrations. The selection biases estimates of cell composition, library QC and biological effects.

Rebuild from the [NeMO archives](https://data.nemoarchive.org/biccn/grant/rf1_tilgner/tilgner/transcriptome/scell/oxford_nanopore/mouse/processed/other/) with `python scripts/prepare_cortex.py /tmp/cortex`. The script checks the SHA-256 digest of the first 32 MiB of each archive (256 MiB total). Supply `--archives /path/to/archives` to use local copies instead.

## Five regions and four ages

`al.datasets.mouse_brain()` extends the visual cortex panel with 14 further ONT libraries from the same [Joglekar et al. study](https://doi.org/10.1038/s41593-024-01616-4) and [CC BY 4.0 NeMO dataset](https://assets.nemoarchive.org/dat-jz78f87). The same panel-matching and sampling limitations apply. Across all 22 libraries the result contains 5,582 cells, 5,849 assigned UMIs and 23 transcript models. The loader reuses the original visual cortex files.

The [five-region tutorial](tutorials/18_switch_brain.ipynb) uses the age and sample IDs in [Supplementary Table 3](https://static-content.springer.com/esm/art%3A10.1038%2Fs41593-024-01616-4/MediaObjects/41593_2024_1616_MOESM1_ESM.pdf#page=5). A library is one region from one mouse. The `mouse_id` column combines age and mouse label because the label alone recurs at different ages. P14, P21 and P28 each supply two matched cortex–hippocampus pairs. At P56 only hippocampus, cerebellum and striatum share the same two animals. P56 thalamus and cortex each come from distinct mice. Ages are cross-sectional.

Run `python scripts/prepare_cortex.py /tmp/brain --include-regions` to rebuild from the first 32 MiB of each archive (704 MiB total). The script checks the hashes, applies the original intron-chain matching rules to each prefix and keeps region-specific cell aliases unique. It also accepts `--archives /path/to/archives` for offline use.

## Two E18 mouse brain libraries

Load `al.datasets.mouse_e18("s190")` and `al.datasets.mouse_e18("s951")` separately. Each panel keeps the original SiCeLoRe barcode columns and every transcript row for *Myl6*, *Clta*, *Snap25*, *Bin1*, *Gnas*, *Mbp* and *Pkm*, in source order. The counts in each panel cover just these seven genes.

| Sample | Source matrix | Cells | Transcript IDs | Assigned counts | Cells with zero panel counts |
| --- | --- | ---: | ---: | ---: | ---: |
| s190 | [GSM3748087](https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM3748nnn/GSM3748087/suppl/GSM3748087_190c.isoforms.matrix.txt.gz) | 190 | 27 | 3,502 | 1 |
| s951 | [GSM3748089](https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM3748nnn/GSM3748089/suppl/GSM3748089_951c.isoforms.matrix.txt.gz) | 951 | 34 | 16,130 | 6 |

These panels include all 1,141 cells. The separate [E18 QC example](tutorials/07_quality_control.ipynb) uses the 1,121 cells with a matching cell-type label in the original Allos example and includes the full transcript matrix. Do not compare the panel totals to those library totals.

Thirteen barcode sequences occur in both libraries. Pair the sample name with the original `obs["barcode"]` to identify a cell. The 27 transcript IDs in s190 also occur in s951. The seven additional IDs in s951 account for 35 counts. Restricting the two panels to shared IDs retains 19,597 of 19,632 counts. The bundled GTF matches 12 IDs in each panel.

The [preparation script](../scripts/prepare_e18.py) verifies both source checksums before writing the two count panels. Download the linked matrices into a local directory, then run this command from the checkout with a new output directory.

```bash
python scripts/prepare_e18.py /path/to/GSM3748087_190c.isoforms.matrix.txt.gz /path/to/GSM3748089_951c.isoforms.matrix.txt.gz /tmp/e18_panels
```

### E18 UMAP

`al.datasets.mouse_e18("umap")` pairs 19,568 counts across the seven genes with a precomputed full-library embedding in `obsm["X_umap"]`. The [coordinates](../src/allos/resources/mouse/e18/umap.tsv) use the 1,121 cells with a matching `illumina.ident` in the [original cluster table](../legacy/allos/resources/e18.mouse.clusters.csv). Sample suffixes distinguish repeated barcodes. Check `varm["allos_measured"]` for IDs absent from one input. Use the full libraries for depth normalisation.

The ordered cell types in `.obs["cell_type"]` match the eight labels used by the [E18 comparison](tutorials/17_switch_e18.ipynb). The loader joins them by cell ID together with the original coordinates.

To rebuild the coordinates, set `s190` and `s951` to the two original matrix paths above. Scanpy 1.12.6 and umap-learn 0.6.0 used 1,950 highly variable genes from 12,561 genes. The cell labels only determine inclusion.

```python
import allos as al
import pandas as pd
import scanpy as sc

full = al.concat({"s190": al.io.read_sicelore(s190), "s951": al.io.read_sicelore(s951)})
labels = pd.read_csv("legacy/allos/resources/e18.mouse.clusters.csv", index_col=0)["illumina.ident"]
keys = full.obs["sample"].astype(str) + "_" + full.obs["barcode"]
gene = al.get.gene_counts(full[labels.reindex(keys).notna().to_numpy()])
gene = gene[:, gene.var_names.sort_values()].copy()
gene.X.sort_indices()
sc.pp.normalize_total(gene, target_sum=1e4)
sc.pp.log1p(gene)
sc.pp.highly_variable_genes(gene, flavor="seurat")
sc.pp.pca(gene, n_comps=50, svd_solver="arpack", random_state=0)
sc.pp.neighbors(gene, n_neighbors=15, n_pcs=50, random_state=0)
sc.tl.umap(gene, min_dist=0.5, random_state=0)
xy = pd.DataFrame(gene.obsm["X_umap"], index=gene.obs_names, columns=["UMAP1", "UMAP2"])
xy["cell_type"] = labels.reindex(keys).map({'mature Glutamatergic': 'Mat. glut.', 'Cajal-Retzius': 'Cajal–Retzius', 'immature Glutamatergic': 'Imm. glut.', 'intermediate progenitor': 'Interm. prog.', 'radial glia': 'Radial glia', 'cycling radial glia': 'Cycling RG', 'immature GABAergic': 'Imm. GABA', 'mature GABAergic': 'Mat. GABA'}).to_numpy()
xy.to_csv("umap.tsv", sep="\t", index_label="cell")
```

## Input examples for reader tests

Use each pipeline's own totals as the reference. The same source counts encoded in two layouts should agree exactly. Independent quantifiers may assign molecules differently. See the [reader syntax](migration.md#2-count-input) and [count tutorial](tutorials/03_count_input.ipynb).

| Priority | Source and reference checks |
| --- | --- |
| SiCeLoRe | The CBS1 table has three feature columns including `nbExons`. The [E18 five-gene file](../legacy/allos/resources/mouse/five_genes.tsv.gz) has two. The latter matches [GSM3748087](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSM3748087) and contains 190 cells, 31 transcripts and 5,551 counts. |
| IsoQuant | [Six-model example](../tests/data/isoquant/isoquant.transcript_model_counts.tsv) from the [IsoRefiner simulated chr22 test](https://github.com/rkajitani/IsoRefiner/tree/3a6e242d88d0827755e4be023fa3f5a988d32455/test/isoquant/isoquant_out/isoquant), IsoQuant 3.3.1, [MIT notice](../tests/data/isoquant/LICENSE). Preserve the two novel models. The six counts sum to 399. Keep the three summary rows, including four ambiguous reads, out of the transcript matrix. This is one sample. Tests for grouped counts use synthetic TSV and MEX data. |
| wf-single-cell | The [ONT Jurkat 2_1 example](https://epi2me.nanoporetech.com/sc-gemx-2025.02/) uses a raw transcript MEX. In this example the first feature column contains placeholders and the second contains transcript IDs. Do not infer the feature type from the generic third column. See the local check below. |
| FLAMES | The [test subset](../tests/data/flames/transcript_count.csv.gz) comes from [GSM4681740](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSM4681740), FLAMES 0.1.0, [transcript counts](https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM4681nnn/GSM4681740/suppl/GSM4681740_transcript_count.csv.gz). Keep the first ten genes in input order with exactly three transcripts spanning ENST and ENSG-based novel IDs. Keep the 20 cells with the greatest totals across those rows, breaking ties by input order. Restore input order on both axes. The subset contains 839 counts, including six all-zero rows. |
| bambu | The [SG-NEx A549 example](https://github.com/GoekeLab/bambu/blob/1a47ced261ee51bdd15cbb24484af14137d979d6/inst/extdata/seOutput_SGNex_A549_directRNA_replicate5_run1_chr9_1_1000000.rds) has 105 transcripts and one bulk sample. Its counts assay includes nine fractional estimates. Preserve the values in any future estimated-count mode. The raw integer path must never round them. [Data terms](https://registry.opendata.aws/sgnex/). |

### Optional wf-single-cell check

The ONT and SG-NEx examples are external, with separate CC BY-NC 4.0 terms. No downloads run during tests. For the [ONT data](https://registry.opendata.aws/ont-open-data/), download `matrix.mtx.gz`, `features.tsv.gz` and `barcodes.tsv.gz` from the directory given by `SOURCE` in [prepare_wf.py](../scripts/prepare_wf.py). This is the v2.4.1 raw transcript matrix, with 49,594 features and 1,272 barcodes. Run the command below to check the files and crop the first 32 transcripts and 24 cells. Expect 188 entries and 563 total counts.

```bash
python scripts/prepare_wf.py /path/to/jurkat /tmp/jurkat_tiny
```

### Human GEM-X comparison

[Oxford Nanopore's GEM-X release](https://epi2me.nanoporetech.com/sc-gemx-2025.02/) supplies four libraries, two per cell line. The [optional preparation script](../scripts/prepare_gemx.py) takes one flow cell per library, verifies 13 SHA-256 checksums, reads the raw wf-single-cell transcript matrices and maps gene symbols with [GENCODE v32 via UCSC](https://hgdownload.soe.ucsc.edu/goldenPath/hg38/database/wgEncodeGencodeAttrsV32.txt.gz). The resulting panel retains all 5,578 barcodes, 72 transcripts from 24 genes including *CLTA* and 816,904 counts. The measured transcript sets agree for these genes. **Cell line and chemistry are confounded** because 293T used 3′ v4 and Jurkat used 5′ v3. Use this comparison only to exercise the software. The ONT data stay outside the package under [CC BY-NC 4.0](https://registry.opendata.aws/ont-open-data/).

```bash
python scripts/prepare_gemx.py /tmp/gemx-cache /tmp/gemx.h5ad --download
```

The first run downloads about 94 MB. For offline use, omit `--download` and give a fresh output filename. Alternatively call `al.datasets.human_gemx(cache_dir="gemx-cache", download=True)` once and reuse the cache with `download=False`. The [model builder](../scripts/prepare_gemx_models.py) matches the measured IDs to [GENCODE v32](https://ftp.ebi.ac.uk/pub/databases/gencode/Gencode_human/release_32/gencode.v32.annotation.gff3.gz). It retains the input transcript IDs and records the original versioned IDs separately.

```bash
python scripts/prepare_gemx_models.py /tmp/gemx-cache gencode.v32.annotation.gff3.gz /tmp/gemx.gtf
```

```python
import allos as al

human = al.datasets.human_gemx("/tmp/gemx.h5ad")
qc = al.get.compare_qc(human, groupby="sample")
pb = al.get.pseudobulk(human, "cell_line", replicate="sample")
fig = al.pl.isoform_replicates(pb, "NDUFV3", "cell_line", "sample", top_n=2)
screen = al.tl.switch_search(pb, "cell_line", method="pooled")
fit = al.tl.switch_search(pb, "cell_line", method="pseudobulk", replicate="sample", paired=False)
```

## Human bulk tissues

The [CLTB](gallery.md#cltb-across-tissues) and [TPM2](gallery.md#tpm2-across-tissues) examples use human long-read RNA-seq from [Glinos et al., Nature (2022)](https://doi.org/10.1038/s41586-022-05035-y). Each observation is a bulk sample. The bars divide a transcript’s pooled assigned reads by all assigned reads for its gene in that tissue. Deeper libraries contribute more to the pooled value.

With Allos installed, run the following command once from the repository root. The [preparation script](../scripts/prepare_gtex.py) downloads approximately 80 MB, verifies the three SHA-256 checksums and writes `data/gtex/gtex.h5ad`. It reuses matching local input files and leaves an existing H5AD untouched.

```bash
python scripts/prepare_gtex.py data/gtex
```

- [GTEx v9 long-read counts](https://storage.googleapis.com/adult-gtex/long-read-data/v9/long-read-RNA-seq/quantification_gencode.counts.txt.gz) supply raw transcript read counts.
- [GTEx v10 sample attributes](https://storage.googleapis.com/adult-gtex/annotations/v10/metadata-files/GTEx_Analysis_v10_Annotations_SampleAttributesDS.txt) supply tissue and assay labels matched by exact sample ID.
- [GENCODE v26](https://ftp.ebi.ac.uk/pub/databases/gencode/Gencode_human/release_26/gencode.v26.annotation.gtf.gz) supplies transcript models matched by versioned transcript ID.

The selection retains 49 unsuffixed ONT cDNA samples across eight tissues from 43 donors. Seven tissues have six samples each and the left ventricle has seven. Some donors contributed to multiple tissues. The output contains all 15 quantified transcript models for the two genes, tissue labels and sequential sample names. Donor IDs are omitted. The examples describe selected tissue contrasts and cannot separate changes in cell composition from changes within a cell type.

The data used for the analyses described here were obtained from the [GTEx Portal](https://www.gtexportal.org/home/) on 12/17/26.
