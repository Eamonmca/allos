# Count data for Allos

## A complete mouse brain section for seven genes

Run `al.datasets.mouse_spatial(full_section=True)` for the [spatial tutorial](tutorials/02_spatial_counts.ipynb). The two compressed inputs total 82,504 bytes. Keeping the full spot grid lets us draw each measured position without interpolation.

The CBS1 section is from [Lebrigand et al. (2023), *The spatial landscape of gene expression isoforms in tissue sections*](https://doi.org/10.1093/nar/gkad169), [GSE153859](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE153859). The Nanopore measurements supply the isoform counts. The paired Visium file supplies positions only.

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
