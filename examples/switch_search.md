# SwitchSearch

Use one raw transcript-count matrix, one row per cell and one column per unique transcript. Set `gene_col` to a locus identifier if symbols map to several loci. `count_layer=None` selects `.X`. The two functions accept the same group labels, ordered comparison pairs and output levels.

## Run both tests

```python
from allos.switch_search import (
    SwitchSearch, pseudobulk_diff_splice, volcano_grid,
    plot_pairwise_switch_triangles,
)
from allos.transcript_data import TranscriptData
from allos.diu_events import interpret_switches

options = dict(output_level="transcript", return_all=True, n_jobs=2)
screen = SwitchSearch(adata, group_columns="cell_type", count_layer="counts")
pooled = screen.find_switches_chi2(**options)
paired = pseudobulk_diff_splice(
    adata, group_columns="cell_type", replicate_col="donor",
    count_layer="counts", paired=True, psi_mode="replicate", **options
)

for table in (pooled, paired):
    fig = volcano_grid(table, show=False)

fig, axes, counts = plot_pairwise_switch_triangles(
    {"Pooled counts": pooled, "Paired donors": paired},
    effect_col="delta_pi", effect_cutoff=0.10, fdr_cutoff=0.05, show=False,
)
fig.savefig("switches.svg")
```

The pooled screen is exploratory. Its default rule retains transcripts with at least 30 reads in **either** group, keeping complete switches. It pools low-support counts into one residual category and requires at least two supported transcripts. The default `method="auto"` uses a Pearson test for tables whose expected counts are all at least five and a two-sided Fisher test otherwise. For wider than 2 × 2 tables, Fisher uses fixed-margin Monte Carlo sampling ordered by table probability. With 2,000 draws the lowest possible estimate is 1/2,001. Larger `n_sim` improves resolution at additional cost. See [SciPy’s Fisher definition](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.fisher_exact.html). Set `method="chi2"` to skip tables below the expected-count threshold. `support="both"` reproduces the older strict per-arm read filter and excludes the residual column from the test.

The replicate test aggregates counts per group and biological replicate before fitting edgePython’s quasi-likelihood model. For group versus rest, each donor contributes at most one combined rest sample. The model filters transcripts within each contrast. It uses the retained samples’ full library sizes. Use `paired=True` for repeated donors and `paired=False` for independent donors. The default `paired=None` blocks shared IDs and retains complete pairs when IDs overlap. Check the returned replicate counts. Contrasts below `min_replicates` in either arm are skipped with a warning. A donor identifier must represent the same biological replicate across groups. Covariates must be constant within each pseudobulk sample and independent of the other design columns.

## Read the results

| Field | Interpretation |
|---|---|
| `stat`, `p_value`, `adj_pval` | Gene statistic, gene p-value and BH FDR across all eligible genes and contrasts in this call. For Fisher rows, `stat` reports descriptive Pearson χ². |
| `delta_pi` | Largest combined absolute shift of up to two isoforms moving in the same direction. Ranges from 0 to 1. |
| `max_delta`, `max_delta_transcript` | Largest individual signed PSI shift and its transcript. Ties use the original transcript order. |
| `dominance_switch` | Different uniquely leading transcripts in the two groups, both supported. Differential usage can occur without a change of leader. |
| `avg_psi_group1`, `avg_psi_group2`, `delta_psi` | Full-gene transcript fractions and their signed difference, group 1 minus group 2. |
| `tested`, `transcript_p_value`, `transcript_adj_pval` | Support in the test and separate transcript evidence where available. Pooled tests have gene-level inference only. |

Use `output_level="gene"` for a compact table. The transcript view repeats each gene test for all its isoforms, including those outside the model. `adj_pval` now always means **gene FDR**. Code previously reading transcript FDR from the replicate table should use `transcript_adj_pval`. The two levels are adjusted separately before filtering. The default filter retains significant genes and all their transcripts. Use `return_all=True` to keep the tested background. The same plotting helpers accept either view.

Δπ follows the [same-direction isoform definition](https://www.nature.com/articles/s41593-024-01616-4). In the manuscript view, the distance from zero is Δπ. The sign follows the largest individual ΔPSI, group 1 minus group 2. Transcript order resolves ties. This sign describes usage of the leading transcript. It does not indicate upregulation or downregulation of the gene. The stored `delta_pi` stays unsigned.

## Match volcanoes to triangles

`volcano_grid` draws comparisons in analysis order and uses the full vertical range by default. Each panel shows the number of genes passing both cutoffs. The orange points and the matching triangle cell count the same genes. A dash denotes an unavailable comparison and zero means that the comparison ran and had no hits. Compare denominators before comparing hit counts.

```python
pairs = list(paired.attrs["tested_pairs"])[:4]
chosen = paired[paired.set_index(["group_1", "group_2"]).index.isin(pairs)]
fig = volcano_grid(chosen, n_cols=4, eff_cutoff=0.15, show=False)
fig.savefig("volcanoes.pdf")
fig, axes, counts = plot_pairwise_switch_triangles(
    {"Pooled counts": pooled, "Paired donors": paired},
    highlight_pairs=pairs, effect_cutoff=0.15, show=False,
)
fig.savefig("pairwise.svg")
```

- Set `share_x=True` to compare effect sizes on a common axis. Set `max_log_fdr=32` to mark very small FDRs with upward triangles. The cap only affects display.
- Use `effect_col="delta_pi"` for the stored magnitudes or `effect_col="max_delta"` to apply the cutoff to one transcript. The latter can change which genes pass. Tables without directions keep the supplied signs.
- Set `share_labels=False` to repeat group names on each triangle. Supply the same `abbrev` mapping to both functions for short display names. Use original names in `highlight_pairs`.
- Matrix tiles and labels remain editable in SVG and PDF. Background points are rasterised by default. Set `rasterized=False` for fully vector volcanoes.

Both tests default to pooled PSI. The exploratory option `psi_mode="cell"` averages defined cellular PSI. The model option `psi_mode="replicate"` weights each expressing replicate equally. Changing the estimator changes the reported effects only. A gene with zero counts has undefined PSI.

## Prioritise event classes

```python
td = TranscriptData("matching_annotation.gtf.gz", cache_dir=".annotation")
events = interpret_switches(td, paired, min_delta_pi=0.10, min_delta_psi=0.01)
events.plot(metric="fraction")
events.plot(metric="median_shift")
skipping = events.for_class("SE")
if len(skipping):
    evidence = events.for_gene(skipping.iloc[0].gene_id)
events.classes.to_csv("event-classes.csv", index=False)
events.events.to_csv("structural-evidence.csv", index=False)
```

`events.switches` reports the dominant class for each gene and contrast. `MIXED` means several classes tied for the greatest allocated shift. Pass the original gene table for a quick leading-pair interpretation. Pass complete transcript rows for proportional assignment. In the latter mode, each opposing pair gets the product of its gain and loss divided by the larger retained total. This conserves the smaller total. A pair with several structural differences splits its contribution equally. The unpaired remainder and missing annotations remain visible. For a table of pairings, inspect `events.pairs`. Gain means higher usage in group 2.

`events.classes` reports unique genes, distinct structural events, summed shift, median per-gene shift and fraction of the comparison’s shift. To compare figures, reuse `event_order` and `vmax` on both plots. Use `n_genes` for frequency and `median_shift` for typical magnitude in percentage points. Genes can support several classes. Event weights are descriptive allocations, and gene FDR stays attached to the source test. Inspect junctions or reads before claiming a specific splicing mechanism. Annotated 5′ and 3′ differences alone cannot establish precise initiation or termination sites.
