# Allos transcript explorer

Explore isoform usage in a browser and take the same analysis into Python. Start with one of five mouse examples or open a local transcript-level AnnData file. Streamlit is an optional dependency.

## Install and launch

Use Python 3.11–3.13 in a virtual environment. For this review branch, run

```bash
python -m pip install "allos[dashboard] @ git+https://github.com/Eamonmca/allos.git@dashboard"
allos dashboard
```

Open [127.0.0.1:8501](http://127.0.0.1:8501) on the same machine. Stop with Ctrl+C. Use `--port 8502` if another session is running. The app binds to loopback and accepts paths on that machine. Keep it private. Anyone using the app can request files readable by the process.

## Try a mouse example

The example panels ship with Allos. They cover a small selection of genes. Select **Dataset** in the sidebar or launch with `allos dashboard --example cortex`.

| Example | First view | What to look for |
| --- | --- | --- |
| `e18` | *Clta* heatmap | Compare radial glia with mature glutamatergic neurons. Switch to **Replicates** to inspect each library. |
| `cortex` | *Myl6* replicates | Compare variation within and between cell classes. |
| `cbs1` | *Myl6* density | Compare the spatial distributions of two transcripts across a coronal section. |
| `mob` | *Plp1* usage | Use the expression map to check coverage where PSI is missing. |
| `brain` | *Bin1* heatmap | Try the protein view to relate exon changes to predicted products. |

**Top transcripts** starts at two. Use **Options** to pin transcript IDs in your preferred order, change intron spacing or highlight exon differences. Views depend on the available coordinates, annotations and replicate labels. For a table of exon differences, select **Events** below the plot.

## Bring your own data

Select **Open H5AD**, enter paths on the machine running Allos and choose **Open dataset**. You can also pass a path directly.

```bash
allos dashboard transcripts.h5ad --gtf models.gtf.gz \
  --layer counts --gene-column gene_name --groupby cell_type --replicate donor
```

Omit flags you do not need. For older files with symbols stored in `gene_id` and counts in `.X`, use

```bash
allos dashboard legacy.h5ad --layer X --gene-column gene_id --gene Myl6
```

Check **Data settings** and **Preview .var** before interpreting a new file.

| Input | Expected contents |
| --- | --- |
| Matrix | Observations × transcripts. Use raw, nonnegative whole counts. The app looks for `layers["counts"]`, then `layers["raw_counts"]`, then `.X`. Check the choice even if the data look integer-valued. |
| Transcript IDs | Unique `.var_names` or a column supplied with `--transcript-column`. |
| Gene grouping | A symbol column such as `gene_symbol` or `gene_name`. A separate stable `gene_id` helps resolve shared symbols. The menu can also use Ensembl gene IDs when names are missing. |
| Metadata | Unique observation IDs. Choose a grouping and optionally a biological replicate in `.obs`. Fields with up to 500 labels are offered. **All observations** pools the current cohort. |
| Structures | Stored Allos models or an optional matching GTF, plain or gzip. An external GTF takes priority. Check transcript versions if models are missing. |
| Maps | Optional coordinates in `.obsm`, such as `X_umap` or `spatial`. Choose the coordinate key in the sidebar. |

### Compare groups

Choose **Group by**, then tick groups on or off in the sidebar. The numbers next to each group count observations after metadata filters, regardless of which gene is displayed. Hover over a row and click **Only** to start with one group. Tick a second one to compare them. **Show all** restores every group while keeping your metadata filters.

For long lists, type in **Find groups** or open **Choose groups**. The larger table shows observation counts and, when available, the number of distinct replicates. Search, select matches, or invert the selection. **Apply selection** updates the plot once. **Cancel** discards your draft.

Under **Additional filters**, choose one or more metadata columns and labels. Labels within one column are alternatives. Observations must match every filtered column and have a group label. A group with zero matches stays selected so it can reappear when you change the filter. **Clear filters** restores the full labelled cohort. Choosing a **Replicate** enables the replicate plot and table. Observations without a replicate label still contribute to pooled counts.

### Read the numbers

- **GEX** shows mean gene expression for each selected group. Bars are scaled to the largest mean in the current selection. **Detected** is the percentage of observations with at least one count for the gene. Both include hidden transcripts. Choose **GEX** below the plot to download the group totals, means and detection fractions as CSV.
- The default is raw counts per cell, spot or sample. Select **Options → Full library size** to use an original full-library count column for CP10k. Allos normalises each observation before averaging. Empty libraries contribute to detection and raw averages, but have no CP10k value. Providing library totals also enables the heatmap expression band and CPM bars.
- Pooled PSI is the transcript count divided by all assigned counts for that gene in a group. Hiding transcripts leaves the denominator intact. Zero coverage gives missing PSI. The small colour strip in the summary shows the pooled count share of each selected transcript across the cohort, with other transcripts in grey.
- **Usage** and **Replicates** display percentages. Their CSV exports use fractions from 0 to 1 and include transcripts outside the displayed selection.
- **Junctions** and **Exons** project transcript assignments onto annotated features. For observed support, use **Read evidence** with a matching indexed BAM and barcode mapping. BigWig tracks show precomputed depth. The bundled *Myl6* read example uses its own E18 BAM and cell labels, independently of the selected atlas filters.

## Take the analysis into Python

**Python** shows the actual Allos plotting call and the data preparation needed to reproduce the view. Download the script or copy it to a notebook. The script writes `allos.svg` in the working directory. **SVG** keeps labels editable and **PNG** renders a bitmap on demand.

From Python, launch a path or an AnnData object.

```python
import allos as al

adata = al.datasets.mouse_e18("umap", annotate=True)
al.dashboard.launch(adata, gene="Clta", groupby="cell_type", replicate="sample")
```

The call blocks until stopped. In-memory objects use a temporary H5AD that is removed on exit. For reusable profiles or scripts, launch from a saved file. Backed AnnData uses the file on disk, excluding unsaved edits.

For programmatic access without starting Streamlit, read one gene and use the standard Allos API.

```python
import allos as al

gene = al.dashboard.read_gene(
    "transcripts.h5ad", "Myl6", layer="counts", gene_column="gene_name",
    gtf="models.gtf.gz",
)
expression = al.get.gene_expression(gene, "Myl6", "cell_type")
usage = al.get.isoform_usage(gene, "Myl6", "cell_type")
fig = al.pl.isoform_heatmap(gene, "Myl6", "cell_type", top_n=2)
```

The individual observation heatmap, expression bars and co-detection map are also available directly as `al.pl.isoform_cell_heatmap`, `al.pl.isoform_expression` and `al.pl.isoform_codetection`.

## Reopen a session

**Save profile** downloads JSON with the source, gene, metadata selections and display options. Use `allos dashboard --manifest Clta_profile.json` to reopen it. Relative paths in a profile resolve from the profile's directory. BAM and BigWig inputs are entered again in the read view. Profiles and Python exports may contain private paths and group labels. Review them before sharing.

Allos opens H5AD files read-only, loads metadata and reads counts for one gene at a time. CSC files support direct column reads. For CSR files each new gene requires scanning the sparse column indices in bounded blocks. Recent previews are held in the browser session's server-side memory. The first lookup in a large GTF builds a reusable annotation index under `.allos-cache/gtf` in the launch directory. Set `ALLOS_GTF_CACHE` to choose another writable location.
