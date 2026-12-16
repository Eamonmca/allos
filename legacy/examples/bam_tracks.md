# Cell-type BAMs and BigWig coverage

`allos.bam_tracks` routes reads by barcode using the observation index or a column in an AnnData object or pandas DataFrame. For the offline mouse example, the table is already indexed by barcode.

```python
from pathlib import Path
from allos.bam_tracks import bam_to_bigwig, split_bam_by_celltype
from allos.datasets import mouse_bam

bam, cells = mouse_bam()
out = Path("tracks")
rows = split_bam_by_celltype(bam, cells, out, bigwig=True)
print(rows[["sample", "cell_type", "n_cells", "reads", "coverage_reads"]])
print(out / rows.iloc[0].bigwig)

pooled = bam_to_bigwig(bam, "pooled.bw")
```

Use a new or empty directory. Paths in the returned table and `manifest.tsv` are relative to that directory. Each row represents one sample and group. `sample_reads`, `missing_tag` and `unmatched` are sample-level counts repeated on each group row. Sum `reads` to count routed alignments. The split BAMs retain all matching records. Coverage filters apply only to BigWigs.

## Barcodes and samples

The default tag is `CB`. Select another tag with `barcode_tag="BC"`. With multiple libraries, pass a mapping from sample IDs to distinct BAM paths, and identify the metadata columns with `sample_col`, `barcode_col` and `group_col`. Barcodes are matched within each sample. `strip_suffix=True` removes a final dash followed by digits on both sides. Duplicate normalized keys within a sample raise an error. Verify that every input library uses the expected barcode convention.

```python
paths = {"s190": bam}
counts = split_bam_by_celltype(
    paths, cells, "tracks-normalized",
    barcode_col="barcode", barcode_tag="BC", sample_col="sample",
    group_col="cell_type", bigwig=True, write_bam=False,
    normalization="per_1000_cells",
)
```

## Coverage and resource use

* `raw` counts aligned bases at single-base resolution. Skipped introns and deletions add no depth. Gaps without signal are omitted from the BigWig. Readers may return NaN for these positions.
* `per_1000_cells` multiplies raw depth by 1,000 divided by the number of labelled cells in the group, including cells without a read. For a standalone BAM supply `n_cells`.
* Both native modes exclude unmapped, secondary, supplementary, duplicate-flagged and QC-failed reads by default. Change `min_mapq` or the SAM bit mask `exclude_flags` as needed.
* `RPKM` calls the optional deepTools `bamCoverage` executable on PATH. It defaults to 10-base bins, MAPQ 10 and positional duplicate removal. This mode needs indexed splits and may create temporary BAMs even with `write_bam=False`.

Coordinate-sorted BAMs stream directly. Inputs without a coordinate-sorted header are sorted once in temporary storage. Use `sort=True` for an incorrectly labelled input. The default `compression_level=1` favours speed. Increase it to reduce BAM size. Native BigWig-only mode skips writing split BAMs. Select a subset with `groups` to limit open files for very wide annotations.
