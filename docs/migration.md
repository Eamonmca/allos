# Migrating Allos one module at a time

The [original nbdev implementation](../legacy) is a snapshot of [main at 8676711](https://github.com/Eamonmca/allos/tree/8676711ce8d6adb0a43518691a5c830d3510a1a1). It stays outside package discovery, builds and test collection. The active source is [src/allos](../src/allos).

## 1. Datasets

**Implemented.** The three offline loaders retain the original names and return types. Importing `allos as al` makes them available directly through `al.datasets`. The [tests](../tests/test_datasets.py) cover counts, identifier consistency, indexed read access and object independence.

The larger E18 mouse brain example downloads two SiCeLoRe matrices. Its loader depends on the decisions below and remains in the original implementation for now.

## 2. SiCeLoRe input

**Proposal for review.** Start with one count matrix. A separate step will handle multiple libraries and recover the full E18 walkthrough.

```python
import allos as al

adata = al.io.read_sicelore("sample.tsv.gz", sample="s190")
```

| Decision | Proposed behaviour |
| --- | --- |
| Feature identity | Preserve versioned transcript IDs as `.var_names` when reading a single file. Detect duplicate IDs before combining libraries. |
| Gene mapping | Distinguish gene identifiers from gene symbols. The E18 input column called `geneId` contains symbols. Preserve the source field until we agree on the mapping. |
| Cell identity | Keep the original barcode and sample in separate `.obs` columns. Resolve repeated barcodes by sample when combining files. |
| Counts | Return sparse raw counts by default. Check for negative, nonfinite or nonnumeric counts and test the policy for undefined transcripts. |

Compare the reader with the original on the bundled five-gene matrix and on the two E18 libraries. Check exact counts, cell labels, feature order, compressed input and an H5AD round trip. Keep test runs independent of remote downloads.

## Later modules

The review order follows dependencies. These names are proposals.

| Step | Current code | Design question |
| --- | --- | --- |
| 3. Concatenation and E18 example | `readers_tests` | How should repeated barcodes and conflicting transcript annotations be handled? |
| 4. Annotation | `transcript_data` | Which queries need a reference object, and which metadata should travel with AnnData? |
| 5. Preprocessing | `preprocessing` | Which operations modify AnnData and which return a new object? |
| 6. Usage and switching | `quant_plots`, `switch_search`, `diu_events` | How should `get` and `tl` expose estimates and preserve the distinction between pooled and replicate-aware tests? |
| 7. Junctions and read evidence | `junctions`, `bam_tracks`, `coverage_plots` | Which operations read a locus, and which write a file or store? |
| 8. Protein annotations | `protein_data`, `protein_annotations` | How do we retain reference identity and evidence provenance? |
| 9. Plotting | `transcript_plots`, `composed_plots`, `atlas_plots`, `coord_plots`, `protein_plots`, `visuals`, `color_palette` | Which plotting calls belong in `pl`, with consistent labels, grouping, colours and return types? |

For each step, agree on the public call and return value, record the old behaviour in tests, implement the change and document deliberate differences. Run the tests on the installed wheel and keep the tutorial executable.
