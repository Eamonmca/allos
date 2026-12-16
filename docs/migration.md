# Migrating Allos one module at a time

The [original nbdev implementation](../legacy) is a snapshot of [main at 8676711](https://github.com/Eamonmca/allos/tree/8676711ce8d6adb0a43518691a5c830d3510a1a1). It stays outside package discovery, builds and test collection. The active source is [src/allos](../src/allos).

## 1. Datasets

**Implemented.** The three offline loaders retain the original names and return types. Importing `allos as al` makes them available directly through `al.datasets`. The [tests](../tests/test_datasets.py) cover counts, identifier consistency, indexed read access and object independence.

The larger E18 mouse brain example downloads two SiCeLoRe matrices. Its loader depends on the decisions below and remains in the original implementation for now.

## 2. Count input

**Proposal for review.** Start with a generic matrix so a new quantifier needs no dedicated Allos reader. Handle the three priority file layouts with small adapters. Each adapter should call the same checks. See the [example inputs and expected counts](counts.md).

```python
import allos as al

# Proposed calls, one per input type
adata = al.io.from_counts(counts, obs=cells, var=transcripts)
adata = al.io.read_sicelore("sample.tsv.gz", sample="s190")
adata = al.io.read_isoquant("sample.transcript_counts.tsv", sample="sample1")
adata = al.io.read_wf_single_cell("sample.transcript_raw_feature_bc_matrix/")
```

For a long count table with a single record per cell and transcript, a user can build a small matrix in pandas. Only fill absent pairs with zero when the source explicitly omits zero counts. For large inputs, supply a sparse matrix with labelled metadata instead.

```python
assert table["count"].notna().all()
counts = table.pivot(index="cell", columns="transcript_id", values="count").fillna(0)
```

| Decision | Proposed behaviour |
| --- | --- |
| Counts | Place unnormalised transcript counts in sparse `.X`. Require finite, nonnegative, whole values by default. Accept values such as 3.0. Reject fractional estimates with a clear error pending an explicit policy. Never round. TPM, CPM and log expression are outside this input contract. A numeric check alone cannot prove provenance. |
| Axes | Rows represent cells, spots or samples. Columns represent transcripts. Use labelled DataFrame axes to align metadata and require exact label sets. For an unlabelled array or sparse matrix, require indexed `obs` and `var` in matrix order. Never guess orientation. |
| Transcripts | Preserve unique versioned or novel transcript IDs in `.var_names`. Keep gene identifiers separate from symbols. A missing gene map should block operations that require it, while still allowing import. Preserve unassigned counts separately. |
| Samples | Keep barcodes intact. A supplied `sample` populates `.obs["sample"]` without overwriting conflicting metadata. Distinguish biological replicates from libraries. Resolve barcode collisions at concatenation. |
| Existing AnnData | Inspect `.X`, `.layers` and `.raw.X` independently. Use the feature table associated with the chosen matrix. Require an explicit source when more than one count matrix is plausible. |

Test labels, shape, zeros, duplicate IDs, malformed counts, sparse orientation, compressed input and H5AD round trips. Start with the small SiCeLoRe examples, the ungrouped IsoQuant file and ONT MEX. Check grouped IsoQuant separately. Add FLAMES and bambu adapters as needed.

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
