# Allos

Allos links single-cell and spatial transcript counts to exon structures, splice junctions, read coverage and protein annotations. It supports pooled and replicate-aware tests of differential isoform usage.

## Install

From the repository root, create a Python 3.11 environment and install the pinned development build.

```bash
uv venv --python 3.11 .venv
source .venv/bin/activate
uv pip sync requirements-dev.lock
python -c 'import allos; print(allos.__file__)'
```

For a library-only installation in an existing environment, run `python -m pip install .`. For editable development with pip, use `python -m pip install -e '.[dev]'`.

## Try the mouse examples offline

The [mouse walkthrough](tutorial_notebooks/01_mouse.ipynb) combines both examples and a protein plot. The fixtures ship in the wheel. The commands below work without network access.

### Split alignments by cell type

```python
from allos.bam_tracks import split_bam_by_celltype
from allos.datasets import mouse_bam

bam, cells = mouse_bam()
tracks = split_bam_by_celltype(bam, cells, "tracks", bigwig=True)
print(tracks[["cell_type", "n_cells", "reads", "bigwig"]])
```

This creates eight indexed BAMs, eight BigWigs and a manifest. Choose a new or empty output directory for each run. The [track guide](examples/bam_tracks.md) covers barcode matching, normalization and BigWig-only output.

### Plot two spatial isoforms

```python
from allos.atlas_plots import plot_isoform_coordinates
from allos.datasets import mouse_gtf, mouse_spatial
from allos.transcript_data import TranscriptData

adata = mouse_spatial()
models = TranscriptData(str(mouse_gtf()))
ids = list(adata.var_names[adata.var.geneId == "Snap25"])
fig, *_ = plot_isoform_coordinates(
    adata, models, "Snap25", ids, basis="spatial", flip_y=True, layout="strips"
)
fig.savefig("Snap25.svg")
```

## Mouse data

| Access | Contents | Intended use |
| --- | --- | --- |
| `mouse_bam()` | 62 spliced Myl6 alignments from 47 cells across eight cell types, plus an index and barcode table | Routing and aligned-base coverage. Read names and barcodes are replaced. Sequences and qualities are omitted. |
| `mouse_spatial()` | 120 measured brain spots, 19 transcripts across Snap25, Mbp, Clta and Bin1, region labels and spatial coordinates | Spatial plots and raw counts. The subset omits tissue imagery and whole-library totals. |
| `mouse_gtf()` | Ensembl GRCm38 release 102 models for the spatial transcripts, Myl6 and Pkm | Small annotation and exon-layout checks |
| `plot_protein_example("Pkm")` in `allos.protein_plots` | Translations for Pkm and Myl6 with computed mismatch positions | Protein comparisons. Highlighted spans cover the first through last mismatch and can include unchanged residues. |

The five-gene regression table is a small extract of the first mouse count matrix. The full mouse brain matrices download only when requested.

```python
from allos.readers_tests import process_mouse_data

brain = process_mouse_data()
print(brain.shape, brain.obs["cell_type"].value_counts())
```

The loader fetches GEO samples [GSM3748087](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSM3748087) and [GSM3748089](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSM3748089) and joins cell labels by sample and barcode. It caches the matrices in `$XDG_CACHE_HOME/allos` or `~/.cache/allos`. Set `ALLOS_CACHE_DIR` to choose another folder. The small BAM has its own barcode table. Its replacement barcodes cannot be joined to the downloaded matrices.

## Develop

The numbered notebooks in `nbs/` are the source of the Python modules. Edit the appropriate notebook and export from the repository root. Commit the source and generated modules together.

```bash
nbdev-export
MPLBACKEND=Agg python -m pytest -q
nbdev-test --path nbs --n_workers 0
python -m build --no-isolation
python -m twine check --strict dist/*
```

See the [switch search guide](examples/switch_search.md) for the two tests and event classification. The scripts under `benchmarks/` accept local inputs for timing. Generate a self-contained plot gallery with `python examples/transcript_plot_gallery.py --out outputs/gallery`.

The code is licensed under [Apache 2.0](LICENSE).
