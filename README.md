# Allos

Isoform-resolved single-cell and spatial transcriptomics with AnnData.

This development branch moves Allos to ordinary Python modules, one workflow at a time. The first module provides offline mouse datasets. For the complete analysis and plotting toolkit, use [main](https://github.com/Eamonmca/allos/tree/main).

## Try the datasets

From a checkout of the `scverse` branch, install Allos in a fresh environment with Python 3.10 or later.

```bash
python -m pip install .
```

```python
import allos as al

adata = al.datasets.mouse_spatial()
gtf = al.datasets.mouse_gtf()
bam, cells = al.datasets.mouse_bam()

print(adata.shape)  # (120, 19)
print(adata.var["geneId"].unique())
print(cells["cell_type"].value_counts())
```

The [first tutorial](docs/tutorials/01_datasets.ipynb) walks through the counts, spot coordinates, annotation and alignment metadata. All three examples ship in the wheel and work without a network connection.

| Function | Returns | Contents |
| --- | --- | --- |
| `al.datasets.mouse_spatial()` | `AnnData` | 120 spots × 19 transcripts. Raw counts in `.X` and coordinates in `.obsm["spatial"]`. |
| `al.datasets.mouse_gtf()` | `Path` | Six genes covering the spatial example plus *Myl6* and *Pkm*. |
| `al.datasets.mouse_bam()` | `tuple[Path, DataFrame]` | Indexed *Myl6* alignments and 47 cell labels keyed by the CB barcode. The reads omit sequence and quality fields. |

The spatial and alignment examples come from separate measurements. The spatial transcript IDs include their versions. The spatial file retains its original `geneId` and `transcriptId` columns, with gene symbols in `geneId`.

## Spatial isoform counts

```python
section = al.datasets.mouse_spatial(full_section=True)
print(section.shape)  # (2560, 50)
print(section.X.sum())  # 80679
```

The [spatial tutorial](docs/tutorials/02_spatial_counts.ipynb) maps two transcripts each for *Myl6*, *Clta* and *Snap25*. Install the plotting dependencies with `python -m pip install ".[tutorials]"`. The [seven-gene subset](docs/counts.md) retains all 2,560 tissue spots from the CBS1 section of [Lebrigand et al. (2023)](https://doi.org/10.1093/nar/gkad169). Counts without a transcript assignment are available separately in `section.obsm["unassigned"]`.

## Development

Edit [src/allos](src/allos) and keep examples in [docs/tutorials](docs/tutorials). Each tutorial imports the installed package. The [migration guide](docs/migration.md) tracks which modules have moved and what to review next.

```bash
python -m pip install -e ".[test,tutorials,dev]"
python -m pytest -q
ruff check src tests
ruff format --check src tests
python -m build
```

The test workflow builds a source distribution and then a wheel. It installs the wheel and runs [pytest](tests) and the tutorial notebooks against the installed files.

## Citation

McAndrew E., Diamant A., Barbry P., Vassaux G., Lebrigand K. (2026). [Allos: an integrated Python toolkit for isoform-level single-cell and spatial in-situ transcriptomics](https://www.biorxiv.org/content/10.64898/2026.03.24.713944v1). bioRxiv.

[Apache License 2.0](LICENSE)
