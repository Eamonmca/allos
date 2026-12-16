"""Rebuild the Allos README figures from mouse data with the installed package."""

import argparse
import itertools
import json
import os
import subprocess
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

import matplotlib

if __name__ == "__main__":
    matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pysam
from scipy import sparse

from allos import composed_plots as cp
from allos.atlas_plots import plot_isoform_coordinates, plot_protein_tracks, plot_read_evidence
from allos.datasets import mouse_bam, mouse_gtf, mouse_spatial
from allos.protein_annotations import ProteinAnnotations
from allos.switch_search import SwitchSearch, volcano_grid
from allos.transcript_data import TranscriptData

LABELS = {
    "cycling radial glia": "Cycling RG",
    "radial glia": "Radial glia",
    "intermediate progenitor": "IP",
    "immature Glutamatergic": "Imm. glut.",
    "mature Glutamatergic": "Mat. glut.",
    "immature GABAergic": "Imm. GABA",
    "mature GABAergic": "Mat. GABA",
    "Cajal-Retzius": "Cajal–Retzius",
}
SHORT = dict(
    zip(
        LABELS,
        [
            "Cycling\nRG",
            "Radial\nglia",
            "Interm.\nprog.",
            "Imm.\nglut.",
            "Mat.\nglut.",
            "Imm.\nGABA",
            "Mat.\nGABA",
            "Cajal–\nRetzius",
        ],
    )
)
COLORS = dict(
    zip(
        LABELS,
        ["#68b897", "#298574", "#975995", "#68b9df", "#2776b1", "#f4bd63", "#df752f", "#c46b87"],
    )
)
CONTRASTS = [
    ("cycling radial glia", "radial glia"),
    ("intermediate progenitor", "radial glia"),
    ("immature GABAergic", "mature GABAergic"),
    ("immature Glutamatergic", "mature Glutamatergic"),
]


def top_ids(adata, gene, n=3):
    block = adata[:, adata.var.geneId.eq(gene)]
    totals = np.asarray(block.X.sum(axis=0)).ravel()
    return block.var_names[np.argsort(-totals, kind="stable")[:n]].tolist()


def save(fig, out, stem):
    fig.savefig(out / (stem + ".png"), dpi=240, facecolor="white")
    plt.close(fig)
    print(stem, flush=True)


def volcanoes(results):
    selected = pd.concat(
        [results.loc[results.group_1.eq(g1) & results.group_2.eq(g2)] for g1, g2 in CONTRASTS],
        ignore_index=True,
    )
    assert selected.comparison.nunique() == len(CONTRASTS)
    selected.attrs["comparisons"] = CONTRASTS
    return volcano_grid(
        selected,
        n_cols=4,
        eff_cutoff=0.15,
        fdr_cutoff=0.05,
        top_n=4,
        figsize_per_panel=2.65,
        font_size=10,
        s_bg=16,
        s_sig=33,
        abbrev=LABELS,
        show=False,
    )


def composed(adata, td, out):
    settings = [
        (
            "heatmap_pkm",
            cp.plot_isoform_heatmap_composed,
            "Pkm",
            2.85,
            {"add_gex_band": True, "show_percentages": True},
        ),
        ("dotplot_clta", cp.plot_isoform_dot_composed, "Clta", 3.0, {}),
        ("violin_myl6", cp.plot_isoform_violin_composed, "Myl6", 3.4, {}),
        (
            "stacked_bar_clta",
            cp.plot_isoform_stacked_bar_composed,
            "Clta",
            3.0,
            {"show_percentages": True},
        ),
        (
            "replicates_clta",
            cp.plot_isoform_replicates_composed,
            "Clta",
            3.0,
            {"replicate_col": "batch", "box_overlay": False, "point_size": 4.5},
        ),
    ]
    for name, plot, gene, height, options in settings:
        ids = top_ids(adata, gene, 2)
        fig, selected, groups, *_ = plot(
            transcript_data=td,
            adata=adata,
            gene_id=gene,
            group_col="cell_type",
            transcripts=ids,
            visible_groups=list(LABELS),
            group_labels=SHORT,
            group_color_map=COLORS,
            add_group_color_band=name != "stacked_bar_clta",
            label_rot=0,
            publication=cp.PublicationStyle(
                8.7,
                height,
                font_size=8.5,
                font_family="Liberation Sans",
                panel_bounds=(0.415, 0.84),
            ),
            **options,
        )
        assert list(selected[: len(ids)]) == ids and list(groups) == list(LABELS)
        save(fig, out, name)


def maps(adata, td, out):
    ids = top_ids(adata, "Clta")
    for mode in ("Expression", "Density"):
        fig, *_ = plot_isoform_coordinates(
            adata,
            td,
            "Clta",
            ids,
            basis="X_umap",
            mode=mode,
            layout="strips",
            highlight="differences",
            density_style="surface",
        )
        save(fig, out, "umap_clta" if mode == "Expression" else "density_clta")
    spatial = mouse_spatial()
    fig, *_ = plot_isoform_coordinates(
        spatial,
        td,
        "Clta",
        ids,
        basis="spatial",
        layout="strips",
        flip_y=True,
        highlight="differences",
    )
    save(fig, out, "spatial_clta")


def myl6_coverage():
    bam, cells = mouse_bam()
    td = TranscriptData(str(mouse_gtf()))
    ids = td.get_transcripts_by_gene_name("Myl6")
    exons = {tid: td.arrays(tid)["exons"].tolist() for tid in ids}
    start, end = 128490800, 128493930
    groups = ["radial glia", "mature GABAergic", "mature Glutamatergic"]
    by_group = defaultdict(list)
    tracks = {}
    with pysam.AlignmentFile(str(bam), "rb") as src:
        for read in src.fetch("10", start, end):
            by_group[cells.at[read.get_tag("CB"), "cell_type"]].append(read)
        for group in groups:
            reads = by_group[group]
            depth = np.zeros(end - start, dtype=int)
            for read in reads:
                for left, right in read.get_blocks():
                    depth[max(left - start, 0) : right - start] += 1
            tracks[group] = {"coverage": depth, "junctions": src.find_introns(iter(reads))}

    return plot_read_evidence(
        "Myl6", "10", (start, end), tracks, "Coverage", exons=exons, strand="-", intron_scale=0.30
    )


def myl6_domains(td):
    """Combine the bundled sequence comparison with sequence-matched SMART annotations."""
    # Ensembl overlap/translation/{protein}?feature=protein_feature, 2026-12-16.
    # Only SM00054 hits, in 1-based inclusive amino-acid coordinates. Both Ensembl
    # peptides were checked against the bundled translations by sequence SHA-256.
    features = {
        "ENSMUSP00000128803": (
            "0f99a39d1b50148f76797a257dcd07da0eaab25f2dbaaace7ca53424792972eb",
            [(11, 39), (88, 116), (123, 151)],
        ),
        "ENSMUSP00000151693": (
            "8ba678e4337f266e39dcc2fd00a8f20a57dfe8018da5ca14094a3cdf6e6c9d47",
            [(11, 39), (88, 116)],
        ),
    }
    proteins = ProteinAnnotations.example("Myl6").records(show_candidates=True)
    for rec in proteins.values():
        pid = rec["protein_id"].split(".")[0]
        digest, intervals = features[pid]
        if rec["sequence_sha256"] != digest:
            raise ValueError(f"Refresh the SMART annotations for {pid} before plotting.")
        rec["raw_features"] = [
            {"id": "SM00054", "source": "SMART", "start": start, "end": end}
            for start, end in intervals
        ]
    return plot_protein_tracks(
        td,
        "Myl6",
        dict(sorted(proteins.items())),
        id_prefixes=["SM00054"],
        label_mode="inline",
        publication=cp.PublicationStyle(8.7, 3.2, font_size=8.5, font_family="Liberation Sans"),
    )


def header(td, ids, out):
    """Schematic of three Clta transcripts, with one segment per annotated exon."""
    from matplotlib.patches import Rectangle, Wedge

    fig = plt.figure(figsize=(5.18, 2.26))
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, 518), ylim=(0, 226))
    ax.axis("off")
    # The first four exons follow the arc, with alternative exons on the right.
    for tid, radius, color in zip(ids, [101, 71, 41], ["#41bace", "#4289cb", "#63bc92"]):
        exons = td.arrays(tid)["exons"]
        ends = np.linspace(68, 270, 5)
        ax.add_patch(Wedge((115, 112), radius + 1.5, 72, 270, width=3, fc=color))
        for i, (start, end) in enumerate(itertools.pairwise(ends)):
            ax.add_patch(
                Wedge(
                    (115, 112),
                    radius + 10,
                    start + 3.5,
                    end - 3.5,
                    width=20,
                    fc=color if i or radius != 101 else "#f5ac38",
                )
            )
        y = 112 - radius
        ax.plot([115, 220], [y, y], color=color, lw=2, zorder=0)
        for k in range(len(exons) - 4):
            w = 28 if k == 0 else 21
            ax.add_patch(
                Rectangle((224 - 34 * k - w, y - 9.5), w, 19, fc=[color, "#f5ac38", "#a085cc"][k])
            )
    ax.text(247, 110, "Allos", fontsize=76, family="DejaVu Sans", color="#3277a6", va="center")
    fig.savefig(out / "allos.png", dpi=240, transparent=True)
    plt.close(fig)


def performance(pooled, paired):
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 1.95))
    fig.subplots_adjust(left=0.245, right=0.95, top=0.74, bottom=0.22, wspace=0.28)
    for ax, metric, label in zip(
        axes, ["median_warm_seconds", "rows"], ["Median runtime (s)", "Gene–contrast tests"]
    ):
        values = [pooled[metric], paired[metric]]
        ax.set_title(label, loc="left", fontsize=11, pad=10, color="#243949", weight="medium")
        ax.barh([1, 0], values, height=0.54, color=["#0072b2", "#009e73"])
        ax.set_xlim(0, max(values) * 1.35)
        ax.set_ylim(-0.6, 1.6)
        ax.set_axisbelow(True)
        ax.spines[:].set_visible(False)
        ax.grid(axis="x", color="#e1e6e9", linewidth=0.6)
        ax.tick_params(length=0, labelsize=8, colors="#425465")
        ax.set_yticks([1, 0], ["SwitchSearch", "Paired DiffSplice"] if ax is axes[0] else ["", ""])
        ax.tick_params(axis="y", labelsize=9, pad=7)
        ax.xaxis.set_major_locator(
            matplotlib.ticker.MaxNLocator(5, steps=[1, 2, 5, 10], min_n_ticks=3)
        )
        for y, v in zip([1, 0], values):
            ax.text(
                v + max(values) * 0.04,
                y,
                f"{v:.2f}" if ax is axes[0] else f"{v:,}",
                color="#263b48",
                va="center",
                fontsize=9,
            )
    return fig


def benchmark(adata):
    # Both workflows see only groups with at least 10 cells in each of the two libraries.
    sizes = pd.crosstab(adata.obs.cell_type, adata.obs.batch)
    keep = sizes.index[sizes.min(axis=1) >= 10]
    subset = adata[adata.obs.cell_type.isin(keep)].copy()
    runner = Path(__file__).resolve().parents[1] / "benchmarks" / "switch_search.py"
    env = dict(
        os.environ,
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        NUMBA_NUM_THREADS="1",
    )
    with tempfile.TemporaryDirectory() as folder:
        matrix = Path(folder) / "mouse.h5ad"
        subset.write_h5ad(matrix)
        cmd = [
            sys.executable,
            str(runner),
            str(matrix),
            "--jobs",
            "1",
            "--min-reads",
            "30",
            "--repeats",
            "3",
        ]
        records = []
        for args in ([], ["--replicate", "batch"]):
            result = subprocess.check_output(cmd + args, env=env, text=True)
            data = json.loads(result)
            print(f"{data['rows']:,} gene comparisons in {data['median_warm_seconds']:.2f} s")
            records.append(data)
    return performance(*records)


def embed(adata):
    """Use gene totals for the UMAP and leave the transcript counts untouched."""
    import scanpy as sc

    from allos.preprocessing import get_sot_gene_matrix

    gene = get_sot_gene_matrix(adata)
    assert gene.obs_names.equals(adata.obs_names)
    sc.pp.normalize_total(gene, target_sum=1e4)
    sc.pp.log1p(gene)
    sc.pp.highly_variable_genes(gene, flavor="seurat")
    sc.pp.pca(gene, n_comps=50, svd_solver="arpack", random_state=0)
    sc.pp.neighbors(gene, n_neighbors=15, n_pcs=50, random_state=0)
    sc.tl.umap(gene, min_dist=0.5, random_state=0)
    adata.obsm["X_umap"] = gene.obsm["X_umap"].copy()


def main():
    from allos.readers_tests import process_mouse_data

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("outputs/readme_figs"))
    parser.add_argument("--skip-benchmark", action="store_true")
    args = parser.parse_args()
    out = args.out
    out.mkdir(exist_ok=True, parents=True)
    adata = process_mouse_data()
    td = TranscriptData(str(mouse_gtf()))
    embed(adata)
    adata.X = sparse.csr_matrix(adata.X)
    header(td, top_ids(adata, "Clta"), out)
    screen = SwitchSearch(adata, group_columns="cell_type", n_jobs=1)
    results = screen.find_switches_chi2(return_all=True)
    save(volcanoes(results), out, "volcano")
    composed(adata, td, out)
    maps(adata, td, out)
    save(myl6_coverage(), out, "coverage_myl6")
    save(myl6_domains(td), out, "protein_myl6")
    if not args.skip_benchmark:
        save(benchmark(adata), out, "benchmark")


if __name__ == "__main__":
    main()
