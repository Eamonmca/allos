"""Time the public plotting calls and verify their PSI against raw transcript counts."""

import argparse
import gc
import io
import json
import platform
import statistics
import sys
import time
from importlib.metadata import version
from pathlib import Path

import anndata as ad
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from allos.composed_plots import (
    PublicationStyle,
    plot_isoform_heatmap_composed,
    plot_isoform_replicates_composed,
)
from allos.transcript_data import TranscriptData


def check_counts(adata, gene, ids, groups, values, args, replicate):
    """Pool raw numerator and whole-gene denominator by the actual sample IDs."""
    matrix = adata.X if args.layer is None else adata.layers[args.layer]
    members = adata.var[args.gene_col].eq(gene).fillna(False).to_numpy(dtype=bool)
    denominator = np.asarray(matrix[:, members].sum(axis=1, dtype=np.float64)).ravel()
    numerator = matrix[:, adata.var_names.get_indexer(ids)]
    checked = 0
    for j, group in enumerate(groups):
        member = adata.obs[args.group_col].eq(group).to_numpy()
        samples = adata.obs.loc[member, args.replicate_col].unique().tolist() if replicate else [None]
        if replicate:
            assert samples == values.replicates[group]
        for k, sample in enumerate(samples):
            mask = member & adata.obs[args.replicate_col].eq(sample).to_numpy() if replicate else member
            total = denominator[mask].sum(dtype=np.float64)
            sums = np.asarray(numerator[mask].sum(axis=0, dtype=np.float64)).ravel()
            expected = sums / total if total else np.full(len(ids), np.nan)
            actual = [values[i, j][k] for i in range(len(ids))] if replicate else values[:, j]
            np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12, equal_nan=True)
            checked += len(ids)
    return checked


def run(args):
    started = time.perf_counter()
    adata = ad.read_h5ad(args.h5ad)
    loaded = time.perf_counter()
    annotation = TranscriptData(str(args.gtf))
    indexed = time.perf_counter()
    matrix = adata.X if args.layer is None else adata.layers[args.layer]
    result = dict(
        gene=args.gene,
        shape=list(adata.shape),
        matrix=type(matrix).__name__,
        count_source=args.layer or "X",
        repeat=args.repeat,
        warmups=1,
        export_format=args.format,
        defer_draw=args.defer_draw,
        export_dpi=args.dpi,
        python=platform.python_version(),
        system=platform.system(),
        versions={p: version(p) for p in ("allos", "anndata", "numpy", "matplotlib", "scipy")},
        h5ad_read_s=loaded - started,
        gtf_index_s=indexed - loaded,
        panels={},
    )
    for name, function, extra in [
        ("pooled", plot_isoform_heatmap_composed, {}),
        ("replicates", plot_isoform_replicates_composed, {"replicate_col": args.replicate_col}),
    ]:
        draw, export = [], []
        for trial in range(args.repeat + 1):
            gc.collect()
            start = time.perf_counter()
            fig, ids, groups, values = function(
                adata=adata,
                transcript_data=annotation,
                gene_id=args.gene,
                gene_col=args.gene_col,
                group_col=args.group_col,
                layer=args.layer,
                transcripts=args.transcripts,
                publication=PublicationStyle(
                    8, 2.5 + 0.85 * len(args.transcripts), appearance="fine-line", defer_draw=args.defer_draw
                ),
                label_rot="auto",
                **extra,
            )
            try:
                rendered = time.perf_counter()
                with io.BytesIO() as output:
                    save = {"format": args.format}
                    if args.dpi is not None:
                        save["dpi"] = args.dpi
                    if args.format == "png":
                        save["pil_kwargs"] = {"compress_level": args.png_compression}
                    fig.savefig(output, **save)
                    exported = time.perf_counter()
                    assert output.tell() > 0
                assert ids == args.transcripts
                checked = check_counts(adata, args.gene, ids, groups, values, args, name == "replicates")
                if trial:
                    draw.append(rendered - start)
                    export.append(exported - rendered)
            finally:
                plt.close(fig)
        total = [a + b for a, b in zip(draw, export)]
        result["panels"][name] = {
            "groups": len(groups),
            "transcript_ids": ids,
            "psi_values_checked": checked,
            "render_s": draw,
            "median_render_s": statistics.median(draw),
            args.format + "_s": export,
            "median_" + args.format + "_s": statistics.median(export),
            "total_s": total,
            "median_total_s": statistics.median(total),
        }
        if args.format == "png":
            result["png_compression"] = args.png_compression
    if sys.platform in ("linux", "darwin"):
        import resource

        scale = 1024**2 if sys.platform == "darwin" else 1024
        result["whole_process_peak_rss_mib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / scale
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("h5ad", "gtf", "gene", "group-col", "replicate-col", "output"):
        parser.add_argument("--" + arg, required=True)
    parser.add_argument("--transcripts", nargs="+", required=True)
    parser.add_argument("--gene-col", default="geneId")
    parser.add_argument("--layer")
    parser.add_argument("--repeat", type=int, default=5)
    parser.add_argument("--format", choices=("svg", "png", "pdf"), default="svg")
    parser.add_argument("--dpi", type=int, help="Export DPI (Matplotlib default if omitted)")
    parser.add_argument("--defer-draw", action="store_true", help="Render the figure at export")
    parser.add_argument("--png-compression", type=int, choices=range(10), default=6)
    args = parser.parse_args()
    if args.dpi is not None and args.dpi < 1:
        parser.error("--dpi must be positive")
    if args.repeat < 1:
        parser.error("--repeat must be positive")
    Path(args.output).write_text(json.dumps(run(args), indent=2) + "\n")
