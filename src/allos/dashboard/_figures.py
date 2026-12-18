"""One set of public plotting calls for the dashboard and the Python export."""

from __future__ import annotations

import warnings
from functools import partial
from io import BytesIO
from pathlib import Path
from threading import RLock

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import allos as al

from ._profiles import COHORT, LOCAL, example_call

LOCK = RLock()  # Matplotlib state is process-wide. The datasets and figure bytes are not.
GROUPED = {
    "Heatmap": al.pl.isoform_heatmap,
    "Composition": al.pl.isoform_stacked_bar,
    "Dot plot": al.pl.isoform_dotplot,
    "Violin": al.pl.isoform_violin,
    "Replicates": al.pl.isoform_replicates,
}
MAPS = ["Usage map", "Expression map", "Density map", "Co-detection", "Group map"]
CAPTIONS = {
    "Heatmap": "PSI is the transcript’s share of pooled gene counts in each group. Grey indicates no coverage.",
    "Composition": "Bars show the share of gene counts per transcript. Grey combines the remaining transcripts.",
    "Dot plot": "Colour shows pooled PSI. Dot area shows the fraction of all observations above the PSI threshold.",
    "Violin": "Distributions include zeros. Ticks show raw counts on a log1p scale. Short marks indicate means.",
    "Replicates": "Each point pools one replicate within a group. Missing labels and zero coverage have no estimate.",
    "Single-cell PSI": "Each column represents one observation, ordered by the first transcript’s PSI. Up to 48 are shown per group.",
    "Transcript structure": "Thicker exons mark coding sequence. Adaptive spacing compresses introns.",
    "Proteins": "Models predict protein products. An empty track can also mean that annotations are unavailable.",
    "Usage map": "Colour shows each transcript’s fraction of gene counts. Grey indicates insufficient coverage.",
    "Expression map": "Colour shows transcript counts per observation on a log1p scale.",
    "Density map": "Counts for each transcript sum to one before smoothing. Both maps use the same relative density scale.",
    "Group map": "Each point shows one observation at its original coordinates.",
    "Co-detection": "A transcript is detected when an observation has at least one assigned count.",
    "Read evidence": "Arcs represent spliced alignments. Read counts can differ from assigned transcript counts.",
}


def feature_counts(a, gene, groupby, kind):
    obj = al.get.project_counts(a, kind, gene=gene)
    labels = pd.get_dummies(obj.obs[groupby], dtype=np.int64)
    values = np.asarray(obj.layers["counts"].T @ labels.to_numpy())
    return pd.concat(
        [
            obj.var.reset_index(drop=True),
            pd.DataFrame(values, columns=[f"Count · {s}" for s in labels]),
        ],
        axis=1,
    )


def plot_call(a, ids, opt):
    """Bind the public API parameters once. Never mutate the session's count slice."""
    gene, group, view = opt["gene"], opt["groupby"], opt["view"]
    args = (a, gene, group)
    kw = dict(transcripts=list(ids))
    if opt.get("highlight"):
        kw["highlight"] = True
    if opt.get("scale", "auto") != "auto":
        kw["intron_scale"] = opt["scale"]
    if opt.get("label_exon"):
        kw["label_event"] = "SE"
    if view in GROUPED:
        if view in ("Heatmap", "Composition") and not opt.get("percentages", True):
            kw["show_percentages"] = False
        if view == "Heatmap" and opt.get("gex"):
            kw["add_gex_band"] = opt["depth_column"]
        if view in ("Heatmap", "Dot plot") and opt.get("cmap", "magma") != "magma":
            kw["cmap"] = opt["cmap"]
        if view == "Dot plot":
            kw["psi_threshold"] = opt.get("threshold", 5) / 100
        if view == "Replicates":
            kw["replicate"] = opt["replicate"]
        return partial(GROUPED[view], *args, **kw)
    if view == "Transcript structure":
        return partial(al.pl.transcripts, *args, **kw)
    if view == "Proteins":
        a = a.copy()
        if opt.get("protein_json"):
            al.pp.annotate_proteins(
                a, opt["protein_json"], taxon_id=opt["taxon_id"], overwrite=True
            )
        elif opt["source"] != LOCAL and gene in ("Myl6", "Pkm", "Bin1"):
            ref = al.ProteinAnnotations.example(gene)
            if set(a.var_names).intersection(
                tid for tids in ref.proteins.transcript_ids for tid in tids
            ):
                al.pp.annotate_proteins(a, ref, taxon_id=10090)
        return partial(
            al.pl.proteins,
            a,
            gene,
            group,
            layout=opt.get("protein_layout", "linked"),
            include_candidates=opt.get("candidate_domains", True),
            **kw,
        )
    if view == "Single-cell PSI":
        return partial(al.pl.isoform_cell_heatmap, *args, min_counts=opt.get("min_counts", 1), **kw)
    if view == "Expression bars":
        return partial(
            al.pl.isoform_expression,
            *args,
            replicate=opt.get("replicate") if opt.get("donor_points") else None,
            unit=opt.get("expression_unit", "Counts"),
            library_key=opt.get("depth_column"),
            **kw,
        )
    basis = opt["basis"]
    if view == "Group map":
        return partial(al.pl.group_embedding, a, group, basis=basis)
    if view == "Co-detection":
        return partial(al.pl.isoform_codetection, a, gene, basis=basis, **kw)
    kw.update(basis=basis, layout=opt.get("map_layout", "above"), compact=True)
    if view == "Density map":
        return partial(al.pl.isoform_density, a, gene, **kw)
    if view in ("Usage map", "Expression map"):
        psi = view == "Usage map"
        return partial(
            al.pl.isoform_embedding,
            a,
            gene,
            metric="psi" if psi else "counts",
            min_gene_counts=opt.get("min_counts", 1) if psi else 1,
            **kw,
        )
    raise ValueError(f"Unknown plot {view!r}.")


def _literal(x):
    """Normalise file names and NumPy scalar labels into ordinary Python literals."""
    if isinstance(x, Path):
        return str(x.resolve())
    if isinstance(x, np.generic):
        return x.item()
    if isinstance(x, dict):
        return {_literal(k): _literal(v) for k, v in x.items()}
    if isinstance(x, (tuple, list)):
        return [_literal(v) for v in x]
    return x


def python_code(call, opt):
    """Produce a script from the actual callable, selected IDs, filters and source."""
    source = opt["source"]
    gene, group = opt["gene"], opt["groupby"]
    a, *args = call.args
    kw = call.keywords.copy()
    lines = ["import allos as al", ""]
    demo_reads = opt["view"] == "Read evidence" and source != LOCAL
    if demo_reads:
        lines += [
            "bam, adata = al.datasets.mouse_bam()",
            "models = al.io.read_gtf(al.datasets.mouse_gtf())",
        ]
        del kw["bam"], kw["transcript_data"]
    else:
        if source == LOCAL:
            options = {
                k: opt[k]
                for k in ("layer", "gene_column", "transcript_column", "gtf", "basis")
                if opt.get(k)
            }
            lines.append(f"adata = al.dashboard.read_gene(\n    {opt['data']!r}, {gene!r},")
            lines.extend(f"    {k}={v!r}," for k, v in options.items())
            lines.append(")")
            lines.append(
                f"adata.uns.setdefault('allos', {{}})['observation_unit'] = {opt['unit']!r}"
            )
        else:
            func, params = example_call(source)
            conf = ", ".join(f"{k}={v!r}" for k, v in params.items())
            lines.append(f"adata = al.datasets.{func.__name__}({conf})")
            if source in {"cbs1", "mob"}:
                lines.append('adata = adata[adata.obs["region"] != "Outside"].copy()')
            lines.append(f"adata = adata[:, adata.var['gene_symbol'] == {gene!r}].copy()")
        tests = [
            f"adata.obs[{k!r}].notna() & adata.obs[{k!r}].astype(str).isin({v!r})"
            for k, v in opt.get("filters", {}).items()
            if v
        ]
        if group == COHORT:
            lines.append(f"adata.obs[{group!r}] = 'All'")
        else:
            tests.append(f"adata.obs[{group!r}].notna()")
            if opt.get("groups"):
                tests.append(f"adata.obs[{group!r}].astype(str).isin({opt['groups']!r})")
        if tests:
            lines.append(
                "keep = (\n    " + "\n    & ".join(tests) + "\n)\nadata = adata[keep].copy()"
            )
        if opt["view"] == "Proteins":
            if opt.get("protein_json"):
                lines.append(
                    f"al.pp.annotate_proteins(adata, {opt['protein_json']!r}, taxon_id={opt['taxon_id']}, overwrite=True)"
                )
            elif source != LOCAL and "allos_proteins" in a.varm:
                lines.append(
                    f"al.pp.annotate_proteins(adata, al.ProteinAnnotations.example({gene!r}), taxon_id=10090)"
                )
        lines += ["", f"usage = al.get.isoform_usage(adata, {gene!r}, {group!r})"]
        depth = opt.get("depth_column")
        extra = f", unit='cp10k', library_key={depth!r}" if depth else ""
        lines.append(f"expression = al.get.gene_expression(adata, {gene!r}, {group!r}{extra})")
    arguments = ["adata", *(repr(_literal(i)) for i in args)]
    if demo_reads:
        arguments += ["bam=bam", "transcript_data=models"]
    arguments.extend(f"{k}={_literal(v)!r}" for k, v in kw.items())
    lines += ["", "with al.pl.figure_style():", f"    fig = al.pl.{call.func.__name__}("]
    lines.extend(f"        {v}," for v in arguments)
    lines.append("    )")
    if len(a) > 12000:
        lines.extend(
            [
                "    for ax in fig.axes:",
                "        for artist in ax.collections:",
                "            if len(artist.get_offsets()) > 12000:",
                "                artist.set_rasterized(True)",
            ]
        )
    lines.extend(
        [
            '    fig.savefig("allos.svg", bbox_inches="tight", pad_inches=0.12,',
            "                dpi=min(240, 4200 / max(fig.get_size_inches())))",
            "",
        ]
    )
    return "\n".join(lines)


def render(call, fmt="svg"):
    """Serialise only the requested format. SVG previews retain editable text."""
    with LOCK, warnings.catch_warnings(record=True) as messages, al.pl.figure_style():
        initial = set(plt.get_fignums())
        try:
            fig = call()
            if fmt == "svg":
                # Keep labels and tracks vector while avoiding huge scatter SVGs.
                for ax in fig.axes:
                    for artist in ax.collections:
                        if len(artist.get_offsets()) > 12000:
                            artist.set_rasterized(True)
            buf = BytesIO()
            args = (
                {"metadata": {"Date": None}}
                if fmt == "svg"
                else {"pil_kwargs": {"compress_level": 2}}
            )
            fig.savefig(
                buf,
                format=fmt,
                bbox_inches="tight",
                pad_inches=0.12,
                dpi=min(240, 4200 / max(fig.get_size_inches())),
                facecolor="white",
                **args,
            )
            notes = list(
                dict.fromkeys(
                    str(m.message)
                    for m in messages
                    if issubclass(m.category, UserWarning) and "Arial" not in str(m.message)
                )
            )
            return buf.getvalue(), notes
        finally:
            for n in set(plt.get_fignums()).difference(initial):
                plt.close(n)
