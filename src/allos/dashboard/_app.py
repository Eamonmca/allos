"""Allos transcript explorer. Start with `allos dashboard`."""

import json
import os
import re
import warnings
from html import escape
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

import allos as al
from allos.dashboard import _reads as reads
from allos.dashboard._data import _UNNAMED
from allos.dashboard._figures import (
    CAPTIONS,
    GROUPED,
    MAPS,
    feature_counts,
    plot_call,
    python_code,
    render,
)
from allos.dashboard._profiles import LOCAL
from allos.dashboard._workspace import (
    choice,
    cohort,
    gene_data,
    init,
    open_file,
    pretty,
    signature,
    token,
)
from allos.pl._style import ISOFORM_COLORS, OTHER

ASSETS = Path(__file__).parent
LOGO = (ASSETS / "allos.svg").read_text(encoding="utf-8")
STYLE = (ASSETS / "style.css").read_text(encoding="utf-8")


def _expression(a, opt, notes):
    """Use the same cohort, complete transcript denominator and group order as PSI."""
    args = (a, opt["gene"], opt["groupby"])
    with warnings.catch_warnings(record=True) as captured:
        if opt.get("depth_column"):
            try:
                table = al.get.gene_expression(*args, unit="cp10k", library_key=opt["depth_column"])
            except ValueError as exc:
                st.warning(f"Showing raw counts. {exc}")
                opt.pop("depth_column")
                opt.pop("gex", None)
                opt.pop("expression_unit", None)
        if not opt.get("depth_column"):
            table = al.get.gene_expression(*args)
    notes.extend(str(w.message) for w in captured if str(w.message) not in notes)
    return table


def _expression_strip(table, opt):
    """Display numeric values alongside bars scaled to the current maximum."""
    unit = "Mean CP10k" if opt.get("depth_column") else "Counts/" + opt["unit"][:-1].lower()
    maximum = table["mean"].max()
    labels, values, detection = [], [], []
    for group, mean, detected, count, cells in table.itertuples(name=None):
        labels.append(
            f'<th scope="col" title="{count:,} counts in {cells:,} observations">{escape(str(group))}</th>'
        )
        value = f"{mean:.3g}" if pd.notna(mean) else "—"
        width = 100 * mean / maximum if pd.notna(mean) and maximum > 0 else 0
        values.append(f'<td><b>{value}</b><i style="width:{width:.3f}%"></i></td>')
        detection.append(f"<td>{detected:.1%}</td>")
    st.html(
        '<div class="gex" tabindex="0"><table aria-label="Gene expression across selected groups">'
        f'<thead><tr><th scope="col">GEX · {escape(opt["gene"])}</th>{"".join(labels)}</tr></thead>'
        f'<tbody><tr><th scope="row">{unit}</th>{"".join(values)}</tr>'
        f'<tr><th scope="row">Detected</th>{"".join(detection)}</tr></tbody></table></div>'
    )


def stats(a, gene, opt, usage, ids):
    counts = np.asarray(a.layers["counts"].sum(axis=1)).ravel()
    total = int(counts.sum())
    covered = int((counts > 0).sum())
    nrep = a.obs[opt["replicate"]].nunique() if opt.get("replicate") else 0
    groups = a.obs[opt["groupby"]].nunique()
    values = usage.groupby("transcript_id", sort=False, observed=True).transcript_count.sum()
    shown = int(values.reindex(ids).sum())
    bars = [(i, values[i], ISOFORM_COLORS[j % len(ISOFORM_COLORS)]) for j, i in enumerate(ids)]
    if shown < total:
        bars.append(("Other", total - shown, OTHER))
    stripe = (
        "".join(
            f'<span style="width:{v / total * 100:.5f}%;background:{color}" title="{escape(str(i))} · {v / total:.1%}"></span>'
            for i, v, color in bars
        )
        if total
        else ""
    )
    rows = [
        (
            opt["unit"] + " selected",
            f"{len(counts):,}",
            f"{groups:,} groups" if groups != 1 else "1 group",
        ),
        (f"With {gene} counts", f"{covered:,}", f"{covered / len(counts):.1%}"),
        (
            "Assigned counts",
            f"{total:,}",
            f"{nrep} replicates" if nrep > 1 else ("1 replicate" if nrep else ""),
        ),
        (
            "Transcripts shown",
            f"{len(ids)} of {len(values)}",
            f"{shown / total:.1%} of counts" if total else "",
        ),
    ]
    blocks = "".join(
        f'<div><div class="statname">{escape(label)}</div><b>{num}</b><span class="statnote">{note}</span>{bar}</div>'
        for (label, num, note), bar in zip(
            rows, ["", "", "", f'<div class="fraction">{stripe}</div>'], strict=True
        )
    )
    st.html(f'<div class="numbers">{blocks}</div>')


def save_button(name, data, file, mime, key, **kwargs):
    st.download_button(name, data, file_name=file, mime=mime, key=key, on_click="ignore", **kwargs)


def as_csv(table):
    return table.to_csv(index=False, na_rep="NA").encode()


def prefix(gene, view):
    return re.sub("[^A-Za-z0-9._-]+", "_", f"{gene}_{view}").strip("_")


def options(a, ranked, opt, config, tag, n):
    view = opt["view"]
    chosen = config.get("transcripts", []) if config.get("gene") == opt["gene"] else []
    selected = st.multiselect(
        "Choose transcripts",
        ranked,
        default=None if "ids_" + tag in st.session_state else [i for i in chosen if i in ranked],
        placeholder="Automatic ranking",
        key="ids_" + tag,
        help="Explicit IDs override the number of top transcripts. Order is preserved.",
    )
    if chosen and any(i not in ranked for i in chosen):
        st.warning("Some saved transcripts are unavailable in this cohort.")
    opt["transcripts"] = selected
    ids = selected or ranked[:n]
    if view in ("Heatmap", "Composition"):
        opt["percentages"] = st.toggle("Percentages", value=config.get("percentages", True))
    if view in ("Heatmap", "Dot plot", "Single-cell PSI"):
        opt["cmap"] = choice(
            "Colour scale",
            ["magma", "viridis", "cividis", "inferno"],
            config.get("cmap", "magma"),
        )
    if view == "Dot plot":
        opt["threshold"] = st.slider("PSI threshold (%)", 0, 100, int(config.get("threshold", 5)))
    if view in ("Single-cell PSI", "Usage map"):
        opt["min_counts"] = st.number_input(
            "Minimum gene counts",
            1,
            1000000,
            int(config.get("min_counts", 1 if view == "Single-cell PSI" else 3)),
            key="min_" + view,
        )
    if view in ("Expression map", "Usage map", "Density map"):
        opt["map_layout"] = choice(
            "Transcript position", ["above", "left"], config.get("map_layout", "above")
        )
    if view == "Proteins":
        opt["protein_layout"] = choice(
            "Layout", ["linked", "side"], config.get("protein_layout", "linked")
        )
        opt["candidate_domains"] = st.toggle(
            "Include candidate domains", value=config.get("candidate_domains", True)
        )
        if opt["source"] == LOCAL:
            opt["protein_json"] = st.text_input(
                "Allos protein JSON · optional", config.get("protein_json", "")
            )
            if opt["protein_json"]:
                opt["taxon_id"] = st.number_input(
                    "NCBI taxon", 1, value=int(config.get("taxon_id", 9606))
                )
    if view == "Expression bars":
        if opt.get("depth_column"):
            opt["expression_unit"] = choice(
                "Expression unit",
                ["Counts", "CPM", "log2(CPM + 1)"],
                config.get("expression_unit"),
            )
        if opt.get("replicate"):
            opt["donor_points"] = st.toggle(
                "Average replicate estimates",
                value=config.get("donor_points", False),
            )
    elif view == "Heatmap" and opt.get("depth_column"):
        opt["gex"] = st.toggle("Gene expression band · CP10k", value=config.get("gex", True))
    if "allos_transcripts" in a.varm and view in [
        *GROUPED,
        "Single-cell PSI",
        "Expression bars",
        "Co-detection",
        "Transcript structure",
        "Expression map",
        "Usage map",
        "Density map",
        "Proteins",
    ]:
        opt["scale"] = choice(
            "Intron spacing",
            ["auto", 0.15, 1],
            config.get("scale", "auto"),
            format_func=lambda x: {
                "auto": "Adaptive",
                0.15: "Compress introns",
                1: "Genomic",
            }[x],
        )
        if len(ids) > 1:
            opt["highlight"] = st.toggle(
                "Highlight exon differences", value=config.get("highlight", False)
            )
            if len(ids) == 2 and view in [*GROUPED, "Transcript structure"]:
                opt["label_exon"] = st.toggle(
                    "Label a cassette exon",
                    value=config.get("label_exon", False),
                    help="For a pair with one simple exon-skipping event. Turn this off if the event cannot be resolved.",
                )
    return ids


@st.fragment
def data_panel(a, gene, opt, ids, usage, expression):
    group = opt["groupby"]
    views = ["Usage", "GEX"]
    if opt.get("replicate"):
        views += ["Replicates"]
    if "allos_transcripts" in a.varm:
        views += ["Events", "Junctions", "Exons", "Models"]
    top, link = st.columns([6, 1], vertical_alignment="center")
    tab = top.segmented_control(
        "Data tables",
        views,
        required=True,
        default="Usage",
        label_visibility="collapsed",
        key="details_" + str(len(views)),
    )
    try:
        table = usage
        if tab == "GEX":
            table = (
                expression.rename_axis("group")
                .reset_index()
                .rename(
                    columns={
                        "mean": "mean_cp10k" if opt.get("depth_column") else "mean_counts",
                        "cells": opt["unit"].lower(),
                    }
                )
            )
        elif tab == "Replicates":
            table = al.get.isoform_usage(a, gene, group, replicate=opt["replicate"])
        elif tab == "Events":
            if len(ids) < 2:
                st.info("Select two or more transcripts to compare their exon paths.")
                return
            table = al.get.transcript_events(a, gene, group, transcripts=ids)
            st.caption(
                "Differences between selected transcript models. Genomic intervals are zero-based, end-exclusive. Transcript ends are annotation boundaries."
            )
        elif tab in ("Junctions", "Exons"):
            table = feature_counts(a, gene, group, tab.lower()[:-1])
            st.caption(
                "Implied by all modelled transcript assignments. These are not observed read counts. Genomic intervals are zero-based, end-exclusive."
            )
        elif tab == "Models":
            table = (
                a.varm["allos_transcripts"]
                .rename_axis("transcript_id")
                .reset_index()
                .drop(columns="intervals", errors="ignore")
            )
        if table.empty:
            st.info("No records for this comparison.")
            return
        export = table
        if tab in ("Usage", "Replicates") and "gene_id" in a.var:
            export = table.copy()
            export["gene_id"] = table["transcript_id"].map(a.var["gene_id"])
            export["gene_symbol"] = table["gene_symbol"].replace(_UNNAMED, "")
        with link:
            save_button(
                "CSV",
                lambda: as_csv(export),
                prefix(gene, tab) + ".csv",
                "text/csv",
                "csv_" + tab,
                icon=":material/download:",
                width="stretch",
            )
        if tab in ("Usage", "Replicates"):
            frame = table.drop(columns="gene_symbol").copy()
            # Show the selected rows first. The CSV always contains every measured transcript.
            frame["psi"] = 100 * frame["psi"]
            frame = frame.sort_values(
                "transcript_id",
                key=lambda x: x.map({t: i for i, t in enumerate(ids)}).fillna(len(ids)),
                kind="stable",
            )
            config = {
                group: pretty(group),
                "transcript_id": "Transcript ID",
                "gene_count": "Gene counts",
                "transcript_count": "Transcript counts",
                "psi": st.column_config.ProgressColumn(
                    "PSI", format="%.1f%%", min_value=0.0, max_value=100.0
                ),
            }
            if opt.get("replicate"):
                config[opt["replicate"]] = pretty(opt["replicate"])
            st.dataframe(
                frame,
                hide_index=True,
                width="stretch",
                height=min(356, 40 + 35 * len(frame)),
                column_config=config,
            )
            st.caption(
                "Selected transcripts appear first. CSV includes all measured transcripts and reports PSI from 0 to 1. NA means no coverage."
            )
        else:
            frame = table.copy()
            for c in frame:
                if frame[c].map(lambda v: isinstance(v, (tuple, list))).any():
                    frame[c] = frame[c].astype(str)
            st.dataframe(frame, hide_index=True, width="stretch")
    except (ValueError, TypeError, KeyError) as err:
        st.info(str(err))


def _image(call, opt, cache_key):
    """Reuse recent display bytes only within this browser session."""
    view = opt["view"]
    cache = st.session_state.setdefault("_previews", {})
    dynamic = view == "Read evidence"
    if not dynamic and cache_key in cache:
        cache[cache_key] = cache.pop(cache_key)
        return cache[cache_key]
    result = render(call)
    if not dynamic and len(result[0]) <= 4_000_000:
        cache[cache_key] = result
        while len(cache) > 8 or sum(len(v[0]) for v in cache.values()) > 12_000_000:
            del cache[next(iter(cache))]
    return result


def _exports(tools, call, opt, svg):
    gene, view = opt["gene"], opt["view"]
    stem = prefix(gene, view)
    with tools.container(horizontal=True, horizontal_alignment="right", gap="small"):
        with st.popover("Python", icon=":material/code:", key="python"):
            st.markdown("**Reproduce this figure**")
            if opt["source"] == LOCAL:
                st.caption(
                    "Includes local file paths. Use the same files or update the paths before running."
                )
            code = python_code(call, opt)
            st.code(code, language="python", wrap_lines=True)
            save_button(
                "Download Python",
                code.encode(),
                stem + ".py",
                "text/x-python",
                "py",
                icon=":material/download:",
            )
        save_button(
            "PNG",
            lambda: render(call, "png")[0],
            stem + ".png",
            "image/png",
            "png",
            icon=":material/download:",
        )
        save_button("SVG", svg, stem + ".svg", "image/svg+xml", "svg", icon=":material/download:")


def show_plot(a, gene, ids, opt, usage, notes, key, tools):
    view = opt["view"]
    group = opt["groupby"]
    caption = CAPTIONS.get(view, "")
    if view == "Expression bars":
        caption = (
            (
                "Bars show equally weighted replicate means. Points show individual estimates."
                if opt.get("donor_points")
                else "Bars pool counts by group."
            )
            + " Units · "
            + opt.get("expression_unit", "Counts")
        )
    if opt.get("gex"):
        caption += " The upper band shows mean expression per 10,000 assigned counts."
    if view in ("Usage map", "Single-cell PSI"):
        caption += f" Minimum gene counts · {opt['min_counts']}."
    if view == "Dot plot":
        caption += f" Threshold · {opt['threshold']}%."
    n = len(ids)
    if view in ("Transcript structure", "Proteins") and "allos_transcripts" not in a.varm:
        st.info(
            "Add a matching GTF to see structures and coding regions. Count plots work without it."
        )
        return
    if view == "Co-detection" and n != 2:
        st.info("Choose exactly two transcripts for co-detection.")
        return
    if n > 24 and view != "Group map":
        st.warning(
            "Choose at most 24 transcript tracks for a legible figure. All transcripts remain in the tables and denominator."
        )
        return
    if view in [*GROUPED, "Expression bars", "Single-cell PSI"] and a.obs[group].nunique() > 60:
        st.warning(
            "Choose up to 60 visible groups in the sidebar for a legible plot. The data table is still available."
        )
        return
    if usage.gene_count.max() == 0 and view not in (
        "Transcript structure",
        "Group map",
        "Proteins",
        "Read evidence",
    ):
        st.info("No assigned counts for this gene in the selected cohort. PSI is undefined.")
        return

    if view == "Read evidence":
        call = reads.controls(a, gene, group, ids, demo=opt["source"] != LOCAL)
        if call is None:
            return
    else:
        call = plot_call(a, ids, opt)
    ref = signature(opt.get("protein_json"))
    with st.spinner("Drawing figure…"):
        svg, messages = _image(call, opt, token(key, opt, ids, ref))
    _exports(tools, call, opt, svg)
    size = 740 if view in [*MAPS, "Transcript structure"] and n <= 2 else 1080
    with st.container(key="figure", horizontal_alignment="center"):
        st.image(svg.decode("utf-8"), width=size)
    st.html(f'<div class="caption">{escape(caption)}</div>')
    notes.extend(messages)


def main():
    st.set_page_config(
        page_title="Allos · Transcript explorer",
        page_icon="🧬",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.html(f"<style>{STYLE}</style>")
    with st.sidebar:
        st.image(LOGO, width=142)
        try:
            recipe = json.loads(os.getenv("ALLOS_DASHBOARD", '{"source":"e18"}'))
            session = init(recipe)
            if session:
                (
                    key,
                    index,
                    obs,
                    genes,
                    state,
                    config,
                    default_gene,
                    default_group,
                    default_rep,
                    default_view,
                ) = session
                mask = cohort(key, obs, config, state, default_group, default_rep)
        except (ValueError, TypeError, OSError, KeyError, IndexError) as e:
            st.error(str(e))
            session = None
    if not session:
        open_file()
        return
    if not mask.any():
        # Keep the active gene and view while the user changes a selection.
        for name in list(st.session_state):
            if name.startswith(("gene_", "view_", "top_", "ids_")):
                st.session_state[name] = st.session_state[name]
        st.info(
            "No observations match the selected groups and filters. Choose other groups or clear the filters in the sidebar."
        )
        return
    group = state["groupby"]
    rep = state["replicate"]
    title, tools = st.container(key="tools").columns([1.45, 1.3], vertical_alignment="center")
    with title:
        st.html(
            f'<div class="identity"><h1>Transcript explorer</h1><p>{escape(state["title"])} · {escape(pretty(group))}</p></div>'
        )
    gene_box, view_box, num_box, settings = st.container(key="selection").columns(
        [1.16, 1.44, 0.88, 0.68], vertical_alignment="bottom"
    )
    labels = index.labels if state["source"] == LOCAL else {}
    gene = gene_box.selectbox(
        "Gene",
        genes,
        index=genes.index(config.get("gene"))
        if config.get("gene") in genes
        else genes.index(default_gene),
        format_func=lambda k: labels.get(k, k),
        key="gene_" + key,
        filter_mode="fuzzy",
    )
    if config.get("gene") and config["gene"] not in genes:
        st.caption("The saved gene is unavailable. Select another gene.")
    try:
        a, usage, ranked, messages = gene_data(key, index, gene, state, mask)
        notes = list(messages)
    except (ValueError, TypeError, OSError, KeyError, IndexError) as e:
        st.error(f"Could not open {gene}. {e}")
        st.caption("Check the selected raw count layer, gene symbols and transcript IDs.")
        return
    views = ["Heatmap", "Composition", "Dot plot", "Violin", "Expression bars", "Single-cell PSI"]
    if rep:
        views.insert(1, "Replicates")
    if state["basis"]:
        views.extend(MAPS)
    if "allos_transcripts" in a.varm:
        views.extend(["Transcript structure", "Proteins"])
    if (state["source"] == LOCAL and "allos_transcripts" in a.varm) or (
        state["source"] != LOCAL and gene == "Myl6"
    ):
        views.append("Read evidence")
    with view_box:
        display = {"Spots": "Spot PSI", "Samples": "Sample PSI"}.get(
            state["unit"], "Single-cell PSI"
        )
        view = choice(
            "View",
            views,
            config.get("view", default_view),
            key="view_" + key,
            format_func=lambda value: display if value == "Single-cell PSI" else value,
        )
    tag = token(key, gene, sorted(ranked))
    fixed = view == "Group map" or (view == "Read evidence" and state["source"] != LOCAL)
    top = num_box.selectbox(
        "Top transcripts",
        list(range(1, min(24, len(ranked)) + 1)),
        index=min(max(int(config.get("top_n", 2)), 1), 24, len(ranked)) - 1,
        key="top_" + tag,
        disabled=fixed or bool(st.session_state.get("ids_" + tag)),
        help="Ranked by mean PSI over covered groups. Choose exact IDs in Options.",
    )
    state.update(gene=gene, view=view, top_n=top)
    numerics = (
        [c for c in a.obs if a.obs[c].dtype.kind in "iuf"] if state["source"] == LOCAL else []
    )
    ids = ranked[:top]
    state["transcripts"] = []
    if not fixed or numerics:
        with settings.popover("Options", icon=":material/tune:", width="stretch"):
            if numerics:
                state["depth_column"] = choice(
                    "Full library size · optional",
                    [None, *numerics],
                    config.get("depth_column"),
                    format_func=lambda k: k or "Not supplied",
                    key=f"depth_{key}",
                    help="Select original full-library count totals for mean CP10k. Leave blank for raw counts per observation.",
                )
            if not fixed:
                ids = options(a, ranked, state, config, tag, top)
    if state["transcripts"]:
        with st.container(horizontal=True, vertical_alignment="center"):
            st.caption("Pinned transcripts · " + " · ".join(ids))
            st.button(
                "Use top transcripts",
                type="tertiary",
                on_click=st.session_state.update,
                args=({"ids_" + tag: []},),
            )
    if view not in ("Group map", "Read evidence"):
        stats(a, gene, state, usage, ids)
    expression = _expression(a, state, notes)
    _expression_strip(expression, state)
    with st.sidebar:
        st.html('<hr style="border:0;border-top:1px solid #dce6eb;margin:7px 0">')
        if config.get("_temporary") and state.get("data") == config.get("data"):
            st.caption(
                "Temporary session. The source path in exports expires on exit. Launch from a saved H5AD to reuse it."
            )
        save_button(
            "Save profile",
            json.dumps({"version": 1, **state}, indent=2, ensure_ascii=False, default=str).encode(),
            prefix(gene, "profile") + ".json",
            "application/json",
            "profile",
            width="stretch",
            icon=":material/bookmark_add:",
            help="Download the paths, selected groups and display settings as JSON. Reopen with allos dashboard --manifest FILE.json.",
        )
        st.html(f'<div class="foot"><i></i>Local session<span>Allos {al.__version__}</span></div>')
    if "allos_transcripts" not in a.varm and not a.uns.get("allos_annotation_warning"):
        st.caption("Counts only. Add a matching GTF to see transcript structures.")
    try:
        show_plot(a, gene, ids, state, usage, notes, key, tools)
    except (ValueError, TypeError, KeyError, IndexError, OSError, ImportError) as exc:
        st.error(f"Could not draw {view}. {exc}")
    for note in dict.fromkeys(notes):
        st.warning(note)
    if view == "Read evidence":
        st.caption("Tables below show transcript assignments for the selected dataset and cohort.")
    data_panel(a, gene, state, ids, usage, expression)


if __name__ == "__main__":
    main()
