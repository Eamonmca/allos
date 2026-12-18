"""Local data connection, cohort filters and per-session caches."""

from __future__ import annotations

import hashlib
import warnings
from pathlib import Path

import pandas as pd
import streamlit as st

from . import _data
from ._profiles import COHORT, EXAMPLES, LOCAL, SOURCES, demo

DISPLAY = {
    "cell_type": "Cell type",
    "cell_class": "Cell class",
    "cell_subclass": "Cell subclass",
    "mouse_id": "Mouse",
    "sample": "Sample",
    "region": "Region",
    "age": "Age",
    "donor": "Donor",
}


def pretty(name):
    return DISPLAY.get(name, str(name))


def heading(s):
    st.html(f'<div class="rail">{s}</div>')


def slot(name, key, fn):
    """Cache only the most recent entry per session, never users' data globally."""
    old = st.session_state.get(name)
    if old is None or old[0] != key:
        st.session_state.pop(name, None)
        st.session_state[name] = (key, fn())
    return st.session_state[name][1]


def signature(path):
    if not path:
        return None
    p = Path(path).expanduser().resolve()
    if not p.is_file():
        raise ValueError(f"No file at {p}. Enter a path on the machine running this dashboard.")
    s = p.stat()
    return str(p), s.st_size, s.st_mtime_ns, s.st_ino


def token(*keys):
    return hashlib.sha256(repr(keys).encode()).hexdigest()[:14]


def first(names, candidates):
    return next((i for i in candidates if i in names), names[0])


def choice(label, items, default, **kwargs):
    items = list(items)
    ix = items.index(default) if default in items else 0
    return st.selectbox(label, items, index=ix, **kwargs)


def connection(recipe):
    path = (
        st.text_input(
            "Transcript H5AD",
            value=recipe.get("data", ""),
            placeholder="/data/transcripts.h5ad",
            help="Enter an absolute path on the computer running Allos. The file is opened read-only.",
        )
        .strip()
        .strip('"')
    )
    if not path:
        return None
    stamp = signature(path)
    info = slot("_inspected", stamp, lambda: _data.probe(path))
    st.caption(f"{info['n_obs']:,} observations × {info['n_vars']:,} transcripts")
    choices = info["var"]
    if not choices:
        raise ValueError("This file needs gene symbols or gene IDs in .var.")
    layers = (["X"] if info["has_x"] else []) + info["layers"]
    default_gene = first(choices, _data._GENE_COLUMNS)
    default_layer = first(layers, ["counts", "raw_counts", "X"])
    mapping = [("layer", layers), ("gene_column", choices), ("transcript_column", [None, *choices])]
    missing = [k for k, options in mapping if k in recipe and recipe[k] not in options]
    with st.expander(
        "Count mapping",
        expanded=bool(missing or default_layer == "X" or default_gene not in _data._GENE_COLUMNS),
    ):
        layer = choice(
            "Raw counts",
            layers,
            recipe.get("layer", default_layer),
            format_func=lambda k: ".X" if k == "X" else f"layers · {k}",
        )
        symbol = choice("Gene symbols", choices, recipe.get("gene_column", default_gene))
        tid = choice(
            "Transcript IDs",
            [None, *choices],
            recipe.get("transcript_column"),
            format_func=lambda k: k or ".var_names",
        )
        with st.popover("Preview .var", width="stretch"):
            st.dataframe(info["preview"], width="stretch")
        if missing:
            st.warning("Unavailable settings · " + ", ".join(missing))
            if not st.checkbox(
                "Use the mapping shown", key="map_" + token(stamp, layer, symbol, tid)
            ):
                return None
        st.caption("Use raw, whole transcript counts. Each gene is checked as it opens.")
    gtf = (
        st.text_input(
            "GTF · optional",
            value=recipe.get("gtf") or "",
            placeholder="/data/models.gtf.gz",
            help="An external GTF takes precedence over stored Allos transcript models.",
        )
        .strip()
        .strip('"')
    )
    sig = signature(gtf)
    if info["has_models"] and not sig:
        st.caption("Using stored Allos transcript models.")
    with st.spinner("Reading labels…"):
        idx = slot(
            "_index", (stamp, symbol, tid, sig), lambda: _data.open_index(path, symbol, tid, gtf)
        )
    if idx.unresolved:
        st.caption(
            f"{idx.unresolved:,} transcripts lack symbols. Where available, search by gene ID."
        )
    unit = choice(
        "Observation type",
        ["Cells", "Spots", "Samples"],
        recipe.get("unit", "Spots" if {"array_row", "array_col"} <= set(idx.obs) else "Cells"),
    )
    key = token(stamp, symbol, tid, sig, layer)
    state = dict(
        source=LOCAL,
        data=stamp[0],
        layer=layer,
        gene_column=symbol,
        transcript_column=tid,
        unit=unit,
        gtf=sig[0] if sig else None,
    )
    return key, idx, state


def _open_local():
    st.session_state["dataset"] = LOCAL


def init(recipe):
    heading("Dataset")
    source = choice(
        "Dataset",
        SOURCES,
        recipe.get("source", "e18"),
        key="dataset",
        format_func=SOURCES.get,
        label_visibility="collapsed",
    )
    config = recipe if source == recipe.get("source") else {}
    if source == LOCAL:
        result = connection(config)
        if result is None:
            return None
        key, index, state = result
        title = config.get("title", Path(state["data"]).stem)
        genes = index.genes
        obs = index.obs
        bases = list(index.embeddings)
        default_gene = first(genes, ["MYL6", "Myl6", "CLTA", "Clta", "PKM", "Pkm"])
        default_group = first(
            list(obs) + [COHORT],
            [
                "cell_type",
                "celltype",
                "cell_class",
                "region",
                "cluster",
                "leiden",
                "donor",
                "sample",
                COHORT,
            ],
        )
        default_rep = first(
            [None, *obs.columns], ["donor", "Donor", "mouse_id", "sample", "sample_id", "patient"]
        )
        default_view = "Heatmap"
    else:
        key = source
        index = slot("_demo", key, lambda: demo(source))
        name, default_gene, default_group, default_rep, default_view = EXAMPLES[source]
        title = config.get("title", name)
        genes = sorted(index.var.gene_symbol.unique(), key=str.casefold)
        bases = [k for k in index.obsm if k != "unassigned"]
        obs = index.obs
        state = {"source": source, "unit": "Spots" if "spatial" in bases else "Cells"}
        st.html(
            f'<div class="sideinfo">Mouse · {len(obs):,} {state["unit"].lower()}<br>{len(genes):,} genes · {index.n_vars:,} transcripts</div>'
        )
        st.button(
            "Open H5AD",
            icon=":material/folder_open:",
            on_click=_open_local,
            width="stretch",
            key="open_local",
        )
    if not genes:
        raise ValueError("The gene index is empty.")
    basis = (
        choice(
            "Coordinates",
            [*bases, None],
            config.get("basis", bases[0] if bases else None),
            format_func=lambda v: v or "Off",
            key=f"coords_{key}",
        )
        if source == LOCAL and bases
        else (bases[0] if bases else None)
    )
    if config.get("basis") and config["basis"] not in bases:
        st.warning("The saved coordinate key is missing. Check the selection.")
    state.update(title=title, basis=basis)
    return (
        key,
        index,
        obs,
        list(genes),
        state,
        config,
        default_gene,
        default_group,
        default_rep,
        default_view,
    )


def _labels(s):
    cat = (
        s.cat.remove_unused_categories().cat.categories
        if isinstance(s.dtype, pd.CategoricalDtype)
        else s.dropna().unique()
    )
    return [str(v) for v in cat]


def _select_labels(name, series, desired, key, placeholder):
    options = _labels(series)
    valid = [str(v) for v in desired if str(v) in options]
    if len(valid) != len(desired):
        absent = [x for x in desired if str(x) not in options]
        st.warning(f"Missing labels in {name}: {absent}. Review the selection.")
        if not valid and not st.checkbox(f"Ignore missing {name} filter", key=f"skip_{key}"):
            st.stop()
    return st.multiselect(name, options, default=valid, key=key, placeholder=placeholder)


def cohort(key, obs, config, state, default_group, default_rep):
    st.html('<hr style="border:0;border-top:1px solid #dce6eb;margin:7px 0">')
    heading("Cohort")
    candidates = slot(
        "_fields", key, lambda: [c for c in obs if 0 < obs[c].nunique(dropna=True) <= 500]
    )
    if default_group not in candidates:
        default_group = COHORT
    if default_rep not in candidates or default_rep == default_group:
        default_rep = None
    group = choice(
        "Group by",
        [*candidates, COHORT],
        config.get("groupby", default_group),
        format_func=pretty,
        key=f"group_{key}",
        help="Categorical observation fields with at most 500 distinct labels.",
    )
    if config.get("groupby") and config["groupby"] not in [*candidates, COHORT]:
        st.warning("The saved grouping column is missing. Check Group by.")
    reps = [None, *[c for c in candidates if c != group]]
    rep = choice(
        "Replicate",
        reps,
        config.get("replicate", default_rep),
        format_func=lambda c: pretty(c) if c else "None",
        key=f"rep_{key}_{group}",
        help="Choose a biological replicate ID, such as a donor or mouse.",
    )
    filters = config.get("filters", {})
    if set(filters) - set(candidates):
        missing = sorted(set(filters) - set(candidates))
        st.warning(f"Missing filter columns: {missing}.")
        if not st.checkbox("Continue without missing filters"):
            st.stop()
    mask = pd.Series(True, index=obs.index)
    selected = {}
    tools = [c for c in filters if c in candidates]
    others = st.multiselect(
        "Filter columns",
        candidates,
        default=tools,
        placeholder="Add filter…",
        format_func=pretty,
        key=f"filters_{key}",
        help="Combine any number of metadata filters. Empty values keep all observations.",
    )
    for col in others:
        values = _select_labels(
            pretty(col),
            obs[col],
            filters.get(col, []),
            f"cohort_{key}_{col}",
            "All labels",
        )
        if values:
            selected[col] = values
            mask &= obs[col].notna() & obs[col].astype(str).isin(values)
    if group != COHORT:
        mask &= obs[group].notna()
        if not mask.any():
            st.warning("No labelled observations match. Clear a filter.")
            st.stop()
        groups = _select_labels(
            "Visible groups",
            obs.loc[mask, group],
            config.get("groups", []) if config.get("groupby", group) == group else [],
            f"groups_{key}_{group}_{token(selected)}",
            "All groups",
        )
        if groups:
            mask &= obs[group].astype(str).isin(groups)
    else:
        groups = []
    if not mask.any():
        st.warning("No observations match the selected filters.")
        st.stop()
    state.update(groupby=group, replicate=rep, filters=selected, groups=groups)
    return mask.to_numpy()


def gene_data(key, index, gene, state, mask):
    basis, group = state["basis"], state["groupby"]

    def load():
        if state["source"] == LOCAL:
            return _data.load_gene(index, gene, layer=state["layer"], gtf=state["gtf"], basis=basis)
        return index[:, index.var["gene_symbol"] == gene].copy()

    def prepare():
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", UserWarning)
            raw = slot("_gene", (key, gene, basis), load)
            a = raw if mask.all() and group != COHORT else raw[mask].copy()
            if state["source"] == LOCAL:
                a.uns.setdefault("allos", {})["observation_unit"] = state["unit"]
            if group == COHORT:
                a.obs[group] = pd.Categorical(["All"] * a.n_obs)
            from .. import get

            usage = get.isoform_usage(a, gene, group, top_n=a.n_vars)
            ranked = usage.transcript_id.drop_duplicates().tolist()
        messages = [str(w.message) for w in caught if issubclass(w.category, UserWarning)]
        if "allos_annotation_warning" in a.uns:
            messages.append(a.uns["allos_annotation_warning"])
        return a, usage, ranked, messages

    detail = " The first lookup indexes your GTF." if state.get("gtf") else ""
    identity = (key, gene, basis, group, state["unit"], token(state["filters"], state["groups"]))
    with st.spinner(f"Reading {gene}…{detail}"):
        return slot("_analysis", identity, prepare)
