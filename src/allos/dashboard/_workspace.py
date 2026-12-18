"""Local data connection, cohort filters and per-session caches."""

from __future__ import annotations

import hashlib
import warnings
from html import escape
from pathlib import Path

import pandas as pd
import streamlit as st

from . import _data
from ._group_picker import _group_dialog, _group_rows, _live_groups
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


def _edit_file():
    st.session_state["_edit_file"] = True


def _cancel_file():
    st.session_state.pop("_edit_file", None)
    if not st.session_state.get("_local_source"):
        st.session_state["dataset"] = st.session_state.get("_last_example", "e18")


def open_file():
    """Collect host paths together. Inspect the header before changing datasets."""
    current = st.session_state.get("_local_source", {})
    st.html(
        '<div class="identity"><h1>Open your data</h1>'
        "<p>Choose a transcript-level AnnData file on the machine running Allos.</p></div>"
    )
    with st.container(key="file_form", border=True):
        with st.form("source_paths", border=False):
            path = st.text_input(
                "Transcript H5AD",
                value=current.get("data", ""),
                placeholder="/data/transcripts.h5ad",
            )
            st.caption(
                "If you use SSH, paste the path on the server. Allos opens the file read-only."
            )
            gtf = st.text_input("GTF annotation (optional)", placeholder="/data/models.gtf.gz")
            st.caption("Leave blank to use stored transcript models or explore counts alone.")
            submit = st.form_submit_button(
                "Open dataset", type="primary", icon=":material/folder_open:"
            )
        if submit:
            path, gtf = (v.strip().strip('"') for v in (path, gtf))
            try:
                if not path:
                    raise ValueError("Enter the path to your .h5ad file.")
                stamp = signature(path)
                sig = signature(gtf)
                info = slot("_inspected", stamp, lambda: _data.probe(path))
                if not info["var"]:
                    raise ValueError("This file needs gene symbols or gene IDs in .var.")
            except (OSError, KeyError, TypeError, IndexError, ValueError) as error:
                st.error(f"Could not open the dataset. {error}")
            else:
                st.session_state["_local_source"] = dict(
                    source=LOCAL, data=stamp[0], gtf=sig[0] if sig else None
                )
                st.session_state.pop("_edit_file", None)
                st.rerun()
    st.button(
        "Back to explorer", on_click=_cancel_file, icon=":material/arrow_back:", type="tertiary"
    )
    with st.expander("What does my H5AD need?"):
        st.markdown("""
- **Counts** in a layer such as `counts`, or in `.X` for older files. Use whole, unnormalised counts.
- **Gene symbols** in a column of `.var`. This can be `gene_id` if it contains names such as *Myl6*.
- **Unique transcript IDs** in `.var_names` or a separate column.
- **Optional** cell types, donor labels, UMAP or spatial coordinates.

After opening the file, check **Data settings** in the sidebar.
""")


def connection(recipe):
    path = recipe["data"]
    st.html(f'<div class="sideinfo"><strong>{escape(Path(path).name)}</strong></div>')
    st.button("Change file", icon=":material/folder_open:", on_click=_edit_file, width="stretch")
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
        "Data settings",
        expanded=bool(missing or default_gene not in _data._GENE_COLUMNS),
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
        unit = choice(
            "Observation type",
            ["Cells", "Spots", "Samples"],
            recipe.get(
                "unit", "Spots" if {"array_row", "array_col"} <= set(info["obs"]) else "Cells"
            ),
        )
        gtf = (
            st.text_input(
                "GTF annotation (optional)",
                value=recipe.get("gtf") or "",
                placeholder="/data/models.gtf.gz",
                key="gtf_" + token(stamp),
                help="An external GTF takes priority over stored transcript models.",
            )
            .strip()
            .strip('"')
        )
    sig = signature(gtf)
    annotation = (
        "External GTF" if sig else ("Stored models" if info["has_models"] else "Counts only")
    )
    mapping_label = f"{'.X' if layer == 'X' else layer} · {symbol} · {tid or '.var_names'}"
    st.html(f'<div class="sideinfo">{escape(mapping_label)}<br>{annotation}</div>')
    with st.spinner("Reading labels…"):
        idx = slot(
            "_index", (stamp, symbol, tid, sig), lambda: _data.open_index(path, symbol, tid, gtf)
        )
    if idx.unresolved:
        st.caption(
            f"{idx.unresolved:,} transcripts lack symbols. Where available, search by gene ID."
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
    st.session_state["_edit_file"] = True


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
        config = st.session_state.setdefault("_local_source", config)
        if not config.get("data") or st.session_state.get("_edit_file"):
            return None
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
        st.session_state["_last_example"] = source
        st.session_state.pop("_edit_file", None)
        key = source
        index = slot("_demo", key, lambda: demo(source))
        name, default_gene, default_group, default_rep, default_view = EXAMPLES[source]
        title = config.get("title", name)
        genes = sorted(index.var.gene_symbol.unique(), key=str.casefold)
        bases = [k for k in index.obsm if k != "unassigned"]
        obs = index.obs
        state = {"source": source, "unit": "Spots" if "spatial" in bases else "Cells"}
        st.html(
            f'<div class="sideinfo">Mouse example · {len(obs):,} {state["unit"].lower()}<br>{len(genes):,} genes · {index.n_vars:,} transcripts</div>'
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


def _select_labels(name, series, desired, key, placeholder, mask):
    """Keep the original labels available as other filters narrow the cohort."""
    options = _labels(series)
    valid = [str(v) for v in desired if str(v) in options]
    if len(valid) != len(desired):
        absent = [x for x in desired if str(x) not in options]
        st.warning(f"Unavailable {name} labels: {absent}. Choose replacements or clear filters.")
    values = st.multiselect(
        name,
        options,
        default=None if key in st.session_state else valid,
        key=key,
        placeholder=placeholder,
    )
    if values:
        mask &= series.notna() & series.astype(str).isin(values)
    elif desired and not valid:
        # A saved filter with no matching labels must not select the whole dataset.
        mask[:] = False
    return values


def _clear_filters(key, group):
    st.session_state[f"cleared_{key}"] = True
    st.session_state[f"filters_{key}"] = []
    for field in list(st.session_state):
        if field.startswith(f"groups_{key}_"):
            st.session_state.pop(field)
    st.session_state[f"groups_{key}_{group}"] = []


@st.fragment
def _picker_button(key, field, group, rows, groups, rep, unit):
    """Opening the dialog only reads metadata, without drawing a new figure."""
    if st.button("Choose groups", icon=":material/checklist:", key="pick_" + key, width="stretch"):
        rep_label = (
            {"donor": "Donors", "sample": "Samples", "mouse_id": "Mice"}.get(
                str(rep).lower(), "Replicates"
            )
            if rep
            else ""
        )
        _group_dialog(field, rows, groups, pretty(group), unit, rep_label)


def _visible_groups(key, obs, mask, group, rep, saved, unit, *, parent=None, colors=None):
    """Offer the whole label set, even when filters leave a group with no cells."""
    field = f"groups_{key}_{group}"
    labels = _labels(obs[group])
    if len(set(labels)) != len(labels):
        raise ValueError("Group labels must be distinct when displayed as text.")
    current = st.session_state.get(field, saved)
    groups = [str(g) for g in current or [] if str(g) in labels]
    if len(groups) != len(current or []):
        st.warning("Some saved groups are unavailable. Choose groups or clear filters.")
    rows = slot(
        "_picker_rows",
        (field, rep, hashlib.sha256(mask.to_numpy(dtype=bool).tobytes()).digest()),
        lambda: _group_rows(obs, mask, group, labels, rep, parent=parent, colors=colors),
    )
    empty = current is None or (current and not groups)
    selected = None if empty else groups
    _live_groups(field, rows, selected, unit)
    _picker_button(key, field, group, rows, selected, rep, unit)
    if groups:
        mask &= obs[group].astype(str).isin(groups)
    elif empty:
        mask[:] = False
    return groups


def cohort(key, obs, config, state, default_group, default_rep):
    st.html('<hr style="border:0;border-top:1px solid #dce6eb;margin:7px 0">')
    heading("Groups &amp; filters")
    candidates = slot(
        "_fields",
        key,
        lambda: [
            c
            for c in obs
            if c not in ("raw_barcode", "barcode", "CB") and 0 < obs[c].nunique(dropna=True) <= 500
        ],
    )
    if default_group not in candidates:
        default_group = COHORT
    saved_group = config.get("groupby", default_group)
    grouping = [*candidates, COHORT]
    saved = {} if st.session_state.get(f"cleared_{key}") else config
    mask = pd.Series(True, index=obs.index)
    group = choice(
        "Group by",
        grouping,
        saved_group if saved_group in grouping else default_group,
        format_func=pretty,
        key=f"group_{key}",
        help="Categorical observation fields with at most 500 distinct labels.",
    )
    if saved_group not in grouping:
        st.warning(f"Saved grouping ‘{saved_group}’ unavailable. Check Group by.")
    if group != COHORT:
        mask &= obs[group].notna()
        picker = st.container()
    reps = [None, *[c for c in candidates if c != group]]
    saved_rep = config.get("replicate", default_rep)
    rep = choice(
        "Replicate",
        reps,
        saved_rep if saved_rep in reps else None,
        format_func=lambda c: pretty(c) if c else "None",
        key=f"rep_{key}_{group}",
        help="Choose a biological replicate ID, such as a donor or mouse.",
    )
    if config.get("replicate") and saved_rep not in reps and rep is None:
        st.warning(f"Saved replicate ‘{saved_rep}’ unavailable. Choose a different column.")
    filters = saved.get("filters", {})
    missing = sorted(set(filters) - set(candidates))
    selected = {}
    with st.expander("Additional filters", expanded=bool(filters)):
        if missing:
            st.warning(f"Unavailable filter columns: {missing}.")
            if not st.checkbox("Continue without missing filters", key=f"skip_{key}"):
                mask[:] = False
        others = st.multiselect(
            "Filter columns",
            candidates,
            default=None
            if f"filters_{key}" in st.session_state
            else [c for c in filters if c in candidates],
            placeholder="Add a filter…",
            format_func=pretty,
            key=f"filters_{key}",
            help="Choose columns, then the labels to keep. Observations must match every active column.",
        )
        for col in others:
            values = _select_labels(
                pretty(col),
                obs[col],
                filters.get(col, []),
                f"cohort_{key}_{col}",
                "All labels",
                mask,
            )
            if values:
                selected[col] = values
    groups = []
    if group != COHORT:
        with picker:
            groups = _visible_groups(
                key,
                obs,
                mask,
                group,
                rep,
                saved.get("groups", []) if saved_group == group else [],
                state["unit"],
                parent="cell_class" if group in ("cell_subclass", "cell_type") else None,
            )
    if selected:
        st.caption(
            " / ".join(
                f"{pretty(k)} · {', '.join(v[:3])}" + (f" +{len(v) - 3}" if len(v) > 3 else "")
                for k, v in selected.items()
            )
        )
    if groups or others or missing or not mask.any():
        st.caption(f"{mask.sum():,} of {len(obs):,} {state['unit'].lower()}")
        st.button(
            "Clear filters",
            key=f"clear_filters_{key}",
            on_click=_clear_filters,
            args=(key, group),
            width="stretch",
        )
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
