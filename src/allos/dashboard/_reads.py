"""Local Trackplot controls. A draw callback lets the app manage figure lifetimes."""

from functools import partial
from pathlib import Path

import streamlit as st

import allos as al

_COVERAGE = "BAM coverage"
_READS = "Individual reads"
_BIGWIG = "BigWig depth"
_DEMO_GROUPS = ["radial glia", "mature Glutamatergic", "Cajal-Retzius"]


def _tracks(text, *, bigwig=False):
    """Allow one bare path or named 'sample = path' tracks, one per line."""
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines:
        raise ValueError("Enter a local track path.")
    tracks = {}
    for line in lines:
        if line.startswith(("/", "./", "../", "~/")) or "=" not in line:
            if len(lines) > 1 and not bigwig:
                raise ValueError("Use sample = path on each line for multiple BAMs.")
            label, raw = Path(line).stem if bigwig else None, line
        else:
            label, raw = (part.strip() for part in line.split("=", 1))
            if not label:
                raise ValueError("Supply a sample or track label before the equals sign.")
        if label in tracks:
            raise ValueError(f"Duplicate track label {label!r}. Assign a unique name to each.")
        path = Path(raw).expanduser()
        if not path.is_file():
            raise ValueError(f"No local file at {raw!r}. Check the path on the dashboard host.")
        tracks[label] = path
    if None in tracks:
        return tracks[None]
    return tracks


def _match_samples(paths, obs, sample_key):
    """Match the typed values to observed sample IDs without guessing across libraries."""
    if sample_key is None:
        if isinstance(paths, dict):
            raise ValueError("Select the sample column that matches the BAM labels.")
        return paths
    samples = obs[sample_key]
    if samples.isna().any():
        raise ValueError("The chosen sample column contains missing values.")
    labels = samples.unique()
    if not isinstance(paths, dict):
        if len(labels) != 1:
            raise ValueError("Use one named BAM per sample or filter to a single library.")
        return paths
    names = {str(value): value for value in labels}
    if len(names) != len(labels) or set(names) != set(paths):
        raise ValueError("BAM labels must match all selected sample IDs exactly.")
    return {names[label]: path for label, path in paths.items()}


def _column(label, obs, candidates, fallback):
    options = [None, *obs.columns]
    initial = next((name for name in candidates if name in obs), None)
    return st.selectbox(
        label,
        options,
        index=options.index(initial),
        format_func=lambda value: fallback if value is None else str(value),
        key=f"reads_{label}",
    )


def controls(adata, gene, groupby, transcript_ids, *, demo: bool):
    """Configure one read figure; the caller invokes the returned function under a plot lock."""
    if demo and gene != "Myl6":
        st.info("Select Myl6 to explore the included E18 BAM. It contains only this locus.")
        return None

    if not demo:
        try:
            models = al.get.transcripts(adata, gene=gene)
        except ValueError as exc:
            st.info(
                f"Read tracks need transcript models for the locus. Attach a matching GTF. {exc}"
            )
            return None
        if not len(models.transcript_ids):
            st.info("No annotated transcripts for this gene. Check GTF and transcript ID versions.")
            return None

    modes = [_COVERAGE, _READS] if demo else [_COVERAGE, _READS, _BIGWIG]
    first, second = st.columns(2)
    mode = first.selectbox("Evidence", modes, key="reads_mode")
    opts = {"padding": 0}
    if mode == _READS:
        opts["max_reads"] = second.number_input(
            "Reads per track",
            1,
            150,
            40,
            key="reads_max",
            help="A reproducible random sample of at most this many qualifying alignments.",
        )
    elif mode == _COVERAGE:
        scale = second.selectbox("Depth", ["Raw", "Per 1,000 cells"], key="reads_scale")
        opts["normalization"] = "raw" if scale == "Raw" else "per_1000_cells"
    else:
        spacing = second.selectbox(
            "Intron spacing", ["Compressed", "Genomic"], key="reads_scale_bw"
        )
        opts["intron_scale"] = 0.3 if spacing == "Compressed" else 1

    if demo:
        opts["bam"], data = al.datasets.mouse_bam()
        groupby = "cell_type"
        obs = data
        opts["transcript_data"] = al.io.read_gtf(al.datasets.mouse_gtf())
        st.caption(
            "Separate E18 BAM · 62 reads from 47 cells. This example uses its own anonymised "
            "labels and the Myl6-201 and Myl6-206 models. Atlas filters do not apply."
        )
    else:
        data, obs = adata, adata.obs
        opts["transcripts"] = list(transcript_ids) if transcript_ids is not None else None
        if mode == _BIGWIG:
            st.caption(
                "BigWigs show stored signal without cell filtering or junction counts. "
                "Use the same reference build and chromosome names as your GTF."
            )
            text = st.text_area(
                "BigWig paths",
                placeholder="Basal = /data/basal.bw\nSecretory = /data/secretory.bw",
                help="One local file per line. Labels are optional.",
                key="reads_bw",
            )
            if not text.strip():
                return None
            try:
                opts["bigwig"] = _tracks(text, bigwig=True)
            except ValueError as exc:
                st.warning(str(exc))
                return None
            return partial(al.pl.coverage, data, gene, **opts)
        st.caption(
            "Use indexed BAMs on the same genome build as your GTF. Match selected cells by "
            "barcode within each sample. For a merged BAM, use globally unique barcodes."
        )
        text = st.text_area(
            "Indexed BAM paths",
            placeholder="D01 = /data/D01.bam\nD02 = /data/D02.bam",
            help="One local path for one library, or one sample = path per line. "
            "Use the exact sample IDs in the selected cells.",
            key="reads_bam",
        )
        left, right = st.columns(2)
        with left:
            key = _column(
                "Sample column",
                obs,
                ["sample", "sample_id", "library", "library_id"],
                "One BAM · unique barcodes",
            )
        with right:
            opts["barcode_key"] = _column(
                "Barcode column",
                obs,
                ["barcode", "cell_barcode", "CB"],
                "Observation names",
            )
        with st.expander("Alignment filters"):
            tags, quality = st.columns(2)
            opts["barcode_tag"] = tags.text_input(
                "Barcode tag", "CB", max_chars=2, key="reads_tag"
            ).strip()
            opts["min_mapq"] = quality.number_input("Minimum MAPQ", 0, 255, 0, key="reads_mapq")
            opts["strip_suffix"] = st.checkbox(
                "Remove trailing -number from cell and BAM barcodes",
                key="reads_suffix",
                help="Allos rejects duplicate identities after removing suffixes.",
            )
        if not text.strip():
            return None
        try:
            opts["bam"] = _match_samples(_tracks(text), obs, key)
        except ValueError as exc:
            st.warning(str(exc))
            return None
        opts["sample_key"] = key

    if groupby is not None:
        labels = list(obs[groupby].dropna().unique())
        groups = st.multiselect(
            "Read tracks",
            labels,
            default=_DEMO_GROUPS if demo else labels[:6],
            key=f"reads_groups_{demo}_{groupby}_{hash(tuple(labels))}",
        )
        if not groups:
            st.info("Select at least one group to show reads.")
            return None
        opts.update(groupby=groupby, groups=groups)
    if mode == _READS:
        st.caption("Each row shows one alignment. The cap applies separately to each track.")
        return partial(al.pl.read_structures, data, gene, **opts)
    st.caption("Arc labels count reads spanning a junction. Allos does not deduplicate UMIs here.")
    return partial(al.pl.coverage, data, gene, **opts)
