"""Pairwise bubbles in annotated transcript paths.

Adapted from the Allos typed-path classifier in legacy/allos/diu_events.py.
Event vocabulary and bubble approach after Robert Wang (Xing Lab),
TEQUILA-seq, scripts/FindAltTSEvents.py. Keep terminal coordinates intact.
"""

from collections import Counter
from hashlib import sha256
from itertools import combinations, pairwise

import numpy as np
import pandas as pd

from . import _genes
from ._usage import _check_top_n, _select, usage
from .transcript_data import MODELS, TranscriptData

COLUMNS = [
    "event_id",
    "transcript_a",
    "transcript_b",
    "event_type",
    "chrom",
    "strand",
    "start",
    "end",
    "regions",
    "junctions_a",
    "junctions_b",
]
TYPES = {"SE", "RI", "A5SS", "A3SS", "MXE", "AFE", "ALE", "TSS", "TES", "COMPLEX"}


def models_for(adata, data, gene, transcript_data, *, all_measured=False):
    """Match exact IDs and check the whole measured locus before selecting tracks."""
    if transcript_data is None:
        if MODELS not in adata.varm:
            return {}
        from .get import transcripts

        transcript_data = transcripts(adata, gene=gene)
    elif not isinstance(transcript_data, TranscriptData):
        raise TypeError("Pass a TranscriptData from al.io.read_gtf() as transcript_data.")
    ids = _genes.model_ids(adata, data.measured, gene, transcript_data)
    return {tid: transcript_data.arrays(tid) for tid in ids if all_measured or tid in data.ids}


def select(adata, gene, groupby, transcripts, top_n, groups, layer, transcript_data):
    if isinstance(adata, TranscriptData):
        if groupby is not None or groups is not None or transcript_data is not None:
            raise ValueError("A standalone TranscriptData does not take groups or transcript_data.")
        ids = pd.Index(adata.get_transcripts_by_gene_id(gene))
        if ids.empty:
            raise ValueError(f"Unknown gene {gene!r}.")
        shown = _select(ids, transcripts, "transcripts")
        if transcripts is None and top_n is not None:
            _check_top_n(top_n)
            shown = shown[:top_n]
        return {tid: adata.arrays(tid) for tid in shown}
    data = usage(
        adata, gene, groupby, transcripts=transcripts, top_n=top_n, groups=groups, layer=layer
    )
    models = models_for(adata, data, gene, transcript_data)
    if missing := set(data.ids) - models.keys():
        raise ValueError(f"Missing transcript models for {sorted(missing)}. Supply a matching GTF.")
    return {tid: models[tid] for tid in data.ids}


def _path(m):
    """Use distinct entry and exit nodes, in transcription order on either strand."""
    exons = m["exons"]
    if m["strand"] not in (1, -1) or not len(exons) or np.any(np.diff(exons.ravel()) <= 0):
        raise ValueError("Require a known strand and separated, ordered nonempty exons.")
    if m["strand"] == -1:
        exons = exons[::-1, ::-1]
    return (
        ("root", None),
        *(node for s, e in exons for node in (("start", int(s)), ("end", int(e)))),
        ("sink", None),
    )


def _kind(a, b):
    ends = a[0][0], a[-1][0]
    sizes = sorted((len(a), len(b)))
    if sizes == [2, 4]:
        return {("end", "start"): "SE", ("start", "end"): "RI"}.get(ends, "COMPLEX")
    if sizes == [3, 3]:
        return {
            ("start", "start"): "A5SS",
            ("end", "end"): "A3SS",
            ("root", "end"): "TSS",
            ("start", "sink"): "TES",
        }.get(ends, "COMPLEX")
    if sizes == [4, 4]:
        s, t = sorted([a[1][1], a[2][1]])
        u, v = sorted([b[1][1], b[2][1]])
        if max(s, u) >= min(t, v):
            return {("end", "start"): "MXE", ("root", "start"): "AFE", ("end", "sink"): "ALE"}.get(
                ends, "COMPLEX"
            )
    return "COMPLEX"


def _junctions(path):
    return tuple(
        sorted(
            tuple(sorted((a[1], b[1])))
            for a, b in pairwise(path)
            if (a[0], b[0]) == ("end", "start")
        )
    )


def _events(first, second, a, b, chrom, strand):
    # Consecutive shared typed nodes delimit two actual paths. Do not invent
    # a third route through a combination of junctions from the two models.
    index = {node: i for i, node in enumerate(b)}
    anchors = ((i, index[node]) for i, node in enumerate(a) if node in index)
    for (i, j), (k, stop) in pairwise(anchors):
        if k - i == stop - j == 1:
            continue
        x, y = a[i : k + 1], b[j : stop + 1]
        kind = _kind(x, y)
        # Exonic membership switches at each boundary. An odd number of
        # boundaries at one position toggles the difference between the paths.
        freq = Counter(pos for _, pos in x + y if pos is not None)
        sites = sorted(freq)
        variable = False
        regions = []
        for start, end in pairwise(sites):
            variable ^= bool(freq[start] % 2)
            if variable:
                regions.append((start, end))
        key = repr((chrom, strand, kind, sorted([x, y]))).encode()
        event_id = kind + ":" + sha256(key).hexdigest()[:20]
        yield (
            event_id,
            first,
            second,
            kind,
            chrom,
            strand,
            sites[0],
            sites[-1],
            tuple(regions),
            _junctions(x),
            _junctions(y),
        )


def compare(models):
    if len(models) < 2:
        raise ValueError("Select at least two transcripts with matching models.")
    if len({(m["chrom"], m["strand"]) for m in models.values()}) != 1:
        raise ValueError("All models must share a chromosome and strand.")
    model = next(iter(models.values()))
    chrom, strand = model["chrom"], "+" if model["strand"] == 1 else "-"
    paths = {tid: _path(m) for tid, m in models.items()}
    rows = (
        row
        for a, b in combinations(paths, 2)
        for row in _events(a, b, paths[a], paths[b], chrom, strand)
    )
    return pd.DataFrame.from_records(rows, columns=COLUMNS)


def transcript_events(
    adata,
    gene,
    groupby=None,
    *,
    transcripts=None,
    transcript_data=None,
    top_n=2,
    groups=None,
    layer="counts",
) -> pd.DataFrame:
    """Compare annotated exon paths for one gene, using the same selection as plots.

    AnnData ranks by mean PSI over covered groups or observations. A standalone
    TranscriptData uses annotation order. Specify two exact transcript IDs to
    compare a pair, or top_n=None to compare all pairs.

    One row per local difference. Genomic coordinates are zero-based, half-open.
    start and end span a bubble, regions are its actual differing exonic bases.
    junctions_a and junctions_b contain local introns. Event IDs are independent
    of pair order. Identical exon chains give no rows, even if CDS labels differ.
    TSS and TES are annotated boundaries, without evidence of initiation or
    cleavage. SE, RI, A5SS, A3SS, MXE, AFE and ALE require simple local paths.
    Other changes are COMPLEX. No read-level support is inferred.
    """
    return compare(select(adata, gene, groupby, transcripts, top_n, groups, layer, transcript_data))
