"""Attribute gene-level usage changes to differences between annotated paths."""

from functools import cache
from numbers import Real

import numpy as np
import pandas as pd
from anndata import AnnData

from . import _genes
from ._events import COLUMNS, compare
from ._switch_results import prepare
from .transcript_data import MODELS, TranscriptData


def _pairs(rows, minimum):
    """Allocate the smaller retained side proportionally, preserving unmatched mass."""
    shift = (rows.psi_2 - rows.psi_1).to_numpy()
    ids = rows.transcript_id.to_numpy()
    gain = np.flatnonzero((shift > 1e-14) & (shift >= minimum - 1e-14))
    loss = np.flatnonzero((shift < -1e-14) & (-shift >= minimum - 1e-14))
    positive, negative = shift[gain].sum(), -shift[loss].sum()
    total = np.maximum(shift, 0).sum()
    for i in gain:
        for j in loss:
            yield ids[i], ids[j], -shift[i] * shift[j] / max(positive, negative), total
    remainder = total - min(positive, negative)
    if remainder > 1e-12:
        yield None, None, remainder, total


def _validate(adata, tx, keys):
    """Reject results for other genes and omissions even when a missing row had zero PSI."""
    codes, genes = _genes.gene_map(adata)
    pos = adata.var_names.get_indexer(tx.transcript_id)
    if (pos < 0).any():
        raise ValueError("Transcript IDs in results must exactly match adata.var_names.")
    source = genes.take(codes[pos])
    for key in ("gene_symbol", "gene_id"):
        if key in source and key in tx and not np.array_equal(source[key], tx[key]):
            raise ValueError(f"SwitchSearch {key} assignments disagree with adata.")
    # A comparison may legitimately exclude models absent from all its contributing panels.
    flags = adata.varm.get("allos_measured")
    required = np.ones(adata.n_vars, dtype=bool) if flags is None else flags.all(axis=1).to_numpy()
    sizes = np.bincount(codes[required], minlength=len(genes))
    grouped = tx[keys].assign(required=required[pos]).groupby(keys, observed=True)
    if not np.array_equal(grouped.required.transform("sum"), sizes[codes[pos]]):
        raise ValueError("Use complete transcript results including measured zero-count rows.")


def switch_events(
    adata: AnnData,
    results: pd.DataFrame,
    *,
    fdr=0.05,
    min_delta=0.10,
    effect="auto",
    min_delta_psi=0.01,
    transcript_data: TranscriptData | None = None,
) -> pd.DataFrame:
    """Describe annotated structural differences contributing to SwitchSearch hits.

    Pass the original AnnData and complete level="transcript" results. Screen genes
    by adjusted p <= fdr and Δπ >= min_delta. The auto effect uses replicate means
    for pseudobulk and pooled PSI otherwise. Use effect="pooled" to inspect the
    pooled effects of a pseudobulk test. The original gene FDR is unchanged.

    A gained transcript (transcript_a) has higher PSI in group_2. A lost
    transcript (transcript_b) has higher PSI in group_1. Match changes of at
    least min_delta_psi proportionally across all measured isoforms, including
    minor ones. A pair's mass is shared equally across its structural differences.
    Sum event_weight + unassigned_weight within a gene and contrast to recover
    total_shift (half the sum of absolute PSI changes, potentially larger than Δπ).
    REMAINDER denotes unmatched mass after thresholding. UNRESOLVED denotes missing
    models or identical paths. Zero shifts produce no rows. The annotations are
    descriptive and provide neither event-level tests nor direct read support.
    """
    from .get import transcripts

    if (
        isinstance(min_delta_psi, bool)
        or not isinstance(min_delta_psi, Real)
        or not 0 <= min_delta_psi <= 1
    ):
        raise ValueError("min_delta_psi must be a fraction in [0, 1].")
    _, tx, _ = prepare(results, fdr=fdr, min_delta=min_delta, effect=effect, detail=True)
    keys = ["group_1", "group_2", "gene_symbol"]
    if "gene_id" in tx:
        keys.append("gene_id")
    _validate(adata, tx, keys)
    hits = tx[tx.hit]
    td = transcript_data
    if not hits.empty and td is None and MODELS in adata.varm:
        td = transcripts(adata)
    if td is not None and not isinstance(td, TranscriptData):
        raise TypeError("Pass a TranscriptData from al.io.read_gtf() as transcript_data.")

    available = set()
    if td is not None:
        # Validate each locus once across all contrasts, including small isoforms.
        unique = hits.drop_duplicates("transcript_id")
        for gene, rows in unique.groupby(keys[2:], sort=False, observed=True):
            ids = pd.Index(rows.transcript_id)
            available.update(_genes.model_ids(adata, ids, gene, td))

    @cache
    def classify(gained, lost):
        if gained is None:
            return [], "below_threshold"
        if gained not in available or lost not in available:
            return [], "missing_model"
        events = compare({tid: td.arrays(tid) for tid in (gained, lost)}).to_dict("records")
        return events, "classified" if events else "identical_paths"

    columns = [
        *keys,
        "method",
        "effect",
        "source_gene_fdr",
        "delta_pi",
        "gained_transcript",
        "lost_transcript",
        "pair_mass",
        "total_shift",
        "event_weight",
        "unassigned_weight",
        "status",
        *COLUMNS,
    ]
    records = []
    for _, rows in hits.groupby(keys, sort=False, observed=True):
        first = rows.iloc[0]
        source = {key: first[key] for key in keys}
        replicate = first.method == "pseudobulk" and effect != "pooled"
        for gained, lost, mass, total in _pairs(rows, min_delta_psi):
            events, status = classify(gained, lost)
            pair = dict(
                **source,
                method=first.method,
                effect="replicate" if replicate else "pooled",
                source_gene_fdr=first.p_value_adj,
                delta_pi=first.effect,
                gained_transcript=gained,
                lost_transcript=lost,
                pair_mass=mass,
                total_shift=total,
                status=status,
            )
            if events:
                for event in events:
                    records.append(
                        dict(
                            **pair, **event, event_weight=mass / len(events), unassigned_weight=0.0
                        )
                    )
            else:
                kind = "REMAINDER" if gained is None else "UNRESOLVED"
                records.append(
                    dict(**pair, event_type=kind, event_weight=0.0, unassigned_weight=mass)
                )
    return pd.DataFrame.from_records(records, columns=columns)
