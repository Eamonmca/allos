"""One definition of a displayed SwitchSearch hit, independent of plotting."""

from numbers import Real

import numpy as np
import pandas as pd

_PAIR = ["group_1", "group_2"]


def _keys(frame):
    return [*_PAIR, "gene_id" if "gene_id" in frame else "gene_symbol"]


def _require(frame, columns):
    missing = set(columns) - set(frame)
    if missing:
        raise ValueError(f"Missing SwitchSearch columns: {sorted(missing)}.")


def prepare(frame, *, fdr=0.05, min_delta=0.10, effect="auto", detail=False):
    """Validate one original family of tests without recomputing adjusted p-values."""
    if not isinstance(frame, pd.DataFrame):
        raise TypeError("Pass a DataFrame from tl.switch_search.")
    for name, value in (("fdr", fdr), ("min_delta", min_delta)):
        if not isinstance(value, Real) or isinstance(value, bool) or not 0 <= value <= 1:
            raise ValueError(f"{name} must be a fraction in [0, 1].")
    if not fdr:
        raise ValueError("fdr must be positive.")
    if effect not in ("auto", "replicate", "pooled"):
        raise ValueError("Choose effect='auto', 'replicate' or 'pooled'.")
    keys = _keys(frame)
    _require(frame, [*keys, "gene_symbol", "p_value_adj", "method"])
    for col in ("method", "section", "analysis", "library"):
        if col in frame and frame[col].nunique(dropna=False) > 1:
            raise ValueError(f"Select one {col} and one SwitchSearch call per result table.")
    if (
        frame[[*keys, "gene_symbol"]].isna().any().any()
        or not frame.method.isin(["pooled", "pseudobulk"]).all()
    ):
        raise ValueError("Missing or invalid gene, group or SwitchSearch method.")
    bulk = "replicate_delta_pi" in frame if frame.empty else frame.method.iloc[0] == "pseudobulk"
    if effect == "replicate" and not bulk:
        raise ValueError("Replicate effects require method='pseudobulk'.")
    prefix = "replicate_" if bulk and effect != "pooled" else ""
    delta, leader = prefix + "delta_pi", prefix + "dominance_switch"
    _require(frame, [delta, leader])
    pairs = list(
        dict.fromkeys(
            [
                *map(tuple, frame.attrs.get("comparisons", [])),
                *frame[_PAIR].drop_duplicates().itertuples(index=False, name=None),
            ]
        )
    )
    seen = set()
    for a, b in pairs:
        if a == b or (b, a) in seen:
            raise ValueError("Use one orientation per pair of distinct groups.")
        seen.add((a, b))
    cols = list(dict.fromkeys([*keys, "gene_symbol", "p_value_adj", delta, leader]))
    genes = frame[cols].drop_duplicates().copy()
    if genes.duplicated(keys).any() or ("transcript_id" not in frame and len(genes) != len(frame)):
        raise ValueError("Conflicting or duplicated gene tests within a comparison.")
    for column in ("p_value_adj", delta):
        if not genes.empty and (
            not pd.api.types.is_numeric_dtype(genes[column])
            or not genes[column].between(0, 1).fillna(False).all()
        ):
            raise ValueError(f"{column} must contain finite values in [0, 1].")
    if not genes[leader].isin([True, False]).all():
        raise ValueError(f"{leader} must contain booleans.")

    def classify(rows):
        return rows.assign(
            effect=rows[delta].astype(float),
            leader=rows[leader].astype(bool),
            hit=(rows.p_value_adj <= fdr) & (rows[delta] >= min_delta),
        )

    genes = classify(genes)
    if not detail:
        return genes, None, pairs
    if "transcript_id" not in frame:
        raise ValueError("Use level='transcript' with all measured transcripts.")
    fields = ("psi_1", "psi_2", "delta_psi")
    _require(frame, ["tested", *(prefix + k for k in fields)])
    if frame.transcript_id.isna().any() or frame.duplicated([*keys, "transcript_id"]).any():
        raise ValueError("Expected one row per transcript per comparison.")
    if not frame.tested.isin([True, False]).all():
        raise ValueError("tested must contain booleans.")
    tx = classify(frame)
    tx["tested"] = tx.tested.astype(bool)
    for k in fields:
        tx[k] = tx[prefix + k].astype(float)
    psi = tx[["psi_1", "psi_2"]]
    if (
        not np.isfinite(psi).all().all()
        or (psi < 0).any().any()
        or (psi > 1 + 1e-12).any().any()
        or not np.allclose(tx.delta_psi, tx.psi_1 - tx.psi_2)
        or not np.allclose(tx.groupby(keys, observed=True)[["psi_1", "psi_2"]].sum(), 1)
    ):
        raise ValueError("Use complete transcript results with consistent PSI for each gene.")
    return genes, tx, pairs


def representative(tx):
    """Select the largest tested absolute shift, resolving numerical ties by transcript ID."""
    ranked = tx.loc[tx.tested].copy()
    ranked["magnitude"] = ranked.delta_psi.abs().round(14)
    return ranked.sort_values(
        ["magnitude", "transcript_id"], ascending=[False, True]
    ).drop_duplicates(_keys(tx))


def select_pairs(available, pairs):
    if pairs is None:
        pairs = available
    elif (
        isinstance(pairs, (tuple, list))
        and len(pairs) == 2
        and not isinstance(pairs[0], (tuple, list))
    ):
        pairs = [pairs]
    selected = [tuple(p) for p in pairs]
    if not selected or len(set(selected)) != len(selected) or not set(selected).issubset(available):
        raise ValueError("Select unique, ordered pairs from the original comparisons.")
    return selected


def switch_matrix(
    results, *, groups=None, stat="hits", fdr=0.05, min_delta=0.10, effect="auto"
) -> pd.DataFrame:
    """Summarise one complete SwitchSearch call as a symmetric group matrix.

    Use gene or transcript output. Each tested gene counts once per pair. A hit
    has gene-level adjusted p <= fdr and Δπ >= min_delta. Both cutoffs are
    fractions. 'leaders' counts hits with a supported change of leading
    transcript. 'tested' counts eligible genes. 'fraction' is hits / tested.
    Missing contrasts and the diagonal are NaN. A tested pair can have zero hits.

    With effect='auto', pseudobulk uses equal-weight replicate means and pooled
    uses pooled counts. Choose 'pooled' to display pooled effects for either
    method. This never changes the original tests or their BH adjustment.
    Use groups to specify a subset, order, or missing groups after a CSV round trip.
    """
    if stat not in ("hits", "leaders", "tested", "fraction"):
        raise ValueError("Choose stat='hits', 'leaders', 'tested' or 'fraction'.")
    genes, _, pairs = prepare(results, fdr=fdr, min_delta=min_delta, effect=effect)
    if groups is None:
        groups = list(dict.fromkeys(g for pair in pairs for g in pair))
    if isinstance(groups, str):
        raise ValueError("Provide at least two unique groups.")
    labels = pd.Index(groups)
    if len(labels) < 2 or labels.hasnans or not labels.is_unique:
        raise ValueError("Provide at least two unique groups.")
    matrix = pd.DataFrame(np.nan, index=labels, columns=labels)
    for (a, b), rows in genes.groupby(_PAIR, observed=True, sort=False):
        if a in labels and b in labels:
            values = {
                "hits": rows.hit.sum(),
                "leaders": (rows.hit & rows.leader).sum(),
                "tested": len(rows),
                "fraction": rows.hit.mean(),
            }
            matrix.loc[a, b] = matrix.loc[b, a] = values[stat]
    return matrix
