"""Differential isoform usage with an explicit choice of experimental unit."""

from itertools import combinations
from typing import Literal
from warnings import warn

import numpy as np
import pandas as pd
from anndata import AnnData
from scipy.stats import false_discovery_control

from . import _aggregate, _diff_splice, _genes, _switch
from ._usage import _dense, _groups

__all__ = ["switch_search"]


def _integer(name, value, default, minimum=1):
    if value is None:
        return default
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}.")
    return int(value)


def _adjust(p):
    valid = p.notna()
    result = np.full(len(p), np.nan)
    if valid.any():
        result[valid] = false_discovery_control(p[valid].to_numpy())
    return result


def _finish(tables, details, columns, pairs):
    """Count each gene hypothesis once, even when requested at transcript level."""
    if not tables:
        result = pd.DataFrame(columns=columns)
    else:
        keys = range(len(tables))
        result = pd.concat(tables, keys=keys)
        result["p_value_adj"] = _adjust(result.p_value)
        if details:
            tx = pd.concat(details, keys=keys)
            if "transcript_p_value" in tx:
                tx["transcript_p_value_adj"] = _adjust(tx.transcript_p_value)
            result = pd.concat([result.reindex(tx.index), tx], axis=1)
        result = result[columns].sort_values(["p_value_adj", "p_value"], kind="stable")
        result = result.reset_index(drop=True)
    result.attrs["comparisons"] = pairs
    return result


def switch_search(
    adata: AnnData,
    groupby: str,
    *,
    method: Literal["pooled", "pseudobulk"],
    groups=None,
    level: Literal["gene", "transcript"] = "gene",
    layer: str = "counts",
    min_counts: int | None = None,
    replicate: str | None = None,
    paired: bool | None = None,
    min_cells: int | None = None,
    min_replicates: int | None = None,
    min_gene_counts: int | None = None,
    covariates=None,
    n_sim: int | None = None,
    seed: int | None = None,
) -> pd.DataFrame:
    """Compare transcript usage between pairs of observed groups.

    Use method="pooled" for exploratory screening on summed counts. Pearson's
    chi-square switches to two-sided Fisher when an expected count is <5 or
    gene totals differ by more than twofold. Wider tables then use Monte Carlo
    (n_sim=2000, seed=0). This screen does not model biological variation.

    Use method="pseudobulk" with replicate set to a biological sample or donor
    column for edgePython quasi-likelihood diff_splice (install allos[switch]).
    Keep samples with min_cells=10 and at least min_replicates=2 per group.
    Shared IDs imply complete pairs unless paired is set explicitly. Supply
    covariates as obs column names constant within each group-replicate pair.
    If all fitted transcript proportions are identical across the covered
    profiles, report test="constant_usage" and p=1 for the gene and fitted
    transcripts. These entries remain in the multiple-testing correction.

    Pass groups in the desired order. All pairs are used by default. Rows
    missing groupby labels are excluded. The named layer must contain raw
    transcript counts. Require two transcripts with min_counts across both
    groups combined (pooled, default 30; pseudobulk, default 10 and at least
    1% of the combined gene total). In pseudobulk, min_replicates also applies
    per gene to samples with at least min_gene_counts (default 1) counts on
    fitted transcripts. Paired comparisons require jointly covered donors.
    n_covered_1/2 give per-side coverage, n_pairs counts jointly covered donors.
    Fits share a design only among genes with the same covered profiles.
    Transcripts must meet the support rules on those profiles.

    Return all tested gene contrasts with Benjamini-Hochberg adjustment across
    the call. level="transcript" repeats gene results for every transcript,
    including minor isoforms. Only pseudobulk adds transcript p-values.
    psi_1, psi_2 and delta_psi use pooled counts across retained profiles.
    Pseudobulk also returns replicate_psi_1, replicate_psi_2 and
    replicate_delta_psi, weighting each covered replicate equally (only
    jointly covered donors when paired). Both use all assigned transcripts
    in the gene denominator. Both differences are group_1 minus group_2.
    delta_pi is the larger of the sums of the two largest positive or negative
    changes in absolute value. A dominance switch requires distinct, unique,
    individually tested leaders. The replicate_ prefix denotes effects derived
    from mean replicate PSI. Input is unchanged. For pseudobulk, the result
    attrs["skipped_coverage"] and attrs["skipped_design"] count exclusions
    for insufficient support and non-estimable sample subsets per comparison.
    """
    if method not in ("pooled", "pseudobulk"):
        raise ValueError("Choose method='pooled' or method='pseudobulk'.")
    if level not in ("gene", "transcript"):
        raise ValueError("Choose level='gene' or level='transcript'.")
    covariates = _aggregate.design(adata, groupby, replicate, covariates)
    bulk = method == "pseudobulk"
    min_counts = _integer("min_counts", min_counts, 10 if bulk else 30)
    if bulk:
        if not isinstance(replicate, str) or replicate == groupby or replicate not in adata.obs:
            raise ValueError("pseudobulk requires a distinct replicate column in obs.")
        if seed is not None or n_sim is not None:
            raise ValueError("seed and n_sim apply only to pooled screening.")
        if paired is not None and not isinstance(paired, bool):
            raise ValueError("paired must be True, False or None.")
        min_cells = _integer("min_cells", min_cells, 10)
        min_gene_counts = _integer("min_gene_counts", min_gene_counts, 1)
        min_replicates = _integer("min_replicates", min_replicates, 2, 2)
    else:
        if covariates or any(
            v is not None for v in (replicate, paired, min_cells, min_replicates, min_gene_counts)
        ):
            raise ValueError("Replicate and design options require method='pseudobulk'.")
        n_sim = _integer("n_sim", n_sim, 2000)
        seed = _integer("seed", seed, 0, 0)

    labels, codes = _groups(adata, groupby, groups)
    if len(labels) < 2:
        raise ValueError("Select at least two observed groups.")
    genes, var = _genes.gene_map(adata)
    counts = _genes.count_layer(adata, layer)
    meta, summed, operator = _aggregate.aggregate(
        adata, counts, codes, len(labels), replicate, covariates
    )
    flags, union, panel = _aggregate.panels(adata, operator)
    warned = False
    columns = [
        *var.columns,
        "group_1",
        "group_2",
        "method",
        "test",
        "p_value",
        "p_value_adj",
        "delta_pi",
        "dominance_switch",
        "dominant_transcript_1",
        "dominant_transcript_2",
        "n_tested",
        "gene_count_1",
        "gene_count_2",
        "n_obs_1",
        "n_obs_2",
    ]
    if bulk:
        columns += [
            "n_replicates_1",
            "n_replicates_2",
            "paired",
            "n_covered_1",
            "n_covered_2",
            "n_pairs",
            "replicate_delta_pi",
            "replicate_dominance_switch",
            "replicate_dominant_transcript_1",
            "replicate_dominant_transcript_2",
        ]
    detail = level == "transcript"
    if detail:
        columns += ["transcript_id", "tested", "count_1", "count_2", "psi_1", "psi_2", "delta_psi"]
        if bulk:
            columns += [
                "replicate_psi_1",
                "replicate_psi_2",
                "replicate_delta_psi",
                "transcript_p_value",
                "transcript_p_value_adj",
            ]

    tables, details, pairs = [], [], []
    skipped = []
    skipped_design = []
    var = var.reset_index(drop=True)
    for i, j in combinations(range(len(labels)), 2):
        pair = (labels[i], labels[j])
        pairs.append(pair)
        if bulk:
            chosen = _diff_splice.select(
                meta,
                summed,
                i,
                j,
                min_cells=min_cells,
                min_replicates=min_replicates,
                paired=paired,
            )
            if chosen is None:
                warn(
                    f"Skipping {pair}: fewer than {min_replicates} biological replicates per group after filtering and pairing.",
                    stacklevel=2,
                )
                continue
            sub, mat, mask, block = chosen
            a, b = (np.asarray(mat[m].sum(axis=0)).ravel() for m in (mask, ~mask))
            n1, n2 = sub.cells[mask].sum(), sub.cells[~mask].sum()
        else:
            a, b = _dense(summed[[i, j]])
            n1, n2 = meta.cells[i], meta.cells[j]

        totals = np.zeros((len(var), 2), dtype=np.int64)
        np.add.at(totals, genes, np.column_stack((a, b)))
        # Condition transcript selection on the margins, never the observed split.
        keep = a + b >= min_counts
        measured = np.ones(len(genes), dtype=bool)
        if flags is not None:
            rows_used = sub.index if bulk else [i, j]
            used = np.unique(panel[rows_used])
            measured = union.iloc[:, used].any(axis=1).to_numpy()
            partial = measured & ~flags.iloc[:, used].all(axis=1).to_numpy()
            if partial.any() and not warned:
                warn(
                    "Transcript panels differ. Skipping genes with unmeasured transcripts "
                    "in some contributing libraries. Check varm['allos_measured'].",
                    stacklevel=2,
                )
                warned = True
            if ((a + b > 0) & ~measured).any():
                raise ValueError("Counts found for an unmeasured transcript.")
            keep &= measured
        support = np.bincount(genes[keep], minlength=len(var))
        eligible = (totals > 0).all(axis=1) & (support >= 2)
        if flags is not None:
            eligible[genes[partial]] = False
        means = None
        if bulk and eligible.any():
            keep, valid, n_a, n_b, n_joint, means = _diff_splice.replicate_usage(
                sub,
                mat,
                mask,
                block,
                genes,
                keep & eligible[genes],
                len(var),
                min_gene_counts,
                min_counts,
            )
            covered = n_joint if block else np.minimum(n_a, n_b)
            support = np.bincount(genes[keep], minlength=len(var))
            removed = eligible & ((covered < min_replicates) | (support < 2))
            if removed.any():
                skipped.append((pair[0], pair[1], int(removed.sum())))
                eligible[removed] = False
        if not eligible.any():
            continue
        keep &= eligible[genes]
        if bulk:
            gene_p, tx_p, constant = _diff_splice.fit(
                sub, mat, mask, block, covariates, genes, adata.var_names, keep, valid
            )
            missing = int(eligible.sum() - len(gene_p))
            if missing:
                skipped_design.append((*pair, missing))
                warn(
                    f"Skipping {missing} genes in {pair}: the design cannot be estimated "
                    "on their covered replicates. Check covariates and residual degrees of freedom.",
                    stacklevel=2,
                )
                eligible &= var.index.isin(gene_p.index)
                if not eligible.any():
                    continue
        active = eligible[genes] & measured
        rows = var.loc[eligible].copy()
        rows["group_1"] = [pair[0]] * len(rows)
        rows["group_2"] = [pair[1]] * len(rows)
        rows["method"] = method
        rows["n_obs_1"], rows["n_obs_2"] = n1, n2
        rows["n_tested"] = support[eligible]
        if bulk:
            rows["test"], rows["p_value"] = "edgepython_ql", gene_p
            rows.loc[constant, "test"] = "constant_usage"
            rows["paired"] = block
            rows["n_covered_1"], rows["n_covered_2"] = n_a[eligible], n_b[eligible]
            rows["n_pairs"] = pd.array(
                n_joint[eligible] if block else [pd.NA] * len(rows), dtype="Int64"
            )
            rows["n_replicates_1"], rows["n_replicates_2"] = mask.sum(), (~mask).sum()
        else:
            rows["test"], rows["p_value"] = _switch.pooled(
                a, b, genes, keep, eligible, n_sim, seed, adata.var_names, pair
            )
        tx = _switch.effects(
            rows, adata.var_names, genes, keep, a, b, totals, detail, active, means
        )
        tables.append(rows)
        if detail:
            if bulk:
                tx["transcript_p_value"] = tx.transcript_id.map(tx_p)
            details.append(tx)
    result = _finish(tables, details, columns, pairs)
    if bulk:
        result.attrs["skipped_coverage"] = skipped
        result.attrs["skipped_design"] = skipped_design
    return result
