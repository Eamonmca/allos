"""Fit replicate-aware differential usage on group-by-replicate counts."""

import numpy as np
import pandas as pd

from ._usage import _dense


def select(meta, summed, i, j, *, min_cells, min_replicates, paired):
    """Filter samples before resolving shared IDs and complete donor pairs."""
    keep = meta.group.isin([i, j]) & meta.cells.ge(min_cells)
    keep &= np.asarray(summed.sum(axis=1)).ravel() > 0
    shared = set(meta.rep[keep & meta.group.eq(i)]) & set(meta.rep[keep & meta.group.eq(j)])
    if paired is False and shared:
        raise ValueError("Shared replicate IDs require paired=True or paired=None.")
    block = bool(shared) if paired is None else paired
    if block:
        keep &= meta.rep.isin(shared)
    sub = meta.loc[keep]
    mask = sub.group.eq(i).to_numpy()
    if min(mask.sum(), (~mask).sum()) < min_replicates:
        return None
    return sub, summed[keep.to_numpy()], mask, block


def _design(sub, mask, block, covariates):
    """The last coefficient always compares the first group with the second."""
    columns = [np.ones(len(mask))]
    if block:
        columns.append(pd.get_dummies(sub.rep.to_numpy(), drop_first=True, dtype=float))
    for k, name in enumerate(covariates):
        values = sub[f"v{k}"]
        if values.nunique() < 2:
            raise ValueError(f"Constant covariate {name!r} in this contrast.")
        if pd.api.types.is_numeric_dtype(values):
            columns.append(values.to_numpy(float) - values.mean())
        else:
            columns.append(pd.get_dummies(values.to_numpy(), drop_first=True, dtype=float))
    design = np.column_stack([*columns, mask.astype(float)])
    if not np.isfinite(design).all() or np.linalg.matrix_rank(design) < design.shape[1]:
        raise ValueError("Non-finite or rank-deficient design. Check covariates and donor blocks.")
    if design.shape[0] <= design.shape[1]:
        raise ValueError("No residual degrees of freedom in the proposed design.")
    return design


def _pvalues(values, labels, expected):
    """diff_splice sorts features by gene. Match its identifiers explicitly."""
    index = pd.Index(labels)
    if not index.is_unique or len(index) != len(expected) or not index.isin(expected).all():
        raise ValueError("Unexpected gene or transcript IDs returned by edgePython.")
    result = pd.Series(np.asarray(values, dtype=float), index=index)
    if not result.between(0, 1).all():
        raise ValueError("Invalid edgePython p-values. Check sample variation and model fit.")
    return result.reindex(expected)


def fit(sub, mat, mask, block, covariates, gene_codes, tx_ids, keep):
    """Use edgePython quasi-likelihood diff_splice on retained transcripts."""
    design = _design(sub, mask, block, covariates)
    model = _dense(mat[:, keep]).T
    if (model.sum(axis=0) == 0).any():
        raise ValueError("Empty model library after transcript filtering.")
    try:
        import numba
        from edgepython.dgelist import make_dgelist
        from edgepython.dispersion import estimate_disp
        from edgepython.glm_fit import glm_ql_fit
        from edgepython.normalization import calc_norm_factors
        from edgepython.splicing import diff_splice
    except ImportError as exc:
        raise ImportError(
            "Install allos[switch] to use edgePython for pseudobulk testing."
        ) from exc

    annotation = pd.DataFrame({"GeneID": gene_codes[keep], "TranscriptID": tx_ids[keep]})
    # Avoid launching a full Numba thread pool for every small donor block.
    threads = numba.get_num_threads()
    try:
        numba.set_num_threads(1)
        y = make_dgelist(
            counts=model,
            group=design[:, -1],
            lib_size=np.asarray(mat.sum(axis=1)).ravel(),
            genes=annotation,
        )
        y = estimate_disp(calc_norm_factors(y), design=design)
        ql = glm_ql_fit(y, design=design)
        result = diff_splice(
            ql, coef=design.shape[1] - 1, geneid="GeneID", prior_count=0.125, verbose=False
        )
    finally:
        numba.set_num_threads(threads)
    genes = _pvalues(
        result["gene.p.value"], result["gene.genes"]["GeneID"], pd.unique(gene_codes[keep])
    )
    transcripts = _pvalues(result["exon.p.value"], result["genes"]["TranscriptID"], tx_ids[keep])
    return genes, transcripts
