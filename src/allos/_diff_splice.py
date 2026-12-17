"""Fit replicate-aware differential usage on group-by-replicate counts."""

import numpy as np
import pandas as pd
from scipy import sparse

from . import _genes
from ._usage import _dense, _ratio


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


def replicate_usage(sub, mat, mask, block, genes, keep, size, min_gene_counts, min_counts):
    """Match covered profiles, then compute transcript support and mean full-gene PSI."""
    mat = sparse.csr_matrix(mat)
    if block:
        # Match by ID rather than relying on the order of the profiles.
        partner = sub.groupby("rep", observed=True, sort=False).indices
        other = np.empty(len(mask), dtype=int)
        for i, j in partner.values():
            other[i], other[j] = j, i

    totals = _genes.aggregate(mat, genes, size)
    # Dropping low-support isoforms may leave a profile without any fitted
    # counts. Only remove features, so the support rule always converges.
    while True:
        covered = _genes.aggregate(mat[:, keep], genes[keep], size) >= min_gene_counts
        valid = covered.multiply(covered[other]) if block else covered
        counts = np.asarray(mat.multiply(valid[:, genes]).sum(axis=0)).ravel()
        full = np.asarray(totals.multiply(valid).sum(axis=0)).ravel()
        retained = keep & (counts >= min_counts) & (counts >= 0.01 * full[genes])
        if np.array_equal(keep, retained):
            break
        keep = retained

    n1, n2 = (np.asarray(covered[m].sum(axis=0)).ravel() for m in (mask, ~mask))
    n_pairs = np.asarray(valid[mask].sum(axis=0)).ravel() if block else None
    # One weight per covered gene and sample, shared by every measured isoform.
    weights = totals.multiply(valid).astype(float).tocsr()
    weights.eliminate_zeros()
    np.reciprocal(weights.data, out=weights.data)
    usage = mat.multiply(weights[:, genes]).tocsr()
    means = tuple(
        _ratio(np.asarray(usage[m].sum(axis=0)).ravel(), n[genes])
        for m, n in zip((mask, ~mask), (n_pairs, n_pairs) if block else (n1, n2), strict=True)
    )
    return keep, valid, n1, n2, n_pairs, means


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


def fit(sub, mat, mask, block, covariates, gene_codes, tx_ids, keep, valid):
    """Share one fit per distinct coverage pattern, with no one-sided sample in a paired fit."""
    # Include other eligible genes covered throughout this subset for variance
    # estimation. Report each target gene once, on exactly its own samples.
    design = _design(sub, mask, block, covariates)
    groups = {}
    valid = valid.tocsc()
    valid.sort_indices()
    for gene in pd.unique(gene_codes[keep]):
        rows = valid.indices[valid.indptr[gene] : valid.indptr[gene + 1]]
        groups.setdefault(tuple(rows), []).append(gene)
    valid = valid.tocsr()
    gene_p, tx_p, constant = [], [], []
    for pattern, targets in groups.items():
        rows = np.asarray(pattern)
        local_design = design
        if len(rows) < len(mask):
            try:
                local_design = _design(sub.iloc[rows], mask[rows], block, covariates)
            except ValueError:
                # A globally valid covariate may be confounded on a subset.
                # Omit only those targets. The caller reports the skipped count.
                continue
        present = np.asarray(valid[rows].sum(axis=0)).ravel() == len(rows)
        subset = mat[rows]
        # Reference genes can lose an isoform when restricted to a subset.
        use = keep & present[gene_codes] & (np.asarray(subset.sum(axis=0)).ravel() > 0)
        use &= np.bincount(gene_codes[use], minlength=len(present))[gene_codes] >= 2
        # A zero-variance fit can yield F=inf and p=0 even for identical
        # proportions. Keep invariant genes in the multiple-testing family.
        codes = gene_codes[use]
        compact, unique = pd.factorize(codes)
        fitted = subset[:, use]
        model = _dense(fitted).T
        totals = _genes.aggregate(fitted, compact, len(unique)).toarray().T
        varying = np.ptp(model / totals[compact], axis=1) > 0
        flat = np.setdiff1d(targets, codes[varying])
        if len(flat):
            constant.extend(flat)
            gene_p.append(pd.Series(1.0, index=flat))
            tx_p.append(pd.Series(1.0, index=tx_ids[use & np.isin(gene_codes, flat)]))
            targets = np.setdiff1d(targets, flat)
            if not len(targets):
                continue
        gp, tp = _fit(local_design, subset, codes, tx_ids[use], model)
        gene_p.append(gp.loc[targets])
        tx_p.append(tp.loc[tx_ids[keep & np.isin(gene_codes, targets)]])
    if not gene_p:
        return pd.Series(dtype=float), pd.Series(dtype=float), constant
    return pd.concat(gene_p), pd.concat(tx_p), constant


def _fit(design, mat, codes, tx_ids, model):
    """Use edgePython quasi-likelihood diff_splice on retained transcripts."""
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

    annotation = pd.DataFrame({"GeneID": codes, "TranscriptID": tx_ids})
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
    if not all(np.isfinite(result[key]).all() for key in ("gene.F", "exon.F")):
        raise ValueError("Non-finite edgePython F statistic. Check sample variation and model fit.")
    genes = _pvalues(result["gene.p.value"], result["gene.genes"]["GeneID"], pd.unique(codes))
    transcripts = _pvalues(result["exon.p.value"], result["genes"]["TranscriptID"], tx_ids)
    return genes, transcripts
