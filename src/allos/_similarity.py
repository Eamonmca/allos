"""Compare group means of per-observation isoform usage."""

import numpy as np
import pandas as pd
from anndata import AnnData
from scipy import sparse

from . import _aggregate, _genes
from ._usage import _groups, _ratio, _select


def _columns(adata, genes, operator, transcripts):
    """Keep all denominator partners and check their panels, even for hidden IDs."""
    ids = adata.var_names
    requested = _select(ids, transcripts, "transcripts")
    keep = np.ones(len(ids), dtype=bool)
    if transcripts is not None:
        keep = np.isin(genes, genes[ids.get_indexer(requested)])
    shared, union, _ = _aggregate.panels(adata, operator)
    if shared is not None:
        present = union.any(axis=1).to_numpy()
        if (keep & present & ~shared.all(axis=1).to_numpy()).any():
            raise ValueError("Selected genes have different transcript panels across libraries.")
        if not present.any() or (
            transcripts is not None and not requested.isin(ids[present]).all()
        ):
            raise ValueError("No measurements for requested transcripts in the selected groups.")
        keep &= present
    shown = ids[keep].get_indexer(requested) if transcripts is not None else slice(None)
    return keep, shown


def isoform_similarity(
    adata: AnnData,
    groupby: str,
    *,
    transcripts=None,
    layer: str = "counts",
    groups=None,
    cluster: bool = False,
) -> pd.DataFrame:
    """Return group-by-group Spearman correlations of mean cell or spot PSI.

    For each transcript, average its fraction of all counts for its gene over
    observations with nonzero gene coverage. Each covered observation has equal
    weight. Use original counts, since pooling loses these individual fractions.

    Pass exact transcript IDs to restrict the correlation, or omit for all
    measured transcripts. Their genes must have matching transcript panels in
    the selected groups. Each pair uses transcripts with coverage in both groups.
    Mean PSI is rounded to 12 decimal places before ranking to preserve ties
    across floating-point sums. Undefined correlations remain NaN. Set
    cluster=True for complete linkage on 1 − ρ, which requires all correlations
    to be defined.
    """
    _aggregate.design(adata, groupby, None, None)
    genes, _ = _genes.gene_map(adata)
    if "pseudobulk" in adata.uns.get("allos", {}) or "psbulk_cells" in adata.obs:
        raise ValueError("Mean cell or spot PSI cannot be recovered from pseudobulk counts.")
    labels, codes = _groups(adata, groupby, groups)
    operator = _aggregate.bins(codes, len(labels))
    keep, shown = _columns(adata, genes, operator, transcripts)
    counts = _genes.count_layer(adata, layer, None if keep.all() else keep)
    counts = sparse.csr_matrix(counts)
    genes, names = pd.factorize(genes[keep], sort=False)
    totals = _genes.aggregate(counts, genes, len(names))

    # Divide only stored counts. True zeros enter through the gene coverage
    # divisor, so an uncovered cell and a measured zero contribute differently.
    values = counts[:, shown].tocoo()
    values.eliminate_zeros()
    if values.nnz:
        den = totals[values.row, genes[shown][values.col]]
        values.data = values.data / np.asarray(den).ravel()
    sums = (operator @ values).toarray()
    coverage = (operator @ (totals > 0)).toarray()[:, genes[shown]]
    means = _ratio(sums.ravel(), coverage.ravel()).reshape(sums.shape)
    sim = pd.DataFrame(means.T.round(12), columns=labels.rename(groupby)).corr(method="spearman")
    if cluster:
        from scipy.cluster.hierarchy import leaves_list, linkage
        from scipy.spatial.distance import squareform

        if not np.isfinite(sim.to_numpy()).all():
            raise ValueError("Clustering requires defined correlations for every group pair.")
        if len(sim) > 1:
            distance = np.maximum(0, 1 - sim.to_numpy())
            order = leaves_list(linkage(squareform(distance, checks=False), method="complete"))
            sim = sim.iloc[order, order]
    return sim
