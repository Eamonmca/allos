"""Tests on pooled counts and full-gene effects shared by both SwitchSearch methods."""

from hashlib import blake2b

import numpy as np
import pandas as pd
from scipy.special import gammaln
from scipy.stats import chi2, fisher_exact, random_table

from ._usage import _ratio


def _fisher_mc(table, n_sim, rng):
    """Fixed margins. Conditional probabilities are proportional to 1 / prod(count!)."""
    target = gammaln(table + 1.0).sum()
    cutoff = target - 64 * np.finfo(float).eps * max(target, 1)
    rows, cols = table.sum(axis=1), table.sum(axis=0)
    # Bound memory for wide genes and reuse log-factorials for small counts.
    largest = int(cols.max())
    lookup = gammaln(np.arange(largest + 1) + 1.0) if largest <= 50_000 else None
    batch = max(1, min(2048, 200_000 // table.size))
    extreme = 0
    for start in range(0, n_sim, batch):
        draws = random_table.rvs(rows, cols, size=min(n_sim - start, batch), random_state=rng)
        terms = lookup[draws] if lookup is not None else gammaln(draws + 1.0)
        extreme += np.count_nonzero(terms.sum(axis=(1, 2)) >= cutoff)
    return (extreme + 1) / (n_sim + 1)


def pooled(a, b, codes, keep, eligible, n_sim, seed, ids, pair):
    """Vectorised Pearson tests, with conditional tests for sparse or unbalanced tables."""
    selected = np.flatnonzero(eligible)
    # At most one extra column per gene. It never counts towards eligibility.
    x, y, g = a[keep], b[keep], codes[keep]
    left = np.zeros(len(eligible), dtype=np.int64)
    right = np.zeros_like(left)
    np.add.at(left, codes[~keep], a[~keep])
    np.add.at(right, codes[~keep], b[~keep])
    other = np.flatnonzero(eligible & (left + right > 0))
    x, y, g = np.r_[x, left[other]], np.r_[y, right[other]], np.r_[g, other]
    total = x.astype(float) + y
    ex = total * np.bincount(g, weights=x)[g] / np.bincount(g, weights=total)[g]
    ey = total * np.bincount(g, weights=y)[g] / np.bincount(g, weights=total)[g]
    stat = np.bincount(g, weights=(x - ex) ** 2 / ex + (y - ey) ** 2 / ey)
    sizes = np.bincount(g)
    p = chi2.sf(stat[selected], sizes[selected] - 1)
    tests = np.full(len(p), "chi2", dtype=object)
    low = np.zeros(len(eligible), dtype=bool)
    # Strong depth imbalance can distort the far Pearson tail even above
    # five expected counts. Routing depends only on row and column margins.
    low[g[(np.minimum(ex, ey) < 5) | (np.maximum(ex, ey) > 2 * np.minimum(ex, ey))]] = True
    if low.any():
        # Label the residual separately from the retained transcript IDs.
        labels = np.concatenate((ids[keep].to_numpy(dtype=str), np.full(len(other), "")))
        order = np.lexsort((labels, g))
        ends = np.r_[0, sizes.cumsum()]
        exact = {}
        for pos in np.flatnonzero(low[selected]):
            k = selected[pos]
            ix = order[ends[k] : ends[k + 1]]
            table = np.stack((x[ix], y[ix]))
            if tuple(table[0]) > tuple(table[1]):
                table = table[::-1]
            if len(ix) == 2:
                key = tuple(table.ravel())
                if key not in exact:
                    exact[key] = fisher_exact(table).pvalue
                p[pos] = exact[key]
                tests[pos] = "fisher"
            else:
                # Seed by stable labels, independent of unrelated genes or column order.
                key = (sorted(map(str, pair)), labels[ix].tolist())
                digest = blake2b(repr(key).encode(), digest_size=16).digest()
                rng = np.random.default_rng([seed, int.from_bytes(digest, "little")])
                p[pos] = _fisher_mc(table, n_sim, rng)
                tests[pos] = "fisher_mc"
    return tests, p


def _top_two(shift, codes, n):
    """Sum the two largest positive shifts per gene, resolving ties once."""
    first = np.zeros(n)
    np.maximum.at(first, codes, shift)
    pos = np.full(n, len(shift))
    rows = np.arange(len(shift))
    np.minimum.at(pos, codes, np.where(shift == first[codes], rows, len(shift)))
    second = np.zeros(n)
    np.maximum.at(second, codes, np.where(rows == pos[codes], 0, shift))
    return first + second


def _dominant(counts, codes, n, ids, keep):
    maximum = np.zeros(n, dtype=counts.dtype)
    np.maximum.at(maximum, codes, counts)
    winner = counts == maximum[codes]
    unique = np.bincount(codes[winner], minlength=n) == 1
    chosen = winner & unique[codes]
    names = np.full(n, None, dtype=object)
    supported = np.zeros(n, dtype=bool)
    names[codes[chosen]] = ids[chosen]
    supported[codes[chosen]] = keep[chosen]
    return names, supported


def effects(rows, ids, codes, keep, a, b, totals, detail, active, means=None):
    """Describe the same transcripts with count weighting and optional equal weighting."""
    n = len(totals)
    ids, codes, keep = ids[active], codes[active], keep[active]
    tx = pd.DataFrame(index=codes) if detail else None
    if detail:
        tx["transcript_id"] = ids.to_numpy()
        tx["tested"] = keep

    def describe(prefix, values):
        delta = np.zeros(len(ids))
        supported = np.ones(n, dtype=bool)
        for side, value in enumerate(values, 1):
            if prefix:
                psi = value[active]
                # Roundoff in an average should not create a unique leader.
                ranking = np.round(psi, 14)
            else:
                ranking = value[active]
                den = totals[:, side - 1]
                psi = _ratio(ranking, den[codes])
                rows[f"gene_count_{side}"] = den[rows.index]
                if detail:
                    tx[f"count_{side}"] = ranking
            delta += psi if side == 1 else -psi
            names, valid = _dominant(ranking, codes, n, ids, keep)
            supported &= valid
            rows[f"{prefix}dominant_transcript_{side}"] = names[rows.index]
            if detail:
                tx[f"{prefix}psi_{side}"] = psi
        rows[f"{prefix}dominance_switch"] = supported[rows.index] & rows[
            f"{prefix}dominant_transcript_1"
        ].ne(rows[f"{prefix}dominant_transcript_2"])
        magnitude = np.maximum(_top_two(delta, codes, n), _top_two(-delta, codes, n))
        rows[f"{prefix}delta_pi"] = np.minimum(magnitude[rows.index], 1.0)
        if detail:
            tx[f"{prefix}delta_psi"] = delta

    describe("", (a, b))
    if means is not None:
        describe("replicate_", means)
    return tx
