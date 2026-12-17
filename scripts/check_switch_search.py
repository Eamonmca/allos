"""Run with allos[switch] installed. Use --runs 250 for the full check."""

import argparse

import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.stats import false_discovery_control

import allos as al


def run(seed, paired=False, spikes=0):
    """Simulate 150 two-transcript genes in six samples per condition."""
    rng = np.random.default_rng(seed)
    baseline = rng.uniform(-1, 1, 150)
    baseline[:spikes] = rng.uniform(-0.12, 0.12, spikes)
    donor = np.arange(12) % (6 if paired else 12)
    arm = np.repeat(["A", "B"], 6)
    logit = baseline + rng.normal(0, 0.35, (12, 150))[donor] + rng.normal(0, 0.12, (12, 150))
    logit[:, :spikes] += np.where(arm == "A", 0.75, -0.75)[:, None]
    depth = rng.lognormal(0, 0.32, (12, 1))
    total = rng.poisson(depth * rng.uniform(60, 220, 150))
    first = rng.binomial(total, expit(logit))
    counts = np.column_stack([first, total - first])
    obs = pd.DataFrame({"arm": arm, "donor": donor}, index=[f"s{i}" for i in range(12)])
    genes = [f"g{i}" for i in range(150)]
    var = pd.DataFrame({"gene_symbol": genes * 2}, index=[f"t{i}" for i in range(300)])
    adata = al.io.from_counts(counts, obs=obs, var=var)
    # Each row already represents a sample. Bypass the cell-count filter.
    tab = al.tl.switch_search(
        adata,
        "arm",
        groups=["A", "B"],
        method="pseudobulk",
        replicate="donor",
        paired=paired,
        min_cells=1,
        level="transcript",
    )
    tab = tab.set_index("transcript_id").loc[var.index[:150]]
    psi = first / total
    expected = psi[:6].mean(0) - psi[6:].mean(0)
    np.testing.assert_allclose(tab.replicate_delta_psi, expected, atol=1e-14)
    pooled = first[:6].sum(0) / total[:6].sum(0) - first[6:].sum(0) / total[6:].sum(0)
    np.testing.assert_allclose(tab.delta_psi, pooled, atol=1e-14)
    np.testing.assert_allclose(tab.p_value_adj, false_discovery_control(tab.p_value.to_numpy()))
    hit = tab.p_value_adj.to_numpy() <= 0.05
    assert (expected[:spikes][hit[:spikes]] > 0).all()
    return hit[:spikes].sum(), hit[spikes:].sum()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=int, default=100)
    n = parser.parse_args().runs
    for paired in (False, True):
        null = np.array([run(seed, paired)[1] for seed in range(27001, 27001 + n)])
        m = min(n, 48)
        positives = sum(run(seed, paired, 30)[0] for seed in range(27001, 27001 + m))
        print(
            f"paired={paired} | null datasets with any BH hit {sum(null > 0)}/{n}"
            f" | total false hits {null.sum()} | spike detection {positives}/{30 * m}",
            flush=True,
        )
