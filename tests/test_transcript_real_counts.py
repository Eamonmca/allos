"""Portable gene-level checks from the SiCeLoRe mouse matrix distributed with Allos."""

import csv
import gzip
from pathlib import Path

import anndata as ad
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from allos.quant_plots import plot_isoform_replicates_from_adata


@pytest.fixture(scope="module")
def mouse_sample():
    path = Path(__file__).resolve().parents[1] / "allos/resources/mouse/five_genes.tsv.gz"
    genes = {"Clta", "Myl6", "Pkm", "Rps24", "Tpm1"}
    transcripts, membership, counts = [], [], []
    with gzip.open(path, "rt") as source:
        reader = csv.reader(source, delimiter="\t")
        cells = next(reader)[2:]
        for gene, transcript, *values in reader:
            if gene in genes:
                transcripts.append(transcript)
                membership.append(gene)
                counts.append([int(value) for value in values])
    return ad.AnnData(
        sparse.csr_matrix(np.asarray(counts).T),
        obs=pd.DataFrame({"cohort": "all cells", "sample": "mouse_1"}, index=cells),
        var=pd.DataFrame({"geneId": membership}, index=transcripts),
    )


@pytest.mark.parametrize(
    "gene,transcript,count,total",
    [
        ("Clta", "ENSMUST00000107849.9", 348, 568),
        ("Myl6", "ENSMUST00000164181.1", 347, 595),
        ("Pkm", "ENSMUST00000034834.15", 405, 840),
        ("Rps24", "ENSMUST00000224699.1", 1, 3489),
        ("Tpm1", "ENSMUST00000113685.9", 12, 59),
    ],
)
def test_mouse_transcript_fraction(mouse_sample, gene, transcript, count, total):
    fig, selected, groups, data = plot_isoform_replicates_from_adata(
        mouse_sample, "cohort", "sample", gene_id=gene, transcripts=[transcript]
    )
    try:
        assert selected == [transcript] and groups == ["all cells"]
        assert data.replicates == {"all cells": ["mouse_1"]}
        assert mouse_sample[:, mouse_sample.var["geneId"] == gene].X.sum() == total
        np.testing.assert_allclose(data[0, 0], [count / total])
        np.testing.assert_allclose(fig.axes[0].lines[0].get_ydata(), [count / total])
    finally:
        plt.close(fig)
