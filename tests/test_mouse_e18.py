"""Verify the bundled E18 panels against their individual SiCeLoRe count tables."""

import numpy as np
import pandas as pd
import pytest
from scipy import sparse

import allos as al


@pytest.mark.parametrize(
    "sample, accession, shape, empty, totals",
    [
        ("s190", "GSM3748087", (190, 27), 1, [73, 568, 1381, 9, 595, 840, 36]),
        ("s951", "GSM3748089", (951, 34), 6, [317, 3155, 5281, 31, 2840, 4463, 43]),
    ],
)
def test_e18_panel(sample, accession, shape, empty, totals):
    a = al.datasets.mouse_e18(sample)
    assert a.shape == shape and a.uns["counts_accession"] == accession
    assert a.obs_names.is_unique and a.obs_names.str.fullmatch("[ACGT]{16}").all()
    assert a.obs["barcode"].tolist() == a.obs_names.tolist()
    assert "sample" not in a.obs
    assert a.var_names.is_unique and a.var_names.str.fullmatch(r"ENSMUST\d+\.\d+").all()
    counts = a.layers["counts"]
    assert sparse.isspmatrix_csr(counts) and np.issubdtype(counts.dtype, np.integer)
    assert (counts.sum(axis=1) == 0).sum() == empty
    by_id = pd.Series(np.asarray(counts.sum(axis=0)).ravel(), index=a.var_names)
    genes = ["Bin1", "Clta", "Gnas", "Mbp", "Myl6", "Pkm", "Snap25"]
    assert by_id.groupby(a.var.gene_symbol).sum().to_dict() == dict(zip(genes, totals, strict=True))
    a.X.data.fill(0)
    assert counts.sum() == sum(totals)
    assert al.datasets.mouse_e18(sample).X.sum() == sum(totals)


def test_e18_barcodes_and_features_before_join():
    a = al.datasets.mouse_e18()
    b = al.datasets.mouse_e18("s951")
    assert len(a.obs_names.intersection(b.obs_names)) == 13
    assert a.var_names.isin(b.var_names).all()
    assert b[:, ~b.var_names.isin(a.var_names)].layers["counts"].sum() == 35
    pd.testing.assert_series_equal(a.var.gene_symbol, b.var.loc[a.var_names, "gene_symbol"])


def test_e18_invalid_sample():
    with pytest.raises(ValueError, match="s190.*s951"):
        al.datasets.mouse_e18("s191")
