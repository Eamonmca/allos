"""Optional Streamlit integration for shared counts and concurrent PNG previews."""

from concurrent.futures import ThreadPoolExecutor

import matplotlib.pyplot as plt
import numpy as np
import pytest
from scipy import sparse

pytest.importorskip("streamlit")
import streamlit_transcript_plots as dashboard
from transcript_plot_gallery import synthetic, CELL_TYPE


def test_dashboard_reads_only_requested_h5ad_elements(tmp_path, monkeypatch):
    data, _, _ = synthetic(tmp_path, n=2)
    data.layers["counts"] = sparse.csr_matrix(data.X) * 2
    source = tmp_path / "example.h5ad"
    data.write_h5ad(source)
    loads = []
    read = dashboard.read_elem

    def track(node):
        loads.append(node.name)
        return read(node)

    monkeypatch.setattr(dashboard, "read_elem", track)
    key = dashboard.revision(source)
    loaded, genes = dashboard.counts(key, "geneId", "counts")
    assert set(loads) == {"/layers/counts", "/obs", "/var/_index", "/var/geneId"}
    assert genes == sorted(data.var["geneId"].dropna().unique())
    assert loaded.X is None
    assert loaded.layers["counts"].format == "csc"
    assert (loaded.layers["counts"] != data.layers["counts"]).nnz == 0
    assert loaded.obs_names.equals(data.obs_names) and loaded.var_names.equals(data.var_names)
    assert dashboard.counts(key, "geneId", "counts")[0] is loaded
    assert len(loads) == 4
    xdata, _ = dashboard.counts(key, "geneId", None)
    assert xdata.X.format == "csc" and not xdata.layers
    np.testing.assert_array_equal(xdata.X.toarray(), data.X.toarray())


def test_dashboard_concurrent_selections_match_serial_exports(tmp_path):
    data, td, _ = synthetic(tmp_path, n=2)
    source = tmp_path / "counts.h5ad"
    data.write_h5ad(source)
    common = (
        dashboard.revision(source),
        dashboard.revision(td.gtf_file),
        str(tmp_path / "index"),
        "G",
        "geneId",
        CELL_TYPE,
    )

    def render(rep):
        return dashboard.preview(*common, rep, None, 2, 100)

    specs = [None, "sample", None, "sample"]
    original = set(plt.get_fignums())
    serial = [render(rep) for rep in specs]
    assert serial[0] != serial[1] and all(x.startswith(b"\x89PNG") for x in serial)
    dashboard.preview.clear()
    with ThreadPoolExecutor(max_workers=4) as pool:
        assert list(pool.map(render, specs)) == serial
    assert set(plt.get_fignums()) == original


@pytest.mark.parametrize("layout", ["dense", "csr", "csc"])
def test_dashboard_reads_all_isoforms_for_selected_genes(tmp_path, layout):
    data, _, _ = synthetic(tmp_path, n=3)
    matrix = data.X.toarray()
    data.layers["counts"] = {"dense": np.asarray, "csr": sparse.csr_matrix, "csc": sparse.csc_matrix}[layout](
        matrix
    )
    path = tmp_path / "panel.h5ad"
    data.write_h5ad(path)
    for selected in (("G",), ("missing",)):
        loaded, genes = dashboard.counts(dashboard.revision(path), "geneId", "counts", selected)
        mask = data.var["geneId"].isin(selected)
        assert loaded.var_names.equals(data.var_names[mask])
        actual = loaded.layers["counts"]
        actual = actual.toarray() if sparse.issparse(actual) else actual
        np.testing.assert_array_equal(actual, matrix[:, mask])
        assert genes == sorted(data.var.loc[mask, "geneId"].unique())
