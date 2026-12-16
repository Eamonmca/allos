"""Browse pooled and replicate PSI from a local transcript count matrix."""

import argparse
from io import BytesIO
from pathlib import Path
from threading import RLock

import anndata as ad
from anndata.io import read_elem
import numpy as np
import pandas as pd
import h5py
from scipy import sparse
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import streamlit as st

from allos.composed_plots import (
    plot_isoform_heatmap_composed,
    plot_isoform_replicates_composed,
)
from allos.transcript_data import TranscriptData


def revision(filename):
    path = Path(filename).resolve()
    info = path.stat()
    return str(path), info.st_size, info.st_mtime_ns


def _metadata(node, columns):
    if columns is None or node.attrs.get("encoding-type") != "dataframe":
        frame = read_elem(node)
        return frame if columns is None else frame[list(columns)]
    index_key = node.attrs["_index"]
    index = pd.Index(read_elem(node[index_key]), name=None if index_key == "_index" else index_key)
    return pd.DataFrame({key: read_elem(node[key]) for key in columns}, index=index)


def _selected_columns(node, columns):
    if isinstance(node, h5py.Dataset):
        return node[:, columns]
    encoding = node.attrs.get("encoding-type")
    if encoding not in {"csr_matrix", "csc_matrix"}:
        return read_elem(node)[:, columns]
    rows, width = node.attrs["shape"]
    indices, values = node["indices"], node["data"]
    if not len(columns) or rows == 0:
        return sparse.csc_matrix((rows, len(columns)), dtype=values.dtype)
    pointers = node["indptr"][:]
    if encoding == "csc_matrix":
        # Read adjacent transcript columns as a single HDF5 range.
        runs = np.split(columns, np.flatnonzero(np.diff(columns) != 1) + 1)
        ranges = [slice(pointers[run[0]], pointers[run[-1] + 1]) for run in runs]
        ends = np.r_[0, np.cumsum(pointers[columns + 1] - pointers[columns], dtype=np.int64)]
        return sparse.csc_matrix(
            (np.concatenate([values[r] for r in ranges]), np.concatenate([indices[r] for r in ranges]), ends),
            shape=(rows, len(columns)),
        )
    # Bound CSR reads by stored count entries. Only the selected columns survive
    # each block, even when the file holds hundreds of millions of counts.
    blocks = []
    start = 0
    while start < rows:
        stop = int(np.searchsorted(pointers, int(pointers[start]) + 1_000_000, side="right")) - 1
        stop = max(start + 1, stop)
        lo, hi = pointers[start], pointers[stop]
        block = sparse.csr_matrix(
            (values[lo:hi], indices[lo:hi], pointers[start : stop + 1] - lo), shape=(stop - start, width)
        )
        blocks.append(block[:, columns])
        start = stop
    return sparse.vstack(blocks, format="csc")


@st.cache_resource(max_entries=2, show_spinner=False)
def counts(file_key, gene_col, layer, selected_genes=None, obs_columns=None):
    with h5py.File(file_key[0], "r") as source:
        var = _metadata(source["var"], (gene_col,))
        obs = _metadata(source["obs"], obs_columns)
        node = source["X"] if layer is None else source["layers"][layer]
        if selected_genes is None:
            matrix = read_elem(node)
        else:
            columns = np.flatnonzero(var[gene_col].isin(selected_genes))
            var = var.iloc[columns].copy()
            matrix = _selected_columns(node, columns)
    # Each new selection reads transcript columns. Convert the chosen matrix once.
    if sparse.issparse(matrix):
        matrix = matrix.tocsc(copy=False)
    slot = {"X": matrix} if layer is None else {"layers": {layer: matrix}}
    data = ad.AnnData(obs=obs, var=var, **slot)
    genes = sorted(var[gene_col].dropna().unique())
    return data, genes


@st.cache_resource(max_entries=2, show_spinner=False)
def annotation(file_key, cache_dir):
    return TranscriptData(file_key[0], cache_dir=cache_dir)


@st.cache_resource
def plot_lock():
    # Matplotlib shares process-wide state across Streamlit session threads.
    return RLock()


@st.cache_data(max_entries=128, show_spinner=False)
def preview(
    count_file,
    gtf_file,
    cache_dir,
    gene,
    gene_col,
    group_col,
    replicate_col,
    layer,
    top_n,
    dpi,
    selected_genes=None,
    obs_columns=None,
):
    data, _ = counts(count_file, gene_col, layer, selected_genes, obs_columns)
    td = annotation(gtf_file, cache_dir)
    with plot_lock():
        common = dict(
            adata=data,
            transcript_data=td,
            gene_id=gene,
            gene_col=gene_col,
            group_col=group_col,
            layer=layer,
            top_n=top_n,
        )
        if replicate_col is None:
            fig, *_ = plot_isoform_heatmap_composed(**common)
        else:
            fig, *_ = plot_isoform_replicates_composed(**common, replicate_col=replicate_col)
        try:
            with BytesIO() as output:
                fig.savefig(output, format="png", dpi=dpi, pil_kwargs={"compress_level": 3})
                return output.getvalue()
        finally:
            plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--h5ad", required=True)
    parser.add_argument("--gtf", required=True)
    parser.add_argument("--group-col", required=True)
    parser.add_argument("--replicate-col", help="Enables the replicate view")
    parser.add_argument("--gene-col", default="geneId")
    parser.add_argument("--layer", help="Raw count layer (default: X)")
    parser.add_argument("--cache-dir", default=".allos-cache")
    parser.add_argument("--genes", nargs="+", help="Restrict the selector to these gene IDs or symbols")
    args = parser.parse_args(argv)
    st.title("Transcript usage")
    try:
        count_file, gtf_file = revision(args.h5ad), revision(args.gtf)
        selected_genes = tuple(args.genes) if args.genes else None
        obs_columns = tuple(dict.fromkeys(c for c in (args.group_col, args.replicate_col) if c))
        _, available = counts(count_file, args.gene_col, args.layer, selected_genes, obs_columns)
        genes = available if args.genes is None else [gene for gene in args.genes if gene in available]
        if not genes:
            st.error("No requested genes occur in the transcript count matrix.")
            return
        gene = st.selectbox("Gene", genes)
        views = ["Pooled PSI", "Replicate PSI"] if args.replicate_col else ["Pooled PSI"]
        view = st.radio("View", views, horizontal=True)
        top_n = st.slider("Transcripts to show", 1, 8, 2)
        with st.spinner("Rendering transcript plot"):
            png = preview(
                count_file,
                gtf_file,
                str(Path(args.cache_dir).resolve()),
                gene,
                args.gene_col,
                args.group_col,
                args.replicate_col if view == "Replicate PSI" else None,
                args.layer,
                top_n,
                150,
                selected_genes,
                obs_columns,
            )
        st.image(png)
        st.download_button("Download preview", png, file_name=f"{gene}.png", mime="image/png")
    except (OSError, KeyError, ValueError, RuntimeError) as error:
        st.error(str(error))


if __name__ == "__main__":
    main()
