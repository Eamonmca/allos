"""Read-only, gene-at-a-time access to local transcript AnnData files."""

from __future__ import annotations

import gzip
import hashlib
import os
import re
import sqlite3
import zlib
from contextlib import closing
from copy import deepcopy
from dataclasses import dataclass
from functools import lru_cache
from itertools import groupby
from pathlib import Path
from tempfile import TemporaryDirectory
from warnings import warn

import anndata as ad
import h5py
import numpy as np
import pandas as pd
from scipy import sparse

from .. import io, pp


@dataclass(frozen=True)
class LocalIndex:
    """Metadata for one H5AD snapshot. Menu keys map to exact loci where known."""

    path: Path
    stamp: tuple
    genes: tuple[str, ...]
    obs: pd.DataFrame
    var: pd.DataFrame
    embeddings: tuple[str, ...]
    recovered: int
    unresolved: int
    loci: dict[str, str]
    labels: dict[str, str]

    @property
    def n_vars(self):
        return len(self.var)


def _path(path):
    if not path or not str(path).strip():
        raise ValueError("Enter a local file path.")
    file = Path(path).expanduser().resolve()
    if not file.is_file():
        raise ValueError(f"No file found at {file}. Use a path on the machine running Allos.")
    return file


def _stamp(path):
    info = Path(path).stat()
    return info.st_ino, info.st_size, info.st_mtime_ns


def _frame_info(group):
    if not isinstance(group, h5py.Group) or "_index" not in group.attrs:
        raise ValueError("Expected AnnData obs and var tables. Save the object as a current .h5ad.")
    index = group[group.attrs["_index"]]
    if isinstance(index, h5py.Group):
        index = index["codes"] if "codes" in index else index["values"]
    return len(index), list(group.attrs["column-order"])


def _rows(frame, positions):
    """Slice the row-aligned model table without loading every exon in the file."""
    _, columns = _frame_info(frame)

    def values(node):
        if isinstance(node, h5py.Dataset):
            if h5py.check_string_dtype(node.dtype):
                return node.asstr()[positions]
            return node[positions]
        # AnnData encodes categorical and nullable columns as groups.
        return ad.io.read_elem(node)[positions]

    return pd.DataFrame(
        {name: values(frame[name]) for name in columns},
        index=pd.Index(values(frame[frame.attrs["_index"]])),
    )


def _embeddings(file, n_obs):
    names = []
    for key, node in file.get("obsm", {}).items():
        if isinstance(node, h5py.Dataset):
            if node.dtype.kind not in "iuf":
                continue
            shape = node.shape
        elif node.attrs.get("encoding-type") == "dataframe":
            n, names_in_df = _frame_info(node)
            shape = (n, len(names_in_df))
        else:
            shape = node.attrs.get("shape", ())
        if len(shape) == 2 and shape[0] == n_obs and shape[1] >= 2 and key != "unassigned":
            names.append(key)
    return sorted(names, key=lambda x: (x not in ("X_umap", "spatial", "X_spatial"), x))


def probe(path):
    """Inspect labels and available sources without opening the count arrays."""
    with h5py.File(_path(path), "r") as f:
        n_obs, obs = _frame_info(f.get("obs"))
        n_vars, var = _frame_info(f.get("var"))
        layers = list(f.get("layers", {}))
        has_x = "X" in f and f["X"].attrs.get("encoding-type") != "null"
        if not n_obs or not n_vars or not (layers or has_x):
            raise ValueError(
                "This AnnData has no observations, transcripts or usable count source."
            )
        if "X" in layers:
            raise ValueError("Rename the layer called 'X' to distinguish it from adata.X.")
        return {
            "n_obs": n_obs,
            "n_vars": n_vars,
            "obs": obs,
            "var": var,
            "layers": layers,
            "has_x": has_x,
            "embeddings": _embeddings(f, n_obs),
            "preview": _rows(f["var"], slice(0, 6)),
            "has_models": "varm/allos_transcripts" in f,
            "has_proteins": "varm/allos_proteins" in f,
        }


def _keep_original(frame, key, values):
    name = f"original_{key}"
    while name in frame:
        name = f"original_{name}"
    frame[name] = values


_GENE_COLUMNS = (
    "gene_symbol",
    "gene_name",
    "geneSymbol",
    "geneName",
    "geneId",
    "gene_id",
    "gene",
)
_ENSEMBL = re.compile(r"ENS[A-Z]*[GTP]\d{11}(?:\.\d+)?(?:_PAR_Y)?", re.I)
_GENE_ID = re.compile(r"ENS[A-Z]*G\d{11}(?:\.\d+)?(?:_PAR_Y)?")
_UNNAMED = "No gene symbol"


def _label(value):
    return value.strip() if isinstance(value, str) else ""


def _symbol(value):
    s = _label(value)
    if s.casefold() in {
        "",
        ".",
        "-",
        "nan",
        "<na>",
        "na",
        "n/a",
        "none",
        "null",
        "unknown",
        "unassigned",
    }:
        return ""
    return "" if re.fullmatch(r"[+-]?\d+(?:\.\d+)?", s) or _ENSEMBL.fullmatch(s) else s


def _compatible_id(left, right):
    """Allow an omitted Ensembl gene version, never two different explicit versions."""
    return left == right or (
        _GENE_ID.fullmatch(left)
        and _GENE_ID.fullmatch(right)
        and (re.sub(r"\.\d+", "", left) == right or re.sub(r"\.\d+", "", right) == left)
    )


def _resolve_labels(var, gene_col, gtf):
    """Recover symbols in place while preserving column positions and source values."""
    symbols = var[gene_col].astype(object).map(_symbol)
    missing = int(symbols.eq("").sum())
    stable = pd.Series("", index=var.index, dtype=object)
    for col in dict.fromkeys(("gene_id", "geneId", gene_col)):
        if col in var:
            values = var[col].astype(object).map(_label)
            use = stable.eq("") & values.str.fullmatch(_GENE_ID)
            stable.loc[use] = values[use]

    for col in _GENE_COLUMNS:
        gap = symbols.eq("")
        if not gap.any():
            break
        if col not in var or col == gene_col:
            continue
        labels = var[col].astype(object)
        # Accept a legacy ID field as a name source only if shared rows agree.
        if col in ("gene_id", "geneId") and not labels[~gap].eq(symbols[~gap]).any():
            continue
        symbols.loc[gap] = labels[gap].map(_symbol)

    # Keep other text IDs from a distinct, explicitly declared gene_id column.
    if "gene_id" in var and gene_col != "gene_id":
        ids = var["gene_id"].astype(object).map(_symbol)
        known_ids = ids[symbols.ne("") & ids.ne("") & ~ids.isin(symbols)]
        use = stable.eq("") & ids.isin(known_ids)
        stable.loc[use] = ids[use]

    # Fill a missing name from a sibling transcript only for a unique ID-to-symbol map.
    gap = symbols.eq("") & stable.ne("")
    if gap.any():
        pairs = pd.DataFrame({"id": stable, "symbol": symbols})
        known = pairs[stable.ne("") & symbols.ne("")].drop_duplicates()
        unique = known[~known.id.duplicated(keep=False)].set_index("id").symbol
        symbols.loc[gap] = stable[gap].map(unique).astype(object).fillna("")

    # ID-only groups already have a safe lookup key. Only read models at startup
    # when there is no grouping at all for some transcript.
    pending = symbols.index[symbols.eq("") & stable.eq("")]
    if gtf and len(pending):
        try:
            path = _path(gtf)
            names = _read_reference(path, _stamp(path), pending).gene_symbols
            matched = pending.intersection(names.index, sort=False)
            symbols.loc[matched] = names.loc[matched].map(_symbol)
        except (ValueError, KeyError, OSError, EOFError) as exc:
            warn(f"Could not recover missing gene names from the GTF. {exc}", stacklevel=3)

    if "gene_id" in var and not var["gene_id"].astype(object).equals(stable):
        _keep_original(var, "gene_id", var.pop("gene_id"))
    if stable.ne("").any():
        var["gene_id"] = stable
    if "gene_symbol" in var and not var["gene_symbol"].astype(object).equals(symbols):
        _keep_original(var, "gene_symbol", var["gene_symbol"])
    var["gene_symbol"] = symbols
    unresolved = int(symbols.eq("").sum())
    return missing - unresolved, unresolved


def _locus_menu(var):
    """Use symbols for unique loci and exact IDs for shared or absent names."""
    symbols = var["gene_symbol"]
    if "gene_id" not in var:
        return set(symbols) - {""}, {}, {}
    pairs = var.loc[var.gene_id.ne(""), ["gene_id", "gene_symbol"]].drop_duplicates()
    named = pairs[pairs.gene_symbol.ne("")]
    unique = named[~named.gene_id.duplicated(keep=False)].set_index("gene_id").gene_symbol
    names = unique.reindex(pairs.gene_id.unique(), fill_value="")
    shared = names.duplicated(keep=False)
    keys = names.mask(shared | names.eq(""), names.index.to_series())
    loci = dict(zip(keys, names.index, strict=True))
    labels = {gid: f"{symbol} · {gid}" for gid, symbol in names[shared & names.ne("")].items()}
    extra = set(symbols[var.gene_id.eq("")]) - {""}
    if extra.intersection(names[shared]):
        raise ValueError("Shared symbols require a gene ID for every transcript.")
    return set(loci) | extra, loci, labels


def open_index(path, gene_col, tx_col=None, gtf=None):
    """Read metadata once. No HDF5 handle remains open between interactions."""
    path = _path(path)
    stamp = _stamp(path)
    with h5py.File(path, "r") as f:
        obs = ad.io.read_elem(f["obs"])
        var = ad.io.read_elem(f["var"])
        embeddings = _embeddings(f, len(obs))
        if "uns/allos/feature_type" in f:
            kind = ad.io.read_elem(f["uns/allos/feature_type"])
            if kind in {"gene", "exon", "junction"}:
                raise ValueError(f"This file contains {kind} counts. Select transcript counts.")
    if not gene_col:
        raise ValueError("Select the transcript metadata column containing gene names.")
    for col in (gene_col, tx_col):
        if col is not None and col not in var:
            raise ValueError(f"Unknown transcript metadata column {col!r}.")
    if tx_col is not None:
        if not var.index.equals(pd.Index(var[tx_col])):
            _keep_original(var, "var_name", var.index)
        var = var.set_index(tx_col, drop=False).rename_axis(None)
    for ids, label in ((obs.index, "Observation"), (var.index, "Transcript")):
        if ids.hasnans or (ids.astype(str).str.strip() == "").any():
            raise ValueError(f"{label} IDs must be present for every row.")
        if not ids.astype(str).is_unique:
            raise ValueError(f"{label} IDs must be unique. Check your selected ID column.")
    var.index = var.index.astype(str)
    recovered, unresolved = _resolve_labels(var, gene_col, gtf)

    keys, loci, labels = _locus_menu(var)
    genes = tuple(sorted(keys, key=lambda k: (labels.get(k, k).casefold(), k)))
    if not genes:
        raise ValueError("No gene names or stable IDs. Check the gene column and GTF.")
    return LocalIndex(
        path, stamp, genes, obs, var, tuple(embeddings), recovered, unresolved, loci, labels
    )


_BLOCK = 1_000_000


def _columns(node, positions, shape):
    """Read dense arrays by row block, CSC by column and CSR by bounded nonzero blocks."""
    dense = isinstance(node, h5py.Dataset)
    actual = node.shape if dense else node.attrs.get("shape", ())
    if tuple(actual) != shape:
        raise ValueError("Selected matrix does not match the observation × transcript dimensions.")
    if dense:
        rows = max(1, _BLOCK // len(positions))
        return sparse.vstack(
            [sparse.csr_matrix(node[i : i + rows, positions]) for i in range(0, shape[0], rows)],
            format="csr",
        )
    encoding = node.attrs.get("encoding-type")
    if encoding == "csc_matrix":
        return ad.io.sparse_dataset(node)[:, positions].tocsr()
    if encoding != "csr_matrix":
        raise ValueError("Choose a dense, CSR or CSC count matrix.")
    # AnnData's generic backed CSR column selection can materialise the entire matrix.
    # Scan indices in blocks, buffering only values belonging to this gene.
    indptr = node["indptr"][:]
    indices, values = node["indices"], node["data"]
    lookup = np.full(shape[1], -1, dtype=np.int32)
    lookup[positions] = np.arange(len(positions))
    rows, cols, data = [], [], []
    for start in range(0, len(indices), _BLOCK):
        block = slice(start, start + _BLOCK)
        columns = indices[block]
        if columns.min() < 0 or columns.max() >= shape[1]:
            raise ValueError("The CSR matrix has an invalid column index.")
        selected = lookup[columns]
        hits = np.flatnonzero(selected != -1)
        if hits.size:
            rows.append(np.searchsorted(indptr[1:], hits + start, side="right"))
            cols.append(selected[hits])
            data.append(values[block][hits])
    out_shape = (shape[0], len(positions))
    if not data:
        return sparse.csr_matrix(out_shape, dtype=values.dtype)
    return sparse.coo_matrix(
        (np.concatenate(data), (np.concatenate(rows), np.concatenate(cols))),
        shape=out_shape,
    )


def _embedding(node, obs):
    if isinstance(node, h5py.Dataset):
        return node[:, :2]
    if node.attrs.get("encoding-type") == "dataframe":
        frame = ad.io.read_elem(node)
        if not frame.index.equals(obs.index):
            raise ValueError("Embedding labels do not match observation IDs.")
        return frame.iloc[:, :2].to_numpy()
    return _columns(node, np.array([0, 1]), (len(obs), node.attrs["shape"][1])).toarray()


_TRANSCRIPT = re.compile(rb'(?:^|;)\s*transcript_id\s+"?([^"\s;]+)')


_INDEX_MIN = 4 * 1024 * 1024


def _gtf_rows(path):
    with path.open("rb") as f:
        opener = gzip.open if f.read(2) == b"\x1f\x8b" else open
    with opener(path, "rb") as lines:
        for line in lines:
            if line.startswith(b"#") or b"transcript_id" not in line:
                continue
            match = _TRANSCRIPT.search(line.split(b"\t", 8)[-1])
            if match:
                yield match[1], line


def _gtf_subset(path, stamp, targets, out):
    """Amortise scans of a whole genome. The local index contains GTF records only."""
    cache = os.getenv("ALLOS_GTF_CACHE")
    if not cache or stamp[1] < _INDEX_MIN:
        for tid, line in _gtf_rows(path):
            if tid in targets:
                out.write(line)
        return
    folder = Path(cache).expanduser()
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    key = hashlib.sha256(repr((str(path), stamp)).encode()).hexdigest()
    db = folder / (key + ".sqlite")
    try:
        if not db.is_file():
            # Group consecutive rows only. Interleaved records can have several blocks.
            with TemporaryDirectory(dir=folder) as temp:
                work = Path(temp) / "index"
                with closing(sqlite3.connect(work)) as conn:
                    conn.execute("CREATE TABLE blocks (tid BLOB, payload BLOB)")
                    blocks = groupby(_gtf_rows(path), key=lambda row: row[0])
                    conn.executemany(
                        "INSERT INTO blocks VALUES (?, ?)",
                        (
                            (tid, zlib.compress(b"".join(row[1] for row in rows), 1))
                            for tid, rows in blocks
                        ),
                    )
                    conn.execute("CREATE INDEX by_transcript ON blocks(tid)")
                    conn.commit()
                if _stamp(path) != stamp:
                    raise ValueError("The reference changed while indexing. Reconnect it.")
                work.replace(db)
        with closing(sqlite3.connect(db.resolve().as_uri() + "?mode=ro", uri=True)) as conn:
            for tid in sorted(targets):
                for (block,) in conn.execute(
                    "SELECT payload FROM blocks WHERE tid=? ORDER BY rowid", (tid,)
                ):
                    out.write(zlib.decompress(block))
    except (sqlite3.Error, zlib.error) as error:
        raise ValueError(
            f"GTF index error. Check space or remove {db} and retry. {error}"
        ) from error


def _read_reference(path, stamp, ids):
    """Keep only matching transcript rows from large GTFs, then use Allos's parser."""
    targets = {tid.encode() for tid in ids}
    # Ensembl may keep the version in a separate transcript_version attribute.
    targets.update(re.sub(rb"\.\d+$", b"", tid.encode()) for tid in ids)
    with TemporaryDirectory() as work:
        subset = Path(work) / "subset.gtf"
        with subset.open("wb") as out:
            _gtf_subset(path, stamp, targets, out)
        if not subset.stat().st_size:
            raise ValueError("No matching transcript IDs in the GTF. Check version suffixes.")
        return io.read_gtf(subset)


_reference = lru_cache(maxsize=12)(_read_reference)


def _copy_annotations(f, result, positions, gtf):
    for key in (
        "allos",
        "taxon_id",
        *(f"{name}_colors" for name in result.obs.columns),
    ):
        if key in f.get("uns", {}):
            result.uns[key] = ad.io.read_elem(f["uns"][key])
    keys = ["allos_measured", "allos_measured_any"]
    if not gtf:
        keys.extend(["allos_transcripts", "allos_proteins"])
    for key in keys:
        if key in f.get("varm", {}):
            table = _rows(f["varm"][key], positions)
            if not table.index.equals(result.var_names):
                raise ValueError("Selected transcript IDs differ from the stored annotations.")
            result.varm[key] = table


def _annotate(result, gtf):
    """Check transcript and locus identity before reconciling display aliases."""
    path = _path(gtf)
    models = _reference(path, _stamp(path), tuple(result.var_names))
    matched = result.var_names.intersection(models.transcript_ids, sort=False)
    if "gene_id" in result.var and len(matched):
        # Reconcile a reference lacking the Ensembl version suffix. Never modify
        # cached models or discard a measured gene ID used as the UI lookup key.
        models = deepcopy(models)
        names = models.gene_symbols.loc[matched]
        aliases = {}
        for tid, name in names.items():
            observed = result.var.at[tid, "gene_id"]
            annotated = models._table.at[tid, "gene_id"]
            if observed and annotated and observed != annotated:
                if not _compatible_id(observed, annotated):
                    raise ValueError(f"Different gene IDs for {tid}.")
                models._table.at[tid, "gene_id"] = observed
            if observed and _GENE_ID.fullmatch(name) and _compatible_id(name, observed):
                aliases[tid] = result.var.at[tid, "gene_symbol"]
        real = set(names.map(_symbol)) - {""}
        if result.var.gene_symbol.eq(_UNNAMED).all() and len(real) == 1:
            result.var["gene_symbol"] = next(iter(real))
            aliases = {tid: result.var.at[tid, "gene_symbol"] for tid in aliases}
        if aliases:
            models.add_gene_names(aliases)
    if len(set(models._table.loc[matched, "gene_id"]) - {""}) > 1:
        raise ValueError("Multiple loci in the GTF. Provide a gene ID column for disambiguation.")
    pp.annotate_transcripts(result, models, overwrite=True)


def load_gene(index, gene, layer="X", gtf=None, basis=None):
    """Read one complete gene, validating the chosen raw counts with Allos."""
    if _stamp(index.path) != index.stamp:
        raise ValueError("The H5AD has changed. Reconnect it to refresh the metadata.")
    if not gene:
        raise ValueError("Select a gene.")
    var = index.var
    if "gene_id" in var:
        # A direct ID query and the corresponding unique symbol must agree,
        # including transcripts without IDs assigned to that symbol.
        key = (
            gene
            if gene in index.loci
            else next((key for key, locus in index.loci.items() if locus == gene), gene)
        )
        selected = var.gene_id.eq(index.loci.get(key, key)) | (
            var.gene_id.eq("") & var.gene_symbol.eq(key)
        )
    else:
        selected = var.gene_symbol.eq(gene)
    positions = np.flatnonzero(selected)
    if not positions.size:
        raise ValueError(f"No transcripts for {gene!r} in the selected gene column.")
    features = var.iloc[positions].copy()
    names = set(features["gene_symbol"]) - {""}
    features["gene_symbol"] = next(iter(names)) if len(names) == 1 else _UNNAMED
    with h5py.File(index.path, "r") as f:
        if layer != "X" and layer not in f.get("layers", {}):
            raise ValueError(f"No count layer named {layer!r}.")
        source = "X" if layer == "X" else f"layers/{layer}"
        if source not in f or f[source].attrs.get("encoding-type") == "null":
            raise ValueError("No .X matrix. Choose a named layer containing raw counts.")
        counts = _columns(f[source], positions, (len(index.obs), index.n_vars))
        result = io.from_counts(counts, obs=index.obs, var=features)
        if basis is not None:
            if basis not in index.embeddings:
                raise ValueError(f"No embedding named {basis!r}.")
            result.obsm[basis] = _embedding(f["obsm"][basis], result.obs)
        _copy_annotations(f, result, positions, gtf)

    if gtf:
        try:
            _annotate(result, gtf)
        except (ValueError, KeyError, OSError, EOFError) as exc:
            message = f"Showing counts without GTF annotation for {gene}. {exc}"
            result.uns["allos_annotation_warning"] = message
            warn(message, stacklevel=2)
    return result
