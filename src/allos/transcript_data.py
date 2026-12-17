"""Transcript queries shared by standalone GTFs and saved AnnData objects."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from functools import cached_property
from itertools import pairwise
from pathlib import Path

import numpy as np
import pandas as pd

MODELS = "allos_transcripts"
SCHEMA = 1
COORDINATES = "0-based half-open"


def _junctions(exons):
    """Positive gaps between consecutive exons in genomic order on either strand."""
    for left, right in pairwise(exons):
        if left[1] < right[0]:
            yield left[1], right[0]


class TranscriptData:
    """Query transcript structures without a genome sequence.

    Use a plain or gzipped GTF, or recover the measured models with
    ``al.get.transcripts(adata)``. Coordinates are zero-based, end-exclusive
    and in ascending genomic order on both strands. A genome FASTA is
    optional, used only for sequence queries and never stored in AnnData.
    """

    def __init__(
        self,
        gtf_file: str | Path,
        reference_fasta: str | Path | None = None,
        *,
        gene_name_map: Mapping[str, str] | pd.Series | None = None,
    ):
        from .io._gtf import _parse_gtf

        self._table, self.gtf_sha256 = _parse_gtf(gtf_file)
        self.reference_fasta = reference_fasta
        if gene_name_map is not None:
            self.add_gene_names(gene_name_map)

    @classmethod
    def _from_table(cls, table, digest, reference_fasta):
        td = cls.__new__(cls)
        td._table = table
        td.gtf_sha256 = digest
        td.reference_fasta = reference_fasta
        return td

    def __len__(self):
        return len(self._table)

    def __repr__(self):
        return f"TranscriptData with {len(self):,} transcript models"

    @property
    def transcript_ids(self) -> pd.Index:
        """Exact model IDs including any version suffixes."""
        return self._table.index.copy()

    @property
    def gene_symbols(self) -> pd.Series:
        """Transcript-indexed symbols for the count readers. Missing names are empty."""
        return self._table["gene_symbol"].copy()

    def add_gene_names(self, gene_name_map: Mapping[str, str] | pd.Series) -> int:
        """Set symbols in this reference for exact transcript IDs, returning the number matched."""
        from .io._core import _set_gene_symbols

        if not isinstance(gene_name_map, (Mapping, pd.Series)):
            raise TypeError("Pass a mapping or Series indexed by transcript ID.")
        ids = self._table.index.intersection(gene_name_map.keys(), sort=False)
        if not len(ids):
            return 0
        updates = pd.DataFrame(index=ids)
        _set_gene_symbols(updates, gene_name_map)
        self._table.loc[ids, "gene_symbol"] = updates["gene_symbol"]
        self.__dict__.pop("_by_symbol", None)
        return len(ids)

    @cached_property
    def _by_symbol(self):
        return self._table.groupby("gene_symbol", sort=False, observed=True).indices

    @cached_property
    def _by_id(self):
        return self._table.groupby("gene_id", sort=False, observed=True).indices

    @cached_property
    def _versions(self):
        # Build this lookup only for callers using versionless Ensembl IDs.
        aliases = {}
        for tid in self._table.index:
            if match := re.fullmatch(r"(ENS[A-Z]*T\d+)\.\d+", tid):
                base = match[1]
                aliases[base] = None if base in aliases else tid
        return aliases

    def _row(self, tid):
        if tid not in self._table.index and re.fullmatch(r"ENS[A-Z]*T\d+", tid):
            candidate = self._versions.get(tid, tid)
            if candidate is None:
                raise ValueError(f"Ambiguous transcript {tid!r}. Supply the exact version.")
            tid = candidate
        if tid not in self._table.index:
            raise KeyError(f"No structural annotation for {tid!r}.")
        return self._table.loc[tid]

    def get_transcripts_by_gene_name(self, gnm: str) -> list[str]:
        """Find transcripts by symbol, guarding against distinct loci with the same name."""
        if not gnm or gnm not in self._by_symbol:
            return []
        rows = self._table.iloc[self._by_symbol[gnm]]
        _check_locus(rows["gene_id"], gnm)
        return rows.index.tolist()

    def get_transcripts_by_gene_id(self, gid: str) -> list[str]:
        """Find transcripts by stable gene ID, accepting legacy symbol queries as well."""
        if gid and gid in self._by_id:
            return self._table.index[self._by_id[gid]].tolist()
        return self.get_transcripts_by_gene_name(gid)

    def arrays(self, tid: str) -> dict:
        """Return independent interval arrays. Missing CDS phases are encoded as -1."""
        row = self._row(tid)
        blocks = json.loads(row["intervals"])

        def pairs(key):
            return np.asarray(blocks.get(key, []), dtype=np.int64).reshape(-1, 2)

        exons = pairs("exon")
        cds = blocks.get("CDS", [])
        return {
            "chrom": row.chrom,
            "strand": 1 if row.strand == "+" else -1,
            "span": (int(exons[0, 0]), int(exons[-1, 1])),
            "exons": exons,
            "junctions": np.asarray(list(_junctions(blocks["exon"])), dtype=np.int64).reshape(
                -1, 2
            ),
            "cds": np.asarray([block[:2] for block in cds], dtype=np.int64).reshape(-1, 2),
            "cds_phase": np.asarray([p if p is not None else -1 for _, _, p in cds], dtype=np.int8),
            "utr5": pairs("5UTR"),
            "utr3": pairs("3UTR"),
            "utr": pairs("UTR"),
            "start_codon": pairs("start_codon"),
            "stop_codon": pairs("stop_codon"),
        }

    def get_transcript_info(self, transcript_id: str) -> dict:
        """Return annotation and CDS bounds for one model, including the resolved ID."""
        row = self._row(transcript_id)
        cds = json.loads(row.intervals).get("CDS", [])
        return {
            "transcript_id": row.name,
            "transcript_name": row.transcript_name or "unknown",
            "transcript_type": row.biotype or "unknown",
            "gene_id": row.gene_id or None,
            "gene_symbol": row.gene_symbol or None,
            "gene_name": row.gene_symbol or None,
            "protein_id": row.protein_id or None,
            "chromosome": row.chrom,
            "strand": row.strand,
            "cds_start": cds[0][0] if cds else None,
            "cds_end": cds[-1][1] if cds else None,
        }

    def get_chromosome(self, tid: str) -> str:
        return self._row(tid).chrom

    def get_strand(self, tid: str) -> int:
        return 1 if self._row(tid).strand == "+" else -1

    def get_exon_coords_and_strand(self, tid: str) -> tuple[list[list[int]], int]:
        """Return [start, end) exon pairs and an integer strand for plotting."""
        row = self._row(tid)
        return json.loads(row.intervals)["exon"], 1 if row.strand == "+" else -1

    def _ranges(self, tid, features):
        model = self.arrays(tid)
        rows = [
            (int(start), int(end), name)
            for key, name in features.items()
            for start, end in model[key]
        ]
        table = pd.DataFrame(sorted(rows), columns=["Start", "End", "Feature"])
        table.insert(0, "Chromosome", model["chrom"])
        table.insert(3, "Strand", "+" if model["strand"] == 1 else "-")
        return table

    def get_exons(self, tid: str) -> pd.DataFrame:
        """Return genomic exon intervals as a DataFrame."""
        return self._ranges(tid, {"exons": "exon"})

    def get_cds(self, tid: str) -> pd.DataFrame:
        """Return coding intervals as a DataFrame, empty for noncoding transcripts."""
        return self._ranges(tid, {"cds": "CDS"})

    def get_utr(self, tid: str, utr_type: str | None = None) -> pd.DataFrame:
        """Return annotated UTRs, optionally restricted to 5UTR or 3UTR."""
        features = {"utr5": "5UTR", "utr3": "3UTR", "utr": "UTR"}
        if utr_type is not None:
            if utr_type not in features.values():
                raise ValueError("Choose 5UTR, 3UTR or UTR.")
            features = {key: name for key, name in features.items() if name == utr_type}
        return self._ranges(tid, features)

    def get_intron_ranges(self, tid: str) -> pd.DataFrame:
        """Return gaps between consecutive genomic exons."""
        return self._ranges(tid, {"junctions": "intron"})

    def get_transcript_length(self, tid: str) -> int:
        """Sum exon lengths, excluding introns."""
        return _length(self._row(tid).intervals)

    transcript_length = get_transcript_length

    def gene_transcript_table(self, use_gene_name: bool = True) -> pd.DataFrame:
        """Return one row per model without collapsing versions or dotted IDs."""
        gene = self._table["gene_symbol" if use_gene_name else "gene_id"]
        return pd.DataFrame({"gene": gene.to_numpy(copy=True), "transcript_id": gene.index})

    def isoforms_per_gene(self, use_gene_name: bool = True) -> pd.Series:
        """Count annotated isoforms for each known symbol or stable gene ID."""
        if use_gene_name:
            known = self._table.loc[
                self._table["gene_id"].ne("") & self._table["gene_symbol"].ne("")
            ]
            if known.groupby("gene_symbol", observed=True)["gene_id"].nunique().gt(1).any():
                raise ValueError("Some symbols map to multiple gene IDs. Use use_gene_name=False.")
        gene = self._table["gene_symbol" if use_gene_name else "gene_id"]
        return gene[gene != ""].value_counts(sort=False).rename("n_isoforms")

    def transcript_lengths_table(self) -> pd.DataFrame:
        """Return transcript IDs, symbols and spliced lengths in bases."""
        result = self.gene_transcript_table()
        result["length"] = self._table["intervals"].map(_length).to_numpy()
        return result

    def to_gtf(self, output_path: str | Path, include_cds: bool = True) -> None:
        """Export the available models in one-based GTF coordinates."""
        from .io._gtf import _write_gtf

        _write_gtf(self._table, output_path, include_cds)

    def get_transcript_sequence(self, transcript_id: str) -> str | None:
        """Fetch spliced sequence on demand from an external indexed FASTA."""
        from ._sequence import fetch_sequence

        return fetch_sequence(self.reference_fasta, self.arrays(transcript_id), "exons")

    def get_cds_sequence(self, transcript_id: str) -> str | None:
        """Fetch coding sequence or return None for a noncoding model or absent FASTA."""
        from ._sequence import fetch_sequence

        return fetch_sequence(self.reference_fasta, self.arrays(transcript_id), "cds")

    def get_protein_sequence(self, transcript_id: str) -> str | None:
        """Translate using the first coding phase in transcript orientation."""
        from ._sequence import fetch_sequence, translate_cds

        model = self.arrays(transcript_id)
        seq = fetch_sequence(self.reference_fasta, model, "cds")
        if not seq:
            return None
        phase = model["cds_phase"][0 if model["strand"] == 1 else -1]
        return translate_cds(seq, phase)

    def protein_to_genome(self, transcript_id: str, start: int, end: int) -> list[tuple[int, int]]:
        """Map one-based inclusive residues to zero-based half-open genomic blocks.

        Positions count complete codons in the annotated CDS. Return blocks in
        translation order, including both pieces of a codon split by an intron.
        No FASTA or protein annotations are required.
        """
        from ._coding import coding_model

        return coding_model(self._row(transcript_id)).project(start, end)

    def get_gene_sequences(self, gene_name: str) -> dict[str, str]:
        """Return available spliced sequences keyed by full transcript ID."""
        return {
            tid: seq
            for tid in self.get_transcripts_by_gene_name(gene_name)
            if (seq := self.get_transcript_sequence(tid))
        }

    def get_gene_proteins(self, gene_name: str) -> dict[str, str]:
        """Return available translated sequences keyed by full transcript ID."""
        return {
            tid: seq
            for tid in self.get_transcripts_by_gene_name(gene_name)
            if (seq := self.get_protein_sequence(tid))
        }


def _length(intervals):
    return sum(end - start for start, end in json.loads(intervals)["exon"])


def _check_locus(ids, symbol):
    if ids[ids.ne("")].nunique() > 1:
        raise ValueError(f"Multiple gene IDs for {symbol!r}. Select a stable gene ID instead.")
