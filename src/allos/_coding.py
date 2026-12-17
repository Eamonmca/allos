"""Lengths and residue coordinates from the same spliced coding path."""

import json
from dataclasses import dataclass
from numbers import Integral


@dataclass(frozen=True)
class CodingModel:
    status: str
    cds_length: int | None = None
    aa_length: int | None = None
    blocks: tuple = ()
    reverse: bool = False
    offset: int = 0

    def project(self, start, end):
        """One-based inclusive residues to genomic intervals in translation order."""
        if self.aa_length is None:
            raise ValueError(f"Cannot map residues for this transcript ({self.status}).")
        if any(isinstance(x, bool) or not isinstance(x, Integral) for x in (start, end)):
            raise ValueError("Residue positions must be integers.")
        if not 1 <= start <= end <= self.aa_length:
            raise ValueError(f"Expected 1 <= start <= end <= {self.aa_length}.")
        left = self.offset + (int(start) - 1) * 3
        right = self.offset + int(end) * 3
        result = []
        for lo, hi, _ in self.blocks:
            size = hi - lo
            a, b = max(0, left), min(size, right)
            if a < b:
                result.append((hi - b, hi - a) if self.reverse else (lo + a, lo + b))
            left, right = left - size, right - size
            if right <= 0:
                break
        return result


def coding_model(row):
    """Check the CDS against the exons, then use phase only at the first block."""
    if not row.intervals:
        return CodingModel("no_model")
    parts = json.loads(row.intervals)
    cds = parts.get("CDS", [])
    if not cds:
        return CodingModel("no_cds", 0)

    size = sum(b - a for a, b, _ in cds)
    invalid = CodingModel("invalid_cds", size)
    # The CDS must be a contiguous stretch of the spliced RNA, including
    # every intervening exon. Never fill gaps from outer CDS bounds.
    first, last = cds[0][0], cds[-1][1]
    expected = [(max(a, first), min(b, last)) for a, b in parts["exon"] if a < last and b > first]
    if [(a, b) for a, b, _ in cds] != expected:
        return invalid
    reverse = row.strand == "-"
    blocks = tuple(reversed(cds)) if reverse else tuple(cds)
    offset = blocks[0][2]
    if offset is None:
        return CodingModel("unknown_phase", size)
    consumed = -offset
    for lo, hi, phase in blocks:
        if phase is not None and phase != (-consumed) % 3:
            return invalid
        consumed += hi - lo
    n, tail = divmod(consumed, 3)
    if n < 1:
        return invalid
    status = "partial_cds" if offset or tail else "cds"
    model = CodingModel(status, size, n, blocks, reverse, offset)
    # Ensembl excludes stop codons. Some GTF producers include them in CDS.
    stop = parts.get("stop_codon", [])
    if any(s < hi and lo < e for s, e in stop for lo, hi, _ in blocks):
        if tail or sorted(model.project(n, n)) != [tuple(pair) for pair in stop] or n == 1:
            return invalid
        return CodingModel(status, size, n - 1, blocks, reverse, offset)
    return model
