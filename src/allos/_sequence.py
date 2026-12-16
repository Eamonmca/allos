"""Sequence queries against an optional, external genome FASTA."""

from itertools import product
from pathlib import Path

_COMPLEMENT = str.maketrans("ACGTRYMKBDHV", "TGCAYRKMVHDB")
# Standard genetic code, with T, C, A, G varying fastest at the third position.
_RESIDUES = "FFLLSSSSYY**CC*WLLLLPPPPHHQQRRRRIIIMTTTTNNKKSSRRVVVVAAAADDEEGGGG"
_CODE = {"".join(codon): aa for codon, aa in zip(product("TCAG", repeat=3), _RESIDUES, strict=True)}


def fetch_sequence(path: str | Path | None, arrays: dict, feature: str) -> str | None:
    """Fetch half-open blocks in 5′ to 3′ order. Pysam can create a missing .fai on first use."""
    if path is None or not len(arrays[feature]):
        return None
    try:
        import pysam
    except ImportError as exc:
        raise ImportError("Install allos[fasta] to query reference sequences.") from exc

    chrom = arrays["chrom"]
    parts = []
    if not Path(path).is_file():
        raise FileNotFoundError(f"Missing reference FASTA: {path}")
    with pysam.FastaFile(str(path)) as reference:
        if chrom not in reference:
            raise ValueError(f"Chromosome {chrom!r} is missing from the FASTA.")
        length = reference.get_reference_length(chrom)
        for start, end in arrays[feature]:
            if not 0 <= start < end <= length:
                raise ValueError(f"{chrom}:{start}-{end} is outside the FASTA sequence.")
            parts.append(reference.fetch(chrom, int(start), int(end)))
    sequence = "".join(parts).upper()
    return sequence.translate(_COMPLEMENT)[::-1] if arrays["strand"] == -1 else sequence


def translate_cds(sequence: str | None, phase: int | None = 0) -> str | None:
    """Skip an initial partial codon once, preserving codons that span junctions."""
    if not sequence:
        return None
    start = 0 if phase in (None, -1) else int(phase)
    if start not in (0, 1, 2):
        raise ValueError("The initial CDS phase must be 0, 1 or 2.")
    protein = []
    for i in range(start, len(sequence) - 2, 3):
        residue = _CODE.get(sequence[i : i + 3], "X")
        if residue == "*":
            break
        protein.append(residue)
    return "".join(protein)
