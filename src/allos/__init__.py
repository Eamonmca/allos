"""Isoform-resolved single-cell and spatial transcriptomics."""

from importlib.metadata import version

from . import datasets, get, io, pl, pp, tl
from ._concat import concat
from .protein_annotations import ProteinAnnotations
from .transcript_data import TranscriptData

__version__ = version("allos")
__all__ = [
    "ProteinAnnotations",
    "TranscriptData",
    "concat",
    "datasets",
    "get",
    "io",
    "pl",
    "pp",
    "tl",
]
