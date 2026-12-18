"""Isoform-resolved single-cell and spatial transcriptomics."""

from importlib.metadata import version

from . import dashboard, datasets, get, io, pl, pp, tl
from ._concat import concat
from .protein_annotations import ProteinAnnotations
from .transcript_data import TranscriptData

__version__ = version("allos")
__all__ = [
    "ProteinAnnotations",
    "TranscriptData",
    "concat",
    "dashboard",
    "datasets",
    "get",
    "io",
    "pl",
    "pp",
    "tl",
]
