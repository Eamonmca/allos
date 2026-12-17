"""Isoform-resolved single-cell and spatial transcriptomics."""

from importlib.metadata import version

from . import datasets, get, io, pl, pp, tl
from ._concat import concat
from .transcript_data import TranscriptData

__version__ = version("allos")
__all__ = ["TranscriptData", "concat", "datasets", "get", "io", "pl", "pp", "tl"]
