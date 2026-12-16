"""Isoform-resolved single-cell and spatial transcriptomics."""

from importlib.metadata import version

from . import datasets, get, io, pl, pp
from .transcript_data import TranscriptData

__version__ = version("allos")
__all__ = ["TranscriptData", "datasets", "get", "io", "pl", "pp"]
