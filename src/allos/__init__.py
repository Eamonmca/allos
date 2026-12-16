"""Isoform-resolved single-cell and spatial transcriptomics."""

from importlib.metadata import version

from . import datasets, io

__version__ = version("allos")
__all__ = ["datasets", "io"]
