"""Read local base-resolution signal without inferring any splice junctions."""

from collections.abc import Mapping
from pathlib import Path

import numpy as np
import pandas as pd

from .._bam import validate_region


def read_bigwig(bigwig, chrom: str, start: int, end: int, *, fill_value=0.0) -> pd.DataFrame:
    """Read one BigWig or an ordered label-to-path mapping over [start, end).

    Return a DataFrame of exact base values with a zero-based genomic index.
    A single file uses its stem as the track label. Missing positions default
    to zero for sparse depth tracks. Pass fill_value=None to retain NaNs.
    Stored values are neither scaled nor rounded. No junctions are inferred.
    """
    import pyBigWig

    validate_region(chrom, start, end)
    paths = bigwig if isinstance(bigwig, Mapping) else {Path(bigwig).stem: bigwig}
    if not paths or any(
        not pd.api.types.is_scalar(k) or pd.isna(k) or not str(k).strip() for k in paths
    ):
        raise ValueError("Provide at least one named BigWig track with nonempty labels.")
    options = {"numpy": True} if pyBigWig.numpy else {}
    tracks = {}
    length = None
    for label, file in paths.items():
        path = Path(file)
        if not path.is_file():
            raise FileNotFoundError(path)
        with pyBigWig.open(str(path)) as bw:
            if not bw.isBigWig():
                raise ValueError(f"{path} is not a BigWig file.")
            size = bw.chroms(chrom)
            if size is None or end > size:
                raise ValueError(f"Region {chrom}:{start}-{end} is unavailable in {path.name}.")
            if length is not None and length != size:
                raise ValueError(f"Different BigWig reference lengths for contig {chrom!r}.")
            length = size
            values = bw.values(chrom, int(start), int(end), **options)
            # An entirely empty BigWig can return [] instead of one NaN per base.
            tracks[label] = (
                np.asarray(values, dtype=float) if len(values) else np.full(end - start, np.nan)
            )
    frame = pd.DataFrame(tracks, index=pd.RangeIndex(start, end, name="position"))
    frame.attrs["chrom"] = chrom
    if fill_value is not None:
        frame.fillna(fill_value, inplace=True)
    return frame
