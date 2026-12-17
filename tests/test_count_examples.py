"""Record native layouts and reference totals before migrating each reader."""

from pathlib import Path

import pandas as pd

DATA = Path(__file__).parent / "data"


def test_isoquant_transcript_models_and_summary():
    table = pd.read_csv(DATA / "isoquant/isoquant.transcript_model_counts.tsv", sep="\t")
    values = table.set_index("#feature_id")["count"]
    summaries = values.index.str.startswith("__")
    assert values.index.is_unique
    assert len(values[~summaries]) == 6 and values[~summaries].sum() == 399
    assert values["transcript1.chr22.nic"] == 52
    assert values["transcript5.chr22.nnic"] == 72
    assert values[summaries].to_dict() == {"__ambiguous": 4, "__no_feature": 0, "__not_aligned": 0}


def test_flames_counts_include_novel_transcripts_and_zeros():
    table = pd.read_csv(DATA / "flames/transcript_count.csv.gz")
    assert table.columns[:2].tolist() == ["transcript_id", "gene_id"]
    assert table["transcript_id"].is_unique
    assert set(table["transcript_id"].str[:4]) == {"ENSG", "ENST"}
    assert table["gene_id"].nunique() == 10
    counts = table.iloc[:, 2:].to_numpy()
    assert counts.shape == (30, 20)
    assert counts.sum() == 839
    assert (counts.sum(axis=1) == 0).sum() == 6
