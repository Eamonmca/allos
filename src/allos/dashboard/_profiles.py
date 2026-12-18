"""Portable, inert JSON dashboard recipes. Paths are relative to the recipe file."""

import json
from pathlib import Path

import allos as al

COHORT = "All observations"

LOCAL = "h5ad"
EXAMPLES = {
    "e18": ("Embryonic brain", "Clta", "cell_type", "sample", "Heatmap"),
    "cortex": ("Visual cortex", "Myl6", "cell_class", "sample", "Replicates"),
    "cbs1": ("Coronal section", "Myl6", "region", None, "Density map"),
    "mob": ("Olfactory bulb", "Plp1", "region", None, "Usage map"),
    "brain": ("Postnatal brain", "Bin1", "region", "mouse_id", "Heatmap"),
}
SOURCES = {**{k: v[0] for k, v in EXAMPLES.items()}, LOCAL: "Local H5AD"}
ALLOWED = {
    "source",
    "data",
    "gtf",
    "layer",
    "gene_column",
    "transcript_column",
    "title",
    "gene",
    "view",
    "groupby",
    "replicate",
    "filters",
    "basis",
    "top_n",
    "transcripts",
    "version",
    "unit",
    "depth_column",
    "highlight",
    "percentages",
    "min_counts",
    "map_layout",
    "scale",
    "cmap",
    "threshold",
    "candidate_domains",
    "gex",
    "donor_points",
    "expression_unit",
    "groups",
    "label_exon",
    "protein_layout",
    "protein_json",
    "taxon_id",
}


def read_profile(path):
    path = Path(path).expanduser().resolve()
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(data, dict) or data.get("version", 1) != 1:
        raise ValueError("Expected an Allos dashboard profile, version 1.")
    if extra := set(data).difference(ALLOWED):
        raise ValueError("Unknown settings: " + ", ".join(sorted(extra)))
    if data.get("source") not in SOURCES:
        raise ValueError("Unknown source. Use h5ad, e18, cortex, cbs1, mob or brain.")
    for key in ["data", "gtf", "protein_json"]:
        if data.get(key):
            data[key] = str((path.parent / Path(data[key]).expanduser()).resolve())
    for key in ["transcripts", "groups"]:
        if not isinstance(data.get(key, []), list):
            raise ValueError(f"{key} must be a list.")
    filters = data.get("filters", {})
    if not isinstance(filters, dict) or not all(isinstance(v, list) for v in filters.values()):
        raise ValueError("Use a list of allowed labels for each filter column.")
    return data


def example_call(key):
    """The same dataset constructor and options drive the UI and the Python export."""
    if key in {"cbs1", "mob"}:
        return al.datasets.mouse_spatial, dict(
            panel="publication", section=key.upper(), annotate=True
        )
    if key == "e18":
        return al.datasets.mouse_e18, dict(sample="umap", annotate=True)
    return {"cortex": al.datasets.mouse_cortex, "brain": al.datasets.mouse_brain}[key], dict(
        annotate=True
    )


def demo(key):
    fn, kwargs = example_call(key)
    a = fn(**kwargs)
    if key in {"cbs1", "mob"}:
        a = a[a.obs["region"] != "Outside"].copy()
    return a
