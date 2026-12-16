"""Translation order, shared scales and manuscript exports for the paired tracks."""

from io import BytesIO
from xml.etree import ElementTree

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pytest

from allos.atlas_plots import _protein_cds, plot_protein_tracks
from allos.composed_plots import PublicationStyle
from allos.transcript_data import TranscriptData


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")


def annotation(tmp_path, strand):
    """Two complete coding sequences with a shared last exon and a split codon."""
    gtf = tmp_path / "pairs.gtf"
    rows = []
    for tid, first in [("long", 101), ("short", 191)]:
        attr = f'gene_id "G"; gene_name "G"; transcript_id "{tid}";'
        for feature, start, end in [
            ("exon", first - 9, 200),
            ("CDS", first, 200),
            ("exon", 501, 715),
            ("CDS", 501, 700),
        ]:
            if strand == "-":
                start, end = 1001 - end, 1001 - start
            rows.append(f"7\ttest\t{feature}\t{start}\t{end}\t.\t{strand}\t0\t{attr}")
    gtf.write_text("\n".join(rows) + "\n")
    return TranscriptData(str(gtf))


@pytest.mark.parametrize("strand", ["+", "-"])
def test_mapping_preserves_split_codons_and_aligns_the_c_terminus(tmp_path, strand):
    td = annotation(tmp_path, strand)
    records = {
        "long": {
            "length": 100,
            "raw_features": [
                {"id": "PF01234", "start": 41, "end": 100},
                {"id": "TRANSMEMBRANE", "start": 45, "end": 54},
                {"id": "noise", "start": 40, "end": 50},
            ],
        },
        "short": {
            "length": 70,
            "features": [{"label": "Domain", "start": 11, "end": 70, "color": "#009E73"}],
        },
    }
    parts = _protein_cds(td, "long", 1 if strand == "+" else -1, 100)
    assert parts[0][2:] == (0, 100 / 3)
    assert parts[1][2:] == (100 / 3, 100)
    assert parts[0][:2] == ((100, 200) if strand == "+" else (800, 900))
    fig = plot_protein_tracks(td, "G", records, publication=PublicationStyle(7.2, 2.5))
    a, b = fig.axes
    patches = {p.get_gid(): p for ax in fig.axes for p in ax.patches}
    for i, length in enumerate([100, 70]):
        chain = patches[f"protein-{i}-chain"]
        assert chain.get_width() == pytest.approx(length / 100)
        assert chain.get_x() == pytest.approx(1 - length / 100 if strand == "+" else 0)
        links = [patches[f"cds-link-{i}-{j}"].get_xy() for j in range(2)]
        assert links[0][0, 1] < links[0][2, 1] == chain.get_y()
        assert (links[0][0, 0] < links[1][0, 0]) == (strand == "+")
        assert links[0][2, 0] - links[0][3, 0] == pytest.approx((length - 200 / 3) / 100)
    for i in [0, 1]:
        feature = patches[f"protein-{i}-feature-0"]
        assert feature.get_width() == pytest.approx(0.6)
        assert feature.get_x() == pytest.approx(0.4 if strand == "+" else 0)
    assert patches["protein-0-feature-1"].get_width() == pytest.approx(0.10)
    assert "protein-0-feature-2" not in patches
    labels = {t.get_text(): t for t in a.texts}
    assert (labels["N"].get_position()[0] < labels["C"].get_position()[0]) == (strand == "+")
    assert a.get_position().y0 >= b.get_position().y1
    renderer = fig.canvas.get_renderer()
    assert min(t.get_window_extent(renderer).y0 for t in a.texts) > max(
        t.get_window_extent(renderer).y1 for t in b.texts
    )
    assert {t.get_text() for t in fig.texts if t.get_gid() in {"transcript-end--5", "transcript-end--3"}} == {
        "3′",
        "5′",
    }
    buf = BytesIO()
    fig.savefig(buf, format="svg")
    ids = [node.get("id") for node in ElementTree.fromstring(buf.getvalue()).iter() if "id" in node.attrib]
    assert len(set(ids)) == len(ids)
    assert b"<text" in buf.getvalue() and b"<image" not in buf.getvalue()


def test_protein_mapping_requires_consistent_annotation_and_can_be_switched_off(tmp_path):
    td = annotation(tmp_path, "+")
    with pytest.raises(ValueError, match="at least one"):
        plot_protein_tracks(td, "G", {})
    with pytest.raises(ValueError, match="positive integer"):
        plot_protein_tracks(td, "G", {"long": {"length": 0}})
    with pytest.raises(ValueError, match="300 coding bases"):
        plot_protein_tracks(td, "G", {"long": {"length": 99}})
    with pytest.raises(ValueError, match="within the translated sequence"):
        plot_protein_tracks(
            td, "G", {"long": {"length": 100, "features": [dict(start=1, end=101, color="blue")]}}
        )
    fig = plot_protein_tracks(td, "G", {"long": {"length": 99}}, show_links=False)
    assert not any((p.get_gid() or "").startswith("cds-link") for p in fig.axes[0].patches)
    assert any((p.get_gid() or "").startswith("transcript-exon") for p in fig.axes[0].patches)


def test_repeated_hits_stay_disjoint_across_all_protein_entry_points(tmp_path, monkeypatch):
    import anndata as ad
    import pandas as pd
    import numpy as np
    from scipy.sparse import csr_matrix
    import allos.protein_data as api
    from allos.atlas_plots import protein_track_features
    from allos.protein_plots import ProteinPlots

    td = annotation(tmp_path, "+")
    hits = [
        {"id": "PF00001", "start": a, "end": b, "desc": "Repeat", "source": "pfam"}
        for a, b in [(4, 14), (24, 34), (24, 34)]
    ]
    hits += [{"id": "TRANSMEMBRANE", "start": 41, "end": 50, "source": "phobius"}]

    def fetch(tid, provider):
        assert provider == "ensembl"
        return f"p-{tid}", {"short": 70, "long": 100}[tid], hits

    monkeypatch.setattr(api, "_fetch_translation_and_features", fetch)
    protein_data = api.ProteinData(td)
    pp = ProteinPlots(td, protein_data)
    domains = protein_data.get_protein_domains("long", sources=["pfam"])
    assert [(d["start"], d["end"]) for d in domains] == [(4, 14), (24, 34)]
    records = protein_data.get_protein_records(["long", "short"])
    normalized = protein_track_features(records)
    assert [f["label"] for f in normalized["long"]] == ["Repeat", "Repeat", "TM"]
    assert normalized["short"][0]["color"] == normalized["long"][1]["color"]
    data = ad.AnnData(csr_matrix(np.array([[4, 2], [9, 0]])), var=pd.DataFrame(index=["long", "short"]))
    figs = [
        plot_protein_tracks(td, "G", records),
        pp.draw_transcripts_with_protein_domains(["long", "short"]),
        pp.draw_gene_with_protein_domains("G", data, top_n=2),
    ]
    canvases = []
    for fig in figs:
        assert len(fig.axes) == 2
        fig.canvas.draw()
        canvases.append(fig.canvas.buffer_rgba().tobytes())
    assert len(set(canvases)) == 1
    filtered = pp.draw_transcripts_with_protein_domains(
        "short",
        fig_width=7,
        show_links=False,
        sources=["pfam"],
        id_prefixes=["PF"],
        max_domains=1,
        show_aa_ticks=False,
    )
    assert filtered.get_figwidth() == 7
    assert not any(t.get_text().isdigit() for t in filtered.axes[0].texts)
    assert len([p for p in filtered.axes[0].patches if "-feature-" in (p.get_gid() or "")]) == 1
    assert not any((p.get_gid() or "").startswith("cds-link") for p in filtered.axes[0].patches)
    filtered.savefig(BytesIO(), format="png", bbox_inches="tight")


def test_custom_domains_are_offline_and_work_with_projections(tmp_path, monkeypatch):
    from allos.protein_plots import ProteinPlots
    import allos.protein_data as api

    td = annotation(tmp_path, "-")
    monkeypatch.setattr(
        api, "_fetch_translation_and_features", lambda *a: pytest.fail("unexpected network lookup")
    )
    pp = ProteinPlots(td, api.ProteinData(td))
    custom = {"long": [dict(name="domain", label="Core", start=10, end=84, color="#45b394")]}
    linear = pp.draw_transcripts_with_protein_domains("long", custom_domains=custom)
    assert any(t.get_text() == "Core" for t in linear.axes[0].texts)
    projected = pp.draw_transcripts_with_protein_domains(
        "long", custom_domains=custom, show_linearized_protein=False
    )
    from matplotlib.colors import to_hex

    projected_blocks = [p for p in projected.axes[0].patches if to_hex(p.get_facecolor()) == "#45b394"]
    assert len(projected_blocks) == 2
    assert projected_blocks[0].get_x() > projected_blocks[1].get_x()


def test_indexed_proteins_require_exact_versions_and_never_fetch(tmp_path, monkeypatch):
    import sqlite3
    import allos.protein_data as api
    from allos.protein_plots import ProteinPlots

    td = annotation(tmp_path, "+")
    path = tmp_path / "proteins.sqlite"
    db = sqlite3.connect(path)
    db.execute(
        "CREATE TABLE proteins (transcript TEXT PRIMARY KEY, protein TEXT,length INTEGER,features TEXT)"
    )
    db.executemany(
        "INSERT INTO proteins VALUES (?,?,?,?)", [("long", "p1", 99, "[]"), ("short.2", "p2", 70, "[]")]
    )
    db.commit()
    db.close()
    monkeypatch.setattr(
        api, "_fetch_translation_and_features", lambda *a: pytest.fail("unexpected network lookup")
    )
    data = api.ProteinData(td, index_path=path)
    recs = data.get_protein_records(["long", "short"])
    assert list(recs) == ["long"] and recs["long"]["link_cds"] is False
    assert data.get_protein_id("short") is None
    fig = ProteinPlots(td, data).draw_transcripts_with_protein_domains("long")
    assert any("unlinked" in t.get_text() for t in fig.axes[0].texts)
    assert not any((p.get_gid() or "").startswith("cds-link") for p in fig.axes[0].patches)
