#!/usr/bin/env python3
"""Render a standalone gallery."""

import argparse
import re
from base64 import b64encode
from html import escape
from pathlib import Path
import tempfile
import warnings
from zipfile import ZIP_DEFLATED, ZipFile

import anndata as ad
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import sparse
from allos.composed_plots import (
    PublicationStyle,
    plot_isoform_heatmap_composed,
    plot_isoform_replicates_composed,
)
from allos.transcript_data import TranscriptData


GROUPS = [
    "Radial glia",
    "Cycling radial glia",
    "Progenitors",
    "Astrocytes",
    "Microglia",
    "Oligodendrocytes",
    "Mature neurons",
    "Immature neurons",
]
ABBREV = dict(zip(GROUPS, ["RG", "CRG", "IP", "Ast", "Mg", "Olg", "MN", "ImN"]))
COLORS = dict(
    zip(GROUPS, ["#2ca02c", "#98df8a", "#9467bd", "#8c564b", "#e377c2", "#1f77b4", "#d62728", "#ff9896"])
)
CELL_TYPE = "cell_type"


def synthetic(path, n=3, strand="+"):
    ids = ["ENSMUST00000001.1", "PB.10.104", "Novel.1"] + [f"novel-transcript-{i}" for i in range(3, n)]
    ids = ids[:n]
    lines = []
    for i, tid in enumerate(ids):
        exons = [(100000000, 100000080), (100050000, 100050120)]
        if i % 4 == 1:
            exons = [(99999000, 99999050), (100050000, 100050120)]
        if i % 4 == 2:
            exons = [(100000000, 100050120)]
        if i % 4 == 3:
            exons = [(100000000 + j * 1500, 100000006 + j * 1500) for j in range(30)]
        for start, end in exons:
            attr = f'gene_id "G"; gene_name "G"; transcript_id "{tid}";'
            lines.append(f"7\tfixture\texon\t{start}\t{end}\t.\t{strand}\t.\t{attr}")
            if i % 2 == 0:
                lines.append(f"7\tfixture\tCDS\t{start + 2}\t{end - 2}\t.\t{strand}\t0\t{attr}")
    gtf = path / "synthetic.gtf"
    gtf.write_text("\n".join(lines) + "\n")
    rng = np.random.default_rng(42)
    obs = pd.DataFrame(
        {CELL_TYPE: np.repeat(GROUPS, 6), "sample": np.tile(["D1", "D2", "D3"], 16)},
        index=[f"cell{i}" for i in range(48)],
    )
    counts = rng.poisson(7, (48, n + 1))
    counts[0:6:3, :n] = 0
    var = pd.DataFrame({"geneId": ["G"] * n + ["other"]}, index=ids + ["other"])
    return ad.AnnData(sparse.csr_matrix(counts), obs=obs, var=var), TranscriptData(str(gtf)), ids


def render(
    out,
    name,
    x,
    td,
    ids,
    gene,
    groups,
    *,
    replicate=False,
    full=False,
    size=(7.2, 3.6),
    rotation=30,
    group_col=CELL_TYPE,
    replicate_col="sample",
    library_size_col=None,
    layer=None,
    gtf=None,
    appearance="points-median",
):
    kwargs = dict(
        transcript_data=td,
        adata=x,
        gene_id=gene,
        group_col=group_col,
        layer=layer,
        visible_groups=groups,
        transcripts=ids,
        group_labels=None if full else ABBREV,
        colors=dict(zip(ids, ["#0072B2", "#E69F00", "#009E73", "#CC79A7"])),
        publication=PublicationStyle(*size, appearance=appearance),
        group_color_map=COLORS,
        label_rot=rotation,
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", UserWarning)
        if replicate:
            fig, selected, keys, psi = plot_isoform_replicates_composed(
                **kwargs, replicate_col=replicate_col, point_size=3.3, point_alpha=0.75
            )
        else:
            fig, selected, keys, psi = plot_isoform_heatmap_composed(
                **kwargs, add_group_color_band=True, add_gex_band=True, library_size_col=library_size_col
            )
        if not replicate:
            mask = x.var["geneId"].eq(gene).to_numpy()
            source = x.X if layer is None else x.layers[layer]
            gene_counts = np.asarray(source[:, mask].sum(axis=1, dtype=np.float64)).ravel()
            library = (
                x.obs[library_size_col].to_numpy()
                if library_size_col is not None
                else np.asarray(source.sum(axis=1, dtype=np.float64)).ravel()
            )
            cp10k = np.divide(10000 * gene_counts, library, out=np.full(x.n_obs, np.nan), where=library > 0)
            expected = (
                pd.Series(cp10k, index=x.obs_names)
                .groupby(x.obs[group_col], observed=True)
                .mean()
                .reindex(groups)
            )
            strip = next(ax for ax in fig.axes if ax.get_label() == "gex-strip")
            np.testing.assert_allclose(strip.images[0].get_array()[0], expected, equal_nan=True)
        assert selected == ids and keys == groups
        by_role = {axis.get_label(): axis for axis in fig.axes}
        labels = [str(g if full else ABBREV.get(g, g)) for g in groups]
        assert [t.get_text() for t in by_role["group-labels"].get_xticklabels()] == labels
        if replicate:
            for i in range(len(ids)):
                artists = {line.get_gid(): line for line in by_role[f"psi-row-{i}"].lines}
                for j in range(len(groups)):
                    finite = psi[i, j][np.isfinite(psi[i, j])]
                    points = artists.get(f"donors-{i}-{j}")
                    if len(finite):
                        np.testing.assert_array_equal(points.get_ydata(), finite)
                    else:
                        assert points is None
        else:
            pixels = np.ma.filled(by_role["psi-heatmap"].images[0].get_array(), np.nan)
            np.testing.assert_allclose(pixels, psi, equal_nan=True)
        if gtf is not None:
            verify_structure(by_role["transcripts"], gtf, ids)
        for ext in ["svg", "png", "pdf"]:
            fig.savefig(out / f"{name}.{ext}", dpi=150)
        plt.close(fig)
    messages = sorted({str(w.message) for w in caught if "publication size" in str(w.message)})
    return messages, psi


def verify_structure(diagram, gtf, ids):
    """Check displayed lengths, ruler and strand directly against GTF exon records."""
    intervals = {tid: [] for tid in ids}
    contigs, strands = set(), set()
    with gtf.open() as annotation:
        for line in annotation:
            if line.startswith("#"):
                continue
            fields = line.rstrip().split("\t")
            if len(fields) != 9 or fields[2] != "exon":
                continue
            match = re.search(r'transcript_id "([^"]+)"', fields[8])
            if match and match[1] in intervals:
                intervals[match[1]].append((int(fields[3]) - 1, int(fields[4])))
                contigs.add(fields[0])
                strands.add(fields[6])
    assert len(contigs) == len(strands) == 1 and all(intervals.values())

    def texts(role):
        return [t.get_text() for t in diagram.texts if (t.get_gid() or "").split("--")[0] == role]

    short = [re.sub(r"^(ENS[A-Z]*T\d+)\.\d+$", r"\1", tid) for tid in ids]
    assert texts("transcript-id") == [tid if short.count(s) > 1 else s for tid, s in zip(ids, short)]
    kb = [sum(b - a for a, b in intervals[tid]) / 1000 for tid in ids]
    assert texts("spliced-length") == [f"{v:.2f} kb" if v < 10 else f"{v:.1f} kb" for v in kb]
    starts, ends = zip(*(exon for row in intervals.values() for exon in row))
    lo, hi = min(starts), max(ends)
    assert texts("endpoint") == [f"{lo:,}", f"{hi:,}"]
    (chrom,) = contigs
    assert texts("locus") == [
        f"{chrom if chrom.startswith('chr') else 'chr' + chrom} · {(hi - lo) / 1000:.1f} kb"
    ]
    assert texts("prime") == (["5′", "3′"] if "+" in strands else ["3′", "5′"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument(
        "--appearance",
        choices=("points-median", "classic", "fine-line"),
        default="points-median",
        help="Publication styling for the generated figures",
    )
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    sections = {}
    asset_urls = {}

    def data_url(filename):
        if filename not in asset_urls:
            mime = {".png": "image/png", ".svg": "image/svg+xml", ".pdf": "application/pdf"}
            path = out / filename
            encoded = b64encode(path.read_bytes()).decode("ascii")
            asset_urls[filename] = f"data:{mime[path.suffix]};base64,{encoded}"
        return asset_urls[filename]

    def card(title, name, size, messages=(), desc="", image=None, section=None):
        w, h = size
        preview = image or f"{name}.svg"
        files = [image] if image else [f"{name}.{ext}" for ext in ("svg", "pdf", "png")]
        links = " · ".join(
            f'<a download="{escape(filename)}" href="{data_url(filename)}">{Path(filename).suffix[1:].upper()}</a>'
            for filename in files
        )
        caption = f"<p>{escape(desc)}</p>" if desc else ""
        note = "".join(f'<p class="warning">{escape(m)}</p>' for m in messages)
        sections.setdefault(section or title, []).append(
            f"<figure><figcaption><h3>{escape(title)}</h3>{caption}</figcaption>"
            f'<img alt="{escape((section + " · " if section else "") + title)}" '
            f'style="width:{w}in;aspect-ratio:{w}/{h}" src="{data_url(preview)}">'
            f"<footer>{links}<span>{w:g} × {h:g} in</span></footer>{note}</figure>"
        )

    with tempfile.TemporaryDirectory() as tmp:
        x, td, ids = synthetic(Path(tmp))
        for name, groups, size, rot, full, rep in [
            ("Full-cell-types", GROUPS, (9, 4.4), 30, True, False),
            ("Missing-middle", [GROUPS[6], "Absent", GROUPS[7]], (6.6, 4.2), 30, True, True),
            ("Overfull", GROUPS, (3.2, 2.3), 30, True, False),
        ]:
            msgs, _ = render(
                out,
                name,
                x,
                td,
                ids,
                "G",
                groups,
                size=size,
                rotation=rot,
                full=full,
                replicate=rep,
                appearance=args.appearance,
            )
            if name == "Overfull":
                assert msgs, "Expected an actionable layout warning"
            else:
                assert not msgs, (name, msgs)
            card(name.replace("-", " "), name, size, msgs, section="Synthetic layout checks")
        uniform = x.copy()
        counts = np.ones(uniform.shape, dtype=int)
        counts[:, 0] = 0
        uniform.X = sparse.csr_matrix(counts)
        size = (7.2, 3.6)
        name = "Zero-and-undefined"
        msgs, _ = render(
            out,
            name,
            uniform,
            td,
            ids,
            "G",
            [GROUPS[6], "Absent", GROUPS[7]],
            size=size,
            rotation=30,
            appearance=args.appearance,
        )
        assert not msgs, msgs
        card(
            "Zero and undefined PSI",
            name,
            size,
            section="Synthetic layout checks",
            desc="The top transcript has zero counts in MN and ImN. The absent group is labelled NA. "
            "The GEX swatch shows the one expression value shared by both observed groups.",
        )
    page = out / "index.html"
    navigation, panels = [], []
    for idx, (name, figures) in enumerate(sections.items()):
        navigation.append(f'<a href="#case-{idx}">{escape(name)}</a>')
        panels.append(
            f'<section id="case-{idx}"><header><h2>{escape(name)}</h2>'
            f'<a href="#cases">Case index ↑</a></header><div class="panels">'
            + "".join(figures)
            + "</div></section>"
        )
    template = Path(__file__).with_name("transcript_gallery.html").read_text(encoding="utf-8")
    page.write_text(
        template.replace("<!-- appearance -->", escape(args.appearance))
        .replace("<!-- cases -->", "".join(navigation))
        .replace("<!-- panels -->", "".join(panels)),
        encoding="utf-8",
    )
    with ZipFile(out / "allos-transcript-plots.zip", "w", compression=ZIP_DEFLATED) as archive:
        archive.write(page, "index.html")
        for filename in sorted(asset_urls):
            archive.write(out / filename, f"figures/{filename}")


if __name__ == "__main__":
    main()
