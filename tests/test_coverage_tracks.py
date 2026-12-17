"""Public coverage-track checks using a real GTF and independently counted reads."""

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pysam
import pytest
from matplotlib.colors import to_hex

import allos as al

IDS = ["ENSMUST00000218127.1", "ENSMUST00000164181.1"]
START, END = 128490859, 128493875


@pytest.fixture
def example():
    td = al.io.read_gtf(al.datasets.mouse_gtf())
    depth = pd.DataFrame({"rg": [14, 0, 3], "n": [5, 0, 5]}, index=[START, START + 10, END - 1])
    junctions = pd.DataFrame(
        [("rg", 128491033, 128491719, 9.5), ("n", 128491033, 128492058, 5.0)],
        columns=["group", "start", "end", "count"],
    )
    yield td, depth, junctions
    plt.close("all")


def test_profiles_align_depth_arc_and_model(example):
    td, depth, junctions = example
    copy = depth.copy()
    initial = mpl.rcParams["font.size"]
    fig = al.pl.coverage_tracks(
        td,
        "Myl6",
        depth=depth,
        junctions=junctions,
        transcripts=IDS,
        intron_scale=1,
        highlight="SE",
        palette={"rg": "purple", "n": "teal"},
        ylim={"rg": 28, "n": 10},
        group_labels={"rg": "Radial glia"},
        note="Example",
    )
    fig.canvas.draw()
    assert mpl.rcParams["font.size"] == initial
    pd.testing.assert_frame_equal(depth, copy)
    glia, neurons, models = fig.axes
    assert to_hex(glia.collections[0].get_facecolor()[0]) == "#800080"
    assert {"rg", "Radial glia", "9.5", "0–28"} <= {t.get_text() for t in glia.texts}
    assert {"n", "5", "0–10"} <= {t.get_text() for t in neurons.texts}
    assert {"Myl6-206", "Myl6-201"} <= {t.get_text() for t in models.texts}
    assert {"3′    128,490,860", "128,493,875    5′", "chr10", "Example"} <= {
        t.get_text() for t in fig.texts
    }
    # The first ten bases have depth 14 on a 0–28 scale. The terminal base
    # has its own depth, and the right edge is the exclusive end of the locus.
    x, y = glia.collections[0].get_paths()[0].vertices.T
    assert y.max() == 0.5
    np.testing.assert_allclose(x[y == 0.5].max(), 10 / (END - START))
    np.testing.assert_allclose(x[y == 3 / 28].max(), 1)
    left, right = glia.lines[-1].get_xdata()[[0, -1]]
    np.testing.assert_allclose(
        [left, right], (np.array([128491033, 128491719]) - START) / (END - START)
    )
    assert glia.patches[0].get_x() == pytest.approx(right)
    assert glia.patches[0].get_width() == pytest.approx(45 / (END - START))
    assert any(p.get_x() == pytest.approx(right) for p in models.patches)


def test_profiles_from_bam_on_anndata(example):
    bam, _ = al.datasets.mouse_bam()
    depth = np.zeros(END - START)
    with pysam.AlignmentFile(bam) as src:
        for record in src.fetch("10", START, END):
            for start, end in record.get_blocks():
                depth[max(0, start - START) : min(len(depth), end - START)] += 1
    frame = pd.DataFrame({"all": depth}, index=range(START, END))
    data = al.datasets.mouse_e18("s190", annotate=True)
    lanes = al.pl.coverage_tracks(
        data, "Myl6", depth=frame, top_n=1, ylim=2 * depth.max(), show=False
    )
    assert len(lanes) == 2
    assert lanes[0].collections[0].get_paths()[0].vertices[:, 1].max() == pytest.approx(0.5)
    assert len([t for t in lanes[1].texts if t.get_text()]) == 1


def test_profiles_accept_zero_depth_and_empty_junctions(example):
    td, depth, junctions = example
    fig = al.pl.coverage_tracks(
        td, "Myl6", depth=depth * 0, junctions=junctions.iloc[:0], top_n=None
    )
    assert {"0–1", "rg"} == {t.get_text() for t in fig.axes[0].texts}
    assert all(np.isfinite(a.collections[0].get_paths()[0].vertices).all() for a in fig.axes[:2])


@pytest.mark.parametrize(
    "bad, match",
    [
        (lambda d: d.iloc[::-1], "increasing"),
        (lambda d: d.set_axis([START, START, END - 1]), "increasing"),
        (lambda d: d.reset_index(drop=True), "overlap"),
        (lambda d: d.set_axis(["rg", "rg"], axis=1), "unique"),
        (lambda d: d.assign(n=np.inf), "finite"),
        (lambda d: d.assign(n=-1), "non-negative"),
    ],
)
def test_bad_profiles_rejected(example, bad, match):
    td, depth, _ = example
    with pytest.raises(ValueError, match=match):
        al.pl.coverage_tracks(td, "Myl6", depth=bad(depth))


@pytest.mark.parametrize(
    "bad, match",
    [
        (lambda j: j.drop(columns="count"), "count"),
        (lambda j: j.assign(group="other"), "group"),
        (lambda j: j.assign(count=-1), "non-negative"),
        (lambda j: j.assign(start=10), "within depth"),
        (lambda j: j.assign(end=j.start), "nonempty"),
        (lambda j: j.assign(start=j.start + 0.5), "integer"),
        (lambda j: pd.concat([j, j]), "duplicate"),
    ],
)
def test_bad_junctions_rejected(example, bad, match):
    td, depth, junctions = example
    with pytest.raises(ValueError, match=match):
        al.pl.coverage_tracks(td, "Myl6", depth=depth, junctions=bad(junctions))


def test_profiles_fail_cleanly(example):
    td, depth, _ = example
    for kw, match in [
        ({"ylim": 10}, "upper bound"),
        ({"ylim": {"rg": 20}}, "upper bound"),
        ({"figsize": (2, 2)}, "figsize"),
        ({"show": "yes"}, "show"),
    ]:
        with pytest.raises((ValueError, TypeError), match=match):
            al.pl.coverage_tracks(td, "Myl6", depth=depth, **kw)
    assert not plt.get_fignums()
