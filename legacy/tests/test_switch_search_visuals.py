import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from allos.switch_search import (
    build_pairwise_switch_matrix,
    draw_volcano_panel,
    plot_pairwise_switch_triangle,
    plot_pairwise_switch_triangles,
)


def _results():
    return pd.DataFrame(
        {
            "gene_id": ["g1", "g1", "g2", "g3", "g4", "g5"],
            "group_1": ["A", "A", "A", "B", "B", "C"],
            "group_2": ["B", "B", "C", "C", "C", "D"],
            "adj_pval": [0.001, 0.002, 0.20, 0.01, 0.03, 0.90],
            "delta_pi": [0.30, 0.30, 0.40, 0.20, 0.05, 0.80],
            "max_delta": [0.20, 0.20, -0.30, 0.15, -0.04, 0.60],
            "cramers_v": [0.25, 0.25, 0.30, 0.18, 0.08, 0.60],
        }
    )


def test_pairwise_matrix_retains_zero_hit_groups_and_unique_genes():
    matrix = build_pairwise_switch_matrix(
        _results(),
        groups=["A", "B", "C", "D"],
        fdr_cutoff=0.05,
        effect_col="delta_pi",
        effect_cutoff=0.10,
    )
    assert matrix.loc["A", "B"] == 1  # duplicate g1 rows count once
    assert matrix.loc["B", "C"] == 1
    assert matrix.loc["A", "C"] == 0
    assert matrix.loc["C", "D"] == 0
    pd.testing.assert_frame_equal(matrix, matrix.T.rename_axis("group_1").rename_axis("group_2", axis=1))


def test_pairwise_matrix_rejects_implicit_or_incomplete_contracts():
    with pytest.raises(KeyError, match="gene_id"):
        build_pairwise_switch_matrix(_results().drop(columns="gene_id"))
    with pytest.raises(ValueError, match="omits"):
        build_pairwise_switch_matrix(_results(), groups=["A", "B", "C"])
    with pytest.raises(ValueError, match="effect_col"):
        build_pairwise_switch_matrix(_results(), effect_col=None, effect_cutoff=0.1)


def test_triangle_and_comparison_plots_use_square_cells_and_shared_scale():
    fig, ax, matrix = plot_pairwise_switch_triangle(_results(), groups=["A", "B", "C", "D"])
    assert ax.get_aspect() == 1.0
    assert matrix.shape == (4, 4)
    plt.close(fig)

    fig, axes, matrices = plot_pairwise_switch_triangles(
        {"run 1": _results(), "run 2": _results()},
        groups=["A", "B", "C", "D"],
        shared_scale=True,
        show=False,
    )
    assert len(matrices) == 2
    assert axes.flat[0].collections[0].norm.vmax == axes.flat[1].collections[0].norm.vmax
    plt.close(fig)


@pytest.mark.parametrize("effect_col", ["delta_pi", "cramers_v"])
def test_unsigned_volcano_effects_have_nonnegative_axis_and_one_effect_line(effect_col):
    fig, ax = plt.subplots()
    draw_volcano_panel(
        ax, _results().iloc[:2], effect_col=effect_col, fdr_cutoff=0.05, eff_cutoff=0.10, repel=False
    )
    assert ax.get_xlim()[0] == 0
    vertical = [line for line in ax.lines if np.ptp(line.get_xdata()) == 0]
    assert len(vertical) == 1
    assert ax.get_xlabel() in {"Δπ", "Cramér's V"}
    plt.close(fig)


def test_signed_volcano_effect_has_symmetric_axis_and_two_effect_lines():
    fig, ax = plt.subplots()
    draw_volcano_panel(
        ax,
        _results().iloc[:2],
        effect_col="max_delta",
        effect_mode="signed",
        fdr_cutoff=0.05,
        eff_cutoff=0.10,
        repel=False,
    )
    left, right = ax.get_xlim()
    assert left == pytest.approx(-right)
    vertical = [line for line in ax.lines if np.ptp(line.get_xdata()) == 0]
    assert len(vertical) == 2
    plt.close(fig)


def test_manuscript_direction_preserves_gene_magnitude_and_cutoff():
    from allos.switch_search import volcano_grid

    frame = pd.DataFrame(
        dict(
            gene_id=["left", "right", "background"],
            group_1="A",
            group_2="B",
            delta_pi=[0.16, 0.15, 0.12],
            max_delta=[-0.09, 0.12, -0.07],
            adj_pval=[1e-38, 0.05, 0.6],
        )
    )
    snapshot = frame.copy()
    fig = volcano_grid(frame, show=False, eff_cutoff=0.15)
    ax = fig.axes[0]
    fig.canvas.draw()
    hits = next(c for c in ax.collections if c.get_label() == "significant")
    np.testing.assert_allclose(hits.get_offsets()[:, 0], [-0.16, 0.15])
    assert ax.get_ylim()[1] > 38
    assert ax.get_title() == "A vs\nB"
    assert ax.get_xlim()[0] == -ax.get_xlim()[1] and ax.get_xlabel() == "Δπ"
    assert [t.get_text() for t in fig.legends[0].texts] == ["not significant", "significant"]
    assert "n=2" in {t.get_text() for t in ax.texts}
    assert build_pairwise_switch_matrix(frame, effect_cutoff=0.15).loc["A", "B"] == 2
    assert matplotlib.colors.to_hex(hits.get_facecolors()[0]) == "#ff7f0e"
    pd.testing.assert_frame_equal(frame, snapshot)
    plt.close(fig)


def test_native_contrast_order_and_legacy_signed_tables():
    from allos.switch_search import volcano_grid

    frame = _results().iloc[[2, 3]].copy()
    frame.attrs["comparisons"] = [("B", "C"), ("A", "C")]
    fig = volcano_grid(frame, show=False, share_x=True)
    assert [ax.get_title() for ax in fig.axes] == ["B vs\nC", "A vs\nC"]
    assert fig.axes[0].get_xlim() == fig.axes[1].get_xlim()
    plt.close(fig)
    frame["delta_pi"] = [0.12, -0.3]
    fig = volcano_grid(frame, show=False)
    assert all(ax.get_xlim()[0] < 0 for ax in fig.axes)
    assert fig.axes[0].collections[0].get_offsets()[0, 0] == -0.3
    plt.close(fig)


@pytest.mark.parametrize("triangle", ["upper", "lower"])
def test_pairwise_vector_highlights_missing_and_zero(triangle):
    from io import BytesIO

    fig, ax, m = plot_pairwise_switch_triangle(
        _results(), triangle=triangle, highlight_pairs=[("B", "A")], abbrev={"A": "Alpha"}
    )
    fig.canvas.draw()
    assert "–" in {t.get_text() for t in ax.texts} and "0" in {t.get_text() for t in ax.texts}
    assert m.loc["B", "A"] == 1 and np.isnan(m.loc["D", "A"])
    assert len([p for p in ax.patches if (p.get_gid() or "").startswith("pair-")]) == 1
    assert ax.collections[0].get_clim() == (0, 1)
    out = BytesIO()
    fig.savefig(out, format="svg")
    assert b"<image" not in out.getvalue() and b"Alpha" in out.getvalue()
    plt.close(fig)
    with pytest.raises(ValueError, match="highlight pair"):
        plot_pairwise_switch_triangle(_results(), highlight_pairs=[("X", "A")])
    with pytest.raises(ValueError, match="distinguish"):
        plot_pairwise_switch_triangle(_results(), abbrev={"A": "B"})


def test_gene_labels_reflow_without_hiding_hits_when_export_size_changes():
    from allos.switch_search import volcano_grid

    frame = pd.DataFrame(
        dict(
            gene_id=["Snap25", "Vps29", "Myl6", "Pkm"],
            group_1="A",
            group_2="B",
            delta_pi=[0.49, 0.48, 0.41, 0.42],
            max_delta=[0.35, 0.27, 0.25, -0.28],
            adj_pval=[1e-15, 2e-15, 3.0e-15, 4e-15],
        )
    )
    fig = volcano_grid(frame, show=False)
    ax = fig.axes[0]
    for width in [2.8, 4.5]:
        fig.set_size_inches(width, 3.8)
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        labels = [t for t in ax.texts if t.get_visible() and t.get_text() in set(frame.gene_id)]
        assert len(labels) >= 3
        boxes = [t.get_bbox_patch().get_window_extent(renderer) for t in labels]
        for j, box in enumerate(boxes):
            assert all(ax.bbox.contains(*xy) for xy in box.get_points())
            assert not any(box.overlaps(other) for other in boxes[:j])
            assert not any(
                box.contains(*xy) for xy in ax.transData.transform(ax.collections[0].get_offsets())
            )
    plt.close(fig)
