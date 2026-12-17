"""Reused barcodes must stay local to their BAM, even after suffix removal."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pysam
import pytest

import allos as al


@pytest.fixture
def libraries(tmp_path):
    bam, cells = al.datasets.mouse_bam()
    # Copy only alternate cells into B so a sample swap or cross-talk changes the signal.
    other = tmp_path / "second.bam"
    keep = set(cells.index[::2])
    with (
        pysam.AlignmentFile(bam) as source,
        pysam.AlignmentFile(other, "wb", template=source) as out,
    ):
        for record in source:
            barcode = record.get_tag("CB")
            if barcode in keep:
                record.set_tag("CB", barcode + "-2")
                out.write(record)
    pysam.index(str(other))
    obs = pd.concat(
        [
            cells.assign(library=label, barcode=cells.index + "-1").add_prefix(label, axis=0)
            for label in ("A", "B")
        ]
    ).drop(columns="sample")
    # Interleave samples, opposite to BAM order.
    obs = obs.rename_axis("cell").sort_values("barcode", kind="stable")
    opts = dict(
        sample_key="library",
        barcode_key="barcode",
        strip_suffix=True,
        transcript_data=al.io.read_gtf(al.datasets.mouse_gtf()),
    )
    return {"B": other, "A": bam}, cells, obs, opts


def test_sample_local_coverage_and_pooled_denominator(libraries):
    paths, cells, obs, opts = libraries
    by_sample = al.get.coverage(obs, "Myl6", bam=paths, groupby="library", **opts)
    expected = []
    for label, subset in [("A", cells), ("B", cells.iloc[::2])]:
        depth, junctions = al.get.coverage(
            subset, "Myl6", bam=paths["A"], transcript_data=opts["transcript_data"]
        )
        expected.append(depth["All cells"].to_numpy())
        np.testing.assert_array_equal(by_sample.depth[label], expected[-1])
        pd.testing.assert_frame_equal(
            by_sample.junctions.query("group == @label").reset_index(drop=True),
            junctions.assign(group=label),
        )
    pooled = al.get.coverage(obs, "Myl6", bam=paths, normalization="per_1000_cells", **opts)
    # Cells with no reads in B still contribute to the pooled denominator.
    np.testing.assert_allclose(pooled.depth["All cells"], sum(expected) * 1000 / len(obs))
    assert pooled.junctions["count"].sum() == by_sample.junctions["count"].sum()


def test_junction_counts_keep_cell_order_across_samples(libraries):
    paths, cells, obs, opts = libraries
    ref = al.io.read_bam_junctions(
        paths["A"], cells, "Myl6", transcript_data=opts["transcript_data"]
    )
    result = al.io.read_bam_junctions(paths, obs, "Myl6", **opts)
    pd.testing.assert_frame_equal(result.obs, obs)
    pd.testing.assert_index_equal(result.var_names, ref.var_names)
    expected = np.repeat(ref.layers["counts"].toarray(), 2, axis=0)
    expected[3::4] = 0  # Odd-numbered cells in B are missing from the second BAM.
    np.testing.assert_array_equal(result.layers["counts"].toarray(), expected)


def test_read_sampling_is_capped_per_group(libraries):
    paths, _, obs, opts = libraries
    fig = al.pl.read_structures(
        obs, "Myl6", bam=paths, groupby="library", groups=["B", "A"], max_reads=3, **opts
    )
    try:
        assert [label.get_text() for label in fig.texts] == ["B", "A"]
        for ax in fig.axes[:2]:
            blocks = [p.vertices[:, 1] for p in ax.collections[0].get_paths()]
            assert len({y.min() for y in blocks if np.ptp(y) > 0}) == 3
    finally:
        plt.close(fig)


def test_bam_map_and_barcode_guards(libraries):
    paths, _, obs, opts = libraries
    for bam, match in [
        (paths["A"], "Multiple samples"),
        ({"A": paths["A"]}, "match the sample labels"),
        ({**paths, "C": paths["A"]}, "match the sample labels"),
        (dict.fromkeys(paths, paths["A"]), "same BAM"),
    ]:
        with pytest.raises(ValueError, match=match):
            al.get.coverage(obs, "Myl6", bam=bam, **opts)
    with pytest.raises(ValueError, match="No matching barcodes"):
        al.get.coverage(obs, "Myl6", bam=paths, **{**opts, "strip_suffix": False})
    obs.iloc[2, obs.columns.get_loc("barcode")] = "cell000-9"
    with pytest.raises(ValueError, match="Duplicate barcode"):
        al.io.read_bam_junctions(paths, obs, "Myl6", **opts)
