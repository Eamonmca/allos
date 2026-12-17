"""Public transcript queries and exact transcript-to-count alignment."""

import anndata as ad
import numpy as np
import pandas as pd
import pytest

import allos as al

MYL6 = ["ENSMUST00000164181.1", "ENSMUST00000218127.1"]


def test_plot_queries_keep_versions_and_strand():
    td = al.TranscriptData(al.datasets.mouse_gtf())
    assert td.get_transcripts_by_gene_name("Myl6") == MYL6
    assert td.get_transcripts_by_gene_id("Myl6") == MYL6
    assert td.get_transcripts_by_gene_id("ENSMUSG00000090841") == MYL6
    tid = MYL6[0]
    info = td.get_transcript_info(tid.split(".")[0])
    assert info["transcript_id"] == tid and info["gene_name"] == info["gene_symbol"] == "Myl6"
    assert (info["cds_start"], info["cds_end"]) == (128491007, 128493811)
    assert td.get_chromosome(tid) == "10"
    exons, strand = td.get_exon_coords_and_strand(tid)
    assert strand == td.get_strand(tid) == -1
    assert exons[0] == [128490859, 128491033]
    assert td.get_exons(tid)[["Start", "End"]].values.tolist() == exons
    assert (
        td.get_intron_ranges(tid)[["Start", "End"]].values.tolist()
        == td.arrays(tid)["junctions"].tolist()
    )
    assert td.get_cds(tid).shape[0] == 6 and td.get_utr(tid).empty
    lengths = td.transcript_lengths_table().set_index("transcript_id")
    assert lengths.loc[MYL6, "length"].tolist() == [665, 691]
    assert td.isoforms_per_gene()["Myl6"] == 2
    with pytest.raises(KeyError):
        td.get_transcript_info(tid.replace(".1", ".9"))


def test_gene_map_and_models_share_the_same_ids(tmp_path):
    td = al.io.read_gtf(al.datasets.mouse_gtf())
    table = tmp_path / "isoquant.transcript_counts.tsv"
    table.write_text(f"#feature_id\tcount\n{MYL6[1]}\t3\n{MYL6[0]}\t5\n")
    data = al.io.read_isoquant(table, gene_symbols=td.gene_symbols)
    al.pp.annotate_transcripts(data, td)
    result = al.get.transcripts(data, gene="ENSMUSG00000090841")
    assert result.transcript_ids.tolist() == MYL6[::-1]
    assert result.gene_symbols.tolist() == ["Myl6", "Myl6"]
    np.testing.assert_array_equal(data.layers["counts"].toarray(), [[3, 5]])


def test_no_implicit_version_changes_or_locus_merging(tmp_path):
    path = tmp_path / "distinct.gtf"
    path.write_text(
        "".join(
            f'1\t.\texon\t1\t9\t.\t+\t.\ttranscript_id "ENST001.{i}"; gene_id "G{i}"; gene_name "Shared";\n'
            for i in [1, 2]
        )
    )
    td = al.io.read_gtf(path)
    with pytest.raises(ValueError, match="Ambiguous"):
        td.arrays("ENST001")
    with pytest.raises(ValueError, match="gene IDs"):
        td.get_transcripts_by_gene_name("Shared")
    counts = pd.DataFrame([[2, 3]], index=["c"], columns=td.transcript_ids)
    data = al.io.from_counts(counts, gene_symbols=td.gene_symbols)
    al.pp.annotate_transcripts(data, td)
    with pytest.raises(ValueError, match="gene IDs"):
        al.get.transcripts(data, gene="Shared")
    assert al.get.transcripts(data, gene="G1").transcript_ids.tolist() == ["ENST001.1"]
    assert td.isoforms_per_gene(False).to_dict() == {"G1": 1, "G2": 1}
    with pytest.raises(ValueError, match="gene IDs"):
        td.isoforms_per_gene()


def test_annotation_conflicts_leave_measurements_intact():
    data = al.datasets.mouse_spatial()
    td = al.io.read_gtf(al.datasets.mouse_gtf())
    with pytest.raises(ValueError, match="annotate_transcripts"):
        al.get.transcripts(data)
    for col in ["gene_symbol", "gene_id"]:
        wrong = data.copy()
        wrong.var[col] = "wrong"
        with pytest.raises(ValueError, match=col):
            al.pp.annotate_transcripts(wrong, td)
        assert not wrong.varm and not wrong.uns
    wrong = data.copy()
    wrong.var_names = wrong.var_names + ".7"
    with pytest.raises(ValueError, match="No matching"):
        al.pp.annotate_transcripts(wrong, td)
    al.pp.annotate_transcripts(data, td)
    with pytest.raises(ValueError, match="overwrite"):
        al.pp.annotate_transcripts(data, td)
    al.pp.annotate_transcripts(data, td, overwrite=True)
    data.var_names = wrong.var_names
    with pytest.raises(ValueError, match="changed"):
        al.get.transcripts(data)


def test_import_follows_feature_axis_and_avoids_legacy_object(tmp_path):
    data = al.datasets.mouse_spatial()
    data.uns["allos"] = {"unrelated": "keep"}
    data.raw = data.copy()
    al.pp.annotate_transcripts(data, al.datasets.mouse_gtf())
    new = al.io.from_anndata(data)
    assert al.get.transcripts(new).transcript_ids.equals(data.var_names)
    old = al.io.from_anndata(data, use_raw=True)
    assert not old.varm and old.uns["allos"] == {"unrelated": "keep"}
    old.uns.update(
        _transcript_gtf="missing.gtf", _transcript_fasta="old.fa", transcript_data=object()
    )
    with pytest.warns(UserWarning, match="Legacy"):
        clean = al.io.from_anndata(old)
    assert "transcript_data" in old.uns
    al.pp.annotate_transcripts(clean, al.datasets.mouse_gtf())
    path = tmp_path / "migrated.h5ad"
    clean.write_h5ad(path)
    restored = ad.read_h5ad(path)
    assert all(
        k not in restored.uns for k in ["transcript_data", "_transcript_gtf", "_transcript_fasta"]
    )
    assert al.get.transcripts(restored).transcript_ids.equals(data.var_names)
    restored.uns["allos"]["schema"] = 999
    with pytest.raises(ValueError, match="unsupported"):
        al.get.transcripts(restored)


def test_custom_symbols_follow_exact_ids_and_survive_reopening(tmp_path):
    gtf = tmp_path / "novel.gtf"
    gtf.write_text('1\t.\texon\t1\t12\t.\t+\t.\ttranscript_id "PB.10.3";\n')
    td = al.io.read_gtf(gtf, gene_name_map={"PB.10.3": "First"})
    assert td.get_transcripts_by_gene_name("First") == ["PB.10.3"]
    assert td.add_gene_names(pd.Series({"PB.10.3": "Myl6", "PB.10": "Other"})) == 1
    assert td.get_transcripts_by_gene_name("First") == []
    obj = al.io.from_counts(
        pd.DataFrame([[3]], index=["c"], columns=["PB.10.3"]), gene_symbols=td.gene_symbols
    )
    al.pp.annotate_transcripts(obj, td)
    obj.write_h5ad(tmp_path / "test.h5ad")
    saved = ad.read_h5ad(tmp_path / "test.h5ad")
    mapped = al.get.transcripts(saved)
    assert mapped.get_transcripts_by_gene_name("Myl6") == ["PB.10.3"]
    assert mapped.add_gene_names({"PB.10.3": "Other"}) == 1
    assert saved.var.loc["PB.10.3", "gene_symbol"] == "Myl6"
