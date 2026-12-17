"""Reference identity, coordinate checks and persistence on the measured transcript axis."""

import json

import anndata as ad
import pandas as pd
import pytest

import allos as al

BIN1 = ["ENSMUST00000234496.1", "ENSMUST00000234857.1"]
MYL6 = ["ENSMUST00000164181.1", "ENSMUST00000218127.1"]


def attach(x, gene="Bin1", **kwargs):
    al.pp.annotate_proteins(x, al.ProteinAnnotations.example(gene), taxon_id=10090, **kwargs)


def test_existing_gtfs_preserve_protein_version_and_phase():
    for panel in ["demo", "extended", "e18"]:
        td = al.io.read_gtf(al.datasets.mouse_gtf(panel=panel))
        frame = al.get.proteins(td, "Myl6", transcripts=MYL6)
        assert frame.protein_id.tolist() == ["ENSMUSP00000128803.1", "ENSMUSP00000151693.1"]
        assert frame.aa_length.tolist() == [151, 151]
        assert td.protein_to_genome(MYL6[0], 143, 143) == [
            (128492058, 128492059),
            (128491031, 128491033),
        ]
        assert td.protein_to_genome(MYL6[1], 143, 150) == [
            (128492058, 128492059),
            (128491741, 128491764),
        ]
        assert td.protein_to_genome("ENSMUST00000163694.3", 389, 433) == [(59675052, 59675187)]
        for t in frame.transcript_id:
            for a, b in [(1, 1), (151, 151), (1, 151), (142, 151)]:
                blocks = td.protein_to_genome(t, a, b)
                assert sum(hi - lo for lo, hi in blocks) == 3 * (b - a + 1)
        for coords in [(0, 1), (1, 152), (2, 1), (True, 1), (1.0, 2)]:
            with pytest.raises(ValueError):
                td.protein_to_genome(MYL6[0], *coords)


def test_bin1_has_shifted_domain_at_same_genomic_location():
    x = al.datasets.mouse_cortex(annotate=True)
    before = al.get.isoform_usage(x, "Bin1", "cell_type")
    attach(x)
    assert al.get.protein_features(x).empty
    table = al.get.proteins(x, "Bin1")
    assert len(table) == 4 and table.identity.isna().sum() == 2
    assert table.loc[table.status == "no_cds", "aa_length"].isna().all()
    by_id = x.var.loc[BIN1[0], "gene_id"]
    assert al.get.proteins(x, by_id, transcripts=BIN1).aa_length.tolist() == [410, 434]
    hits = al.get.protein_features(x, by_id, transcripts=BIN1, include_candidates=True)
    sh3 = hits.loc[hits.label == "SH3_9"]
    assert sh3.start.tolist() == [344, 368] and sh3.end.tolist() == [407, 431]
    assert sh3.genomic_blocks.tolist() == [[(32432329, 32432425), (32435134, 32435230)]] * 2
    assert {e["hit"] for e in sh3.evidence} == {"PF14604"}
    ref = al.ProteinAnnotations.from_adata(x)
    seqs = [ref.protein(p)["sequence"] for p in sh3.protein_id]
    assert seqs[0] == seqs[1][:304] + seqs[1][328:]
    assert seqs[0][343:407] == seqs[1][367:431]
    pd.testing.assert_frame_equal(before, al.get.isoform_usage(x, "Bin1", "cell_type"))


def test_recover_accepted_rejected_and_candidate_after_roundtrip(tmp_path):
    x = al.datasets.mouse_cortex(annotate=True)
    store = al.ProteinAnnotations.example("Myl6")
    first, second = store.annotations.index
    for i, decision in [(first, "accepted"), (second, "rejected")]:
        store.review_feature(i, decision=decision, actor="test", reason="Checking persistence")
    path = store.save(tmp_path / "local.json")
    al.pp.annotate_proteins(x, path, taxon_id=10090)
    attach(x)
    path.unlink()
    out = tmp_path / "saved.h5ad"
    x[:, ::-1].copy().write_h5ad(out)
    y = ad.read_h5ad(out)
    expected = (
        al.get.protein_features(x, include_candidates=True)
        .sort_values("annotation_id")
        .reset_index(drop=True)
    )
    for z in [
        y,
        al.io.from_anndata(y, layer="counts"),
        al.get.pseudobulk(y, "cell_type"),
        al.concat({"one": x, "two": y}, label="run"),
    ]:
        assert al.get.protein_features(z).annotation_id.tolist() == [first]
        observed = al.get.protein_features(z, include_candidates=True)
        pd.testing.assert_frame_equal(
            expected, observed.sort_values("annotation_id").reset_index(drop=True)
        )
        restored = al.ProteinAnnotations.from_adata(z[:, MYL6])
        assert len(restored.proteins) == 2
        assert restored.annotations.at[second, "status"] == "rejected"
        assert len(restored.annotations.at[first, "history"]) == 2
    table = al.get.proteins(y[:, [MYL6[0]]])
    assert table.transcript_id.tolist() == [MYL6[0]]
    assert al.ProteinAnnotations.from_adata(y[:, [MYL6[0]]]).annotations.index.tolist() == [second]


def test_atomic_failures_and_reannotation():
    x = al.datasets.mouse_cortex(annotate=True)
    attach(x)
    before = x.varm["allos_proteins"].copy()
    with pytest.raises(ValueError, match="overwrite"):
        attach(x)
    with pytest.raises(ValueError, match="view"):
        attach(x[:2])
    with pytest.raises(ValueError, match="taxon_id"):
        al.pp.annotate_proteins(x, al.ProteinAnnotations.example("Myl6"), taxon_id=9606)
    with pytest.raises(ValueError, match="No matching"):
        attach(x[:, MYL6].copy())
    store = al.ProteinAnnotations.example("Myl6")
    payload = json.loads(store.dumps())
    old = payload["proteins"][0]["protein_id"]
    wrong = al.ProteinAnnotations.loads(store.dumps().replace(old, old + ".9"))
    with pytest.raises(ValueError, match="protein ID"):
        al.pp.annotate_proteins(x, wrong, taxon_id=10090)
    pd.testing.assert_frame_equal(x.varm["allos_proteins"], before)
    attach(x, "Myl6")
    attach(x, "Myl6", overwrite=True)
    assert len(al.get.protein_features(x, include_candidates=True)) == 6
    x.uns["taxon_id"] = 9606
    with pytest.raises(ValueError, match="taxon_id"):
        al.get.protein_features(x, include_candidates=True)
    del x.uns["taxon_id"]
    edited = x.copy()
    edited.varm["allos_proteins"].at[MYL6[0], "identity"] = "sequence"
    with pytest.raises(ValueError, match="corrupt"):
        al.get.proteins(edited)
    with pytest.raises(ValueError, match="Conflicting"):
        al.concat({"x": x, "z": edited}, label="run")
    with pytest.warns(UserWarning, match="clears"):
        al.pp.annotate_transcripts(x, al.datasets.mouse_gtf(panel="extended"), overwrite=True)
    assert "allos_proteins" not in x.varm and al.get.protein_features(x).empty


def test_sequence_verification_shared_protein_and_nonmatching_models(tmp_path):
    path = tmp_path / "reference.gtf"
    path.write_text(
        "".join(
            f'1\t.\texon\t1\t9\t.\t+\t.\tgene_name "G"; transcript_id "{t}";\n'
            f'1\t.\tCDS\t1\t9\t.\t+\t0\ttranscript_id "{t}";\n'
            f'1\t.\tstop_codon\t7\t9\t.\t+\t0\ttranscript_id "{t}";\n'
            for t in ["a", "b"]
        )
    )
    fasta = tmp_path / "genome.fa"
    fasta.write_text(">1\nATGGCTTAA\n")
    x = al.io.from_counts(
        pd.DataFrame([[2, 3, 7]], index=["cell"], columns=["a", "b", "u"]),
        gene_symbols=dict.fromkeys(["a", "b", "u"], "G"),
    )
    with pytest.warns(UserWarning, match="Matched"):
        al.pp.annotate_transcripts(x, path)
    assert al.get.proteins(x).status.tolist() == ["cds", "cds", "no_model"]
    store = al.ProteinAnnotations()
    src = dict(uri="local", title="Test", locator="test", version="1")
    store.add_protein(
        "P", "MA", name="A", gene_name="G", taxon_id=10090, source=src, transcript_ids=["a", "b"]
    )
    with pytest.raises(ValueError, match="reference_fasta"):
        al.pp.annotate_proteins(x, store, taxon_id=10090)
    with pytest.raises(ValueError, match="sequence mismatch"):
        bad = tmp_path / "wrong.fa"
        bad.write_text(">1\nATGACTTAA\n")
        al.pp.annotate_proteins(x, store, taxon_id=10090, reference_fasta=bad)
    al.pp.annotate_proteins(x, store, taxon_id=10090, reference_fasta=fasta)
    identity = al.get.proteins(x).identity
    assert identity.iloc[:2].tolist() == ["sequence", "sequence"] and pd.isna(identity.iloc[2])
    assert al.ProteinAnnotations.from_adata(x).protein("P")["transcript_ids"] == ["a", "b"]
    out = tmp_path / "saved.h5ad"
    x.write_h5ad(out)
    assert b"genome.fa" not in out.read_bytes() and b"ATGGCTTAA" not in out.read_bytes()
    with pytest.warns(UserWarning, match="Matched 1 of 2"):
        al.pp.annotate_proteins(
            x[:, ["b"]].copy(), store, taxon_id=10090, reference_fasta=fasta, overwrite=True
        )


def test_initial_partial_codon_and_inconsistent_downstream_phases(tmp_path):
    path = tmp_path / "phase.gtf"
    path.write_text(
        "".join(
            f'2\t.\texon\t1\t2\t.\t-\t.\ttranscript_id "{t}"; gene_name "G"; protein_id "ENSP01";\n'
            f'2\t.\texon\t5\t9\t.\t-\t.\ttranscript_id "{t}";\n'
            f'2\t.\tCDS\t1\t2\t.\t-\t{last}\ttranscript_id "{t}"; protein_id "ENSP01.2";\n'
            f'2\t.\tCDS\t5\t9\t.\t-\t{first}\ttranscript_id "{t}"; protein_version "2";\n'
            for t, first, last in [("good", 1, 2), ("bad", 1, 0), ("missing", ".", 2)]
        )
    )
    td = al.io.read_gtf(path)
    table = al.get.proteins(td)
    assert set(table.protein_id) == {"ENSP01.2"}
    assert table.status.tolist() == ["partial_cds", "invalid_cds", "unknown_phase"]
    assert td.protein_to_genome("good", 2, 2) == [(4, 5), (0, 2)]
    for t in ["bad", "missing"]:
        with pytest.raises(ValueError, match="Cannot map"):
            td.protein_to_genome(t, 1, 1)
    path.write_text(path.read_text().replace('protein_version "2"', 'protein_version "3"'))
    with pytest.raises(ValueError, match="protein_version"):
        al.io.read_gtf(path)
