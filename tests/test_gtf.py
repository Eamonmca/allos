"""Transcript identities and interval semantics at the GTF input boundary."""

import gzip
import hashlib
from collections import Counter

import pytest

import allos as al


def test_mouse_gtf_preserves_cds_phase_and_strand(tmp_path):
    path = al.datasets.mouse_gtf()
    raw = path.read_bytes()
    compressed = tmp_path / "mouse.gtf.gz"
    compressed.write_bytes(gzip.compress(raw))
    for source in (path, str(compressed)):
        tx = al.io.read_gtf(source)
        assert tx.gtf_sha256 == hashlib.sha256(raw).hexdigest()
        assert len(tx.transcript_ids) == 23
        tid = "ENSMUST00000164181.1"
        assert tx.gene_symbols[tid] == "Myl6"
        blocks = tx.arrays(tid)
        assert blocks["strand"] == -1 and blocks["chrom"] == "10"
        assert blocks["exons"].shape == (6, 2)
        assert blocks["junctions"][0].tolist() == [128491033, 128492058]
        assert blocks["cds_phase"].tolist() == [2, 2, 2, 2, 0, 0]
        phases = Counter(p for t in tx.transcript_ids for p in tx.arrays(t)["cds_phase"])
        assert phases == {0: 109, 1: 23, 2: 30}


def test_gtf_assembles_metadata_and_keeps_non_ensembl_ids(tmp_path):
    path = tmp_path / "input.gtf"
    path.write_text(
        "# header\n"
        '1\t.\tgene\t1\t20\t.\t+\t.\tgene_id "G";\n'
        '1\t.\texon\t12\t20\t.\t+\t.\ttranscript_id "ENST001"; gene_name "A; B";\n'
        '1\t.\texon\t1\t6\t.\t+\t.\ttranscript_id "ENST001"; gene_id "G";\n'
        '1\t.\ttranscript\t1\t20\t.\t+\t.\ttranscript_id "ENST001";transcript_version 2;\n'
        '1\t.\tCDS\t4\t6\t.\t+\t.\ttranscript_id "ENST001.2"; protein_id "P";\n'
        '1\t.\tfive_prime_UTR\t1\t3\t.\t+\t.\ttranscript_id "ENST001";\n'
        '1\t.\tthree_prime_utr\t12\t20\t.\t+\t.\ttranscript_id "ENST001";\n'
        '2\t.\texon\t7\t9\t.\t-\t.\ttranscript_id "PB.10.3"; transcript_version "4";\n'
        '2\t.\texon\t10\t10\t.\t-\t.\ttranscript_id "STRG.1.1";\n'
    )
    tx = al.io.read_gtf(path)
    assert set(tx.transcript_ids) == {"ENST001.2", "PB.10.3", "STRG.1.1"}
    assert tx.gene_symbols["ENST001.2"] == "A; B"
    assert tx.get_transcript_info("ENST001.2")["gene_id"] == "G"
    blocks = tx.arrays("ENST001.2")
    assert blocks["exons"].tolist() == [[0, 6], [11, 20]]
    assert blocks["cds_phase"].tolist() == [-1]
    assert blocks["utr5"].tolist() == [[0, 3]]
    assert blocks["utr3"].tolist() == [[11, 20]]
    assert tx.arrays("STRG.1.1")["exons"].tolist() == [[9, 10]]


def test_ambiguous_unversioned_features_fail(tmp_path):
    path = tmp_path / "versions.gtf"
    rows = '1\t.\texon\t1\t6\t.\t+\t.\ttranscript_id "ENST001.{}";\n'
    path.write_text(rows.format(1) + rows.format(2))
    assert set(al.io.read_gtf(path).transcript_ids) == {"ENST001.1", "ENST001.2"}
    with path.open("a") as out:
        out.write('1\t.\tCDS\t1\t3\t.\t+\t0\ttranscript_id "ENST001";\n')
    with pytest.raises(ValueError, match="Ambiguous"):
        al.io.read_gtf(path)


@pytest.mark.parametrize(
    ("extra", "error"),
    [
        ('1\t.\texon\t1\t6\t.\t+\t.\ttranscript_id "ENST001.2"; transcript_version 1;', "version"),
        ('1\t.\texon\t0\t3\t.\t+\t.\ttranscript_id "T";', "coordinates"),
        ('1\t.\tCDS\t1\t3\t.\t+\t3\ttranscript_id "T";', "phase"),
        ('2\t.\texon\t1\t3\t.\t+\t.\ttranscript_id "T";', "chrom"),
        ('1\t.\texon\t1\t3\t.\t-\t.\ttranscript_id "T";', "strand"),
        ('1\t.\texon\t3\t8\t.\t+\t.\ttranscript_id "T";', "Overlapping"),
        ('1\t.\texon\t1\t3\t.\t+\t.\tgene_id "G";', "transcript_id"),
    ],
)
def test_invalid_features(tmp_path, extra, error):
    path = tmp_path / "bad.gtf"
    path.write_text('1\t.\texon\t1\t4\t.\t+\t.\ttranscript_id "T";\n' + extra)
    with pytest.raises(ValueError, match=error):
        al.io.read_gtf(path)


def test_no_exons(tmp_path):
    path = tmp_path / "input.gtf"
    path.write_text('1\t.\ttranscript\t1\t5\t.\t+\t.\ttranscript_id "missing";\n')
    with pytest.raises(ValueError, match="exons"):
        al.io.read_gtf(path)
    with path.open("a") as out:
        out.write('1\t.\texon\t1\t5\t.\t+\t.\ttranscript_id "T";\n')
    with pytest.warns(UserWarning, match="Skipped 1"):
        tx = al.io.read_gtf(path)
    assert list(tx.transcript_ids) == ["T"]


@pytest.mark.parametrize("filename", ["models.gtf", "models.gtf.gz"])
def test_export_gtf_round_trip(tmp_path, filename):
    td = al.io.read_gtf(al.datasets.mouse_gtf())
    path = tmp_path / filename
    td.to_gtf(path, include_cds=True)
    restored = al.io.read_gtf(path)
    assert restored.transcript_ids.equals(td.transcript_ids)
    for tid in td.transcript_ids:
        assert restored.get_transcript_info(tid) == td.get_transcript_info(tid)
        before, after = td.arrays(tid), restored.arrays(tid)
        for key in ("exons", "cds", "cds_phase", "start_codon", "stop_codon"):
            assert before[key].tolist() == after[key].tolist()
    opener = gzip.open if filename.endswith(".gz") else open
    with opener(path, "rt") as stream:
        exons = [row for row in stream if "\texon\t" in row and "ENSMUST00000164181.1" in row]
    assert exons[0].endswith('exon_number "6";\n') and exons[-1].endswith('exon_number "1";\n')


def test_export_without_cds_or_gene_id(tmp_path):
    source, dest = tmp_path / "input.gtf", tmp_path / "exons.gtf"
    source.write_text(
        '1\t.\texon\t1\t6\t.\t+\t.\ttranscript_id "PB.10.3"; gene_name "A; B";\n'
        '1\t.\tCDS\t4\t6\t.\t+\t.\ttranscript_id "PB.10.3";\n'
    )
    al.io.read_gtf(source).to_gtf(dest, include_cds=False)
    assert "gene_id" not in dest.read_text() and "\tCDS\t" not in dest.read_text()
    assert al.io.read_gtf(dest).gene_symbols["PB.10.3"] == "A; B"
