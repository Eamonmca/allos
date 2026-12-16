"""Sequence access is optional and local to the current session."""

import anndata as ad
import pandas as pd
import pytest

import allos as al


@pytest.fixture
def reference(tmp_path):
    gtf = tmp_path / "models.gtf"
    # Split codons on both strands. The minus-strand model starts with a partial codon.
    gtf.write_text(
        '1\t.\texon\t1\t5\t.\t+\t.\ttranscript_id "a"; gene_name "A";\n'
        '1\t.\texon\t9\t20\t.\t+\t.\ttranscript_id "a";\n'
        '1\t.\tCDS\t2\t5\t.\t+\t0\ttranscript_id "a";\n'
        '1\t.\tCDS\t9\t19\t.\t+\t2\ttranscript_id "a";\n'
        '2\t.\texon\t1\t2\t.\t-\t.\ttranscript_id "b"; gene_name "B";\n'
        '2\t.\texon\t5\t9\t.\t-\t.\ttranscript_id "b";\n'
        '2\t.\tCDS\t1\t2\t.\t-\t2\ttranscript_id "b";\n'
        '2\t.\tCDS\t5\t9\t.\t-\t1\ttranscript_id "b";\n'
        '1\t.\texon\t1\t2\t.\t+\t.\ttranscript_id "c"; gene_name "C";\n'
    )
    fasta = tmp_path / "external_assembly.fa"
    fasta.write_text(">1\ncatggTTTccnnntaatttg\n>2\nGGttCCATT\n")
    return gtf, fasta


def test_spliced_sequences_and_coding_phase(reference):
    gtf, fasta = reference
    td = al.TranscriptData(gtf, reference_fasta=fasta)
    assert td.get_transcript_sequence("a") == "CATGGCCNNNTAATTTG"
    assert td.get_cds_sequence("a") == "ATGGCCNNNTAATTT"
    assert td.get_protein_sequence("a") == "MAX"
    assert td.get_cds_sequence("b") == "AATGGCC"
    assert td.get_protein_sequence("b") == "MA"
    assert td.get_gene_proteins("B") == {"b": "MA"}
    assert td.get_gene_sequences("A") == {"a": td.get_transcript_sequence("a")}
    assert td.get_cds_sequence("c") is None
    assert td.get_protein_sequence("c") is None


def test_external_fasta_is_never_saved(reference, tmp_path):
    gtf, fasta = reference
    td = al.io.read_gtf(gtf, reference_fasta=fasta)
    assert td.get_transcript_sequence("b") == "AATGGCC"
    counts = pd.DataFrame([[2, 3]], index=["cell"], columns=["a", "b"])
    data = al.io.from_counts(counts, gene_symbols=td.gene_symbols)
    al.pp.annotate_transcripts(data, td)
    path = tmp_path / "counts.h5ad"
    data.write_h5ad(path)
    saved = path.read_bytes()
    assert fasta.name.encode() not in saved and b"AATGGCC" not in saved
    restored = ad.read_h5ad(path)
    standalone = al.get.transcripts(restored)
    assert standalone.get_transcript_sequence("a") is None
    assert standalone.get_cds_sequence("b") is None
    assert standalone.get_protein_sequence("b") is None
    assert al.get.transcripts(restored, reference_fasta=fasta).get_protein_sequence("b") == "MA"


def test_fasta_checked_only_at_query_time(reference):
    gtf, fasta = reference
    fasta.unlink()
    td = al.io.read_gtf(gtf, reference_fasta=fasta)
    assert td.get_transcript_length("a") == 17
    with pytest.raises(FileNotFoundError, match="FASTA"):
        td.get_transcript_sequence("a")
    fasta.write_text(">1\nACTG\n")
    with pytest.raises(ValueError, match="outside"):
        td.get_transcript_sequence("a")
    with pytest.raises(ValueError, match="missing"):
        td.get_transcript_sequence("b")
