"""Regression cases for sample and transcript identity at the public API boundary."""

import pandas as pd
import pytest

from allos import readers_tests
from allos.transcript_data import TranscriptData


def test_mouse_barcodes_are_joined_within_sample(tmp_path, monkeypatch):
    labels = tmp_path / "clusters.csv"
    pd.DataFrame(
        {"illumina.ident": ["neuron", "glia", "vascular"]}, index=["s190_shared", "s951_shared", "s951_extra"]
    ).to_csv(labels)
    for i, cells in [(1, ["shared", "extra"]), (2, ["shared", "extra"])]:
        pd.DataFrame([["Pkm", "tx", i, 3]], columns=["geneId", "transcriptId", *cells]).to_csv(
            tmp_path / f"mouse_{i}.txt.gz", sep="\t", index=False
        )
    monkeypatch.setattr(readers_tests, "get_resource_path", lambda name: labels)
    monkeypatch.setattr(
        readers_tests,
        "download_test_data",
        lambda *args, output_filename, **kwargs: str(tmp_path / output_filename),
    )
    data = readers_tests.process_mouse_data()
    assert data.obs_names.is_unique
    fields = ["sample", "barcode", "cell_type", "batch"]
    assert list(data.obs[fields].itertuples(index=False, name=None)) == [
        ("s190", "shared", "neuron", "0"),
        ("s951", "shared", "glia", "1"),
        ("s951", "extra", "vascular", "1"),
    ]
    assert data.X[:, 0].tolist() == [1, 2, 3]


def test_ensembl_versions_in_separate_gtf_attributes(tmp_path):
    base = "ENSMUST00000034834"

    def feature(kind, start, end, tid, version):
        extra = f' transcript_version "{version}";' if version else ""
        return f'1\tfixture\t{kind}\t{start}\t{end}\t.\t+\t.\tgene_id "G"; transcript_id "{tid}";{extra}\n'

    gtf = tmp_path / "annotation.gtf"
    gtf.write_text(
        feature("transcript", 1, 8, base, 15)
        + feature("exon", 1, 8, base, None)
        + feature("CDS", 1, 6, base, None)
        + feature("exon", 12, 14, "PB.10.3", 1)
    )
    fasta = tmp_path / "reference.fa"
    fasta.write_text(">1\n" + "ACGT" * 10 + "\n")
    for _ in range(2):  # Fresh index and disk cache.
        td = TranscriptData(str(gtf), str(fasta), cache_dir=str(tmp_path / "cache"))
        assert td.get_transcript_info(base)["transcript_id"] == base + ".15"
        assert td.get_transcript_length(base + ".15") == 8
        assert td.get_transcript_length("PB.10.3") == 3
        for read in (td.get_transcript_info, td.get_transcript_sequence, td.get_cds_sequence):
            with pytest.raises(KeyError, match="exact version"):
                read(base + ".16")
    gtf.write_text(feature("exon", 1, 8, base, 15) + feature("exon", 11, 17, base, 16))
    td = TranscriptData(str(gtf))
    assert [td.get_transcript_length(f"{base}.{v}") for v in (15, 16)] == [8, 7]
    with pytest.raises(ValueError, match="Ambiguous"):
        td.get_transcript_info(base)
    with gtf.open("a") as out:
        out.write(feature("CDS", 1, 6, base, None))
    with pytest.raises(ValueError, match="Ambiguous"):
        TranscriptData(str(gtf))
    gtf.write_text(feature("exon", 1, 8, base + ".15", 16))
    with pytest.raises(ValueError, match="conflicting"):
        TranscriptData(str(gtf))


def test_compact_gtf_cache_and_file_revision(tmp_path):
    import gzip
    import os
    from allos.transcript_data import TranscriptIndex

    lines = (
        'chr1\t.\ttranscript\t10\t40\t.\t-\t.\ttranscript_id "ENSMUST00001";transcript_version 2;\n'
        'chr1\t.\texon\t30\t40\t.\t-\t.\tgene_id "G";transcript_id "ENSMUST00001";gene_name "A; B";\n'
        'chr1\t.\texon\t10\t21\t.\t-\t.\tgene_id "G";transcript_id "ENSMUST00001";gene_name "A; B";\n'
        'chr1\t.\tfive_prime_UTR\t35\t40\t.\t-\t.\ttranscript_id "ENSMUST00001";\n'
        'chr2\t.\texon\t7\t9\t.\t+\t.\tgene_id "H";transcript_id "PB.2.3";\n'
    )
    plain, compressed, cache = tmp_path / "x.gtf", tmp_path / "x.gtf.gz", tmp_path / "cache"
    plain.write_text(lines)
    compressed.write_bytes(gzip.compress(lines.encode()))
    for path in (plain, compressed):
        index = TranscriptIndex.build(path, cache)
        fresh = TranscriptIndex.build(path, cache)
        for obj in (index, fresh):
            rec = obj.tx("ENSMUST00001.2")
            assert (rec.chrom, rec.strand, rec.span, rec.gene_name) == ("chr1", -1, (9, 40), "A; B")
            assert rec.exons.tolist() == [[9, 21], [29, 40]]
            assert rec.utr5.tolist() == [[34, 40]]
            assert rec.cds.shape == (0, 2)
            assert obj.tx("ENSMUST00001") is rec
            assert obj.transcripts_of_gene("A; B") == ["ENSMUST00001.2"]
            assert obj.tx("PB.2.3").span == (6, 9)
        just_chr2 = TranscriptIndex.build(path, cache, keep_chroms=("chr2",))
        assert not just_chr2.transcripts_of_gene("G")
        assert just_chr2.tx("PB.2.3").span == (6, 9)
        with pytest.raises(RuntimeError, match="No transcript rows"):
            TranscriptIndex.build(path, cache, keep_chroms=())
    original = plain.stat()
    plain.write_text(lines.replace("A; B", "C; D"))
    os.utime(plain, ns=(original.st_atime_ns, original.st_mtime_ns + 1))
    assert TranscriptIndex.build(plain, cache).tx("ENSMUST00001").gene_name == "C; D"


def test_annotation_cache_failed_and_concurrent_writes(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    import threading
    from allos import transcript_data

    gtf, cache = tmp_path / "x.gtf", tmp_path / "cache"
    gtf.write_text('1\t.\texon\t2\t7\t.\t+\t.\tgene_id "G"; transcript_id "t";\n')

    def fail(data, stream, **kwargs):
        stream.write(b"incomplete")
        raise OSError("full disk")

    with monkeypatch.context() as m:
        m.setattr(transcript_data.pickle, "dump", fail)
        with pytest.raises(OSError, match="full disk"):
            transcript_data.TranscriptIndex.build(gtf, cache)
    assert list(cache.iterdir()) == []
    writer = transcript_data.pickle.dump
    barrier = threading.Barrier(2)

    def simultaneous(data, stream, **kwargs):
        barrier.wait(timeout=10)
        writer(data, stream, **kwargs)

    with monkeypatch.context() as m, ThreadPoolExecutor(max_workers=2) as pool:
        m.setattr(transcript_data.pickle, "dump", simultaneous)
        jobs = [pool.submit(transcript_data.TranscriptIndex.build, gtf, cache) for _ in range(2)]
        assert all(job.result().tx("t").span == (1, 7) for job in jobs)
    assert len(list(cache.iterdir())) == 1
    assert transcript_data.TranscriptIndex.build(gtf, cache).transcripts_of_gene("G") == ["t"]


def test_mapped_annotations_queries_mutation_and_pickle(tmp_path):
    import gc
    import pickle
    from allos.transcript_data import TranscriptIndex

    gtf, cache = tmp_path / "long.gtf", tmp_path / "index"
    records = [f'1\t.\texon\t1\t5\t.\t+\t.\tgene_id "G"; transcript_id "t{i:03}.1";' for i in range(300)]
    records.append('1\t.\tCDS\t2\t3\t.\t+\t.\tgene_id "G"; transcript_id "t299.2";')
    gtf.write_text("\n".join(records) + "\n")
    idx = TranscriptIndex.build(gtf, cache)
    other = TranscriptIndex.build(gtf, cache)
    first = idx.tx("t000.1")
    first.exons[0, 1] = 8
    for tid, _ in idx._tx_by_id.items():
        pass
    gc.collect()
    assert len(idx._tx_by_id.loaded) < 140
    assert idx.tx("t000") is first and idx.transcript_length("t000.1") == 8
    assert other.transcript_length("t000") == 5
    with pytest.raises(ValueError, match="Ambiguous"):
        idx.tx("t299")
    assert idx.add_gene_names({"t001": "β", "t001.1": "α", "t299": "ambiguous", "t002": "β"}) == 2
    assert idx.transcripts_of_gene("α") == ["t001.1"]
    assert idx.transcripts_of_gene("β") == ["t002.1"]
    assert other.transcripts_of_gene("α") == []
    restored = pickle.loads(pickle.dumps(idx))
    assert restored.isoforms_per_gene(False).to_dict() == {"G": 301}
    assert restored.transcript_lengths_table().set_index("transcript_id_full").loc["t299.2", "length"] == 0
    assert restored.tx("t002").gene_name == "β" and restored.transcript_length("t000") == 8
    assert ("α", "t001") in set(restored.gene_transcript_table().itertuples(index=False, name=None))
    assert restored.list_transcripts(2, prefix="t29") == ["t290.1", "t291.1"]
    assert restored.list_transcripts(-1, prefix="t299") == ["t299.1"]
    assert restored.list_transcripts(10, prefix="no-such-transcript") == []
