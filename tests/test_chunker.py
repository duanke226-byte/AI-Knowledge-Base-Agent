import json
import subprocess
import sys
from copy import deepcopy
from dataclasses import asdict, replace
from pathlib import Path

import pytest
from docx import Document

from src.chunker import ChunkConfig, ChunkError, chunk_document
from src.document_parser import parse_document
from src.models import DocumentBlock, ParsedDocument
from test_document_parser import make_pdf


def sample(text):
    return ParsedDocument("a" * 64, "demo.txt", "txt", len(text.encode()),
                          [DocumentBlock(0, "text", None, text)])


def verify(doc, cfg, chunks):
    assert [c.chunk_index for c in chunks] == list(range(len(chunks)))
    assert [c.block_index for c in chunks] == sorted(c.block_index for c in chunks)
    assert len({c.chunk_id for c in chunks}) == len(chunks)
    for block in doc.blocks:
        group = [c for c in chunks if c.block_index == block.block_index]
        if not block.text.strip():
            assert not group
            continue
        previous = None
        for c in group:
            assert (c.document_id, c.source_name, c.file_type) == (doc.document_id, doc.source_name, doc.file_type)
            assert (c.block_type, c.page_number) == (block.block_type, block.page_number)
            assert 0 <= c.start_offset < c.end_offset <= len(block.text)
            assert c.text == block.text[c.start_offset:c.end_offset]
            assert 0 < c.char_count == len(c.text) <= cfg.chunk_size
            if previous is None:
                assert c.start_offset == 0
            else:
                assert c.start_offset == previous.end_offset - cfg.chunk_overlap
                assert c.end_offset > previous.end_offset
            previous = c
        assert previous.end_offset == len(block.text)


@pytest.mark.parametrize(("text", "size", "overlap", "ends"), [
    ("猫🙂", 4, 1, [2]), ("abcd", 4, 0, [4]), ("abcdefgh", 4, 0, [4, 8]),
    ("abcdefghij", 4, 1, [4, 7, 10]), ("abcdefghi", 4, 2, [4, 6, 8, 9]),
    ("", 3, 0, []), (" \r\n\t", 3, 0, []),
])
def test_fixed(text, size, overlap, ends):
    doc = sample(text)
    cfg = ChunkConfig(size, overlap, "fixed")
    chunks = chunk_document(doc, cfg)
    assert [c.end_offset for c in chunks] == ends
    verify(doc, cfg, chunks)


@pytest.mark.parametrize(("text", "expected"), [
    ("abcd\n\nef. ghijk", 6), ("abcd\r\n\r\nef.g", 8),
    ("abcde\nxx. hi", 6), ("中文句子结束。 后续文字", 7),
    ("これは文章です！ 次の文", 8), ("Hello! hi there", 6),
    ("words arelonghere", 6), ("。abcdefghijklmnopqrstuvwxyz", 10),
    ("a" * 10000, 10), ("\n" * 15 + "x", 10),
])
def test_boundaries(text, expected):
    doc = sample(text)
    cfg = ChunkConfig(10, 2)
    chunks = chunk_document(doc, cfg)
    assert chunks[0].end_offset == expected
    verify(doc, cfg, chunks)


@pytest.mark.parametrize("strategy", ["boundary", "fixed"])
def test_extreme_overlap(strategy):
    doc = sample("🙂\n中文. 日本語 " * 9)
    cfg = ChunkConfig(8, 7, strategy)
    chunks = chunk_document(doc, cfg)
    verify(doc, cfg, chunks)
    assert len(chunks) == len(doc.blocks[0].text) - 7


@pytest.mark.parametrize("kwargs", [
    {"chunk_size": 0}, {"chunk_size": -1}, {"chunk_overlap": -1},
    {"chunk_size": 4, "chunk_overlap": 4}, {"chunk_size": 3, "chunk_overlap": 4},
    {"strategy": "random"}, {"chunk_size": True}, {"chunk_overlap": 0.5},
    {"max_chunks": 0}, {"max_output_chars": -1},
])
def test_bad_config(kwargs):
    with pytest.raises(ChunkError):
        ChunkConfig(**kwargs)


@pytest.mark.parametrize("kwargs", [{"max_chunks": 1}, {"max_output_chars": 7}])
def test_output_budget(kwargs):
    with pytest.raises(ChunkError):
        chunk_document(sample("1234567"), ChunkConfig(4, 1, **kwargs))


def test_content_ids():
    doc = sample("日本語🙂")
    snapshot = deepcopy(doc)
    cfg = ChunkConfig()
    first, = chunk_document(doc)
    assert chunk_document(doc, cfg) == [first]
    copy, = chunk_document(replace(doc, source_name="copy.txt"))
    assert copy == replace(first, source_name="copy.txt")
    for change in ({"chunk_size": 499}, {"chunk_overlap": 0}, {"strategy": "fixed"}):
        other, = chunk_document(doc, replace(cfg, **change))
        assert other.text == first.text and other.chunk_id != first.chunk_id
    assert doc == snapshot
    assert json.loads(json.dumps(asdict(first))) == asdict(first)


@pytest.mark.parametrize("block", [
    DocumentBlock(1, "text", None, "abc"), DocumentBlock(0, "text", 1, "abc"),
    DocumentBlock(0, "", None, "abc"), DocumentBlock(0, "text", None, None),
])
def test_invalid_source(block):
    with pytest.raises(ChunkError):
        chunk_document(replace(sample("a"), blocks=[block]))


def test_pdf_integration(tmp_path):
    path = tmp_path / "book.pdf"
    make_pdf(path, [b"BT /F1 12 Tf (First) Tj ET", None, b"BT /F1 12 Tf (Last) Tj ET"])
    doc = parse_document(path)
    cfg = ChunkConfig(3, 1)
    chunks = chunk_document(doc, cfg)
    verify(doc, cfg, chunks)
    assert [c.page_number for c in chunks] == [1, 1, 3, 3]


def test_docx_integration(tmp_path):
    path = tmp_path / "sample.docx"
    word = Document()
    word.add_paragraph("第一段")
    word.add_table(rows=1, cols=1).cell(0, 0).text = "テーブル"
    word.add_paragraph("last")
    word.save(path)
    doc = parse_document(path)
    chunks = chunk_document(doc)
    verify(doc, ChunkConfig(), chunks)
    assert [c.block_type for c in chunks] == ["paragraph", "table", "paragraph"]


def test_chunk_cli(tmp_path):
    path = tmp_path / "demo.txt"
    path.write_bytes("中文 日本語 hello".encode("gb18030"))
    command = [sys.executable, Path(__file__).resolve().parents[1] / "app.py", "--chunk", path]
    result = subprocess.run(command + ["--chunk-size", "8", "--chunk-overlap", "2", "--strategy", "fixed"],
                            capture_output=True, check=True)
    payload = json.loads(result.stdout)
    doc = parse_document(path)
    cfg = ChunkConfig(8, 2, "fixed")
    assert payload["config"] == asdict(cfg)
    assert payload["chunks"] == [asdict(c) for c in chunk_document(doc, cfg)]
    assert payload["chunk_count"] == len(payload["chunks"])
    assert payload["warnings"] == doc.warnings and doc.warnings
    assert "中文 日本語".encode() in result.stdout
    for options in (["--parse", path], ["--chunk-size", "0"]):
        failed = subprocess.run(command + options, capture_output=True)
        assert failed.returncode and failed.stderr and not failed.stdout
