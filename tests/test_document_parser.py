import hashlib
import json
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path
from zipfile import ZipFile

import pytest
from docx import Document
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

from src import document_parser as parser


def make_pdf(path, pages, password=None):
    writer = PdfWriter()
    font = DictionaryObject({
        NameObject("/Type"): NameObject("/Font"),
        NameObject("/Subtype"): NameObject("/Type1"),
        NameObject("/BaseFont"): NameObject("/Helvetica"),
    })
    for operators in pages:
        page = writer.add_blank_page(width=300, height=200)
        if operators is not None:
            page[NameObject("/Resources")] = DictionaryObject({
                NameObject("/Font"): DictionaryObject({NameObject("/F1"): font})
            })
            stream = DecodedStreamObject()
            stream.set_data(operators)
            page[NameObject("/Contents")] = writer._add_object(stream)
    if password:
        writer.encrypt(password)
    writer.write(path)


@pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig", "gb18030"])
def test_text_snapshot(tmp_path, encoding):
    text = "中文 日本語 English\r\n\r\n第二段\n"
    raw = text.encode(encoding)
    path = tmp_path / "示例.TXT"
    path.write_bytes(raw)
    doc = parser.parse_document(str(path))
    assert doc.encoding == encoding
    assert bool(doc.warnings) == (encoding == "gb18030")
    assert doc.blocks == [parser.DocumentBlock(0, "text", None, text)]
    assert doc.file_size == len(raw)
    assert doc.file_type == "txt"
    assert doc.source_name == path.name
    assert doc.document_id == hashlib.sha256(raw).hexdigest()
    assert path.read_bytes() == raw
    second = tmp_path / "copy.txt"
    second.write_bytes(raw)
    copy = parser.parse_document(second)
    assert copy.document_id == doc.document_id
    assert copy.source_name == second.name
    assert json.loads(json.dumps(asdict(doc)))["blocks"][0]["text"] == text


def test_markdown_cli(tmp_path):
    path = tmp_path / "example.MD"
    text = "# 中文 日本語\n\n- item\n\n```py\nprint(1)\n```\n"
    path.write_bytes(text.encode())
    app = Path(__file__).resolve().parents[1] / "app.py"
    result = subprocess.run([sys.executable, app, "--parse", path], capture_output=True, check=True)
    assert "中文 日本語".encode() in result.stdout
    block, = json.loads(result.stdout)["blocks"]
    assert block == {"block_index": 0, "block_type": "markdown", "page_number": None, "text": text}
    failed = subprocess.run([sys.executable, app, "--parse", tmp_path], capture_output=True)
    assert failed.returncode == 1
    assert b"NotRegularFileError" in failed.stderr
    assert not failed.stdout


def test_pdf_physical_pages(tmp_path):
    path = tmp_path / "book.pdf"
    make_pdf(path, [b"BT /F1 12 Tf 10 90 Td (First) Tj ET", None, b"0 0 m 20 20 l S",
                    b"BT /F1 12 Tf 10 90 Td (Last) Tj ET"])
    doc = parser.parse_document(path)
    assert doc.blocks == [parser.DocumentBlock(0, "page", 1, "First"),
                          parser.DocumentBlock(1, "page", 4, "Last")]
    assert doc.warnings == ["第 2 页无页面内容流。", "第 3 页有内容流，但未提取到正文。"]


def test_empty_pdf(tmp_path):
    path = tmp_path / "blank.pdf"
    make_pdf(path, [None])
    with pytest.raises(parser.EmptyDocumentError, match="第 1 页"):
        parser.parse_document(path)


def test_encrypted_pdf(tmp_path):
    path = tmp_path / "locked.pdf"
    make_pdf(path, [None], "sample")
    with pytest.raises(parser.EncryptedPdfError):
        parser.parse_document(path)


def test_docx_body_order(tmp_path):
    path = tmp_path / "order.docx"
    word = Document()
    word.add_paragraph("前言")
    table = word.add_table(rows=2, cols=2)
    for cell, value in zip(table._cells, ["甲", "乙", "丙", "丁"], strict=True):
        cell.text = value
    word.add_paragraph("结语")
    word.save(path)
    assert parser.parse_document(path).blocks == [
        parser.DocumentBlock(0, "paragraph", None, "前言"),
        parser.DocumentBlock(1, "table", None, "甲\t乙\n丙\t丁"),
        parser.DocumentBlock(2, "paragraph", None, "结语"),
    ]


@pytest.mark.parametrize(("name", "raw", "error"), [
    ("old.doc", b"data", parser.UnsupportedFormatError),
    ("zero.txt", b"", parser.EmptyDocumentError),
    ("space.txt", b" \t\r\n", parser.EmptyDocumentError),
    ("broken.txt", b"\xff", parser.TextDecodeError),
    ("badbom.txt", b"\xef\xbb\xbf\xff", parser.TextDecodeError),
    ("broken.pdf", b"broken", parser.InvalidDocumentError),
    ("broken.docx", b"broken", parser.InvalidDocumentError),
])
def test_invalid_inputs(tmp_path, name, raw, error):
    path = tmp_path / name
    path.write_bytes(raw)
    with pytest.raises(error):
        parser.parse_document(path)


def test_paths(tmp_path):
    with pytest.raises(parser.MissingFileError):
        parser.parse_document(tmp_path / "missing.txt")
    with pytest.raises(parser.NotRegularFileError):
        parser.parse_document(tmp_path)


def test_file_limit(tmp_path):
    path = tmp_path / "size.txt"
    path.write_bytes(b"abcd")
    assert parser.parse_document(path, max_file_bytes=4).file_size == 4
    with pytest.raises(parser.ResourceLimitError):
        parser.parse_document(path, max_file_bytes=3)


def test_pdf_stream_limit(tmp_path, monkeypatch):
    path = tmp_path / "drawing.pdf"
    make_pdf(path, [b"0 0 m 20 20 l S"])
    monkeypatch.setattr(parser, "MAX_EXPANDED_BYTES", 5)
    with pytest.raises(parser.ResourceLimitError):
        parser.parse_document(path)


def test_docx_archive_limit(tmp_path, monkeypatch):
    path = tmp_path / "archive.docx"
    with ZipFile(path, "w") as archive:
        archive.writestr("word/document.xml", "0123456789")
    monkeypatch.setattr(parser, "MAX_EXPANDED_BYTES", 5)
    with pytest.raises(parser.ResourceLimitError):
        parser.parse_document(path)
