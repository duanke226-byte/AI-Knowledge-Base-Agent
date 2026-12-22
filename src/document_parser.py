"""Read local documents into ordered blocks without following external references."""

import codecs
import hashlib
import stat
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

from docx import Document
from docx.text.paragraph import Paragraph
from pypdf import PdfReader, apply_configuration
from pypdf.errors import DependencyError, LimitReachedError

from .models import DocumentBlock, ParsedDocument


MAX_FILE_BYTES = 16 * 1024**2
MAX_EXPANDED_BYTES = 64 * 1024**2
MAX_PDF_PAGES = 1000
MAX_ZIP_ENTRIES = 2048


class DocumentParseError(Exception):
    """Base exception for an input that cannot be parsed."""


class MissingFileError(DocumentParseError):
    pass


class NotRegularFileError(DocumentParseError):
    pass


class UnsupportedFormatError(DocumentParseError):
    pass


class EmptyDocumentError(DocumentParseError):
    pass


class InvalidDocumentError(DocumentParseError):
    pass


class TextDecodeError(DocumentParseError):
    pass


class UnsupportedPdfError(DocumentParseError):
    pass


class EncryptedPdfError(UnsupportedPdfError):
    pass


class ResourceLimitError(DocumentParseError):
    pass


def _add(doc: ParsedDocument, kind: str, text: str, page: int | None = None) -> None:
    if text.strip():
        doc.blocks.append(DocumentBlock(len(doc.blocks), kind, page, text))


def _decode(raw: bytes, doc: ParsedDocument) -> str:
    encodings = ("utf-8", "gb18030")
    if raw.startswith(codecs.BOM_UTF8):
        encodings = ("utf-8-sig",)
    for encoding in encodings:
        try:
            text = raw.decode(encoding)
        except UnicodeDecodeError:
            continue
        if "\x00" in text:
            raise TextDecodeError("文本包含 NUL 字符，可能为二进制或不支持的编码。")
        doc.encoding = encoding
        if encoding == "gb18030":
            doc.warnings.append("UTF-8 解码失败，已按 GB18030 解码。")
        return text
    raise TextDecodeError("无法使用支持的文本编码解码文件。")


def _parse_txt(raw: bytes, doc: ParsedDocument) -> None:
    _add(doc, "text", _decode(raw, doc))


def _parse_md(raw: bytes, doc: ParsedDocument) -> None:
    _add(doc, "markdown", _decode(raw, doc))


@apply_configuration(jbig2dec_binary=None, disable_legacy_handling=True)
def _parse_pdf(raw: bytes, doc: ParsedDocument) -> None:
    reader = PdfReader(BytesIO(raw), strict=True)
    if reader.is_encrypted:
        raise EncryptedPdfError("不支持解析加密 PDF。")
    if len(reader.pages) > MAX_PDF_PAGES:
        raise ResourceLimitError("PDF 超出物理页数限制。")
    expanded = 0
    for number, page in enumerate(reader.pages, 1):
        contents = page.get_contents()
        if contents is None:
            doc.warnings.append(f"第 {number} 页无页面内容流。")
            continue
        data = contents.get_data()
        expanded += len(data)
        if expanded > MAX_EXPANDED_BYTES:
            raise ResourceLimitError("PDF 页面内容流展开总量超限。")
        if not data.strip():
            doc.warnings.append(f"第 {number} 页的内容流为空。")
            continue
        text = page.extract_text()
        if not text.strip():
            doc.warnings.append(f"第 {number} 页有内容流，但未提取到正文。")
        _add(doc, "page", text, number)


def _parse_docx(raw: bytes, doc: ParsedDocument) -> None:
    with ZipFile(BytesIO(raw)) as archive:
        entries = archive.infolist()
        if len(entries) > MAX_ZIP_ENTRIES or sum(e.file_size for e in entries) > MAX_EXPANDED_BYTES:
            raise ResourceLimitError("DOCX 条目数或声明的展开总量超限。")
    for item in Document(BytesIO(raw)).iter_inner_content():
        if isinstance(item, Paragraph):
            _add(doc, "paragraph", item.text)
        else:
            rows = ["\t".join(cell.text for cell in row.cells) for row in item.rows]
            _add(doc, "table", "\n".join(rows))


_PARSERS = {"txt": _parse_txt, "md": _parse_md, "pdf": _parse_pdf, "docx": _parse_docx}


def parse_document(file_path: str | Path, *, max_file_bytes: int = MAX_FILE_BYTES) -> ParsedDocument:
    """Hash and parse the same read-only byte snapshot; limits are in bytes."""
    path = Path(file_path)
    if max_file_bytes < 1:
        raise ValueError("max_file_bytes 必须为正整数。")
    try:
        info = path.stat()
        if not stat.S_ISREG(info.st_mode):
            raise NotRegularFileError("路径不是普通文件。")
        kind = path.suffix.lower().lstrip(".")
        if kind not in _PARSERS:
            raise UnsupportedFormatError(f"不支持的扩展名：{path.suffix}")
        if info.st_size > max_file_bytes:
            raise ResourceLimitError("文件字节数超限。")
        with path.open("rb") as stream:
            raw = stream.read(max_file_bytes + 1)
    except FileNotFoundError as exc:
        raise MissingFileError(f"文件不存在：{path.name}") from exc
    except OSError as exc:
        raise InvalidDocumentError(f"读取文件失败：{path.name}") from exc
    if len(raw) > max_file_bytes:
        raise ResourceLimitError("文件字节数超限。")
    if not raw:
        raise EmptyDocumentError("文件为空。")
    doc = ParsedDocument(hashlib.sha256(raw).hexdigest(), path.name, kind, len(raw))
    try:
        _PARSERS[kind](raw, doc)
    except DocumentParseError:
        raise
    except LimitReachedError as exc:
        raise ResourceLimitError("PDF 超出解析库的资源限制。") from exc
    except DependencyError as exc:
        raise UnsupportedPdfError("PDF 使用了需要额外依赖的加密或编码方式。") from exc
    except NotImplementedError as exc:
        if kind == "pdf":
            raise UnsupportedPdfError("PDF 使用了不支持的特性。") from exc
        raise InvalidDocumentError("文档使用了不支持的特性。") from exc
    except Exception as exc:
        # Normalize format-library exceptions at the public API boundary.
        raise InvalidDocumentError(f"{kind.upper()} 损坏或解析失败（{type(exc).__name__}）。") from exc
    if not doc.blocks:
        detail = " ".join(doc.warnings)
        raise EmptyDocumentError(f"文档没有可提取的有效文本。{detail}")
    return doc
