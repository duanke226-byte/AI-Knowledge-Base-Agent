"""Deterministic, block-local slicing of parsed text."""

import hashlib
import json
import re
from dataclasses import dataclass

from .models import DocumentBlock, ParsedDocument, TextChunk


class ChunkError(ValueError):
    """Invalid configuration, source metadata or output budget."""


@dataclass(frozen=True)
class ChunkConfig:
    chunk_size: int = 500
    chunk_overlap: int = 80
    strategy: str = "boundary"
    max_chunks: int = 50_000
    max_output_chars: int = 32_000_000

    def __post_init__(self) -> None:
        for name in ("chunk_size", "chunk_overlap", "max_chunks", "max_output_chars"):
            if type(getattr(self, name)) is not int:
                raise ChunkError(f"{name} 必须为整数。")
        if not 0 <= self.chunk_overlap < self.chunk_size:
            raise ChunkError("必须满足 0 <= chunk_overlap < chunk_size。")
        if self.strategy not in ("fixed", "boundary"):
            raise ChunkError("strategy 必须为 fixed 或 boundary。")
        if min(self.max_chunks, self.max_output_chars) < 1:
            raise ChunkError("输出数量和字符预算必须为正整数。")


# Prefer the rightmost eligible match of the highest-priority class.
_BREAK = r"(?:\r\n|\r(?!\n)|(?<!\r)\n)"
_BOUNDARIES = tuple(re.compile(pattern) for pattern in (
    _BREAK + _BREAK + "+", _BREAK, r"[。！？.!?]", r"[^\S\r\n]",
))


def _window_end(text: str, start: int, config: ChunkConfig) -> int:
    limit = min(start + config.chunk_size, len(text))
    if limit == len(text) or config.strategy == "fixed":
        return limit
    minimum = start + max((config.chunk_size + 1) // 2, config.chunk_overlap + 1)
    # A paragraph separator can be four characters (CRLF twice).
    for pattern in _BOUNDARIES:
        best = None
        for match in pattern.finditer(text, max(start, minimum - 4), limit):
            end = match.end()
            if end >= minimum and text[end - 1:end + 1] != "\r\n":
                best = end
        if best is not None:
            return best
    return limit


def _validate_document(document: ParsedDocument) -> None:
    if not isinstance(document, ParsedDocument):
        raise ChunkError("输入必须为 ParsedDocument。")
    if not all(isinstance(value, str) and value.strip() for value in
               (document.document_id, document.source_name, document.file_type)):
        raise ChunkError("缺少有效的来源信息。")
    kinds = {"txt": ("text",), "md": ("markdown",), "pdf": ("page",),
             "docx": ("paragraph", "table")}
    if document.file_type not in kinds or re.fullmatch(r"[0-9a-f]{64}", document.document_id) is None:
        raise ChunkError("file_type 或 SHA-256 内容标识无效。")
    if "/" in document.source_name or "\\" in document.source_name:
        raise ChunkError("source_name 必须为文件名。")
    if not isinstance(document.blocks, list):
        raise ChunkError("blocks 必须为列表。")
    previous_page = 0
    for index, block in enumerate(document.blocks):
        if not isinstance(block, DocumentBlock) or type(block.block_index) is not int or block.block_index != index:
            raise ChunkError("block_index 必须按原始顺序从 0 连续递增。")
        if not isinstance(block.text, str) or block.block_type not in kinds[document.file_type]:
            raise ChunkError(f"块 {index} 的类型或正文无效。")
        if document.file_type == "pdf":
            if type(block.page_number) is not int or block.page_number <= previous_page:
                raise ChunkError(f"块 {index} 的 PDF 物理页无效。")
            previous_page = block.page_number
        elif block.page_number is not None:
            raise ChunkError(f"块 {index} 带有非 PDF 页码。")


def _chunk_id(document: ParsedDocument, block: DocumentBlock, start: int, end: int,
              text: str, config: ChunkConfig) -> str:
    fields = ["chunk-v1", document.document_id, document.file_type, block.block_index,
              block.block_type, block.page_number, start, end, config.strategy,
              config.chunk_size, config.chunk_overlap, text]
    encoded = json.dumps(fields, ensure_ascii=True, separators=(",", ":")).encode("ascii")
    return hashlib.sha256(encoded).hexdigest()


def chunk_document(document: ParsedDocument, config: ChunkConfig | None = None) -> list[TextChunk]:
    """Return exact slices of every nonblank block, in source order."""
    if config is None:
        config = ChunkConfig()
    if not isinstance(config, ChunkConfig):
        raise ChunkError("config 必须为 ChunkConfig。")
    _validate_document(document)
    chunks = []
    total = 0
    for block in document.blocks:
        if not block.text or block.text.isspace():
            continue
        start = 0
        while start < len(block.text):
            if len(chunks) >= config.max_chunks:
                raise ChunkError("超过 max_chunks。")
            end = _window_end(block.text, start, config)
            size = end - start
            total += size
            if total > config.max_output_chars:
                raise ChunkError("超过 max_output_chars。")
            text = block.text[start:end]
            chunks.append(TextChunk(
                chunk_id=_chunk_id(document, block, start, end, text, config),
                document_id=document.document_id, source_name=document.source_name,
                file_type=document.file_type, chunk_index=len(chunks),
                block_index=block.block_index, block_type=block.block_type,
                page_number=block.page_number, start_offset=start, end_offset=end,
                text=text, char_count=size,
            ))
            if end == len(block.text):
                break
            start = end - config.chunk_overlap
    return chunks
