"""Ordered, serializable output of document parsing."""

from dataclasses import dataclass, field


@dataclass
class DocumentBlock:
    block_index: int
    block_type: str
    page_number: int | None
    text: str


@dataclass
class ParsedDocument:
    document_id: str
    source_name: str
    file_type: str
    file_size: int
    blocks: list[DocumentBlock] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    encoding: str | None = None


@dataclass
class TextChunk:
    chunk_id: str
    document_id: str
    source_name: str
    file_type: str
    chunk_index: int
    block_index: int
    block_type: str
    page_number: int | None
    start_offset: int
    end_offset: int
    text: str
    char_count: int


@dataclass(frozen=True)
class EmbeddingInfo:
    provider: str
    model_name: str
    model_revision: str
    embedding_space_id: str
    dimensions: int
    normalized: bool
    precision: str
    token_count: int


@dataclass
class EmbeddedChunk:
    chunk: TextChunk
    vector: list[float]
    embedding_info: EmbeddingInfo


@dataclass(frozen=True)
class DocumentInstance:
    document_instance_id: str
    knowledge_base_id: str
    document_id: str
    source_name: str
    file_type: str
    embedding_space_id: str
    chunking_fingerprint: str


@dataclass
class SearchResult:
    point_id: str
    document_instance_id: str
    knowledge_base_id: str
    chunk: TextChunk
    embedding_info: EmbeddingInfo
    score: float


@dataclass
class IngestionResult:
    document_instance_id: str
    knowledge_base_id: str
    document_id: str
    collection_name: str
    chunk_count: int
    written_count: int
    status: str
    warnings: list[str]
