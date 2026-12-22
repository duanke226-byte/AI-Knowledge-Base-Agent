"""Construct a bounded context and retain exact mappings to retrieved sources."""

import json
from collections.abc import Callable
from dataclasses import dataclass

from .hybrid_retriever import HybridSearchResult
from .models import SearchResult
from .retrieval_pipeline import EvidenceResult


class ContextError(ValueError):
    pass


@dataclass(frozen=True)
class ContextTokenBudget:
    max_tokens: int
    count_tokens: Callable[[str], int]

    def __post_init__(self) -> None:
        if type(self.max_tokens) is not int or self.max_tokens < 1:
            raise ContextError("Context Token 预算必须为正整数。")

    def count(self, entries: list[dict]) -> int:
        count = self.count_tokens(json.dumps(entries, ensure_ascii=False))
        if type(count) is not int or count < 0:
            raise ContextError("Context Token 计数无效。")
        return count


@dataclass(frozen=True)
class ContextSource:
    source_id: str
    result: EvidenceResult


@dataclass(frozen=True)
class RAGContext:
    text: str
    sources: list[ContextSource]


def build_context(results: list[EvidenceResult], *, max_chars: int = 12000,
                  token_budget: ContextTokenBudget | None = None, skip_oversize: bool = False) -> RAGContext:
    if type(max_chars) is not int or max_chars <= 0:
        raise ContextError("Context 字符预算必须为正整数。")
    sources = []
    entries = []
    for result in results:
        if not isinstance(result, (SearchResult, HybridSearchResult)):
            raise ContextError("检索结果类型无效。")
        chunk = result.chunk
        if not chunk.source_name or "/" in chunk.source_name or "\\" in chunk.source_name:
            raise ContextError("来源名称必须为文件名。")
        source_id = f"S{len(sources) + 1}"
        entry = {"source_id": source_id, "source_name": chunk.source_name,
                 "page_number": chunk.page_number, "text": chunk.text}
        candidate = entries + [entry]
        rendered = json.dumps(candidate, ensure_ascii=False, separators=(",", ":"))
        if len(rendered) > max_chars or (token_budget is not None and token_budget.count(candidate) > token_budget.max_tokens):
            if skip_oversize:
                continue
            break
        entries.append(entry)
        sources.append(ContextSource(source_id, result))
    return RAGContext(json.dumps(entries, ensure_ascii=False, separators=(",", ":")), sources)
