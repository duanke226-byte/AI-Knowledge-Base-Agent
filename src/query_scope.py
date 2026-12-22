"""Deterministic document scope resolution for fixed retrieval."""

import re
import unicodedata
from dataclasses import dataclass

from .lifecycle import ActiveDocument

_REFERENCE = re.compile(
    r"\b(?:this|that|the\s+(?:attached|selected|uploaded))\s+"
    r"(?:contract|agreement|document|file|report)\b"
    r"|(?:本|这份|该|上述)(?:合同|协议|文件|报告)|(?:この|その|当該)(?:契約書?|文書|資料|報告書)",
    re.IGNORECASE,
)
_EXPLICIT_ID = re.compile(r"(?<!\w)doc:([\w-]{1,200})(?![\w-])", re.IGNORECASE)
_QUOTED = re.compile(r'["「“]([^"」”\r\n]{1,200})["」”]')
_FILE_EXTENSIONS = (".pdf", ".md", ".txt", ".docx")
CLARIFICATION_REQUIRED = "clarification_required"
CLARIFICATION_NOTICE = "请指定要查询的文档名称或 ID，并明确需要一起比较的文档。"


@dataclass(frozen=True)
class DocumentBinding:
    """A selection previously confirmed by the user and maintained by the caller."""

    knowledge_base_id: str
    document_versions: tuple[tuple[str, str], ...]


@dataclass(frozen=True)
class DocumentScope:
    """Explicit selectors intersect the active documents in the request KB."""

    document_ids: tuple[str, ...] = ()
    document_names: tuple[str, ...] = ()
    binding: DocumentBinding | None = None


@dataclass(frozen=True)
class ScopeResolution:
    reason: str
    documents: tuple[ActiveDocument, ...] | None = None
    needs_clarification: bool = False


def _name(value: str) -> str:
    return unicodedata.normalize("NFKC", value.strip()).casefold()


def resolve_document_scope(question: str, kb: str, scope: DocumentScope,
                           inventory: list[ActiveDocument] | None) -> ScopeResolution:
    docs = {doc.document_id: doc for doc in inventory or ()}
    ids = (*scope.document_ids, *_EXPLICIT_ID.findall(question))
    names = (*scope.document_names, *(n for n in _QUOTED.findall(question)
                                      if _name(n).endswith(_FILE_EXTENSIONS)))
    if len(ids) + len(names) > 20:
        return ScopeResolution("selector_limit", needs_clarification=True)
    if ids or names:
        selected = {}
        for value in ids:
            if value not in docs:
                return ScopeResolution("document_unavailable", needs_clarification=True)
            selected[value] = docs[value]
        for value in names:
            found = [doc for doc in docs.values() if _name(value) in (_name(doc.display_name), _name(doc.source_name))]
            if len(found) != 1:
                return ScopeResolution("ambiguous_name" if found else "document_unavailable", needs_clarification=True)
            selected[found[0].document_id] = found[0]
        return ScopeResolution("explicit_selection", tuple(selected.values()))
    binding = scope.binding
    if binding is not None:
        if binding.knowledge_base_id != kb or not 1 <= len(binding.document_versions) <= 20:
            return ScopeResolution("stale_or_unavailable_binding", needs_clarification=True)
        selected = {}
        for doc_id, version in binding.document_versions:
            doc = docs.get(doc_id)
            if doc is None or doc.version_id != version:
                return ScopeResolution("stale_or_unavailable_binding", needs_clarification=True)
            selected[doc_id] = doc
        return ScopeResolution("confirmed_binding", tuple(selected.values()))
    if _REFERENCE.search(question):
        if len(docs) == 1:
            return ScopeResolution("single_active_document", tuple(docs.values()))
        return ScopeResolution("document_reference_unresolved", needs_clarification=True)
    return ScopeResolution("whole_knowledge_base")
