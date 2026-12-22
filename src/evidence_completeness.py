"""Bounded continuation lookup for managed Dense evidence."""

from collections import defaultdict
import re
from typing import Literal

from .sparse_retriever import SparseIndex, tokenize
from .vector_store import DataIntegrityError


AdjacentPolicy = Literal["off", "all", "on_demand"]
_COMPUTATION = re.compile(
    r"\b(?:less than|less|minus|difference|change|decrease|increase|ratio|sum|calculate|between)\b"
    r"|减去|相差|差额|合计|变动|增长|减少|比率|差し引|増減|比率", re.I)
_CONSTRAINT = re.compile(
    r"\b(?:date|notice period|exception|condition|requirement|deadline|eligible|threshold)\b"
    r"|期限|条件|例外|适用|適用|要件|満了", re.I)
_TABLE_ROW = re.compile(r"(?:\d[\d,.]*\s+){1,}\$?\s*\d[\d,.]*(?!\w)")
_TABLE_HEADER = re.compile(r"\b(?:in millions|in thousands|balance sheets|fiscal year)\b|单位[：:]|単位[：:]", re.I)
_CONTINUATION = re.compile(r"\b(?:unless|provided that|subject to|except|at least|not later than)\b|但书|除非|除外|ただし", re.I)


def adjacent_anchors(question, ranked, policy: AdjacentPolicy):
    if policy == "off":
        return []
    if policy == "all":
        return ranked[:5]
    if policy != "on_demand":
        raise ValueError("相邻证据策略无效。")
    # A table signal must accompany a computation request; ordinary numerical
    # mentions or a topical match alone do not trigger continuation lookup.
    quantitative = bool(_COMPUTATION.search(question))
    constrained = bool(_CONSTRAINT.search(question))
    if not quantitative and not constrained:
        return []
    question_terms = set(tokenize(question))
    scored = []
    for ordinal, hit in enumerate(ranked[:5]):
        text = hit.chunk.text
        overlap = len(question_terms & set(tokenize(text)))
        table = quantitative and bool(_TABLE_HEADER.search(text) and _TABLE_ROW.search(text))
        # An open boundary near the end of a qualifying clause is a structural
        # reason to inspect its continuation, not a relevance or safety judgment.
        clause = constrained and bool(_CONTINUATION.search(text[-240:])) and not text.rstrip().endswith((".", "。", "！", "？"))
        if overlap >= 2 and (table or clause):
            scored.append((not table, -overlap, ordinal, hit))
    return [item[-1] for item in sorted(scored)[:2]]


def adjacent_evidence(store, kb, info, ranked, active_pairs, sparse_path, *, anchors=None):
    active = {pair.dense_instance_id: pair.sparse_instance_id for pair in active_pairs or ()}
    seen = {(hit.document_instance_id, hit.chunk.chunk_index) for hit in ranked}
    requested = defaultdict(set)
    anchor_chunks = defaultdict(dict)
    # Match source order within each ranked anchor, with a bounded number of lookups.
    order = {}
    if anchors is not None:
        selected = {(hit.document_instance_id, hit.chunk.chunk_index) for hit in anchors}
    for hit in ranked[:5]:
        instance, index = hit.document_instance_id, hit.chunk.chunk_index
        if hit.knowledge_base_id != kb:
            raise DataIntegrityError("相邻证据锚点超出知识库范围。")
        if instance not in active or (anchors is not None and (instance, index) not in selected):
            continue
        anchor_chunks[instance][index] = hit.chunk
        for neighbor in (index + 1, index - 1):
            key = instance, neighbor
            if neighbor >= 0 and key not in seen:
                requested[instance].add(neighbor)
                order.setdefault(key, len(order))
    if not requested:
        return []
    sparse = SparseIndex(sparse_path, read_only=True)
    hits = []
    for instance, indices in requested.items():
        expected = sparse.chunks_at(kb, active[instance], indices | anchor_chunks[instance].keys())
        neighbors = store.adjacent_chunks(kb, info, instance, indices)
        actual = {hit.chunk.chunk_index: hit.chunk for hit in neighbors}
        if {**anchor_chunks[instance], **actual} != expected:
            raise DataIntegrityError("相邻证据的切片身份或顺序与双索引不一致。")
        hits.extend(neighbors)
    return sorted(hits, key=lambda hit: order[hit.document_instance_id, hit.chunk.chunk_index])
