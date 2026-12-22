import json
from dataclasses import asdict

import pytest

from src.context_builder import ContextError, build_context
from src.models import EmbeddingInfo, SearchResult, TextChunk


def result(text, name="doc.txt", page=None):
    chunk = TextChunk("c", "d", name, "pdf" if page else "txt", 0, 0,
                      "page" if page else "text", page, 0, len(text), text, len(text))
    info = EmbeddingInfo("p", "m", "r", "space", 2, True, "float32", 3)
    return SearchResult("point", "instance", "kb", chunk, info, 0.9)


def test_context_order_mapping_and_budget():
    hits = [result("第一项"), result("第二项", "handbook.pdf", 2)]
    before = [asdict(x) for x in hits]
    context = build_context(hits)
    entries = json.loads(context.text)
    assert [e["source_id"] for e in entries] == ["S1", "S2"]
    assert entries[1]["page_number"] == 2
    assert context.sources[1].result.chunk.source_name == "handbook.pdf"
    assert "vector" not in context.text and [asdict(x) for x in hits] == before
    small = len(build_context(hits[:1]).text)
    assert [s.source_id for s in build_context(hits, max_chars=small).sources] == ["S1"]
    assert not build_context(hits, max_chars=small - 1).sources
    with pytest.raises(ContextError):
        build_context(hits, max_chars=0)
