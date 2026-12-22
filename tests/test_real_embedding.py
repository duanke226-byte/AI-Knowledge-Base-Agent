import math
from dataclasses import asdict, replace

import pytest

from src.chunker import chunk_document
from src.document_parser import parse_document
from src.embedding import SentenceTransformerProvider, TokenLimitError, embed_chunks
from src.embedding_demo import run_demo


pytestmark = pytest.mark.real_model


def test_real_document_and_multilingual_query(tmp_path):
    path = tmp_path / "trilingual.md"
    path.write_text("# 中文\n日本語\nEnglish and 🙂", encoding="utf-8")
    parsed = parse_document(path)
    chunks = chunk_document(parsed)
    provider = SentenceTransformerProvider()
    embedded = embed_chunks(chunks, provider)
    skip_reload = provider._model
    report = run_demo(provider)
    assert provider._model is skip_reload
    assert report["model"]["dimensions"] == len(embedded[0].vector) == 384
    assert math.hypot(*embedded[0].vector) == pytest.approx(1, abs=1e-5)
    assert asdict(embedded[0].chunk) == asdict(chunks[0])
    assert embedded[0].embedding_info.token_count == provider.count_tokens(chunks[0].text, input_type="document")
    assert {row["label"] for row in report["passages"]} == set("BCDE")
    assert all(-1 <= row["cosine"] <= 1 for row in report["passages"])
    assert provider.max_tokens == 512
    overhead = provider.count_tokens("word", input_type="query") - 1
    exact = " ".join(["word"] * (512 - overhead))
    assert provider.count_tokens(exact, input_type="query") == 512
    assert len(provider.embed_query(exact)) == 384
    with pytest.raises(TokenLimitError, match="512"):
        provider.embed_query("word " * 550)
    with pytest.raises(TokenLimitError, match=chunks[0].chunk_id):
        embed_chunks([replace(chunks[0], text="word " * 550)], provider)
