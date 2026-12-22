import json
import subprocess
import sys
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from src import embedding as e
from src.models import EmbeddingInfo, TextChunk


class FakeProvider:
    info = EmbeddingInfo("fake", "fake", "test", "space", 2, True, "float32", 0)
    max_tokens = 6

    def __init__(self):
        self.calls = []

    def count_tokens(self, text, *, input_type):
        assert input_type == "document"
        return len(text) + 2

    def embed_documents(self, texts):
        self.calls.append(texts)
        return [[1., 0.] if text == "abc" else [0., 1.] for text in texts]


def chunk(text="abc", index=0):
    return TextChunk(f"id-{index}", "doc", "demo.pdf", "pdf", index, 0, "page", 2,
                     0, len(text), text, len(text))


def test_service_batches_and_serializes():
    chunks = [chunk(text, index) for index, text in enumerate(["abc", "xy", "abcd"])]
    before = [asdict(item) for item in chunks]
    fake = FakeProvider()
    result = e.embed_chunks(chunks, fake, config=e.EmbeddingConfig(batch_size=2))
    assert fake.calls == [["abc", "xy"], ["abcd"]]
    assert [item.vector for item in result] == [[1., 0.], [0., 1.], [0., 1.]]
    assert [item.embedding_info.token_count for item in result] == [5, 4, 6]
    assert [json.loads(json.dumps(asdict(item)))["chunk"] for item in result] == before
    assert [asdict(item) for item in chunks] == before
    assert e.embed_chunks([], None) == []
    assert e.embed_chunks(chunks[:1], fake)[0].chunk == chunks[0]


@pytest.mark.parametrize("text", ["", " \t", "abcde"])
def test_preflight_fails_before_any_inference(text):
    fake = FakeProvider()
    with pytest.raises(e.EmbeddingError, match="id-1.*demo.pdf"):
        e.embed_chunks([chunk(), chunk(text, 1)], fake)
    assert fake.calls == []


@pytest.mark.parametrize(("vectors", "message"), [
    ([], "数量"), ([[1.]], "维度"), ([[float("nan"), 1.]], "有限"),
    ([[float("inf"), 1.]], "有限"), ([[0., 0.]], "范数"), ([[1., 1.]], "范数"),
])
def test_bad_vectors(vectors, message):
    fake = FakeProvider()
    fake.embed_documents = lambda texts: vectors
    with pytest.raises(e.VectorError, match=message):
        e.embed_chunks([chunk()], fake)


@pytest.mark.parametrize("options", [
    {"device": "cuda"}, {"batch_size": 0}, {"batch_size": 4, "max_batch_items": 3},
    {"normalize": False}, {"model_revision": "main"}, {"max_vector_values": 0},
])
def test_bad_config(options):
    with pytest.raises(e.EmbeddingError):
        e.EmbeddingConfig(**options)


def test_budgets():
    for options in ({"max_total_chunks": 1}, {"max_vector_values": 3}):
        with pytest.raises(e.EmbeddingBudgetError):
            e.embed_chunks([chunk(), chunk()], FakeProvider(), config=e.EmbeddingConfig(**options))


def test_space_id():
    config = e.EmbeddingConfig()
    base = e._space_id(config, 384)
    assert base == e._space_id(replace(config, batch_size=1, model_cache_dir=Path("another")), 384)
    assert base != e._space_id(replace(config, model_revision="a" * 40), 384)
    assert base != e._space_id(config, 768)


def test_provider_prefix_and_lengths(monkeypatch):
    provider = e.SentenceTransformerProvider()
    seen = []

    def tokenize(text, *, add_special_tokens, truncation, verbose):
        assert not truncation and not verbose and add_special_tokens
        seen.append(text)
        return {"input_ids": [0] * (len(text.split()) + 2)}

    provider._model = SimpleNamespace(tokenizer=tokenize)
    provider._info = FakeProvider.info
    provider._max_tokens = 5
    monkeypatch.setattr(provider, "_infer", lambda batch: [[1., 0.] for _ in batch])
    assert provider.embed_query("hello") == [1., 0.]
    assert provider.embed_documents(["plain", "passage: already"]) == [[1., 0.], [1., 0.]]
    assert seen == ["query: hello", "passage: plain", "passage: passage: already"]
    with pytest.raises(e.TokenLimitError, match="6 Token"):
        provider.embed_query("too very long")
    with pytest.raises(e.EmbeddingError):
        provider.embed_query(" ")
    def fail(_):
        raise RuntimeError("test error")
    monkeypatch.setattr(provider, "_infer", fail)
    with pytest.raises(e.InferenceError, match="test error"):
        provider.embed_query("hello")


def test_offline_missing_cache(tmp_path):
    provider = e.SentenceTransformerProvider(e.EmbeddingConfig(model_cache_dir=tmp_path))
    with pytest.raises(e.ModelCacheError):
        provider.embed_query("hello")


def test_load_failure(monkeypatch):
    def fail(config):
        raise OSError("broken cache")
    monkeypatch.setattr(e, "_snapshot", fail)
    with pytest.raises(e.ModelLoadError, match="broken cache"):
        _ = e.SentenceTransformerProvider().info


def test_cli_conflict_and_missing_cache(tmp_path):
    command = [sys.executable, str(Path(__file__).resolve().parents[1] / "app.py")]
    for args, error in [
        (["--parse", "a", "--embed", "b"], b"--embed"),
        (["--embed-query", "hello", "--model-cache-dir", str(tmp_path)], b"ModelCacheError"),
    ]:
        result = subprocess.run(command + args, capture_output=True)
        assert result.returncode and not result.stdout and error in result.stderr


def test_raw_prefixes_remain_part_of_model_input():
    assert e._model_input("passage: example", "document") == "passage: passage: example"
    assert e._model_input("query: example", "query") == "query: query: example"
    assert e._space_id(e.EmbeddingConfig(), 384) != "3c2b5f1b786864d6a5cbf1209dbe0054f50b8cd5098a2f5ea4906c2878ce2d6f"
