import gc
import json
import weakref
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
from threading import Barrier, Event
from unittest.mock import Mock

import pytest
from streamlit.testing.v1 import AppTest

import web_app
from src.config import load_config, use_runtime_config
from src.lifecycle import Lifecycle, active_pairs
from src.rag import answer_question
from src.resources import ResourceManager
from src.retrieval_pipeline import RetrievalMode, RetrievalOptions, RetrievalPipeline
from src.sparse_retriever import SparseIndex
from src.vector_store import QdrantVectorStore
from test_retrieval_pipeline import CaptureLLM


@pytest.mark.parametrize("kind", ["embedding", "reranker"])
def test_concurrent_first_get_reuses_the_same_instance(kind):
    settings = load_config("test")
    manager = ResourceManager()
    start = Barrier(4, timeout=5)

    def get():
        start.wait()
        return getattr(manager, kind)(getattr(settings, kind))

    with ThreadPoolExecutor(max_workers=4) as executor:
        futures = [executor.submit(get) for _ in range(4)]
        results = [future.result(timeout=5) for future in futures]
    assert all(item is results[0] for item in results)
    diagnostic, = manager.diagnostics()
    assert diagnostic.reuse_count == 3 and diagnostic.state.status == "unloaded"


@pytest.mark.parametrize("kind", ["embedding", "reranker"])
def test_lazy_concurrent_load_retry_and_diagnostics(tmp_path, monkeypatch, kind):
    secret = "local-secret-never-in-diagnostics"
    monkeypatch.setenv("DEEPSEEK_API_KEY", secret)
    config = load_config("test", embedding_cache_path=tmp_path / secret, reranker_cache_path=tmp_path / secret)
    model_config = getattr(config, kind)
    manager = ResourceManager()
    get = getattr(manager, kind)
    model = get(model_config)
    load_name = "_load" if kind == "embedding" else "load"
    assert get(model_config) is model
    initial, = manager.diagnostics()
    assert initial.resource_type == kind
    assert initial.reuse_count == 1 and initial.state.status == "unloaded"
    assert initial.state.load_seconds is None and initial.state.last_used_at is not None

    entered, finish, second_started = Event(), Event(), Event()

    def initialize():
        entered.set()
        assert finish.wait(5)
        model._model = object()

    init = Mock(side_effect=[RuntimeError(secret)])
    monkeypatch.setattr(model, "_initialize_model", init)
    with pytest.raises(RuntimeError):
        getattr(model, load_name)()
    failed, = manager.diagnostics()
    assert failed.state.status == "failed" and failed.state.load_failures == 1
    init.side_effect = initialize

    def second():
        acquired = get(model_config)
        second_started.set()
        getattr(acquired, load_name)()
        return acquired

    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(getattr(model, load_name))
        try:
            assert entered.wait(5)
            waiting = pool.submit(second)
            assert second_started.wait(5)
            assert not waiting.done()
            loading, = manager.diagnostics()
            assert loading.state.status == "loading"
        finally:
            finish.set()
        first.result(timeout=5)
        assert waiting.result(timeout=5) is model

    ready, = manager.diagnostics()
    assert ready.state.status == "ready" and ready.state.load_count == 1
    assert ready.state.load_failures == 1 and ready.state.load_seconds >= 0
    assert ready.reuse_count == 2 and ready.state.last_used_at >= initial.state.last_used_at
    assert init.call_count == 2
    assert secret not in json.dumps(asdict(ready), default=str)
    assert str(tmp_path) not in repr(ready)


def test_config_keys_and_release_preserve_existing_references(tmp_path):
    cfg = load_config("test", embedding_cache_path=tmp_path, reranker_cache_path=tmp_path)
    manager = ResourceManager()
    embedding = manager.embedding(cfg.embedding)
    assert manager.embedding(replace(cfg.embedding, model_cache_dir=str(tmp_path))) is embedding
    variant = replace(cfg.embedding, batch_size=1)
    assert manager.embedding(variant) is not embedding
    reranker = manager.reranker(cfg.reranker)
    assert manager.reranker(replace(cfg.reranker, cache_dir=tmp_path / ".")) is reranker
    assert manager.reranker(replace(cfg.reranker, cache_dir=tmp_path / "variant")) is not reranker
    assert manager.release_embedding(cfg.embedding)
    assert not manager.release_embedding(cfg.embedding)
    assert embedding.loading.snapshot().status == "unloaded"
    assert manager.embedding(cfg.embedding) is not embedding
    assert manager.release_reranker(cfg.reranker)
    assert not manager.release_reranker(cfg.reranker)
    assert manager.release_all() == 3
    assert manager.diagnostics() == ()


def test_streamlit_reruns_reuse_manager_and_distinguish_configurations():
    web_app._resources.clear()
    page = AppTest.from_string("""
import streamlit as st
from src.config import load_config
from web_app import _resources

variant = st.checkbox("Different inference config")
cfg = load_config("test", embedding_batch_size=1 if variant else 16)
manager = _resources()
st.session_state["embedding"] = manager.embedding(cfg.embedding)
st.session_state["reranker"] = manager.reranker(cfg.reranker)
""")
    try:
        page.run()
        original, reranker = page.session_state["embedding"], page.session_state["reranker"]
        page.run()
        assert not page.exception and page.session_state["embedding"] is original
        page.checkbox[0].check().run()
        assert page.session_state["embedding"] is not original
        assert page.session_state["reranker"] is reranker
        page.checkbox[0].uncheck().run()
        assert page.session_state["embedding"] is original
        assert original.loading.snapshot().status == reranker.loading.snapshot().status == "unloaded"
    finally:
        web_app._resources.clear()


@pytest.mark.real_model
def test_real_managed_models_and_local_indexes(tmp_path, monkeypatch):
    cfg = load_config("test", dense_path=tmp_path / "dense", sparse_path=tmp_path / "sparse.sqlite3",
                      observability_path=tmp_path / "trace.sqlite3")
    manager = ResourceManager()
    embedding, reranker = manager.embedding(cfg.embedding), manager.reranker(cfg.reranker)
    assert manager.embedding(cfg.embedding) is embedding
    assert manager.reranker(cfg.reranker) is reranker
    assert all(item.state.status == "unloaded" for item in manager.diagnostics())
    with use_runtime_config(cfg), QdrantVectorStore(cfg.vector_store) as store:
        sparse = SparseIndex(cfg.sparse_path)
        service = Lifecycle(store, sparse, embedding)
        kb = service.create_kb("Resource acceptance")
        first = service.upload(kb, "leave.md", b"Annual leave is 10 days.")
        second = service.upload(kb, "leave.md", b"Annual leave is 12 days.", document_id=first["document_id"])
        assert second["status"] == "active"
        for mode in RetrievalMode:
            pipeline = RetrievalPipeline(embedding, store, RetrievalOptions(mode), sparse_path=sparse.path,
                                         scorer=reranker, instance_pairs=active_pairs(service.path, kb))
            response = answer_question("annual leave", kb, embedding, store, CaptureLLM("12 days [S1]"),
                                       retrieval_strategy=pipeline)
            assert response.status == "answered"
            assert [hit.chunk.text for hit in response.retrieved_results] == ["Annual leave is 12 days."]
            assert response.citations[0].chunk_id == response.retrieved_results[0].chunk.chunk_id
        del pipeline
        service.delete_document(first["document_id"])
        assert store.count(kb) == 0 and not sparse.retrieve("annual leave", kb)
        del service
    monkeypatch.setenv("RAG_OBSERVABILITY_DB", str(cfg.observability.path))
    dashboard = AppTest.from_string("from operations_dashboard import main\nmain()", default_timeout=15).run()
    dashboard.selectbox[0].set_value("rag").run()
    assert not dashboard.exception and any(metric.label == "总数" and metric.value == "4" for metric in dashboard.metric)
    primary = manager.diagnostics()
    assert all(item.state.load_count == 1 and item.state.load_failures == 0 for item in primary)
    print("Model load seconds:", [(item.resource_type, item.state.load_seconds) for item in primary])

    embedding_space = embedding.info.embedding_space_id
    released = [weakref.ref(item) for item in (embedding, reranker, embedding._model, reranker._model)]
    assert manager.release_embedding(cfg.embedding) and manager.release_reranker(cfg.reranker)
    del embedding, reranker
    gc.collect()
    assert all(ref() is None for ref in released)

    # Different inference settings own independent models and preserve the same embedding space.
    embedding = manager.embedding(replace(cfg.embedding, batch_size=1))
    reranker = manager.reranker(replace(cfg.reranker, batch_size=1))
    assert embedding.info.embedding_space_id == embedding_space
    assert len(reranker.score_batch("annual leave", ["Annual leave is 12 days."])) == 1
    assert all(item.state.load_count == 1 for item in manager.diagnostics())
    assert manager.release_all() == 2 and not manager.diagnostics()
