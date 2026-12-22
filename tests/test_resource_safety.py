import sqlite3
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from unittest.mock import Mock

import pytest

from src import sparse_retriever, vector_store
from src.embedding import SentenceTransformerProvider
from src.reranker import LocalCrossEncoder


@pytest.mark.parametrize("registry_close_fails", [False, True])
def test_vector_store_releases_resources_on_registry_initialization_error(
        tmp_path, monkeypatch, registry_close_fails):
    client, registry = Mock(), Mock()
    failure = sqlite3.OperationalError("cannot initialize registry")
    registry.execute.side_effect = failure
    if registry_close_fails:
        registry.close.side_effect = sqlite3.OperationalError("registry close failed")
    monkeypatch.setattr(vector_store, "QdrantClient", Mock(return_value=client))
    monkeypatch.setattr(vector_store.sqlite3, "connect", Mock(return_value=registry))

    with pytest.raises(vector_store.VectorStoreError, match="注册表初始化失败") as caught:
        vector_store.QdrantVectorStore(vector_store.VectorStoreConfig(tmp_path))

    root_cause = caught.value.__cause__
    if registry_close_fails:
        root_cause = root_cause.__context__
    assert root_cause is failure
    registry.close.assert_called_once_with()
    client.close.assert_called_once_with()


@pytest.mark.parametrize("failed_resource", ["registry", "client"])
def test_vector_store_close_attempts_both_resources(tmp_path, monkeypatch, failed_resource):
    client, registry = Mock(), Mock()
    monkeypatch.setattr(vector_store, "QdrantClient", Mock(return_value=client))
    monkeypatch.setattr(vector_store.sqlite3, "connect", Mock(return_value=registry))
    store = vector_store.QdrantVectorStore(vector_store.VectorStoreConfig(tmp_path))
    failure = OSError("close failed")
    getattr(store, failed_resource).close.side_effect = failure

    with pytest.raises(OSError) as caught:
        store.close()
    assert caught.value is failure
    registry.close.assert_called_once_with()
    client.close.assert_called_once_with()


@pytest.mark.parametrize("read_only", [False, True])
def test_sparse_connection_closes_on_pragma_error(tmp_path, monkeypatch, read_only):
    connection = Mock()
    failure = sqlite3.OperationalError("cannot configure foreign keys")
    connection.execute.side_effect = failure
    monkeypatch.setattr(sparse_retriever.sqlite3, "connect", Mock(return_value=connection))

    with pytest.raises(sqlite3.OperationalError) as caught:
        sparse_retriever.SparseIndex(tmp_path / "sparse.sqlite3", read_only=read_only)
    assert caught.value is failure
    connection.execute.assert_called_once_with("PRAGMA foreign_keys = ON")
    connection.close.assert_called_once_with()


@pytest.mark.parametrize(("model_type", "load_method"), [
    (SentenceTransformerProvider, "_load"),
    (LocalCrossEncoder, "load"),
])
def test_concurrent_model_first_use_initializes_once(monkeypatch, model_type, load_method):
    model = model_type()
    initializing, waiting_for_lock, allow_initialization = Event(), Event(), Event()
    original_lock = model._model_lock
    loaded_model = object()

    class ObservedLock:
        def __enter__(self):
            if original_lock.locked():
                waiting_for_lock.set()
            original_lock.acquire()

        def __exit__(self, *args):
            original_lock.release()

    def initialize():
        initializing.set()
        assert allow_initialization.wait(5)
        model._model = loaded_model

    initialize_once = Mock(side_effect=initialize)
    monkeypatch.setattr(model, "_initialize_model", initialize_once)
    monkeypatch.setattr(model, "_model_lock", ObservedLock())

    def use_model():
        getattr(model, load_method)()
        return model._model

    with ThreadPoolExecutor(max_workers=2) as executor:
        first = executor.submit(use_model)
        try:
            assert initializing.wait(5)
            second = executor.submit(use_model)
            assert waiting_for_lock.wait(5)
            assert not second.done()
        finally:
            allow_initialization.set()
        assert first.result(timeout=5) is second.result(timeout=5) is loaded_model
    initialize_once.assert_called_once_with()
