import sqlite3
from contextlib import closing
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

import web_app
from src.embedding import SentenceTransformerProvider
from src.ingestion import ingest_document
from src.lifecycle import Lifecycle, LifecycleError, active_pairs
from src.retrieval_pipeline import RetrievalMode, RetrievalOptions, RetrievalPipeline
from src.sparse_retriever import SparseIndex
from src.vector_store import QdrantVectorStore, VectorStoreConfig
from test_vector_store import Fake


@pytest.fixture
def lifecycle(tmp_path):
    with QdrantVectorStore(VectorStoreConfig(tmp_path / "dense")) as store:
        yield Lifecycle(store, SparseIndex(tmp_path / "sparse.sqlite3"), Fake())


def _search(service, kb, question="leave", mode=RetrievalMode.HYBRID):
    pipeline = RetrievalPipeline(service.provider, service.store, RetrievalOptions(mode),
                                 sparse_path=service.sparse.path, instance_pairs=active_pairs(service.path, kb))
    return [result.chunk.text for result in pipeline(question, kb).results]


def test_update_duplicate_isolation_and_deletions(lifecycle):
    service = lifecycle
    kb = service.create_kb(" Policies ")
    with pytest.raises(LifecycleError, match="已存在"):
        service.create_kb("policies")
    service.rename_kb(kb, "HR")
    assert service.list_kbs()[0]["name"] == "HR"
    other = service.create_kb("Other")
    assert _search(service, kb) == []
    first = service.upload(kb, "leave.md", b"leave is five days")
    assert first["status"] == "active", first
    assert service.upload(kb, "leave.md", b"leave is five days") == first
    assert service.upload(other, "leave.md", b"leave is nine days")["status"] == "active"
    id_ = first["document_id"]
    second = service.upload(kb, "leave.md", b"leave is ten days", document_id=id_)
    assert second["status"] == "active", second
    assert service.documents(kb)[0]["current_version_id"] == second["id"]
    assert [v["status"] for v in service.versions(id_)] == ["superseded", "active"]
    assert _search(service, kb) == _search(service, kb, mode=RetrievalMode.DENSE) == ["leave is ten days"]
    assert _search(service, other) == ["leave is nine days"]
    service.delete_version(first["id"])
    assert _search(service, kb) == ["leave is ten days"]
    service.delete_version(second["id"])
    assert service.documents(kb)[0]["current_version_id"] is None
    assert _search(service, kb) == []
    service.delete_document(id_)
    assert service.documents(kb) == []
    service.delete_kb(kb)
    assert service.store.count(kb) == 0 and not service.sparse.retrieve("leave", kb)
    assert _search(service, other) == ["leave is nine days"]


@pytest.mark.parametrize("side", ["dense", "sparse"])
def test_failed_update_keeps_old_version_and_resumes(lifecycle, monkeypatch, side):
    service = lifecycle
    kb = service.create_kb("HR")
    old = service.upload(kb, "leave.md", b"leave is five days")
    target, method = ((service.store, "write") if side == "dense" else (service.sparse, "ingest_document"))

    def fail(*args, **kwargs):
        raise OSError("injected failure")

    with monkeypatch.context() as patch:
        patch.setattr(target, method, fail)
        new = service.upload(kb, "leave.md", b"leave is ten days", document_id=old["document_id"])
    assert new["status"] == "failed"
    assert new[side + "_status"] == "failed"
    opposite = "dense" if side == "sparse" else "sparse"
    assert new[opposite + "_status"] == "ready"
    assert "injected failure" in new["error_message"]
    assert service.check(kb)["status"] == "failed"
    assert _search(service, kb) == ["leave is five days"]
    assert service.retry(new["id"])["status"] == "active"
    assert _search(service, kb) == ["leave is ten days"]


def test_partial_kb_deletion_retries(lifecycle, monkeypatch):
    service = lifecycle
    kb = service.create_kb("HR")
    version = service.upload(kb, "leave.md", b"leave is five days")
    assert version["status"] == "active", version
    def broken(*args):
        raise OSError("delete failed")
    with monkeypatch.context() as patch:
        patch.setattr(service.sparse, "delete_document", broken)
        with pytest.raises(LifecycleError, match="部分"):
            service.delete_kb(kb)
    assert service.check(kb)["status"] == "deleting"
    assert service.versions(version["document_id"])[0]["sparse_status"] == "delete_failed"
    assert _search(service, kb) == []
    service.delete_kb(kb)
    assert service.list_kbs() == []
    assert service.store.count(kb) == 0 and not service.sparse.retrieve("leave", kb)


def test_consistency_detects_corruption_without_repair(lifecycle):
    service = lifecycle
    kb = service.create_kb("HR")
    version = service.upload(kb, "leave.md", b"leave is five days")
    assert service.check(kb)["status"] == "healthy"
    with closing(sqlite3.connect(service.sparse.path)) as db, db:
        db.execute("UPDATE chunks SET payload=json_set(payload,'$.text','modified')")
    diagnostic = service.check(kb)
    assert diagnostic["status"] == "inconsistent"
    assert "切片内容" in diagnostic["issues"][0]
    assert service.documents(kb)[0]["current_version_id"] == version["id"]
    with closing(sqlite3.connect(service.path)) as db, db:
        db.execute("UPDATE documents SET current_version_id=NULL")
    assert any("当前版本" in item for item in service.check(kb)["issues"])


def test_legacy_adoption_is_explicit_idempotent_and_persistent(tmp_path):
    config = VectorStoreConfig(tmp_path / "dense")
    path = tmp_path / "leave.md"
    path.write_bytes(b"leave is five days")
    provider = Fake()
    sparse_path = tmp_path / "sparse.sqlite3"
    with QdrantVectorStore(config) as store:
        sparse = SparseIndex(sparse_path)
        original = ingest_document(path, "legacy", provider, store)
        sparse_version = sparse.ingest_document(path, "legacy")
        service = Lifecycle(store, sparse, provider)
        assert active_pairs(service.path, "legacy") is None
        assert _search(service, "legacy") == ["leave is five days"]
        service.adopt_legacy("legacy")
        doc, = service.documents("legacy")
        version, = service.versions(doc["id"])
        assert version["dense_id"] == original.document_instance_id
        assert version["sparse_id"] == sparse_version.document_instance_id
        assert service.adopt_legacy("legacy") == "legacy"
        assert service.documents("legacy") == [doc]
    with QdrantVectorStore(config) as store:
        service = Lifecycle(store, SparseIndex(sparse_path), provider)
        assert service.check("legacy")["status"] == "healthy"
        assert _search(service, "legacy") == ["leave is five days"]


def test_web_management(tmp_path, monkeypatch):
    from threading import Lock
    from types import SimpleNamespace
    from unittest.mock import Mock

    import src.lifecycle_ui as management

    dense_opens = Mock(wraps=management.QdrantVectorStore)
    sparse_opens = Mock(wraps=management.SparseIndex)
    monkeypatch.setattr(management, "QdrantVectorStore", dense_opens)
    monkeypatch.setattr(management, "SparseIndex", sparse_opens)
    shared_lock = Lock()
    monkeypatch.setenv("RAG_DENSE_PATH", str(tmp_path / "dense"))
    monkeypatch.setenv("RAG_SPARSE_PATH", str(tmp_path / "sparse.sqlite3"))
    monkeypatch.setattr(web_app, "_load_environment", lambda *args: None)
    monkeypatch.setattr(web_app, "_resources", lambda: SimpleNamespace(embedding=lambda *_: Fake()))
    monkeypatch.setattr(web_app, "_database_lock", lambda: shared_lock)
    page = AppTest.from_string("from web_app import main\nmain()", default_timeout=15).run()
    page.radio(key="workspace-page").set_value("知识库管理").run()
    page.text_input[0].set_value("Test KB")
    next(button for button in page.button if button.label == "创建知识库").click().run()
    assert not page.exception
    assert page.selectbox(key="kb-manage").options == ["Test KB"]
    upload = SimpleNamespace(name="leave.md", getvalue=lambda: b"leave is five days")
    monkeypatch.setattr(management.st, "file_uploader", lambda *args, **kwargs: upload)
    page.run()
    next(button for button in page.button if button.label == "上传文档").click().run()
    assert not page.exception
    assert dense_opens.call_count == sparse_opens.call_count == 2  # create, upload
    assert any(item.value == "当前版本" for item in page.markdown)
    upload.getvalue = lambda: b"leave is ten days"
    next(button for button in page.button if button.label == "上传新版").click().run()
    assert not page.exception
    versions = next(widget for widget in page.selectbox if widget.label == "版本")
    assert len(versions.options) == 2
    assert dense_opens.call_count == sparse_opens.call_count == 3
    versions.select_index(0).run()
    assert not page.exception and page.json
    assert dense_opens.call_count == sparse_opens.call_count == 3
    next(button for button in page.button if button.label == "检查索引一致性").click().run()
    assert not page.exception and any(item.value == "healthy" for item in page.markdown)
    assert dense_opens.call_count == sparse_opens.call_count == 4
    delete = next(button for button in page.button if button.label == "删除或继续删除知识库")
    assert delete.disabled
    next(item for item in page.checkbox if "确认删除知识库" in item.label).check().run()
    next(button for button in page.button if button.label == "删除或继续删除知识库").click().run()
    assert not page.exception and not page.selectbox
    assert dense_opens.call_count == sparse_opens.call_count == 5


@pytest.mark.real_model
def test_real_local_lifecycle(tmp_path):
    config = VectorStoreConfig(tmp_path / "dense")
    provider = SentenceTransformerProvider()
    with QdrantVectorStore(config) as store:
        service = Lifecycle(store, SparseIndex(tmp_path / "sparse.sqlite3"), provider)
        kb = service.create_kb("Real lifecycle")
        v1 = service.upload(kb, "leave.md", b"Employees receive five days of annual leave.")
        assert v1["status"] == "active", v1
        assert _search(service, kb, "annual leave") == ["Employees receive five days of annual leave."]
        v2 = service.upload(kb, "leave.md", b"Employees receive ten days of annual leave.",
                            document_id=v1["document_id"])
        assert v2["status"] == "active", v2
        assert service.documents(kb)[0]["current_version_id"] == v2["id"]
        assert _search(service, kb, "annual leave five") == ["Employees receive ten days of annual leave."]
        service.delete_version(v1["id"])
        assert _search(service, kb, "annual leave") == ["Employees receive ten days of annual leave."]
        service.delete_document(v1["document_id"])
        assert service.store.count(kb) == 0
        assert not service.sparse.retrieve("annual leave", kb)
        assert service.check(kb)["status"] == "healthy"
