"""Streamlit controls for lifecycle metadata and version operations."""

import sqlite3

import streamlit as st

from src.lifecycle import Lifecycle, LifecycleError, LifecycleMetadata, metadata_path
from src.sparse_retriever import SparseIndex
from src.vector_store import QdrantVectorStore, VectorStoreConfig


def _run(action, *args, **kwargs):
    try:
        result = action(*args, **kwargs)
    except (OSError, ValueError, sqlite3.Error) as exc:
        st.error(str(exc))
        return
    if isinstance(result, dict) and result.get("status") == "failed":
        st.error(result.get("error_message") or "版本入库失败。")
        return
    st.session_state["kb_management_notice"] = "操作完成。"
    st.rerun()


def render_management(dense_path, sparse_path, provider, lock, legacy_ids):
    st.title("知识库管理")
    if notice := st.session_state.pop("kb_management_notice", None):
        st.success(notice)
    metadata = LifecycleMetadata(metadata_path(dense_path))
    bases = metadata.list_kbs()
    with st.form("kb-create"):
        new_name = st.text_input("新知识库名称")
        create = st.form_submit_button("创建知识库")
    legacy = sorted(set(legacy_ids) - {base["id"] for base in bases})
    migrate = False
    if legacy:
        legacy_id = st.selectbox("旧知识库", legacy)
        confirm = st.checkbox("确认采用现有索引")
        migrate = st.button("迁移旧知识库", disabled=not confirm or not sparse_path.is_file())
        if not sparse_path.is_file():
            st.caption("旧知识库可在问答页使用。迁移需要已有的配对 Sparse 索引。")

    def execute(method, *args, **kwargs):
        with lock:
            if metadata.list_kbs():
                if not ((dense_path / "registry.sqlite3").is_file()
                        and (dense_path / "vectors" / "meta.json").is_file()):
                    raise LifecycleError("Dense 索引文件缺失，请先恢复现有索引。")
                if not sparse_path.is_file():
                    raise LifecycleError("Sparse 索引文件缺失，请恢复后再管理现有知识库。")
            with QdrantVectorStore(VectorStoreConfig(dense_path)) as store:
                service = Lifecycle(store, SparseIndex(sparse_path), provider)
                return method(service, *args, **kwargs)

    try:
        if create:
            _run(execute, Lifecycle.create_kb, new_name)
        elif migrate:
            _run(execute, Lifecycle.adopt_legacy, legacy_id)
        elif bases:
            _show_kb(metadata, execute, bases)
    except (OSError, ValueError, sqlite3.Error) as exc:
        st.error(str(exc))


def _show_kb(metadata, execute, bases):
    by_id = {base["id"]: base for base in bases}
    kb = st.selectbox("管理知识库", by_id, format_func=lambda key: by_id[key]["name"], key="kb-manage")
    base = by_id[kb]
    st.caption(f'{kb} · {base["status"]}')
    if st.button("检查索引一致性", key=f"check-{kb}"):
        diagnostic = execute(Lifecycle.check, kb)
        st.write(diagnostic["status"])
        for issue in diagnostic["issues"]:
            st.error(issue)
    confirmed = st.checkbox("确认删除知识库及全部文档版本", key=f"confirm-kb-{kb}")
    if st.button("删除或继续删除知识库", disabled=not confirmed, key=f"delete-kb-{kb}"):
        _run(execute, Lifecycle.delete_kb, kb)
    if base["status"] == "active":
        with st.form(f"rename-{kb}"):
            name = st.text_input("知识库名称", value=base["name"])
            if st.form_submit_button("重命名"):
                _run(execute, Lifecycle.rename_kb, kb, name)
        _upload(execute, kb)
    docs = {doc["id"]: doc for doc in metadata.documents(kb)}
    if docs:
        did = st.selectbox("文档", docs, format_func=lambda key: docs[key]["display_name"], key=f"docs-{kb}")
        _show_document(metadata, execute, docs[did], base["status"] == "active")


def _upload(execute, kb, did=None):
    with st.form(f"upload-{did or kb}"):
        uploaded = st.file_uploader("新版文件" if did else "新文档", type=["txt", "md", "pdf", "docx"])
        if st.form_submit_button("上传新版" if did else "上传文档"):
            if uploaded is None:
                st.error("请选择文件。")
            else:
                _run(execute, Lifecycle.upload, kb, uploaded.name, uploaded.getvalue(), document_id=did)


def _show_document(metadata, execute, doc, kb_active):
    did = doc["id"]
    confirmed = st.checkbox("确认删除该文档的全部版本", key=f"confirm-doc-{did}")
    if st.button("删除或继续删除文档", disabled=not confirmed, key=f"delete-doc-{did}"):
        _run(execute, Lifecycle.delete_document, did)
    if kb_active and doc["status"] == "active":
        _upload(execute, doc["kb"], did)
    versions = {version["id"]: version for version in metadata.versions(did)}
    if not versions:
        st.caption("暂无版本。")
        return
    vid = st.selectbox("版本", versions, format_func=lambda key: (
        f'{versions[key]["created_at"]} · {versions[key]["status"]} · {key[:8]}'
    ), key=f"versions-{did}")
    version = versions[vid]
    st.write("当前版本" if vid == doc["current_version_id"] else "历史或待处理版本")
    st.json(version)
    if original := metadata.original(vid):
        st.download_button("下载原始文件", original, file_name=version["source_name"],
                           key=f"download-{vid}")
    if kb_active and doc["status"] == "active" and version["status"] in ("failed", "indexing"):
        if st.button("重试版本入库", key=f"retry-{vid}"):
            _run(execute, Lifecycle.retry, vid)
    if kb_active:
        confirmed = st.checkbox("确认仅删除此版本", key=f"confirm-version-{vid}")
        if st.button("删除或继续删除版本", disabled=not confirmed, key=f"delete-version-{vid}"):
            _run(execute, Lifecycle.delete_version, vid)
