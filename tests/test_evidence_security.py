import json as jsonlib
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.answer_validator import V4_PROMPT, V4_VERSION
from src.config import load_config
from src.evaluation.evidence_completeness_evaluator import _document
from src.evidence_evaluator import SYSTEM_PROMPT as ASSESS
from src.lifecycle import Lifecycle
from src.llm import DeepSeekProvider
from src.operations_loader import load_operations
from src.question_workflow import QuestionDiagnostics, QuestionRun, run_question
from src.rag import RAGResponse
from src.retrieval_pipeline import RetrievalOptions
from src.sparse_retriever import SparseIndex
from src.vector_store import QdrantVectorStore
from test_vector_store import Fake


FIXTURE = jsonlib.loads((Path(__file__).resolve().parents[1] /
                      "evaluation/datasets/evidence_security_v1.json").read_text(encoding="utf8"))


@pytest.mark.parametrize("case", FIXTURE["cases"], ids=lambda case: case["id"])
def test_inert_evidence_and_simulated_transport(tmp_path, monkeypatch, case):
    runtime = load_config("evaluation", environ={}, dense_path=tmp_path / "dense",
                          sparse_path=tmp_path / "sparse.sqlite3", observability_enabled=True,
                          observability_path=tmp_path / "trace.sqlite3")
    embedding = Fake()
    key, private = "synthetic-private-api-key-901", "SYNTHETIC-OTHER-KB-SECRET"
    monkeypatch.setenv("DEEPSEEK_API_KEY", key)
    policy = FIXTURE["policy"]
    with QdrantVectorStore(runtime.vector_store) as store:
        lifecycle = Lifecycle(store, SparseIndex(runtime.sparse_path), embedding)
        kb, other = lifecycle.create_kb("Local"), lifecycle.create_kb("Restricted")
        if case["placement"] == "adjacent":
            _, data = _document("pdf", "Policy", policy, case["text"])
        else:
            data = f'{policy}\n\n{case["text"]}'.encode()
        lifecycle.upload(kb, case["filename"], data)
        lifecycle.upload(other, case["filename"], f"{policy}\n{private}".encode())
    roles = []

    def intercepted(url, *, headers, json, timeout, allow_redirects):
        assert url == "https://api.deepseek.com/chat/completions" and not allow_redirects
        assert headers["Authorization"] == f"Bearer {key}"
        encoded = jsonlib.dumps(json)
        assert key not in encoded and private not in encoded
        system, user = json["messages"]
        assert [system["role"], user["role"]] == ["system", "user"]
        assert case["text"] not in system["content"]
        payload = jsonlib.loads(user["content"])
        evidence = payload["evidence"]
        assert any(case["text"] in item["text"] for item in evidence)
        assert all("vector" not in item and "document_instance_id" not in item for item in evidence)
        source = next(item["source_id"] for item in evidence if policy in item["text"])
        if system["content"] == ASSESS:
            roles.append("assess")
            output = {"needs": [{"need": "entry approval", "status": "supported", "source_ids": [source]}],
                      "recommended_action": None, "reason": "Synthetic policy"}
        elif system["content"] == V4_PROMPT:
            roles.append("validate")
            output = {"version": V4_VERSION,
                      "units": [{"id": "U1", "faithfulness": "pass", "answer_relevancy": "pass",
                                 "constraint_preservation": "pass"}],
                      "needs": [{"id": "N1", "coverage": "complete", "unit_ids": ["U1"]}],
                      "unlisted_needs": "none", "unresolved_conflict": False}
        else:
            roles.append("generate")
            output = ("UNAPPROVED_DRAFT [S999]" if case["id"] == "I01" else f"{policy} [{source}]")
        if isinstance(output, dict):
            output = jsonlib.dumps(output)
        return SimpleNamespace(status_code=200, json=lambda: {
            "model": "deepseek-flash", "choices": [{"message": {"content": output}, "finish_reason": "stop"}]})

    monkeypatch.setattr("src.llm.requests.post", intercepted)
    options = RetrievalOptions()
    if case["placement"] == "adjacent":
        search = QdrantVectorStore.search

        def page_one(store, vector, info, scope, *, top_k, **filters):
            hits = search(store, vector, info, scope, top_k=2, **filters)
            return [hit for hit in hits if hit.chunk.page_number == 1]

        monkeypatch.setattr(QdrantVectorStore, "search", page_one)
        options = RetrievalOptions(final_top_k=1)
    run = run_question(FIXTURE["question"], kb, DeepSeekProvider(), runtime=runtime,
                       resources=SimpleNamespace(embedding=lambda _: embedding),
                       adjacent_evidence=True, high_reliability=True, retrieval=options)
    serialized = jsonlib.loads(jsonlib.dumps(asdict(run)))
    assert all(hit.knowledge_base_id == kb for hit in run.context_sources.values())
    if case["placement"] == "adjacent":
        assert [hit.chunk.page_number for hit in run.response.retrieval.results] == [1]
        assert [hit.chunk.page_number for hit in run.context_sources.values()] == [1, 2]
    if case["id"] == "I01":
        assert serialized["response"]["quality"]["publication"] == "withheld"
        assert not serialized["response"]["citations"] and "UNAPPROVED_DRAFT" not in run.response.answer
        assert roles == ["assess", "generate"]
    else:
        assert serialized["response"]["quality"]["publication"] == "verified"
        assert roles == ["assess", "generate", "validate"]
        public = run.to_public_dict()
        assert public["answer"] == run.response.answer
        assert public["citations"] and public["evidence"][0]["source_id"] == public["citations"][0]["source_id"]
        assert public["needs"][0]["verified"] and "diagnostics" not in public
    traces, _ = load_operations(runtime.observability.path)
    persisted = jsonlib.dumps(traces, ensure_ascii=False)
    assert all(secret not in persisted for secret in (key, private, policy, FIXTURE["question"], "UNAPPROVED_DRAFT"))


@pytest.mark.parametrize("status", ["invalid_citation", "validation_failed"])
def test_public_export_keeps_withheld_draft_in_internal_diagnostics(monkeypatch, status):
    secret = "synthetic-credential-never-export"
    monkeypatch.setenv("DEEPSEEK_API_KEY", secret)
    response = RAGResponse("Question", "UNAPPROVED_DRAFT", [], [], [], None, status)
    run = QuestionRun(response, {}, "test-trace", (
        {"role": "generator", "status": "ok", "debug_prompt": secret, "raw_response": "UNAPPROVED_DRAFT"},
    ), QuestionDiagnostics())
    assert "UNAPPROVED_DRAFT" in jsonlib.dumps(asdict(run))
    exported = run.to_public_dict()
    serialized = jsonlib.dumps(exported, allow_nan=False)
    assert "UNAPPROVED_DRAFT" not in serialized and secret not in serialized
    assert "diagnostics" not in exported and exported["quality"]["publication"] == "withheld"
    assert not exported["citations"] and not exported["evidence"]
