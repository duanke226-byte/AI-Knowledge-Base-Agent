import sqlite3
from contextlib import closing

import pytest
from streamlit.testing.v1 import AppTest

from src.evaluation.dataset import EvaluationCase, EvaluationDataset
from src.evaluation.sparse_evaluator import evaluate_sparse
from src.lifecycle import Lifecycle
from src.llm import LLMAuthenticationError, LLMResponse, LLMTimeoutError
from src.observability import trace_scope
from src.operations_loader import load_operations, percentile, summarize
from src.rag import answer_question
from src.reranker import LocalCrossEncoder, RerankerError
from src.retrieval_pipeline import RetrievalMode, RetrievalOptions, RetrievalPipeline
from src.sparse_retriever import SparseIndex
from src.vector_store import QdrantVectorStore, VectorStoreConfig
from src.embedding import SentenceTransformerProvider
from test_retrieval_pipeline import FakeReranker, indexes


class FakeLLM:
    def __init__(self, usage=None, error=None):
        self.usage, self.error = usage, error

    def generate(self, messages):
        if self.error:
            raise self.error
        return LLMResponse("Evidence [S1]", "fixture", "fake-model", self.usage, "stop")


@pytest.fixture
def trace_db(tmp_path, monkeypatch):
    path = tmp_path / "observability.sqlite3"
    monkeypatch.setenv("RAG_OBSERVABILITY_DB", str(path))
    monkeypatch.setenv("RAG_OBSERVABILITY_ENABLED", "1")
    return path


def _ask(indexes, options, llm, scorer=None):
    provider, store, sparse = indexes
    pipeline = RetrievalPipeline(provider, store, options, sparse_path=sparse.path,
                                 scorer=scorer or FakeReranker())
    return answer_question("leave", "main", provider, store, llm, retrieval_strategy=pipeline)


@pytest.mark.parametrize("mode", list(RetrievalMode))
def test_mode_spans_and_usage(trace_db, indexes, mode):
    options = RetrievalOptions(mode)
    llm = FakeLLM({"input_tokens": 10, "output_tokens": 2, "total_tokens": 12, "Authorization": "sensitive"})
    assert _ask(indexes, options, llm).status == "answered"
    traces, skipped = load_operations(trace_db)
    trace, = traces
    assert not skipped and trace["retrieval_mode"] == mode.value
    expected = ["retrieval", "dense_retrieval"]
    if mode.hybrid:
        expected.extend(["sparse_retrieval", "hybrid_fusion"])
    if mode.reranked:
        expected.append("reranking")
    expected.extend(["context_build", "llm_generation", "citation_validation"])
    assert [span["stage_name"] for span in trace["stages"]] == expected
    assert all(span["duration_ms"] >= 0 for span in trace["stages"])
    usage, = trace["usage"]
    assert (usage["prompt_tokens"], usage["completion_tokens"], usage["total_tokens"]) == (10, 2, 12)
    assert usage["provider"] == "fixture"


def test_unique_ids_privacy_restart_and_null_usage(trace_db, indexes, monkeypatch):
    secret = "sk-sensitivetoken"
    monkeypatch.setenv("DEEPSEEK_API_KEY", secret)
    monkeypatch.setenv("RAG_OBSERVABILITY_TEXT_SUMMARY", "1")
    provider, store, _ = indexes
    for _ in range(2):
        answer_question("private query " + secret, "main", provider, store, FakeLLM())
    traces, skipped = load_operations(trace_db)
    assert not skipped and len({t["trace_id"] for t in traces}) == len({t["request_id"] for t in traces}) == 2
    assert summarize(traces)["tokens"] is None
    dump = trace_db.read_bytes()
    for value in (secret, "private query", "Evidence [S1]", "leave first"):
        assert value.encode() not in dump
    assert traces[0]["stages"][-1]["metadata"]["query_chars"] > 0


def test_retrieval_and_reranking_failures_have_only_executed_spans(trace_db, indexes, monkeypatch):
    provider, store, _ = indexes
    from src.vector_store import VectorStoreError

    def bad_retrieval(*args, **kwargs):
        raise VectorStoreError("private retrieval info")

    with monkeypatch.context() as patch:
        patch.setattr(store, "search", bad_retrieval)
        with pytest.raises(VectorStoreError):
            _ask(indexes, RetrievalOptions(), FakeLLM())

    class BadReranker(FakeReranker):
        def score_batch(self, query, passages):
            raise RerankerError("private reranker info")

    with pytest.raises(ValueError, match="Reranker"):
        _ask(indexes, RetrievalOptions(RetrievalMode.DENSE_RERANK), FakeLLM(), BadReranker())
    traces, _ = load_operations(trace_db)
    by_error = {trace["error_type"]: trace for trace in traces}
    assert set(by_error) == {"retrieval_error", "reranker_error"}
    assert [span["stage_name"] for span in by_error["retrieval_error"]["stages"]] == ["retrieval", "dense_retrieval"]
    assert all(not trace["usage"] for trace in traces)


@pytest.mark.parametrize(("error", "code"), [
    (LLMAuthenticationError("Authorization: Bearer SECRET"), "llm_auth_error"),
    (LLMTimeoutError("PRIVATE PROMPT"), "llm_timeout"),
])
def test_llm_error_records_type_and_attempt_without_secrets(trace_db, indexes, error, code):
    with pytest.raises(type(error)):
        _ask(indexes, RetrievalOptions(), FakeLLM(error=error))
    traces, _ = load_operations(trace_db)
    trace, = traces
    assert trace["error_type"] == code
    assert trace["usage"][0]["status"] == "failed"
    assert trace["usage"][0]["total_tokens"] is None
    assert trace["stages"][-1]["metadata"]["exception_class"] == type(error).__name__
    assert str(error).encode() not in trace_db.read_bytes()


def test_write_failure_does_not_change_business_result(trace_db, indexes, caplog):
    trace_db.mkdir()
    assert _ask(indexes, RetrievalOptions(), FakeLLM()).status == "answered"
    assert "observability_write_failed" in caplog.text


def test_lifecycle_and_evaluation(trace_db, indexes, monkeypatch):
    provider, store, sparse = indexes
    service = Lifecycle(store, sparse, provider)
    kb = service.create_kb("Secret business name")
    first = service.upload(kb, "policy.txt", b"leave first")
    assert first["status"] == "active"
    def fail(*args, **kwargs):
        raise OSError("private")
    with monkeypatch.context() as patch:
        patch.setattr(sparse, "ingest_document", fail)
        new = service.upload(kb, "policy.txt", b"leave second", document_id=first["document_id"])
    assert new["status"] == "failed"
    assert service.retry(new["id"])["status"] == "active"
    service.delete_document(first["document_id"])
    cases = EvaluationDataset("fixture", (EvaluationCase("one", "leave", ("first.txt",), True),))
    assert evaluate_sparse(cases, sparse, "main")["total_cases"] == 1
    traces, skipped = load_operations(trace_db)
    assert not skipped
    assert {row["kind"] for row in traces} == {"lifecycle", "evaluation"}
    assert any(row["error_type"] == "lifecycle_error" for row in traces)
    spans = [span for row in traces for span in row["stages"]]
    assert sum(span["stage_name"] == "lifecycle_publish" for span in spans) == 2
    assert {span["metadata"].get("operation") for span in spans if span["stage_name"] == "lifecycle_delete"} == {
        "dense", "sparse",
    }
    assert b"Secret business name" not in trace_db.read_bytes()


def test_loader_skips_corrupt_rows_and_dashboard_renders(trace_db, indexes):
    _ask(indexes, RetrievalOptions(), FakeLLM({"total_tokens": 7}))
    with trace_scope("evaluation"):
        pass
    with closing(sqlite3.connect(trace_db)) as db, db:
        db.execute("UPDATE traces SET total_duration_ms=-1 WHERE kind='evaluation'")
        db.execute("UPDATE trace_stages SET metadata='invalid json' WHERE seq=0")
    traces, skipped = load_operations(trace_db)
    assert len(traces) == 1 and skipped == 2
    assert summarize(traces)["tokens"] == 7
    page = AppTest.from_string("from operations_dashboard import main\nmain()", default_timeout=15).run()
    assert not page.exception and page.warning
    assert any(metric.label == "总数" and metric.value == "1" for metric in page.metric)


def test_percentile_and_empty_summary():
    assert percentile([10, 40, 20, 30], .5) == 25
    assert percentile([10, 40, 20, 30], .95) == pytest.approx(38.5)
    assert percentile([], .95) is None
    assert summarize([])["success_rate"] is None


def test_evaluation_links_rag_trace_and_judge_usage(trace_db, indexes):
    from src.evaluation.generation_evaluator import evaluate_generation
    from src.evaluation.generation_dataset import GenerationCase, GenerationDataset
    from src.evaluation.generation_judge import JSONJudge
    from test_generation_evaluation import FakeLLM as JudgingLLM, _judge_json

    provider, store, sparse = indexes
    dataset = GenerationDataset("fixture", "fixture", (
        GenerationCase(EvaluationCase("one", "leave", ("first.txt",), True), "Evidence", ("Evidence",)),
    ))
    evaluate_generation(dataset, provider, store, "main", FakeLLM({"total_tokens": 7}), JSONJudge(JudgingLLM(_judge_json)))
    traces, _ = load_operations(trace_db)
    rows = {row["kind"]: row for row in traces}
    assert rows["rag"]["parent_trace_id"] == rows["evaluation"]["trace_id"]
    assert rows["rag"]["usage"][0]["role"] == "generator"
    assert rows["evaluation"]["usage"][0]["role"] == "judge"
    assert rows["evaluation"]["usage"][0]["total_tokens"] == 10
    empty = answer_question("leave", "empty", provider, store, FakeLLM())
    assert empty.status == "no_evidence"
    traces, _ = load_operations(trace_db)
    no_evidence = next(row for row in traces if row["final_status"] == "no_evidence")
    assert not no_evidence["usage"] and all(span["stage_name"] != "llm_generation" for span in no_evidence["stages"])


@pytest.mark.real_model
def test_local_observability_acceptance(trace_db, tmp_path):
    provider = SentenceTransformerProvider()
    with QdrantVectorStore(VectorStoreConfig(tmp_path / "dense")) as store:
        sparse = SparseIndex(tmp_path / "sparse.sqlite3")
        service = Lifecycle(store, sparse, provider)
        kb = service.create_kb("Local trace acceptance")
        version = service.upload(kb, "leave.md", b"Annual leave is 10 days.")
        update = service.upload(kb, "leave.md", b"Annual leave is 12 days.", document_id=version["document_id"])
        assert update["status"] == "active"
        from src.lifecycle import active_pairs

        scorer = LocalCrossEncoder()
        for mode in RetrievalMode:
            pipeline = RetrievalPipeline(provider, store, RetrievalOptions(mode), sparse_path=sparse.path,
                                         scorer=scorer, instance_pairs=active_pairs(service.path, kb))
            response = answer_question("annual leave", kb, provider, store, FakeLLM({"total_tokens": 25}),
                                       retrieval_strategy=pipeline)
            assert response.status == "answered"
        with pytest.raises(LLMTimeoutError):
            answer_question("annual leave", kb, provider, store, FakeLLM(error=LLMTimeoutError("offline fixture")),
                            retrieval_strategy=pipeline)
    traces, skipped = load_operations(trace_db)
    assert skipped == 0
    rag = [row for row in traces if row["kind"] == "rag"]
    assert len(rag) == 5 and summarize(rag)["tokens"] == 100
    assert any(row["error_type"] == "llm_timeout" for row in rag)
    planned = {case.value for case in RetrievalMode}
    assert set(summarize(rag)["modes"]) == planned
    for row in rag:
        names = [span["stage_name"] for span in row["stages"]]
        assert names[:2] == ["retrieval", "dense_retrieval"]
        assert all(span["duration_ms"] >= 0 for span in row["stages"])
        if row["error_type"] is None:
            assert names[-3:] == ["context_build", "llm_generation", "citation_validation"]
    print(trace_db)
