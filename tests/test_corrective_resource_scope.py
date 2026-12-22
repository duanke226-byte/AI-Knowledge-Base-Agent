import json
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from types import SimpleNamespace

import pytest

from src.answer_validator import SYSTEM_PROMPT as VALIDATOR_PROMPT
from src.config import load_config
from src.evidence_evaluator import SYSTEM_PROMPT as EVIDENCE_PROMPT
from src.lifecycle import Lifecycle
from src.llm import LLMResponse
from src.question_workflow import index_lock, run_question
from src.retrieval_pipeline import RetrievalOptions
from src.sparse_retriever import SparseIndex
from src.vector_store import DataIntegrityError, QdrantVectorStore
from test_corrective_rag import FixtureLLM, Scorer
from test_vector_store import Fake


@pytest.mark.parametrize("wait_on", ["evaluator", "generator", "validator", "changed_version"])
def test_model_wait_releases_store_and_lock(tmp_path, wait_on):
    runtime = load_config("web", environ={}, dense_path=tmp_path / "dense",
                          sparse_path=tmp_path / "sparse.db", observability_enabled=False)
    vector = Fake()
    resources = SimpleNamespace(embedding=lambda _: vector, reranker=lambda _: Scorer())
    with QdrantVectorStore(runtime.vector_store) as store:
        lifecycle = Lifecycle(store, SparseIndex(runtime.sparse_path), vector)
        kb = lifecycle.create_kb("Pickup")
        previous = lifecycle.upload(kb, "pickup.txt", b"North lobby pickup")

    waiting, release = Event(), Event()

    class Blocking(FixtureLLM):
        def generate(self, messages):
            prompt = messages[0]["content"]
            role = ("evaluator" if prompt == EVIDENCE_PROMPT else
                    "validator" if prompt == VALIDATOR_PROMPT else "generator")
            if role == ("evaluator" if wait_on == "changed_version" else wait_on):
                waiting.set()
                assert release.wait(5)
            if role == "evaluator" and wait_on == "changed_version":
                content = {"needs": [{"need": "pickup location", "status": "missing", "source_ids": []}],
                           "recommended_action": "expand_candidates", "reason": "Fixture requests another search"}
                return LLMResponse(json.dumps(content), "fake", "fixture", None, "stop")
            return super().generate(messages)

    def update():
        with index_lock(), QdrantVectorStore(runtime.vector_store) as store:
            lifecycle = Lifecycle(store, SparseIndex(runtime.sparse_path), vector)
            lifecycle.upload(kb, "pickup.txt", b"South lobby pickup", document_id=previous["document_id"])

    def ask(llm, corrective=False):
        return run_question("Where is pickup?", kb, llm, runtime=runtime, resources=resources,
                            retrieval=RetrievalOptions(final_top_k=1), corrective_enabled=corrective,
                            fixed_corrective_strategy=corrective, rewrite_enabled=False, decomposition_enabled=False)

    blocker = Blocking("enough")
    with ThreadPoolExecutor(max_workers=2) as pool:
        question = pool.submit(ask, blocker, True)
        try:
            assert waiting.wait(5)
            separate = pool.submit(ask, FixtureLLM("enough")).result(timeout=3)
            assert "North" in separate.context_sources["S1"].chunk.text
            pool.submit(update).result(timeout=3)
        finally:
            release.set()
        if wait_on == "changed_version":
            with pytest.raises(DataIntegrityError, match="活跃版本已变化"):
                question.result(timeout=5)
        else:
            completed = question.result(timeout=5)
            assert completed.response.status == "answered"
            assert "North" in completed.context_sources["S1"].chunk.text
            assert [usage["role"] for usage in completed.usage] == ["evidence_evaluator", "generator", "answer_validator"]
    assert "South" in ask(FixtureLLM("enough")).context_sources["S1"].chunk.text
