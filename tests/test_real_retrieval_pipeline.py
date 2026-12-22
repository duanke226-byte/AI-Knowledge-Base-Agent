"""Opt-in acceptance on a copy of an existing evaluated Dense/Sparse database."""

import json
import os
import shutil
from pathlib import Path

import pytest

from src.embedding import SentenceTransformerProvider
from src.evaluation.dataset import load_dataset
from src.rag import answer_question
from src.reranker import LocalCrossEncoder
from src.retrieval_pipeline import RetrievalMode, RetrievalOptions, RetrievalPipeline
from src.vector_store import QdrantVectorStore, VectorStoreConfig
from test_retrieval_pipeline import CaptureLLM

CASES = {"en-05", "ja-04", "zh-01", "zh-06"}


@pytest.mark.real_model
def test_real_retrieval_pipeline_on_existing_indexes(tmp_path):
    fixture_path = os.environ.get("RAG_PIPELINE_ACCEPTANCE_DB")
    if not fixture_path:
        pytest.skip("Set RAG_PIPELINE_ACCEPTANCE_DB to an existing eval run with dense/ and sparse.sqlite3.")
    fixture = Path(fixture_path)
    dense_copy = shutil.copytree(fixture / "dense", tmp_path / "dense", ignore=shutil.ignore_patterns(".lock"))
    sparse_copy = shutil.copy2(fixture / "sparse.sqlite3", tmp_path / "sparse.sqlite3")
    root = Path(__file__).resolve().parents[1]
    dataset = load_dataset(root / "evaluation" / "retrieval_v1.jsonl")
    cases = [case for case in dataset.cases if case.case_id in CASES]
    assert {case.case_id for case in cases} == CASES
    kb = os.environ.get("RAG_PIPELINE_ACCEPTANCE_KB", "reranker-evaluation")
    provider, scorer = SentenceTransformerProvider(), LocalCrossEncoder()
    acceptance = []
    with QdrantVectorStore(VectorStoreConfig(dense_copy)) as store:
        for mode in RetrievalMode:
            pipeline = RetrievalPipeline(provider, store, RetrievalOptions(mode),
                                         sparse_path=sparse_copy, scorer=scorer)
            for case in cases:
                # The Fake LLM chooses an existing evidence ID only when the human labels
                # are present in the actual prompt. It makes no claims about answer quality.
                class EvidenceProbe(CaptureLLM):
                    def generate(self, messages):
                        context = json.loads(messages[-1]["content"])["evidence"]
                        covered = {row["source_name"] for row in context}
                        if case.expected_answerability and set(case.relevant_sources) <= covered:
                            self.answer = " ".join(f"[{row['source_id']}]" for row in context
                                                   if row["source_name"] in case.relevant_sources)
                        else:
                            self.answer = "INSUFFICIENT_EVIDENCE"
                        return super().generate(messages)

                llm = EvidenceProbe("")
                response = answer_question(case.question, kb, provider, store, llm,
                                           retrieval_strategy=pipeline)
                assert llm.evidence is not None
                assert len(response.retrieved_results) == len(llm.evidence) == 5
                mapping = dict(zip(response.used_source_ids, response.retrieved_results, strict=True))
                for evidence in llm.evidence:
                    hit = mapping[evidence["source_id"]]
                    assert (evidence["source_name"], evidence["page_number"], evidence["text"]) == (
                        hit.chunk.source_name, hit.chunk.page_number, hit.chunk.text,
                    )
                for citation in response.citations:
                    hit = mapping[citation.source_id]
                    assert (citation.document_instance_id, citation.source_name, citation.chunk_id, citation.page_number,
                            citation.start_offset, citation.end_offset) == (
                        hit.document_instance_id, hit.chunk.source_name, hit.chunk.chunk_id, hit.chunk.page_number,
                        hit.chunk.start_offset, hit.chunk.end_offset,
                    )
                sources = [evidence["source_name"] for evidence in llm.evidence]
                if case.case_id == "zh-06":
                    assert response.status == "insufficient_evidence" and not response.citations
                elif mode.reranked or case.case_id == "zh-01":
                    assert response.status == "answered"
                    assert {citation.source_name for citation in response.citations} == set(case.relevant_sources)
                if case.case_id == "en-05":
                    if mode.reranked:
                        assert sources[0] == "annual_leave.md"
                    else:
                        assert "annual_leave.md" not in sources
                acceptance.append({
                    "case": case.case_id, "mode": mode.value, "status": response.status,
                    "context": sources, "citations": [(c.source_id, c.source_name) for c in response.citations],
                })
    print(json.dumps(acceptance, ensure_ascii=False))
