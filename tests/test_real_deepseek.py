"""Explicit paid acceptance test; run with -m real_api and a configured environment key."""

import json
import os
from dataclasses import asdict
from time import perf_counter

import pytest

from src.context_builder import build_context
from src.embedding import SentenceTransformerProvider
from src.ingestion import ingest_document
from src.llm import DeepSeekProvider
from src.rag import answer_question
from src.vector_store import QdrantVectorStore, VectorStoreConfig


pytestmark = pytest.mark.real_api


def test_three_real_questions(tmp_path):
    if not os.environ.get("DEEPSEEK_API_KEY", "").strip():
        pytest.fail("真实 API 验收需要 DEEPSEEK_API_KEY 环境变量。")
    provider = SentenceTransformerProvider()
    first = tmp_path / "annual.txt"
    second = tmp_path / "apply.txt"
    first.write_text("正式员工每个自然年度享有10天带薪年假。", encoding="utf8")
    second.write_text("申请连续三天以上年假，应至少提前五个工作日提交申请。", encoding="utf8")
    questions = ["员工一年有多少天年假？", "连续休三天年假需要提前多久申请？", "公司产假有多少天？"]
    with QdrantVectorStore(VectorStoreConfig(tmp_path / "db")) as store:
        ingest_document(first, "real-api-test", provider, store)
        ingest_document(second, "real-api-test", provider, store)
        class TimedLLM:
            def __init__(self):
                self.provider = DeepSeekProvider()
                self.elapsed = None

            def generate(self, messages):
                started = perf_counter()
                try:
                    return self.provider.generate(messages)
                finally:
                    self.elapsed = perf_counter() - started

        for index, question in enumerate(questions):
            start = perf_counter()
            llm = TimedLLM()
            answer = answer_question(question, "real-api-test", provider, store, llm)
            elapsed = perf_counter() - start
            context = build_context(answer.retrieved_results)
            print(json.dumps({"question": question, "retrieved": [asdict(x) for x in answer.retrieved_results],
                              "context": json.loads(context.text), "answer": answer.answer,
                              "citations": [asdict(x) for x in answer.citations], "model": answer.model,
                              "usage": answer.usage, "api_seconds": llm.elapsed, "total_seconds": elapsed, "status": answer.status},
                             ensure_ascii=False))
            assert answer.status != "invalid_citation"
            if index < 2:
                assert answer.status == "answered" and answer.citations
            else:
                assert answer.status == "insufficient_evidence" and not answer.citations
                assert len(answer.retrieved_results) == 2
