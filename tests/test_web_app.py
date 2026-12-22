import json
from concurrent.futures import ThreadPoolExecutor
from threading import Event, Lock
from types import SimpleNamespace

import pytest
from streamlit.testing.v1 import AppTest

import web_app
from src.reranker import PairScore, RerankerConfig
from src.retrieval_pipeline import RetrievalMode
from src.sparse_retriever import SparseIndex
from src.ingestion import ingest_document
from src.llm import LLMResponse, LLMTimeoutError
from src.observability import trace_scope
from src.vector_store import QdrantVectorStore, VectorStoreConfig
from test_document_parser import make_pdf
from test_vector_store import Fake


@pytest.fixture
def browser(tmp_path, monkeypatch):
    folder = tmp_path / "db"
    provider = Fake()
    pdf = tmp_path / "policy.pdf"
    make_pdf(pdf, [None, b"BT /F1 12 Tf 10 90 Td (leave days: 10) Tj ET"])
    note = tmp_path / "apply.txt"
    note.write_text("leave notice: five days", encoding="utf-8")
    with QdrantVectorStore(VectorStoreConfig(folder)) as db:
        ingest_document(pdf, "phase5", provider, db)
        ingest_document(note, "phase5", provider, db)
    monkeypatch.setattr(web_app, "_load_environment", lambda *args: None)
    lock = Lock()
    resources = SimpleNamespace(embedding=lambda *_: provider, reranker=None)
    monkeypatch.setattr(web_app, "_resources", lambda: resources)
    monkeypatch.setattr(web_app, "_database_lock", lambda: lock)
    monkeypatch.setenv("RAG_DENSE_PATH", str(folder))
    monkeypatch.setenv("RAG_SPARSE_PATH", str(tmp_path / "sparse.sqlite3"))
    monkeypatch.setenv("DEEPSEEK_API_KEY", "fake-web-secret")
    calls = []

    class FakeLLM:
        def __init__(self, config):
            pass

        def generate(self, messages):
            calls.append(messages)
            if len(calls) == 1:
                return LLMResponse("两条证据 [S1] [S2] fake-web-secret", "fake", "fake-model", None, "stop")
            if len(calls) == 3:
                return LLMResponse("无法根据当前知识库确定。现有材料 [S1] [S2] 仅涉及年假。",
                                   "fake", "fake-model", None, "stop")
            return LLMResponse("一条证据 [S1] 和无效引用 [S999]", "fake", "fake-model", None, "stop")

    monkeypatch.setattr(web_app, "DeepSeekProvider", FakeLLM)
    return AppTest.from_string("from web_app import main\nmain()", default_timeout=15), calls


def test_chat_history_citations_and_reset(browser):
    page, calls = browser
    page.run()
    assert not page.exception and page.selectbox[0].value == "phase5"
    page.chat_input[0].set_value("年假政策？").run()
    first, = page.session_state["turns"]
    assert not page.exception and first.response.status == "answered"
    pdf_citation = next(c for c in first.response.citations if c.source_name == "policy.pdf")
    assert pdf_citation.page_number == 2
    assert (pdf_citation.start_offset, pdf_citation.end_offset) == (0, len("leave days: 10"))
    assert [e.label for e in page.expander] == ["查看引用证据", "查看全部检索结果"]
    assert any("物理第 2 页" in t.value for t in page.text)
    assert any("未提供页码" in t.value for t in page.text)
    assert any(t.value == "leave days: 10" for t in page.text)
    assert all("fake-web-secret" not in t.value for t in page.text)
    page.chat_input[0].set_value("申请时限？").run()
    assert len(calls) == len(page.session_state["turns"]) == 2
    assert page.session_state["turns"][0].response == first.response
    assert any("S999" in item.value for item in page.error)
    assert not any(t.value == "[S999]" for t in page.text)
    assert any("已检索但未被模型引用" in t.value for t in page.text)
    assert not page.session_state["turns"][1].response.citations
    page.chat_input[0].set_value("公司产假有多少天？").run()
    last = page.session_state["turns"][-1].response
    assert last.status == "insufficient_evidence" and not last.citations
    assert len(last.retrieved_results) == 2
    final_chat = page.chat_message[-1]
    assert any("证据不足，无法确定" in item.value for item in final_chat.caption)
    assert all("已回答" not in item.value for item in final_chat.caption)
    assert [e.label for e in final_chat.expander] == ["查看全部检索结果"]
    assert sum("已检索，但不足以支持回答" in item.value for item in final_chat.text) == 2
    page.button[0].click().run()
    assert not page.session_state["turns"] and not page.chat_message


def test_key_missing_and_db_missing(browser, monkeypatch, tmp_path):
    page, calls = browser
    monkeypatch.delenv("DEEPSEEK_API_KEY")
    page.run()
    assert any("API Key 未配置" in item.value for item in page.warning)
    missing = tmp_path / "missing"
    monkeypatch.setenv("RAG_DENSE_PATH", str(missing))
    page.run()
    assert any("Qdrant 数据库不存在" in item.value for item in page.error)
    assert not missing.exists() and not calls


def test_no_evidence_and_timeout(browser, monkeypatch):
    page, calls = browser
    provider = web_app._resources().embedding(None)
    original = provider.info
    from dataclasses import replace

    provider.info = replace(original, embedding_space_id="b" * 64)
    page.run().chat_input[0].set_value("找不到的证据？").run()
    assert page.session_state["turns"][0].response.status == "no_evidence"
    assert not calls

    class Timeout:
        def __init__(self, config):
            pass

        def generate(self, messages):
            raise LLMTimeoutError("private diagnostic")

    provider.info = original
    monkeypatch.setattr(web_app, "DeepSeekProvider", Timeout)
    page.chat_input[0].set_value("年假？").run()
    assert any("请求超时" in item.value for item in page.error)
    assert page.session_state["turns"][-1].response is None


def test_dotenv_load_preserves_existing_key(tmp_path, monkeypatch):
    env_file = tmp_path / ".env"
    env_file.write_text("DEEPSEEK_API_KEY=file-test-value\n", encoding="utf-8")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "process-test-value")
    web_app._load_environment(env_file)
    assert web_app.os.environ["DEEPSEEK_API_KEY"] == "process-test-value"
    monkeypatch.delenv("DEEPSEEK_API_KEY")
    web_app._load_environment.clear(env_file)
    env_file.write_text("DEEPSEEK_API_KEY=\n", encoding="utf-8")
    web_app._load_environment(env_file, 1)
    assert "DEEPSEEK_API_KEY" not in web_app.os.environ
    env_file.write_text("DEEPSEEK_API_KEY=file-test-value\n", encoding="utf-8")
    web_app._load_environment(env_file, 2)
    assert web_app.os.environ["DEEPSEEK_API_KEY"] == "file-test-value"


def test_retrieval_modes_history_and_missing_index(browser, tmp_path, monkeypatch):
    page, calls = browser
    page.run().chat_input[0].set_value("leave").run()
    first = page.session_state["turns"][0].response
    assert first.retrieval.options.mode == RetrievalMode.DENSE
    page.selectbox(key="retrieval-mode").set_value(RetrievalMode.HYBRID).run()
    assert page.chat_input[0].disabled
    assert any("Sparse 索引尚未建立" in item.value for item in page.error)
    assert len(calls) == 1 and not (tmp_path / "sparse.sqlite3").exists()

    index = SparseIndex(tmp_path / "sparse.sqlite3")
    for name in ("policy.pdf", "apply.txt"):
        index.ingest_document(tmp_path / name, "phase5")

    class FakeScorer:
        config = RerankerConfig()

        def score_batch(self, query, passages):
            return [PairScore(10.0 if "notice" in text else 0.0, 10, 10) for text in passages]

    monkeypatch.setattr(web_app._resources(), "reranker", lambda *_: FakeScorer())
    class ValidReply:
        def __init__(self, config):
            pass

        def generate(self, messages):
            calls.append(messages)
            return LLMResponse("一条证据 [S1]", "fake", "fake-model", None, "stop")

    monkeypatch.setattr(web_app, "DeepSeekProvider", ValidReply)
    page.selectbox(key="retrieval-mode").set_value(RetrievalMode.HYBRID_RERANK).run()
    page.chat_input[0].set_value("leave").run()
    assert not page.exception and len(calls) == 2
    old, new = [turn.response for turn in page.session_state["turns"]]
    assert old == first
    assert new.retrieval.options.mode == RetrievalMode.HYBRID_RERANK
    assert new.citations[0].source_name == "apply.txt"
    old_table, new_table = [table.value for table in page.dataframe]
    assert old_table.iloc[0]["RRF"] == old_table.iloc[0]["Reranker logit"] == "N/A"
    assert new_table.iloc[0]["来源"] == "apply.txt" and new_table.iloc[0]["Context"] == "S1"
    assert new_table.iloc[0]["Reranker logit"] == "10.000000"


def test_concurrent_web_request_releases_store_before_generation(browser, monkeypatch):
    first_generating, release_first = Event(), Event()

    class BlockingLLM:
        def __init__(self, config):
            pass

        def generate(self, messages):
            payload = json.loads(messages[-1]["content"])
            if payload["question"] == "first request":
                first_generating.set()
                assert release_first.wait(10), "test did not release the first generation"
            assert payload["evidence"][0]["source_id"] == "S1"
            return LLMResponse("answer [S1]", "fake", "fake-model", None, "stop")

    monkeypatch.setattr(web_app, "DeepSeekProvider", BlockingLLM)

    def ask(question):
        with trace_scope("rag", knowledge_base_id="phase5", retrieval_mode="Dense") as trace:
            response = web_app._answer(question, "phase5", web_app.RetrievalOptions(), web_app.LLMConfig())
        return response, trace

    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(ask, "first request")
        try:
            assert first_generating.wait(5)
            second, second_trace = pool.submit(ask, "second request").result(timeout=5)
            assert not first.done()
        finally:
            release_first.set()
        first_response, first_trace = first.result(timeout=5)

    assert first_response.query != second.query
    assert first_trace.trace_id != second_trace.trace_id
    for response, trace in ((first_response, first_trace), (second, second_trace)):
        assert response.status == trace.final_status == "answered"
        citation, = response.citations
        assert citation.chunk_id == response.retrieved_results[0].chunk.chunk_id
        assert [item.stage_name for item in trace.stages] == [
            "retrieval", "dense_retrieval", "context_build", "llm_generation", "citation_validation",
        ]


@pytest.mark.parametrize("configured_v2", [False, True])
def test_auto_web_uses_live_index_checks_and_preserves_citations(browser, monkeypatch, tmp_path, configured_v2):
    from src.config import RouterPromptVersion
    from src.query_router import AUTO_ROUTE
    from test_query_routing import suggestion

    page, _ = browser
    calls = []
    version = RouterPromptVersion.V2 if configured_v2 else RouterPromptVersion.V1
    monkeypatch.delenv("RAG_ROUTER_PROMPT_VERSION", raising=False)
    if configured_v2:
        monkeypatch.setenv("RAG_ROUTER_PROMPT_VERSION", version)

    class Fake:
        def __init__(self, _config):
            pass

        def generate(self, messages):
            payload = json.loads(messages[-1]["content"])
            calls.append(payload)
            if "budgets" in payload:
                body = (suggestion(intent="conversational", retrieve=False, prompt_version=version)
                        if payload["question"] == "Hello!" else suggestion(mode="Hybrid", prompt_version=version))
                answer = json.dumps(body)
            else:
                answer = "answer [S1]"
            return LLMResponse(answer, "fake", "fake", {"total_tokens": 15}, "stop")

    monkeypatch.setattr(web_app, "DeepSeekProvider", Fake)
    page.run().chat_input[0].set_value("Manual leave").run()
    assert len(calls) == 1 and "evidence" in calls[0]
    page.selectbox(key="retrieval-mode").set_value(AUTO_ROUTE).run()
    page.chat_input[0].set_value("Hello!").run()
    greeting = page.session_state["turns"][-1]
    assert len(calls) == 2 and greeting.response.status == "conversational"
    assert [span.stage_name for span in greeting.trace.stages] == ["query_understanding", "query_routing"]
    assert greeting.trace.stages[0].metadata["prompt_version"] == version
    assert greeting.routing.analysis.information_need_count == (0 if configured_v2 else None)
    page.chat_input[0].set_value("Auto leave with no Sparse file").run()
    unavailable = page.session_state["turns"][-1]
    assert unavailable.routing.decision.decision_reason == "sparse_index_unavailable"
    index = SparseIndex(tmp_path / "sparse.sqlite3")
    index.ingest_document(tmp_path / "apply.txt", "phase5")
    page.chat_input[0].set_value("Auto leave with partial Sparse file").run()
    inconsistent = page.session_state["turns"][-1]
    assert not page.exception and len(calls) == 6
    assert inconsistent.routing.decision.decision_reason == "index_inconsistent"
    assert inconsistent.response.retrieval.options.mode is RetrievalMode.DENSE
    assert inconsistent.response.citations[0].chunk_id == inconsistent.response.retrieved_results[0].chunk.chunk_id
    assert [row["role"] for row in inconsistent.trace.usage] == ["router", "generator"]
    assert any(item.label == "查看自动路由" for item in page.expander)


def test_query_rewrite_checkbox_and_per_turn_diagnostics(browser, monkeypatch):
    from src.config import RouterPromptVersion
    from src.query_router import AUTO_ROUTE
    from test_query_rewriter import fixture_response
    from test_query_routing import suggestion

    page, _ = browser
    calls = []
    monkeypatch.delenv("RAG_QUERY_REWRITE_ENABLED", raising=False)
    monkeypatch.delenv("RAG_ROUTER_PROMPT_VERSION", raising=False)
    aux = "How do employees request annual holiday?"

    class Fake:
        def __init__(self, _config):
            pass

        def generate(self, messages):
            payload = json.loads(messages[-1]["content"])
            calls.append(payload)
            if "budgets" in payload:
                body = (suggestion(intent="conversational", retrieve=False, prompt_version=RouterPromptVersion.V1)
                        if payload["question"] == "Hello!" else
                        suggestion(prompt_version=RouterPromptVersion.V1, requires_rewrite=True))
                content = json.dumps(body)
            elif "max_queries" in payload:
                content = ("broken" if payload["question"] == "Bad rewrite" else
                           fixture_response((payload["question"], "en"), (aux, "en")))
            else:
                assert "How do employees request annual holiday?" not in messages[-1]["content"]
                content = "answer [S1]"
            return LLMResponse(content, "fake", "fake", {"total_tokens": 15}, "stop")

    monkeypatch.setattr(web_app, "DeepSeekProvider", Fake)
    page.run()
    assert page.checkbox(key="query-rewrite").disabled
    page.chat_input[0].set_value("Manual request").run()
    assert len(calls) == 1
    page.selectbox(key="retrieval-mode").set_value(AUTO_ROUTE).run()
    assert not page.checkbox(key="query-rewrite").value
    page.chat_input[0].set_value("Rewrite disabled").run()
    assert len(calls) == 3 and not page.session_state["turns"][-1].rewrite
    page.checkbox(key="query-rewrite").check().run()
    page.chat_input[0].set_value("How do I request annual leave?").run()
    successful = page.session_state["turns"][-1]
    assert successful.rewrite.applied and len(successful.multi_query.queries) == 2
    assert successful.rewrite.query_checks[0].reason == "duplicate_original"
    assert successful.multi_query.queries[0].query == successful.question
    assert successful.response.query == "How do I request annual leave?"
    assert successful.response.citations[0].chunk_id == successful.response.retrieved_results[0].chunk.chunk_id
    assert [row["role"] for row in successful.trace.usage] == ["router", "rewriter", "generator"]
    assert any(item.label == "查看查询改写与融合" for item in page.expander)
    page.chat_input[0].set_value("Bad rewrite").run()
    failure = page.session_state["turns"][-1]
    assert failure.rewrite.fallback_used and failure.multi_query is None
    assert failure.response.citations
    page.chat_input[0].set_value("Hello!").run()
    assert not page.exception and len(calls) == 10
    assert not page.session_state["turns"][-1].rewrite
    assert page.session_state["turns"][-3].multi_query.queries[1].query == aux


def test_query_decomposition_default_opt_in_and_web_api_parity(browser, monkeypatch):
    from src.config import RouterPromptVersion, load_config
    from src.query_router import AUTO_ROUTE
    from src.question_workflow import run_question
    from test_query_decomposition import ORIGINAL, answers, plan_payload
    from test_query_routing import suggestion

    page, _ = browser
    monkeypatch.delenv("RAG_QUERY_DECOMPOSITION_ENABLED", raising=False)
    monkeypatch.delenv("RAG_ROUTER_PROMPT_VERSION", raising=False)
    roles = []

    class Fake:
        def __init__(self, _config=None):
            pass

        def generate(self, messages):
            payload = json.loads(messages[-1]["content"])
            if "budgets" in payload:
                roles.append("router")
                body = suggestion(prompt_version=RouterPromptVersion.V1, requires_decomposition=True, requires_rewrite=True)
            elif "max_sub_questions" in payload:
                roles.append("decomposer")
                body = plan_payload()
            elif "sub_questions" in payload:
                roles.append("generator")
                body = answers("Leave policy [S1]", None)
            else:
                roles.append("generator")
                return LLMResponse("Unsplit [S1]", "fake", "fixture", None, "stop")
            return LLMResponse(json.dumps(body), "fake", "fixture", {"total_tokens": 15}, "stop")

    monkeypatch.setattr(web_app, "DeepSeekProvider", Fake)
    page.run()
    assert page.checkbox(key="query-decomposition").disabled
    assert not page.checkbox(key="query-decomposition").value
    page.chat_input[0].set_value("Manual leave").run()
    assert roles == ["generator"]
    page.selectbox(key="retrieval-mode").set_value(AUTO_ROUTE).run()
    page.checkbox(key="query-decomposition").check().run()
    page.checkbox(key="query-rewrite").check().run()
    page.chat_input[0].set_value(ORIGINAL).run()
    assert not page.exception and roles == ["generator", "router", "decomposer", "generator"]
    turn = page.session_state["turns"][-1]
    assert turn.response.status == "partial_evidence" and turn.rewrite is None
    assert any(item.label == "查看问题拆解与证据覆盖" for item in page.expander)
    assert any("partial_evidence" in item.value for item in page.caption)
    result = run_question(ORIGINAL, "phase5", Fake(), runtime=load_config("web"),
                          auto_route=True, decomposition_enabled=True, rewrite_enabled=True,
                          resources=web_app._resources(), operation_lock=web_app._database_lock())
    assert turn.response.answer == result.response.answer and turn.response.citations == result.response.citations
    assert turn.response.coverage == result.response.coverage and turn.response.context_sources == result.context_sources
    page.run()
    assert len(roles) == 7 and len(page.session_state["turns"]) == 2
