import json
from dataclasses import replace

import pytest

from src.config import RouterPromptVersion, load_config
from src.context_builder import ContextTokenBudget
from src.decomposition_rag import generate_decomposed_answer, prepare_decomposed_answer, retrieve_sub_questions
from src.llm import LLMResponseError, LLMTimeoutError
from src.multi_query_retrieval import MultiQueryBudgetError
from src.operations_loader import load_operations
from src.query_decomposer import decompose_query
from src.question_workflow import run_question
from src.retrieval_pipeline import RetrievalMode, RetrievalOptions, RetrievalPipeline
from src.vector_store import DataIntegrityError
from test_query_routing import RoutingLLM, suggestion
from test_retrieval_pipeline import FakeReranker, indexes
from test_web_app import browser


ORIGINAL = 'How do I request leave and report a lost laptop?'
CHILDREN = (("How do I request leave?", "request leave"),
            ("How do I report a lost laptop?", "report a lost laptop"))


def plan_payload(children=CHILDREN, kind="independent"):
    return {"plan_type": kind, "decomposition_reason": "Separate lookup needs",
            "sub_questions": [{"sub_question_id": f"Q{index}", "question": text,
                               "information_need": need, "depends_on": []}
                              for index, (text, need) in enumerate(children, 1)]}


def answers(*texts):
    return {"answers": [{"sub_question_id": f"Q{index}", "answer": text}
                        for index, text in enumerate(texts, 1)]}


def test_excerpts_preserve_anchors_and_original():
    original = 'How do I give ACME 3 days notice next week without email, and who approves "Field Team" leave?'
    children = (("How do I give ACME 3 days notice next week without email?", "ACME 3 days notice next week without email"),
                ('Who approves "Field Team" leave?', '"Field Team" leave'))
    provider = RoutingLLM(plan_payload(children))
    result = decompose_query(original, provider, expected_need_count=2)
    assert result.applied and result.original_query == original
    assert [row.sub_question_id for row in result.sub_questions] == ["Q1", "Q2"]
    assert result.usage["total_tokens"] == 35 and result.latency >= 0
    assert provider.questions == [original]
    for changed in ("3 days", "next week", "ACME", "without"):
        invalid = ((children[0][0].replace(changed, ""), children[0][1]), children[1])
        assert decompose_query(original, RoutingLLM(plan_payload(invalid))).fallback_reason == "decomposition_constraints_changed"


@pytest.mark.parametrize(("payload", "reason"), [
    ("not JSON", "decomposition_invalid"),
    (plan_payload((), "single"), "decomposition_not_needed"),
    (plan_payload((), "dependent"), "decomposition_dependency"),
    (plan_payload((("", "request leave"), CHILDREN[1])), "decomposition_invalid"),
    (plan_payload((CHILDREN[0], CHILDREN[0])), "decomposition_invalid"),
    (plan_payload(CHILDREN * 2), "decomposition_invalid"),
    (plan_payload((CHILDREN[0], ("Who approves it?", "unasked need"))), "decomposition_coverage_mismatch"),
    (plan_payload((CHILDREN[0], ("What did the previous answer indicate?", CHILDREN[1][1]))), "decomposition_dependency"),
    (plan_payload((CHILDREN[0], ("What does invented.md say?", CHILDREN[1][1]))), "decomposition_constraints_changed"),
    (LLMTimeoutError("fake timeout"), "decomposition_api_failure"),
])
def test_unsafe_plans_fall_back(payload, reason):
    result = decompose_query(ORIGINAL, RoutingLLM(payload))
    assert result.fallback_reason == reason
    assert not result.applied and result.fallback_used and not result.sub_questions


def test_duplicate_ids_declared_dependencies_and_known_need_count():
    for field, value, reason in (
        ("sub_question_id", "Q1", "decomposition_invalid"),
        ("depends_on", ["Q1"], "decomposition_dependency"),
    ):
        payload = plan_payload()
        payload["sub_questions"][1][field] = value
        assert decompose_query(ORIGINAL, RoutingLLM(payload)).fallback_reason == reason
    provider = RoutingLLM(plan_payload())
    assert decompose_query(ORIGINAL, provider, expected_need_count=3).fallback_reason == "decomposition_coverage_mismatch"
    assert decompose_query(ORIGINAL, provider, expected_need_count=4).llm_calls == 0
    assert decompose_query(ORIGINAL, provider, expected_need_count=1).llm_calls == 0
    assert provider.questions == [ORIGINAL]


@pytest.mark.parametrize(("original", "children", "excerpts"), [
    ("在家访问公司内部系统时，要使用什么网络和认证方式？",
     (("远程办公 网络", "远程接入所需网络"), ("远程办公 登录认证", "安全验证方式")),
     ("什么网络", "认证方式")),
    ("銀行口座変更の締切と、出張領収書の提出期限を教えてください。",
     (("銀行口座変更の締切を教えてください。", "給与振込先の変更期日"),
      ("出張領収書の提出期限", "出張精算の締切日")),
     ("銀行口座変更の締切", "出張領収書の提出期限")),
    (ORIGINAL, (("leave request", "time off procedure"), ("lost laptop reporting", "device incident reporting")),
     ("request leave", "report a lost laptop")),
])
def test_source_excerpt_is_separate_from_semantic_label(original, children, excerpts):
    payload = plan_payload(children)
    for row, excerpt in zip(payload["sub_questions"], excerpts, strict=True):
        row["source_excerpt"] = excerpt
    result = decompose_query(original, RoutingLLM(payload))
    assert result.applied
    assert [row.source_excerpt for row in result.sub_questions] == list(excerpts)
    payload["sub_questions"][1]["source_excerpt"] = excerpts[0]
    assert decompose_query(original, RoutingLLM(payload)).fallback_reason == "decomposition_coverage_mismatch"


def test_comparison_summary_must_cite_current_sources(indexes):
    provider, store, _ = indexes
    plan = decompose_query(ORIGINAL, RoutingLLM(plan_payload()))
    run = retrieve_sub_questions(RetrievalPipeline(provider, store, RetrievalOptions()), plan, "main")
    prepared = prepare_decomposed_answer(plan, "main", run, max_context_chars=3000)
    reply = answers("First process [S1]", "Second process [S2]")
    reply["comparison_summary"] = "The procedures differ [S1][S2]."
    response = generate_decomposed_answer(prepared, RoutingLLM(reply))
    assert response.status == "answered" and reply["comparison_summary"] in response.answer
    reply["comparison_summary"] = "Fabricated comparison [S999]."
    response = generate_decomposed_answer(prepared, RoutingLLM(reply))
    assert response.status == "invalid_citation" and response.invalid_source_ids == ["S999"]
    assert "Fabricated" not in response.answer


def test_bounded_fusion_and_ranked_coverage(indexes, monkeypatch):
    provider, store, _ = indexes
    pipeline = RetrievalPipeline(provider, store, RetrievalOptions(RetrievalMode.DENSE_RERANK, final_top_k=2),
                                 scorer=FakeReranker())
    first, second = pipeline._gather("leave", "main", 2, 0)
    calls = []

    def gather(query, kb, dense_depth, sparse_depth, sparse):
        calls.append((query, dense_depth))
        return [second] if query == CHILDREN[1][0] else [first, second]

    monkeypatch.setattr(pipeline, "_gather", gather)
    plan = decompose_query(ORIGINAL, RoutingLLM(plan_payload()))
    with pytest.raises(MultiQueryBudgetError):
        retrieve_sub_questions(pipeline, plan, "main", candidate_budget=2)
    assert not calls
    run = retrieve_sub_questions(pipeline, plan, "main", candidate_budget=6)
    assert calls == [(ORIGINAL, 2), (CHILDREN[0][0], 2), (CHILDREN[1][0], 2)]
    assert len(run.fused) == 2 and run.retrieval.rerank_seconds is not None
    assert run.retrieval.results == [first, second]
    prepared = prepare_decomposed_answer(plan, "main", run, max_context_chars=3000)
    assert prepared.coverage[1].context_source_ids == ("S2",)
    mismatched = replace(second, document_instance_id="wrong-version")
    monkeypatch.setattr(pipeline, "_gather", lambda q, *_: [mismatched] if q == CHILDREN[1][0] else [second])
    with pytest.raises(DataIntegrityError):
        retrieve_sub_questions(pipeline, plan, "main", candidate_budget=6)


@pytest.mark.parametrize(("texts", "status", "count"), [
    (("Leave requires notice [S1]", "Report to security [S2]"), "answered", 2),
    (("Leave requires notice [S1]", None), "partial_evidence", 1),
    ((None, None), "insufficient_evidence", 0),
    (("invalid [S999] [S1]", "Report to security [S2]"), "invalid_citation", 0),
    (("factual assertion", None), "no_citation", 0),
])
def test_unified_generation_and_citation_mapping(indexes, texts, status, count):
    provider, store, _ = indexes
    plan = decompose_query(ORIGINAL, RoutingLLM(plan_payload()))
    run = retrieve_sub_questions(RetrievalPipeline(provider, store, RetrievalOptions()), plan, "main")
    prepared = prepare_decomposed_answer(plan, "main", run, max_context_chars=3000)
    generator = RoutingLLM(answers(*texts))
    response = generate_decomposed_answer(prepared, generator)
    assert generator.questions == [ORIGINAL]
    assert response.status == status and len(response.citations) == count
    for citation in response.citations:
        hit = response.context_sources[citation.source_id]
        assert (citation.document_instance_id, citation.page_number, citation.start_offset, citation.end_offset) == (
            hit.document_instance_id, hit.chunk.page_number, hit.chunk.start_offset, hit.chunk.end_offset)
    assert "S999" not in response.answer
    if status == "partial_evidence":
        assert response.coverage[1].answer_status == "insufficient_evidence"
        assert "Q2 · report a lost laptop\n证据不足" in response.answer
    with pytest.raises(LLMResponseError):
        generate_decomposed_answer(prepared, RoutingLLM(answers("only one row")))


def test_empty_or_over_budget_inputs_do_not_call_generator(indexes, monkeypatch):
    provider, store, _ = indexes
    plan = decompose_query(ORIGINAL, RoutingLLM(plan_payload()))
    pipeline = RetrievalPipeline(provider, store, RetrievalOptions())
    run = retrieve_sub_questions(pipeline, plan, "main")
    generator = RoutingLLM(AssertionError("must not generate"))
    budget = ContextTokenBudget(3, len)
    prepared = prepare_decomposed_answer(plan, "main", run, max_context_chars=3000, token_budget=budget)
    assert generate_decomposed_answer(prepared, generator).status == "insufficient_evidence"
    monkeypatch.setattr(pipeline, "_gather", lambda *_: [])
    run = retrieve_sub_questions(pipeline, plan, "main")
    prepared = prepare_decomposed_answer(plan, "main", run, max_context_chars=3000)
    assert generate_decomposed_answer(prepared, generator).status == "no_evidence"
    assert not generator.questions


def test_context_can_skip_a_long_chunk_and_cite_the_actual_admitted_chunk(indexes):
    provider, store, _ = indexes
    plan = decompose_query(ORIGINAL, RoutingLLM(plan_payload()))
    run = retrieve_sub_questions(RetrievalPipeline(provider, store, RetrievalOptions()), plan, "main")
    first, second = run.retrieval.results
    long_text = "long text " * 300
    long_chunk = replace(first.chunk, text=long_text, char_count=len(long_text),
                         end_offset=first.chunk.start_offset + len(long_text))
    run = replace(run, retrieval=replace(run.retrieval, results=[replace(first, chunk=long_chunk), second]))
    budget = ContextTokenBudget(1000, len)
    prepared = prepare_decomposed_answer(plan, "main", run, max_context_chars=1000, token_budget=budget)
    assert prepared.answer.sources == {"S1": second}

    class Generator(RoutingLLM):
        def generate(self, messages):
            assert len(messages[-1]["content"]) <= 1000
            return super().generate(messages)

    result = generate_decomposed_answer(prepared, Generator(answers("One supported part [S1]", None)))
    assert result.citations[0].chunk_id == second.chunk.chunk_id
    assert result.retrieved_results[0].chunk.chunk_id == first.chunk.chunk_id


def test_original_and_three_children_share_one_hybrid_index_check(indexes):
    from src.resource_diagnostics import capture_resources

    provider, store, sparse = indexes
    original = "When to request leave, where to report a laptop, and who approves travel?"
    needs = (("When to request leave?", "request leave"), ("Where to report a laptop?", "report a laptop"),
             ("Who approves travel?", "approves travel"))
    plan = decompose_query(original, RoutingLLM(plan_payload(needs)), expected_need_count=3)
    pipeline = RetrievalPipeline(provider, store, RetrievalOptions(RetrievalMode.HYBRID_RERANK, final_top_k=2),
                                 sparse_path=sparse.path, scorer=FakeReranker())
    with capture_resources() as stats:
        run = retrieve_sub_questions(pipeline, plan, "main", candidate_budget=8)
    assert stats.consistency_checks == 1
    assert [row.query for row in run.queries] == [original, *(item[0] for item in needs)]
    assert sum(row.dense_limit + row.sparse_limit for row in run.queries) == 8
    assert len(run.fused) <= 8 and len(run.retrieval.results) <= 2 and run.retrieval.rerank_seconds is not None


def test_public_workflow_prefers_decomposition_and_persists_safe_trace(browser, tmp_path):
    from web_app import _resources

    runtime = load_config("web", router_prompt_version=RouterPromptVersion.V1,
                          observability_path=tmp_path / "operations.sqlite3", observability_enabled=True)
    router = suggestion(prompt_version=RouterPromptVersion.V1, requires_decomposition=True, requires_rewrite=True)

    class Planner(RoutingLLM):
        def generate(self, messages):
            payload = json.loads(messages[-1]["content"])
            self.value = router if "budgets" in payload else plan_payload()
            return super().generate(messages)

    generator = RoutingLLM(answers("Verified leave [S1]", None))
    planner = Planner(None)
    result = run_question(ORIGINAL, "phase5", generator, runtime=runtime, planner=planner, auto_route=True,
                          rewrite_enabled=True, decomposition_enabled=True, resources=_resources())
    assert result.response.status == "partial_evidence" and result.context_sources
    assert result.diagnostics.planning_strategy == "decomposition_over_rewrite" and result.diagnostics.rewrite is None
    assert len(planner.questions) == 2 and len(generator.questions) == 1
    assert [row["role"] for row in result.usage] == ["router", "decomposer", "generator"]
    reports, skipped = load_operations(runtime.observability.path)
    assert not skipped
    assert reports[0]["trace_id"] == result.trace_id and reports[0]["final_status"] == "partial_evidence"
    payload = json.dumps(reports, ensure_ascii=False)
    assert "sub_question_retrieval" in payload and "evidence_coverage" in payload and "query_decomposition" in payload
    assert ORIGINAL not in payload and CHILDREN[0][0] not in payload


@pytest.mark.parametrize(("invalid", "budget", "reason"), [
    (True, 20, "decomposition_invalid"),
    (False, 2, "multi_query_over_budget"),
])
def test_public_workflow_fallback_runs_only_original(browser, invalid, budget, reason, monkeypatch):
    from web_app import _resources

    runtime = load_config("web", router_prompt_version=RouterPromptVersion.V1, observability_enabled=False)
    router = suggestion(prompt_version=RouterPromptVersion.V1, requires_decomposition=True, requires_rewrite=True, final=2)

    class Planner(RoutingLLM):
        def generate(self, messages):
            payload = json.loads(messages[-1]["content"])
            self.value = router if "budgets" in payload else "broken" if invalid else plan_payload()
            return super().generate(messages)

    calls = []
    actual = RetrievalPipeline._gather

    def gather(pipeline, query, *args):
        calls.append(query)
        return actual(pipeline, query, *args)

    monkeypatch.setattr(RetrievalPipeline, "_gather", gather)
    generator = RoutingLLM("Verified [S1]")
    result = run_question(ORIGINAL, "phase5", generator, runtime=runtime, planner=Planner(None), auto_route=True,
                          retrieval=RetrievalOptions(final_top_k=2), rewrite_enabled=True,
                          decomposition_enabled=True, candidate_budget=budget, resources=_resources())
    assert calls == [ORIGINAL] and generator.questions == [ORIGINAL]
    assert result.diagnostics.decomposition.fallback_reason == reason
    assert result.diagnostics.rewrite is None and result.response.status == "answered"
