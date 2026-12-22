import json

import pytest

from src.llm import LLMResponse, LLMTimeoutError
from src.observability import trace_scope
from src.operations_loader import load_operations
from src.query_rewriter import rewrite_query


def fixture_response(*queries, kind="keywords"):
    return json.dumps({"rewrite_type": kind, "rewrite_reason": "fake",
                       "rewritten_queries": [{"query": query, "language": language}
                                              for query, language in queries]}, ensure_ascii=False)


class Probe:
    def __init__(self, value):
        self.value = value
        self.calls = []

    def generate(self, messages):
        self.calls.append(json.loads(messages[-1]["content"]))
        if isinstance(self.value, Exception):
            raise self.value
        return LLMResponse(self.value, "fake", "fake", {"input_tokens": 9, "output_tokens": 5,
                                                     "total_tokens": 14}, "stop")


@pytest.mark.parametrize(("query", "language", "aux"), [
    ("年假可以咋申请？", "zh", "带薪年假申请流程"),
    ("What's the leave process?", "en", "How is leave requested?"),
    ("休暇はどう申請しますか。", "ja", "休暇申請の手続きは何ですか。"),
])
def test_original_and_valid_rewrites(query, language, aux):
    probe = Probe(fixture_response((aux, language)))
    result = rewrite_query(query, probe, source_language=language)
    assert result.applied and not result.fallback_used and result.original_query == query
    assert result.rewritten_queries == (aux,) and len(probe.calls) == result.llm_calls == 1
    assert result.usage["total_tokens"] == 14


def test_cross_language_requires_trusted_target_metadata():
    query = "What is the leave deadline?"
    probe = Probe(fixture_response(("休假截止日期是什么时候？", "zh"), kind="cross_language"))
    assert rewrite_query(query, probe, source_language="en").fallback_used
    allowed = rewrite_query(query, probe, source_language="en", corpus_languages=("ja", "zh"))
    assert allowed.applied and probe.calls[-1]["corpus_languages"] == ["ja", "zh"]
    mislabeled = Probe(fixture_response(("休假截止日期是什么时候？", "en")))
    assert rewrite_query(query, mislabeled, source_language="en").fallback_used


@pytest.mark.parametrize("output", [
    "not-json", fixture_response(), fixture_response((" ", "en")),
    fixture_response(("Leave policy?", "en")),
    fixture_response(("a", "en"), ("b", "en"), ("c", "en")),
    '{"rewrite_type":"keywords","rewrite_reason":"fake","rewritten_queries":"bad"}',
    '{"rewrite_type":"keywords","rewritten_queries":[]}',
    " " * 4097,
    fixture_response(("x" * 257, "en")),
    LLMTimeoutError("secret details"),
])
def test_invalid_or_failed_rewrites_fall_back_once(output):
    probe = Probe(output)
    result = rewrite_query("Leave policy?", probe, source_language="en")
    assert not result.applied and result.fallback_used and result.original_query == "Leave policy?"
    assert not result.rewritten_queries and len(probe.calls) == 1
    assert "secret details" not in repr(result)


@pytest.mark.parametrize(("first", "reason"), [
    (("Leave policy?", "en"), "duplicate_original"),
    ((" ", "en"), "invalid_query_text"),
    (("x" * 257, "en"), "query_too_long"),
    (("leave policy for 10 days", "en"), "number_or_time_changed"),
])
def test_reject_one_suggestion_and_keep_other(first, reason):
    query = "Leave policy?"
    result = rewrite_query(query, Probe(fixture_response(first, ("employee leave rules", "en"))),
                           source_language="en")
    assert result.original_query == query and result.rewritten_queries == ("employee leave rules",)
    assert result.applied and not result.fallback_used
    assert [(check.position, check.accepted, check.reason) for check in result.query_checks] == [
        (1, False, reason), (2, True, "validated"),
    ]


def test_deduplicates_auxiliary_and_keeps_first_valid():
    result = rewrite_query("Leave policy?", Probe(fixture_response(("application deadline", "en"),
                           ("Application deadline !", "en"))), source_language="en")
    assert result.rewritten_queries == ("application deadline",)
    assert [(check.accepted, check.reason) for check in result.query_checks] == [
        (True, "validated"), (False, "duplicate_auxiliary"),
    ]


def test_no_usable_queries_and_negation_stays_protected():
    query = "Which policy does not apply to leave?"
    bad = ("Which policy applies to leave?", "en")
    result = rewrite_query(query, Probe(fixture_response((query, "en"), bad)), source_language="en")
    assert result.fallback_used and result.fallback_reason == "rewrite_no_usable_queries"
    assert [check.reason for check in result.query_checks] == ["duplicate_original", "negation_changed"]
    assert not result.rewritten_queries
    valid = ("Which rule does not apply to leave?", "en")
    result = rewrite_query(query, Probe(fixture_response(bad, valid)), source_language="en")
    assert result.rewritten_queries == (valid[0],) and result.query_checks[0].reason == "negation_changed"


def test_request_over_budget_cannot_salvage_valid_entries():
    result = rewrite_query("Leave policy?", Probe(fixture_response(("staff leave rules", "en"),
                           ("paid leave rules", "en"), ("extra", "en"))), source_language="en")
    assert result.fallback_used and result.fallback_reason == "rewrite_invalid_or_over_budget"
    assert not result.rewritten_queries and not result.query_checks


@pytest.mark.parametrize("altered", [
    "Which HR-123 policy does not apply to 15 requests next year?",
    "Which HR-124 policy does not apply to 12 requests next year?",
    "Which HR-123 policy does not apply to 12 requests this year?",
    "Which HR-123 policy applies to 12 requests next year?",
    "Which HR-123 policy for Alice Smith does not apply to 12 requests next year?",
])
def test_invariant_anchors_reject_mutations(altered):
    original = "Which HR-123 rule does not apply to 12 requests next year?"
    assert rewrite_query(original, Probe(fixture_response((altered, "en"))), source_language="en").fallback_used
    preserved = "Which HR-123 policy does not apply to 12 requests next year?"
    assert rewrite_query(original, Probe(fixture_response((preserved, "en"))), source_language="en").applied


@pytest.mark.parametrize(("original", "altered", "language"), [
    ("周一可以提交申请吗？", "周二的申请提交规则", "zh"),
    ("一年可以休三天吗？", "一年可休两天的政策", "zh"),
    ("Does leave expire on 2026-03-31?", "Does leave expire on 2026-03-30?", "en"),
    ("Can I submit the form by Friday?", "Policy for submitting the form by Tuesday", "en"),
])
def test_calendar_and_date_changes_rejected(original, altered, language):
    probe = Probe(fixture_response((altered, language)))
    assert rewrite_query(original, probe, source_language=language).fallback_used


def test_blank_input_no_network_and_trace_no_query_text(tmp_path, monkeypatch):
    monkeypatch.setenv("RAG_OBSERVABILITY_DB", str(tmp_path / "trace.sqlite3"))
    monkeypatch.setenv("RAG_OBSERVABILITY_ENABLED", "1")
    probe = Probe(fixture_response(("secret original evidence query", "en"),
                                   ("private rewritten evidence query", "en")))
    blank = rewrite_query("  ", probe)
    assert blank.fallback_used and not probe.calls
    with trace_scope("rag"):
        assert rewrite_query("secret original evidence query", probe, source_language="en").applied
    path = tmp_path / "trace.sqlite3"
    traces, _ = load_operations(path)
    trace, = traces
    assert [entry["stage_name"] for entry in trace["stages"]] == ["query_rewrite", "llm_rewrite"]
    assert trace["stages"][0]["metadata"]["rewrite_count"] == 1
    assert trace["stages"][0]["metadata"]["rewrite_item_1"] == "rejected:duplicate_original"
    assert trace["stages"][0]["metadata"]["rewrite_item_2"] == "accepted:validated"
    assert trace["usage"][0]["role"] == "rewriter" and trace["usage"][0]["total_tokens"] == 14
    assert b"private rewritten evidence query" not in path.read_bytes()
    assert b"secret original evidence query" not in path.read_bytes()
