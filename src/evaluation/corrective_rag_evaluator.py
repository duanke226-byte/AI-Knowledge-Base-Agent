"""Compare retrieval paths with real local models and scripted, label-free LLM fixtures."""

import argparse
import json
import re
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from time import perf_counter
from uuid import uuid4

from ..adaptive_retrieval import RetrievalBudget
from ..answer_validator import SYSTEM_PROMPT as VALIDATOR_PROMPT
from ..config import ROOT, use_runtime_config
from ..evidence_evaluator import SYSTEM_PROMPT as EVIDENCE_PROMPT
from ..llm import LLMResponse
from ..observability import trace_scope
from ..question_workflow import run_question
from ..rag import citation_source_ids
from ..retrieval_pipeline import RetrievalMode, RetrievalOptions
from .adaptive_retrieval_evaluator import FixtureLLM, _sources, _summary, run_on_corpora
from .metrics import recall_at_k, reciprocal_rank

# These concept rules are fixtures for the fake model. They never enter the runtime policy.
CONCEPTS = (
    (r"carryover|carry forward|结转", r"结转|carry.over|carry.forward"),
    (r"fruit trees|spring frost", r"prune.{0,50}branches"),
    (r"badge|门禁卡", r"pick up.{0,45}badge|领取门禁卡"),
    (r"补发费用|replacement fee", r"补发.{0,12}元|replacement fee.{0,12}[$€]"),
    (r"shuttle|シャトル", r"土曜・日曜ともに\d+時|weekend.{0,20}\d"),
    (r"QTX-417", r"QTX-417"),
    (r"laptop.{0,30}report|report.{0,30}laptop", r"report company laptop damage"),
    (r"damage.{0,80}claim|claim.{0,80}damage", r"attach damage photographs"),
    (r"产假|maternity|爬虫類|pet insurance", r"maternity leave.{0,20}\d|产假.{0,12}\d|爬虫類.{0,15}補償"),
)


def _needs(question, evidence):
    pairs = [(trigger, marker) for trigger, marker in CONCEPTS if re.search(trigger, question, re.I)]
    if not pairs:
        words = set(re.findall(r"\b[a-z]{5,}\b", question.casefold()))
        tokens = [entry for entry in evidence if len(words & set(re.findall(r"\b[a-z]{5,}\b",
                                                                            entry["text"].casefold()))) >= 2]
        return [(question[:160], tokens[:1])]
    return [(re.search(trigger, question, re.I)[0], [entry for entry in evidence if re.search(marker, entry["text"], re.I)])
            for trigger, marker in pairs]


class CorrectiveFixture(FixtureLLM):
    def generate(self, messages):
        body = json.loads(messages[-1]["content"])
        if "budgets" in body:
            return super().generate(messages)
        evidence = body["evidence"]
        prompt = messages[0]["content"]
        needs = _needs(body["question"], evidence)
        if prompt == EVIDENCE_PROMPT:
            content = {"needs": [{"need": need, "status": "supported" if hits else "missing",
                                  "source_ids": [hits[0]["source_id"]] if hits else []} for need, hits in needs],
                       "recommended_action": "expand_candidates", "reason": "Scripted concept matching"}
        elif prompt == VALIDATOR_PROMPT:
            by_id = {entry["source_id"]: entry["text"].strip() for entry in evidence}
            units = []
            for row in body["units"]:
                ids = citation_source_ids(row["text"])
                supported = len(ids) == 1 and row["text"] == f"{by_id.get(ids[0])} [{ids[0]}]"
                units.append({"id": row["id"], "status": "supported" if supported else "unsupported",
                              "source_ids": ids if supported else []})
            content = {"units": units, "complete": all(hits for _, hits in needs),
                       "unresolved_conflict": False, "reason": "Exact fixture quotation check"}
        else:
            hits = {rows[0]["source_id"]: rows[0] for _, rows in needs if rows}
            answer = "\n\n".join(f"{row['text'].strip()} [{key}]" for key, row in hits.items())
            return LLMResponse(answer or "INSUFFICIENT_EVIDENCE", "fake", "corrective-fixture", None, "stop")
        return LLMResponse(json.dumps(content, ensure_ascii=False), "fake", "corrective-fixture", None, "stop")


def _measure(case, group, runtime, kb, resources):
    fixture = CorrectiveFixture()
    mode = RetrievalMode.DENSE_RERANK if group == "A" else RetrievalMode.DENSE
    options = RetrievalOptions(mode, dense_candidate_k=20, final_top_k=5)
    budget = RetrievalBudget()
    started = perf_counter()
    with use_runtime_config(runtime), trace_scope("rag", knowledge_base_id=kb) as trace:
        result = run_question(case.question, kb, fixture, runtime=runtime, planner=fixture, resources=resources,
                              retrieval=options, auto_route=group != "A", adaptive_enabled=group == "B",
                              corrective_enabled=group == "C", rewrite_enabled=False, decomposition_enabled=False,
                              adaptive_budget=budget)
    elapsed = perf_counter() - started
    response, adaptive = result.response, result.diagnostics.adaptive
    corrective = result.diagnostics.corrective
    run = response.retrieval
    ranked = _sources(run.results)
    initial = _sources(adaptive.initial_ranked) if adaptive else ranked
    candidates = _sources(item.hit for item in run.candidates)
    calls = sum(s.stage_name in {"dense_retrieval", "sparse_retrieval"} for s in trace.stages)
    reranks = [s for s in trace.stages if s.stage_name == "reranking"]
    slots = budget.slots - adaptive.diagnostics.remaining_budget.slots if adaptive else 20
    pairs = (budget.rerank_pairs - adaptive.diagnostics.remaining_budget.rerank_pairs if adaptive else
             sum(s.metadata["candidate_count"] for s in reranks))
    role_counts = Counter(row["role"] for row in result.usage)
    labels = case.relevant_sources
    validation = corrective.validation if corrective else None
    expected_partial = "补发费用" in case.question
    refusal = response.status in {"no_evidence", "insufficient_evidence"}
    return {**asdict(case), "ranked_sources": ranked, "candidate_sources": candidates,
            "context_sources": _sources(result.context_sources.values()), "status": response.status,
            "recall_at_5": recall_at_k(ranked, labels, 5), "mrr_at_5": reciprocal_rank(ranked, labels, 5),
            "candidate_recall": recall_at_k(candidates, labels, max(1, len(candidates))),
            "initial_recall_at_5": recall_at_k(initial, labels, 5),
            "actions": [item.action for item in adaptive.executed_actions] if adaptive else [],
            "termination": adaptive.termination_reason if adaptive else None,
            "extra_search": bool(adaptive and calls > budget.calls - adaptive.initial_diagnostics.remaining_budget.calls),
            "retrieval_calls": calls, "reranking_runs": len(reranks), "rerank_pairs": pairs, "candidate_slots": slots,
            "assessment": corrective.final_assessment.evidence_status if corrective else None,
            "validation": validation.status if validation else None,
            "valid_citations": sum(citation.source_id in result.context_sources and
                                   citation.chunk_id == result.context_sources[citation.source_id].chunk.chunk_id
                                   for citation in response.citations),
            "citations": len(response.citations),
            "partial_correct": response.status == "partial_evidence" if expected_partial else None,
            "refusal_correct": refusal if not labels else None,
            "model_calls": dict(role_counts), "tokens": None, "model_usage": result.usage,
            "budget_ok": (calls <= budget.calls and slots <= budget.slots and pairs <= budget.rerank_pairs
                          and role_counts["evidence_evaluator"] <= 3 and role_counts["answer_validator"] <= 1
                          and role_counts["generator"] <= 1),
            "local_seconds": elapsed}


def _run(dataset, runtime, kb, resources):
    output = {}
    for group in ("A", "B", "C"):
        rows = [_measure(case, group, runtime, kb, resources) for case in dataset.cases]
        summary = _summary(rows)
        summary.update(assessments=Counter(row["assessment"] or "not_run" for row in rows),
                       validations=Counter(row["validation"] or "not_run" for row in rows),
                       refused_correctly=sum(row["refusal_correct"] is True for row in rows),
                       no_evidence_cases=sum(row["refusal_correct"] is not None for row in rows),
                       partial_correct=sum(row["partial_correct"] is True for row in rows),
                       partial_cases=sum(row["partial_correct"] is not None for row in rows),
                       valid_citations=sum(row["valid_citations"] for row in rows),
                       citations=sum(row["citations"] for row in rows),
                       model_calls=dict(Counter(role for row in rows for role, count in row["model_calls"].items()
                                                for _ in range(count))), tokens=None)
        output[group] = {"summary": summary, "cases": rows}
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index-run", type=Path, required=True)
    arguments = parser.parse_args()
    report = run_on_corpora(arguments.index_run, _run)
    report["model_fixture"] = "case-independent concept and exact quotation rules, no labels supplied"
    output = ROOT / "data" / "corrective-rag-evaluation" / ("run-" + uuid4().hex)
    output.mkdir(parents=True)
    (output / "corrective_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False),
                                                  encoding="utf-8")
    lines = ["# Phase 9.5 离线检索对照", "", "真实本地检索，Fake LLM 仅验证执行机制。", ""]
    for dataset, groups in report["datasets"].items():
        lines += [f"## {dataset}", ""]
        for group, value in groups.items():
            lines += [f"### {group}", "", *[f"- {key} {item}" for key, item in value["summary"].items()], ""]
    (output / "corrective_report.md").write_text("\n".join(lines), encoding="utf-8")
    print(output, flush=True)


if __name__ == "__main__":
    main()
