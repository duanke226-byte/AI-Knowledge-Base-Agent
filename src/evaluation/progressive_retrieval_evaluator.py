"""Compare Progressive Retrieval to three controls with local retrieval and Fake LLMs."""

import argparse
import hashlib
import json
from collections import Counter
from dataclasses import asdict, replace
from functools import partial
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory
from uuid import uuid4

from ..adaptive_retrieval import RetrievalBudget
from ..config import ROOT, load_config
from ..context_builder import ContextTokenBudget, build_context
from ..observability import trace_scope
from ..question_workflow import run_question
from ..resources import ResourceManager
from ..retrieval_pipeline import RetrievalMode, RetrievalOptions
from .adaptive_retrieval_evaluator import run_on_corpora
from .corrective_rag_evaluator import CorrectiveFixture
from .metrics import recall_at_k
from .v11_quality_evaluator import FINAL_K, ScriptedProvider, build_corpus, load_frozen, score

GROUPS = {"A": "Dense", "B": "Dense + Reranker", "C": "Agentic Auto", "D": "Progressive Retrieval"}
HISTORICAL = {"en-05", "initial-miss"}
LIMITS = RetrievalBudget()
CONTEXT_CHARS = 12_000
CONTEXT_TOKENS = 2048
POLICY_FILES = (
    "src/question_workflow.py", "src/adaptive_retrieval.py", "src/corrective_rag.py",
    "src/retrieval_pipeline.py", "src/query_router.py", "src/agent_orchestrator.py",
    "src/evaluation/v11_quality_evaluator.py", "src/evaluation/progressive_retrieval_evaluator.py",
)


def _policy():
    return {"groups": GROUPS, "budget": asdict(LIMITS), "top_k": FINAL_K,
            "context_chars": CONTEXT_CHARS, "context_tokens": CONTEXT_TOKENS,
            "source_hashes": {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in POLICY_FILES}}


def _measure(question, group, runtime, kb, resources, fixture, *, high_reliability):
    options = RetrievalOptions(RetrievalMode.DENSE_RERANK if group == "B" else RetrievalMode.DENSE,
                               final_top_k=FINAL_K)
    with trace_scope("rag", knowledge_base_id=kb, retrieval_mode=GROUPS[group]) as trace:
        run = run_question(question, kb, fixture, runtime=runtime, resources=resources, retrieval=options,
                           agentic_auto=group == "C", progressive_retrieval=group == "D",
                           fixed_final_top_k=group == "C", adaptive_budget=LIMITS, high_reliability=high_reliability)
    adaptive = run.diagnostics.adaptive
    counts = Counter(call["role"] for call in run.usage)
    calls = sum(s.stage_name in {"dense_retrieval", "sparse_retrieval"} for s in trace.stages)
    reranks = [s for s in trace.stages if s.stage_name == "reranking"]
    initial = adaptive.initial_ranked if adaptive else tuple(run.response.retrieved_results)
    initial_calls = LIMITS.calls - adaptive.initial_diagnostics.remaining_budget.calls if adaptive else calls
    remaining = adaptive.diagnostics.remaining_budget if adaptive else None
    corrective = run.diagnostics.corrective
    reserved = run.diagnostics.progressive_budget or LIMITS
    pairs = LIMITS.rerank_pairs - remaining.rerank_pairs if remaining else sum(
        s.metadata["candidate_count"] for s in reranks)
    slots = LIMITS.slots - remaining.slots if remaining else (
        options.dense_candidate_k if options.mode.reranked else options.final_top_k)
    assert 0 <= initial_calls <= calls <= reserved.calls and pairs <= reserved.rerank_pairs and slots <= reserved.slots
    assert counts["evidence_evaluator"] <= 3 and counts["generator"] <= 1 and counts["answer_validator"] <= 1
    if group == "D":
        assert not counts["router"] and not counts["query_decomposer"] and run.diagnostics.routing is None
        assert adaptive.retrieval_calls == calls and adaptive.retrieval_rounds <= reserved.rounds
    fields = {
        "group": group, "trace_id": run.trace_id, "status": run.response.status,
        "initial_strategy": adaptive.initial_strategy if adaptive else options.mode,
        "initial_sources": [hit.chunk.source_name for hit in initial],
        "final_sources": [hit.chunk.source_name for hit in run.response.retrieved_results],
        "context_sources": [hit.chunk.source_name for hit in run.context_sources.values()],
        "citation_ids": [citation.source_id for citation in run.response.citations],
        "actions": [item.action for item in adaptive.executed_actions] if adaptive else [],
        "assessment_states": [row.evidence_status for row in corrective.assessments] if corrective else [],
        "termination": adaptive.termination_reason if adaptive else "fixed",
        "append_rounds": adaptive.retrieval_rounds if adaptive else 0,
        "extra_searches": calls - initial_calls, "searches": calls, "candidate_slots": slots,
        "rerank_runs": len(reranks), "rerank_pairs": pairs, "model_calls": dict(counts),
        "reserved": asdict(reserved), "remaining": asdict(remaining) if remaining else None,
    }
    return run, initial, fields


def _grade(case, run, initial, row, runtime, resources, versions):
    response = run.response
    count = partial(resources.embedding(runtime.embedding).count_tokens, input_type="document")
    context = build_context(list(initial), max_chars=runtime.context.max_chars,
                            token_budget=ContextTokenBudget(runtime.context.max_tokens, count))
    initial_context = {source.source_id: source.result for source in context.sources}
    initial_scores, _ = score(case, None, initial_context, initial, versions)
    current, needs = score(case, response, run.context_sources, response.retrieved_results, versions,
                           finish_reason=response.finish_reason)
    return {**row, "case_id": case["case_id"], "initial_recall": initial_scores["recall"],
            "final_recall": current["recall"], "initial_fact_coverage": initial_scores["fact_coverage"],
            "fact_coverage": current["fact_coverage"], "initial_need_coverage": initial_scores["need_coverage"],
            "need_coverage": current["need_coverage"], "task_completed": current["task_completion"],
            "needs": needs}


def _summarize(rows):
    measured = [row for row in rows if row["initial_recall"] is not None]
    rescued = [row for row in measured if row["initial_recall"] < 1 and row["final_recall"] == 1]
    extra = [row for row in measured if row["append_rounds"]]
    tasks = [row["task_completed"] for row in rows if row.get("task_completed") is not None]
    quality = {}
    for metric in ("initial_recall", "final_recall", "initial_fact_coverage", "fact_coverage",
                   "initial_need_coverage", "need_coverage"):
        values = [row[metric] for row in rows if row.get(metric) is not None]
        quality[metric] = {"value": mean(values) if values else None, "n": len(values)}
    return {**quality, "cases": len(rows), "completed_tasks": sum(tasks), "task_n": len(tasks),
            "recovered": len(rescued), "initial_misses": sum(row["initial_recall"] < 1 for row in measured),
            "append_without_recall_gain": sum(row["final_recall"] <= row["initial_recall"] for row in extra),
            "appended_labelled_cases": len(extra),
            **{name: sum(row[name] for row in rows) for name in
               ("append_rounds", "searches", "extra_searches", "candidate_slots", "rerank_runs", "rerank_pairs")},
            "model_calls": dict(Counter(role for row in rows for role, count in row["model_calls"].items()
                                        for _ in range(count))),
            "terminations": dict(Counter(row["termination"] for row in rows))}


def _historical(index_run):
    def run_dataset(dataset, runtime, kb, resources):
        runtime = replace(runtime, context=replace(runtime.context, max_chars=CONTEXT_CHARS, max_tokens=CONTEXT_TOKENS))
        groups = {}
        for group in GROUPS:
            rows = []
            for case in dataset.cases:
                if case.case_id not in HISTORICAL:
                    continue
                _, _, row = _measure(case.question, group, runtime, kb, resources, CorrectiveFixture(),
                                     high_reliability=False)
                rows.append({**row, "case_id": case.case_id,
                             "initial_recall": recall_at_k(row["initial_sources"], case.relevant_sources, FINAL_K),
                             "final_recall": recall_at_k(row["final_sources"], case.relevant_sources, FINAL_K)})
            groups[group] = {"rows": rows, "summary": _summarize(rows)}
        return groups

    return run_on_corpora(index_run, run_dataset)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("dev", "holdout", "historical"), required=True)
    parser.add_argument("--development-report", type=Path)
    parser.add_argument("--index-run", type=Path)
    args = parser.parse_args()
    policy = _policy()
    manifest, documents, cases, _ = load_frozen()
    if args.split == "holdout":
        if args.development_report is None:
            parser.error("Holdout needs the frozen development report.")
        previous = json.loads(args.development_report.read_text(encoding="utf8"))
        if previous["split"] != "dev" or previous["policy"] != policy or previous["dataset"] != manifest:
            parser.error("Policy or dataset differs from the development run.")
    if args.split == "historical" and args.index_run is None:
        parser.error("Historical replay needs the Phase 7.3 index snapshot.")
    directory = ROOT / "data" / "progressive-retrieval-evaluation" / ("run-" + uuid4().hex)
    directory.mkdir(parents=True)
    if args.split == "historical":
        groups = _historical(args.index_run)
    else:
        with TemporaryDirectory(prefix="v11-progressive-", dir=directory) as path:
            scratch = Path(path)
            runtime = load_config("evaluation", environ={}, dense_path=scratch / "dense",
                                  sparse_path=scratch / "sparse.sqlite3", observability_enabled=False,
                                  context_chars=CONTEXT_CHARS, context_tokens=CONTEXT_TOKENS)
            resources = ResourceManager()
            resources.reranker(runtime.reranker).load()
            kb, versions = build_corpus(runtime, documents, resources)
            groups = {}
            for group in GROUPS:
                rows = []
                for case in cases:
                    if case["split"] != args.split:
                        continue
                    run, initial, row = _measure(case["question"], group, runtime, kb, resources, ScriptedProvider(),
                                                 high_reliability=True)
                    rows.append(_grade(case, run, initial, row, runtime, resources, versions))
                groups[group] = {"rows": rows, "summary": _summarize(rows)}
    assert load_frozen()[0] == manifest and _policy() == policy
    report = {"policy": policy, "dataset": manifest, "split": args.split, "results": groups, "paid_api_calls": 0}
    (directory / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False),
                                          encoding="utf8")
    sections = groups["datasets"] if args.split == "historical" else {args.split: groups}
    lines = ["# Progressive Retrieval", "", "真实本地检索、Fake Provider、付费调用 0。", ""]
    for section, results in sections.items():
        lines += [f"## {section}", ""]
        for group, value in results.items():
            lines += [f"### {GROUPS[group]}", "",
                      *[f"- {name} {result}" for name, result in value["summary"].items()], ""]
    (directory / "report.md").write_text("\n".join(lines), encoding="utf8")
    print(directory, flush=True)


if __name__ == "__main__":
    main()
