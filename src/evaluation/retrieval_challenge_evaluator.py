"""V1.1 Phase 3.2 label-blind retrieval challenge and Phase 3.1 audit."""

import argparse
import hashlib
import json
from dataclasses import asdict, replace
from pathlib import Path
from statistics import mean
from time import perf_counter
from uuid import uuid4

from ..config import ROOT, load_config
from ..context_builder import ContextTokenBudget, build_context
from ..evidence_evaluator import SYSTEM_PROMPT as EVIDENCE_PROMPT
from ..resources import ResourceManager
from ..vector_store import QdrantVectorStore
from .adaptive_retrieval_evaluator import run_on_corpora
from .corrective_rag_evaluator import CorrectiveFixture
from .metrics import recall_at_k
from .progressive_retrieval_evaluator import (
    CONTEXT_CHARS, CONTEXT_TOKENS, FINAL_K, GROUPS, LIMITS, _grade, _measure, _policy, _summarize,
)
from .v11_quality_evaluator import ScriptedProvider, build_corpus, load_frozen

DATASET = ROOT / "evaluation/datasets/v11_retrieval_challenge_v1.json"
FREEZE = DATASET.with_suffix(".freeze.json")
OUTPUT = ROOT / "data/retrieval-challenge-evaluation"


def load_challenge():
    frozen = json.loads(FREEZE.read_text(encoding="utf8"))
    if hashlib.sha256(DATASET.read_bytes()).hexdigest() != frozen["sha256"]:
        raise ValueError("Frozen challenge data changed")
    bundle = json.loads(DATASET.read_text(encoding="utf8"))
    docs, cases = bundle["documents"], bundle["cases"]
    if bundle["version"] != frozen["version"] or len(docs) != frozen["documents"]:
        raise ValueError("Challenge manifest mismatch")
    if len(cases) != len({c["case_id"] for c in cases}) or any(
        sum(c["split"] == split for c in cases) != frozen[split] for split in ("dev", "holdout")
    ) or len(cases) != frozen["dev"] + frozen["holdout"]:
        raise ValueError("Challenge split mismatch")
    for case in cases:
        needs = case["needs"]
        supported = sum(bool(need["evidence"]) for need in needs)
        expected = "complete" if supported == len(needs) else "partial" if supported else "refusal"
        if not needs or expected != case["expected"]:
            raise ValueError(f"Invalid requirement labels in {case['case_id']}")
        for need in needs:
            if bool(need["fact"]) != bool(need["evidence"]) or any(
                condition not in (need["fact"] or "") for condition in need["conditions"]
            ):
                raise ValueError(f"Invalid fact in {case['case_id']}")
            for span in need["evidence"]:
                text = docs[span["source"]][span["version"] - 1]
                if (not 0 <= span["start"] < span["end"] <= len(text)
                        or text[span["start"]:span["end"]] != span["text"]
                        or span["text"] != need["fact"]):
                    raise ValueError(f"Invalid evidence span in {case['case_id']}")
    return frozen, bundle


class AuditFixture(ScriptedProvider):
    def __init__(self):
        super().__init__()
        self.assessment_inputs = []

    def generate(self, messages):
        if messages[0]["content"] == EVIDENCE_PROMPT:
            self.assessment_inputs.append(json.loads(messages[-1]["content"]))
        return super().generate(messages)


def _names(hits):
    return [hit.chunk.source_name for hit in hits]


def _positions(names, labels):
    return {name: next((index for index, value in enumerate(names, 1) if value == name), None)
            for name in sorted(labels)}


def _outcome(initial_sources, final_sources, initial_needs, final_needs):
    gained = (final_sources - initial_sources) or (final_needs - initial_needs)
    lost = (initial_sources - final_sources) or (initial_needs - final_needs)
    if lost:
        return "mixed" if gained else "regressed"
    return "improved" if gained else "unchanged"


def _case(case, group, runtime, kb, resources, versions):
    fixture = AuditFixture()
    start = perf_counter()
    run, initial, row = _measure(case["question"], group, runtime, kb, resources, fixture, high_reliability=True)
    elapsed = perf_counter() - start
    labels = {span["source"] for need in case["needs"] for span in need["evidence"]}
    adaptive = run.diagnostics.adaptive
    corrective = run.diagnostics.corrective
    retrieval = getattr(run.response, "retrieval", None)
    ranked_candidates = tuple(item.hit for item in retrieval.candidates) if retrieval else ()
    candidates = _names(adaptive.initial_candidates if adaptive else ranked_candidates)
    final_candidates = _names(adaptive.final_candidates if adaptive else ranked_candidates)
    graded = _grade(case, run, initial, row, runtime, resources, versions)
    count = resources.embedding(runtime.embedding).count_tokens
    initial_context = [item.result for item in build_context(
        list(initial), max_chars=runtime.context.max_chars,
        token_budget=ContextTokenBudget(runtime.context.max_tokens, lambda text: count(text, input_type="document"))
    ).sources]

    def covered(hits):
        return {need["id"] for need in case["needs"] if any(
            hit.chunk.source_name == span["source"] and versions[hit.document_instance_id] == span["version"]
            and hit.chunk.start_offset <= span["start"] < span["end"] <= hit.chunk.end_offset
            and span["text"] in hit.chunk.text
            for hit in hits for span in need["evidence"])}

    initial_evidence, final_evidence = covered(initial_context), covered(list(run.context_sources.values()))
    initial_sources, final_sources = set(row["initial_sources"]) & labels, set(row["final_sources"]) & labels
    return {**graded, "question": case["question"], "category": case["category"], "expected": case["expected"],
            "initial_candidate_recall": recall_at_k(candidates, labels, max(1, len(candidates))),
            "candidate_source_ranks": _positions(candidates, labels),
            "final_candidate_source_ranks": _positions(final_candidates, labels),
            "initial_source_ranks": _positions(row["initial_sources"], labels),
            "final_source_ranks": _positions(row["final_sources"], labels),
            "initial_evidence_needs": sorted(initial_evidence), "final_evidence_needs": sorted(final_evidence),
            "initial_retrieved_relevant": sorted(initial_sources), "final_retrieved_relevant": sorted(final_sources),
            "outcome": _outcome(initial_sources, final_sources, initial_evidence, final_evidence),
            "complete_coverage": len(final_evidence) == len(case["needs"]),
            "elapsed_seconds": elapsed, "model_usage": run.usage,
            "assessments": [asdict(item) for item in corrective.assessments] if corrective else [],
            "assessment_inputs": fixture.assessment_inputs,
            "draft": getattr(corrective.original_response, "answer", None) if corrective else None,
            "final_answer": run.response.answer,
            "validation": asdict(corrective.validation) if corrective and corrective.validation else None,
            "rounds": [{"action": item.action, "reason": item.decision_reason, "added_candidates": item.added_candidates,
                        "candidate_limits": [{"dense": query.dense_limit, "sparse": query.sparse_limit}
                                             for query in item.retrieval.queries] if item.retrieval else [],
                        "ranked_sources": _names(item.ranked_candidates),
                        "budget_remaining": asdict(item.budget_remaining)}
                       for item in adaptive.executed_actions if item.action not in
                       {"stop_with_current_evidence", "accept_current_results"}] if adaptive else []}


def _summaries(rows):
    output = {}
    for group in GROUPS:
        selected = [r for r in rows if r["group"] == group]
        labeled = [r for r in selected if r["initial_recall"] is not None]
        compared = [r for r in labeled if r["append_rounds"]]
        with_initial_evidence = [r for r in compared if r["initial_retrieved_relevant"] or r["initial_evidence_needs"]]
        no_evidence = [r for r in selected if r["expected"] == "refusal"]
        output[group] = {**_summarize(selected),
                         "initial_candidate_recall": {"value": mean(r["initial_candidate_recall"] for r in labeled),
                                                      "n": len(labeled)},
                         "complete_need_coverage": sum(r["complete_coverage"] for r in selected),
                         "complete_need_n": len(selected),
                         "appended_labelled_outcomes": {kind: sum(r["outcome"] == kind for r in compared)
                                                        for kind in ("improved", "unchanged", "mixed", "regressed")},
                         "evicted_cases": sum(r["outcome"] in {"mixed", "regressed"} for r in with_initial_evidence),
                         "eviction_n": len(with_initial_evidence),
                         "no_evidence_count": len(no_evidence),
                         "no_evidence_extra_searches": sum(r["extra_searches"] for r in no_evidence),
                         "elapsed_seconds": sum(r["elapsed_seconds"] for r in selected),
                         "fake_model_latency_ms": sum(c["latency_ms"] for r in selected for c in r["model_usage"]),
                         "model_tokens": None}
    return output


def _open_snapshot(path, documents):
    runtime = load_config("evaluation", environ={}, dense_path=path / "dense", sparse_path=path / "sparse.sqlite3",
                          observability_enabled=False, context_chars=CONTEXT_CHARS, context_tokens=CONTEXT_TOKENS)
    resources = ResourceManager()
    resources.reranker(runtime.reranker).load()
    kb, versions = build_corpus(runtime, documents, resources)
    with QdrantVectorStore(runtime.vector_store) as store:
        chunks = store.count(kb)
    return runtime, resources, kb, versions, chunks


def _historical(index_run):
    selected = {"en-05", "initial-miss"}

    def audit(dataset, runtime, kb, resources):
        runtime = replace(runtime, context=replace(runtime.context, max_chars=CONTEXT_CHARS, max_tokens=CONTEXT_TOKENS))
        rows = []
        for case in dataset.cases:
            if case.case_id not in selected:
                continue
            run, _, row = _measure(case.question, "D", runtime, kb, resources, CorrectiveFixture(),
                                   high_reliability=False)
            adaptive = run.diagnostics.adaptive
            reranking = sorted(adaptive.retrieval.retrieval.candidates,
                               key=lambda item: -(item.reranker_score if item.reranker_score is not None else -float("inf")))
            labels = case.relevant_sources
            rows.append({**row, "case_id": case.case_id, "question": case.question,
                         "initial_candidate_ranks": _positions(_names(adaptive.initial_candidates), labels),
                         "expanded_candidate_ranks": _positions(_names(adaptive.final_candidates), labels),
                         "reranked_candidate_ranks": _positions(_names(item.hit for item in reranking), labels),
                         "final_ranks": _positions(row["final_sources"], labels)})
        return rows

    return run_on_corpora(index_run, audit)


def _write(path, report):
    with path.open("x", encoding="utf8") as file:
        json.dump(report, file, ensure_ascii=False, indent=2, allow_nan=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit-phase31", action="store_true")
    parser.add_argument("--index-run", type=Path)
    args = parser.parse_args()
    if args.audit_phase31 and args.index_run is None:
        parser.error("Phase 3.1 audit requires its historical index snapshot.")
    output = OUTPUT / ("run-" + uuid4().hex)
    output.mkdir(parents=True)
    print(output, flush=True)
    if args.audit_phase31:
        frozen, docs, cases, _ = load_frozen()
        runtime, resources, kb, versions, chunks = _open_snapshot(output, docs)
        rows = [_case(case, "D", runtime, kb, resources, versions) for case in cases]
        _write(output / "phase31_audit.json",
               {"paid_requests": 0, "dataset": frozen, "chunks": chunks,
                "rows": rows, "historical": _historical(args.index_run)})
        return
    frozen, bundle = load_challenge()
    policy = {**_policy(), "evaluation_code_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    runtime, resources, kb, versions, chunks = _open_snapshot(output, bundle["documents"])
    if chunks <= LIMITS.slots:
        raise ValueError("Challenge corpus did not exceed the retrieval slot budget.")
    model_info = {"embedding": asdict(resources.embedding(runtime.embedding).info),
                  "reranker_model": runtime.reranker.model_name, "reranker_revision": runtime.reranker.revision}
    base = {"paid_requests": 0, "dataset": frozen, "policy": policy, "chunks": chunks, "models": model_info}
    for split in ("dev", "holdout"):
        assert load_challenge()[0] == frozen
        rows = [_case(case, group, runtime, kb, resources, versions) for case in bundle["cases"]
                if case["split"] == split for group in GROUPS]
        summaries = _summaries(rows)
        report = {**base, "split": split, "rows": rows, "summary": summaries}
        if split == "holdout":
            pilot = bundle["pilot"].copy()
            options = pilot.pop("initial_miss_candidates")
            pilot["initial_miss"] = next((cid for cid in options if any(
                r["case_id"] == cid and r["group"] == "A" and r["final_recall"] < 1 for r in rows)), None)
            report["pilot"] = pilot
        _write(output / f"{split}.json", report)
        lines = [f"# Retrieval challenge {split}", "", "真实本地检索，Fake Provider，付费调用 0。", ""]
        for group, summary in summaries.items():
            lines += [f"## {GROUPS[group]}", "", *[f"- {key} {value}" for key, value in summary.items()], ""]
        (output / f"{split}.md").write_text("\n".join(lines), encoding="utf8")
        # Both partitions use the same materialized knowledge base and frozen rules.
        assert _policy() == {key: value for key, value in policy.items() if key != "evaluation_code_sha256"}
        assert hashlib.sha256(Path(__file__).read_bytes()).hexdigest() == policy["evaluation_code_sha256"]


if __name__ == "__main__":
    main()
