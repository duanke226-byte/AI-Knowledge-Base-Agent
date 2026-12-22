"""Reproduce the fixed Phase 9.4 offline retrieval comparison."""

import argparse
import hashlib
import json
import shutil
from collections import Counter
from dataclasses import asdict, replace
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory
from time import perf_counter
from uuid import uuid4

from ..adaptive_retrieval import RetrievalBudget
from ..config import ROOT, RouterPromptVersion, load_config, use_runtime_config
from ..ingestion import ingest_document
from ..llm import LLMResponse
from ..observability import trace_scope
from ..question_workflow import run_question
from ..resources import ResourceManager
from ..retrieval_pipeline import RetrievalMode, RetrievalOptions
from ..sparse_retriever import SparseIndex
from ..vector_store import QdrantVectorStore
from .dataset import load_dataset
from .end_to_end_evaluator import _compare_corpus
from .metrics import recall_at_k, reciprocal_rank

ORIGINAL = ROOT / "evaluation/retrieval_v1.jsonl"
CHALLENGE = ROOT / "evaluation/datasets/adaptive_challenge_v1.jsonl"
CORPUS = ROOT / "evaluation/datasets/adaptive_challenge_corpus_v1.json"
GROUPS = {"A": RetrievalMode.DENSE, "B": RetrievalMode.DENSE_RERANK,
          "C": RetrievalMode.DENSE, "D": RetrievalMode.DENSE}


class FixtureLLM:
    def generate(self, messages):
        body = json.loads(messages[-1]["content"])
        response = "INSUFFICIENT_EVIDENCE"
        if "budgets" in body:
            response = json.dumps({
                "analysis": {"language": "und", "intent": "factual", "complexity": "simple",
                             "requires_retrieval": True, "requires_rewrite": False,
                             "requires_decomposition": False, "reasoning_summary": "Frozen Dense baseline"},
                "route": {"retrieval_mode": RetrievalMode.DENSE, "candidate_top_k": 20,
                          "final_top_k": 5, "decision_reason": "Frozen Dense baseline"},
            })
        return LLMResponse(response, "fake", "adaptive-fixture", None, "stop")


def _sources(hits):
    return [hit.chunk.source_name for hit in hits]


def _measure(case, group, runtime, kb, resources):
    llm = FixtureLLM()
    options = RetrievalOptions(GROUPS[group], dense_candidate_k=20, final_top_k=5)
    budget = RetrievalBudget()
    started = perf_counter()
    with use_runtime_config(runtime), trace_scope("rag", knowledge_base_id=kb) as trace:
        result = run_question(case.question, kb, llm, runtime=runtime, planner=llm, resources=resources,
                              retrieval=options, auto_route=group in {"C", "D"}, adaptive_enabled=group == "D",
                              rewrite_enabled=False, decomposition_enabled=False, adaptive_budget=budget)
    elapsed = perf_counter() - started
    run = result.response.retrieval
    adaptive = result.diagnostics.adaptive
    ranked = _sources(run.results)
    candidates = _sources(item.hit for item in run.candidates)
    initial = _sources(adaptive.initial_ranked) if adaptive else ranked
    labels = case.relevant_sources
    calls = sum(s.stage_name in {"dense_retrieval", "sparse_retrieval"} for s in trace.stages)
    reranks = [s for s in trace.stages if s.stage_name == "reranking"]
    slots = (budget.slots - adaptive.diagnostics.remaining_budget.slots if adaptive else
             options.dense_candidate_k if options.mode.reranked else options.final_top_k)
    pairs = (budget.rerank_pairs - adaptive.diagnostics.remaining_budget.rerank_pairs if adaptive else
             sum(s.metadata["candidate_count"] for s in reranks))
    return {**asdict(case), "ranked_sources": ranked, "candidate_sources": candidates,
            "initial_ranked_sources": initial,
            "initial_candidate_sources": _sources(adaptive.initial_candidates) if adaptive else candidates,
            "context_sources": _sources(result.context_sources.values()),
            "recall_at_5": recall_at_k(ranked, labels, 5), "mrr_at_5": reciprocal_rank(ranked, labels, 5),
            "candidate_recall": recall_at_k(candidates, labels, max(1, len(candidates))),
            "initial_recall_at_5": recall_at_k(initial, labels, 5),
            "actions": [item.action for item in adaptive.executed_actions] if adaptive else [],
            "termination": adaptive.termination_reason if adaptive else None,
            "extra_search": bool(adaptive and calls > budget.calls - adaptive.initial_diagnostics.remaining_budget.calls),
            "retrieval_calls": calls, "reranking_runs": len(reranks), "rerank_pairs": pairs, "candidate_slots": slots,
            "budget_ok": calls <= budget.calls and slots <= budget.slots and pairs <= budget.rerank_pairs,
            "local_seconds": elapsed}


def _summary(rows):
    labeled = [row for row in rows if row["relevant_sources"]]
    missed = [row for row in labeled if row["initial_recall_at_5"] < 1]
    extra = [row for row in labeled if row["extra_search"]]
    return {"recall_at_5": mean(row["recall_at_5"] for row in labeled),
            "mrr_at_5": mean(row["mrr_at_5"] for row in labeled),
            "complete_sources": sum(row["recall_at_5"] == 1 for row in labeled),
            "labeled_cases": len(labeled),
            "candidate_recall": mean(row["candidate_recall"] for row in labeled),
            "recovered": sum(row["recall_at_5"] == 1 for row in missed), "initial_misses": len(missed),
            "extra_searches_without_top5_recall_gain": sum(row["recall_at_5"] <= row["initial_recall_at_5"] for row in extra),
            "extra_searches_with_labels": len(extra),
            "actions": dict(Counter(action for row in rows for action in row["actions"])),
            **{name: sum(row[name] for row in rows)
               for name in ("retrieval_calls", "reranking_runs", "rerank_pairs", "candidate_slots", "local_seconds")},
            "budget_ok": all(row["budget_ok"] for row in rows)}


def _run(dataset, runtime, kb, resources):
    groups = {}
    for group in GROUPS:
        rows = [_measure(case, group, runtime, kb, resources) for case in dataset.cases]
        groups[group] = {"summary": _summary(rows), "cases": rows}
    return groups


def _hashes():
    return {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in (ORIGINAL, CHALLENGE, CORPUS)}


def run_on_corpora(index_run, run_dataset):
    frozen = _hashes()
    original, challenge = load_dataset(ORIGINAL), load_dataset(CHALLENGE)
    documents = json.loads(CORPUS.read_text(encoding="utf-8-sig"))
    assert all(set(case.relevant_sources) <= documents.keys() for case in challenge.cases)
    resources = ResourceManager()
    with TemporaryDirectory(prefix="phase94-", dir=ROOT / "data") as scratch:
        path = Path(scratch)
        shutil.copytree(index_run / "dense", path / "historical", ignore=shutil.ignore_patterns(".lock"))
        shutil.copy2(index_run / "sparse.sqlite3", path / "historical-sparse.sqlite3")
        runtime = load_config("evaluation", dense_path=path / "historical",
                              sparse_path=path / "historical-sparse.sqlite3", observability_enabled=False,
                              router_prompt_version=RouterPromptVersion.V1)
        embedding = resources.embedding(runtime.embedding)
        resources.reranker(runtime.reranker).load()
        with QdrantVectorStore(runtime.vector_store) as store:
            _compare_corpus(store, "reranker-evaluation", embedding.info.embedding_space_id)
        original_result = run_dataset(original, runtime, "reranker-evaluation", resources)
        runtime = replace(runtime, vector_store=replace(runtime.vector_store, storage_path=path / "challenge"),
                          sparse_path=path / "challenge-sparse.sqlite3")
        sparse = SparseIndex(runtime.sparse_path)
        with QdrantVectorStore(runtime.vector_store) as store:
            for name, body in documents.items():
                source = path / name
                source.write_text(body, encoding="utf-8")
                ingest_document(source, "adaptive-challenge", embedding, store)
                sparse.ingest_document(source, "adaptive-challenge")
        challenge_result = run_dataset(challenge, runtime, "adaptive-challenge", resources)
    assert frozen == _hashes()
    return {"datasets": {original.version: original_result, challenge.version: challenge_result},
              "input_sha256": frozen, "fixed_top_k": 5, "budget": asdict(RetrievalBudget()),
              "embedding": asdict(embedding.info), "reranker": {"model": runtime.reranker.model_name,
                                                               "revision": runtime.reranker.revision},
              "context": asdict(runtime.context), "paid_api_calls": 0}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index-run", type=Path, required=True)
    args = parser.parse_args()
    report = run_on_corpora(args.index_run, _run)
    output = ROOT / "data" / "adaptive-retrieval-evaluation" / ("run-" + uuid4().hex)
    output.mkdir(parents=True)
    (output / "adaptive_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False),
                                                encoding="utf-8")
    lines = ["# Phase 9.4 离线检索对照", "", "固定 Fake Router 建议 Dense；Fake Generator 不评估语义回答。", ""]
    for dataset, groups in report["datasets"].items():
        lines += [f"## {dataset}", ""]
        for group, value in groups.items():
            lines += [f"### {group}", "", *[f"- {key} {item}" for key, item in value["summary"].items()], ""]
    (output / "adaptive_report.md").write_text("\n".join(lines), encoding="utf-8")
    print(output, flush=True)


if __name__ == "__main__":
    main()
