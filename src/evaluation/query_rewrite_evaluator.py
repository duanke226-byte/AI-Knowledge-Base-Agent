"""Offline A/B/C/D comparison on the original Phase 6 retrieval dataset."""

import argparse
import json
import shutil
from dataclasses import asdict, replace
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory
from uuid import uuid4

from src.config import ROOT, load_config, use_runtime_config
from src.embedding import SentenceTransformerProvider
from src.hybrid_retriever import logical_chunk_key
from src.llm import LLMResponse
from src.multi_query_retrieval import retrieve_multi_query
from src.query_rewriter import PROMPT_VERSION, rewrite_query
from src.reranker import LocalCrossEncoder
from src.retrieval_pipeline import RetrievalMode, RetrievalOptions, RetrievalPipeline
from src.vector_store import QdrantVectorStore

from .dataset import load_dataset
from .end_to_end_evaluator import _compare_corpus
from .metrics import hit_rate_at_k, mean_reciprocal_rank, precision_at_k, recall_at_k

TOP_K = 5
CANDIDATE_BUDGET = 20
CORPUS_LANGUAGES = ("zh", "en", "ja")
GROUPS = {
    "A": (RetrievalMode.DENSE, False),
    "B": (RetrievalMode.DENSE, True),
    "C": (RetrievalMode.DENSE_RERANK, False),
    "D": (RetrievalMode.DENSE_RERANK, True),
}


class FixtureRewriter:
    """Provide one generic suffix per language. No case IDs or evidence labels are used."""

    def generate(self, messages):
        request = json.loads(messages[-1]["content"])
        language = request["source_language"]
        suffix = {"en": "employee policy guidance", "zh": "公司内部制度", "ja": "社内規程の要件"}[language]
        original = request["question"].rstrip("?.!。？！")
        payload = {"rewrite_type": "keywords", "rewrite_reason": "固定的语言通用词，用于验证执行链。",
                   "rewritten_queries": [{"query": f"{original} {suffix}", "language": language}]}
        return LLMResponse(json.dumps(payload, ensure_ascii=False), "fake", "scripted-rewriter", None, "stop")


def _mean(values):
    observed = [value for value in values if value is not None]
    return mean(observed) if observed else None


def _summarize(rows: list[dict], uses_rewrite: bool) -> dict:
    ranking = [(row["ranked_sources"], row["relevant_sources"]) for row in rows]
    return {
        "recall_at_5": _mean(recall_at_k(sources, labels, TOP_K) for sources, labels in ranking),
        "mrr_at_5": mean_reciprocal_rank(ranking, TOP_K), "hit_rate_at_5": hit_rate_at_k(ranking, TOP_K),
        "precision_at_5": _mean(precision_at_k(sources, labels, TOP_K) for sources, labels in ranking),
        "candidate_recall": _mean(row["candidate_recall"] for row in rows),
        **{field: sum(row[field] for row in rows) for field in (
            "retrieval_calls", "raw_candidates", "unique_candidates", "added_candidates",
            "added_relevant_candidates", "added_off_label_candidates", "rewrite_calls",
        )},
        "retrieval_seconds": sum(row["retrieval_seconds"] for row in rows),
        "rerank_seconds": sum(row["rerank_seconds"] or 0 for row in rows) if any(
            row["rerank_seconds"] is not None for row in rows) else None,
        "rewrite_seconds": sum(row["rewrite_seconds"] for row in rows) if uses_rewrite else None,
        "rewrite_token_usage": None, "paid_api_seconds": None,
    }


def evaluate_rewrite(dataset, provider, store, scorer, kb: str) -> dict:
    groups = {name: [] for name in GROUPS}
    for case in dataset.cases:
        language = case.case_id.split("-", 1)[0]
        rewrite = rewrite_query(case.question, FixtureRewriter(), source_language=language,
                                corpus_languages=CORPUS_LANGUAGES)
        for name, (mode, uses_rewrite) in GROUPS.items():
            options = RetrievalOptions(mode, dense_candidate_k=CANDIDATE_BUDGET, final_top_k=TOP_K)
            pipeline = RetrievalPipeline(provider, store, options, scorer=scorer if mode.reranked else None)
            auxiliary = rewrite.rewritten_queries if uses_rewrite else ()
            multi = retrieve_multi_query(pipeline, case.question, auxiliary, kb, candidate_budget=CANDIDATE_BUDGET)
            original_keys = {logical_chunk_key(hit) for hit in multi.queries[0].hits}
            new_hits = [item.hit for item in multi.fused if logical_chunk_key(item.hit) not in original_keys]
            added_relevant = sum(hit.chunk.source_name in case.relevant_sources for hit in new_hits)
            candidate_sources = [item.hit.chunk.source_name for item in multi.fused]
            rows = groups[name]
            rows.append({
                **asdict(case), "ranked_sources": [hit.chunk.source_name for hit in multi.retrieval.results],
                "candidate_sources": candidate_sources,
                "candidate_recall": recall_at_k(candidate_sources, case.relevant_sources, CANDIDATE_BUDGET),
                "retrieval_calls": len(multi.queries), "raw_candidates": sum(len(row.hits) for row in multi.queries),
                "unique_candidates": len(multi.fused), "added_candidates": len(new_hits),
                "added_relevant_candidates": added_relevant,
                "added_off_label_candidates": len(new_hits) - added_relevant,
                "added_sources": [hit.chunk.source_name for hit in new_hits],
                "queries": [{"text": row.query, "depth": row.dense_limit,
                             "sources": [hit.chunk.source_name for hit in row.hits], "seconds": row.seconds}
                            for row in multi.queries],
                "retrieval_seconds": multi.retrieval.retrieval_seconds, "fusion_seconds": multi.fusion_seconds,
                "rerank_seconds": multi.retrieval.rerank_seconds,
                "rewrite_calls": rewrite.llm_calls if uses_rewrite else 0,
                "rewrite_seconds": rewrite.llm_seconds if uses_rewrite else None,
                "rewrite_fallback_reason": rewrite.fallback_reason if uses_rewrite else None,
                "rewrite_query_checks": [asdict(check) for check in rewrite.query_checks] if uses_rewrite else [],
                "rewrite_usage": rewrite.usage if uses_rewrite else None,
            })
    return {name: {"summary": _summarize(rows, GROUPS[name][1]), "cases": rows} for name, rows in groups.items()}


def render_markdown(report: dict) -> str:
    lines = ["# Phase 9.2 查询改写离线对照", "",
             "Fake Rewriter 每题调用一次，其结果由 B/D 共用。Token 与付费 API 耗时为 N/A。",
             "四组共用 20 个候选槽位。A/C 全部分配给原题，B/D 在原题与辅助查询间分配。",
             "候选来源按原人工标注核对。标注之外的候选计为未标注，可能仍有部分相关性。无证据题不纳入召回指标。", "",
             "| 组 | Recall@5 | MRR@5 | Hit Rate@5 | Precision@5 | 候选 Recall | 搜索次数 | 候选／去重 | 新增标注／未标注 | 检索秒 | 重排秒 | Fake 改写秒 |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    def fmt(value):
        return f"{value:.4f}" if value is not None else "N/A"

    for name, group in report["groups"].items():
        s = group["summary"]
        metrics = " | ".join(fmt(s[key]) for key in ("recall_at_5", "mrr_at_5", "hit_rate_at_5", "precision_at_5", "candidate_recall"))
        seconds = " | ".join(fmt(s[field]) for field in ("retrieval_seconds", "rerank_seconds", "rewrite_seconds"))
        lines.append(f"| {name} | {metrics} | {s['retrieval_calls']} | {s['raw_candidates']}／{s['unique_candidates']} | "
                     f"{s['added_relevant_candidates']}／{s['added_off_label_candidates']} | {seconds} |")
    lines.extend(["", "## 代表性案例", "", "| 案例 | 组 | Top-5 来源 | 改写新增候选来源 |", "|---|---|---|---|"])
    for name, group in report["groups"].items():
        for row in group["cases"]:
            if row["case_id"] in {"en-05", "ja-04", "zh-05"} or not row["relevant_sources"]:
                lines.append(f"| {row['case_id']} | {name} | {', '.join(row['ranked_sources']) or 'N/A'} | "
                             f"{', '.join(row['added_sources']) or '—'} |")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="在关闭的 Phase 7.3 索引副本上运行 Fake Rewriter 对照")
    parser.add_argument("--index-run", type=Path, required=True)
    parser.add_argument("--knowledge-base", default="reranker-evaluation")
    args = parser.parse_args(argv)
    dense = args.index_run / "dense"
    if not (dense / "registry.sqlite3").is_file() or not (dense / "vectors" / "meta.json").is_file():
        parser.error("需要已有的 Dense 评估快照。")
    runtime = load_config("evaluation", dense_path=dense, observability_enabled=False)
    provider, scorer = SentenceTransformerProvider(runtime.embedding), LocalCrossEncoder(runtime.reranker)
    dataset = load_dataset(ROOT / "evaluation" / "retrieval_v1.jsonl")
    with TemporaryDirectory(prefix="phase92-", dir=ROOT / "data") as scratch:
        copy = shutil.copytree(dense, Path(scratch) / "dense", ignore=shutil.ignore_patterns(".lock"))
        with use_runtime_config(runtime), QdrantVectorStore(replace(runtime.vector_store, storage_path=copy)) as store:
            _compare_corpus(store, args.knowledge_base, provider.info.embedding_space_id)
            scorer.load()
            groups = evaluate_rewrite(dataset, provider, store, scorer, args.knowledge_base)
    report = {"execution_mode": "offline_fake_rewriter", "dataset_version": dataset.version, "cases": len(dataset.cases),
              "rewrite_prompt_version": PROMPT_VERSION, "paid_api_calls": 0, "fake_rewriter_calls": len(dataset.cases),
              "candidate_budget": CANDIDATE_BUDGET, "final_top_k": TOP_K, "index_run": args.index_run.name,
              "knowledge_base": args.knowledge_base, "embedding": asdict(provider.info),
              "reranker": {"model": scorer.model_name, "revision": scorer.revision}, "groups": groups}
    output = ROOT / "data" / "query-rewrite-evaluation" / ("run-" + uuid4().hex)
    output.mkdir(parents=True, exist_ok=False)
    (output / "rewrite_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False),
                                               encoding="utf-8")
    (output / "rewrite_report.md").write_text(render_markdown(report), encoding="utf-8")
    print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
