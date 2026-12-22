"""Evaluate the independent sparse index on Phase 6.1 labels and corpus."""

import argparse
import json
import sqlite3
from dataclasses import asdict
from pathlib import Path
from statistics import mean
from uuid import uuid4

from src.config import CONFIG_VERSION, load_config, use_runtime_config
from src.observability import operation
from src.document_parser import DocumentParseError
from src.sparse_retriever import ALGORITHM_VERSION, B, K1, MAX_TOP_K, TOKENIZER_VERSION, SparseIndex

from .dataset import DatasetError, EvaluationDataset, load_dataset
from .metrics import hit_rate_at_k, mean_reciprocal_rank, precision_at_k, recall_at_k, reciprocal_rank

ROOT = Path(__file__).resolve().parents[2]
KNOWLEDGE_BASE = "sparse-evaluation"


@operation("evaluation")
def evaluate_sparse(dataset: EvaluationDataset, index: SparseIndex, knowledge_base: str, top_k: int = 5) -> dict:
    if type(top_k) is not int or not 1 <= top_k <= MAX_TOP_K:
        raise ValueError(f"top_k 必须为 1 至 {MAX_TOP_K} 的整数。")
    rows = []
    rankings = []
    for case in dataset.cases:
        hits = index.retrieve(case.question, knowledge_base, top_k=top_k)
        ranked = [hit.chunk.source_name for hit in hits]
        relevant = case.relevant_sources
        rankings.append((ranked, relevant))
        rows.append({
            **asdict(case),
            "ranked_sources": list(dict.fromkeys(ranked)),
            "retrieved_results": [asdict(hit) for hit in hits],
            "recall_at_k": recall_at_k(ranked, relevant, top_k),
            "reciprocal_rank": reciprocal_rank(ranked, relevant, top_k),
            "precision_at_k": precision_at_k(ranked, relevant, top_k),
            "missing_sources": [source for source in relevant if source not in ranked],
        })
    answerable = [row for row in rows if row["expected_answerability"]]
    no_evidence = [row for row in rows if not row["expected_answerability"]]
    return {
        "configuration": {"profile": "evaluation_dense", "config_version": CONFIG_VERSION},
        "dataset_version": dataset.version,
        "retrieval_mode": "sparse",
        "tokenizer_version": TOKENIZER_VERSION,
        "algorithm_version": ALGORITHM_VERSION,
        "bm25_parameters": {"k1": K1, "b": B},
        "knowledge_base": knowledge_base,
        "top_k": top_k,
        "total_cases": len(rows),
        "answerable_cases": len(answerable),
        "unanswerable_cases": len(no_evidence),
        "unanswerable_with_results": sum(bool(row["retrieved_results"]) for row in no_evidence),
        "no_evidence_case_ids": [row["case_id"] for row in no_evidence],
        "metric_definitions": {
            "denominator": "四项指标均按有证据题等权聚合（Recall 为宏平均）。",
            "source_identity": "先取 Chunk Top-K，再按文件名精确匹配并保序去重。",
            "precision_at_k": "命中的唯一相关来源数除以固定 K。候选不足 K 时也使用固定 K。",
        },
        "recall_at_k": mean(row["recall_at_k"] for row in answerable) if answerable else None,
        "mrr": mean_reciprocal_rank(rankings, top_k),
        "hit_rate_at_k": hit_rate_at_k(rankings, top_k),
        "precision_at_k": mean(row["precision_at_k"] for row in answerable) if answerable else None,
        "cases": rows,
        "failure_case_ids": [row["case_id"] for row in rows if row["missing_sources"]],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="在隔离 SQLite 索引上评估 Sparse Retrieval")
    parser.add_argument("--dataset", type=Path, default=ROOT / "evaluation" / "retrieval_v1.jsonl")
    parser.add_argument("--corpus-dir", type=Path, default=ROOT / "evaluation" / "corpus")
    parser.add_argument("--top-k", type=int)
    args = parser.parse_args(argv)
    try:
        dataset = load_dataset(args.dataset)
        files = sorted(path for path in args.corpus_dir.iterdir()
                       if path.is_file() and path.suffix.lower() in {".txt", ".md", ".pdf", ".docx"})
        if not files:
            raise DatasetError("语料目录没有支持的文档。")
        labels = {source for case in dataset.cases for source in case.relevant_sources}
        absent = labels.difference(path.name for path in files)
        if absent:
            raise DatasetError(f"标注来源不在语料中：{', '.join(sorted(absent))}")
        run_id = "run-" + uuid4().hex
        output = ROOT / "data" / "sparse-evaluation" / run_id
        overrides = {}
        if args.top_k is not None:
            overrides.update(final_top_k=args.top_k, dense_candidate_k=args.top_k, sparse_candidate_k=args.top_k)
        runtime = load_config("evaluation_dense", sparse_path=output / "index.sqlite3", **overrides)
        output.mkdir(parents=True, exist_ok=False)
        with use_runtime_config(runtime):
            index = SparseIndex(runtime.sparse_path)
            indexed = [index.ingest_document(path, KNOWLEDGE_BASE) for path in files]
            report = evaluate_sparse(dataset, index, KNOWLEDGE_BASE, runtime.retrieval.final_top_k)
        report["run_id"] = run_id
        report["corpus"] = [{"source_name": path.name, "document_id": result.document_id,
                             "chunk_count": result.chunk_count}
                            for path, result in zip(files, indexed, strict=True)]
        path = output / "sparse_retrieval_report.json"
        with path.open("x", encoding="utf-8") as file:
            json.dump(report, file, ensure_ascii=False, indent=2, allow_nan=False)
    except (OSError, ValueError, DocumentParseError, sqlite3.Error) as exc:
        parser.exit(2, f"评估失败：{exc}\n")
    print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
