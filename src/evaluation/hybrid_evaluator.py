"""Evaluate RRF and its candidate pool without rewriting historical reports."""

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
from src.embedding import SentenceTransformerProvider
from src.hybrid_retriever import HybridConfig, HybridRetriever, logical_chunk_key
from src.ingestion import ingest_document
from src.sparse_retriever import ALGORITHM_VERSION, TOKENIZER_VERSION, SparseIndex
from src.vector_store import QdrantVectorStore

from .dataset import DatasetError, EvaluationDataset, load_dataset
from .metrics import hit_rate_at_k, mean_reciprocal_rank, precision_at_k, recall_at_k, reciprocal_rank

ROOT = Path(__file__).resolve().parents[2]
KNOWLEDGE_BASE = "hybrid-evaluation"


def _mean_present(values):
    present = [value for value in values if value is not None]
    return mean(present) if present else None


def _aggregate(rows: list[dict], route: str, k: int) -> dict:
    rankings = [(row[f"{route}_sources"], row["relevant_sources"]) for row in rows]
    return {
        "recall_at_k": _mean_present(recall_at_k(ranked, relevant, k) for ranked, relevant in rankings),
        "mrr": mean_reciprocal_rank(rankings, k),
        "hit_rate_at_k": hit_rate_at_k(rankings, k),
        "precision_at_k": _mean_present(precision_at_k(ranked, relevant, k) for ranked, relevant in rankings),
    }


@operation("evaluation")
def evaluate_hybrid(dataset: EvaluationDataset, retriever: HybridRetriever, knowledge_base: str) -> dict:
    config = retriever.config
    cases = []
    for case in dataset.cases:
        run = retriever.retrieve_with_trace(case.question, knowledge_base)
        dense = [hit.chunk.source_name for hit in run.dense]
        sparse = [hit.chunk.source_name for hit in run.sparse]
        final = [hit.chunk.source_name for hit in run.results]
        dense_keys = {logical_chunk_key(hit) for hit in run.dense}
        sparse_keys = {logical_chunk_key(hit) for hit in run.sparse}
        union = dense_keys | sparse_keys
        labels = case.relevant_sources
        cases.append({
            **asdict(case),
            "dense_sources": dense,
            "sparse_sources": sparse,
            "hybrid_sources": final,
            "dense_candidates": [asdict(hit) for hit in run.dense],
            "sparse_candidates": [asdict(hit) for hit in run.sparse],
            "retrieved_results": [{**asdict(hit), "document_instance_id": hit.document_instance_id}
                                  for hit in run.results],
            "dense_candidate_recall": recall_at_k(dense, labels, config.dense_candidate_k),
            "sparse_candidate_recall": recall_at_k(sparse, labels, config.sparse_candidate_k),
            "candidate_union_recall": recall_at_k(dense + sparse, labels,
                                                   config.dense_candidate_k + config.sparse_candidate_k),
            "hybrid_final_recall": recall_at_k(final, labels, config.top_k),
            "candidate_overlap": len(dense_keys & sparse_keys) / len(union) if union else None,
            "candidate_union_chunks": len(union),
            "dense_unique_sources": sorted(set(dense) - set(sparse)),
            "sparse_unique_sources": sorted(set(sparse) - set(dense)),
            "missing_candidate_sources": [source for source in labels if source not in set(dense + sparse)],
            "missing_final_sources": [source for source in labels if source not in final],
            "hybrid_reciprocal_rank": reciprocal_rank(final, labels, config.top_k),
            "hybrid_precision_at_k": precision_at_k(final, labels, config.top_k),
        })
    no_evidence = [row for row in cases if not row["expected_answerability"]]
    return {
        "configuration": {"profile": "evaluation_dense", "config_version": CONFIG_VERSION},
        "dataset_version": dataset.version,
        "knowledge_base": knowledge_base,
        "retrieval_mode": "hybrid",
        "fusion_algorithm": "weighted-rrf-v1",
        "config": asdict(config),
        "embedding": asdict(retriever.provider.info),
        "sparse_algorithm_version": ALGORITHM_VERSION,
        "sparse_tokenizer_version": TOKENIZER_VERSION,
        "top_k": config.top_k,
        "total_cases": len(cases),
        "answerable_cases": len(cases) - len(no_evidence),
        "unanswerable_cases": len(no_evidence),
        "metrics": {route: _aggregate(cases, route, config.top_k) for route in ("dense", "sparse", "hybrid")},
        "candidate_metrics": {key: _mean_present(row[key] for row in cases) for key in (
            "dense_candidate_recall", "sparse_candidate_recall", "candidate_union_recall",
            "hybrid_final_recall", "candidate_overlap",
        )},
        "metric_definitions": {
            "top_k": "Phase 6.1 来源级口径，取切片 Top-K 后按文件名保序去重，有证据题等权平均。",
            "precision_at_k": "固定 K 为分母。",
            "candidate_union_recall": "两路各自候选窗口的并集做源级召回，并集不再截断。",
            "candidate_overlap": "逻辑切片集合 Jaccard，每题交集大小除以并集大小，再对非空并集等权平均。",
        },
        "cases": cases,
        "failure_case_ids": [row["case_id"] for row in cases if row["missing_final_sources"]],
        "no_evidence_case_ids": [row["case_id"] for row in no_evidence],
        "unanswerable_with_results": {
            route: sum(bool(row[f"{route}_sources"][:config.top_k]) for row in no_evidence)
            for route in ("dense", "sparse", "hybrid")
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="在独立 Qdrant 和 SQLite 索引上评估 Hybrid Retrieval")
    parser.add_argument("--dataset", type=Path, default=ROOT / "evaluation" / "retrieval_v1.jsonl")
    parser.add_argument("--corpus-dir", type=Path, default=ROOT / "evaluation" / "corpus")
    defaults = HybridConfig()
    for name in ("top_k", "dense_candidate_k", "sparse_candidate_k", "rrf_constant", "dense_weight", "sparse_weight"):
        value = getattr(defaults, name)
        parser.add_argument("--" + name.replace("_", "-"), type=type(value))
    args = parser.parse_args(argv)
    try:
        run_id = "run-" + uuid4().hex
        output = ROOT / "data" / "hybrid-evaluation" / run_id
        overrides = {("final_top_k" if name == "top_k" else name): getattr(args, name)
                     for name in asdict(defaults) if getattr(args, name) is not None}
        runtime = load_config("evaluation_dense", dense_path=output / "dense",
                              sparse_path=output / "sparse.sqlite3", **overrides)
        config = runtime.retrieval.hybrid_config()
        dataset = load_dataset(args.dataset)
        files = sorted(path for path in args.corpus_dir.iterdir()
                       if path.is_file() and path.suffix.lower() in {".txt", ".md", ".pdf", ".docx"})
        if not files:
            raise DatasetError("语料目录没有支持的文档。")
        labels = {source for case in dataset.cases for source in case.relevant_sources}
        absent = labels.difference(path.name for path in files)
        if absent:
            raise DatasetError(f"标注来源不在语料中：{', '.join(sorted(absent))}")
        output.mkdir(parents=True, exist_ok=False)
        sparse_index = SparseIndex(runtime.sparse_path)
        provider = SentenceTransformerProvider(runtime.embedding)
        corpus = []
        with use_runtime_config(runtime), QdrantVectorStore(runtime.vector_store) as dense_store:
            for path in files:
                dense = ingest_document(path, KNOWLEDGE_BASE, provider, dense_store)
                sparse = sparse_index.ingest_document(path, KNOWLEDGE_BASE)
                if (dense.document_id, dense.chunk_count) != (sparse.document_id, sparse.chunk_count):
                    raise ValueError(f"语料的两路入库结果不一致：{path.name}。")
                corpus.append({"source_name": path.name, "document_id": dense.document_id,
                               "chunk_count": dense.chunk_count})
            retriever = HybridRetriever(provider, dense_store, sparse_index, config)
            report = evaluate_hybrid(dataset, retriever, KNOWLEDGE_BASE)
        report.update(run_id=run_id, corpus=corpus)
        path = output / "hybrid_retrieval_report.json"
        with path.open("x", encoding="utf-8") as file:
            json.dump(report, file, ensure_ascii=False, indent=2, allow_nan=False)
    except (OSError, ValueError, DocumentParseError, sqlite3.Error) as exc:
        parser.exit(2, f"评估失败：{exc}\n")
    print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
