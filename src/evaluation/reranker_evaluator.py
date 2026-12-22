"""Compare four retrieval/reranking paths on the original Phase 6.1 dataset."""

import argparse
import json
import sqlite3
import sys
from dataclasses import asdict, replace
from pathlib import Path
from statistics import mean
from time import perf_counter
from uuid import uuid4

from src.config import CONFIG_VERSION, load_config, use_runtime_config
from src.observability import operation
from src.document_parser import DocumentParseError
from src.embedding import SentenceTransformerProvider
from src.hybrid_retriever import HybridConfig, HybridRetriever, fuse_candidates
from src.ingestion import ingest_document
from src.reranker import FILES, LocalCrossEncoder, PairScorer, rerank
from src.sparse_retriever import ALGORITHM_VERSION, TOKENIZER_VERSION, SparseIndex
from src.vector_store import QdrantVectorStore

from .dataset import DatasetError, EvaluationDataset, load_dataset
from .metrics import hit_rate_at_k, mean_reciprocal_rank, precision_at_k, recall_at_k

ROOT = Path(__file__).resolve().parents[2]
KNOWLEDGE_BASE = "reranker-evaluation"
TOP_K = 5
MODES = ("dense", "hybrid_rrf", "dense_reranked", "hybrid_union_reranked")


def _metrics(rows: list[dict], mode: str) -> dict:
    rankings = [(row["ranked_sources"][mode], row["relevant_sources"]) for row in rows]
    recalls = [recall_at_k(ranked, labels, TOP_K) for ranked, labels in rankings if labels]
    precisions = [precision_at_k(ranked, labels, TOP_K) for ranked, labels in rankings if labels]
    return {"recall_at_k": mean(recalls) if recalls else None,
            "mrr": mean_reciprocal_rank(rankings, TOP_K),
            "hit_rate_at_k": hit_rate_at_k(rankings, TOP_K),
            "precision_at_k": mean(precisions) if precisions else None}


def _summarize(run) -> dict:
    payload = asdict(run)
    for row, hit in zip(payload["results"], run.results, strict=True):
        row["tokens"]["truncated"] = hit.tokens.truncated
        row["candidate"]["document_instance_id"] = hit.candidate.document_instance_id
    return payload


@operation("evaluation")
def evaluate_reranker(dataset: EvaluationDataset, retriever: HybridRetriever, scorer: PairScorer,
                      knowledge_base: str) -> dict:
    config = retriever.config
    if config.top_k != TOP_K or config.dense_candidate_k != 20 or config.sparse_candidate_k != 20:
        raise ValueError("四组对照要求两路候选各用 Top-20，最终窗口为 Top-5。")
    union_config = replace(config, top_k=config.dense_candidate_k + config.sparse_candidate_k)
    rows = []
    for case in dataset.cases:
        trace = retriever.retrieve_with_trace(case.question, knowledge_base)
        union = fuse_candidates(trace.dense, trace.sparse, knowledge_base, union_config)
        dense_run = rerank(case.question, trace.dense, scorer, top_k=TOP_K)
        union_run = rerank(case.question, union, scorer, top_k=TOP_K)
        ranked = {
            "dense": [hit.chunk.source_name for hit in trace.dense[:TOP_K]],
            "hybrid_rrf": [hit.chunk.source_name for hit in trace.results],
            "dense_reranked": [hit.candidate.chunk.source_name for hit in dense_run.results],
            "hybrid_union_reranked": [hit.candidate.chunk.source_name for hit in union_run.results],
        }
        rows.append({
            **asdict(case),
            "ranked_sources": ranked,
            "missing_final_sources": {
                mode: [label for label in case.relevant_sources if label not in sources]
                for mode, sources in ranked.items()
            },
            "dense_candidates": [{"source_name": hit.chunk.source_name, "chunk_id": hit.chunk.chunk_id,
                                  "rank": rank, "score": hit.score} for rank, hit in enumerate(trace.dense, 1)],
            "hybrid_union_candidates": [{"source_name": hit.chunk.source_name, "chunk_id": hit.chunk.chunk_id,
                                         "rank": hit.final_rank, "score": hit.rrf_score} for hit in union],
            "dense_reranked": _summarize(dense_run),
            "hybrid_union_reranked": _summarize(union_run),
        })
    performance = {}
    for mode in MODES[2:]:
        per_query = [row[mode] for row in rows]
        total_seconds = sum(row["elapsed_seconds"] for row in per_query)
        performance[mode] = {
            key: sum(row[key] for row in per_query)
            for key in ("candidate_count", "input_tokens", "used_tokens", "truncated_candidates")
        }
        performance[mode].update(elapsed_seconds=total_seconds,
                                 mean_query_seconds=total_seconds / len(rows) if rows else None)
    return {
        "configuration": {"profile": "evaluation_dense", "config_version": CONFIG_VERSION},
        "dataset_version": dataset.version,
        "knowledge_base": knowledge_base,
        "top_k": TOP_K,
        "hybrid_config": asdict(config),
        "total_cases": len(rows),
        "answerable_cases": sum(row["expected_answerability"] for row in rows),
        "unanswerable_cases": sum(not row["expected_answerability"] for row in rows),
        "metric_definitions": {
            "top_k": "Phase 6.1 来源级口径，切片 Top-K 后按文件名保序去重，仅有证据题计入指标。",
            "precision_at_k": "分母固定为 K。",
        },
        "metrics": {mode: _metrics(rows, mode) for mode in MODES},
        "performance": performance,
        "cases": rows,
    }


def _windows_peak_working_set() -> int | None:
    if sys.platform != "win32":
        return None
    import ctypes
    from ctypes import wintypes

    class Counters(ctypes.Structure):
        _fields_ = [("size", wintypes.DWORD), ("faults", wintypes.DWORD), ("peak", ctypes.c_size_t),
                    ("working_set", ctypes.c_size_t), ("peak_paged_pool", ctypes.c_size_t),
                    ("paged_pool", ctypes.c_size_t), ("peak_nonpaged_pool", ctypes.c_size_t),
                    ("nonpaged_pool", ctypes.c_size_t), ("pagefile", ctypes.c_size_t),
                    ("peak_pagefile", ctypes.c_size_t)]

    get_process = ctypes.windll.kernel32.GetCurrentProcess
    get_process.restype = wintypes.HANDLE
    get_info = ctypes.windll.psapi.GetProcessMemoryInfo
    get_info.argtypes = (wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD)
    get_info.restype = wintypes.BOOL
    counters = Counters()
    counters.size = ctypes.sizeof(counters)
    if get_info(get_process(), ctypes.byref(counters), counters.size):
        return counters.peak
    return None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="隔离运行四组检索与重排序对照")
    parser.add_argument("--dataset", type=Path, default=ROOT / "evaluation" / "retrieval_v1.jsonl")
    parser.add_argument("--corpus-dir", type=Path, default=ROOT / "evaluation" / "corpus")
    args = parser.parse_args(argv)
    started = perf_counter()
    try:
        dataset = load_dataset(args.dataset)
        files = sorted(path for path in args.corpus_dir.iterdir()
                       if path.is_file() and path.suffix.lower() in {".txt", ".md", ".pdf", ".docx"})
        labels = {label for case in dataset.cases for label in case.relevant_sources}
        if not files or labels.difference(path.name for path in files):
            raise DatasetError("语料为空或缺少标注来源。")
        run_id = "run-" + uuid4().hex
        output = ROOT / "data" / "reranker-evaluation" / run_id
        runtime = load_config("evaluation_dense", dense_path=output / "dense",
                              sparse_path=output / "sparse.sqlite3")
        config = runtime.retrieval.hybrid_config()
        if (config.top_k, config.dense_candidate_k, config.sparse_candidate_k) != (TOP_K, 20, 20):
            raise ValueError("四组对照要求两路候选各用 Top-20，最终窗口为 Top-5。")
        scorer = LocalCrossEncoder(runtime.reranker)
        scorer.load()
        output.mkdir(parents=True, exist_ok=False)
        sparse = SparseIndex(runtime.sparse_path)
        provider = SentenceTransformerProvider(runtime.embedding)
        corpus = []
        with use_runtime_config(runtime), QdrantVectorStore(runtime.vector_store) as store:
            for path in files:
                dense_document = ingest_document(path, KNOWLEDGE_BASE, provider, store)
                sparse_document = sparse.ingest_document(path, KNOWLEDGE_BASE)
                if ((dense_document.document_id, dense_document.chunk_count) !=
                    (sparse_document.document_id, sparse_document.chunk_count)):
                    raise ValueError(f"两路入库的语料不一致：{path.name}。")
                corpus.append({"source_name": path.name, "document_id": dense_document.document_id,
                               "chunk_count": dense_document.chunk_count})
            report = evaluate_reranker(dataset, HybridRetriever(provider, store, sparse, config), scorer, KNOWLEDGE_BASE)
        report.update(
            run_id=run_id, corpus=corpus, elapsed_seconds=perf_counter() - started,
            embedding=asdict(provider.info), sparse_algorithm_version=ALGORITHM_VERSION,
            sparse_tokenizer_version=TOKENIZER_VERSION,
            process_peak_working_set_bytes=_windows_peak_working_set(),
            reranker={
                "model_name": scorer.model_name, "revision": scorer.revision, "device": scorer.device,
                "load_seconds": scorer.load_seconds, "batch_size": scorer.config.batch_size,
                "max_pair_tokens": scorer.config.max_pair_tokens, "max_batch_tokens": scorer.config.max_batch_tokens,
                "snapshot_bytes": sum(FILES.values()), "score_type": "raw_logit",
                "truncation": "only_second",
            },
        )
        path = output / "reranker_report.json"
        with path.open("x", encoding="utf-8") as file:
            json.dump(report, file, ensure_ascii=False, indent=2, allow_nan=False)
    except (OSError, ValueError, DocumentParseError, sqlite3.Error) as exc:
        parser.exit(2, f"评估失败：{exc}\n")
    print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
