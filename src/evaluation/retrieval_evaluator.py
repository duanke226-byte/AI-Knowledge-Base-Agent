"""Index a synthetic corpus in an isolated database and score dense retrieval."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from statistics import mean
from uuid import uuid4

from src.config import CONFIG_VERSION, load_config, use_runtime_config
from src.observability import operation
from src.document_parser import DocumentParseError
from src.embedding import EmbeddingError, EmbeddingProvider, SentenceTransformerProvider
from src.ingestion import ingest_document
from src.retriever import retrieve
from src.vector_store import QdrantVectorStore, VectorStoreError

from .dataset import DatasetError, EvaluationDataset, load_dataset
from .metrics import hit_rate_at_k, mean_reciprocal_rank, precision_at_k, recall_at_k, reciprocal_rank, validate_k


ROOT = Path(__file__).resolve().parents[2]
ARTIFACT_ROOT = ROOT / "data" / "retrieval-evaluation"
KNOWLEDGE_BASE = "retrieval-evaluation"
METRIC_DEFINITIONS = {
    "recall_aggregation": "宏平均。先计算每道有证据题的唯一相关来源命中数 ÷ 该题标注来源数，再对题等权平均。"
                          "微平均会使用全体题目的命中数之和 ÷ 标注数之和，本报告未采用。",
    "precision_at_k": "来源级。先取 Retriever 的 Chunk Top-K，再按文件名保序去重，"
                      "唯一相关来源命中数 ÷ 固定 K，再对有证据题等权平均。",
    "source_identity": "按文件名精确匹配。同名文件或同名版本会被视为一个来源，"
                       "仅大小写不同的名称会被视为不同来源。当前合成语料是单一目录且文件名唯一。",
}


@operation("evaluation")
def evaluate_retrieval(dataset: EvaluationDataset, provider: EmbeddingProvider,
                       store: QdrantVectorStore, knowledge_base: str, top_k: int) -> dict:
    validate_k(top_k)
    if top_k > store.config.max_top_k:
        raise ValueError(f"K 不能超过 {store.config.max_top_k}。")
    info = provider.info
    rows = []
    rankings = []
    failures = []
    for case in dataset.cases:
        hits = retrieve(case.question, knowledge_base, provider, store, top_k=top_k)
        ranked = [hit.chunk.source_name for hit in hits]
        relevant = case.relevant_sources
        rankings.append((ranked, relevant))
        missing = [source for source in relevant if source not in ranked]
        row = {
            **asdict(case),
            "ranked_sources": list(dict.fromkeys(ranked)),
            "retrieved_results": [asdict(hit) for hit in hits],
            "recall_at_k": recall_at_k(ranked, relevant, top_k),
            "reciprocal_rank": reciprocal_rank(ranked, relevant, top_k),
            "precision_at_k": precision_at_k(ranked, relevant, top_k),
            "missing_sources": missing,
        }
        rows.append(row)
        if missing:
            failures.append(case.case_id)
    answerable = [row for row in rows if row["expected_answerability"]]
    unanswerable = [row for row in rows if not row["expected_answerability"]]
    return {
        "configuration": {"profile": "evaluation_dense", "config_version": CONFIG_VERSION},
        "dataset_version": dataset.version, "embedding": asdict(info), "knowledge_base": knowledge_base,
        "metric_definitions": METRIC_DEFINITIONS.copy(),
        "top_k": top_k, "total_cases": len(rows), "answerable_cases": len(answerable),
        "unanswerable_cases": len(unanswerable),
        "unanswerable_with_results": sum(bool(row["retrieved_results"]) for row in unanswerable),
        "recall_at_k": mean(row["recall_at_k"] for row in answerable) if answerable else None,
        "mrr": mean_reciprocal_rank(rankings, top_k),
        "hit_rate_at_k": hit_rate_at_k(rankings, top_k),
        "precision_at_k": mean(row["precision_at_k"] for row in answerable) if answerable else None,
        "cases": rows, "failure_case_ids": failures,
    }


def render_markdown(report: dict) -> str:
    model = report["embedding"]
    k = report["top_k"]
    lines = [
        "# 检索评估", "",
        f"- 数据集版本 {report['dataset_version']}",
        f"- 模型 {model['model_name']}（revision {model['model_revision']}）",
        f"- 向量空间 {model['embedding_space_id']}",
        f"- 知识库 {report['knowledge_base']}",
        f"- Top-K {k} 个切片",
        f"- 共 {report['total_cases']} 题，有证据 {report['answerable_cases']} 题，无证据 {report['unanswerable_cases']} 题",
        f"- 无证据题中返回候选的题数 {report['unanswerable_with_results']}", "",
    ]
    for label, key in ((f"Recall@{k}", "recall_at_k"), (f"MRR@{k}", "mrr"),
                       (f"Hit Rate@{k}", "hit_rate_at_k"), (f"Precision@{k}", "precision_at_k")):
        value = report[key]
        lines.append(f"- {label} " + (f"{value:.6f}" if value is not None else "不适用"))
    lines += ["", "## 指标口径与来源身份", ""]
    lines.extend(f"- {definition}" for definition in report["metric_definitions"].values())
    lines += ["", "## 失败案例", "", ", ".join(report["failure_case_ids"]) or "无", "", "## 逐题结果"]
    for row in report["cases"]:
        labels = ", ".join(row["relevant_sources"]) or "无"
        missing = ", ".join(row["missing_sources"]) or "无"
        lines += ["", f"### {row['case_id']}", "", row["question"], "",
                  f"- 人工标注 {labels}", f"- 未命中的标注来源 {missing}"]
        if row["expected_answerability"]:
            lines.append(f"- Recall {row['recall_at_k']:.6f}，"
                         f"RR {row['reciprocal_rank']:.6f}，Precision {row['precision_at_k']:.6f}")
        if not row["retrieved_results"]:
            lines.append("- 检索结果为空")
        for index, hit in enumerate(row["retrieved_results"], 1):
            chunk = hit["chunk"]
            page = f"，物理第 {chunk['page_number']} 页" if chunk["page_number"] is not None else ""
            lines.append(f"{index}. {chunk['source_name']}{page}，块 {chunk['block_index']}，"
                         f"偏移 [{chunk['start_offset']}, {chunk['end_offset']})，分数 {hit['score']:.6f}")
    return "\n".join(lines) + "\n"


def _protect_existing_databases(path: Path) -> None:
    for directory in (path, *path.parents):
        if (directory / "registry.sqlite3").exists() or (directory / "vectors" / "meta.json").exists():
            raise ValueError("评估输出路径不能位于现有知识库数据库内。")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="在独立数据库上评估检索质量")
    parser.add_argument("--dataset", type=Path, default=ROOT / "evaluation" / "retrieval_v1.jsonl")
    parser.add_argument("--corpus-dir", type=Path, default=ROOT / "evaluation" / "corpus")
    parser.add_argument("--top-k", type=int)
    parser.add_argument("--output-dir", type=Path, default=ARTIFACT_ROOT)
    parser.add_argument("--db-path", type=Path, help="必须是尚不存在的独立数据库路径")
    args = parser.parse_args(argv)
    run_id = "run-" + uuid4().hex
    output = args.output_dir.resolve() / run_id
    db_path = args.db_path.resolve() if args.db_path else output / "db"
    try:
        dataset = load_dataset(args.dataset)
        overrides = {}
        if args.top_k is not None:
            overrides.update(final_top_k=args.top_k, dense_candidate_k=args.top_k, sparse_candidate_k=args.top_k)
        runtime = load_config("evaluation_dense", dense_path=db_path, **overrides)
        _protect_existing_databases(output)
        _protect_existing_databases(db_path)
        if db_path.exists():
            raise ValueError("数据库路径已存在，请为本次评估指定新路径。")
        files = sorted(path for path in args.corpus_dir.iterdir()
                       if path.is_file() and path.suffix.lower() in {".txt", ".md", ".pdf", ".docx"})
        if not files:
            raise DatasetError("语料目录没有支持的文档。")
        labels = {source for case in dataset.cases for source in case.relevant_sources}
        absent = labels.difference(path.name for path in files)
        if absent:
            raise DatasetError(f"标注来源不在语料中：{', '.join(sorted(absent))}")
        db_path.mkdir(parents=True, exist_ok=False)
        provider = SentenceTransformerProvider(runtime.embedding)
        with use_runtime_config(runtime), QdrantVectorStore(runtime.vector_store) as store:
            indexed = [ingest_document(path, KNOWLEDGE_BASE, provider, store) for path in files]
            report = evaluate_retrieval(dataset, provider, store, KNOWLEDGE_BASE, runtime.retrieval.final_top_k)
        report["corpus"] = [{"source_name": path.name, "document_id": result.document_id,
                             "chunk_count": result.chunk_count} for path, result in zip(files, indexed, strict=True)]
        output.mkdir(parents=True, exist_ok=True)
        with (output / "retrieval_report.json").open("x", encoding="utf-8") as file:
            json.dump(report, file, ensure_ascii=False, indent=2, allow_nan=False)
        with (output / "retrieval_report.md").open("x", encoding="utf-8") as file:
            file.write(render_markdown(report))
    except (OSError, ValueError, EmbeddingError, VectorStoreError, DocumentParseError) as exc:
        parser.exit(2, f"评估失败：{exc}\n")
    print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
