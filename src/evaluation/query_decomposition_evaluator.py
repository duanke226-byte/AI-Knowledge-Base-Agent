"""Offline decomposition comparison on an isolated copy of the evaluation corpus."""

import argparse
import json
import shutil
from dataclasses import asdict, dataclass, replace
from functools import partial
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory
from time import perf_counter
from uuid import uuid4

from ..config import ROOT, load_config, use_runtime_config
from ..context_builder import ContextTokenBudget
from ..decomposition_rag import generate_decomposed_answer, prepare_decomposed_answer, retrieve_sub_questions
from ..embedding import SentenceTransformerProvider
from ..llm import LLMResponse
from ..multi_query_retrieval import retrieve_multi_query
from ..query_decomposer import PROMPT_VERSION, decompose_query
from ..rag import generate_answer, prepare_answer
from ..reranker import LocalCrossEncoder
from ..retrieval_pipeline import RetrievalMode, RetrievalOptions, RetrievalPipeline
from ..vector_store import QdrantVectorStore
from .dataset import EvaluationCase, load_dataset
from .end_to_end_evaluator import _compare_corpus
from .metrics import recall_at_k, reciprocal_rank

TOP_K, CANDIDATE_BUDGET = 5, 20
GROUPS = {"A": RetrievalMode.DENSE, "B": RetrievalMode.DENSE_RERANK, "C": RetrievalMode.DENSE_RERANK}


@dataclass(frozen=True)
class FixtureNeed:
    question: str
    excerpt: str
    source: str | None
    fact: str | None


N = FixtureNeed
NEEDS = {
    "zh-03": (
        N("买一台 7000 元的办公设备需要谁批准？", "需要谁批准", "procurement.md", "须经部门负责人批准"),
        N("买一台 7000 元的办公设备要几家报价？", "要几家报价", "procurement.md", "至少两家供应商报价"),
    ),
    "zh-04": (
        N("公司笔记本丢失后多久内报告？", "多久内报告", "information_security.md", "须在 1 小时内"),
        N("公司笔记本丢失后工单里要写什么？", "工单里要写什么", "incident_reporting.md", "発生時刻、影響範囲、既に講じた対策"),
    ),
    "zh-05": (
        N("在家访问公司内部系统时，要使用什么网络？", "什么网络", "remote_work.md", "会社指定のVPN"),
        N("在家访问公司内部系统时，要使用什么认证方式？", "认证方式", "information_security.md", "必须启用多因素认证"),
    ),
    "ja-04": (
        N("銀行口座変更の締切はいつですか？", "銀行口座変更の締切", "payroll.md", "Bank account changes must reach payroll by the 15th"),
        N("出張領収書の提出期限はいつですか？", "出張領収書の提出期限", "travel_expenses.md", "Submit itemized receipts within 15 calendar days"),
    ),
    "en-04": (
        N("What is the notice period for a three-day vacation?", "a three-day vacation", "annual_leave.md", "须提前 5 个工作日"),
        N("What is the notice period for an international business trip?", "an international business trip", "travel_expenses.md",
          "Submit international travel requests at least 10 business days"),
    ),
    "zh-06": (
        N("公司的产假时长是多少？", "产假时长", None, None),
        N("公司的产假工资发放规则是什么？", "产假工资发放规则", None, None),
    ),
    "comparison": (
        N("公司的年假制度如何规定带薪年假？", "年假制度", "annual_leave.md", "10 天带薪年假"),
        N("公司的远程办公制度如何规定在宅工作的时长？", "远程办公制度", "remote_work.md", "週に最大2日"),
    ),
    "partial": (
        N("正式员工有多少天带薪年假？", "多少天带薪年假", "annual_leave.md", "10 天带薪年假"),
        N("公司的产假时长是多少？", "产假时长", None, None),
    ),
}
SUPPLEMENT = (
    EvaluationCase("comparison", "请比较公司的年假制度和远程办公制度。", ("annual_leave.md", "remote_work.md"), True),
    EvaluationCase("partial", "正式员工有多少天带薪年假，公司的产假时长是多少？", ("annual_leave.md",), True),
)


def _fact_ids(entries: list[dict], needs: tuple[FixtureNeed, ...]) -> list[str | None]:
    return [next((entry["source_id"] for entry in entries
                  if entry["source_name"] == need.source and need.fact in entry["text"]), None)
            if need.fact is not None else None for need in needs]


class FixtureDecomposer:
    def __init__(self, needs: tuple[FixtureNeed, ...]):
        self.needs = needs

    def generate(self, messages):
        body = {"plan_type": "independent" if self.needs else "single", "decomposition_reason": "固定离线标注",
                "sub_questions": [{"sub_question_id": f"Q{index}", "question": need.question,
                                   "information_need": need.excerpt, "depends_on": []}
                                  for index, need in enumerate(self.needs, 1)]}
        return LLMResponse(json.dumps(body, ensure_ascii=False), "fake", "fixture-decomposer", None, "stop")


class FixtureGenerator:
    def __init__(self, case: EvaluationCase, needs: tuple[FixtureNeed, ...]):
        self.case, self.needs, self.calls = case, needs, 0

    def generate(self, messages):
        self.calls += 1
        payload = json.loads(messages[-1]["content"])
        entries = payload["evidence"]
        if "sub_questions" in payload:
            ids = _fact_ids(entries, self.needs)
            text = json.dumps({"answers": [
                {"sub_question_id": row["sub_question_id"], "answer": f"{need.fact} [{source_id}]" if source_id else None}
                for row, need, source_id in zip(payload["sub_questions"], self.needs, ids, strict=True)
            ]}, ensure_ascii=False)
        else:
            clipped = [f"{entry['text']} [{entry['source_id']}]" for entry in entries
                       if entry["source_name"] in self.case.relevant_sources]
            text = "\n".join(clipped) or "INSUFFICIENT_EVIDENCE"
        return LLMResponse(text, "fake", "fixture-generator", None, "stop")


def _group_case(case, needs, mode, use_decomposition, provider, store, scorer, kb, context_config):
    started = perf_counter()
    options = RetrievalOptions(mode, dense_candidate_k=CANDIDATE_BUDGET, final_top_k=TOP_K)
    pipeline = RetrievalPipeline(provider, store, options, scorer=scorer if mode.reranked else None)
    plan = decompose_query(case.question, FixtureDecomposer(needs)) if use_decomposition else None
    if plan and needs and not plan.applied:
        raise ValueError(f"{case.case_id}: fixture decomposition rejected ({plan.fallback_reason})")
    generator = FixtureGenerator(case, needs)
    budget = (ContextTokenBudget(context_config.max_tokens, partial(provider.count_tokens, input_type="document"))
              if context_config.max_tokens is not None else None)
    if plan and plan.applied:
        multi = retrieve_sub_questions(pipeline, plan, kb, candidate_budget=CANDIDATE_BUDGET)
        prepared = prepare_decomposed_answer(plan, kb, multi, max_context_chars=context_config.max_chars,
                                             token_budget=budget)
        result = generate_decomposed_answer(prepared, generator)
        evidence = prepared.answer
    else:
        multi = retrieve_multi_query(pipeline, case.question, (), kb, candidate_budget=CANDIDATE_BUDGET)
        evidence = prepare_answer(case.question, kb, multi.retrieval.results, retrieval=multi.retrieval,
                                  max_context_chars=context_config.max_chars, context_token_budget=budget)
        result = generate_answer(evidence, generator)
    run = multi.retrieval
    labeled_needs = []
    context_ids = _fact_ids(json.loads(evidence.context_text), needs)
    for index, (need, source_id) in enumerate(zip(needs, context_ids, strict=True), 1):
        retrieved = multi.queries[index].hits if plan and plan.applied else multi.queries[0].hits
        labeled_needs.append({
            "need": asdict(need),
            "candidate_source_hit": (any(hit.chunk.source_name == need.source for hit in retrieved) if need.source else None),
            "context_fact_hit": (bool(source_id) if need.fact else None),
        })
    ranked = [hit.chunk.source_name for hit in run.results]
    return {
        **asdict(case), "ranked_sources": ranked, "context_sources": [hit.chunk.source_name for hit in evidence.sources.values()],
        "recall_at_5": recall_at_k(ranked, case.relevant_sources, TOP_K),
        "mrr_at_5": reciprocal_rank(ranked, case.relevant_sources, TOP_K),
        "complete_context_sources": (set(case.relevant_sources) <= {hit.chunk.source_name for hit in evidence.sources.values()}
                                     if case.relevant_sources else None),
        "annotated_needs": labeled_needs, "plan": asdict(plan) if plan else None,
        "coverage": [asdict(item) for item in result.coverage] if plan and plan.applied else [],
        "searches": len(multi.queries), "candidate_slots": sum(item.dense_limit for item in multi.queries),
        "unique_candidates": len(multi.fused), "rerank_pairs": len(multi.fused) if run.rerank_seconds is not None else 0,
        "retrieval_seconds": run.retrieval_seconds, "rerank_seconds": run.rerank_seconds,
        "fake_generator_calls": generator.calls, "status": result.status,
        "citations": [asdict(item) for item in result.citations], "answer": result.answer,
        "latency_seconds": perf_counter() - started, "api_tokens": None, "api_seconds": None,
    }


def _average(values):
    measured = [value for value in values if value is not None]
    return mean(measured) if measured else None


def _summary(rows):
    labeled = [item for row in rows for item in row["annotated_needs"]]
    return {
        "recall_at_5": _average(row["recall_at_5"] for row in rows),
        "mrr_at_5": _average(row["mrr_at_5"] for row in rows),
        "complete_source_rate": _average(row["recall_at_5"] == 1 if row["recall_at_5"] is not None else None for row in rows),
        "complete_context_source_rate": _average(row["complete_context_sources"] for row in rows),
        "need_candidate_source_rate": _average(item["candidate_source_hit"] for item in labeled),
        "context_fact_rate": _average(item["context_fact_hit"] for item in labeled),
        "need_labels": sum(item["context_fact_hit"] is not None for item in labeled),
        "searches": sum(row["searches"] for row in rows),
        "rerank_pairs": sum(row["rerank_pairs"] for row in rows),
        "retrieval_seconds": sum(row["retrieval_seconds"] for row in rows),
        "rerank_seconds": sum(row["rerank_seconds"] or 0 for row in rows),
        "latency_seconds": sum(row["latency_seconds"] for row in rows),
    }


def evaluate(cases, provider, store, scorer, kb, context_config):
    groups = {}
    for group, mode in GROUPS.items():
        rows = [_group_case(case, NEEDS.get(case.case_id, ()), mode, group == "C", provider, store, scorer, kb, context_config)
                for case in cases]
        groups[group] = {"summary": _summary(rows), "cases": rows}
    return groups


def render_markdown(report):
    lines = ["# Phase 9.3 离线问题拆解对照", "",
             "Fake Decomposer 与 Fake Generator 验证流程，所有检索使用真实本地模型。付费请求为 0，API 用量为 N/A。",
             "每题共享 20 个候选槽位和同一 Context 上限。C 组拆解问题与计划也计入输入预算。",
             "文件命中与事实覆盖分别统计。事实覆盖只检查预标注文件中的指定文本片段。", "",
             "| 组 | Recall@5 | MRR@5 | 完整来源 | Context 完整来源 | 需求候选来源 | Context 标注事实 | 搜索次数 | 重排对数 | 检索秒 | 重排秒 | 总耗时秒 |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for group, value in report["groups"].items():
        values = [f"{metric:.4f}" if isinstance(metric, float) else str(metric)
                  for key, metric in value["summary"].items() if key != "need_labels"]
        lines.append(f"| {group} | " + " | ".join(values) + " |")
    for case_id in ("zh-05", "ja-04", "comparison", "partial", "zh-06"):
        lines.extend(["", f"## {case_id}", ""])
        for group, value in report["groups"].items():
            row = next(item for item in value["cases"] if item["case_id"] == case_id)
            lines.append(f"- {group} · Top-5 {'、'.join(row['ranked_sources'])} · {row['status']}")
    return "\n".join(lines) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description="在关闭的评估快照副本上运行 Fake Decomposer 对照")
    parser.add_argument("--index-run", type=Path, required=True)
    args = parser.parse_args(argv)
    dense = args.index_run / "dense"
    if not (dense / "registry.sqlite3").is_file() or not (dense / "vectors" / "meta.json").is_file():
        parser.error("需要已有的 Phase 7.3 Dense 评估快照。")
    runtime = load_config("evaluation", dense_path=dense, observability_enabled=False)
    provider, scorer = SentenceTransformerProvider(runtime.embedding), LocalCrossEncoder(runtime.reranker)
    dataset = load_dataset(ROOT / "evaluation" / "retrieval_v1.jsonl")
    kb = "reranker-evaluation"
    with TemporaryDirectory(prefix="phase93-", dir=ROOT / "data") as scratch:
        copied = shutil.copytree(dense, Path(scratch) / "dense", ignore=shutil.ignore_patterns(".lock"))
        with use_runtime_config(runtime), QdrantVectorStore(replace(runtime.vector_store, storage_path=copied)) as store:
            _compare_corpus(store, kb, provider.info.embedding_space_id)
            scorer.load()
            groups = evaluate(dataset.cases + SUPPLEMENT, provider, store, scorer, kb, runtime.context)
    report = {"execution_mode": "offline_fixtures", "dataset_version": dataset.version, "supplement_version": 1,
              "original_case_count": len(dataset.cases), "supplement_case_count": len(SUPPLEMENT),
              "paid_api_calls": 0, "prompt_version": PROMPT_VERSION, "index_run": args.index_run.name,
              "knowledge_base": kb, "candidate_budget": CANDIDATE_BUDGET, "final_top_k": TOP_K,
              "context_budget": asdict(runtime.context), "embedding": asdict(provider.info),
              "reranker": {"model": scorer.model_name, "revision": scorer.revision}, "groups": groups}
    output = ROOT / "data" / "query-decomposition-evaluation" / ("run-" + uuid4().hex)
    output.mkdir(parents=True, exist_ok=False)
    (output / "decomposition_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False),
                                                      encoding="utf-8")
    (output / "decomposition_report.md").write_text(render_markdown(report), encoding="utf-8")
    print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
