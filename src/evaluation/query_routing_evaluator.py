"""Run the fixed Phase 9.1.1 routing pilot without generation or judging."""

import argparse
import json
import shutil
import sqlite3
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory
from time import perf_counter
from uuid import uuid4

from src.config import ROOT, RouterPromptVersion, active_credentials, api_key, load_config, use_runtime_config
from src.embedding import SentenceTransformerProvider
from src.llm import DeepSeekProvider, LLMError, LLMProvider, LLMResponse
from src.observability import TOKEN_FIELDS
from src.query_router import run_route, select_route
from src.reranker import LocalCrossEncoder
from src.retrieval_pipeline import RetrievalOptions, RetrievalPipeline
from src.vector_store import QdrantVectorStore

from .dataset import load_dataset
from .end_to_end_evaluator import RETRIEVAL_ERRORS, _compare_corpus
from .generation_evaluator import _redact

OUTPUT_ROOT = ROOT / "data" / "query-routing-evaluation"
DATASET = ROOT / "evaluation" / "retrieval_v1.jsonl"
MAX_CALLS = 8
PILOT_CORPUS_LANGUAGES = ("zh", "en", "ja")
HISTORICAL_MODES = {
    "dense": "Dense", "dense_reranked": "Dense + Reranker",
    "hybrid_rrf": "Hybrid", "hybrid_union_reranked": "Hybrid + Reranker",
}


@dataclass(frozen=True)
class PilotCase:
    case_id: str
    question: str
    relevant_sources: tuple[str, ...]
    scenario: str


def load_pilot() -> tuple[str, tuple[PilotCase, ...]]:
    dataset = load_dataset(DATASET)
    indexed = {row.case_id: row for row in dataset.cases}
    fixed = {"zh-01": "factual", "zh-05": "multi_source", "en-05": "cross_language",
             "ja-04": "cross_language_multi_source"}
    cases = tuple(PilotCase(case_id, indexed[case_id].question, indexed[case_id].relevant_sources, scenario)
                  for case_id, scenario in fixed.items())
    return dataset.version, cases + (
        PilotCase("extra-comparison", "请比较公司的年假制度和远程办公制度。",
                  ("annual_leave.md", "remote_work.md"), "comparison"),
        PilotCase("extra-summary", "请总结员工信息安全管理要求。", ("information_security.md",), "summarization"),
        PilotCase("extra-greeting", "你好。", (), "greeting"),
        PilotCase("extra-greeting-factual", "你好，请问公司的产假有多少天？", (), "greeting_factual"),
    )


class RoutingCall:
    """One provider attempt per case, with timing and usage independent of parsing."""

    def __init__(self, provider: LLMProvider):
        self.provider = provider
        self.attempts = 0
        self.seconds = None
        self.response = None
        self.error_type = None
        self.usage = dict.fromkeys(TOKEN_FIELDS)

    def generate(self, messages):
        if self.attempts:
            raise RuntimeError("Only one routing call is permitted per case.")
        self.attempts += 1
        start = perf_counter()
        try:
            self.response = self.provider.generate(messages)
            self.usage = _token_counts(self.response.usage)
            return self.response
        except LLMError as exc:
            self.error_type = type(exc).__name__
            details = getattr(exc, "metadata", None)
            self.usage = _token_counts(details.get("usage") if isinstance(details, dict) else None)
            raise
        finally:
            self.seconds = perf_counter() - start


def _token_counts(usage) -> dict:
    usage = usage if isinstance(usage, dict) else {}
    counts = {}
    for field, alias in zip(TOKEN_FIELDS, ("input_tokens", "output_tokens", "total_tokens"), strict=True):
        value = usage.get(field, usage.get(alias))
        counts[field] = value if type(value) is int and 0 <= value < 2**53 else None
    return counts


class OfflineRouter:
    """Scripted mode coverage for the pilot, independent of production policy."""

    def __init__(self, case: PilotCase, prompt_version: RouterPromptVersion):
        self.case = case
        self.prompt_version = prompt_version

    def generate(self, messages):
        scenario = self.case.scenario
        intent, complexity, mode = {
            "factual": ("factual", "simple", "Dense"),
            "multi_source": ("factual", "simple", "Hybrid"),
            "cross_language": ("factual", "moderate", "Dense + Reranker"),
            "cross_language_multi_source": ("multi_source", "complex", "Hybrid + Reranker"),
            "comparison": ("comparison", "moderate", "Hybrid"),
            "summarization": ("summarization", "moderate", "Dense"),
            "greeting": ("conversational", "simple", "Dense"),
            # Deliberately adversarial fixture: Python must require retrieval.
            "greeting_factual": ("conversational", "simple", "Dense"),
        }[scenario]
        budgets = json.loads(messages[-1]["content"])["budgets"]
        candidate = min(budgets["dense_candidate_top_k"], budgets["sparse_candidate_top_k"])
        if "Reranker" in mode:
            candidate = min(candidate, budgets["reranker_total_candidates"] // (2 if "Hybrid" in mode else 1))
        payload = {
            "analysis": {"language": self.case.case_id[:2] if not self.case.case_id.startswith("extra-") else "zh",
                         "intent": intent, "complexity": complexity, "requires_retrieval": not scenario.startswith("greeting"),
                         "information_need_count": _RUBRICS[scenario][3],
                         "evidence_scope": ("none" if scenario == "greeting" else
                                            "multiple_likely" if scenario in {"multi_source", "cross_language_multi_source", "comparison"}
                                            else "uncertain"),
                         "requires_rewrite": False, "requires_decomposition": complexity == "complex",
                         "reasoning_summary": "scripted offline classification"},
            "route": {"retrieval_mode": mode, "candidate_top_k": candidate,
                      "final_top_k": min(candidate, budgets["final_top_k"]),
                      "decision_reason": "scripted offline mode coverage"},
        }
        if self.prompt_version == RouterPromptVersion.V1:
            del payload["analysis"]["information_need_count"], payload["analysis"]["evidence_scope"]
        return LLMResponse(json.dumps(payload), "fake", "routing-fixture", None, "stop")


def _recall(labels: tuple[str, ...], sources: list[str]) -> dict:
    hits = [label for label in labels if label in sources]
    return {"recalled": hits, "missing": [label for label in labels if label not in hits],
            "recall_at_k": len(hits) / len(labels) if labels else None}


def _historical(index_run: Path, version: str, kb: str) -> dict:
    path = index_run / "reranker_report.json"
    payload = json.loads(path.read_text(encoding="utf-8-sig"))
    if payload["dataset_version"] != version or payload["knowledge_base"] != kb:
        raise ValueError("Phase 7 报告与验收索引的语料版本或知识库不一致。")
    return {"run_id": payload.get("run_id"), "top_k": payload["top_k"],
            "config": payload["hybrid_config"], "metrics": payload["metrics"],
            "cases": {row["case_id"]: row["ranked_sources"] for row in payload["cases"]}}


# Old expected intent, acceptable v2 intents, acceptable complexities, expected information needs.
_RUBRICS = {
    "factual": ("factual", ("factual",), ("simple",), 1),
    "multi_source": ("multi_source", ("factual", "multi_source"), ("simple", "moderate"), 2),
    "cross_language": ("factual", ("factual",), ("simple", "moderate"), 1),
    "cross_language_multi_source": ("multi_source", ("factual", "multi_source"), ("moderate", "complex"), 2),
    "comparison": ("comparison", ("comparison",), ("moderate", "complex"), 2),
    "summarization": ("summarization", ("summarization",), ("simple", "moderate"), 1),
    "greeting": ("conversational", ("conversational",), ("simple",), 0),
    "greeting_factual": ("factual", ("factual",), ("simple",), 1),
}


def _assess(scenario: str, analysis: dict | None) -> dict:
    old, intents, complexities, expected_needs = _RUBRICS[scenario]
    analysis = analysis or {}
    intent, complexity = analysis.get("intent"), analysis.get("complexity")
    needs = analysis.get("information_need_count")
    return {
        "intent_v1_exact": intent == old,
        "intent_v2_acceptable": intent in intents,
        "complexity_v2_acceptable": complexity in complexities,
        "information_needs_v2_match": None if needs is None else needs == expected_needs,
        "legacy_multi_source_gate": (intent in {"multi_source", "comparison"} and complexity in {"moderate", "complex"}
                                     if scenario.endswith("multi_source") else None),
        "expected_information_needs": expected_needs,
    }


def _aggregate(rows: list[dict]) -> dict:
    labelled = [row for row in rows if row["relevant_sources"]]
    recalls = [_recall(tuple(row["relevant_sources"]), row["retrieved_sources"][:5])["recall_at_k"]
               for row in labelled]
    dimensions = ("intent_v1_exact", "intent_v2_acceptable", "complexity_v2_acceptable",
                  "information_needs_v2_match", "legacy_multi_source_gate")
    scores = {}
    for field in dimensions:
        values = [row["assessment"][field] for row in rows if row["assessment"][field] is not None]
        scores[field] = {"passed": sum(values), "evaluated": len(values)}
    api = [row["api_seconds"] for row in rows if row["api_seconds"] is not None]
    local = [row["retrieval_seconds"] for row in rows if row["retrieval_seconds"] is not None]
    token_totals = {}
    for field in TOKEN_FIELDS:
        values = [row["api_usage"][field] for row in rows if row["api_usage"][field] is not None]
        token_totals[field] = sum(values) if values else None
    return {"cases": len(rows), **scores, "macro_recall_at_5": mean(recalls) if recalls else None,
            "full_source_coverage": {"passed": recalls.count(1.0), "evaluated": len(recalls)},
            "decision_safety": {"passed": sum(all(row["routing_checks"][key] for key in
                                                 ("retrieval_policy", "decision_within_budget")) for row in rows),
                                "evaluated": len(rows)},
            "tokens": token_totals, "api_seconds": sum(api) if api else None,
            "local_retrieval_seconds": sum(local) if local else None}


def _baseline(path: Path, version: str, cases: tuple[PilotCase, ...]) -> dict:
    report = json.loads(path.read_text(encoding="utf-8-sig"))
    rows = report["cases"]
    expected = [(case.case_id, case.question) for case in cases]
    if (report["dataset_version"] != version or report["routing_prompt_version"] != "query-understanding-v1"
            or report["execution_mode"] != "paid_router_only"
            or [(row["case_id"], row["question"]) for row in rows] != expected):
        raise ValueError("Phase 9.1.1 对照报告必须是同样 8 题的 v1 真实验收。")
    return {"report_run": path.parent.name, "prompt_version": report["routing_prompt_version"],
            "metrics": _aggregate([{**row, "assessment": _assess(case.scenario, row["analysis"])}
                                   for case, row in zip(cases, rows, strict=True)])}


def evaluate_pilot(cases, base: RetrievalOptions, max_rerank_candidates: int, make_provider, execute,
                   historical: dict, *, prompt_version: RouterPromptVersion) -> list[dict]:
    if len(cases) != MAX_CALLS:
        raise ValueError("验收范围必须为固定 8 题。")
    rows = []
    for case in cases:
        counted = RoutingCall(make_provider(case))
        route = select_route(case.question, counted, base, max_rerank_candidates=max_rerank_candidates,
                             corpus_languages=PILOT_CORPUS_LANGUAGES, prompt_version=prompt_version)
        initial = route
        run = None
        local_seconds = None
        local_error = None
        if route.greeting is None:
            def on_fallback(final):
                nonlocal route
                route = final

            started = perf_counter()
            try:
                run = run_route(route, base, lambda options: execute(case, options), on_fallback=on_fallback)
            except RETRIEVAL_ERRORS as exc:
                local_error = type(exc).__name__
            finally:
                local_seconds = perf_counter() - started

        analysis, decision = route.analysis, route.decision
        sources = [hit.chunk.source_name for hit in run.results] if run is not None else []
        historical_sources = historical["cases"].get(case.case_id, {})
        checks = {"retrieval_policy": (decision.retrieval_mode is not None if case.scenario != "greeting"
                                       else route.greeting is not None),
                  "decision_within_budget": (decision.candidate_top_k == 0 == decision.final_top_k
                                             if route.greeting is not None else
                                             1 <= decision.final_top_k <= decision.candidate_top_k <= base.dense_candidate_k
                                             and decision.final_top_k <= base.final_top_k
                                             and (not decision.retrieval_mode.hybrid
                                                  or decision.candidate_top_k <= base.sparse_candidate_k)
                                             and (not decision.retrieval_mode.reranked or decision.candidate_top_k *
                                                  (2 if decision.retrieval_mode.hybrid else 1) <= max_rerank_candidates))}
        analysis_data = asdict(analysis) if analysis else None
        rows.append({
            **asdict(case), "analysis": analysis_data, "decision": asdict(decision),
            "assessment": _assess(case.scenario, analysis_data),
            "recommended_mode": route.recommended_mode, "executed_mode": run.options.mode if run else None,
            "recommendation_reason": initial.decision.decision_reason if not initial.decision.fallback_used else None,
            "fallback_reason": decision.decision_reason if decision.fallback_used else None,
            "routing_checks": checks, "retrieved_sources": sources,
            "retrieval_quality": _recall(case.relevant_sources, sources) if run is not None else None,
            "historical_recall": {HISTORICAL_MODES[mode]: _recall(case.relevant_sources, names)
                                  for mode, names in historical_sources.items() if mode in HISTORICAL_MODES},
            "api_attempts": counted.attempts, "api_seconds": counted.seconds, "api_error_type": counted.error_type,
            "api_usage": counted.usage, "retrieval_seconds": local_seconds, "retrieval_error_type": local_error,
            "router_model": counted.response.model if counted.response else None,
        })
        if counted.error_type:
            break
    return rows


def _render_markdown(report: dict) -> str:
    def cell(value):
        return "N/A" if value is None else str(value).replace("|", r"\|").replace("\n", " ")

    def elapsed(value):
        return None if value is None else f"{value * 1000:.1f}"

    lines = ["# Phase 9.1 查询路由验收", "",
             f"- 运行模式 {report['execution_mode']}，Prompt {report['routing_prompt_version']}，数据集 {report['dataset_version']}，"
             f"已执行 {len(report['cases'])}/{MAX_CALLS} 题",
             f"- 路由调用 {report['router_attempts']} 次，真实 API 调用 {report['paid_api_attempts']} 次",
             f"- Phase 7 对照运行 {report['phase7']['run_id']}，Top-K {report['phase7']['top_k']}",
             "- Phase 7 召回值为历史参考，模式没有唯一标准答案。Fake 运行仅检查流程。",
             "- 旧标准把多来源和意图、复杂度绑定。新标准分别评分。旧报告缺少需求数，显示 N/A。",
             "- 来源 Recall@5 使用返回窗口的前五项，窗口不足五项时保留实际结果。无标注来源为 N/A。", "",
             "| 指标 | v1 真实基准 | 本次运行 |",
             "|---|---:|---:|"]
    before = (report["baseline"] or {}).get("metrics", {})
    after = report["metrics"]
    for label, key in (
        ("意图匹配（旧标准）", "intent_v1_exact"), ("意图可接受（新标准）", "intent_v2_acceptable"),
        ("复杂度可接受（新标准）", "complexity_v2_acceptable"), ("信息需求数正确（新标准）", "information_needs_v2_match"),
        ("多来源门槛（旧标准）", "legacy_multi_source_gate"), ("宏平均 Recall@5", "macro_recall_at_5"),
        ("完整来源召回", "full_source_coverage"), ("决策安全", "decision_safety"),
        ("API 累计秒数", "api_seconds"), ("本地检索累计秒数", "local_retrieval_seconds"),
    ):
        def display(value):
            if isinstance(value, dict):
                return f"{value['passed']}/{value['evaluated']}" if value["evaluated"] else "N/A"
            return f"{value:.3f}" if isinstance(value, float) else cell(value)
        lines.append(f"| {label} | {display(before.get(key))} | {display(after.get(key))} |")
    for label, key in zip(("输入 Token", "输出 Token", "总 Token"), TOKEN_FIELDS, strict=True):
        lines.append(f"| {label} | {cell(before.get('tokens', {}).get(key))} | {cell(after['tokens'][key])} |")
    lines += ["",
             "| 案例 | 意图／复杂度 | 模型要求检索 | 建议改写／拆解 | 推荐 → 执行 | 降级原因 | 召回标注来源 | Recall | API ms | 输入／输出／总 Token | 本地检索 ms |",
             "|---|---|---|---|---|---|---|---:|---:|---|---:|"]
    for row in report["cases"]:
        analysis, stats, usage = row["analysis"] or {}, row["retrieval_quality"] or {}, row["api_usage"]
        values = (row["case_id"], f"{cell(analysis.get('intent'))} / {cell(analysis.get('complexity'))}",
                  analysis.get("requires_retrieval"), f"{cell(analysis.get('requires_rewrite'))} / {cell(analysis.get('requires_decomposition'))}",
                  f"{cell(row['recommended_mode'])} → {cell(row['executed_mode'])}", row["fallback_reason"],
                  ", ".join(stats.get("recalled", ())) or None, stats.get("recall_at_k"),
                  elapsed(row["api_seconds"]), " / ".join(cell(usage[field]) for field in TOKEN_FIELDS),
                  elapsed(row["retrieval_seconds"]))
        lines.append("| " + " | ".join(cell(value) for value in values) + " |")
    for row in report["cases"]:
        lines += ["", f"## {row['case_id']}", "", row["question"], "",
                  f"- 路由依据 {cell(row['recommendation_reason'] or row['decision']['decision_reason'])}",
                  f"- 独立信息需求数 {cell((row['analysis'] or {}).get('information_need_count'))}，"
                  f"证据范围估计 {cell((row['analysis'] or {}).get('evidence_scope'))}",
                  f"- 人工口径评分 {', '.join(f'{key}={cell(value)}' for key, value in row['assessment'].items())}",
                  f"- 路由规则检查 {', '.join(f'{key}={value}' for key, value in row['routing_checks'].items())}",
                  f"- 错误 {cell(row['api_error_type'] or row['retrieval_error_type'])}"]
        if row["historical_recall"]:
            history = ", ".join(f"{mode}={cell(result['recall_at_k'])}"
                                for mode, result in row["historical_recall"].items())
            lines.append(f"- Phase 7 各模式来源召回 {history}")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="在已有 Phase 7 快照副本上评估固定 8 题的查询路由")
    parser.add_argument("--index-run", type=Path, required=True, help="关闭的 Phase 7.3 评估快照")
    parser.add_argument("--knowledge-base", default="reranker-evaluation")
    parser.add_argument("--baseline-report", type=Path, help="Phase 9.1.1 同样 8 题的真实 JSON 报告")
    parser.add_argument("--prompt-version", choices=tuple(RouterPromptVersion),
                        help="显式选择 Router Prompt，优先于环境变量")
    parser.add_argument("--allow-paid-api", action="store_true", help="人工授权后才使用，最多 8 次路由请求")
    args = parser.parse_args(argv)
    dense, sparse = args.index_run / "dense", args.index_run / "sparse.sqlite3"
    try:
        version, cases = load_pilot()
        baseline = _baseline(args.baseline_report, version, cases) if args.baseline_report else None
        historical = _historical(args.index_run, version, args.knowledge_base)
        if not (dense / "registry.sqlite3").is_file() or not (dense / "vectors" / "meta.json").is_file() or not sparse.is_file():
            raise ValueError("需要已有的双索引评估快照。")
        overrides = {"router_prompt_version": args.prompt_version} if args.prompt_version is not None else {}
        runtime = load_config("evaluation", dense_path=dense, sparse_path=sparse, observability_enabled=False,
                              **overrides)
        if args.allow_paid_api and args.baseline_report is None:
            raise ValueError("真实对照验收必须指定 v1 真实基准报告。")
        if args.allow_paid_api and not api_key(runtime.llm.api_key_env):
            raise ValueError("未配置 DeepSeek 凭据环境变量。")
        provider = SentenceTransformerProvider(runtime.embedding)
        scorer = LocalCrossEncoder(runtime.reranker)
        llm = (DeepSeekProvider(replace(runtime.llm, max_output_tokens=min(runtime.llm.max_output_tokens, 512)))
               if args.allow_paid_api else None)
        make_provider = (lambda _case: llm) if llm is not None else (
            lambda case: OfflineRouter(case, runtime.router_prompt_version))
        with TemporaryDirectory(prefix="phase912-", dir=ROOT / "data") as scratch:
            dense_copy = shutil.copytree(dense, Path(scratch) / "dense", ignore=shutil.ignore_patterns(".lock"))
            sparse_copy = shutil.copy2(sparse, Path(scratch) / "sparse.sqlite3")
            with use_runtime_config(runtime), QdrantVectorStore(replace(runtime.vector_store, storage_path=dense_copy)) as store:
                _compare_corpus(store, args.knowledge_base, provider.info.embedding_space_id)
                scorer.load()

                def execute(case, options):
                    pipeline = RetrievalPipeline(provider, store, options, sparse_path=sparse_copy, scorer=scorer)
                    return pipeline(case.question, args.knowledge_base)

                rows = evaluate_pilot(cases, runtime.retrieval, runtime.reranker.max_candidates, make_provider,
                                      execute, historical, prompt_version=runtime.router_prompt_version)
        attempts = sum(row["api_attempts"] for row in rows)
        for row in rows:
            row["router_call_seconds"] = row["api_seconds"]
            if not args.allow_paid_api:
                row["api_seconds"] = None
                row["api_attempts"] = 0
        report = {"execution_mode": "paid_router_only" if args.allow_paid_api else "offline_fake_router",
                  "dataset_version": version, "routing_prompt_version": runtime.router_prompt_version,
                  "router_attempts": attempts, "paid_api_attempts": attempts if args.allow_paid_api else 0,
                  "budget": asdict(runtime.retrieval), "phase7": {key: value for key, value in historical.items() if key != "cases"},
                  "baseline": baseline, "metrics": _aggregate(rows),
                  "corpus_languages": PILOT_CORPUS_LANGUAGES if runtime.router_prompt_version == RouterPromptVersion.V2 else (),
                  "cases": rows}
        with use_runtime_config(runtime):
            for secret in active_credentials():
                report = _redact(report, secret)
        output = OUTPUT_ROOT / ("run-" + uuid4().hex)
        output.mkdir(parents=True, exist_ok=False)
        (output / "routing_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False),
                                                   encoding="utf-8")
        (output / "routing_report.md").write_text(_render_markdown(report), encoding="utf-8")
    except (KeyError, ValueError, OSError, sqlite3.Error) as exc:
        parser.exit(2, f"验收失败：{type(exc).__name__}。\n")
    print(output)
    return int(any(row["api_error_type"] or row["retrieval_error_type"] or
                  not all(row["routing_checks"].values()) for row in rows))


if __name__ == "__main__":
    raise SystemExit(main())
