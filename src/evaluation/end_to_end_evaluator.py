"""Compare four RAG strategies on the fixed Phase 7.5 generation pilot."""

import argparse
import hashlib
import json
import shutil
import sqlite3
from dataclasses import asdict, dataclass, replace
from functools import partial
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory
from time import perf_counter
from uuid import uuid4

from src.config import CONFIG_VERSION, ContextConfig, RuntimeConfig, api_key, load_config, use_runtime_config
from src.observability import operation
from src.context_builder import ContextError, ContextTokenBudget
from src.embedding import EmbeddingError, EmbeddingProvider, SentenceTransformerProvider
from src.hybrid_retriever import HybridRetrievalError
from src.index_maintenance import IndexAlignmentError, IndexUnavailableError, check_index_alignment
from src.llm import DeepSeekProvider, LLMError, LLMProvider, LLMResponse
from src.rag import answer_question
from src.reranker import LocalCrossEncoder, PairScorer
from src.retrieval_pipeline import RerankingPipelineError, RetrievalMode, RetrievalOptions, RetrievalPipeline, RetrievalRun
from src.sparse_retriever import SparseIndex
from src.vector_store import QdrantVectorStore, VectorStoreError

from .dataset import load_dataset
from .generation_dataset import GenerationCase, GenerationDataset, load_generation_dataset
from .generation_evaluator import METRICS, _redact, score_generation_response
from .generation_judge import JSONJudge, PROMPT_VERSION

ROOT = Path(__file__).resolve().parents[2]
OUTPUT_ROOT = ROOT / "data" / "end-to-end-generation-evaluation"
CASE_IDS = ("en-05", "ja-04", "zh-01", "zh-06")
MODES = {
    "dense": RetrievalMode.DENSE,
    "dense_reranker": RetrievalMode.DENSE_RERANK,
    "hybrid": RetrievalMode.HYBRID,
    "hybrid_reranker": RetrievalMode.HYBRID_RERANK,
}
MAX_CALLS_PER_ROLE = len(CASE_IDS) * len(MODES)
RETRIEVAL_ERRORS = (EmbeddingError, VectorStoreError, ContextError, OSError, sqlite3.Error,
                    IndexUnavailableError, IndexAlignmentError, HybridRetrievalError, RerankingPipelineError)
TOKEN_FIELDS = ("prompt_tokens", "completion_tokens", "total_tokens")


def load_pilot() -> GenerationDataset:
    retrieval = load_dataset(ROOT / "evaluation" / "retrieval_v1.jsonl")
    dataset = load_generation_dataset(ROOT / "evaluation" / "datasets" / "generation_v1.jsonl", retrieval)
    return replace(dataset, cases=_pilot_cases(dataset))


def _pilot_cases(dataset: GenerationDataset) -> tuple[GenerationCase, ...]:
    selected = {case.retrieval.case_id: case for case in dataset.cases if case.retrieval.case_id in CASE_IDS}
    if selected.keys() != set(CASE_IDS):
        raise ValueError("生成评估缺少首轮固定案例。")
    return tuple(selected[case_id] for case_id in CASE_IDS)


@dataclass
class _RecordedCall:
    provider: LLMProvider
    response: LLMResponse | None = None
    payload: dict | None = None
    elapsed: float | None = None
    error: str | None = None

    def generate(self, messages: list[dict[str, str]]) -> LLMResponse:
        if self.payload is not None:
            raise RuntimeError("同一案例的同一角色只允许调用一次。")
        self.payload = json.loads(messages[-1]["content"])
        started = perf_counter()
        try:
            self.response = self.provider.generate(messages)
            return self.response
        except LLMError as exc:
            self.error = type(exc).__name__
            raise
        finally:
            self.elapsed = perf_counter() - started

    def describe(self) -> dict:
        response = self.response
        return {
            "calls": int(self.elapsed is not None),
            "model": response.model if response else None,
            "raw_content": response.content if response else None,
            "usage": response.usage if response else None,
            "finish_reason": response.finish_reason if response else None,
            "api_seconds": self.elapsed,
            "error": self.error,
        }


def _candidate_counts(trace: RetrievalRun | None) -> dict:
    if trace is None:
        return dict.fromkeys(("dense", "sparse", "unique", "reranked", "final"))
    rows = trace.candidates
    return {
        "dense": sum(row.dense_rank is not None for row in rows),
        "sparse": sum(row.sparse_rank is not None for row in rows) if trace.options.mode.hybrid else None,
        "unique": len(rows),
        "reranked": sum(row.reranker_score is not None for row in rows) if trace.options.mode.reranked else None,
        "final": len(trace.results),
    }


def _evaluate_case(case: GenerationCase, mode: str, pipeline: RetrievalPipeline, kb: str,
                   generator: LLMProvider, judge_provider: LLMProvider,
                   token_budget: ContextTokenBudget, max_context_chars: int) -> dict:
    label = case.retrieval
    generator_call = _RecordedCall(generator)
    judge_call = _RecordedCall(judge_provider)
    response = None
    trace = None

    def capture_retrieval(query: str, knowledge_base: str) -> RetrievalRun:
        nonlocal trace
        trace = pipeline(query, knowledge_base)
        return trace

    row = {
        **asdict(label),
        "reference_answer": case.reference_answer,
        "required_facts": list(case.required_facts),
        "mode": mode,
        "metrics": dict.fromkeys(METRICS),
        "failures": [],
        "retrieval_error": False,
        "generation_failure": False,
        "judge_failure": False,
        "missing_context_sources": None,
        "judge": None,
        "citation_validation": None,
    }
    try:
        response = answer_question(label.question, kb, pipeline.provider, pipeline.store, generator_call,
                                   retrieval_strategy=capture_retrieval, context_token_budget=token_budget,
                                   max_context_chars=max_context_chars)
    except RETRIEVAL_ERRORS as exc:
        row.update(outcome="retrieval_failure", retrieval_error=True)
        row["failures"].append(type(exc).__name__)
    except LLMError as exc:
        row.update(outcome="generation_error", generation_failure=True)
        row["failures"].append(type(exc).__name__)

    context = generator_call.payload["evidence"] if generator_call.payload is not None else []
    context_known = generator_call.payload is not None or response is not None
    if context_known:
        row["missing_context_sources"] = sorted(set(label.relevant_sources) -
                                                {item["source_name"] for item in context})
    if response is not None:
        row["outcome"] = response.status
        if response.status in {"generation_incomplete", "generation_failed"}:
            row.update(outcome="generation_error", generation_failure=True)
            row["failures"].append("generator_output_truncated" if response.status == "generation_incomplete"
                                   else "generator_abnormal_stop")
        else:
            score_generation_response(case, response, context, JSONJudge(judge_call), row,
                                      token_budget=token_budget, max_context_chars=max_context_chars)
            row["judge_failure"] = "judge_error" in row["failures"]
    if row["missing_context_sources"] and "missing_relevant_context" not in row["failures"]:
        row["failures"].append("missing_relevant_context")
    row.update(
        context=context,
        context_tokens=token_budget.count(context) if context_known else None,
        retrieval_failure=row["retrieval_error"] or bool(row["missing_context_sources"]),
        missing_relevant_context=(bool(row["missing_context_sources"]) if context_known else None),
        candidate_counts=_candidate_counts(trace),
        retrieval=asdict(trace) if trace is not None and response is None else None,
        response=asdict(response) if response is not None else None,
        generator=generator_call.describe(),
        judge_api=judge_call.describe(),
    )
    return row


def _usage(rows: list[dict], role: str) -> dict:
    attempts = [row[role] for row in rows if row[role]["calls"]]
    usage = {}
    for field in TOKEN_FIELDS:
        known = [value for attempt in attempts
                 if type(value := (attempt["usage"] or {}).get(field)) is int and value >= 0]
        usage[field] = sum(known) if known else None
    return {"calls": len(attempts), "reported_usage_calls": sum(item["usage"] is not None for item in attempts),
            "api_seconds": sum(item["api_seconds"] for item in attempts) if attempts else None, "tokens": usage}


def _summarize(rows: list[dict]) -> dict:
    scores = {}
    for metric in METRICS:
        values = [row["metrics"][metric] for row in rows if row["metrics"][metric] is not None]
        scores[metric] = {"mean": mean(values) if values else None, "evaluated_cases": len(values)}
    return {
        "executed_cases": len(rows),
        "metrics": scores,
        "failures": {field: sum(row[field] is True for row in rows) for field in (
            "retrieval_failure", "retrieval_error", "missing_relevant_context", "generation_failure", "judge_failure",
        )},
        "usage": {"generator": _usage(rows, "generator"), "judge": _usage(rows, "judge_api")},
    }


def _evaluation_pipelines(embedding, store, sparse_path, knowledge_base, scorer, params, *, private_snapshot):
    pairs = check_index_alignment(store, sparse_path, knowledge_base, embedding.info)
    if not pairs:
        raise IndexAlignmentError("端到端评估需要双索引中的已配对语料。")
    # Only the runner's private temporary copy has exclusive ownership of both inputs.
    # Public callers with live indexes keep the per-request check.
    snapshot = (knowledge_base, SparseIndex(sparse_path, read_only=True)) if private_snapshot else None
    pipelines = {key: RetrievalPipeline(embedding, store, replace(params, mode=mode),
                                        sparse_path=sparse_path, scorer=scorer, _verified_snapshot=snapshot)
                 for key, mode in MODES.items()}
    return pipelines, pairs


def evaluate_end_to_end(dataset: GenerationDataset, embedding: EmbeddingProvider, store: QdrantVectorStore,
                        sparse_path: Path, knowledge_base: str, generator: LLMProvider,
                        judge_provider: LLMProvider, scorer: PairScorer, *,
                        options: RetrievalOptions | None = None, context_tokens: int = 2048,
                        max_context_chars: int = ContextConfig.max_chars, stop_on_api_error: bool = False) -> dict:
    """Evaluate caller-owned indexes and recheck alignment on each Hybrid query."""
    return _evaluate_end_to_end(dataset, embedding, store, sparse_path, knowledge_base, generator,
                                judge_provider, scorer, options=options, context_tokens=context_tokens,
                                max_context_chars=max_context_chars, stop_on_api_error=stop_on_api_error,
                                private_snapshot=False)


@operation("evaluation", name="evaluate_end_to_end")
def _evaluate_end_to_end(dataset: GenerationDataset, embedding: EmbeddingProvider, store: QdrantVectorStore,
                         sparse_path: Path, knowledge_base: str, generator: LLMProvider,
                         judge_provider: LLMProvider, scorer: PairScorer, *,
                         options: RetrievalOptions | None, context_tokens: int, max_context_chars: int,
                         stop_on_api_error: bool, private_snapshot: bool) -> dict:
    ContextConfig(max_context_chars, context_tokens)
    cases = _pilot_cases(dataset)
    params = options or RetrievalOptions()
    budget = ContextTokenBudget(context_tokens, partial(embedding.count_tokens, input_type="document"))
    info = embedding.info
    pipelines, pairs = _evaluation_pipelines(embedding, store, sparse_path, knowledge_base, scorer, params,
                                            private_snapshot=private_snapshot)

    rows = []
    stopped = None
    observed_models = {"generator": set(), "judge_api": set()}
    for case in cases:
        for mode, pipeline in pipelines.items():
            row = _evaluate_case(case, mode, pipeline, knowledge_base, generator, judge_provider, budget, max_context_chars)
            rows.append(row)
            for role, observed in observed_models.items():
                if row[role]["model"]:
                    observed.add(row[role]["model"])
            if any(len(models) > 1 for models in observed_models.values()):
                stopped = {"case_id": row["case_id"], "mode": mode, "reason": "model_changed"}
            elif stop_on_api_error and (row["generator"]["error"] or row["judge_api"]["error"]):
                stopped = {"case_id": row["case_id"], "mode": mode,
                           "reason": row["generator"]["error"] or row["judge_api"]["error"]}
            if stopped:
                break
        if stopped:
            break
    return {
        "configuration": {"profile": "evaluation", "config_version": CONFIG_VERSION},
        "dataset_version": dataset.version,
        "retrieval_dataset_version": dataset.retrieval_version,
        "judge_prompt_version": PROMPT_VERSION,
        "knowledge_base": knowledge_base,
        "embedding": asdict(info),
        "paired_instances": [asdict(pair) for pair in pairs],
        "context_budget": {
            "max_tokens": context_tokens, "tokenizer": info.model_name, "revision": info.model_revision,
            "counted_input": "serialized_evidence_array_with_e5_passage_prefix_and_special_tokens",
            "max_chars": max_context_chars,
        },
        "modes": {name: {**asdict(pipeline.options), "mode": name,
                         "effective_dense_k": (params.final_top_k if pipeline.options.mode == RetrievalMode.DENSE
                                               else params.dense_candidate_k),
                         "effective_sparse_k": params.sparse_candidate_k if pipeline.options.mode.hybrid else None}
                  for name, pipeline in pipelines.items()},
        "case_ids": list(CASE_IDS),
        "planned_cases": MAX_CALLS_PER_ROLE,
        "max_requests_per_role": MAX_CALLS_PER_ROLE,
        "models": {"generator": sorted(observed_models["generator"]), "judge": sorted(observed_models["judge_api"])},
        "stopped": stopped,
        "summary": {key: _summarize([row for row in rows if row["mode"] == key]) for key in MODES},
        "totals": _summarize(rows),
        "cases": rows,
    }


def write_report(report: dict, output_root: Path, *, secret: str = "") -> Path:
    clean = _redact(report, secret)
    rendered = json.dumps(clean, ensure_ascii=False, indent=2, allow_nan=False)
    output = output_root / ("run-" + uuid4().hex)
    output.mkdir(parents=True, exist_ok=False)
    (output / "end_to_end_report.json").write_text(rendered + "\n", encoding="utf-8")
    lines = ["# Phase 7.5 端到端生成评估", "",
             f"执行方式 **{clean.get('execution_mode', 'injected_providers')}**",
             f"Judge Prompt **{clean['judge_prompt_version']}**", "",
             "| 检索模式 | " + " | ".join(METRICS) + " |",
             "| " + " | ".join(["---"] * (len(METRICS) + 1)) + " |"]
    for mode, summary in clean["summary"].items():
        values = []
        for metric in summary["metrics"].values():
            score = metric["mean"]
            values.append("null" if score is None else f"{score:.4f} (n={metric['evaluated_cases']})")
        lines.append("| " + " | ".join([mode, *values]) + " |")
    lines += ["", "## 失败与用量", "", "~~~~json",
              json.dumps(clean["totals"], ensure_ascii=False, indent=2, allow_nan=False), "~~~~",
              "", "## 逐题比较"]
    for case_id in clean["case_ids"]:
        lines.extend(["", f"### {case_id}"])
        for row in clean["cases"]:
            if row["case_id"] != case_id:
                continue
            response = row["response"] or {}
            comparison = {"question": row["question"], "status": row["outcome"],
                          "answer": row["generator"]["raw_content"], "citations": response.get("citations"),
                          "failure_flags": row["failures"], "context_tokens": row["context_tokens"]}
            lines.extend(["", f"#### {row['mode']}", "", "~~~~json",
                          json.dumps(comparison, ensure_ascii=False, indent=2, allow_nan=False), "~~~~"])
    (output / "end_to_end_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return output


def _compare_corpus(store: QdrantVectorStore, kb: str, embedding_space_id: str) -> None:
    expected = sorted((path.name, hashlib.sha256(path.read_bytes()).hexdigest())
                      for path in (ROOT / "evaluation" / "corpus").glob("*.md"))
    actual = sorted((doc.source_name, doc.document_id) for doc in store.list_documents(kb)
                    if doc.embedding_space_id == embedding_space_id)
    if not expected or actual != expected:
        raise IndexAlignmentError("评估索引的文档内容与原始合成语料不一致。")


def run_on_existing_indexes(index_run: Path, knowledge_base: str, generator: LLMProvider,
                            judge_provider: LLMProvider, *, options: RetrievalOptions | None = None,
                            context_tokens: int | None = None, stop_on_api_error: bool = False,
                            runtime: RuntimeConfig | None = None) -> dict:
    dense = index_run / "dense"
    sparse = index_run / "sparse.sqlite3"
    if not (dense / "registry.sqlite3").is_file() or not (dense / "vectors" / "meta.json").is_file():
        raise IndexUnavailableError("需要已有评估运行的 Dense 数据库。")
    if not sparse.is_file():
        raise IndexUnavailableError("需要同一评估运行的 Sparse 数据库。")
    if runtime is None:
        overrides = ({key: value for key, value in asdict(options).items() if key != "mode"}
                     if options is not None else {})
        if context_tokens is not None:
            overrides["context_tokens"] = context_tokens
        runtime = load_config("evaluation", dense_path=dense, sparse_path=sparse, **overrides)
    effective_tokens = context_tokens if context_tokens is not None else runtime.context.max_tokens
    if effective_tokens is None:
        raise ValueError("端到端评估需要 Context Token 预算。")
    embedding = SentenceTransformerProvider(runtime.embedding)
    scorer = LocalCrossEncoder(runtime.reranker)
    dataset = load_pilot()
    # The source is a closed evaluation snapshot. Qdrant opens only its temporary copy.
    with TemporaryDirectory(prefix="phase75-", dir=ROOT / "data") as scratch:
        copy = shutil.copytree(dense, Path(scratch) / "dense", ignore=shutil.ignore_patterns(".lock"))
        sparse_copy = shutil.copy2(sparse, Path(scratch) / "sparse.sqlite3")
        with use_runtime_config(runtime), QdrantVectorStore(replace(runtime.vector_store, storage_path=copy)) as store:
            _compare_corpus(store, knowledge_base, embedding.info.embedding_space_id)
            scorer.load()
            report = _evaluate_end_to_end(dataset, embedding, store, sparse_copy, knowledge_base, generator,
                                          judge_provider, scorer, options=options or runtime.retrieval,
                                          context_tokens=effective_tokens, max_context_chars=runtime.context.max_chars,
                                          stop_on_api_error=stop_on_api_error, private_snapshot=True)
    report["configuration"]["profile"] = runtime.profile
    report["configuration"]["sources"] = dict(runtime.sources)
    report["reranker"] = {"model_name": scorer.model_name, "revision": scorer.revision, "device": scorer.device}
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="在独立授权后运行固定四题 × 四模式端到端评估")
    parser.add_argument("--allow-paid-api", action="store_true")
    parser.add_argument("--index-run", type=Path, required=True, help="关闭的 Phase 7.3 评估索引目录")
    parser.add_argument("--knowledge-base", default="reranker-evaluation")
    parser.add_argument("--context-tokens", type=int)
    parser.add_argument("--top-k", type=int)
    args = parser.parse_args(argv)
    if not args.allow_paid_api:
        parser.error("真实 DeepSeek 评估需要单独授权和 --allow-paid-api。")
    try:
        overrides = {key: value for key, value in (("final_top_k", args.top_k),
                                                    ("context_tokens", args.context_tokens)) if value is not None}
        runtime = load_config("evaluation", dense_path=args.index_run / "dense",
                              sparse_path=args.index_run / "sparse.sqlite3", **overrides)
        secret = api_key(runtime.llm.api_key_env)
        if not secret:
            parser.error("未配置 DeepSeek 凭据环境变量。")
        generator = DeepSeekProvider(runtime.llm)
        judge = DeepSeekProvider(replace(runtime.llm, max_output_tokens=4096))
        report = run_on_existing_indexes(args.index_run, args.knowledge_base, generator, judge,
                                         runtime=runtime, stop_on_api_error=True)
        report["execution_mode"] = "paid_deepseek"
        report["requested_models"] = {"generator": generator.config.model, "judge": judge.config.model}
        output = write_report(report, OUTPUT_ROOT, secret=secret)
    except (ValueError, OSError, sqlite3.Error) as exc:
        parser.exit(2, f"评估失败：{type(exc).__name__}。\n")
    print(output)
    return int(bool(report["stopped"]) or any(
        row["retrieval_error"] or row["generation_failure"] or row["judge_failure"]
        or row["outcome"] == "data_integrity_error" for row in report["cases"]
    ))


if __name__ == "__main__":
    raise SystemExit(main())
