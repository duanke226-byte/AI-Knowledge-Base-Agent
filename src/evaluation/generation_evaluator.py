"""Evaluate the existing RAG entry point with independent generation and judgment."""

import argparse
import json
from dataclasses import asdict, dataclass, replace
from functools import partial
from pathlib import Path
from statistics import mean
from time import perf_counter
from uuid import uuid4

from src.observability import observe_llm_call, operation
from src.config import CONFIG_VERSION, ContextConfig, api_key, load_config, use_runtime_config
from src.context_builder import ContextError, ContextTokenBudget, build_context
from src.document_parser import DocumentParseError
from src.embedding import EmbeddingError, EmbeddingProvider, SentenceTransformerProvider
from src.ingestion import ingest_document
from src.llm import DeepSeekProvider, LLMError, LLMProvider, LLMResponse
from src.rag import Citation, RAGResponse, _CITATION, answer_question
from src.vector_store import QdrantVectorStore, VectorStoreError

from .dataset import load_dataset
from .generation_dataset import GenerationCase, GenerationDataset, load_generation_dataset
from .generation_judge import JSONJudge, JudgeOutputError, JudgeProvider, PROMPT_VERSION
from .generation_metrics import (
    answer_correctness_score, answer_relevancy_score, citation_accuracy, faithfulness_score, refusal_accuracy,
)
from .metrics import validate_k
from .retrieval_evaluator import ROOT, _protect_existing_databases


OUTPUT_ROOT = ROOT / "data" / "generation-evaluation"
PILOT_LIMIT = 3
REFUSAL_STATES = {"no_evidence", "insufficient_evidence"}
METRICS = (
    "faithfulness", "answer_relevancy", "answer_correctness",
    "citation_id_validity", "citation_support_rate", "refusal_accuracy",
)


class EvidenceIntegrityError(ValueError):
    """The recorded request and RAG response do not agree."""


@dataclass
class GenerationCall:
    provider: LLMProvider
    context: list | None = None
    response: LLMResponse | None = None
    elapsed: float | None = None

    def generate(self, messages: list[dict[str, str]]) -> LLMResponse:
        self.context = json.loads(messages[-1]["content"])["evidence"]
        started = perf_counter()
        try:
            self.response = self.provider.generate(messages)
            return self.response
        finally:
            self.elapsed = perf_counter() - started

    def metadata(self) -> dict:
        return {"model": self.response.model if self.response else None,
                "usage": self.response.usage if self.response else None, "api_seconds": self.elapsed}


def _verify_evidence(response: RAGResponse, context: list, *,
                     token_budget: ContextTokenBudget | None = None,
                     max_context_chars: int = ContextConfig.max_chars) -> tuple[list[str], list[str]]:
    rebuilt = build_context(response.retrieved_results, max_chars=max_context_chars, token_budget=token_budget)
    if json.loads(rebuilt.text) != context or [source.source_id for source in rebuilt.sources] != response.used_source_ids:
        raise EvidenceIntegrityError("生成请求的 Context 与 RAGResponse 不一致。")
    refused = response.status in REFUSAL_STATES
    if (response.status not in REFUSAL_STATES | {"answered", "no_citation", "invalid_citation"}
            or bool(response.retrieved_results) == (response.status == "no_evidence")
            or (not context and response.status != "no_evidence")):
        raise EvidenceIntegrityError("RAG 状态与检索结果不一致。")
    expected = {}
    for source in rebuilt.sources:
        hit = source.result
        chunk = hit.chunk
        expected[source.source_id] = Citation(source.source_id, chunk.source_name, chunk.page_number,
                                              hit.document_instance_id, chunk.chunk_id,
                                              chunk.start_offset, chunk.end_offset)
    inline_ids = {"S" + item for item in _CITATION.findall(response.answer)}
    invalid_reported = set(response.invalid_source_ids or [])
    observed = inline_ids | invalid_reported | {item.source_id for item in response.citations}
    valid = set()
    for citation in response.citations:
        if not refused and citation.source_id in inline_ids and citation == expected.get(citation.source_id):
            valid.add(citation.source_id)
    if len(response.citations) != len({item.source_id for item in response.citations}):
        raise EvidenceIntegrityError("RAGResponse 包含重复 Citation。")
    if refused and response.citations:
        raise EvidenceIntegrityError("拒答不应包含 Citation。")
    if ((response.status == "answered" and not response.citations)
            or (response.status == "no_citation" and observed)):
        raise EvidenceIntegrityError("RAG 状态与 Citation 不一致。")
    return sorted(observed), sorted(valid - invalid_reported)


def _judge_payload(case: GenerationCase, response: RAGResponse, context: list, valid: list[str],
                   correctness: bool) -> dict:
    return {"question": case.retrieval.question, "answer": response.answer,
            "context": context, "verified_citations": valid, "evaluate_correctness": correctness,
            "reference_answer": case.reference_answer if correctness else None,
            "required_facts": list(case.required_facts) if correctness else []}


def _evaluate_case(case: GenerationCase, embedding: EmbeddingProvider, store: QdrantVectorStore,
                   knowledge_base: str, generator: LLMProvider, judge: JudgeProvider, top_k: int,
                   context_config: ContextConfig, budget: ContextTokenBudget | None) -> dict:
    label = case.retrieval
    call = GenerationCall(generator)
    failures = []
    metrics = dict.fromkeys(METRICS)
    row = {**asdict(label), "reference_answer": case.reference_answer, "required_facts": list(case.required_facts),
           "response": None, "context": [], "generator": None, "judge": None, "metrics": metrics,
           "missing_context_sources": None, "failures": failures}
    try:
        response = answer_question(label.question, knowledge_base, embedding, store, call, top_k=top_k,
                                   max_context_chars=context_config.max_chars, context_token_budget=budget)
    except (EmbeddingError, VectorStoreError, ContextError, OSError) as exc:
        row["outcome"] = "retrieval_failure"
        failures.append(type(exc).__name__)
        return row
    except LLMError as exc:
        row.update(outcome="generation_error", context=call.context or [], generator=call.metadata())
        failures.append(type(exc).__name__)
        return row

    context = call.context or []
    row.update(response=asdict(response), context=context, generator=call.metadata(), outcome=response.status)
    return score_generation_response(case, response, context, judge, row, token_budget=budget,
                                     max_context_chars=context_config.max_chars)


def score_generation_response(case: GenerationCase, response: RAGResponse, context: list,
                              judge: JudgeProvider, row: dict, *,
                              token_budget: ContextTokenBudget | None = None,
                              max_context_chars: int = ContextConfig.max_chars) -> dict:
    """Apply the Phase 6.2 citation, refusal and semantic scoring rules."""
    label = case.retrieval
    failures = row["failures"]
    metrics = row["metrics"]
    if response.status in {"generation_incomplete", "generation_failed"}:
        row["outcome"] = "generation_error"
        failures.append(response.status)
        return row
    try:
        observed, valid = _verify_evidence(response, context, token_budget=token_budget,
                                          max_context_chars=max_context_chars)
    except (EvidenceIntegrityError, ContextError) as exc:
        row["outcome"] = "data_integrity_error"
        failures.append(str(exc))
        return row
    missing = sorted(set(label.relevant_sources) - {item["source_name"] for item in context})
    row["missing_context_sources"] = missing
    row["citation_validation"] = {"observed_ids": observed, "verified_ids": valid,
                                  "invalid_ids": sorted(set(observed) - set(valid))}
    if missing:
        row["outcome"] = "retrieval_failure"
        failures.append("missing_relevant_context")
    if set(observed) - set(valid):
        failures.append("invalid_citation")
    metrics["citation_id_validity"] = citation_accuracy(observed, valid).id_validity
    if response.status in {"invalid_citation", "no_citation"}:
        # A withheld draft is outside the published-answer scoring contract.
        return row

    refused = response.status in REFUSAL_STATES
    correctness = label.expected_answerability and not missing
    metrics["refusal_accuracy"] = refusal_accuracy(refused=refused,
                                                   expected_answerability=label.expected_answerability,
                                                   retrieval_missing=bool(missing))
    if metrics["refusal_accuracy"] == 0:
        failures.append("incorrect_refusal" if refused else "answered_without_reference")
    if refused:
        # A refusal contains no factual answer. Missing all required facts gives zero
        # only when the labeled sources were available to the generator.
        if correctness:
            metrics["answer_correctness"] = 0.0
        return row

    started = perf_counter()
    try:
        payload = _judge_payload(case, response, context, valid, correctness)
        judged = observe_llm_call(judge, lambda: judge.evaluate(payload), role="judge", prompt_version=PROMPT_VERSION)
    except (JudgeOutputError, LLMError) as exc:
        metadata = exc.metadata if isinstance(exc, JudgeOutputError) else None
        row["judge"] = {"api_seconds": perf_counter() - started, "error": type(exc).__name__,
                        **(metadata or {})}
        failures.append("judge_error")
        return row

    result = judged.result
    row["judge"] = asdict(judged)
    metrics["faithfulness"] = faithfulness_score([claim.supported for claim in result.claims])
    metrics["answer_relevancy"] = answer_relevancy_score(result.relevancy)
    if correctness:
        metrics["answer_correctness"] = answer_correctness_score(result.facts_covered, result.material_error)
    citation_support = [supported for claim in result.claims for supported in claim.citation_support.values()]
    metrics["citation_support_rate"] = citation_accuracy(observed, valid, citation_support).support_rate
    for metric, failure in (("faithfulness", "unfaithful_answer"), ("answer_correctness", "reference_mismatch"),
                            ("answer_relevancy", "irrelevant_answer"),
                            ("citation_support_rate", "unsupported_citation")):
        if metrics[metric] is not None and metrics[metric] < 1:
            failures.append(failure)
    return row


@operation("evaluation")
def evaluate_generation(dataset: GenerationDataset, embedding: EmbeddingProvider, store: QdrantVectorStore,
                        knowledge_base: str, generator: LLMProvider, judge: JudgeProvider, *, top_k: int = 5,
                        context: ContextConfig = ContextConfig()) -> dict:
    validate_k(top_k)
    if top_k > store.config.max_top_k:
        raise ValueError(f"K 不能超过 {store.config.max_top_k}。")
    info = embedding.info
    budget = (ContextTokenBudget(context.max_tokens, partial(embedding.count_tokens, input_type="document"))
              if context.max_tokens is not None else None)
    rows = [_evaluate_case(case, embedding, store, knowledge_base, generator, judge, top_k, context, budget)
            for case in dataset.cases]
    scales = {}
    for name in METRICS:
        scores = [row["metrics"][name] for row in rows if row["metrics"][name] is not None]
        scales[name] = {"mean": mean(scores) if scores else None, "evaluated_cases": len(scores)}
    usage = {}
    for role in ("generator", "judge"):
        calls = [row[role] for row in rows if row[role] and row[role].get("api_seconds") is not None]
        token_usage = {}
        for call in calls:
            for field in ("prompt_tokens", "completion_tokens", "total_tokens"):
                value = (call.get("usage") or {}).get(field)
                if type(value) is int and value >= 0:
                    token_usage[field] = token_usage.get(field, 0) + value
        usage[role] = {"calls": len(calls), "api_seconds": sum(call["api_seconds"] for call in calls),
                       "usage": token_usage or None}
    return {
        "configuration": {"profile": "evaluation_dense", "config_version": CONFIG_VERSION},
        "context_budget": asdict(context),
        "dataset_version": dataset.version, "retrieval_dataset_version": dataset.retrieval_version,
        "embedding": asdict(info), "knowledge_base": knowledge_base, "top_k": top_k,
        "generator_models": sorted({row["generator"]["model"] for row in rows
                                    if row["generator"] and row["generator"]["model"]}),
        "judge_models": sorted({row["judge"]["model"] for row in rows
                                if row["judge"] and row["judge"].get("model")}),
        "judge_prompt_version": PROMPT_VERSION,
        "total_cases": len(rows),
        "evaluable_cases": sum(any(value is not None for value in row["metrics"].values()) for row in rows),
        "metrics": scales, "usage": usage, "cases": rows,
        "failure_case_ids": [row["case_id"] for row in rows if row["failures"]],
    }


def render_markdown(report: dict) -> str:
    info = report["embedding"]
    lines = ["# 生成评估", "", f"- 数据集 {report['dataset_version']}（检索 {report['retrieval_dataset_version']}）",
             f"- 知识库 {report['knowledge_base']}，Top-K {report['top_k']}",
             f"- Embedding {info['model_name']}（{info['model_revision']}）",
             f"- 空间 ID {info['embedding_space_id']}",
             f"- Generator {', '.join(report['generator_models']) or '无响应'}",
             f"- Judge {', '.join(report['judge_models']) or '无响应'}，Prompt {report['judge_prompt_version']}",
             f"- 共 {report['total_cases']} 题，可评估 {report['evaluable_cases']} 题", "",
             "## 指标平均值", ""]
    for metric, values in report["metrics"].items():
        score = values["mean"]
        lines.append(f"- {metric} " + (f"{score:.6f}" if score is not None else "null")
                     + f"（{values['evaluated_cases']} 题）")
    lines += ["", "## API 用量", ""]
    for role, usage in report["usage"].items():
        lines.append(f"- {role} {usage['calls']} 次，{usage['api_seconds']:.3f} 秒，Token {usage['usage']}")
    lines += ["", "## 失败案例", "", ", ".join(report["failure_case_ids"]) or "无", "", "## 逐题记录"]
    for row in report["cases"]:
        # A verbatim JSON block retains provenance, reasons and nulls without Markdown interpolation.
        lines.extend(["", f"### {row['case_id']}", "", "~~~~json",
                      json.dumps(row, ensure_ascii=False, indent=2, allow_nan=False), "~~~~"])
    return "\n".join(lines) + "\n"


def _redact(value, secret: str):
    if not secret:
        return value
    if isinstance(value, dict):
        return {_redact(key, secret): _redact(item, secret) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_redact(item, secret) for item in value]
    if isinstance(value, str):
        return value.replace(secret, "[redacted]")
    return value


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="在独立语料库上运行生成评估")
    parser.add_argument("--allow-paid-api", action="store_true")
    parser.add_argument("--case-id", action="append", help="可重复指定 case_id")
    parser.add_argument("--max-cases", type=int)
    parser.add_argument("--confirm-full-dataset", action="store_true")
    parser.add_argument("--generator-model")
    parser.add_argument("--judge-model")
    parser.add_argument("--judge-model-version", help="供应商已确认的模型版本，可留空")
    parser.add_argument("--top-k", type=int)
    args = parser.parse_args(argv)
    if not args.allow_paid_api:
        parser.error("付费评估需要显式 --allow-paid-api。")
    try:
        retrieval = load_dataset(ROOT / "evaluation" / "retrieval_v1.jsonl")
        dataset = load_generation_dataset(ROOT / "evaluation" / "datasets" / "generation_v1.jsonl", retrieval)
        requested = set(args.case_id or [])
        unknown = requested - {case.retrieval.case_id for case in dataset.cases}
        if unknown:
            raise ValueError(f"未知 case_id：{', '.join(sorted(unknown))}")
        chosen = [case for case in dataset.cases if not requested or case.retrieval.case_id in requested]
        if args.max_cases is not None:
            validate_k(args.max_cases)
            chosen = chosen[:args.max_cases]
        if len(chosen) > PILOT_LIMIT and not args.confirm_full_dataset:
            raise ValueError("首次验证限 3 题。请选择试跑题；人工审查后才可加入 --confirm-full-dataset。")
        # Reuse the versioned synthetic corpus with a new isolated database.
        output = OUTPUT_ROOT.resolve() / ("run-" + uuid4().hex)
        overrides = {}
        if args.top_k is not None:
            overrides.update(final_top_k=args.top_k, dense_candidate_k=args.top_k, sparse_candidate_k=args.top_k)
        runtime = load_config("evaluation_dense", dense_path=output / "db", **overrides)
        secret = api_key(runtime.llm.api_key_env)
        if not secret:
            raise ValueError("运行付费评估需要配置 DeepSeek 凭据环境变量。")
        generator_config = replace(runtime.llm, model=runtime.llm.model if args.generator_model is None else args.generator_model)
        generator = DeepSeekProvider(generator_config)
        judge_config = replace(runtime.llm, max_output_tokens=4096,
                               model=runtime.llm.model if args.judge_model is None else args.judge_model)
        judge = JSONJudge(DeepSeekProvider(judge_config), model_version=args.judge_model_version)
        _protect_existing_databases(output)
        output.mkdir(parents=True, exist_ok=False)
        embedding = SentenceTransformerProvider(runtime.embedding)
        with use_runtime_config(runtime), QdrantVectorStore(runtime.vector_store) as store:
            for path in sorted((ROOT / "evaluation" / "corpus").glob("*.md")):
                ingest_document(path, "generation-evaluation", embedding, store)
            selected = GenerationDataset(dataset.version, dataset.retrieval_version, tuple(chosen))
            report = evaluate_generation(selected, embedding, store, "generation-evaluation",
                                         generator, judge, top_k=runtime.retrieval.final_top_k,
                                         context=runtime.context)
        report["requested_models"] = {"generator": generator_config.model, "judge": judge_config.model,
                                      "judge_version": args.judge_model_version}
        report = _redact(report, secret)
        (output / "generation_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False),
                                                      encoding="utf-8")
        (output / "generation_report.md").write_text(render_markdown(report), encoding="utf-8")
    except (ValueError, OSError, DocumentParseError, EmbeddingError, LLMError) as exc:
        parser.exit(2, f"评估失败：{type(exc).__name__}。\n")
    print(output)
    return int(any("judge_error" in row["failures"] or row["outcome"] in {"generation_error", "data_integrity_error"}
                   for row in report["cases"]))


if __name__ == "__main__":
    raise SystemExit(main())
