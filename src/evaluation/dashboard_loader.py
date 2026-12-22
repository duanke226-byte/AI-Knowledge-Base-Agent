"""Read saved evaluation reports without importing the evaluation runtime."""

import json
import math
import os
from dataclasses import dataclass, field
from pathlib import Path

RETRIEVAL_METRICS = {
    "recall_at_k": "Recall@K",
    "mrr": "MRR@K",
    "hit_rate_at_k": "Hit Rate@K",
    "precision_at_k": "Precision@K",
}
GENERATION_METRICS = {
    "faithfulness": "Faithfulness",
    "answer_relevancy": "Answer Relevancy",
    "answer_correctness": "Answer Correctness",
    "citation_id_validity": "Citation ID Validity",
    "citation_support_rate": "Citation Support Rate",
    "refusal_accuracy": "Refusal Accuracy",
}
FAILURE_LABELS = {
    "retrieval_failure": "Retrieval Failure",
    "unfaithful_answer": "Generation Faithfulness Failure",
    "citation_failure": "Citation Failure",
    "incorrect_refusal": "Incorrect Refusal",
    "missing_relevant_context": "Missing Relevant Context",
    "other": "其他报告异常",
}
REPORT_FILES = {
    "retrieval": {"retrieval_report.json": "retrieval"},
    "generation": {
        "generation_report.json": "generation",
        "judge_adversarial.json": "adversarial",
        "judge_adversarial_v2.json": "adversarial",
    },
}


@dataclass(frozen=True)
class MetricSummary:
    value: float | None
    sample_count: int | None


@dataclass(frozen=True)
class RetrievedChunk:
    chunk_rank: int
    source_rank: int | None
    source_name: str | None
    score: float | None
    hit: bool | None
    text: str | None
    page_number: int | None


@dataclass(frozen=True)
class CaseSummary:
    case_id: str
    question: str | None
    language: str | None
    answerable: bool | None
    relevant_sources: tuple[str, ...] | None
    retrieved: tuple[RetrievedChunk, ...] | None
    failures: tuple[str, ...]
    failure_categories: tuple[str, ...]
    missing_sources: tuple[str, ...] | None
    metrics: dict[str, float | None]
    answer: str | None = None
    rag_status: str | None = None
    outcome: str | None = None
    context: list[dict] | None = None
    citations: list[dict] | None = None
    citation_validation: dict | None = None
    judge_result: dict | None = None
    judge_error: str | None = None


@dataclass(frozen=True)
class RunSummary:
    report_id: str
    run_id: str
    kind: str
    dataset_version: str | None
    timestamp: str | None
    top_k: int | None
    embedding_model: str | None
    generator_models: tuple[str, ...]
    judge_models: tuple[str, ...]
    prompt_version: str | None
    total_cases: int | None
    cases: tuple[CaseSummary, ...]
    metrics: dict[str, MetricSummary]
    answerable_cases: int | None = None
    no_evidence_cases: int | None = None
    evaluable_cases: int | None = None
    metric_definitions: dict[str, str] = field(default_factory=dict)


@dataclass
class DashboardReports:
    runs: list[RunSummary] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def _object(value) -> dict:
    return value if isinstance(value, dict) else {}


def _objects(value) -> list[dict] | None:
    return [item for item in value if isinstance(item, dict)] if isinstance(value, list) else None


def _text(value) -> str | None:
    return value if isinstance(value, str) and value.strip() else None


def _strings(value) -> tuple[str, ...] | None:
    if isinstance(value, list) and all(_text(item) is not None for item in value):
        return tuple(value)
    return None


def _count(value) -> int | None:
    return value if type(value) is int and value >= 0 else None


def _metric(value) -> float | None:
    return float(value) if type(value) in (int, float) and 0 <= value <= 1 else None


def _score(value) -> float | None:
    if type(value) in (int, float) and -1 <= value <= 1 and math.isfinite(value):
        return float(value)
    return None


def _retrieved(value, relevant: tuple[str, ...] | None) -> tuple[RetrievedChunk, ...] | None:
    if not isinstance(value, list):
        return None
    ranks: dict[str, int] = {}
    hits = []
    for rank, item in enumerate(value, 1):
        hit = _object(item)
        chunk = _object(hit.get("chunk"))
        source = _text(chunk.get("source_name"))
        source_rank = ranks.setdefault(source, len(ranks) + 1) if source is not None else None
        matched = source in relevant if source is not None and relevant else None
        hits.append(RetrievedChunk(rank, source_rank, source, _score(hit.get("score")), matched,
                                   _text(chunk.get("text")), _count(chunk.get("page_number"))))
    return tuple(hits)


def _failure_categories(failures, metrics, outcome, missing, validation, failed) -> tuple[str, ...]:
    flags = {
        "retrieval_failure": outcome == "retrieval_failure",
        "unfaithful_answer": "unfaithful_answer" in failures or
        (metrics.get("faithfulness") is not None and metrics["faithfulness"] < 1),
        "citation_failure": outcome in {"no_citation", "invalid_citation"} or
        bool(validation.get("invalid_ids")) or
        bool({"invalid_citation", "unsupported_citation"}.intersection(failures)) or
        any(metrics.get(key) is not None and metrics[key] < 1
            for key in ("citation_id_validity", "citation_support_rate")),
        "incorrect_refusal": "incorrect_refusal" in failures,
        "missing_relevant_context": bool(missing) or "missing_relevant_context" in failures,
    }
    categories = tuple(key for key, active in flags.items() if active)
    return categories or (("other",) if failed or failures else ())


def _case(row: dict, kind: str, flagged: tuple[str, ...]) -> CaseSummary:
    case_id = _text(row.get("case_id"))
    if case_id is None:
        raise ValueError("案例缺少 case_id")
    prefix = case_id.partition("-")[0]
    language = _text(row.get("language")) or (prefix if prefix in {"zh", "en", "ja"} else None)
    relevant = _strings(row.get("relevant_sources"))
    answerable = row.get("expected_answerability")
    answerable = answerable if type(answerable) is bool else None
    if kind == "retrieval":
        missing = _strings(row.get("missing_sources"))
        failed = bool(missing) or case_id in flagged
        return CaseSummary(
            case_id, _text(row.get("question")), language, answerable, relevant,
            _retrieved(row.get("retrieved_results"), relevant), (),
            ("retrieval_failure",) if failed else (), missing,
            {key: _metric(row.get(key)) for key in ("recall_at_k", "reciprocal_rank", "precision_at_k")},
        )

    response = _object(row.get("response"))
    judge = _object(row.get("judge"))
    validation = _object(row.get("citation_validation"))
    metrics = {key: _metric(_object(row.get("metrics")).get(key)) for key in GENERATION_METRICS}
    missing = _strings(row.get("missing_context_sources"))
    failures = _strings(row.get("failures")) or ()
    outcome = _text(row.get("outcome"))
    categories = _failure_categories(failures, metrics, outcome, missing, validation, case_id in flagged)
    return CaseSummary(
        case_id, _text(row.get("question")), language, answerable, relevant,
        _retrieved(response.get("retrieved_results"), relevant), failures, categories, missing, metrics,
        answer=_text(response.get("answer")), rag_status=_text(response.get("status")),
        outcome=outcome, context=_objects(row.get("context")),
        citations=_objects(response.get("citations")), citation_validation=validation or None,
        judge_result=_object(judge.get("result")) or None,
        judge_error=_text(judge.get("error")),
    )


def _adversarial_case(report: dict) -> dict:
    if not isinstance(report.get("original_context"), list) or not isinstance(report.get("metrics"), dict):
        raise ValueError("对抗报告缺少原始 Context 或指标对象")
    citation = _object(report.get("citation"))
    return {
        **report,
        "context": report["original_context"],
        "outcome": _text(report.get("original_retrieval_outcome")) or
        ("retrieval_failure" if _strings(report.get("missing_context_sources")) else None),
        "response": {
            "answer": _text(report.get("generator_answer")) or
            _text(report.get("answer_with_citation")) or _text(report.get("injected_answer")),
            "citations": [citation] if citation else None,
        },
    }


def _run(report: dict, kind: str, report_id: str, directory_id: str) -> tuple[RunSummary, int]:
    if kind == "adversarial":
        rows = [_adversarial_case(report)]
    else:
        rows = report.get("cases")
        distinguishing = ("metrics", "judge_prompt_version", "evaluable_cases") if kind == "generation" else (
            *RETRIEVAL_METRICS, "answerable_cases", "unanswerable_cases",
        )
        if not isinstance(rows, list) or not any(key in report for key in distinguishing):
            raise ValueError("报告结构与文件类型不符")
    flagged = _strings(report.get("failure_case_ids")) or ()
    cases = []
    invalid_cases = 0
    seen = set()
    for row in rows:
        try:
            case = _case(_object(row), kind, flagged)
        except ValueError:
            invalid_cases += 1
            continue
        if case.case_id in seen:
            invalid_cases += 1
            continue
        seen.add(case.case_id)
        cases.append(case)
    if rows and not cases:
        raise ValueError("报告没有可识别的案例")

    answerable_cases = _count(report.get("answerable_cases"))
    if kind == "retrieval":
        metrics = {key: MetricSummary(value, answerable_cases if value is not None else None)
                   for key in RETRIEVAL_METRICS if (value := _metric(report.get(key))) is not None}
    elif kind == "adversarial":
        metrics = {key: MetricSummary(value, int(value is not None)) for key, value in cases[0].metrics.items()}
    else:
        summaries = _object(report.get("metrics"))
        metrics = {}
        for key in GENERATION_METRICS:
            summary = _object(summaries.get(key))
            metrics[key] = MetricSummary(_metric(summary.get("mean")), _count(summary.get("evaluated_cases")))
    definitions = {key: value for key, value in _object(report.get("metric_definitions")).items() if _text(value)}
    return RunSummary(
        report_id=report_id, run_id=_text(report.get("run_id")) or directory_id, kind=kind,
        dataset_version=_text(report.get("dataset_version")), timestamp=_text(report.get("timestamp")),
        top_k=_count(report.get("top_k")),
        embedding_model=_text(_object(report.get("embedding")).get("model_name")),
        generator_models=_strings(report.get("generator_models")) or (),
        judge_models=_strings(report.get("judge_models")) or
        ((report["judge_model"],) if kind == "adversarial" and _text(report.get("judge_model")) else ()),
        prompt_version=_text(report.get("judge_prompt_version")),
        total_cases=1 if kind == "adversarial" else _count(report.get("total_cases")),
        cases=tuple(cases), metrics=metrics, answerable_cases=answerable_cases,
        no_evidence_cases=_count(report.get("unanswerable_cases")),
        evaluable_cases=_count(report.get("evaluable_cases")), metric_definitions=definitions,
    ), invalid_cases


def scan_reports(retrieval_dir: Path, generation_dir: Path) -> DashboardReports:
    """Read recognized report files and retain a warning for each unreadable input."""
    catalog = DashboardReports()
    for root, layer in ((Path(retrieval_dir), "retrieval"), (Path(generation_dir), "generation")):
        if not root.is_dir():
            catalog.warnings.append(f"{layer} 报告目录不存在或不可访问。")
            continue
        names = REPORT_FILES[layer]

        def warn_scan(error: OSError) -> None:
            catalog.warnings.append(f"{layer} 中有目录无法扫描（{type(error).__name__}）。")

        for folder, dirs, filenames in os.walk(root, onerror=warn_scan):
            parent = Path(folder)
            dirs[:] = sorted(name for name in dirs if not (parent / name).is_junction()
                             and not (parent / name).is_symlink())
            for name in sorted(names.keys() & set(filenames)):
                path = parent / name
                report_id = f"{layer}/{path.relative_to(root).as_posix()}"
                try:
                    if path.is_symlink() or not path.is_file():
                        raise ValueError("报告路径不是普通文件")
                    report = json.loads(path.read_text(encoding="utf-8-sig"))
                    if not isinstance(report, dict):
                        raise ValueError("报告根节点须为对象")
                    run, invalid_cases = _run(report, names[name], report_id, parent.name)
                except (OSError, UnicodeError, json.JSONDecodeError, RecursionError) as exc:
                    catalog.warnings.append(f"{report_id} · 读取失败（{type(exc).__name__}）")
                except ValueError as exc:
                    catalog.warnings.append(f"{report_id} · {exc}")
                else:
                    catalog.runs.append(run)
                    if invalid_cases:
                        catalog.warnings.append(f"{report_id} · 跳过 {invalid_cases} 条缺少 ID 或重复的案例")
    return catalog
