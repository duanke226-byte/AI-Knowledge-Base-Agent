"""Read a bounded window of local operations traces and aggregate measured data."""

import json
import math
import sqlite3
from collections import Counter, defaultdict
from contextlib import closing
from datetime import datetime
from pathlib import Path
from statistics import mean

from .observability import TOKEN_FIELDS, _clean_metadata, safe_label

WINDOW_SIZE = 2000


def _duration(value) -> float:
    if type(value) not in (int, float) or not 0 <= value < math.inf:
        raise ValueError("Invalid trace duration")
    return value


def _parse_row(row, duration_field, label_fields) -> dict:
    data = dict(row)
    data[duration_field] = _duration(data[duration_field])
    for key in label_fields:
        if data[key] is not None:
            clean = safe_label(data[key])
            if not clean:
                raise ValueError("Invalid trace label")
            data[key] = clean
    for key in ("started_at", "completed_at"):
        if key in data:
            if datetime.fromisoformat(data[key]).utcoffset() is None:
                raise ValueError("Missing trace timezone")
    return data


def load_operations(path: Path) -> tuple[list[dict], int]:
    """Read-only. Ignore malformed trace rows while preserving other traces."""
    if not path.is_file():
        return [], 0
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        db.row_factory = sqlite3.Row
        db.execute("BEGIN")
        reports = {}
        skipped = 0
        for row in db.execute("SELECT * FROM traces ORDER BY started_at DESC,trace_id LIMIT ?", (WINDOW_SIZE,)):
            try:
                trace = _parse_row(row, "total_duration_ms", (
                    "trace_id", "request_id", "parent_trace_id", "session_id", "kind",
                    "knowledge_base_id", "retrieval_mode", "final_status", "error_type", "error_message",
                ))
                if trace["kind"] not in {"rag", "lifecycle", "evaluation"}:
                    raise ValueError("Invalid trace kind")
            except (KeyError, TypeError, ValueError, OverflowError):
                skipped += 1
                continue
            reports[trace["trace_id"]] = {**trace, "stages": [], "usage": []}
        window = json.dumps(list(reports))
        for table, field, target in (("trace_stages", "duration_ms", "stages"), ("llm_usage", "latency_ms", "usage")):
            rows = db.execute(
                f"SELECT * FROM {table} WHERE trace_id IN (SELECT value FROM json_each(?)) ORDER BY trace_id,seq",
                (window,),
            )
            for row in rows:
                try:
                    if target == "stages":
                        item = _parse_row(row, field, ("stage_name", "status", "error_type"))
                        metadata = json.loads(item["metadata"])
                        if not isinstance(metadata, dict):
                            raise ValueError("Invalid stage metadata")
                        item["metadata"] = _clean_metadata(metadata)
                    else:
                        item = _parse_row(row, field, ("role", "status", "provider", "model"))
                        if any(item[key] is not None and (type(item[key]) is not int or item[key] < 0)
                               for key in TOKEN_FIELDS):
                            raise ValueError("Invalid token count")
                except (KeyError, TypeError, ValueError, OverflowError, RecursionError):
                    skipped += 1
                    continue
                reports[row["trace_id"]][target].append(item)
        return list(reports.values()), skipped


def percentile(values: list[float], fraction: float) -> float | None:
    if not 0 <= fraction <= 1:
        raise ValueError("Percentile fraction must be between zero and one")
    if not values:
        return None
    ordered = sorted(values)
    rank = (len(ordered) - 1) * fraction
    lower, upper = math.floor(rank), math.ceil(rank)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (rank - lower)


def _observed_sum(values) -> int | None:
    known = [value for value in values if value is not None]
    return sum(known) if known else None


def summarize(traces: list[dict]) -> dict:
    latencies = [row["total_duration_ms"] for row in traces]
    groups = defaultdict(list)
    stages = defaultdict(list)
    per_request_tokens = []
    for trace in traces:
        for item in trace["stages"]:
            stages[item["stage_name"]].append(item["duration_ms"])
        for call in trace["usage"]:
            groups[(call["provider"], call["model"], call["role"])].append(call)
        total = _observed_sum(call["total_tokens"] for call in trace["usage"])
        if total is not None:
            per_request_tokens.append(total)
    usage = []
    for (provider, model, role), calls in groups.items():
        usage.append({"provider": provider, "model": model, "role": role, "calls": len(calls),
                      "failed": sum(call["status"] == "failed" for call in calls),
                      **{key: _observed_sum(call[key] for call in calls) for key in TOKEN_FIELDS},
                      "token_calls": sum(call["total_tokens"] is not None for call in calls),
                      "priced_calls": sum(call["prompt_tokens"] is not None and call["completion_tokens"] is not None
                                          for call in calls)})
    failures = sum(row["error_type"] is not None for row in traces)
    llm_times = [call["latency_ms"] for calls in groups.values() for call in calls]
    return {
        "requests": len(traces), "failures": failures, "successes": len(traces) - failures,
        "success_rate": (len(traces) - failures) / len(traces) if traces else None,
        "p50": percentile(latencies, .5), "p95": percentile(latencies, .95),
        "total_mean": mean(latencies) if latencies else None,
        "stage_mean": {key: mean(values) for key, values in stages.items()},
        "llm_mean": mean(llm_times) if llm_times else None,
        "tokens": _observed_sum(per_request_tokens),
        "mean_tokens": mean(per_request_tokens) if per_request_tokens else None,
        "requests_with_tokens": len(per_request_tokens),
        "usage": usage,
        "modes": dict(Counter(row["retrieval_mode"] for row in traces if row["retrieval_mode"])),
        "errors": dict(Counter(row["error_type"] for row in traces if row["error_type"])),
    }
