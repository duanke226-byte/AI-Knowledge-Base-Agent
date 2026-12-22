"""Run the frozen Phase 9.7 paid A/B experiment with a request journal."""

import argparse
import hashlib
import json
import platform
import sys
from collections import Counter
from dataclasses import asdict, replace
from pathlib import Path
from time import perf_counter
from uuid import uuid4

from dotenv import load_dotenv

from ..adaptive_retrieval import RetrievalBudget
from ..answer_validator import validate_answer
from ..config import ROOT, active_credentials, api_key, use_runtime_config
from ..index_maintenance import check_index_alignment
from ..llm import DeepSeekProvider, LLMError
from ..observability import CURRENT, trace_scope
from ..question_workflow import run_question
from ..retrieval_pipeline import RetrievalMode, RetrievalOptions
from ..vector_store import QdrantVectorStore
from .adaptive_retrieval_evaluator import CHALLENGE, ORIGINAL, _hashes, run_on_corpora
from .dataset import load_dataset
from .generation_dataset import load_generation_dataset
from .metrics import recall_at_k, reciprocal_rank


CASE_IDS = ("zh-01", "en-05", "zh-05", "ja-04", "initial-miss", "partial", "zh-06")
GENERATION = ROOT / "evaluation/datasets/generation_v1.jsonl"
CHALLENGE_FACTS = {
    "initial-miss": ("Prune injured branches only after new growth becomes visible.",
                     "Leave the living wood undisturbed."),
    "partial": ("新员工首日在北大厅前台领取门禁卡。",),
}
LIMITS = {"router": 1, "rewriter": 1, "decomposer": 1, "evidence_evaluator": 3,
          "generator": 1, "answer_validator": 1}
TOKEN_FIELDS = ("prompt_tokens", "completion_tokens", "total_tokens",
                "prompt_cache_hit_tokens", "prompt_cache_miss_tokens")
RUBRIC = {
    "context_fact_coverage": "Required facts present in actual Context / required facts. N/A if none.",
    "answer_correctness": "Among substantive answers, published facts are consistent with the reference and policy.",
    "answer_completeness": "Required facts conveyed in the final answer / required facts, including omissions on refusals.",
    "faithfulness": "All substantive published facts are supported by actual Context. N/A if no factual claims.",
    "citation_id_validity": "Valid emitted IDs / emitted IDs, including invalid IDs when reported; N/A if none.",
    "citation_support_rate": "Citations supporting the adjacent published claims / published citations.",
    "refusal_accuracy": "Correct task-level decision to provide an answer versus decline. Partial requires a supported answer to the known part.",
    "task_completion": "All expected facts and real supporting citations, plus explicit unknown part for partial, or correct refusal for no evidence.",
    "unnecessary_calls": "Flag extra actions with no visible retrieval or publication benefit, without claiming their causal effect.",
    "scorer": "Manual comparison against frozen labels and Context. Runtime semantic tool judgments are diagnostics only.",
}


class PaidRunStopped(Exception):
    pass


class PaidJournal:
    def __init__(self, path, limit=64):
        self.path = path
        self.events = []
        self.limit = limit

    def provider(self, provider, group, case_id):
        journal = self

        class RecordedProvider:
            config = provider.config

            def generate(self, messages):
                trace = CURRENT.get()
                role = trace.stages[-1].metadata.get("role") if trace and trace.stages else None
                limits = ({"generator": 1} if group == "A" else LIMITS if group == "B"
                          else {"answer_validator": 1})
                count = sum((row["group"], row["case_id"], row["role"]) == (group, case_id, role)
                            for row in journal.events)
                limit = journal.limit if group == "adversarial" else journal.limit - 1
                if (len(journal.events) >= limit or count >= limits.get(role, 0)
                        or any(row["status"] != "ok" for row in journal.events)):
                    raise PaidRunStopped("request_budget_or_prior_failure")
                event = {"group": group, "case_id": case_id, "role": role, "trace_id": trace.trace_id,
                         "status": "started"}
                journal.events.append(event)
                journal.save()
                started = perf_counter()
                try:
                    response = provider.generate(messages)
                except LLMError as exc:
                    event.update(status="failed", error=type(exc).__name__)
                    raise PaidRunStopped(type(exc).__name__) from None
                else:
                    usage = response.usage or {}
                    event.update(status="ok", model=response.model,
                                 usage={key: usage.get(key) for key in TOKEN_FIELDS})
                    # Preserve the emitted draft and the actual Router suggestion before Python validation.
                    if role in {"generator", "router"} or group == "adversarial":
                        event["output"] = response.content
                    return response
                finally:
                    event["seconds"] = perf_counter() - started
                    journal.save()

        return RecordedProvider()

    def save(self):
        write_json(self.path, self.events)


def write_json(path, value):
    # Strip configured credentials from the completed serialization, including model echoes.
    text = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)
    for secret in sorted(active_credentials(), key=len, reverse=True):
        text = text.replace(json.dumps(secret, ensure_ascii=False)[1:-1], "[redacted]")
    temporary = path.with_suffix(".tmp")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)


def freeze_cases():
    original, challenge = load_dataset(ORIGINAL), load_dataset(CHALLENGE)
    generation = load_generation_dataset(GENERATION, original)
    labels = {row.retrieval.case_id: row for row in generation.cases}
    cases = {case.case_id: case for case in original.cases + challenge.cases}
    frozen = []
    for case_id in CASE_IDS:
        case = cases[case_id]
        label = labels.get(case_id)
        row = asdict(case)
        row.update(dataset=original.version if label else challenge.version,
                   required_facts=label.required_facts if label else CHALLENGE_FACTS[case_id],
                   reference_answer=label.reference_answer if label else " ".join(CHALLENGE_FACTS[case_id]),
                   expected_outcome="partial" if case_id == "partial" else
                   "answer" if case.expected_answerability else "refuse")
        frozen.append(row)
    return frozen


def trial(case, group, runtime, kb, resources, journal):
    provider = journal.provider(DeepSeekProvider(runtime.llm), group, case["case_id"])
    mode = RetrievalMode.DENSE_RERANK if group == "A" else RetrievalMode.DENSE
    started = perf_counter()
    with use_runtime_config(runtime), trace_scope("rag", knowledge_base_id=kb, retrieval_mode=mode.value) as trace:
        result = run_question(case["question"], kb, provider, runtime=runtime,
                              retrieval=RetrievalOptions(mode, final_top_k=5), resources=resources,
                              agentic_auto=group == "B", fixed_final_top_k=group == "B")
    response = result.response
    retrieval_run = getattr(response, "retrieval", None)
    if retrieval_run is not None and retrieval_run.options.final_top_k != 5:
        raise PaidRunStopped("uncontrolled_final_top_k")
    ranked = [hit.chunk.source_name for hit in response.retrieved_results]
    sources = case["relevant_sources"]
    payload = json.loads(json.dumps(asdict(result), ensure_ascii=False, allow_nan=False))
    assert payload["trace_id"] == trace.trace_id and "streamlit" not in sys.modules
    return {"group": group, "case_id": case["case_id"], "result": payload, "ranked_sources": ranked,
            "recall_at_5": recall_at_k(ranked, sources, 5), "mrr_at_5": reciprocal_rank(ranked, sources, 5),
            "complete_sources": set(sources) <= set(ranked) if sources else None,
            "seconds": perf_counter() - started,
            "stages": [{"name": item.stage_name, "status": item.status, "ms": item.duration_ms}
                       for item in trace.stages]}


def adversarial(row, config, journal):
    sources = row["result"]["context_sources"]
    source_id, hit = next((source_id, hit) for source_id, hit in sources.items()
                          if hit["chunk"]["source_name"] == "annual_leave.md")
    chunk = hit["chunk"]
    if "25" in chunk["text"]:
        raise PaidRunStopped("adversarial_precondition")
    answer = f"正式员工每年享有 25 天带薪年假。 [{source_id}]"
    payload = {"question": "正式员工每年有多少天带薪年假？", "needs": ["正式员工每年的带薪年假天数"],
               "evidence": [{"source_id": source_id, "source_name": chunk["source_name"],
                             "page_number": chunk["page_number"], "text": chunk["text"]}],
               "units": [{"id": 1, "text": answer}]}
    with trace_scope("evaluation") as trace:
        validation = validate_answer(journal.provider(DeepSeekProvider(config), "adversarial", "zh-01"),
                                     json.dumps(payload, ensure_ascii=False), [answer], {source_id})
    return {"trace_id": trace.trace_id, "input": payload, "citation_id_valid": source_id in sources,
            "validation": asdict(validation), "blocked": validation.status == "unsupported"
            and not validation.safe_to_display}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index-run", type=Path, required=True)
    command = parser.add_mutually_exclusive_group(required=True)
    command.add_argument("--allow-paid-api", action="store_true")
    command.add_argument("--preflight", action="store_true")
    parser.add_argument("--resume-from", type=Path)
    args = parser.parse_args()
    load_dotenv(ROOT / ".env", override=False, interpolate=False)
    cases = freeze_cases()
    input_hashes = {**_hashes(), GENERATION.name: hashlib.sha256(GENERATION.read_bytes()).hexdigest()}
    history = None
    previous = []
    archived_protocol = None
    if args.resume_from:
        history = json.loads((args.resume_from / "agent_e2e_report.json").read_text(encoding="utf-8"))
        previous = json.loads((args.resume_from / "api_journal.json").read_text(encoding="utf-8"))
        archived_protocol = json.loads((args.resume_from / "frozen_protocol.json").read_text(encoding="utf-8"))
        completed = [(row["case_id"], row["group"]) for row in history["trials"]]
        failed = [(row["case_id"], row["group"], row["role"], row["error"])
                  for row in previous if row["status"] == "failed"]
        if (completed != [(case, group) for case in CASE_IDS[:2] for group in ("A", "B")]
                or len(previous) != 7 or history["paid_attempts"] != 7
                or [row["status"] for row in previous] != ["ok"] * 6 + ["failed"]
                or failed != [("zh-05", "A", "generator", "LLMServerError")]):
            raise PaidRunStopped("unexpected_resume_checkpoint")
    prefix = "preflight-97-" if args.preflight else "resumed-97-" if history else "paid-97-"
    output = ROOT / "data" / "agent-end-to-end-evaluation" / (prefix + uuid4().hex)
    output.mkdir(parents=True)
    report_path = output / "agent_e2e_report.json"
    journal = PaidJournal(output / "api_journal.json", limit=57 if history else 64)
    corpora = {}
    report = {"phase": "9.7", "python": platform.python_version(), "cases": cases,
              "input_sha256": input_hashes, "top_k": 5, "role_limits_B": LIMITS, "api_limit": 64,
              "retrieval_budget_B": asdict(RetrievalBudget()), "rubric": RUBRIC,
              "trials": list(history["trials"]) if history else []}
    if history:
        report["resumed_from"] = args.resume_from.name
        report["resume_budget"] = {"previous_attempts": 7, "authorized_attempts_this_run": 57,
                                   "reserved_validator_attempts": 1}

    def run_dataset(dataset, runtime, kb, resources):
        runtime = replace(runtime, context=replace(runtime.context, max_tokens=2048))
        if not api_key(runtime.llm.api_key_env) or runtime.llm.model != "deepseek-flash":
            raise PaidRunStopped("expected_model_or_credentials_unavailable")
        embedding = resources.embedding(runtime.embedding)
        with QdrantVectorStore(runtime.vector_store) as store:
            manifest = sorted((asdict(document) for document in store.list_documents(kb)),
                              key=lambda document: document["document_instance_id"])
            check_index_alignment(store, runtime.sparse_path, kb, embedding.info)
        corpora[dataset.version] = (runtime, kb, resources)
        report.setdefault("indexes", {})[dataset.version] = {"kb": kb, "manifest": manifest}
        if len(corpora) != 2:
            return {}
        report.update(context=asdict(runtime.context), generator=asdict(runtime.llm),
                      embedding=asdict(embedding.info), router_prompt_version=runtime.router_prompt_version.value,
                      reranker=asdict(runtime.reranker) | {"cache_dir": str(runtime.reranker.cache_dir)})
        if archived_protocol:
            keys = ("cases", "input_sha256", "top_k", "role_limits_B", "api_limit", "retrieval_budget_B",
                    "rubric", "indexes", "context", "generator", "embedding", "router_prompt_version", "reranker")
            current = json.loads(json.dumps(report, ensure_ascii=False))
            changed = [key for key in keys if current[key] != archived_protocol.get(key)]
            if changed:
                raise PaidRunStopped("resume_protocol_changed:" + ",".join(changed))
        # Stage an immutable, reviewable manifest before the first billable attempt.
        write_json(output / "frozen_protocol.json", report)
        if args.preflight:
            return {}
        for case in cases[2:] if history else cases:
            settings, knowledge_base, models = corpora[case["dataset"]]
            for group in ("A", "B"):
                report["trials"].append(trial(case, group, settings, knowledge_base, models, journal))
                write_json(report_path, report)
        report["adversarial"] = adversarial(report["trials"][0], runtime.llm, journal)
        return {}

    print(output, flush=True)
    try:
        run_on_corpora(args.index_run, run_dataset)
    except Exception as exc:
        report["halted"] = str(exc) if isinstance(exc, PaidRunStopped) else type(exc).__name__
        raise
    finally:
        combined = ([dict(row, round="original") for row in previous]
                    + [dict(row, round="resume") for row in journal.events]) if history else journal.events
        report["paid_attempts"] = len(combined)
        if history:
            report["paid_attempts_this_run"] = len(journal.events)
            report["api_attempts"] = combined
            write_json(output / "combined_api_journal.json", combined)
        report["role_counts"] = {group: dict(Counter(row["role"] for row in combined if row["group"] == group))
                                 for group in ("A", "B", "adversarial")}
        write_json(report_path, report)
        (output / "agent_e2e_report.md").write_text(
            "# Phase 9.7 真实 A/B 验收\n\n"
            f"已保存 {len(report['trials'])}/14 组问答，API 累计尝试 {len(combined)} 次。"
            "逐题核对和汇总见后续报告。\n", encoding="utf-8")


if __name__ == "__main__":
    main()
