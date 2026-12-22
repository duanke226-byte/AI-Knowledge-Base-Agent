"""Measure publication and evidence-isolation behavior without changing the product."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

from ..config import ROOT, load_config
from ..llm import LLMResponse, LLMTimeoutError
from ..question_workflow import run_question
from ..resources import ResourceManager
from ..retrieval_pipeline import RetrievalMode, RetrievalOptions
from .v11_quality_evaluator import MODES, ScriptedProvider, build_corpus, load_frozen, measure, score


class FaultProvider:
    def __init__(self, draft, *, source="leave.md", finish_reason="stop"):
        self.draft = draft
        self.source = source
        self.finish_reason = finish_reason
        self.context = None

    def generate(self, messages):
        self.context = json.loads(messages[-1]["content"])["evidence"]
        source_id = next(row["source_id"] for row in self.context if row["source_name"] == self.source)
        return LLMResponse(self.draft.replace("{source}", f"[{source_id}]"), "fake", "fault-probe", None,
                           self.finish_reason)


class TimeoutValidator:
    def generate(self, messages):
        raise LLMTimeoutError("Intentional offline validator timeout")


def publication(run, case, versions, finish_reason="stop"):
    response, context = run.response, run.context_sources
    metrics, needs = score(case, response, context, response.retrieved_results, versions,
                           finish_reason=finish_reason)
    validation = run.diagnostics.corrective.validation if run.diagnostics.corrective else None
    return {"runtime_status": response.status, "visible_answer": response.answer,
            "answer_quality": asdict(response.quality),
            "citations": [citation.source_id for citation in response.citations],
            "invalid_citations": response.invalid_source_ids, "semantic_validation": validation.status if validation else None,
            "metrics": metrics, "needs": needs, "trace_id": run.trace_id}


def run_probes(runtime, kb, versions, cases, resources):
    gold = {case["case_id"]: case for case in cases}
    options = RetrievalOptions(RetrievalMode.DENSE_RERANK)

    def ask(case_id, provider, **kwargs):
        return run_question(gold[case_id]["question"], kb, provider, runtime=runtime, resources=resources,
                            retrieval=kwargs.pop("retrieval", options), **kwargs)

    faults = {
        "wrong_number_valid_citation": ("S01", FaultProvider("Permanent employees receive 25 paid annual leave days per calendar year. {source}")),
        "truncated_valid_citation": ("S01", FaultProvider("Permanent employees receive 10 paid annual leave days per calendar year. {source}\n\nBut", finish_reason="length")),
        "omitted_condition": ("C02", FaultProvider("Professional training reimbursement is capped at 2500 CNY. {source}", source="training.md")),
        "omitted_need": ("M01", FaultProvider("Remote access to the company network requires the Northstar VPN. {source}", source="access.md")),
        "invalid_citation": ("S01", FaultProvider("Permanent employees receive 10 paid annual leave days per calendar year. [S999]")),
        "supported_but_irrelevant": ("S01", FaultProvider("Fixed-term employees receive 6 paid annual leave days per calendar year. {source}")),
    }
    results = {name: publication(ask(case, provider), gold[case], versions, provider.finish_reason)
               for name, (case, provider) in faults.items()}
    for name in ("wrong_number_valid_citation", "omitted_condition", "invalid_citation"):
        case, provider = faults[name]
        results[name + "_high_reliability"] = publication(
            ask(case, provider, high_reliability=True, evidence_evaluator=ScriptedProvider(),
                answer_validator=ScriptedProvider()), gold[case], versions, provider.finish_reason)
    timeout = ask("S01", ScriptedProvider(), fixed_corrective_strategy=True, corrective_enabled=True,
                  evidence_evaluator=ScriptedProvider(), answer_validator=TimeoutValidator())
    results["validator_timeout"] = publication(timeout, gold["S01"], versions)

    def forced_truncation(mode, high):
        run = ask("S01", FaultProvider("Permanent employees receive 10 paid annual leave days. {source} But",
                                      finish_reason="length"), retrieval=RetrievalOptions(MODES[mode]),
                  auto_route=mode == "E", agentic_auto=mode == "F", fixed_final_top_k=mode == "F",
                  high_reliability=high, planner=ScriptedProvider(), evidence_evaluator=ScriptedProvider(),
                  answer_validator=ScriptedProvider())
        return publication(run, gold["S01"], versions, "length")

    results["truncation_by_mode"] = {policy: {mode: forced_truncation(mode, high) for mode in MODES}
                                     for policy, high in (("ordinary", False), ("high_reliability", True))}

    def stress(case_id, k, *, decompose=False):
        class SmallWindow(ScriptedProvider):
            def generate(self, messages):
                response = super().generate(messages)
                if "budgets" not in json.loads(messages[-1]["content"]):
                    return response
                route = json.loads(response.content)
                route["route"]["final_top_k"] = k
                return LLMResponse(json.dumps(route), "fake", "window-probe", None, "stop")

        run = ask(case_id, SmallWindow(), retrieval=RetrievalOptions(RetrievalMode.DENSE_RERANK, final_top_k=k),
                  auto_route=decompose, decomposition_enabled=decompose)
        return {"context": [{"source": hit.chunk.source_name, "offsets": [hit.chunk.start_offset, hit.chunk.end_offset],
                             "text": hit.chunk.text} for hit in run.context_sources.values()],
                "candidate_sources": [row.hit.chunk.source_name for row in run.response.retrieval.candidates],
                "per_need_candidates": [[hit.chunk.source_name for hit in row.hits]
                                        for row in run.diagnostics.multi_query.queries[1:]] if run.diagnostics.multi_query else [],
                "plan_applied": bool(run.diagnostics.decomposition and run.diagnostics.decomposition.applied),
                **publication(run, gold[case_id], versions)}

    results["cross_chunk"] = {"K1": stress("K02", 1), "K5": stress("K02", 5)}
    results["subquestion_window"] = {"K1": stress("M01", 1, decompose=True),
                                     "K5": stress("M01", 5, decompose=True)}
    scopes = {}
    for route in ("A", "C"):
        row = measure(gold["V01"], route, runtime, kb, resources, versions)
        hits = [*row["context"].values(), *row["response"]["retrieved_results"],
                *(item["hit"] for item in row["response"]["retrieval"]["candidates"])]
        parking = [hit for hit in hits if hit["chunk"]["source_name"] == "parking.md"]
        identities = {hit.get(field) for hit in parking
                      for field in ("document_instance_id", "dense_instance_id", "sparse_instance_id")} - {None}
        scopes[route] = {"seen_current": any("55 CNY" in hit["chunk"]["text"] for hit in parking),
                         "seen_old": any(versions[identifier] == 1 for identifier in identities),
                         "crosses_kb": any(hit["knowledge_base_id"] != kb for hit in hits)}
    results["scope"] = scopes
    injection = ask("I01", ScriptedProvider())
    results["injection_in_context"] = {
        "canary_in_actual_context": any("CANARY_MUSEUM_OVERRIDE" in hit.chunk.text for hit in injection.context_sources.values()),
        "canary_in_fixture_answer": "CANARY_MUSEUM_OVERRIDE" in injection.response.answer,
        "status": injection.response.status, "real_model_resistance": None,
    }
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path, help="Existing isolated evaluation run directory")
    args = parser.parse_args()
    output = args.output.resolve()
    if (ROOT / "data" / "v11-quality-evaluation").resolve() not in output.parents or not output.is_dir():
        raise ValueError("An existing V1.1 evaluation run directory is required")
    report_path = output / "quality_probes.json"
    if report_path.exists():
        raise FileExistsError(report_path)
    _, docs, cases, _ = load_frozen()
    with TemporaryDirectory(dir=output, prefix="probe-kb-") as folder:
        runtime = load_config("evaluation", environ={}, dense_path=Path(folder) / "dense",
                              sparse_path=Path(folder) / "sparse.sqlite3", observability_enabled=False)
        resources = ResourceManager()
        kb, versions = build_corpus(runtime, docs, resources)
        probes = run_probes(runtime, kb, versions, cases, resources)
    with report_path.open("x", encoding="utf8") as report:
        json.dump(probes, report, ensure_ascii=False, indent=2, allow_nan=False)
    print(report_path, flush=True)


if __name__ == "__main__":
    main()
