"""Reproduce the offline Agentic Auto execution paths on the frozen corpora."""

import argparse
import json
import re
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from statistics import mean
from uuid import uuid4

from ..answer_validator import SYSTEM_PROMPT as VALIDATOR_PROMPT
from ..config import ROOT
from ..decomposition_rag import SYSTEM_PROMPT as DECOMPOSED_GENERATION
from ..evidence_evaluator import SYSTEM_PROMPT as EVIDENCE_PROMPT
from ..llm import LLMResponse
from ..query_decomposer import SYSTEM_PROMPT as DECOMPOSITION_PROMPT
from ..question_workflow import run_question
from ..retrieval_pipeline import RetrievalOptions
from .adaptive_retrieval_evaluator import run_on_corpora
from .corrective_rag_evaluator import CorrectiveFixture, _needs
from .metrics import recall_at_k, reciprocal_rank


def _reply(data):
    return LLMResponse(json.dumps(data, ensure_ascii=False), "fake", "agent-fixture", None, "stop")


def _split(question):
    return re.split(r"\s+and\s+(?=what\b)|，(?=补发费用)", question.rstrip("?？。"), maxsplit=1, flags=re.I)


class AgentFixture(CorrectiveFixture):
    """Uses the question and evidence only. Labels are consumed after run_question returns."""

    def generate(self, messages):
        body = json.loads(messages[-1]["content"])
        system = messages[0]["content"]
        question = body["question"]
        if "budgets" in body:
            response = json.loads(super().generate(messages).content)
            analysis = response["analysis"]
            parts = _split(question)
            if len(parts) == 2:
                analysis.update(intent="multi_source", complexity="moderate", requires_decomposition=True)
            elif re.search("carryover|frost|产假|爬虫類|shuttle", question, re.I):
                analysis["complexity"] = "moderate"
            if re.search(r"shuttle|\b[A-Z]{2,}-\d+\b", question):
                response["route"]["retrieval_mode"] = "Hybrid"
            return _reply(response)
        if system == DECOMPOSITION_PROMPT:
            parts = _split(question)
            if len(parts) != 2:
                return _reply({"plan_type": "single", "sub_questions": [], "decomposition_reason": "Fixture parser"})
            return _reply({"plan_type": "independent", "decomposition_reason": "Fixture split",
                           "sub_questions": [{"sub_question_id": f"Q{index}", "question": text,
                                              "information_need": text, "source_excerpt": text,
                                              "depends_on": []} for index, text in enumerate(parts, 1)]})
        if system in {EVIDENCE_PROMPT, DECOMPOSED_GENERATION} and body.get("sub_questions"):
            evidence = body["evidence"]
            # Use whole-question concepts as a backup when a split loses its subject.
            overall = _needs(question, evidence)
            needs = [(overall[index] if index < len(overall) else _needs(
                child if isinstance(child, str) else child["question"], evidence)[0])
                     for index, child in enumerate(body["sub_questions"])]
            if system == EVIDENCE_PROMPT:
                return _reply({"needs": [{"need": name, "status": "supported" if hits else "missing",
                                          "source_ids": [hits[0]["source_id"]] if hits else [],
                                          "sub_question_index": index} for index, (name, hits) in enumerate(needs, 1)],
                               "recommended_action": "expand_candidates", "reason": "Fixture concept matching"})
            return _reply({"answers": [
                {"sub_question_id": child["sub_question_id"],
                 "answer": " ".join(hits[0]["text"].split()) + f" [{hits[0]['source_id']}]" if hits else None}
                for child, (_, hits) in zip(body["sub_questions"], needs, strict=True)]})
        if system == VALIDATOR_PROMPT:
            by_id = {entry["source_id"]: " ".join(entry["text"].split()) for entry in body["evidence"]}
            rows = []
            for unit in body["units"]:
                from ..rag import citation_source_ids
                ids = citation_source_ids(unit["text"])
                text = re.sub(r"^Q\d+ · [^\n]*\n", "", unit["text"])
                supported = len(ids) == 1 and " ".join(text.split()) == f"{by_id.get(ids[0])} [{ids[0]}]"
                status = "supported" if supported else "non_factual" if not ids and "证据不足" in text else "unsupported"
                rows.append({"id": unit["id"], "status": status, "source_ids": ids if supported else []})
            return _reply({"units": rows, "complete": all(row["status"] == "supported" for row in rows),
                           "unresolved_conflict": False, "reason": "Exact fixture quotation check"})
        return super().generate(messages)


def _run(dataset, runtime, kb, resources):
    rows = []
    for case in dataset.cases:
        fixture = AgentFixture()
        result = run_question(case.question, kb, fixture, runtime=runtime, planner=fixture, resources=resources,
                              retrieval=RetrievalOptions(final_top_k=5), agentic_auto=True)
        agent = result.agent
        ranked = [hit.chunk.source_name for hit in result.response.retrieved_results]
        context = [hit.chunk.source_name for hit in agent.evidence.values()]
        rows.append({"case_id": case.case_id, "execution": asdict(agent), "ranked_sources": ranked,
                     "context_sources": context, "recall_at_5": recall_at_k(ranked, case.relevant_sources, 5),
                     "mrr_at_5": reciprocal_rank(ranked, case.relevant_sources, 5),
                     "context_recall": recall_at_k(context, case.relevant_sources, 5),
                     "budget_ok": all(value >= 0 for value in agent.budget_usage["remaining"].values())})
    labeled = [row for row in rows if row["recall_at_5"] is not None]
    return {"cases": rows, "summary": {
        "recall_at_5": mean(row["recall_at_5"] for row in labeled),
        "mrr_at_5": mean(row["mrr_at_5"] for row in labeled),
        "context_recall": mean(row["context_recall"] for row in labeled),
        "statuses": dict(Counter(row["execution"]["execution_status"] for row in rows)),
        "tools": dict(Counter(tool["name"] for row in rows for tool in row["execution"]["executed_tools"])),
        "retrieval_cost": {name: sum(row["execution"]["budget_usage"]["retrieval_used"][name] for row in rows)
                           for name in ("calls", "slots", "rerank_pairs", "rounds")},
        "budget_ok": all(row["budget_ok"] for row in rows),
    }}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index-run", type=Path, required=True)
    args = parser.parse_args()
    report = run_on_corpora(args.index_run, _run)
    output = ROOT / "data" / "agent-orchestration-evaluation" / ("run-" + uuid4().hex)
    output.mkdir(parents=True)
    (output / "agent_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False),
                                             encoding="utf-8")
    lines = ["# Phase 9.6 离线编排验收", "", "真实本地检索与 Fake LLM。", ""]
    for dataset, value in report["datasets"].items():
        lines += [f"## {dataset}", "", *[f"- {key} {item}" for key, item in value["summary"].items()], "",
                  "| 题目 | 执行状态 | 工具 |", "|---|---|---|"]
        for row in value["cases"]:
            execution = row["execution"]
            lines.append(f"| {row['case_id']} | {execution['execution_status']} | "
                         + " → ".join(tool["name"] for tool in execution["executed_tools"]) + " |")
        lines.append("")
    (output / "agent_report.md").write_text("\n".join(lines), encoding="utf-8")
    print(output, flush=True)


if __name__ == "__main__":
    main()
