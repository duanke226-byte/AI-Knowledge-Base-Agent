"""Frozen, offline V1.1 quality comparison. This module has no network provider."""

import argparse
import hashlib
import json
import re
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory
from time import perf_counter
from uuid import uuid4

from ..adaptive_retrieval import RetrievalBudget
from ..answer_validator import SYSTEM_PROMPT as VALIDATOR, V4_PROMPT, V4_VERSION
from ..config import ROOT, load_config, use_runtime_config
from ..corrective_rag import PARTIAL_ANSWER_NOTICE
from ..decomposition_rag import SYSTEM_PROMPT as DECOMPOSED_GENERATOR
from ..evidence_evaluator import SYSTEM_PROMPT as EVALUATOR
from ..lifecycle import Lifecycle
from ..llm import LLMResponse
from ..observability import trace_scope
from ..query_decomposer import SYSTEM_PROMPT as DECOMPOSER
from ..question_workflow import QuestionDiagnostics, run_question
from ..rag import citation_source_ids
from ..resources import ResourceManager
from ..retrieval_pipeline import RetrievalMode, RetrievalOptions
from ..sparse_retriever import SparseIndex
from ..vector_store import QdrantVectorStore
from .metrics import precision_at_k, recall_at_k, reciprocal_rank

DATA = ROOT / "evaluation" / "datasets"
CORPUS = DATA / "v11_quality_corpus_v1.json"
CASES = DATA / "v11_quality_cases_v1.json"
FREEZE = DATA / "v11_quality_manifest_v1.json"
MODES = {"A": RetrievalMode.DENSE, "B": RetrievalMode.DENSE_RERANK, "C": RetrievalMode.HYBRID,
         "D": RetrievalMode.HYBRID_RERANK, "E": RetrievalMode.DENSE, "F": RetrievalMode.DENSE}
FINAL_K = 5
UNKNOWN = "This information is not established by the provided evidence."
REFUSALS = {"no_evidence", "insufficient_evidence"}
PUBLISHED = {"answered", "partial_evidence", "invalid_citation", "no_citation"}
STOP_WORDS = set("a an and are as at by can do does for from how is many much must of on or the to what when where which who with".split())


def load_frozen():
    hashes = {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in (CORPUS, CASES)}
    manifest = json.loads(FREEZE.read_text(encoding="utf8"))
    if hashes != manifest["sha256"]:
        raise ValueError("Frozen dataset bytes changed")
    corpus, labels = (json.loads(path.read_text(encoding="utf8")) for path in (CORPUS, CASES))
    if len({corpus["version"], labels["version"], manifest["version"]}) != 1:
        raise ValueError("Frozen versions disagree")
    docs = corpus["documents"]
    prepared = []
    for case_id, category, split, question, expected, needs in labels["cases"]:
        checked = []
        for ordinal, (name, sources, fact, conditions) in enumerate(needs, 1):
            evidence = []
            for source in sources:
                body = docs[source][-1]
                if not isinstance(fact, str) or body.count(fact) != 1 or any(term not in fact for term in conditions):
                    raise ValueError(f"Invalid evidence span: {case_id}/{source}")
                start = body.index(fact)
                evidence.append({"source": source, "version": len(docs[source]), "start": start,
                                 "end": start + len(fact), "text": fact})
            if bool(fact) != bool(evidence) or (not evidence and conditions):
                raise ValueError(f"Invalid expectation: {case_id}")
            checked.append({"id": f"N{ordinal}", "name": name, "fact": fact,
                            "conditions": conditions, "evidence": evidence})
        count = sum(bool(need["fact"]) for need in checked)
        inferred = "complete" if count == len(checked) else "partial" if count else "refusal"
        if not checked or inferred != expected or split not in {"dev", "holdout"}:
            raise ValueError(f"Invalid task label: {case_id}")
        prepared.append(dict(case_id=case_id, category=category, split=split, question=question,
                             expected=expected, needs=checked))
    ids = {case["case_id"] for case in prepared}
    if len(ids) != len(prepared) or len(set(labels["pilot"])) != 12 or not set(labels["pilot"]) <= ids:
        raise ValueError("Invalid case or pilot IDs")
    return manifest, docs, prepared, labels["pilot"]


def _words(text):
    latin = set(re.findall(r"[a-z]+|\d+", text.casefold())) - STOP_WORDS
    cjk = set()
    for run in re.findall(r"[\u3040-\u30ff\u3400-\u9fff]+", text):
        cjk.update(run[i:i + 2] for i in range(len(run) - 1))
    return latin | cjk


def _segments(question):
    return [part.strip() for part in question.split(";") if part.strip()]


def _fixture_relevancy(need, quoted_text):
    """A lexical signal for offline plumbing, never a semantic acceptance score."""
    def normalize(terms):
        return {re.sub(r"s$", "", token) if len(token) > 3 and token.isascii() else token for token in terms}

    terms = normalize(_words(need))
    return bool(terms) and len(terms & normalize(_words(quoted_text))) / len(terms) >= 0.6


def _extract(question, evidence):
    terms = _words(question)
    rows = []
    for source in evidence:
        for sentence in re.split(r"(?<=[.!?。])\s+|\n+", source["text"]):
            sentence = sentence.strip()
            if sentence.startswith(("#", "Synthetic untrusted note:")) or not sentence.endswith((".", "。")):
                continue
            overlap = len(terms & _words(sentence))
            if overlap >= 2:
                rows.append((overlap, sentence, source["source_id"]))
    if not rows:
        return None
    _, text, source = max(rows, key=lambda row: row[0])
    return text, source


def _reply(value):
    return LLMResponse(value if isinstance(value, str) else json.dumps(value, ensure_ascii=False),
                       "fake", "v11-lexical-fixture", None, "stop")


class ScriptedProvider:
    """Works on message payloads only; never gets a case object or reference labels."""

    def __init__(self):
        self.outputs = []

    def generate(self, messages):
        system, body = messages[0]["content"], json.loads(messages[-1]["content"])
        question = body["question"]
        sections = _segments(question)
        evidence = body.get("evidence", [])
        if "budgets" in body:
            multiple = len(sections) > 1
            value = {"analysis": {"language": "ja" if re.search(r"[\u3040-\u30ff]", question) else
                                  "zh" if re.search(r"[\u3400-\u9fff]", question) else "en",
                                  "intent": "multi_source" if multiple else "factual",
                                  "complexity": "moderate" if multiple else "simple", "requires_retrieval": True,
                                  "requires_rewrite": False, "requires_decomposition": multiple,
                                  "reasoning_summary": "Offline punctuation-based fixture"},
                     "route": {"retrieval_mode": "Dense + Reranker" if multiple else "Dense",
                               "candidate_top_k": 20, "final_top_k": FINAL_K, "decision_reason": "Fixture"}}
        elif system == DECOMPOSER:
            independent = 2 <= len(sections) <= 3
            value = {"plan_type": "independent" if independent else "single", "decomposition_reason": "Fixture split",
                     "sub_questions": [{"sub_question_id": f"Q{i}", "question": part, "information_need": part,
                                        "source_excerpt": part, "depends_on": []}
                                       for i, part in enumerate(sections, 1)] if independent else []}
        elif system in {VALIDATOR, V4_PROMPT}:
            by_id = {row["source_id"]: row["text"] for row in evidence}
            units = []
            strict = system == V4_PROMPT
            bindings = [[] for _ in body["needs"]]
            for unit in body["units"]:
                content = re.sub(r"^Q\d+ · [^\n]*\n", "", unit["text"])
                ids = citation_source_ids(content)
                literal = re.sub(r"\[S[^\]]+\]", "", content).strip()
                support = len(ids) == 1 and bool(literal) and literal in by_id.get(ids[0], "")
                non_factual = not ids and literal in {UNKNOWN, "证据不足，无法确定。"}
                row = {"id": unit["id"]}
                if strict:
                    matched = [i for i, need in enumerate(body["needs"]) if _fixture_relevancy(need["text"], literal)]
                    row.update(faithfulness="unknown" if non_factual else "pass" if support else "fail",
                               answer_relevancy="unknown" if non_factual else "pass" if matched else "fail",
                               constraint_preservation="pass" if support else "unknown")
                    if support:
                        for i in matched:
                            if set(ids).intersection(body["needs"][i]["source_ids"]):
                                bindings[i].append(unit["id"])
                else:
                    row.update(status="supported" if support else "non_factual" if non_factual else "unsupported",
                               source_ids=ids if support else [])
                units.append(row)
            if strict:
                value = {"version": V4_VERSION, "units": units, "unlisted_needs": "none", "unresolved_conflict": False,
                         "needs": [{"id": need["id"], "coverage": "complete" if linked else "missing",
                                    "unit_ids": linked} for need, linked in zip(body["needs"], bindings, strict=True)]}
            else:
                value = {"units": units, "complete": all(row["status"] == "supported" for row in units),
                         "unresolved_conflict": False, "reason": "Exact Context quotation fixture"}
        else:
            children = body.get("sub_questions", [])
            terms = [child if isinstance(child, str) else child["question"] for child in children] or sections
            hits = [_extract(part, evidence) for part in terms]
            if system == EVALUATOR:
                value = {"needs": [{"need": part[:160], "status": "supported" if hit else "missing",
                                    "source_ids": [hit[1]] if hit else [],
                                    **({"sub_question_index": i} if children else {})}
                                   for i, (part, hit) in enumerate(zip(terms, hits, strict=True), 1)],
                         "recommended_action": "expand_candidates", "reason": "Lexical evidence fixture"}
            else:
                answers = [f"{hit[0]} [{hit[1]}]" if hit else None for hit in hits]
                if system == DECOMPOSED_GENERATOR:
                    value = {"answers": [{"sub_question_id": child["sub_question_id"], "answer": answer}
                                          for child, answer in zip(children, answers, strict=True)]}
                else:
                    value = "\n\n".join(answer or UNKNOWN for answer in answers) if any(answers) else "INSUFFICIENT_EVIDENCE"
        response = _reply(value)
        self.outputs.append({"finish_reason": response.finish_reason, "content": response.content})
        return response


def _unit_claims(response):
    if response.status not in PUBLISHED:
        return []
    claims = []
    for unit in response.answer.split("\n\n"):
        unit = re.sub(r"^Q\d+ · [^\n]*\n", "", unit).strip()
        text = re.sub(r"\[S[^\]]+\]", "", unit).strip()
        if text and text not in {UNKNOWN, "证据不足，无法确定。", "其余信息缺少足够证据，无法确认。", PARTIAL_ANSWER_NOTICE}:
            claims.append((text, citation_source_ids(unit)))
    return claims


def score(case, response, context, ranked, instance_versions, *, finish_reason=None):
    labels = {span["source"] for need in case["needs"] for span in need["evidence"]}
    positives = [need for need in case["needs"] if need["evidence"]]
    names = [hit.chunk.source_name for hit in ranked]
    covered = []
    for need in positives:
        match = any(hit.chunk.source_name == span["source"] and
                    instance_versions.get(hit.document_instance_id) == span["version"] and
                    hit.chunk.start_offset <= span["start"] < span["end"] <= hit.chunk.end_offset and
                    span["text"] in hit.chunk.text
                    for hit in context.values() for span in need["evidence"])
        covered.append(match)
    claims = _unit_claims(response) if response else []
    observed = set(citation_source_ids(response.answer)) | set(response.invalid_source_ids or ()) if response else set()
    citation_support = [bool(source in context and claim in context[source].chunk.text)
                        for claim, ids in claims for source in ids]
    known_facts = {n["fact"] for n in positives}
    output = {claim for claim, _ in claims}
    factual = bool(claims)
    correct = all(claim in known_facts for claim, _ in claims) if factual else None
    grounded = bool(claims) and not (observed - context.keys()) and all(
        ids and all(source in context and claim in context[source].chunk.text for source in ids)
        for claim, ids in claims)
    hit_count = len(known_facts & output)
    refused = bool(response and response.status in REFUSALS)
    acknowledged = bool(response and (UNKNOWN in response.answer or response.status == "partial_evidence"))
    # A failed request remains in the full task denominator.
    completed = (refused if case["expected"] == "refusal" else bool(
        response and response.status in {"answered", "partial_evidence"} and grounded and correct and
        hit_count == len(known_facts) and (case["expected"] != "partial" or acknowledged)
        and finish_reason != "length"))
    conditions = [(need, term) for need in positives for term in need["conditions"]]
    return ({"recall": recall_at_k(names, labels, FINAL_K), "mrr": reciprocal_rank(names, labels, FINAL_K),
             "hit_rate": bool(set(names[:FINAL_K]) & labels) if labels else None,
             "precision": precision_at_k(names, labels, FINAL_K),
             "complete_sources": labels <= set(names[:FINAL_K]) if labels else None,
             "fact_coverage": mean(covered) if positives else None,
             "need_coverage": sum(covered) / len(case["needs"]),
             "answer_correctness": correct, "task_completion": completed,
             "partial_success": bool(not completed and grounded and correct and hit_count) if positives else None,
             "wrong_refusal": refused if positives else None,
             "correct_no_evidence_refusal": refused if not positives else None,
             "citation_validity": len(observed & context.keys()) / len(observed) if observed else None,
             "citation_support": mean(citation_support) if citation_support else None,
             "condition_retention": mean(any(term in claim and claim == need["fact"] for claim in output)
                                         for need, term in conditions) if conditions else None,
             "truncated_publication": bool(response and response.status in PUBLISHED) if finish_reason == "length" else None},
            [{"id": need["id"], "context_covered": match, "answered": need["fact"] in output}
             for need, match in zip(positives, covered, strict=True)])


def build_corpus(runtime, documents, resources):
    with QdrantVectorStore(runtime.vector_store) as store:
        service = Lifecycle(store, SparseIndex(runtime.sparse_path), resources.embedding(runtime.embedding))
        kb = service.create_kb("V1.1 frozen quality")
        versions = {}
        for source, history in documents.items():
            logical = None
            for ordinal, text in enumerate(history, 1):
                row = service.upload(kb, source, text.encode("utf8"), document_id=logical)
                if row["status"] != "active":
                    raise RuntimeError(f"Fixture write failed: {source}/v{ordinal}")
                logical = row["document_id"]
                versions[row["dense_id"]] = ordinal
                versions[row["sparse_id"]] = ordinal
        if service.check(kb)["status"] != "healthy":
            raise RuntimeError("Fixture indexes are not healthy")
        other = service.create_kb("Isolation decoy")
        decoy = service.upload(other, "decoy.md", b"The staff parking permit fee is 999 CNY per month.")
        if decoy["status"] != "active":
            raise RuntimeError("Isolation fixture write failed")
    return kb, versions


def measure(case, mode, runtime, kb, resources, versions, *, high_reliability=False):
    model, diagnostics = ScriptedProvider(), QuestionDiagnostics()
    response, context, retrieval, ranked, error = None, {}, None, [], None
    started = perf_counter()
    with use_runtime_config(runtime), trace_scope("rag", knowledge_base_id=kb, retrieval_mode=mode) as trace:
        try:
            result = run_question(case["question"], kb, model, runtime=runtime, resources=resources,
                                  retrieval=RetrievalOptions(MODES[mode], final_top_k=FINAL_K), diagnostics=diagnostics,
                                  auto_route=mode == "E", agentic_auto=mode == "F",
                                  fixed_final_top_k=mode == "F", adaptive_budget=RetrievalBudget(),
                                  high_reliability=high_reliability)
            response, context = result.response, result.context_sources
            retrieval = getattr(response, "retrieval", None)
            ranked = response.retrieved_results
        except Exception as exc:
            error = type(exc).__name__
    if retrieval and retrieval.options.final_top_k != FINAL_K:
        raise AssertionError("Frozen final Top-K changed")
    metrics, needs = score(case, response, context, ranked, versions,
                           finish_reason=response.finish_reason if response else None)
    failures = (["execution_error"] if error or response is None else
                [response.status] if response.status not in PUBLISHED | REFUSALS else [])
    if metrics["fact_coverage"] is not None and metrics["fact_coverage"] < 1:
        failures.append("context_fact_gap")
    if metrics["wrong_refusal"]:
        failures.append("wrong_refusal")
    if metrics["answer_correctness"] is False:
        failures.append("wrong_or_irrelevant_claim")
    if not metrics["task_completion"]:
        failures.append("task_incomplete")
    return {"case_id": case["case_id"], "mode": mode, "split": case["split"], "category": case["category"],
            "metrics": metrics, "needs": needs, "failures": failures, "error": error,
            "response": asdict(response) if response else None,
            "context": {source: asdict(hit) for source, hit in context.items()},
            "model_calls": list(trace.usage), "scripted_outputs": model.outputs, "trace_id": trace.trace_id,
            "diagnostics": asdict(diagnostics), "seconds": perf_counter() - started,
            "stages": [{"name": item.stage_name, "status": item.status, "ms": item.duration_ms,
                        "metadata": item.metadata} for item in trace.stages]}


def aggregate(rows):
    result = {}
    for metric in rows[0]["metrics"]:
        values = [row["metrics"][metric] for row in rows if row["metrics"][metric] is not None]
        result[metric] = {"value": mean(values) if values else None, "n": len(values)}
    return {"rows": len(rows), "metrics": result, "failures": dict(Counter(f for r in rows for f in r["failures"])),
            "model_roles": dict(Counter(call["role"] for row in rows for call in row["model_calls"])),
            "quality_states": {axis: dict(Counter(
                row["response"]["quality"][axis] if row["response"] else "execution_error" for row in rows))
                for axis in ("generation", "citation", "semantic", "task", "publication")},
            "retrieval_calls": sum(s["name"] in {"dense_retrieval", "sparse_retrieval"} for row in rows for s in row["stages"])}


def markdown(report):
    lines = ["# V1.1 冻结离线评估", "", "真实本地检索，脚本化 Provider。用量 Token 为 N/A，付费调用 0。", ""]
    tables = [("全量", report["summary"]), *report["by_split"].items(), *report["by_category"].items()]
    columns = ("recall", "mrr", "hit_rate", "precision", "fact_coverage", "need_coverage", "complete_sources",
               "answer_correctness", "task_completion", "partial_success", "wrong_refusal", "correct_no_evidence_refusal",
               "citation_validity", "citation_support", "condition_retention", "truncated_publication")
    for title, modes in tables:
        lines += [f"## {title}", "", "| 模式 | " + " | ".join(columns) + " |",
                  "|" + "---|" * (len(columns) + 1)]
        for mode, summary in modes.items():
            measures = [summary["metrics"][key] for key in columns]
            lines.append(f"| {mode} | " + " | ".join("N/A (0)" if m["value"] is None else
                         f"{m['value']:.3f} ({m['n']})" for m in measures) + " |")
        lines.append("")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--high-reliability", action="store_true", help="Exercise the required semantic publication gate")
    args = parser.parse_args()
    manifest, documents, cases, pilot = load_frozen()
    report_dir = ROOT / "data" / "v11-quality-evaluation" / ("run-" + uuid4().hex)
    report_dir.mkdir(parents=True)
    with TemporaryDirectory(prefix="v11-kb-", dir=report_dir) as path:
        scratch = Path(path)
        runtime = load_config("evaluation", environ={}, dense_path=scratch / "dense", sparse_path=scratch / "sparse.sqlite3",
                              observability_enabled=False, context_chars=12000, context_tokens=2048)
        resources = ResourceManager()
        resources.reranker(runtime.reranker).load()
        kb, versions = build_corpus(runtime, documents, resources)
        rows = [measure(case, mode, runtime, kb, resources, versions, high_reliability=args.high_reliability)
                for case in cases for mode in MODES]
        model_info = asdict(resources.embedding(runtime.embedding).info)
    assert len(rows) == len(cases) * len(MODES) and load_frozen()[0] == manifest

    def groups(rows):
        return {mode: aggregate([row for row in rows if row["mode"] == mode]) for mode in MODES}

    report = {"frozen": manifest, "pilot": pilot, "cases": cases, "rows": rows,
              "high_reliability": args.high_reliability,
              "instructions": {"paid_calls": 0, "generator": "v11-lexical-fixture", "modes":
                               dict(zip(MODES, ("Dense", "Dense + Reranker", "Hybrid", "Hybrid + Reranker",
                                                "Auto Route", "Agentic Auto"), strict=True))},
              "top_k": FINAL_K, "context": asdict(runtime.context), "embedding": model_info,
              "reranker": runtime.reranker.revision, "versions": versions, "summary": groups(rows),
              "by_split": {split: groups([row for row in rows if row["split"] == split]) for split in ("dev", "holdout")},
              "by_category": {category: groups([row for row in rows if row["category"] == category])
                              for category in dict.fromkeys(case["category"] for case in cases)}}
    (report_dir / "quality_report.json").write_text(json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2), encoding="utf8")
    (report_dir / "quality_report.md").write_text(markdown(report), encoding="utf8")
    print(report_dir, flush=True)


if __name__ == "__main__":
    main()
