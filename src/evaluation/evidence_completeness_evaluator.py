"""Evaluate source-preserving Context assembly on frozen cross-chunk cases."""

import argparse
import hashlib
import json
from io import BytesIO
from pathlib import Path
from time import perf_counter
from uuid import uuid4

from docx import Document
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

from ..config import ROOT, load_config
from ..document_parser import parse_document
from ..lifecycle import Lifecycle
from ..llm import LLMResponse
from ..question_workflow import run_question
from ..resources import ResourceManager
from ..retrieval_pipeline import RetrievalMode, RetrievalOptions
from ..sparse_retriever import SparseIndex
from ..vector_store import QdrantVectorStore

DATA = ROOT / "evaluation/datasets/evidence_completeness_v1.json"


def _document(kind, title, fact, condition):
    if kind == "md":
        filler = "\n".join(f"{title} records use a numbered transfer form with a dated inventory reference."
                           for _ in range(7))
        return "md", f"# {title}\n\n{fact}\n{filler}\n\n## Eligibility\n{condition}\n".encode()
    stream = BytesIO()
    if kind == "pdf":
        pdf = PdfWriter()
        font = DictionaryObject({NameObject("/Type"): NameObject("/Font"),
                                 NameObject("/Subtype"): NameObject("/Type1"),
                                 NameObject("/BaseFont"): NameObject("/Helvetica")})
        for text in (fact, condition):
            page = pdf.add_blank_page(width=650, height=180)
            page[NameObject("/Resources")] = DictionaryObject({
                NameObject("/Font"): DictionaryObject({NameObject("/F1"): font})})
            contents = DecodedStreamObject()
            contents.set_data(f"BT /F1 11 Tf 20 90 Td ({text}) Tj ET".encode("ascii"))
            page[NameObject("/Contents")] = pdf._add_object(contents)
        pdf.write(stream)
        return "pdf", stream.getvalue()
    doc = Document()
    doc.add_heading(title)
    if kind == "table":
        table = doc.add_table(rows=0, cols=2)
        for row in (("Identifier", "Release time" if "Freight" in title else "Daily ceiling"), fact.split("\t")):
            cells = table.add_row().cells
            for cell, value in zip(cells, row, strict=True):
                cell.text = value
    else:
        doc.add_paragraph(fact)
    doc.add_paragraph(condition)
    doc.save(stream)
    return "docx", stream.getvalue()


class CitationFixture:
    """Echo the supplied citation IDs, independent of task labels."""

    def __init__(self):
        self.context = ""
        self.calls = 0

    def generate(self, messages):
        evidence = json.loads(messages[-1]["content"])["evidence"]
        self.context = json.dumps(evidence, ensure_ascii=False, separators=(",", ":"))
        self.calls += 1
        return LLMResponse("Fixture " + " ".join(f"[{item['source_id']}]" for item in evidence),
                           "fake", "citation-fixture", None, "stop")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--include-adjacent", action="store_true")
    args = parser.parse_args()
    source_bytes = DATA.read_bytes()
    frozen = json.loads(DATA.with_suffix(".freeze.json").read_text(encoding="utf8"))
    if hashlib.sha256(source_bytes).hexdigest() != frozen["dataset_sha256"]:
        raise ValueError("Frozen evidence dataset changed.")
    bundle = json.loads(source_bytes)
    out = ROOT / "data/evidence-completeness" / f"run-{uuid4().hex}"
    out.mkdir(parents=True)
    runtime = load_config("evaluation", environ={}, dense_path=out / "dense",
                          sparse_path=out / "sparse.sqlite3", observability_enabled=False,
                          context_tokens=None)
    resources = ResourceManager()
    labels = {}
    with QdrantVectorStore(runtime.vector_store) as store:
        lifecycle = Lifecycle(store, SparseIndex(runtime.sparse_path), resources.embedding(runtime.embedding))
        kb = lifecycle.create_kb("Evidence completeness")
        for case_id, kind, title, query, fact, condition in bundle["cases"]:
            extension, content = _document(kind, title, fact, condition)
            source = f"{case_id}.{extension}"
            path = out / source
            path.write_bytes(content)
            blocks = parse_document(path).blocks
            spans = {}
            for key, text in (("fact", fact), ("condition", condition)):
                [block] = [block for block in blocks if text in block.text]
                start = block.text.index(text)
                spans[key] = {"block": block.block_index, "page": block.page_number,
                              "start": start, "end": start + len(text), "text": text}
            labels[case_id] = {"source": source, "question": query, **spans}
            assert lifecycle.upload(kb, source, content)["status"] == "active"
            for i in range(6):
                decoy = f"# {title} records\n\n{query} The {title} request form has tracking category {i+1}."
                assert lifecycle.upload(kb, f"{case_id}-form-{i}.md", decoy.encode())["status"] == "active"
        chunks = store.count(kb)
    label_text = json.dumps(labels, ensure_ascii=False, sort_keys=True)
    if hashlib.sha256(label_text.encode()).hexdigest() != frozen["spans_sha256"]:
        raise ValueError("Frozen parsed evidence positions changed.")
    (out / "frozen_spans.json").write_text(label_text, encoding="utf8")
    resources.reranker(runtime.reranker).load()
    rows = []
    for mode in (RetrievalMode.DENSE, RetrievalMode.DENSE_RERANK):
        for case_id, label in labels.items():
            for adjacent in ([False, True] if args.include_adjacent else [False]):
                model = CitationFixture()
                started = perf_counter()
                toggles = {"adjacent_evidence": True} if adjacent else {}
                result = run_question(label["question"], kb, model, runtime=runtime, resources=resources,
                                      retrieval=RetrievalOptions(mode), **toggles)
                elapsed = perf_counter() - started
                context = result.context_sources
                def matches(hit, span):
                    chunk = hit.chunk
                    return (chunk.source_name == label["source"] and chunk.block_index == span["block"]
                            and chunk.page_number == span["page"] and chunk.start_offset <= span["start"]
                            and chunk.end_offset >= span["end"] and span["text"] in chunk.text)
                coverage = {key: any(matches(hit, label[key]) for hit in context.values())
                            for key in ("fact", "condition")}
                ranked = result.response.retrieval.results
                retrieved = {hit.chunk.chunk_id for hit in ranked}
                extra = [hit for hit in context.values() if hit.chunk.chunk_id not in retrieved]
                citations = result.response.citations
                valid_citations = sum((c.source_name, c.document_instance_id, c.chunk_id, c.page_number,
                                       c.start_offset, c.end_offset) ==
                                      (hit.chunk.source_name, hit.document_instance_id, hit.chunk.chunk_id,
                                       hit.chunk.page_number, hit.chunk.start_offset, hit.chunk.end_offset)
                                      for c in citations if (hit := context.get(c.source_id)) is not None)
                rows.append({"case": case_id, "mode": mode, "adjacent": adjacent,
                             "file_recall": any(hit.chunk.source_name == label["source"] for hit in ranked),
                             **coverage, "complete": all(coverage.values()), "chars": len(model.context),
                             "extra_non_gold": sum(not any(matches(hit, label[key]) for key in coverage) for hit in extra),
                             "extra": len(extra), "citations": len(citations), "valid_citations": valid_citations,
                             "calls": model.calls, "seconds": elapsed,
                             "ranked": [hit.chunk.source_name for hit in ranked]})
    assert DATA.read_bytes() == source_bytes
    (out / "report.json").write_text(json.dumps({"version": bundle["version"], "chunks": chunks,
        "dataset_sha256": hashlib.sha256(source_bytes).hexdigest(),
        "spans_sha256": hashlib.sha256(label_text.encode()).hexdigest(),
        "context": {"chars": runtime.context.max_chars, "tokens": runtime.context.max_tokens},
        "top_k": 5, "rows": rows}, ensure_ascii=False, indent=2), encoding="utf8")
    print(out)


if __name__ == "__main__":
    main()
