"""Measurements for the built-in multilingual embedding example."""

import math
from dataclasses import asdict
from time import perf_counter

from .embedding import SentenceTransformerProvider
from .similarity import cosine_similarity


QUERY = "员工每年可以享受多少天带薪年假？"
PASSAGES = {
    "B": "公司关于员工休假的规定是什么？",
    "C": "社員の有給休暇に関する会社の規定は何ですか。",
    "D": "What is the company's paid annual leave policy?",
    "E": "如何计算汽车发动机的功率？",
}


def vector_summary(vector: list[float], full: bool = False) -> dict:
    return {"head": vector[:8], "l2_norm": math.hypot(*vector),
            **({"vector": vector} if full else {})}


def run_demo(provider: SentenceTransformerProvider, full: bool = False) -> dict:
    info = provider.info
    started = perf_counter()
    documents = provider.embed_documents(list(PASSAGES.values()))
    document_seconds = perf_counter() - started
    started = perf_counter()
    query = provider.embed_query(QUERY)
    query_seconds = perf_counter() - started
    rows = []
    for (label, passage), vector in zip(PASSAGES.items(), documents, strict=True):
        rows.append({"label": label, "text": passage,
                     "tokens": provider.count_tokens(passage, input_type="document"),
                     "cosine": cosine_similarity(query, vector), **vector_summary(vector, full)})
    return {"model": asdict(info), "device": provider.config.device,
            "load_seconds": provider.load_seconds, "document_seconds": document_seconds,
            "query_seconds": query_seconds,
            "query": {"text": QUERY, "tokens": provider.count_tokens(QUERY, input_type="query"),
                      **vector_summary(query, full)},
            "passages": sorted(rows, key=lambda row: row["cosine"], reverse=True)}
