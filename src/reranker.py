"""Offline CPU cross-encoder reranking; original retrieval results are preserved."""

import argparse
import json
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from threading import Lock
from time import perf_counter
from typing import Protocol

from .config import RERANKER_CACHE_PATH
from .hybrid_retriever import HybridSearchResult
from .models import SearchResult
from .observability import stage
from .resources import ModelLoading
from .sparse_retriever import SparseSearchResult

MODEL_NAME = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
MODEL_REVISION = "1427fd652930e4ba29e8149678df786c240d8825"
CACHE_DIR = RERANKER_CACHE_PATH
FILES = {
    "config.json": 891,
    "model.safetensors": 470_592_698,
    "special_tokens_map.json": 239,
    "tokenizer.json": 17_082_660,
    "tokenizer_config.json": 435,
}
Candidate = SearchResult | SparseSearchResult | HybridSearchResult


class RerankerError(ValueError):
    """Invalid reranker input, unavailable model, or failed inference."""


@dataclass(frozen=True)
class RerankerConfig:
    cache_dir: Path = CACHE_DIR
    max_pair_tokens: int = 512
    batch_size: int = 4
    max_batch_tokens: int = 2048
    max_candidates: int = 200
    max_query_chars: int = 4096
    max_chunk_chars: int = 32768
    model_name: str = MODEL_NAME
    revision: str = MODEL_REVISION
    device: str = "cpu"

    def __post_init__(self) -> None:
        if (self.model_name, self.revision, self.device) != (MODEL_NAME, MODEL_REVISION, "cpu"):
            raise RerankerError("Cross-Encoder 仅支持固定模型、revision 和 CPU。")
        for field in ("max_pair_tokens", "batch_size", "max_batch_tokens", "max_candidates",
                      "max_query_chars", "max_chunk_chars"):
            value = getattr(self, field)
            if type(value) is not int or value <= 0:
                raise RerankerError(f"{field} 必须为正整数。")
        if not 8 <= self.max_pair_tokens <= 512:
            raise RerankerError("模型的配对 Token 上限须在 8 至 512 之间。")
        if self.batch_size * self.max_pair_tokens > self.max_batch_tokens:
            raise RerankerError("批量配置超出填充后的 Token 预算。")


@dataclass(frozen=True)
class PairScore:
    logit: float
    input_tokens: int
    used_tokens: int

    @property
    def truncated(self) -> bool:
        return self.used_tokens < self.input_tokens


class PairScorer(Protocol):
    config: RerankerConfig

    def score_batch(self, query: str, passages: Sequence[str]) -> Sequence[PairScore]: ...


@dataclass(frozen=True)
class RerankedHit:
    candidate: Candidate
    original_rank: int
    reranker_score: float
    final_rank: int
    tokens: PairScore


@dataclass(frozen=True)
class RerankRun:
    results: tuple[RerankedHit, ...]
    candidate_count: int
    input_tokens: int
    used_tokens: int
    truncated_candidates: int
    elapsed_seconds: float


def _snapshot(cache_dir: Path, *, offline: bool) -> Path:
    from huggingface_hub import snapshot_download

    try:
        path = Path(snapshot_download(
            MODEL_NAME, revision=MODEL_REVISION, cache_dir=cache_dir,
            local_files_only=offline, allow_patterns=list(FILES), token=False, max_workers=2,
        ))
        if path.name != MODEL_REVISION or any(
            not (path / name).is_file() or (path / name).stat().st_size != size for name, size in FILES.items()
        ):
            raise RerankerError("固定模型快照的文件缺失或大小不符。")
    except Exception as exc:
        instruction = "请先运行 python -m src.reranker --prepare。" if offline else "下载固定模型快照失败。"
        raise RerankerError(f"无法读取重排序模型快照。{instruction}") from exc
    return path


class LocalCrossEncoder:
    model_name = MODEL_NAME
    revision = MODEL_REVISION
    device = "cpu"

    def __init__(self, config: RerankerConfig | None = None):
        self.config = config or RerankerConfig()
        self.load_seconds = 0.0
        self._model = None
        self._model_lock = Lock()
        self.loading = ModelLoading()

    def load(self) -> None:
        self.loading.touch()
        with self._model_lock:
            if self._model is None:
                with self.loading.attempt():
                    self._initialize_model()

    def _initialize_model(self) -> None:
        started = perf_counter()
        path = _snapshot(self.config.cache_dir, offline=True)
        try:
            from transformers import AutoModelForSequenceClassification, AutoTokenizer

            tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False,
                                                      use_fast=True)
            model = AutoModelForSequenceClassification.from_pretrained(
                path, local_files_only=True, trust_remote_code=False, use_safetensors=True,
            ).to(self.device).eval()
            if not tokenizer.is_fast or model.config.num_labels != 1:
                raise RerankerError("模型必须提供 fast tokenizer 及单一相关性 logit。")
        except Exception as exc:
            raise RerankerError("本地 Cross-Encoder 加载失败。") from exc
        self._tokenizer = tokenizer
        self._model = model
        self.load_seconds = perf_counter() - started

    def score_batch(self, query: str, passages: Sequence[str]) -> tuple[PairScore, ...]:
        if not 1 <= len(passages) <= self.config.batch_size:
            raise RerankerError("推理批次为空或超过批量预算。")
        _validate_texts(query, passages, self.config)
        self.load()
        with self._model_lock:
            return self._score_batch(query, passages)

    def _score_batch(self, query: str, passages: Sequence[str]) -> tuple[PairScore, ...]:
        import torch

        tokenizer = self._tokenizer
        try:
            query_length = len(tokenizer(query, add_special_tokens=False, verbose=False)["input_ids"])
            special = tokenizer.num_special_tokens_to_add(pair=True)
            if query_length + special >= self.config.max_pair_tokens:
                raise RerankerError("查询 Token 超过预算，无法保留完整查询与至少一个正文 Token。")
            passage_ids = tokenizer(list(passages), add_special_tokens=False, verbose=False)["input_ids"]
            original = [query_length + special + len(ids) for ids in passage_ids]
            batch = tokenizer([query] * len(passages), list(passages), truncation="only_second",
                              max_length=self.config.max_pair_tokens, padding=True, return_tensors="pt")
            used = batch["attention_mask"].sum(dim=1).tolist()
            if batch["input_ids"].numel() > self.config.max_batch_tokens:
                raise RerankerError("填充后的输入超过批量 Token 预算。")
            with torch.inference_mode():
                logits = self._model(**batch).logits
            if tuple(logits.shape) != (len(passages), 1):
                raise RerankerError("Cross-Encoder 输出形状不符。")
            return tuple(PairScore(score, count, actual)
                         for score, count, actual in zip(logits[:, 0].tolist(), original, used, strict=True))
        except RerankerError:
            raise
        except (RuntimeError, ValueError, MemoryError) as exc:
            raise RerankerError("本地 Cross-Encoder 推理失败。") from exc


def _validate_texts(query: str, passages: Sequence[str], config: RerankerConfig) -> None:
    if not isinstance(query, str) or not query.strip() or len(query) > config.max_query_chars:
        raise RerankerError("查询为空或超出字符预算。")
    if any(not isinstance(text, str) or not text.strip() or len(text) > config.max_chunk_chars
           for text in passages):
        raise RerankerError("候选正文为空或超出字符预算。")


def rerank(query: str, candidates: Sequence[Candidate], scorer: PairScorer, *, top_k: int = 5) -> RerankRun:
    """Score each original candidate; equal logits preserve input order."""
    with stage("reranking", candidate_count=len(candidates), batch_size=scorer.config.batch_size,
               model=getattr(scorer, "model_name", None), model_revision=getattr(scorer, "revision", None),
               device=getattr(scorer, "device", None), top_k=top_k):
        return _rerank(query, candidates, scorer, top_k=top_k)


def _rerank(query: str, candidates: Sequence[Candidate], scorer: PairScorer, *, top_k: int) -> RerankRun:
    started = perf_counter()
    config = scorer.config
    if type(top_k) is not int or top_k < 1 or len(candidates) > config.max_candidates:
        raise RerankerError("Top-K 或候选数量超出允许范围。")
    if len({hit.knowledge_base_id for hit in candidates}) > 1:
        raise RerankerError("重排序候选必须来自同一知识库。")
    passages = [hit.chunk.text for hit in candidates]
    _validate_texts(query, passages, config)

    scores = []
    for offset in range(0, len(passages), config.batch_size):
        batch = passages[offset:offset + config.batch_size]
        items = scorer.score_batch(query, batch)
        if len(items) != len(batch) or any(
            not isinstance(item, PairScore) or type(item.logit) not in (int, float) or not math.isfinite(item.logit)
            or type(item.used_tokens) is not int or type(item.input_tokens) is not int
            or not 0 < item.used_tokens <= min(item.input_tokens, config.max_pair_tokens)
            for item in items
        ):
            raise RerankerError("Cross-Encoder 的分数或 Token 统计无效。")
        scores.extend(items)
    ranked = sorted(range(len(scores)), key=lambda index: -scores[index].logit)
    results = tuple(RerankedHit(candidates[index], index + 1, scores[index].logit, rank, scores[index])
                    for rank, index in enumerate(ranked[:top_k], 1))
    return RerankRun(results, len(scores), sum(item.input_tokens for item in scores),
                     sum(item.used_tokens for item in scores), sum(item.truncated for item in scores),
                     perf_counter() - started)


def main() -> None:
    parser = argparse.ArgumentParser(description="显式准备本地 Cross-Encoder 权重")
    parser.add_argument("--prepare", action="store_true", required=True)
    args = parser.parse_args()
    try:
        path = _snapshot(CACHE_DIR, offline=not args.prepare)
    except RerankerError as exc:
        parser.exit(2, f"{exc}\n")
    print(json.dumps({"model": MODEL_NAME, "revision": MODEL_REVISION,
                      "snapshot_bytes": sum(FILES.values()), "path": str(path)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
