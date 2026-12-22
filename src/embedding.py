"""Local multilingual E5 inference and the embedding service contract."""

import hashlib
import json
import math
import re
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from threading import Lock
from time import perf_counter
from typing import Protocol

from .config import EMBEDDING_CACHE_PATH
from .models import EmbeddedChunk, EmbeddingInfo, TextChunk
from .resources import ModelLoading


MODEL_NAME = "intfloat/multilingual-e5-small"
MODEL_REVISION = "614241f622f53c4eeff9890bdc4f31cfecc418b3"
_PREFIX = {"document": "passage: ", "query": "query: "}
_FILES = (
    "1_Pooling/config.json", "config.json", "model.safetensors", "modules.json",
    "sentence_bert_config.json", "sentencepiece.bpe.model", "special_tokens_map.json",
    "tokenizer.json", "tokenizer_config.json",
)


class EmbeddingError(ValueError):
    """Embedding request failed."""


class ModelCacheError(EmbeddingError):
    pass


class ModelLoadError(EmbeddingError):
    pass


class TokenLimitError(EmbeddingError):
    pass


class InferenceError(EmbeddingError):
    pass


class VectorError(EmbeddingError):
    pass


class EmbeddingBudgetError(EmbeddingError):
    pass


@dataclass(frozen=True)
class EmbeddingConfig:
    model_name: str = MODEL_NAME
    model_revision: str = MODEL_REVISION
    device: str = "cpu"
    batch_size: int = 16
    normalize: bool = True
    model_cache_dir: Path | str = EMBEDDING_CACHE_PATH
    local_files_only: bool = True
    max_batch_items: int = 64
    max_total_chunks: int = 4096
    max_vector_values: int = 2_000_000

    def __post_init__(self) -> None:
        if self.model_name != MODEL_NAME or not isinstance(self.model_revision, str) or not re.fullmatch(
            r"[0-9a-f]{40}", self.model_revision
        ):
            raise EmbeddingError("需要受支持的 E5 模型与完整提交 SHA。")
        if self.device != "cpu" or self.normalize is not True or type(self.local_files_only) is not bool:
            raise EmbeddingError("当前 Provider 仅支持 CPU 和归一化输出。")
        if not isinstance(self.model_cache_dir, (str, Path)) or not str(self.model_cache_dir).strip():
            raise EmbeddingError("模型缓存路径无效。")
        for name in ("batch_size", "max_batch_items", "max_total_chunks", "max_vector_values"):
            value = getattr(self, name)
            if type(value) is not int or value <= 0:
                raise EmbeddingError(f"{name} 必须为正整数。")
        if not self.batch_size <= self.max_batch_items <= 64:
            raise EmbeddingError("需要 batch_size <= max_batch_items <= 64。")


class EmbeddingProvider(Protocol):
    @property
    def info(self) -> EmbeddingInfo: ...

    @property
    def max_tokens(self) -> int: ...

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]: ...
    def embed_query(self, text: str) -> list[float]: ...
    def count_tokens(self, text: str, *, input_type: str) -> int: ...


def _snapshot(config: EmbeddingConfig) -> Path:
    from huggingface_hub import snapshot_download

    path = Path(snapshot_download(
        config.model_name, revision=config.model_revision, cache_dir=config.model_cache_dir,
        local_files_only=config.local_files_only, allow_patterns=list(_FILES), token=False,
    ))
    if path.name != config.model_revision:
        raise ModelLoadError("模型快照与配置 revision 不一致。")
    missing = [name for name in _FILES if not (path / name).is_file()]
    if missing:
        raise ModelCacheError(f"模型文件缺失，请运行 --prepare-embedding-model。{', '.join(missing)}")
    return path


def prepare_embedding_model(config: EmbeddingConfig) -> dict:
    """Explicitly fetch and validate the pinned public snapshot."""
    from huggingface_hub.errors import LocalEntryNotFoundError

    offline_config = replace(config, local_files_only=True)
    try:
        try:
            path = _snapshot(offline_config)
        except (LocalEntryNotFoundError, ModelCacheError):
            path = _snapshot(replace(config, local_files_only=False))
    except EmbeddingError:
        raise
    except Exception as exc:
        raise ModelCacheError(f"下载模型失败：{exc}") from exc
    provider = SentenceTransformerProvider(offline_config)
    info = provider.info
    return {"model_name": info.model_name, "revision": info.model_revision,
            "cache": str(path), "bytes": sum((path / name).stat().st_size for name in _FILES),
            "load_seconds": provider.load_seconds, "device": config.device,
            "dimensions": info.dimensions, "max_tokens": provider.max_tokens}


def _model_input(text: str, input_type: str) -> str:
    if input_type not in _PREFIX or not isinstance(text, str) or not text.strip():
        raise EmbeddingError("模型输入必须为非空正文，类型须为 document 或 query。")
    prefix = _PREFIX[input_type]
    return prefix + text


def _space_id(config: EmbeddingConfig, dimensions: int) -> str:
    contract = ("e5-prefix-v2", config.model_name, config.model_revision,
                dimensions, _PREFIX, config.normalize, "float32")
    return hashlib.sha256(json.dumps(contract, sort_keys=True).encode("utf-8")).hexdigest()


def _validate_vectors(vectors: list[list[float]], items: int, dimensions: int) -> None:
    if len(vectors) != items:
        raise VectorError(f"向量数量不匹配，预期 {items}，实际 {len(vectors)}。")
    for vector in vectors:
        if len(vector) != dimensions:
            raise VectorError(f"向量维度不匹配，预期 {dimensions}，实际 {len(vector)}。")
        if not all(type(x) in (float, int) and math.isfinite(x) for x in vector):
            raise VectorError("向量包含非有限值或无效数值。")
        if not math.isclose(math.hypot(*vector), 1, abs_tol=1e-5):
            raise VectorError("向量范数偏离 1。")


class SentenceTransformerProvider:
    def __init__(self, config: EmbeddingConfig | None = None) -> None:
        self.config = config if config is not None else EmbeddingConfig()
        self._model = None
        self._model_lock = Lock()
        self.loading = ModelLoading()
        self.load_seconds = None

    def _load(self) -> None:
        self.loading.touch()
        with self._model_lock:
            if self._model is None:
                with self.loading.attempt():
                    self._initialize_model()

    def _initialize_model(self) -> None:
        started = perf_counter()
        try:
            from huggingface_hub.errors import LocalEntryNotFoundError
        except ImportError as exc:
            raise ModelLoadError("推理依赖缺失，请按 requirements.txt 安装。") from exc
        try:
            path = _snapshot(self.config)
        except LocalEntryNotFoundError as exc:
            raise ModelCacheError("找不到指定模型快照，请运行 --prepare-embedding-model。") from exc
        except EmbeddingError:
            raise
        except Exception as exc:
            raise ModelLoadError(f"无法定位模型：{exc}") from exc
        try:
            from sentence_transformers import SentenceTransformer

            model = SentenceTransformer(str(path), device=self.config.device, trust_remote_code=False,
                                        local_files_only=True, model_kwargs={"use_safetensors": True})
            model.float().eval()
            dimensions = model.get_sentence_embedding_dimension()
            max_tokens = min(model.max_seq_length, model.tokenizer.model_max_length)
            if dimensions != 384 or max_tokens != 512:
                raise ModelLoadError(f"E5 配置不匹配，实测 {dimensions} 维 / {max_tokens} Token。")
        except EmbeddingError:
            raise
        except Exception as exc:
            raise ModelLoadError(f"加载模型失败：{exc}") from exc
        self._info = EmbeddingInfo("sentence-transformers", self.config.model_name,
                                   self.config.model_revision, _space_id(self.config, dimensions),
                                   dimensions, True, "float32", 0)
        self._max_tokens = max_tokens
        self._model = model
        self.load_seconds = perf_counter() - started

    @property
    def info(self) -> EmbeddingInfo:
        self._load()
        return self._info

    @property
    def max_tokens(self) -> int:
        self._load()
        return self._max_tokens

    def count_tokens(self, text: str, *, input_type: str) -> int:
        prepared = _model_input(text, input_type)
        self._load()
        with self._model_lock:
            return len(self._model.tokenizer(prepared, add_special_tokens=True,
                                             truncation=False, verbose=False)["input_ids"])

    def _infer(self, texts: list[str]) -> list[list[float]]:
        import torch

        with self._model_lock, torch.inference_mode():
            features = self._model.tokenizer(texts, add_special_tokens=True, padding=True,
                                             truncation=False, return_tensors="pt")
            vectors = self._model(features)["sentence_embedding"].float()
            return torch.nn.functional.normalize(vectors, p=2, dim=1).tolist()

    def _embed(self, texts: Sequence[str], input_type: str) -> list[list[float]]:
        if not texts:
            return []
        if len(texts) > self.config.max_total_chunks:
            raise EmbeddingBudgetError("输入数量超出预算。")
        prepared = [_model_input(text, input_type) for text in texts]
        _check_budget(len(texts), self, self.config)
        for index, text in enumerate(texts):
            count = self.count_tokens(text, input_type=input_type)
            _check_tokens(count, self.max_tokens, f"{input_type} 输入 {index}")
        vectors = []
        for start in range(0, len(prepared), self.config.batch_size):
            batch = prepared[start:start + self.config.batch_size]
            try:
                result = self._infer(batch)
            except Exception as exc:
                raise InferenceError(f"模型推理失败，批次起点 {start}：{exc}") from exc
            _validate_vectors(result, len(batch), self.info.dimensions)
            vectors.extend(result)
        return vectors

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        if isinstance(texts, str):
            raise EmbeddingError("文档输入必须为文本序列。")
        return self._embed(texts, "document")

    def embed_query(self, text: str) -> list[float]:
        return self._embed([text], "query")[0]


def _check_tokens(count: int, limit: int, label: str) -> None:
    if count > limit:
        raise TokenLimitError(f"{label} 有 {count} Token，模型上限 {limit}。文档可调低 chunk_size 重试。")


def _check_budget(count: int, provider: EmbeddingProvider, config: EmbeddingConfig) -> None:
    if count > config.max_total_chunks or count * provider.info.dimensions > config.max_vector_values:
        raise EmbeddingBudgetError("向量数量或累计输出维度超出预算。")


def embed_chunks(chunks: Sequence[TextChunk], provider: EmbeddingProvider, *,
                 config: EmbeddingConfig | None = None) -> list[EmbeddedChunk]:
    """Preflight every chunk before invoking any model batch."""
    if not chunks:
        return []
    config = config or (provider.config if isinstance(provider, SentenceTransformerProvider) else EmbeddingConfig())
    labels = []
    for chunk in chunks:
        label = f"{chunk.chunk_id} ({chunk.source_name}, 块 {chunk.block_index}, 页 {chunk.page_number})"
        if not isinstance(chunk.text, str) or not chunk.text.strip():
            raise EmbeddingError(f"{label} 的切片正文为空白。")
        labels.append(label)
    _check_budget(len(chunks), provider, config)
    counts = []
    for chunk, label in zip(chunks, labels, strict=True):
        count = provider.count_tokens(chunk.text, input_type="document")
        _check_tokens(count, provider.max_tokens, label)
        counts.append(count)
    info = provider.info
    embedded = []
    for start in range(0, len(chunks), config.batch_size):
        batch = chunks[start:start + config.batch_size]
        vectors = provider.embed_documents([chunk.text for chunk in batch])
        _validate_vectors(vectors, len(batch), info.dimensions)
        embedded.extend(EmbeddedChunk(chunk, vector, replace(info, token_count=count))
                        for chunk, vector, count in zip(batch, vectors, counts[start:start + len(batch)], strict=True))
    return embedded
