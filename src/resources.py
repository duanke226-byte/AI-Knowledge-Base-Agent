"""Process-local model ownership and safe resource diagnostics."""

from __future__ import annotations

from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock
from time import perf_counter
from typing import TYPE_CHECKING, Literal, Protocol, TypeVar

if TYPE_CHECKING:
    from .embedding import EmbeddingConfig, SentenceTransformerProvider
    from .reranker import LocalCrossEncoder, RerankerConfig

LoadStatus = Literal["unloaded", "loading", "ready", "failed"]


@dataclass(frozen=True)
class ModelState:
    status: LoadStatus = "unloaded"
    load_seconds: float | None = None
    load_count: int = 0
    load_failures: int = 0
    last_used_at: datetime | None = None


class ModelLoading:
    """Track load attempts without holding the diagnostics lock during initialization."""

    def __init__(self) -> None:
        self._lock = Lock()
        self._state = ModelState()

    def touch(self) -> None:
        with self._lock:
            self._state = replace(self._state, last_used_at=datetime.now(timezone.utc))

    def snapshot(self) -> ModelState:
        with self._lock:
            return self._state

    @contextmanager
    def attempt(self):
        with self._lock:
            self._state = replace(self._state, status="loading")
        start = perf_counter()
        try:
            yield
        except BaseException:
            with self._lock:
                self._state = replace(self._state, status="failed", load_seconds=perf_counter() - start,
                                      load_failures=self._state.load_failures + 1)
            raise
        else:
            with self._lock:
                self._state = replace(self._state, status="ready", load_seconds=perf_counter() - start,
                                      load_count=self._state.load_count + 1)


@dataclass(frozen=True)
class ResourceDiagnostic:
    resource_type: Literal["embedding", "reranker"]
    model_name: str
    revision: str
    device: str
    reuse_count: int
    state: ModelState


class _TrackedModel(Protocol):
    loading: ModelLoading


_Config = TypeVar("_Config")
_Model = TypeVar("_Model", bound=_TrackedModel)


@dataclass
class _Entry[_Resource: _TrackedModel]:
    model: _Resource
    reuse_count: int = 0


class ResourceManager:
    """Own lazy model instances. Eviction leaves existing caller references usable."""

    def __init__(self) -> None:
        self._lock = Lock()
        self._embeddings: dict[EmbeddingConfig, _Entry[SentenceTransformerProvider]] = {}
        self._rerankers: dict[RerankerConfig, _Entry[LocalCrossEncoder]] = {}

    def _get(self, entries: dict[_Config, _Entry[_Model]], config: _Config,
             factory: Callable[[_Config], _Model]) -> _Model:
        entry = entries.get(config)
        if entry is None:
            entry = entries[config] = _Entry(factory(config))
        else:
            entry.reuse_count += 1
        entry.model.loading.touch()
        return entry.model

    @staticmethod
    def _embedding_key(config: EmbeddingConfig) -> EmbeddingConfig:
        return replace(config, model_cache_dir=Path(config.model_cache_dir).resolve())

    @staticmethod
    def _reranker_key(config: RerankerConfig) -> RerankerConfig:
        return replace(config, cache_dir=Path(config.cache_dir).resolve())

    def embedding(self, config: EmbeddingConfig) -> SentenceTransformerProvider:
        from .embedding import SentenceTransformerProvider

        key = self._embedding_key(config)
        with self._lock:
            return self._get(self._embeddings, key, SentenceTransformerProvider)

    def reranker(self, config: RerankerConfig) -> LocalCrossEncoder:
        from .reranker import LocalCrossEncoder

        key = self._reranker_key(config)
        with self._lock:
            return self._get(self._rerankers, key, LocalCrossEncoder)

    def release_embedding(self, config: EmbeddingConfig) -> bool:
        key = self._embedding_key(config)
        with self._lock:
            entry = self._embeddings.pop(key, None)
        return entry is not None

    def release_reranker(self, config: RerankerConfig) -> bool:
        key = self._reranker_key(config)
        with self._lock:
            entry = self._rerankers.pop(key, None)
        return entry is not None

    def release_all(self) -> int:
        with self._lock:
            embeddings, rerankers = self._embeddings, self._rerankers
            self._embeddings, self._rerankers = {}, {}
        return len(embeddings) + len(rerankers)

    def diagnostics(self) -> tuple[ResourceDiagnostic, ...]:
        with self._lock:
            return (
                *(ResourceDiagnostic("embedding", config.model_name, config.model_revision, config.device,
                                     entry.reuse_count, entry.model.loading.snapshot())
                  for config, entry in self._embeddings.items()),
                *(ResourceDiagnostic("reranker", config.model_name, config.revision, config.device,
                                     entry.reuse_count, entry.model.loading.snapshot())
                  for config, entry in self._rerankers.items()),
            )
