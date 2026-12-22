"""Resolve runtime configuration without loading dotenv or mutating the environment."""

import os
from collections.abc import Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import asdict, dataclass
from enum import StrEnum
from pathlib import Path
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from .embedding import EmbeddingConfig
    from .llm import LLMConfig
    from .reranker import RerankerConfig
    from .retrieval_pipeline import RetrievalOptions
    from .vector_store import VectorStoreConfig

Profile = Literal["project", "web", "cli", "evaluation", "evaluation_dense", "test"]
CONFIG_VERSION = "runtime-config-v1"
ROOT = Path(__file__).resolve().parents[1]
API_KEY_ENV = "DEEPSEEK_API_KEY"
OBSERVABILITY_PATH = ROOT / "data" / "observability.sqlite3"
WEB_DENSE_PATH = ROOT / "data" / "phase5-acceptance" / "db"
DENSE_PATH = ROOT / "data" / "qdrant"
SPARSE_PATH = ROOT / "data" / "sparse" / "index.sqlite3"
EMBEDDING_CACHE_PATH = ROOT / "data" / "embedding-models"
RERANKER_CACHE_PATH = ROOT / "data" / "reranker-models"


class ConfigurationError(ValueError):
    pass


class RouterPromptVersion(StrEnum):
    V1 = "query-understanding-v1"
    V2 = "query-understanding-v2"


@dataclass(frozen=True)
class ContextConfig:
    max_chars: int = 12000
    max_tokens: int | None = None

    def __post_init__(self):
        for value in (self.max_chars,) + (() if self.max_tokens is None else (self.max_tokens,)):
            if type(value) is not int or value < 1:
                raise ConfigurationError("Context 预算必须为正整数。")


@dataclass(frozen=True)
class ObservabilityConfig:
    path: Path = OBSERVABILITY_PATH
    enabled: bool = True
    text_summary: bool = False


@dataclass(frozen=True)
class DiagnosticsConfig:
    enabled: bool = False


@dataclass(frozen=True, repr=False)
class RuntimeConfig:
    profile: Profile
    embedding: "EmbeddingConfig"
    reranker: "RerankerConfig"
    vector_store: "VectorStoreConfig"
    sparse_path: Path
    retrieval: "RetrievalOptions"
    context: ContextConfig
    llm: "LLMConfig"
    observability: ObservabilityConfig
    diagnostics: DiagnosticsConfig
    api_key_configured: bool
    sources: tuple[tuple[str, str], ...]
    router_prompt_version: RouterPromptVersion = RouterPromptVersion.V1
    query_rewrite_enabled: bool = False
    query_decomposition_enabled: bool = False
    adaptive_retrieval_enabled: bool = False
    corrective_rag_enabled: bool = False
    high_reliability_enabled: bool = False

    def __repr__(self) -> str:
        return f"RuntimeConfig(profile={self.profile!r}, version={CONFIG_VERSION!r})"

    @property
    def dense_path(self) -> Path:
        return Path(self.vector_store.storage_path)

    @property
    def lifecycle_path(self) -> Path:
        return lifecycle_path(self.dense_path)

    def diagnostic(self) -> dict:
        values = asdict(self)
        values["paths"] = {"dense": str(self.dense_path), "sparse": str(self.sparse_path),
                           "lifecycle": str(self.lifecycle_path), "observability": str(self.observability.path)}
        del values["sparse_path"]
        values["embedding"]["model_cache_dir"] = str(self.embedding.model_cache_dir)
        values["reranker"]["cache_dir"] = str(self.reranker.cache_dir)
        values["vector_store"]["storage_path"] = str(self.dense_path)
        values["observability"]["path"] = str(self.observability.path)
        values["api_key_configured"] = "configured" if self.api_key_configured else "missing"
        values["sources"] = dict(self.sources)
        values["config_version"] = CONFIG_VERSION
        credentials = credential_values(self.llm.api_key_env)
        return _redact_diagnostic(values, credentials) if credentials else values


def lifecycle_path(dense_path: Path) -> Path:
    return dense_path / "lifecycle.sqlite3"


def api_key(name: str = API_KEY_ENV, environ: Mapping[str, str] | None = None) -> str:
    return (os.environ if environ is None else environ).get(name, "").strip()


def credential_values(name: str) -> frozenset[str]:
    return frozenset(filter(None, (api_key(API_KEY_ENV), api_key(name))))


def _redact_diagnostic(value, credentials: frozenset[str]):
    if isinstance(value, dict):
        return {key: _redact_diagnostic(item, credentials) for key, item in value.items()}
    if isinstance(value, str) and any(secret in value for secret in credentials):
        return "[redacted]"
    return value


def _path(value) -> Path:
    if not isinstance(value, (str, Path)) or not str(value).strip() or "\0" in str(value):
        raise ValueError("invalid path")
    return Path(value).resolve()


def _text(value) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("empty text")
    return value.strip()


def _toggle(value) -> bool:
    if type(value) is bool:
        return value
    if value in ("0", "1"):
        return value == "1"
    raise ValueError("expected 0 or 1")


def _resolve(explicit, env, sources, field, variable, default, parse, default_source="project"):
    value, source = default, default_source
    if field in explicit:
        value, source = explicit[field], "explicit"
    elif variable in env:
        value, source = env[variable], variable
    try:
        result = parse(value)
    except (TypeError, ValueError, OSError, RuntimeError):
        raise ConfigurationError(f"配置 {field} 无效（{source}）。") from None
    sources[field] = source
    return result


def _observability(explicit, env, sources) -> ObservabilityConfig:
    return ObservabilityConfig(
        _resolve(explicit, env, sources, "observability_path", "RAG_OBSERVABILITY_DB", OBSERVABILITY_PATH, _path),
        _resolve(explicit, env, sources, "observability_enabled", "RAG_OBSERVABILITY_ENABLED", True, _toggle),
        _resolve(explicit, env, sources, "text_summary", "RAG_OBSERVABILITY_TEXT_SUMMARY", False, _toggle),
    )


_ACTIVE: ContextVar[RuntimeConfig | None] = ContextVar("runtime_config", default=None)


@contextmanager
def use_runtime_config(config: RuntimeConfig):
    token = _ACTIVE.set(config)
    try:
        if config.diagnostics.enabled:
            from .resource_diagnostics import log_resources
            with log_resources():
                yield
        else:
            yield
    finally:
        _ACTIVE.reset(token)


def observability_settings() -> ObservabilityConfig:
    config = _ACTIVE.get()
    return config.observability if config else _observability({}, os.environ, {})


def active_api_key() -> str:
    return api_key(_active_credential_name())


def _active_credential_name() -> str:
    config = _ACTIVE.get()
    return config.llm.api_key_env if config else os.environ.get("RAG_DEEPSEEK_API_KEY_ENV", API_KEY_ENV)


def active_credentials() -> frozenset[str]:
    return credential_values(_active_credential_name())


def load_config(profile: Profile = "project", *, environ: Mapping[str, str] | None = None,
                **overrides) -> RuntimeConfig:
    from .embedding import EmbeddingConfig, MODEL_REVISION
    from .llm import LLMConfig
    from .reranker import RerankerConfig
    from .retrieval_pipeline import RetrievalOptions
    from .vector_store import VectorStoreConfig

    if profile not in ("project", "web", "cli", "evaluation", "evaluation_dense", "test"):
        raise ConfigurationError("未知配置 profile。")
    env = ({} if profile == "test" else os.environ) if environ is None else environ
    sources = {}

    def value(field, variable, default, parse, source="project"):
        return _resolve(overrides, env, sources, field, variable, default, parse, source)

    def group(defaults, names):
        return {name: value(field, env_name, getattr(defaults, name), parse)
                for name, field, env_name, parse in names}

    dense = value("dense_path", "RAG_DENSE_PATH",
                  WEB_DENSE_PATH if profile == "web" else DENSE_PATH, _path,
                  "profile:web" if profile == "web" else "project")
    sparse = value("sparse_path", "RAG_SPARSE_PATH",
                   dense.parent / "sparse.sqlite3" if profile == "web" else SPARSE_PATH, _path,
                   "derived:dense_path" if profile == "web" else "project")
    embedding = EmbeddingConfig(**group(EmbeddingConfig(), (
        ("model_name", "embedding_model", "RAG_EMBEDDING_MODEL", _text),
        ("model_revision", "embedding_revision", "RAG_EMBEDDING_REVISION", _text),
        ("model_cache_dir", "embedding_cache_path", "RAG_EMBEDDING_CACHE_PATH", _path),
        ("device", "embedding_device", "RAG_EMBEDDING_DEVICE", _text),
        ("batch_size", "embedding_batch_size", "RAG_EMBEDDING_BATCH_SIZE", _integer),
    )))
    if embedding.model_revision != MODEL_REVISION:
        raise ConfigurationError("Embedding 配置必须使用项目固定 revision。")
    reranker = RerankerConfig(**group(RerankerConfig(), (
        ("model_name", "reranker_model", "RAG_RERANKER_MODEL", _text),
        ("revision", "reranker_revision", "RAG_RERANKER_REVISION", _text),
        ("cache_dir", "reranker_cache_path", "RAG_RERANKER_CACHE_PATH", _path),
        ("device", "reranker_device", "RAG_RERANKER_DEVICE", _text),
        ("batch_size", "reranker_batch_size", "RAG_RERANKER_BATCH_SIZE", _integer),
    )))
    llm = LLMConfig(**group(LLMConfig(), (
        ("model", "llm_model", "RAG_DEEPSEEK_MODEL", _text),
        ("base_url", "llm_base_url", "RAG_DEEPSEEK_BASE_URL", _text),
        ("timeout", "llm_timeout", "RAG_DEEPSEEK_TIMEOUT", _number),
        ("api_key_env", "api_key_env", "RAG_DEEPSEEK_API_KEY_ENV", _text),
    )))
    retrieval = RetrievalOptions(**group(RetrievalOptions(), (
        ("dense_candidate_k", "dense_candidate_k", "RAG_DENSE_CANDIDATE_K", _integer),
        ("sparse_candidate_k", "sparse_candidate_k", "RAG_SPARSE_CANDIDATE_K", _integer),
        ("final_top_k", "final_top_k", "RAG_FINAL_TOP_K", _integer),
        ("rrf_constant", "rrf_constant", "RAG_RRF_CONSTANT", _integer),
        ("dense_weight", "dense_weight", "RAG_DENSE_WEIGHT", _number),
        ("sparse_weight", "sparse_weight", "RAG_SPARSE_WEIGHT", _number),
    )))
    if retrieval.final_top_k > min(retrieval.dense_candidate_k, retrieval.sparse_candidate_k):
        raise ConfigurationError("Dense / Sparse 候选 K 均不得小于 Final Top-K。")
    context = ContextConfig(
        value("context_chars", "RAG_CONTEXT_CHARS", ContextConfig.max_chars, _integer),
        value("context_tokens", "RAG_CONTEXT_TOKENS", 2048 if profile == "evaluation" else None,
              lambda item: None if item is None else _integer(item),
              "profile:evaluation" if profile == "evaluation" else "project"),
    )
    obs = _observability(overrides, env, sources)
    diagnostics = DiagnosticsConfig(value("diagnostics_enabled", "RAG_RESOURCE_DIAGNOSTICS", False, _toggle))
    router_version = value("router_prompt_version", "RAG_ROUTER_PROMPT_VERSION",
                           RouterPromptVersion.V1, RouterPromptVersion)
    rewrite_enabled = value("query_rewrite_enabled", "RAG_QUERY_REWRITE_ENABLED", False, _toggle)
    decomposition_enabled = value("query_decomposition_enabled", "RAG_QUERY_DECOMPOSITION_ENABLED", False, _toggle)
    adaptive_enabled = value("adaptive_retrieval_enabled", "RAG_ADAPTIVE_RETRIEVAL_ENABLED", False, _toggle)
    corrective_enabled = value("corrective_rag_enabled", "RAG_CORRECTIVE_RAG_ENABLED", False, _toggle)
    high_reliability = value("high_reliability_enabled", "RAG_HIGH_RELIABILITY_ENABLED", False, _toggle)
    if set(overrides) - sources.keys():
        raise ConfigurationError("提供了未知配置参数。")
    sources["lifecycle_path"] = "derived:dense_path"
    sources["api_key_configured"] = "credential environment"
    return RuntimeConfig(profile, embedding, reranker, VectorStoreConfig(dense, default_top_k=retrieval.final_top_k),
                         sparse, retrieval, context, llm, obs, diagnostics, bool(api_key(llm.api_key_env, env)),
                         tuple(sources.items()), router_version, rewrite_enabled, decomposition_enabled,
                         adaptive_enabled, corrective_enabled, high_reliability)


def _integer(value) -> int:
    if type(value) not in (int, str):
        raise ValueError("expected integer")
    return int(value)


def _number(value) -> float:
    if type(value) not in (int, float, str):
        raise ValueError("expected number")
    return float(value)
