import json

import pytest

from src.config import (CONFIG_VERSION, DENSE_PATH, SPARSE_PATH, WEB_DENSE_PATH, ConfigurationError, RouterPromptVersion,
                        load_config, observability_settings, use_runtime_config)
from src.embedding import MODEL_REVISION as E5_REVISION
from src.reranker import MODEL_REVISION as RERANKER_REVISION
from src.retrieval_pipeline import RetrievalMode


def test_router_version_config_default_override_and_invalid():
    env = {"RAG_ROUTER_PROMPT_VERSION": "query-understanding-v2"}
    assert load_config("web", environ={}).router_prompt_version is RouterPromptVersion.V1
    selected = load_config("web", environ=env)
    assert selected.router_prompt_version is RouterPromptVersion.V2
    assert selected.diagnostic()["router_prompt_version"] == "query-understanding-v2"
    assert selected.diagnostic()["sources"]["router_prompt_version"] == "RAG_ROUTER_PROMPT_VERSION"
    assert load_config("web", environ=env, router_prompt_version=RouterPromptVersion.V1).router_prompt_version is RouterPromptVersion.V1
    with pytest.raises(ConfigurationError, match="router_prompt_version"):
        load_config("web", environ={"RAG_ROUTER_PROMPT_VERSION": "invalid"})


@pytest.mark.parametrize(("profile", "dense", "tokens"), [
    ("project", DENSE_PATH, None),
    ("cli", DENSE_PATH, None),
    ("web", WEB_DENSE_PATH, None),
    ("evaluation", DENSE_PATH, 2048),
    ("evaluation_dense", DENSE_PATH, None),
])
def test_profile_defaults(profile, dense, tokens):
    settings = load_config(profile, environ={})
    assert settings.dense_path == dense
    expected_sparse = dense.parent / "sparse.sqlite3" if profile == "web" else SPARSE_PATH
    assert settings.sparse_path == expected_sparse
    assert settings.lifecycle_path == dense / "lifecycle.sqlite3"
    assert settings.context.max_chars == 12000 and settings.context.max_tokens == tokens
    assert settings.retrieval.mode is RetrievalMode.DENSE
    assert (settings.retrieval.dense_candidate_k, settings.retrieval.sparse_candidate_k,
            settings.retrieval.final_top_k, settings.retrieval.rrf_constant) == (20, 20, 5, 60)
    assert settings.embedding.model_revision == E5_REVISION
    assert settings.reranker.revision == RERANKER_REVISION


def test_explicit_beats_environment_and_existing_names_are_compatible(tmp_path):
    env = {"RAG_DENSE_PATH": str(tmp_path / "ignored-dense"), "RAG_SPARSE_PATH": str(tmp_path / "sparse"),
           "RAG_FINAL_TOP_K": "invalid", "RAG_DENSE_CANDIDATE_K": "15", "RAG_SPARSE_WEIGHT": "2.5",
           "RAG_EMBEDDING_BATCH_SIZE": "7", "RAG_OBSERVABILITY_DB": str(tmp_path / "trace.sqlite"),
           "RAG_OBSERVABILITY_ENABLED": "0", "RAG_OBSERVABILITY_TEXT_SUMMARY": "1",
           "RAG_RESOURCE_DIAGNOSTICS": "1"}
    explicit = tmp_path / "explicit-dense"
    settings = load_config("web", environ=env, dense_path=explicit, final_top_k=3)
    sources = dict(settings.sources)
    assert settings.dense_path == explicit and sources["dense_path"] == "explicit"
    assert settings.lifecycle_path == explicit / "lifecycle.sqlite3"
    assert settings.sparse_path == tmp_path / "sparse" and sources["sparse_path"] == "RAG_SPARSE_PATH"
    assert settings.retrieval.final_top_k == 3 and settings.retrieval.dense_candidate_k == 15
    assert settings.retrieval.hybrid_config().sparse_weight == 2.5
    assert settings.embedding.batch_size == 7
    assert settings.observability.path == tmp_path / "trace.sqlite"
    assert not settings.observability.enabled and settings.observability.text_summary
    assert settings.diagnostics.enabled


@pytest.mark.parametrize("env", [
    {"RAG_FINAL_TOP_K": "1.5"}, {"RAG_FINAL_TOP_K": "-1"},
    {"RAG_DENSE_CANDIDATE_K": "3"}, {"RAG_SPARSE_CANDIDATE_K": "3"},
    {"RAG_RRF_CONSTANT": "0"}, {"RAG_DENSE_PATH": "  "},
    {"RAG_SPARSE_PATH": "a\0b"}, {"RAG_EMBEDDING_BATCH_SIZE": "0"},
    {"RAG_RERANKER_BATCH_SIZE": "0"}, {"RAG_DEEPSEEK_TIMEOUT": "nan"},
    {"RAG_CONTEXT_CHARS": "0"}, {"RAG_CONTEXT_TOKENS": "0"},
    {"RAG_DEEPSEEK_MODEL": ""}, {"RAG_EMBEDDING_REVISION": ""},
])
def test_invalid_config_fails_at_resolution(env):
    with pytest.raises(ValueError):
        load_config("web", environ=env)


def test_credentials_never_enter_config_or_diagnostic(monkeypatch):
    secret = "sensitive-value-only-in-env"
    monkeypatch.setenv("DEEPSEEK_API_KEY", secret)
    settings = load_config("cli")
    assert settings.api_key_configured is True
    assert settings.diagnostic()["api_key_configured"] == "configured"
    assert secret not in repr(settings)
    assert secret not in json.dumps(settings.diagnostic())
    assert load_config("cli", environ={}).diagnostic()["api_key_configured"] == "missing"


def test_diagnostics_redact_legacy_and_active_credentials_in_labels(monkeypatch):
    from src.observability import safe_label

    legacy = "legacy-secret-for-test"
    active = "custom-secret-for-test"
    monkeypatch.setenv("DEEPSEEK_API_KEY", legacy)
    monkeypatch.setenv("TEST_ALTERNATE_API_KEY", active)
    settings = load_config("cli", api_key_env="TEST_ALTERNATE_API_KEY", llm_model=f"bad-{legacy}-{active}")
    assert settings.diagnostic()["llm"]["model"] == "[redacted]"
    assert legacy not in repr(settings) and active not in repr(settings)
    with use_runtime_config(settings):
        assert safe_label(f"prefix-{legacy}") is None
        assert safe_label(f"prefix-{active}") is None


def test_test_profile_ignores_process_env_and_scope_uses_explicit_settings(tmp_path, monkeypatch):
    monkeypatch.setenv("RAG_DENSE_PATH", str(tmp_path / "global-dense"))
    monkeypatch.setenv("RAG_OBSERVABILITY_DB", str(tmp_path / "global.db"))
    monkeypatch.setenv("RAG_FINAL_TOP_K", "99")
    settings = load_config("test", dense_path=tmp_path / "test", observability_path=tmp_path / "isolated.db")
    assert settings.retrieval.final_top_k == 5
    assert settings.dense_path == tmp_path / "test"
    with use_runtime_config(settings):
        assert observability_settings().path == tmp_path / "isolated.db"
    assert observability_settings().path == tmp_path / "global.db"


def test_evaluation_config_resolves_reproducibly():
    kwargs = {"context_chars": 2048, "context_tokens": 400, "final_top_k": 3, "dense_candidate_k": 10}
    first = load_config("evaluation", environ={}, **kwargs).diagnostic()
    second = load_config("evaluation", environ={"RAG_CONTEXT_TOKENS": "99"}, **kwargs).diagnostic()
    assert first == second and first["config_version"] == CONFIG_VERSION
    assert first["context"] == {"max_chars": 2048, "max_tokens": 400}
    assert first["embedding"]["model_revision"] == E5_REVISION
