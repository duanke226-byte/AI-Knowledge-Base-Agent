import requests
import pytest

from src.llm import (
    DeepSeekProvider, LLMAuthenticationError, LLMNetworkError, LLMRateLimitError,
    LLMResponseError, LLMServerError, LLMTimeoutError, MissingAPIKeyError,
)


def test_key_missing(monkeypatch):
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    with pytest.raises(MissingAPIKeyError):
        DeepSeekProvider().generate([])


def test_request_contract(monkeypatch):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "test-secret")
    calls = {}
    class Response:
        status_code = 200
        def json(self):
            return {"model": "deepseek-flash", "choices": [{"message": {"content": "answer [S1]"},
                    "finish_reason": "stop"}], "usage": {"total_tokens": 4}}
    def post(url, **kwargs):
        calls.update(kwargs)
        assert url == "https://api.deepseek.com/chat/completions"
        return Response()
    monkeypatch.setattr(requests, "post", post)
    result = DeepSeekProvider().generate([{"role": "user", "content": "hello"}])
    assert calls["json"]["thinking"] == {"type": "disabled"}
    assert calls["json"]["model"] == "deepseek-flash"
    assert calls["allow_redirects"] is False
    assert result.content == "answer [S1]" and result.usage["total_tokens"] == 4


@pytest.mark.parametrize(("status", "error"), [(401, LLMAuthenticationError), (429, LLMRateLimitError),
                                                (500, LLMServerError), (400, LLMResponseError)])
def test_http_errors(monkeypatch, status, error):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "test-secret")
    monkeypatch.setattr(requests, "post", lambda *a, **kw: type("Response", (), {"status_code": status})())
    with pytest.raises(error) as exc:
        DeepSeekProvider().generate([])
    assert "test-secret" not in str(exc.value)


@pytest.mark.parametrize(("exception", "error"), [(requests.Timeout, LLMTimeoutError),
                                                    (requests.ConnectionError, LLMNetworkError)])
def test_network_errors(monkeypatch, exception, error):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "test-secret")
    def fail(*args, **kwargs):
        raise exception("test-secret")
    monkeypatch.setattr(requests, "post", fail)
    with pytest.raises(error) as exc:
        DeepSeekProvider().generate([])
    assert "test-secret" not in str(exc.value)


def test_empty_response(monkeypatch):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "test-secret")
    class Response:
        status_code = 200
        def json(self):
            return {"model": "deepseek-flash", "choices": [{"message": {"content": "  "}}]}
    monkeypatch.setattr(requests, "post", lambda *a, **kw: Response())
    with pytest.raises(LLMResponseError):
        DeepSeekProvider().generate([])
