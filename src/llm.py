"""OpenAI-compatible DeepSeek provider with a small, stable response contract."""

import math
import re
from dataclasses import dataclass
from typing import Protocol

import requests

from .answer_quality import generation_outcome
from .config import API_KEY_ENV, api_key


class LLMError(Exception):
    """Base error for language model calls."""


class MissingAPIKeyError(LLMError):
    pass


class LLMNetworkError(LLMError):
    pass


class LLMTimeoutError(LLMError):
    pass


class LLMAuthenticationError(LLMError):
    pass


class LLMRateLimitError(LLMError):
    pass


class LLMServerError(LLMError):
    pass


class LLMResponseError(LLMError):
    pass


@dataclass(frozen=True)
class LLMConfig:
    provider: str = "deepseek"
    model: str = "deepseek-flash"
    base_url: str = "https://api.deepseek.com"
    max_output_tokens: int = 1024
    timeout: float = 60.0
    temperature: float = 0.0
    api_key_env: str = API_KEY_ENV

    def __post_init__(self):
        if not isinstance(self.api_key_env, str) or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", self.api_key_env):
            raise ValueError("DeepSeek 凭据环境变量名无效。")
        if self.provider != "deepseek" or not isinstance(self.model, str) or not self.model.strip():
            raise ValueError("无效的模型配置。")
        if self.base_url.rstrip("/") != "https://api.deepseek.com":
            raise ValueError("DeepSeek Provider 仅支持官方 HTTPS 地址。")
        if type(self.max_output_tokens) is not int or not 1 <= self.max_output_tokens <= 8192:
            raise ValueError("max_output_tokens 必须介于 1 和 8192 之间。")
        if type(self.timeout) not in (int, float) or not math.isfinite(self.timeout) or self.timeout <= 0:
            raise ValueError("timeout 必须为正数。")
        if type(self.temperature) not in (int, float) or not math.isfinite(self.temperature) or not 0 <= self.temperature <= 2:
            raise ValueError("temperature 必须在 0 到 2 之间。")


@dataclass(frozen=True)
class LLMResponse:
    content: str
    provider: str
    model: str
    usage: dict | None
    finish_reason: str | None


class LLMProvider(Protocol):
    def generate(self, messages: list[dict[str, str]]) -> LLMResponse: ...


class DeepSeekProvider:
    def __init__(self, config: LLMConfig | None = None):
        self.config = config or LLMConfig()

    def generate(self, messages: list[dict[str, str]]) -> LLMResponse:
        key = api_key(self.config.api_key_env)
        if not key:
            raise MissingAPIKeyError("未配置 DEEPSEEK_API_KEY 环境变量。")
        body = {"model": self.config.model, "messages": messages,
                "max_tokens": self.config.max_output_tokens,
                "temperature": self.config.temperature, "thinking": {"type": "disabled"}}
        try:
            response = requests.post(
                self.config.base_url.rstrip("/") + "/chat/completions",
                headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
                json=body, timeout=self.config.timeout, allow_redirects=False,
            )
        except requests.Timeout:
            raise LLMTimeoutError("DeepSeek 请求超时。") from None
        except requests.RequestException:
            raise LLMNetworkError("DeepSeek 网络请求失败。") from None
        if response.status_code in (401, 403):
            raise LLMAuthenticationError("DeepSeek 鉴权失败。")
        if response.status_code == 429:
            raise LLMRateLimitError("DeepSeek 请求受到速率限制。")
        if response.status_code >= 500:
            raise LLMServerError(f"DeepSeek 服务端错误 HTTP {response.status_code}。")
        if response.status_code != 200:
            raise LLMResponseError(f"DeepSeek 请求失败 HTTP {response.status_code}。")
        try:
            payload = response.json()
            choice = payload["choices"][0]
            content = choice["message"].get("content")
            model = payload["model"]
            usage = payload.get("usage")
            finish = choice.get("finish_reason")
            interrupted = generation_outcome(finish, invoked=True) in {"incomplete", "failed"}
            if content is None and interrupted:
                content = ""
            if (not isinstance(content, str) or not isinstance(model, str) or not model
                    or (not content.strip() and not interrupted)):
                raise ValueError("empty content or model")
            if usage is not None and not isinstance(usage, dict):
                raise ValueError("invalid usage")
            if finish is not None and not isinstance(finish, str):
                raise ValueError("invalid finish_reason")
        except (ValueError, KeyError, TypeError, IndexError, AttributeError):
            raise LLMResponseError("DeepSeek 返回无效或空响应。") from None
        return LLMResponse(content, self.config.provider, model, usage, finish)
