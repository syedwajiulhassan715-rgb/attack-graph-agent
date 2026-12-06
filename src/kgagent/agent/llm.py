"""OpenAI-compatible chat client (OpenAI by default, Groq optional) with a deterministic disk cache.

Every call is cached on disk under a hash of (model, messages, tools, tool_choice,
temperature), so reruns are free and reproduce the same outputs.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any, Protocol

import openai
from dotenv import load_dotenv
from pydantic import BaseModel

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CACHE_DIR = ROOT / ".cache" / "llm"
DEFAULT_PROVIDER = "openai"
DEFAULT_BASE_URL = "https://api.openai.com/v1"
DEFAULT_MODEL = "gpt-5.4-mini"  # the model behind the committed results
GROQ_BASE_URL = "https://api.groq.com/openai/v1"
GROQ_DEFAULT_MODEL = "openai/gpt-oss-120b"


class Provider(BaseModel):
    base_url: str
    api_key_env: str
    default_model: str | None


# Select with KGAGENT_PROVIDER in .env; KGAGENT_MODEL / KGAGENT_BASE_URL override.
PROVIDERS: dict[str, Provider] = {
    "openai": Provider(
        base_url=DEFAULT_BASE_URL, api_key_env="OPENAI_API_KEY", default_model=DEFAULT_MODEL
    ),
    "groq": Provider(
        base_url=GROQ_BASE_URL, api_key_env="GROQ_API_KEY", default_model=GROQ_DEFAULT_MODEL
    ),
}
RETRYABLE = (openai.RateLimitError, openai.APIConnectionError, openai.InternalServerError)
# A single request that hangs longer than this is abandoned and retried (APITimeoutError
# is an APIConnectionError). The SDK default of 600 s stalled a pilot run.
REQUEST_TIMEOUT_S = 120.0

Message = dict[str, Any]


class LLMResponse(BaseModel):
    """One chat completion, normalised to plain dicts."""

    message: Message  # assistant message, ready to append to the conversation
    finish_reason: str | None
    model: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cache_hit: bool = False
    latency_s: float = 0.0
    # Set when the provider rejected the model's tool call (finish_reason "tool_error").
    error: str | None = None


# Provider-side rejections caused by what the model generated (not by our request).
# They are deterministic at temperature 0, so they are returned and cached, not retried.
MODEL_TOOL_ERRORS = (
    "tool call validation failed",
    "did not call a tool",
    "failed to parse tool call",
)
MODEL_TOOL_ERROR_CODES = ("tool_use_failed",)  # Groq's code for malformed model tool calls


def _model_tool_error(exc: openai.BadRequestError) -> str | None:
    text = str(exc)
    body = exc.body if isinstance(exc.body, dict) else {}
    inner = body.get("error", body)
    code = inner.get("code") if isinstance(inner, dict) else None
    if code in MODEL_TOOL_ERROR_CODES or any(m in text.lower() for m in MODEL_TOOL_ERRORS):
        return text
    return None


class ChatClient(Protocol):
    model: str

    def chat(
        self,
        messages: list[Message],
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | dict[str, Any] | None = None,
    ) -> LLMResponse: ...


def cache_key(payload: dict[str, Any]) -> str:
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


class DiskCache:
    """One JSON file per key, sharded by the first two hex characters."""

    def __init__(self, root: Path = DEFAULT_CACHE_DIR) -> None:
        self.root = root

    def _path(self, key: str) -> Path:
        return self.root / key[:2] / f"{key}.json"

    def get(self, key: str) -> dict[str, Any] | None:
        path = self._path(key)
        if not path.exists():
            return None
        return json.loads(path.read_text(encoding="utf-8"))

    def put(self, key: str, value: dict[str, Any]) -> None:
        path = self._path(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")
        tmp.replace(path)


def _message_to_dict(message: Any) -> Message:
    out: Message = {"role": "assistant", "content": message.content}
    if message.tool_calls:
        out["tool_calls"] = [
            {
                "id": tc.id,
                "type": "function",
                "function": {"name": tc.function.name, "arguments": tc.function.arguments},
            }
            for tc in message.tool_calls
        ]
    return out


class RetryPolicy(BaseModel):
    max_attempts: int = 8
    base_delay_s: float = 2.0
    max_delay_s: float = 90.0


class OpenAICompatClient:
    """Chat client for any OpenAI-compatible endpoint, temperature 0, disk-cached."""

    def __init__(
        self,
        model: str,
        api_key: str | None,
        base_url: str = DEFAULT_BASE_URL,
        cache: DiskCache | None = None,
        temperature: float | None = 0.0,
        retry: RetryPolicy | None = None,
        reasoning_effort: str | None = None,
    ) -> None:
        self.model = model
        self.temperature = temperature
        self.reasoning_effort = reasoning_effort
        self.cache = cache or DiskCache()
        self.retry = retry or RetryPolicy()
        self._api_key = api_key
        self._base_url = base_url
        self._client: openai.OpenAI | None = None

    def _sdk(self) -> openai.OpenAI:
        # Created lazily so a fully warm cache needs no API key.
        if self._client is None:
            if not self._api_key:
                raise RuntimeError(
                    "No API key in .env for this provider "
                    "(OPENAI_API_KEY or GROQ_API_KEY); cache miss."
                )
            self._client = openai.OpenAI(
                api_key=self._api_key,
                base_url=self._base_url,
                max_retries=0,
                timeout=REQUEST_TIMEOUT_S,
            )
        return self._client

    def chat(
        self,
        messages: list[Message],
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | dict[str, Any] | None = None,
    ) -> LLMResponse:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
        }
        # Some reasoning models only accept their default temperature; None omits it.
        if self.temperature is not None:
            payload["temperature"] = self.temperature
        if self.reasoning_effort:
            payload["reasoning_effort"] = self.reasoning_effort
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = tool_choice or "auto"
        key = cache_key(payload)
        cached = self.cache.get(key)
        if cached is not None:
            return LLMResponse.model_validate({**cached, "cache_hit": True, "latency_s": 0.0})

        start = time.perf_counter()
        try:
            completion = self._create_with_retry(payload)
        except openai.BadRequestError as exc:
            error = _model_tool_error(exc)
            if error is None:
                raise
            response = LLMResponse(
                message={"role": "assistant", "content": None},
                finish_reason="tool_error",
                model=self.model,
                latency_s=time.perf_counter() - start,
                error=error[:500],
            )
            self.cache.put(key, response.model_dump(exclude={"cache_hit", "latency_s"}))
            return response
        latency = time.perf_counter() - start
        choice = completion.choices[0]
        usage = completion.usage
        response = LLMResponse(
            message=_message_to_dict(choice.message),
            finish_reason=choice.finish_reason,
            model=completion.model,
            prompt_tokens=usage.prompt_tokens if usage else 0,
            completion_tokens=usage.completion_tokens if usage else 0,
            latency_s=latency,
        )
        self.cache.put(key, response.model_dump(exclude={"cache_hit", "latency_s"}))
        return response

    def _create_with_retry(self, payload: dict[str, Any]) -> Any:
        delay = self.retry.base_delay_s
        for attempt in range(1, self.retry.max_attempts + 1):
            try:
                return self._sdk().chat.completions.create(**payload)
            except RETRYABLE as exc:
                if attempt == self.retry.max_attempts:
                    raise
                wait = _retry_after(exc) or delay
                time.sleep(min(wait, self.retry.max_delay_s))
                delay = min(delay * 2, self.retry.max_delay_s)
        raise AssertionError("unreachable")


def _retry_after(exc: Exception) -> float | None:
    response = getattr(exc, "response", None)
    if response is None:
        return None
    value = response.headers.get("retry-after")
    try:
        return float(value) + 0.5 if value is not None else None
    except ValueError:
        return None


def default_client(model: str | None = None) -> OpenAICompatClient:
    """Client configured from the environment / .env.

    KGAGENT_PROVIDER (openai | groq, default openai) picks base URL and key variable;
    KGAGENT_MODEL, KGAGENT_BASE_URL, KGAGENT_REASONING_EFFORT override, and
    KGAGENT_TEMPERATURE=none omits temperature for models that reject it.
    """
    load_dotenv(ROOT / ".env")
    name = os.environ.get("KGAGENT_PROVIDER", DEFAULT_PROVIDER).lower()
    if name not in PROVIDERS:
        raise ValueError(f"unknown KGAGENT_PROVIDER {name!r}; choose from {sorted(PROVIDERS)}")
    provider = PROVIDERS[name]
    chosen = model or os.environ.get("KGAGENT_MODEL") or provider.default_model
    if not chosen:
        raise ValueError(f"set KGAGENT_MODEL for provider {name!r}")
    raw_temperature = os.environ.get("KGAGENT_TEMPERATURE", "0").strip().lower()
    return OpenAICompatClient(
        model=chosen,
        api_key=os.environ.get(provider.api_key_env),
        base_url=os.environ.get("KGAGENT_BASE_URL", provider.base_url),
        temperature=None if raw_temperature == "none" else float(raw_temperature),
        reasoning_effort=os.environ.get("KGAGENT_REASONING_EFFORT") or None,
    )
