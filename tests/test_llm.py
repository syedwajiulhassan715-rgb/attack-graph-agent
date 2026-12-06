"""Tests for the disk cache and cache keys in agent/llm.py (no network)."""

from types import SimpleNamespace

import pytest

from kgagent.agent.llm import DiskCache, OpenAICompatClient, cache_key


def test_cache_key_is_order_independent_for_dict_keys():
    a = {"model": "m", "messages": [{"role": "user", "content": "hi"}]}
    b = {"messages": [{"content": "hi", "role": "user"}], "model": "m"}
    assert cache_key(a) == cache_key(b)


def test_cache_key_changes_with_content():
    base = {"model": "m", "messages": [{"role": "user", "content": "hi"}]}
    assert cache_key(base) != cache_key({**base, "model": "other"})
    assert cache_key(base) != cache_key({**base, "tools": []})


def test_disk_cache_roundtrip(tmp_path):
    cache = DiskCache(tmp_path)
    assert cache.get("ab" * 32) is None
    cache.put("ab" * 32, {"x": 1})
    assert cache.get("ab" * 32) == {"x": 1}
    assert (tmp_path / "ab" / f"{'ab' * 32}.json").exists()


def fake_completion(text):
    message = SimpleNamespace(content=text, tool_calls=None)
    return SimpleNamespace(
        choices=[SimpleNamespace(message=message, finish_reason="stop")],
        model="m",
        usage=SimpleNamespace(prompt_tokens=5, completion_tokens=2),
    )


class CountingSDK:
    def __init__(self):
        self.calls = 0
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def create(self, **payload):
        self.calls += 1
        return fake_completion(f"reply {self.calls}")


def test_second_identical_call_is_a_cache_hit(tmp_path):
    client = OpenAICompatClient(model="m", api_key="k", cache=DiskCache(tmp_path))
    sdk = CountingSDK()
    client._client = sdk
    messages = [{"role": "user", "content": "hi"}]
    first = client.chat(messages)
    second = client.chat(messages)
    assert sdk.calls == 1
    assert not first.cache_hit and second.cache_hit
    assert second.message == first.message == {"role": "assistant", "content": "reply 1"}
    assert second.prompt_tokens == 5


def test_warm_cache_needs_no_api_key(tmp_path):
    warm = OpenAICompatClient(model="m", api_key="k", cache=DiskCache(tmp_path))
    warm._client = CountingSDK()
    messages = [{"role": "user", "content": "hi"}]
    warm.chat(messages)
    cold = OpenAICompatClient(model="m", api_key=None, cache=DiskCache(tmp_path))
    assert cold.chat(messages).cache_hit
    with pytest.raises(RuntimeError, match="OPENAI_API_KEY"):
        cold.chat([{"role": "user", "content": "new"}])


def _bad_request(message, body):
    import httpx
    import openai

    request = httpx.Request("POST", "https://example.invalid")
    response = httpx.Response(400, request=request)
    return openai.BadRequestError(message, response=response, body=body)


class FailingSDK:
    def __init__(self, exc):
        self.exc = exc
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def create(self, **payload):
        raise self.exc


@pytest.mark.parametrize(
    ("message", "body"),
    [
        ("Failed to parse tool call arguments as JSON", None),
        ("tool call validation failed: attempted to call tool 'commentary'", None),
        ("something new", {"error": {"code": "tool_use_failed", "message": "x"}}),
    ],
)
def test_model_tool_errors_become_cached_tool_error_responses(tmp_path, message, body):
    client = OpenAICompatClient(model="m", api_key="k", cache=DiskCache(tmp_path))
    client._client = FailingSDK(_bad_request(message, body))
    messages = [{"role": "user", "content": "hi"}]
    first = client.chat(messages)
    assert first.finish_reason == "tool_error" and first.error
    assert client.chat(messages).cache_hit  # deterministic: replayed from cache


def test_other_bad_requests_still_raise(tmp_path):
    import openai

    client = OpenAICompatClient(model="m", api_key="k", cache=DiskCache(tmp_path))
    client._client = FailingSDK(_bad_request("context length exceeded", None))
    with pytest.raises(openai.BadRequestError):
        client.chat([{"role": "user", "content": "hi"}])


def test_default_provider_is_openai_gpt_5_4_mini(monkeypatch):
    import kgagent.agent.llm as llm

    monkeypatch.setattr(llm, "load_dotenv", lambda *a, **k: None)
    for var in ("KGAGENT_PROVIDER", "KGAGENT_MODEL", "KGAGENT_BASE_URL"):
        monkeypatch.delenv(var, raising=False)
    client = llm.default_client()
    assert client.model == "gpt-5.4-mini"
    assert client._base_url == "https://api.openai.com/v1"
    monkeypatch.setenv("KGAGENT_PROVIDER", "groq")
    assert llm.default_client().model == "openai/gpt-oss-120b"
