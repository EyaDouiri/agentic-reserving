import json
import urllib.request

import pytest

from src.llm import (
    LLMConfigError,
    LLMError,
    OpenAICompatibleClient,
    _message_text,
)


class FakeResponse:
    def __init__(self, payload):
        self._body = json.dumps(payload).encode("utf-8")

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def read(self):
        return self._body


def clean_env(monkeypatch):
    for name in (
        "LLM_API_KEY",
        "OPENAI_API_KEY",
        "LLM_MODEL",
        "OPENAI_MODEL",
        "LLM_BASE_URL",
        "OPENAI_BASE_URL",
    ):
        monkeypatch.delenv(name, raising=False)


def test_from_env_requires_key_and_model(monkeypatch):
    clean_env(monkeypatch)
    with pytest.raises(LLMConfigError):
        OpenAICompatibleClient.from_env()

    monkeypatch.setenv("LLM_API_KEY", "secret")
    with pytest.raises(LLMConfigError):
        OpenAICompatibleClient.from_env()


def test_from_env_reads_llm_and_openai_variables(monkeypatch):
    clean_env(monkeypatch)
    monkeypatch.setenv("LLM_API_KEY", "secret")
    monkeypatch.setenv("LLM_MODEL", "model-a")
    monkeypatch.setenv("LLM_BASE_URL", "https://example.test/v1")
    client = OpenAICompatibleClient.from_env()
    assert client.api_key == "secret"
    assert client.model == "model-a"
    assert client._endpoint() == "https://example.test/v1/chat/completions"

    clean_env(monkeypatch)
    monkeypatch.setenv("OPENAI_API_KEY", "other")
    monkeypatch.setenv("OPENAI_MODEL", "model-b")
    client = OpenAICompatibleClient.from_env()
    assert client.model == "model-b"


def test_complete_parses_native_tool_calls(monkeypatch):
    captured = {}

    def fake_urlopen(request, timeout):
        captured["url"] = request.full_url
        captured["user_agent"] = request.get_header("User-agent")
        captured["body"] = json.loads(request.data.decode("utf-8"))
        return FakeResponse(
            {
                "choices": [
                    {
                        "message": {
                            "content": "Je vérifie les KPI.",
                            "tool_calls": [
                                {
                                    "id": "call_1",
                                    "function": {
                                        "name": "get_kpis",
                                        "arguments": '{"portfolio": {"insurer": "A", "lob": "ppauto"}}',
                                    },
                                }
                            ],
                        }
                    }
                ]
            }
        )

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    client = OpenAICompatibleClient("secret", "model-a", base_url="https://example.test/v1")
    response = client.complete([{"role": "user", "content": "go"}], [])

    assert captured["url"] == "https://example.test/v1/chat/completions"
    assert captured["user_agent"] == "ReservingInvestigator/1.0"
    assert captured["body"]["model"] == "model-a"
    assert response.content == "Je vérifie les KPI."
    assert response.tool_calls[0].name == "get_kpis"
    assert response.tool_calls[0].arguments["portfolio"]["lob"] == "ppauto"


def test_complete_rejects_invalid_tool_arguments(monkeypatch):
    def fake_urlopen(request, timeout):
        return FakeResponse(
            {
                "choices": [
                    {
                        "message": {
                            "content": "",
                            "tool_calls": [
                                {
                                    "id": "call_1",
                                    "function": {"name": "get_kpis", "arguments": "not json"},
                                }
                            ],
                        }
                    }
                ]
            }
        )

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    client = OpenAICompatibleClient("secret", "model-a")
    with pytest.raises(LLMError):
        client.complete([], [])


def test_message_text_accepts_strings_and_content_parts():
    assert _message_text("hello") == "hello"
    assert _message_text([{"type": "text", "text": "a"}, {"text": "b"}]) == "ab"
    assert _message_text(None) == ""


def test_rate_limit_is_retried_then_succeeds(monkeypatch):
    import io
    import urllib.error

    import src.llm as llm_module

    calls = []
    ok = {"choices": [{"message": {"content": "ok", "tool_calls": []}}]}

    def fake_urlopen(request, timeout):
        calls.append(timeout)
        if len(calls) == 1:
            raise urllib.error.HTTPError(request.full_url, 429, "rate", {"Retry-After": "0"}, io.BytesIO(b"busy"))
        return FakeResponse(ok)

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(llm_module.time, "sleep", lambda seconds: None)
    client = OpenAICompatibleClient(api_key="k", model="m", base_url="https://example.test/v1", timeout=30)
    response = client.complete([{"role": "user", "content": "x"}], [])
    assert response.content == "ok"
    assert len(calls) == 2


def test_non_retryable_error_fails_immediately(monkeypatch):
    import io
    import urllib.error

    calls = []

    def fake_urlopen(request, timeout):
        calls.append(1)
        raise urllib.error.HTTPError(request.full_url, 401, "auth", {}, io.BytesIO(b"bad key"))

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    client = OpenAICompatibleClient(api_key="k", model="m", base_url="https://example.test/v1")
    with pytest.raises(LLMError, match="HTTP 401"):
        client.complete([{"role": "user", "content": "x"}], [])
    assert calls == [1]


def test_rate_limited_model_falls_back_to_the_next_one(monkeypatch):
    import io
    import urllib.error

    seen = []
    ok = {"choices": [{"message": {"content": "ok", "tool_calls": []}}]}

    def fake_urlopen(request, timeout):
        model = json.loads(request.data)["model"]
        seen.append(model)
        if model == "primary":
            raise urllib.error.HTTPError(request.full_url, 429, "rate", {}, io.BytesIO(b"busy"))
        return FakeResponse(ok)

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    client = OpenAICompatibleClient(
        api_key="k", model="primary", base_url="https://example.test/v1", fallback_models=["backup"]
    )
    assert client.complete([{"role": "user", "content": "x"}], []).content == "ok"
    assert seen == ["primary", "backup"]
    assert client.active_model == "backup"
    assert client.switches[0]["to"] == "backup"
    # The fallback is kept for the rest of the investigation.
    client.complete([{"role": "user", "content": "y"}], [])
    assert seen == ["primary", "backup", "backup"]
