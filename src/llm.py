"""LLM interface and two interchangeable implementations.

``OpenAICompatibleClient`` uses native tool calling through an OpenAI-compatible
HTTP endpoint.  ``HeuristicClient`` (see :mod:`src.heuristic`) is a
deterministic offline investigator: it routes the question, tests competing
hypotheses with the same tools and submits the same structured conclusion,
without an external model.
"""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path
from typing import Any, Protocol

from dotenv import load_dotenv

from src.messages import LLMResponse, ToolCall

load_dotenv(Path(__file__).resolve().parent.parent / ".env")


class LLMError(RuntimeError):
    """Base class for LLM configuration and transport errors."""


class LLMConfigError(LLMError):
    """Raised when the provider environment is incomplete."""


class LLMClient(Protocol):
    """Minimal provider-agnostic interface used by the agent loop."""

    def complete(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        *,
        observations: list[dict[str, Any]] | None = None,
        context: dict[str, Any] | None = None,
        timeout: float | None = None,
    ) -> LLMResponse:
        ...


RETRYABLE_STATUS = {429, 502, 503}


class _Unavailable(LLMError):
    """A model is rate-limited or overloaded; another model may answer."""


def _retry_delay(header: str | None, attempt: int) -> float:
    """Delay before a retry: the provider's Retry-After if numeric, else backoff."""

    try:
        if header is not None:
            return min(10.0, max(0.5, float(header)))
    except ValueError:
        pass
    return min(8.0, 2.0 * attempt)


def _message_text(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for part in content:
            if isinstance(part, dict) and isinstance(part.get("text"), str):
                parts.append(part["text"])
        return "".join(parts)
    return str(content)


class OpenAICompatibleClient:
    """Native tool-calling client for OpenAI-compatible chat completions."""

    def __init__(
        self,
        api_key: str,
        model: str,
        base_url: str = "https://api.openai.com/v1",
        temperature: float = 0.1,
        max_tokens: int = 2500,
        timeout: float = 60.0,
        max_retries: int = 2,
        fallback_models: list[str] | None = None,
    ) -> None:
        self.api_key = api_key
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout = timeout
        self.max_retries = max_retries
        # Primary model first, then fallbacks used when a model is rate-limited.
        self.models = [model] + [m for m in (fallback_models or []) if m and m != model]
        self._active = 0
        self.switches: list[dict[str, str]] = []

    @classmethod
    def from_env(cls) -> "OpenAICompatibleClient":
        api_key = os.getenv("LLM_API_KEY") or os.getenv("OPENAI_API_KEY")
        model = os.getenv("LLM_MODEL") or os.getenv("OPENAI_MODEL")
        if not api_key:
            raise LLMConfigError("LLM_API_KEY (ou OPENAI_API_KEY) n'est pas défini")
        if not model:
            raise LLMConfigError("LLM_MODEL (ou OPENAI_MODEL) n'est pas défini")
        return cls(
            api_key=api_key,
            model=model,
            base_url=os.getenv("LLM_BASE_URL") or os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1"),
            temperature=float(os.getenv("LLM_TEMPERATURE", "0.1")),
            max_tokens=int(os.getenv("LLM_MAX_TOKENS", "2500")),
            timeout=float(os.getenv("LLM_TIMEOUT", "60")),
            fallback_models=[m.strip() for m in os.getenv("LLM_FALLBACK_MODELS", "").split(",") if m.strip()],
        )

    def _endpoint(self) -> str:
        if self.base_url.endswith("/chat/completions"):
            return self.base_url
        return f"{self.base_url}/chat/completions"

    @property
    def active_model(self) -> str:
        return self.models[self._active]

    def _post(self, model: str, messages: list[dict[str, Any]], tools: list[dict[str, Any]], deadline: float, retries: int) -> str:
        payload = {
            "model": model,
            "messages": messages,
            "tools": tools,
            "tool_choice": "auto",
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }
        request = urllib.request.Request(
            self._endpoint(),
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
                "User-Agent": "ReservingInvestigator/1.0",
            },
            method="POST",
        )
        attempt = 0
        while True:
            attempt += 1
            try:
                remaining = max(1.0, deadline - time.monotonic())
                with urllib.request.urlopen(request, timeout=remaining) as response:
                    return response.read().decode("utf-8")
            except urllib.error.HTTPError as exc:
                detail = exc.read().decode("utf-8", errors="replace")
                message = f"HTTP {exc.code} du fournisseur LLM ({model}): {detail[:400]}"
                if exc.code not in RETRYABLE_STATUS:
                    raise LLMError(message) from exc
                # Shared free pools rate-limit often: retry briefly, within the time budget.
                retry_after = _retry_delay(exc.headers.get("Retry-After") if exc.headers else None, attempt)
                if attempt <= retries and time.monotonic() + retry_after < deadline:
                    time.sleep(retry_after)
                    continue
                raise _Unavailable(message) from exc
            except urllib.error.URLError as exc:
                raise LLMError(f"Connexion au fournisseur LLM impossible: {exc.reason}") from exc

    def complete(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        *,
        observations: list[dict[str, Any]] | None = None,
        context: dict[str, Any] | None = None,
        timeout: float | None = None,
    ) -> LLMResponse:
        deadline = time.monotonic() + (timeout or self.timeout)
        chain = self.models[self._active:]
        last_error = ""
        body = None
        for offset, model in enumerate(chain):
            has_next = offset < len(chain) - 1
            try:
                body = self._post(model, messages, tools, deadline, retries=0 if has_next else self.max_retries)
            except _Unavailable as exc:
                # Rate-limited or overloaded: move to the next model of the chain
                # and keep it for the rest of the investigation.
                last_error = str(exc)
                if has_next:
                    self._active += 1
                    self.switches.append({"from": model, "to": chain[offset + 1], "reason": last_error[:160]})
                    continue
                raise LLMError(last_error) from exc
            break
        if body is None:
            raise LLMError(last_error or "Aucun modèle disponible")

        try:
            data = json.loads(body)
            message = data["choices"][0]["message"]
        except (json.JSONDecodeError, KeyError, IndexError, TypeError) as exc:
            raise LLMError(f"Réponse LLM inattendue: {body[:500]}") from exc

        calls: list[ToolCall] = []
        for index, raw_call in enumerate(message.get("tool_calls") or []):
            function = raw_call.get("function") or {}
            name = function.get("name")
            if not name:
                raise LLMError("Appel d'outil sans nom dans la réponse LLM")
            arguments = function.get("arguments", {})
            if isinstance(arguments, str):
                try:
                    arguments = json.loads(arguments) if arguments.strip() else {}
                except json.JSONDecodeError as exc:
                    raise LLMError(f"Arguments JSON invalides pour {name}: {arguments[:200]}") from exc
            if not isinstance(arguments, dict):
                raise LLMError(f"Arguments non objet pour {name}")
            calls.append(
                ToolCall(
                    id=str(raw_call.get("id") or f"call_{uuid.uuid4().hex[:12]}"),
                    name=str(name),
                    arguments=arguments,
                )
            )

        return LLMResponse(content=_message_text(message.get("content")), tool_calls=calls, raw=data)


# The deterministic offline client lives in its own module.
from src.heuristic import HeuristicClient  # noqa: E402

__all__ = [
    "HeuristicClient",
    "LLMClient",
    "LLMConfigError",
    "LLMError",
    "LLMResponse",
    "OpenAICompatibleClient",
    "ToolCall",
]
