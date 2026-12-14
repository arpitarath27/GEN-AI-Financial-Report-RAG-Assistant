"""A thin, provider-agnostic LLM wrapper.

Pick the provider in `.env`:

    LLM_PROVIDER=gemini   # or: anthropic, openai
    LLM_MODEL=               # optional, otherwise a default per provider is used

The rest of the project only calls `LLMClient.complete(system, user)`, so
switching provider never touches the RAG code. API keys are read from the
environment and are never written into code or notebooks.
"""
from __future__ import annotations

import logging
import os
import random
import time

from .config import Settings

log = logging.getLogger(__name__)


class MissingCredentialError(RuntimeError):
    """Raised when the API key for the chosen provider is not set."""


class LLMRequestError(RuntimeError):
    """An LLM call that failed for good (non-retryable, or retries exhausted)."""

    def __init__(self, message: str, retryable: bool = False, attempts: int = 1):
        super().__init__(message)
        self.retryable = retryable
        self.attempts = attempts


_RETRYABLE_MARKERS = ("429", "rate limit", "rate_limit", "resource_exhausted", "quota", "503", "502", "500",
                      "overloaded", "unavailable", "timeout", "timed out", "temporarily", "deadline", "connection")
_FATAL_MARKERS = ("api key", "api_key", "permission", "unauthenticated", "invalid argument", "not found",
                  "is not supported", "401", "403", "404")


def is_retryable(exc: Exception) -> bool:
    """True for rate limits / temporary server problems; False for bad keys, unknown models, bad requests."""
    text = f"{type(exc).__name__} {exc}".lower()
    code = getattr(exc, "code", None) or getattr(exc, "status_code", None)
    if code in (429, 500, 502, 503, 504):
        return True
    if any(marker in text for marker in _FATAL_MARKERS) and "quota" not in text and "429" not in text:
        return False
    return any(marker in text for marker in _RETRYABLE_MARKERS)


class LLMClient:
    max_retries = 5
    base_delay = 2.0       # seconds; doubled after every failed attempt (plus jitter), capped at max_delay
    max_delay = 60.0

    def __init__(self, provider: str, model: str):
        self.provider = provider
        self.model = model

    def _call(self, system: str, user: str, max_tokens: int, temperature: float) -> str:
        raise NotImplementedError

    def complete(self, system: str, user: str, max_tokens: int = 900, temperature: float = 0.0) -> str:
        """Call the model with exponential backoff on retryable errors."""
        attempt = 0
        while True:
            attempt += 1
            try:
                return self._call(system, user, max_tokens, temperature)
            except Exception as exc:
                retryable = is_retryable(exc)
                if not retryable or attempt > self.max_retries:
                    raise LLMRequestError(f"{type(exc).__name__}: {exc}", retryable, attempt) from exc
                wait = min(self.max_delay, self.base_delay * 2 ** (attempt - 1)) + random.uniform(0, 1)
                log.warning("LLM call failed (%s); retry %d/%d in %.1fs", type(exc).__name__, attempt, self.max_retries, wait)
                time.sleep(wait)

    def __repr__(self) -> str:
        return f"{type(self).__name__}(provider={self.provider!r}, model={self.model!r})"


def _require_key(*names: str) -> str:
    for name in names:
        value = os.getenv(name, "").strip()
        if value:
            return value
    raise MissingCredentialError(
        f"No API key found. Set {' or '.join(names)} in your .env file "
        "(copy .env.example to .env) or in the environment."
    )


class AnthropicClient(LLMClient):
    def __init__(self, model: str):
        super().__init__("anthropic", model)
        import anthropic

        self._client = anthropic.Anthropic(api_key=_require_key("ANTHROPIC_API_KEY"))

    def _call(self, system, user, max_tokens, temperature):
        response = self._client.messages.create(
            model=self.model,
            max_tokens=max_tokens,
            temperature=temperature,
            system=system,
            messages=[{"role": "user", "content": user}],
        )
        return "".join(block.text for block in response.content if getattr(block, "type", "") == "text").strip()


class OpenAIClient(LLMClient):
    """Works with OpenAI and with OpenAI-compatible APIs (set OPENAI_BASE_URL, e.g. Groq)."""

    def __init__(self, model: str):
        super().__init__("openai", model)
        from openai import OpenAI

        base_url = os.getenv("OPENAI_BASE_URL", "").strip() or None
        self._client = OpenAI(api_key=_require_key("OPENAI_API_KEY"), base_url=base_url)

    def _call(self, system, user, max_tokens, temperature):
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        try:
            response = self._client.chat.completions.create(
                model=self.model, messages=messages, max_tokens=max_tokens, temperature=temperature
            )
        except Exception as exc:  # newer reasoning models reject max_tokens / temperature
            text = str(exc).lower()
            if "max_tokens" not in text and "temperature" not in text:
                raise
            response = self._client.chat.completions.create(
                model=self.model, messages=messages, max_completion_tokens=max_tokens
            )
        return (response.choices[0].message.content or "").strip()


class GeminiClient(LLMClient):
    def __init__(self, model: str):
        super().__init__("gemini", model)
        from google import genai

        from google.genai import types

        self._client = genai.Client(api_key=_require_key("GOOGLE_API_KEY", "GEMINI_API_KEY"))
        # Keep hidden "thinking" small so it cannot eat the answer's token budget (only 2.5-series models accept this).
        self._thinking = {}
        if "2.5" in model and "pro" not in model:
            self._thinking = {"thinking_config": types.ThinkingConfig(thinking_budget=0)}

    def _call(self, system, user, max_tokens, temperature):
        from google.genai import types

        response = self._client.models.generate_content(
            model=self.model,
            contents=user,
            config=types.GenerateContentConfig(
                system_instruction=system, temperature=temperature, max_output_tokens=max_tokens,
                **self._thinking,
            ),
        )
        text = (response.text or "").strip()
        if not text:  # e.g. the token budget was used up by internal reasoning, or the reply was blocked
            raise LLMRequestError("Gemini returned an empty reply (blocked or token budget exhausted).", retryable=False)
        return text


_PROVIDERS = {"anthropic": AnthropicClient, "openai": OpenAIClient, "gemini": GeminiClient}


def get_llm_client(settings: Settings) -> LLMClient:
    try:
        client = _PROVIDERS[settings.llm_provider](settings.llm_model)
    except KeyError:
        raise ValueError(f"Unknown LLM provider '{settings.llm_provider}'. Use one of {sorted(_PROVIDERS)}.")
    client.max_retries = settings.max_retries
    return client
