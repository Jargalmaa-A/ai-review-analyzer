"""
llm.py - Thin, robust wrapper around the Groq chat-completion API.

Groq exposes an OpenAI-compatible endpoint, so we use the official `openai`
SDK (from the course requirements.txt) and only change the base URL. This means
the same code would also work with OpenAI by swapping the URL and key.

Responsibilities of this module:
  * hold the generation parameters (model, temperature, max_tokens, top_p)
  * translate every API failure into a user-friendly `LLMError`
  * retry transient errors (rate limit, timeout, network, 5xx) with backoff
  * request JSON output and validate it with Pydantic (with a self-repair retry)
  * count calls and tokens so the UI can show the cost of a run
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from typing import Type, TypeVar

import openai
from openai import OpenAI
from pydantic import BaseModel, ValidationError

GROQ_BASE_URL = "https://api.groq.com/openai/v1"

# Fallback list of Groq chat models (December 2026). The app asks the API for
# the live list at start-up (see `list_chat_models`), because Groq retires
# models regularly - the Llama 3.x models used earlier in the course are gone.
#   gpt-oss-120b : best quality, reasoning model
#   gpt-oss-20b  : faster / cheaper reasoning model
#   qwen3.8-27b  : non-reasoning model, very fast
AVAILABLE_MODELS = [
    "openai/gpt-oss-120b",
    "openai/gpt-oss-20b",
    "qwen/qwen3.8-27b",
]

# Model ids that are not general chat models (speech, safety classifiers...).
_NON_CHAT_MARKERS = ("whisper", "guard", "orpheus", "tts", "allam")


def is_reasoning_model(model: str) -> bool:
    """gpt-oss models 'think' before answering; those hidden reasoning tokens
    count against max_tokens, so we control them with `reasoning_effort`."""
    return model.startswith("openai/gpt-oss")


def list_chat_models(api_key: str) -> list[str]:
    """Return the chat models this key can use right now (fallback list on error)."""
    try:
        client = OpenAI(api_key=api_key.strip(), base_url=GROQ_BASE_URL, timeout=10, max_retries=0)
        ids = sorted(m.id for m in client.models.list()
                     if not any(x in m.id.lower() for x in _NON_CHAT_MARKERS))
        # keep our recommended models first, in our order
        preferred = [m for m in AVAILABLE_MODELS if m in ids]
        return preferred + [m for m in ids if m not in preferred] or AVAILABLE_MODELS
    except Exception:  # offline, bad key, ... -> the sidebar still works
        return AVAILABLE_MODELS

T = TypeVar("T", bound=BaseModel)


class LLMError(Exception):
    """An error whose message is safe to show directly in the UI.

    `fatal=True` means retrying later will not help (e.g. wrong API key), so a
    multi-step pipeline should stop instead of continuing with the next batch.
    """

    def __init__(self, message: str, fatal: bool = False):
        super().__init__(message)
        self.fatal = fatal


class _InvalidJSON(Exception):
    """Internal: the model produced output that is not the JSON we asked for."""


@dataclass
class LLMSettings:
    """Generation parameters chosen in the sidebar."""

    api_key: str
    model: str = AVAILABLE_MODELS[0]
    temperature: float = 0.2
    max_tokens: int = 1024
    top_p: float = 1.0
    reasoning_effort: str = "low"  # only for reasoning models: low | medium | high
    timeout: float = 45.0  # seconds per request


@dataclass
class UsageTracker:
    """Accumulates call / token statistics across the whole session."""

    calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    retries: int = 0

    def add(self, usage) -> None:
        self.calls += 1
        if usage is not None:
            self.prompt_tokens += getattr(usage, "prompt_tokens", 0) or 0
            self.completion_tokens += getattr(usage, "completion_tokens", 0) or 0

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


def extract_json(text: str) -> dict:
    """Parse a JSON object from model output.

    Even in JSON mode a model occasionally wraps the object in ```json fences
    or adds a sentence before it, so we fall back to the outermost {...} block.
    """
    text = text.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if not match:
        raise _InvalidJSON("no JSON object found in the response")
    try:
        return json.loads(match.group(0))
    except json.JSONDecodeError as exc:
        raise _InvalidJSON(f"invalid JSON: {exc}") from exc


class LLMClient:
    """Small client that every pipeline step uses to talk to the model."""

    def __init__(self, settings: LLMSettings, tracker: UsageTracker | None = None):
        if not settings.api_key or not settings.api_key.strip():
            raise LLMError(
                "No Groq API key found. Add GROQ_API_KEY to the .env file or "
                "paste it in the sidebar (free key: https://console.groq.com/keys).",
                fatal=True,
            )
        self.settings = settings
        self.tracker = tracker or UsageTracker()
        # max_retries=0: we implement our own retry loop so we can show
        # friendly messages and count retries.
        self._client = OpenAI(
            api_key=settings.api_key.strip(),
            base_url=GROQ_BASE_URL,
            timeout=settings.timeout,
            max_retries=0,
        )

    # ------------------------------------------------------------------ #
    # Plain text completion
    # ------------------------------------------------------------------ #
    def chat(
        self,
        messages: list[dict],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        top_p: float | None = None,
        json_mode: bool = False,
        retries: int = 3,
    ) -> str:
        """Send a chat request and return the text of the answer.

        Per-call `temperature` / `max_tokens` override the sidebar defaults, so
        each pipeline step can use the setting that suits it (e.g. 0.0 for
        classification, 0.7 for creative replies).
        """
        s = self.settings
        params = {
            "model": s.model,
            "messages": messages,
            "temperature": s.temperature if temperature is None else temperature,
            "max_tokens": s.max_tokens if max_tokens is None else max_tokens,
            "top_p": s.top_p if top_p is None else top_p,
        }
        if json_mode:
            params["response_format"] = {"type": "json_object"}
        if is_reasoning_model(s.model):
            # Groq-specific parameter, passed through the OpenAI SDK's extra_body
            params["extra_body"] = {"reasoning_effort": s.reasoning_effort}

        last_error = ""
        for attempt in range(retries + 1):
            try:
                resp = self._client.chat.completions.create(**params)
                self.tracker.add(resp.usage)
                choice = resp.choices[0]
                content = (choice.message.content or "").strip()
                if not content:
                    if choice.finish_reason == "length":
                        # A reasoning model used the whole budget for thinking.
                        raise LLMError(
                            "The model used all max_tokens before answering. Increase "
                            "max_tokens or set reasoning effort to 'low'."
                        )
                    raise LLMError("The model returned an empty response. Try again.")
                if choice.finish_reason == "length" and json_mode:
                    # Truncated JSON cannot be parsed - tell the user what to change.
                    raise LLMError(
                        "The answer was cut off because it reached max_tokens. "
                        "Increase max_tokens or lower the batch size."
                    )
                return content

            # --- errors that retrying will not fix ---------------------------
            except openai.AuthenticationError as exc:
                raise LLMError("The Groq API key is invalid or expired.", fatal=True) from exc
            except openai.PermissionDeniedError as exc:
                raise LLMError("This API key has no access to the selected model.", fatal=True) from exc
            except openai.NotFoundError as exc:
                raise LLMError(f"Model '{s.model}' was not found on Groq.", fatal=True) from exc
            except openai.BadRequestError as exc:
                msg = _error_message(exc)
                if json_mode and "json" in msg.lower():
                    raise _InvalidJSON(msg) from exc
                raise LLMError(f"The request was rejected by the API: {msg}") from exc

            # --- transient errors: wait and retry -----------------------------
            except openai.RateLimitError as exc:
                last_error = "rate limit reached"
                wait = _retry_after_seconds(exc) or 2 ** (attempt + 1)
            except openai.APITimeoutError:
                last_error = f"request timed out after {s.timeout:.0f}s"
                wait = 2 ** attempt
            except openai.APIConnectionError:
                last_error = "could not connect to the Groq API (check your internet connection)"
                wait = 2 ** attempt
            except openai.APIStatusError as exc:
                if exc.status_code < 500:
                    raise LLMError(f"API error {exc.status_code}: {_error_message(exc)}") from exc
                last_error = f"Groq server error {exc.status_code}"
                wait = 2 ** attempt

            if attempt < retries:
                self.tracker.retries += 1
                time.sleep(min(wait, 30))

        raise LLMError(f"Gave up after {retries + 1} attempts: {last_error}. Please try again in a minute.")

    # ------------------------------------------------------------------ #
    # Structured (JSON) completion
    # ------------------------------------------------------------------ #
    def chat_json(self, messages: list[dict], schema: Type[T], **kwargs) -> T:
        """Ask for JSON and validate it against a Pydantic schema.

        If the output is malformed we send it back to the model together with
        the validation error and ask it to fix it ("self-repair" prompting).
        """
        attempt_messages = list(messages)
        for attempt in range(2):
            raw = ""
            try:
                raw = self.chat(attempt_messages, json_mode=True, **kwargs)
                return schema.model_validate(extract_json(raw))
            except (_InvalidJSON, ValidationError) as exc:
                if attempt == 1:
                    raise LLMError(
                        "The model did not return valid structured data, even after a "
                        "repair attempt. Try a lower temperature or the gpt-oss-120b model."
                    ) from exc
                self.tracker.retries += 1
                error_text = str(exc)[:500]
                if raw:
                    attempt_messages = attempt_messages + [{"role": "assistant", "content": raw}]
                attempt_messages = attempt_messages + [{
                    "role": "user",
                    "content": (
                        "Your previous answer was not valid for the required JSON format.\n"
                        f"Error: {error_text}\n"
                        "Return ONLY the corrected JSON object, nothing else."
                    ),
                }]
        raise LLMError("Unexpected error while parsing JSON.")  # pragma: no cover


def _retry_after_seconds(exc: openai.APIStatusError) -> float | None:
    """Read the `retry-after` header that Groq sends with 429 responses."""
    try:
        value = exc.response.headers.get("retry-after")
        return float(value) if value else None
    except (AttributeError, ValueError):
        return None


def _error_message(exc: openai.APIStatusError) -> str:
    """Extract the human-readable message from an API error body."""
    body = getattr(exc, "body", None)
    if isinstance(body, dict):
        err = body.get("error", body)
        if isinstance(err, dict) and err.get("message"):
            return str(err["message"])
    return str(getattr(exc, "message", exc))
