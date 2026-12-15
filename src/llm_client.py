"""Gemini API integration via langchain-google-genai with graceful offline fallback."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import TYPE_CHECKING, TypeVar

from pydantic import BaseModel

from src.config import DEFAULT_GEMINI_MODEL, get_config

if TYPE_CHECKING:
    from langchain_google_genai import ChatGoogleGenerativeAI

T = TypeVar("T", bound=BaseModel)

_PLACEHOLDER_KEY = "your_gemini_api_key_here"
_FALLBACK_MODELS: tuple[str, ...] = (DEFAULT_GEMINI_MODEL, "gemini-3.5-flash")


@dataclass(frozen=True)
class LLMInvocationResult:
    """Result envelope for optional Gemini structured generation."""

    used_gemini: bool
    data: BaseModel | None = None
    fallback_reason: str | None = None


def _read_gemini_key() -> str:
    """Read GEMINI_API_KEY after loading .env without logging or returning it publicly."""
    get_config()
    raw_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not raw_key or raw_key == _PLACEHOLDER_KEY:
        return ""
    return raw_key


def has_gemini_api_key() -> bool:
    """Check whether a non-empty GEMINI_API_KEY is configured without exposing it."""
    return bool(_read_gemini_key())


def get_gemini_status() -> tuple[bool, str]:
    """Return safe (is_configured, model_name) metadata without exposing credentials."""
    config = get_config()
    return config.gemini_configured, config.gemini_model


def _is_model_not_found_error(exc: Exception) -> bool:
    """Return True when the API rejected the requested model name (404 / NOT_FOUND)."""
    msg = str(exc).lower()
    return any(
        tok in msg
        for tok in ("404", "not found", "not_found", "notfound", "unsupported model", "no longer available")
    )


def _is_transient_unavailable_error(exc: Exception) -> bool:
    """Return True when Gemini returned a transient 503/500 high-demand error."""
    msg = str(exc).lower()
    return any(
        tok in msg
        for tok in ("503", "unavailable", "high demand", "overloaded", "500", "internal error")
    )


def _classify_gemini_error(exc: Exception) -> str:
    """Map SDK/API errors to safe user-facing messages that never leak secrets."""
    error_type = type(exc).__name__
    msg = str(exc).lower()

    if any(tok in msg for tok in ("429", "quota", "rate limit", "resourceexhausted", "resource_exhausted", "too many requests")):
        return (
            "Gemini API quota or rate limit exceeded; "
            "switched gracefully to offline deterministic mode."
        )
    if any(tok in msg for tok in ("401", "403", "api_key_invalid", "invalid api key", "api key not valid", "unauthenticated", "permissiondenied")):
        return (
            "Gemini API key appears invalid or unauthorized; "
            "switched gracefully to offline deterministic mode."
        )
    if _is_model_not_found_error(exc):
        return (
            "Configured Gemini model is unavailable; "
            "switched gracefully to offline deterministic mode."
        )
    if _is_transient_unavailable_error(exc):
        return (
            "Gemini service is temporarily experiencing high demand (503); "
            "switched gracefully to offline deterministic mode."
        )
    if any(tok in msg for tok in ("timeout", "timed out", "connect", "network", "name resolution")):
        return (
            "Gemini API request timed out or could not connect; "
            "switched gracefully to offline deterministic mode."
        )
    return (
        f"Gemini request could not complete ({error_type}); "
        "switched gracefully to offline deterministic mode."
    )


def create_gemini_chat_model(
    temperature: float = 0.2,
    timeout: float = 25.0,
    max_retries: int = 1,
    model_name: str | None = None,
) -> ChatGoogleGenerativeAI | None:
    """Instantiate ChatGoogleGenerativeAI when GEMINI_API_KEY is available.

    Returns None in offline mode so callers fall back cleanly without errors.
    """
    config = get_config()
    raw_key = _read_gemini_key()
    if not raw_key:
        return None

    from langchain_google_genai import ChatGoogleGenerativeAI

    selected_model = (model_name or config.gemini_model).strip() or DEFAULT_GEMINI_MODEL
    kwargs: dict[str, object] = {
        "model": selected_model,
        "google_api_key": raw_key,
        "timeout": timeout,
        "max_retries": max_retries,
    }
    # Newer Gemini 2.5/3.x/4.x models use fixed sampling defaults; passing temperature triggers a warning.
    if temperature is not None and not selected_model.startswith(("gemini-2.5", "gemini-3", "gemini-4")):
        kwargs["temperature"] = temperature

    return ChatGoogleGenerativeAI(**kwargs)


def invoke_structured_gemini(
    system_prompt: str,
    user_prompt: str,
    schema: type[T],
    temperature: float = 0.2,
) -> LLMInvocationResult:
    """Run a structured-output Gemini prompt with model fallback and offline recovery."""
    config = get_config()
    llm = create_gemini_chat_model(temperature=temperature)
    if llm is None:
        return LLMInvocationResult(
            used_gemini=False,
            fallback_reason="GEMINI_API_KEY is not configured; using offline deterministic mode.",
        )

    candidate_models: list[str] = [config.gemini_model]
    for fallback_model in _FALLBACK_MODELS:
        if fallback_model not in candidate_models:
            candidate_models.append(fallback_model)

    last_exc: Exception | None = None
    for idx, model_name in enumerate(candidate_models):
        current_llm = (
            llm
            if idx == 0
            else create_gemini_chat_model(temperature=temperature, model_name=model_name)
        )
        if current_llm is None:
            continue

        try:
            structured_llm = current_llm.with_structured_output(schema)
            response = structured_llm.invoke(
                [
                    ("system", system_prompt),
                    ("human", user_prompt),
                ]
            )
            if isinstance(response, schema):
                return LLMInvocationResult(used_gemini=True, data=response)
            if isinstance(response, dict):
                return LLMInvocationResult(used_gemini=True, data=schema.model_validate(response))
            return LLMInvocationResult(
                used_gemini=False,
                fallback_reason="Gemini returned an unexpected response shape; using offline mode.",
            )
        except Exception as exc:  # noqa: BLE001 - catch network, auth, quota, and SDK errors safely
            last_exc = exc
            # Retry with alternate supported models on 404/NOT_FOUND or transient 503 high demand.
            if (
                (_is_model_not_found_error(exc) or _is_transient_unavailable_error(exc))
                and idx + 1 < len(candidate_models)
            ):
                continue
            return LLMInvocationResult(
                used_gemini=False,
                fallback_reason=_classify_gemini_error(exc),
            )

    return LLMInvocationResult(
        used_gemini=False,
        fallback_reason=_classify_gemini_error(last_exc)
        if last_exc is not None
        else "Gemini request could not complete; switched gracefully to offline deterministic mode.",
    )
