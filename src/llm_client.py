"""Gemini API integration via langchain-google-genai with backoff, classification, and offline fallback."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, TypeVar

from pydantic import BaseModel

from src.config import DEFAULT_GEMINI_MODEL, get_config, get_config_value

if TYPE_CHECKING:
    from langchain_google_genai import ChatGoogleGenerativeAI

logger = logging.getLogger(__name__)
T = TypeVar("T", bound=BaseModel)

_PLACEHOLDER_KEY = "your_gemini_api_key_here"
_FALLBACK_MODELS: tuple[str, ...] = (DEFAULT_GEMINI_MODEL, "gemini-3.1-flash-lite")
ErrorCategory = Literal[
    "none",
    "unconfigured",
    "auth_error",
    "quota_exhausted",
    "rate_limit",
    "model_not_found",
    "transient_unavailable",
    "network_error",
    "invalid_response",
    "unknown_error",
]


@dataclass(frozen=True)
class LLMInvocationResult:
    """Result envelope for optional Gemini structured generation."""

    used_gemini: bool
    data: BaseModel | None = None
    fallback_reason: str | None = None
    error_category: ErrorCategory = "none"
    model_used: str | None = None


@dataclass(frozen=True)
class GeminiConnectionResult:
    """Result of a real lightweight Gemini API connectivity check."""

    connected: bool
    model: str
    error_category: ErrorCategory = "none"
    message: str = ""
    latency_ms: int = 0


def _read_gemini_key() -> str:
    """Read GEMINI_API_KEY from env or Streamlit Secrets without logging or returning it publicly."""
    raw_key = get_config_value("GEMINI_API_KEY", "").strip()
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


def _categorize_gemini_exception(exc: Exception) -> ErrorCategory:
    """Distinguish auth, hard quota, temporary RPM rate limit, model 404, 503, and network errors."""
    msg = str(exc).lower()

    if any(tok in msg for tok in ("401", "403", "api_key_invalid", "invalid api key", "api key not valid", "unauthenticated", "permissiondenied")):
        return "auth_error"

    # Hard billing / daily quota exhaustion should NOT be retried in a loop.
    if any(
        tok in msg
        for tok in (
            "exceeded your current quota",
            "check your plan and billing",
            "billing",
            "limit: 0",
            "daily limit",
            "quota exceeded",
            "free_tier_requests",
        )
    ):
        return "quota_exhausted"

    if any(tok in msg for tok in ("429", "rate limit", "too many requests", "resourceexhausted", "resource_exhausted", "retry in")):
        return "rate_limit"

    if _is_model_not_found_error(exc):
        return "model_not_found"

    if _is_transient_unavailable_error(exc):
        return "transient_unavailable"

    if any(tok in msg for tok in ("timeout", "timed out", "connect", "network", "name resolution", "getaddrinfo", "ssl")):
        return "network_error"

    return "unknown_error"


def _classify_gemini_error(exc: Exception) -> str:
    """Map SDK/API errors to clear, accurate user-facing messages that never leak secrets."""
    category = _categorize_gemini_exception(exc)
    if category == "auth_error":
        return (
            "Gemini API key appears invalid or unauthorized (401/403). Check GEMINI_API_KEY in .env or Streamlit Secrets; "
            "switched to offline mode."
        )
    if category == "quota_exhausted":
        return (
            "Gemini API billing or daily quota is exhausted. Check Google AI Studio plan/billing; "
            "switched to offline mode."
        )
    if category == "rate_limit":
        return (
            "Gemini API temporary rate limit (429) exceeded even after backoff; wait briefly and retry. "
            "Showing offline mode for now."
        )
    if category == "model_not_found":
        return (
            "Configured Gemini model is unavailable; switched gracefully to offline deterministic mode."
        )
    if category == "transient_unavailable":
        return (
            "Gemini service is temporarily experiencing high demand (503); "
            "switched gracefully to offline deterministic mode."
        )
    if category == "network_error":
        return (
            "Gemini API request timed out or encountered a network error; check connectivity and retry. "
            "Using offline mode."
        )
    return (
        f"Gemini request could not complete ({type(exc).__name__}); "
        "switched gracefully to offline deterministic mode."
    )


def create_gemini_chat_model(
    temperature: float = 0.2,
    timeout: float = 25.0,
    max_retries: int = 0,
    model_name: str | None = None,
) -> ChatGoogleGenerativeAI | None:
    """Instantiate ChatGoogleGenerativeAI when GEMINI_API_KEY is available.

    Uses max_retries=0 by default so our explicit classifier distinguishes hard quota
    from temporary 429 rate limits before deciding whether to back off.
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
    if temperature is not None and not selected_model.startswith(("gemini-2.5", "gemini-3", "gemini-4")):
        kwargs["temperature"] = temperature

    return ChatGoogleGenerativeAI(**kwargs)


def test_gemini_connection() -> GeminiConnectionResult:
    """Run a lightweight real Gemini API request to verify key, model, and quota health."""
    config = get_config()
    if not _read_gemini_key():
        return GeminiConnectionResult(
            connected=False,
            model=config.gemini_model,
            error_category="unconfigured",
            message="GEMINI_API_KEY is not configured in .env or Streamlit Secrets.",
        )

    llm = create_gemini_chat_model(temperature=0.0, timeout=15.0, max_retries=0)
    if llm is None:
        return GeminiConnectionResult(
            connected=False,
            model=config.gemini_model,
            error_category="unconfigured",
            message="Gemini client could not initialize.",
        )

    started = time.perf_counter()
    try:
        resp = llm.invoke("Reply with the single word OK.")
        elapsed_ms = int((time.perf_counter() - started) * 1000)
        if getattr(resp, "content", None):
            return GeminiConnectionResult(
                connected=True,
                model=config.gemini_model,
                error_category="none",
                message=f"Gemini AI Active ({config.gemini_model}) — verified live response in {elapsed_ms} ms.",
                latency_ms=elapsed_ms,
            )
        return GeminiConnectionResult(
            connected=False,
            model=config.gemini_model,
            error_category="invalid_response",
            message="Gemini returned an empty response payload.",
            latency_ms=elapsed_ms,
        )
    except Exception as exc:  # noqa: BLE001
        elapsed_ms = int((time.perf_counter() - started) * 1000)
        category = _categorize_gemini_exception(exc)
        return GeminiConnectionResult(
            connected=False,
            model=config.gemini_model,
            error_category=category,
            message=_classify_gemini_error(exc),
            latency_ms=elapsed_ms,
        )


def invoke_structured_gemini(
    system_prompt: str,
    user_prompt: str,
    schema: type[T],
    temperature: float = 0.2,
    max_rate_limit_retries: int = 2,
) -> LLMInvocationResult:
    """Run a structured Gemini prompt with smart rate-limit backoff and safe fallback."""
    config = get_config()
    llm = create_gemini_chat_model(temperature=temperature, max_retries=0)
    if llm is None:
        return LLMInvocationResult(
            used_gemini=False,
            error_category="unconfigured",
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
            else create_gemini_chat_model(temperature=temperature, max_retries=0, model_name=model_name)
        )
        if current_llm is None:
            continue

        # Exponential backoff ONLY for temporary rate limits; never loop on auth or exhausted quota.
        for attempt in range(max_rate_limit_retries + 1):
            try:
                structured_llm = current_llm.with_structured_output(schema)
                response = structured_llm.invoke(
                    [
                        ("system", system_prompt),
                        ("human", user_prompt),
                    ]
                )
                if isinstance(response, schema):
                    return LLMInvocationResult(
                        used_gemini=True,
                        data=response,
                        model_used=model_name,
                    )
                if isinstance(response, dict):
                    return LLMInvocationResult(
                        used_gemini=True,
                        data=schema.model_validate(response),
                        model_used=model_name,
                    )
                return LLMInvocationResult(
                    used_gemini=False,
                    error_category="invalid_response",
                    fallback_reason="Gemini returned an unexpected response shape; using offline mode.",
                )
            except Exception as exc:  # noqa: BLE001
                last_exc = exc
                category = _categorize_gemini_exception(exc)

                if category == "rate_limit" and attempt < max_rate_limit_retries:
                    backoff_sec = 1.5 * (2**attempt)
                    logger.info("Gemini temporary rate limit hit; backing off %.1fs before retry.", backoff_sec)
                    time.sleep(backoff_sec)
                    continue

                if category in ("model_not_found", "transient_unavailable") and idx + 1 < len(candidate_models):
                    break

                # If an alternate fallback model hits quota_exhausted while another model remains, try next model.
                if category == "quota_exhausted" and idx > 0 and idx + 1 < len(candidate_models):
                    break

                return LLMInvocationResult(
                    used_gemini=False,
                    error_category=category,
                    fallback_reason=_classify_gemini_error(exc),
                )

    return LLMInvocationResult(
        used_gemini=False,
        error_category=_categorize_gemini_exception(last_exc) if last_exc is not None else "unknown_error",
        fallback_reason=_classify_gemini_error(last_exc)
        if last_exc is not None
        else "Gemini request could not complete; switched gracefully to offline deterministic mode.",
    )
