"""12 · llm — connect to the model.

Every model call in the app goes through one place: get_llm(). It returns a
LangChain chat model backed by a LiteLLM *Router* (the litellm SDK, running
in-process — NOT a separate proxy service):

    primary   -> Vertex AI Gemini  (config.LLM_MODEL_NAME)
    fallback  -> Groq              (config.FALLBACK_MODEL_NAME), used only if
                                    the Vertex call errors after num_retries

The app always asks for one logical model ("plant-llm"); the Router decides
what actually serves it. Adding, swapping, or reordering backends is a
change here and in config.py — never in the calling code (agent.py,
guardrails.py).

Why the SDK and not a hosted proxy: with one app there's nothing a separate
gateway service buys that this doesn't — provider-agnostic calls and
automatic failover both live in the Router. It also removes an entire class
of deployment problem (a second Cloud Run service, its IAM binding, and
minting a Google ID token per request). Vertex auth is plain Application
Default Credentials, exactly as a direct Gemini call would use.
"""

import litellm
from langchain_litellm import ChatLiteLLMRouter
from langchain_core.rate_limiters import InMemoryRateLimiter
from functools import lru_cache
from litellm import Router

from plant_assistant import config

# Gemini accepts params (e.g. some tool/response-format options) that Groq's
# OpenAI-compatible endpoint rejects. Drop unsupported params on the way to
# whichever backend serves the call, rather than 400-ing on the fallback.
litellm.drop_params = True

_PRIMARY_GROUP = "plant-llm"
_FALLBACK_GROUP = "plant-llm-fallback"

# One Router for the whole process — it holds per-deployment state
# (cooldowns, retry counters). get_llm() is called per guardrail check and
# once per agent build, so a fresh Router each call would throw that away.
_router: "Router | None" = None


def _provider_params(provider, model):
    if provider == "vertex_ai":
        if not config._configured(config.PROJECT_ID):
            return None
        return {"model": f"vertex_ai/{model}", "vertex_project": config.PROJECT_ID,
                "vertex_location": config.LOCATION, "timeout": 45}
    if provider == "groq" and config._configured(config.GROQ_API_KEY):
        return {"model": f"groq/{model}", "api_key": config.GROQ_API_KEY, "timeout": 30}
    if provider == "gemini" and config._configured(config.GEMINI_API_KEY):
        return {"model": f"gemini/{model}", "api_key": config.GEMINI_API_KEY, "timeout": 45}
    return None


def _get_router() -> Router:
    global _router
    if _router is None:
        primary = _provider_params(config.LLM_PROVIDER, config.LLM_MODEL_NAME)
        if not primary:
            raise ValueError("The selected LLM provider is not configured.")
        models = [{"model_name": _PRIMARY_GROUP, "litellm_params": primary}]
        fallbacks = []
        fallback = _provider_params(config.FALLBACK_PROVIDER, config.FALLBACK_MODEL_NAME)
        if fallback and fallback["model"] != primary["model"]:
            models.append({"model_name": _FALLBACK_GROUP, "litellm_params": fallback})
            fallbacks = [{_PRIMARY_GROUP: [_FALLBACK_GROUP]}]
        _router = Router(model_list=models, num_retries=1, fallbacks=fallbacks)
    return _router


@lru_cache(maxsize=1)
def _shared_rate_limiter():
    rpm = config.LLM_REQUESTS_PER_MINUTE
    return InMemoryRateLimiter(requests_per_second=rpm / 60, check_every_n_seconds=0.1, max_bucket_size=1) if rpm > 0 else None


def get_llm():
    """The configured primary and optional fallback model, with one retry policy.

    A LangChain chat model (supports tool calling and structured output), so
    agent.py and guardrails.py use it unchanged. temperature=0 is set once
    here — the single source of truth for both backends."""
    return ChatLiteLLMRouter(router=_get_router(), model_name=_PRIMARY_GROUP, temperature=0, rate_limiter=_shared_rate_limiter())
