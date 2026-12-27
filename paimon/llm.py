"""Build a pydantic-ai Model from the configured model string.

The config keeps litellm-style strings ("zai/glm-5.2") as well as pydantic-ai
style ones ("zai:glm-5.2"). The provider prefix picks the wire dialect
(OpenAI chat completions, OpenAI responses, Anthropic messages, ...) while
api_base picks the endpoint; the two are independent. The provider is
constructed explicitly so the configured api_key/api_base take precedence over
environment variables.

Only the dialects whose SDK is installed can be built — pydantic-ai imports
those lazily and raises ImportError for the rest.
"""

import importlib
import inspect
import os
import platform
import typing
from functools import cache
from importlib import metadata
from typing import Sequence

from pydantic_ai.direct import model_request
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart
from pydantic_ai.models import KnownModelName, Model, ModelRequestParameters, infer_model
from pydantic_ai.providers import infer_provider_class

from .errors import PaimonError

# The pseudo-provider served by paimon.chatgpt, which is imported on demand
# like the provider SDKs are.
CHATGPT_PROVIDER = "chatgpt"
# Likewise, served by paimon.antigravity.
ANTIGRAVITY_PROVIDER = "antigravity"
# The providers whose credential is a browser login kept in the config,
# rather than an endpoint and a key, with the name of the plan each spends.
LOGIN_PROVIDERS = {CHATGPT_PROVIDER: "ChatGPT", ANTIGRAVITY_PROVIDER: "Antigravity"}

# Kilo's gateway, OpenAI-compatible, answers its free models without a key:
# rate limited by IP, and the providers behind it may keep and train on what
# is sent. A key, stored or in KILO_API_KEY, opens the paid models too.
KILO_PROVIDER = "kilo"
KILO_API_BASE = "https://ai-gateway.kilo.ai/api/v1"
KILO_NOTICE = ("Free models need no key, but the providers behind them may keep and "
               "train on your prompts and code, and use is limited to 200 requests "
               "an hour per IP address.")
# The free models offered, best for coding first, with their context windows
# (pydantic-ai has no record of them). Kept by hand from the gateway's
# /models, where they come and go; any other name can be typed in.
# kilo-auto/free switches models behind one name and failed tool turns when
# tried, so it is last rather than first.
_KILO_MODELS = {
    "cohere/north-mini-code:free": 256_000,
    "particle-ai/particle-1:free": 1_048_576,
    "reflection/beam-free": 1_048_576,
    "nvidia/nemotron-3-ultra-550b-a55b:free": 1_000_000,
    "kilo-auto/free": 256_000,
}

# What an Antigravity plan serves, by the names its endpoint takes. The
# thinking level is part of the name. Kept by hand from pi-antigravity's
# src/models/models.ts (ANTIGRAVITY_ROUTING), see paimon.antigravity for the
# version, with the older Flash generations left off.
_ANTIGRAVITY_MODELS = [
    "gemini-3.8-flash-high", "gemini-3.8-flash-medium", "gemini-3.8-flash-low",
    "gemini-pro-agent", "gemini-3.1-pro-low",
    "claude-opus-4-6-thinking", "claude-sonnet-4-6", "gpt-oss-120b-medium",
]


class NoModelError(PaimonError):
    """No model is configured, so nothing can be asked of one."""


@cache
def user_agent() -> str:
    """The User-Agent sent with LLM requests, replacing pydantic-ai's default."""
    try:
        version = metadata.version("paimon")
    except metadata.PackageNotFoundError:
        version = "dev"
    return f"paimon/{version} (Python {platform.python_version()}; {platform.system()} {platform.machine()})"


def provider_class(provider_name: str):
    """Look up a provider class, turning a missing SDK into a readable error."""
    try:
        return infer_provider_class(provider_name)
    except ImportError as exc:
        raise ValueError(
            f"Provider {provider_name!r} needs a dependency Paimon does not ship: {exc}"
        ) from exc


def is_provider_available(provider_name: str) -> bool:
    """Whether this provider can be constructed with the installed dependencies."""
    if provider_name in LOGIN_PROVIDERS or provider_name == KILO_PROVIDER:
        return True
    try:
        infer_provider_class(provider_name)
    except (ImportError, ValueError):
        return False
    return True


def require_provider(provider_name: str) -> None:
    if not is_provider_available(provider_name):
        raise ValueError(f"provider {provider_name!r} needs a dependency Paimon does not ship")


def signed_in_plans() -> list[str]:
    """The plans there is a browser login for."""
    plans = []
    for name in LOGIN_PROVIDERS:
        try:
            if importlib.import_module(f".{name}", __package__).signed_in():
                plans.append(name)
        except Exception:  # noqa: BLE001 — an unreadable login is a plan not offered
            pass
    return plans


def split_model_string(model: str) -> tuple[str, str]:
    """Split "provider:name" (or legacy "provider/name") into its two halves."""
    if ":" in model:
        provider, _, name = model.partition(":")
    else:
        provider, _, name = model.partition("/")
    if not provider or not name:
        raise ValueError(
            f"Model {model!r} must be qualified as 'provider:model' (e.g. 'zai:glm-5.2')"
        )
    return provider, name


# The models worth offering, one line of succession per row, newest first. A
# provider shows the newest member of each row its catalog has, so a model
# whose successor has not reached that provider (or this pydantic-ai) stays
# listed. Resellers name the same models their own way and get their own rows.
# Left out on purpose: dated snapshots, superseded generations, and models
# that are not general coding models (cyber, audio, deep research).
_CURRENT = (
    ("claude-fable-5-2", "claude-fable-5-1", "claude-fable-5"),
    ("claude-opus-5-5", "claude-opus-5", "claude-opus-4-8", "claude-opus-4-6"),
    ("claude-sonnet-5-5", "claude-sonnet-5", "claude-sonnet-4-6", "claude-4-6-sonnet"),
    ("claude-haiku-5-5", "claude-haiku-4-5", "claude-4-5-haiku"),
    ("gpt-6.1-sol", "gpt-6-sol", "gpt-5.6-sol"),
    ("gpt-6-astra",),
    ("gpt-6.1-terra", "gpt-5.6-terra"),
    ("gpt-6-luna", "gpt-5.6-luna"),
    ("openai.gpt-5.6-sol",),
    ("openai.gpt-5.6-terra",),
    ("openai.gpt-5.6-luna",),
    ("openai-gpt-5-6-sol",),
    ("openai-gpt-5-6-terra",),
    ("openai-gpt-5-6-luna",),
    ("glm-5.3", "glm-5.2", "zai/GLM-5.2"),
    ("glm-5.3-flashx",),
    ("glm-5.3-flash",),
    ("glm-5-turbo",),
    ("glm-5v-turbo",),
    ("kimi-k3.1-pro", "kimi-k3", "kimi-k2.6", "moonshotai/Kimi-K2.6", "kimi-k2-5"),
    ("kimi-k2.7-code",),
    ("kimi-k2.7-code-highspeed",),
    ("deepseek-v4-pro", "deepseek-ai/DeepSeek-V4-Pro", "deepseek-v3-2"),
    ("deepseek-flash", "deepseek-v4-flash", "deepseek-ai/Deepseek-V4-Flash"),
    ("qwen-3.8-27b", "qwen3-coder-480b"),
    ("minimax-m2-1",),
    ("gemma-4-31b", "google/gemma-4-31b-it"),
    ("nvidia/NVIDIA-Nemotron-3-Super-120B-A12B",),
    ("gpt-oss-120b", "openai.gpt-oss-120b", "openai/gpt-oss-120b"),
)


def known_models() -> list[str]:
    return sorted(typing.get_args(KnownModelName.__value__))


def catalog(provider: str) -> list[str]:
    """Every model name pydantic-ai lists for one provider."""
    if provider == ANTIGRAVITY_PROVIDER:
        return list(_ANTIGRAVITY_MODELS)
    if provider == KILO_PROVIDER:
        return list(_KILO_MODELS)
    if provider == CHATGPT_PROVIDER:
        # A ChatGPT plan serves OpenAI's own models; which ones depends on the plan.
        provider = "openai"
    prefix = provider + ":"
    return [name.removeprefix(prefix) for name in known_models() if name.startswith(prefix)]


def successors(name: str) -> tuple[str, ...]:
    """The row of _CURRENT that ``name`` belongs to, newest first."""
    return next((row for row in _CURRENT if name in row), (name,))


def models_for(provider: str) -> list[str]:
    """The current models of one provider, newest generation first."""
    if provider in (ANTIGRAVITY_PROVIDER, KILO_PROVIDER):
        return catalog(provider)
    listed = catalog(provider)
    current = [next((name for name in line if name in listed), None) for line in _CURRENT]
    # A provider none of the rows know is shown whole rather than empty.
    return [name for name in current if name] or listed


def _provider_resolved_key(provider_cls) -> str:
    """The api key the provider itself resolves (its environment variables).

    Used when a custom api_base forces building the OpenAI client by hand,
    which would otherwise mask DEEPSEEK_API_KEY and friends. Providers raise
    when they find no key; fall back to a placeholder then, so endpoints that
    need no auth (local servers) keep working.
    """
    try:
        return provider_cls().client.api_key
    except Exception:
        return "unset"


def build_model(model: str, api_base: str | None = None, api_key: str | None = None) -> Model:
    provider_name, model_name = split_model_string(model)
    if provider_name == CHATGPT_PROVIDER:
        from . import chatgpt

        return chatgpt.build_model(model_name)
    if provider_name == ANTIGRAVITY_PROVIDER:
        from . import antigravity

        return antigravity.build_model(model_name)
    if provider_name == KILO_PROVIDER:
        return _build_kilo_model(model_name, api_base, api_key)
    provider_cls = provider_class(provider_name)
    parameters = inspect.signature(provider_cls.__init__).parameters

    kwargs: dict = {}
    if api_base:
        if "base_url" in parameters:
            kwargs["base_url"] = api_base
            if (not api_key and "anthropic_client" in parameters
                    and os.environ.get("ANTHROPIC_AUTH_TOKEN")
                    and not os.environ.get("ANTHROPIC_API_KEY")):
                # The provider only knows ANTHROPIC_API_KEY; the SDK's own
                # client also reads the bearer token a proxy hands out.
                from anthropic import AsyncAnthropic

                kwargs = {"anthropic_client": AsyncAnthropic(base_url=api_base)}
        elif "openai_client" in parameters:
            # OpenAI-compatible providers with a fixed base_url (zai, deepseek,
            # moonshotai, ...) only take a custom endpoint via a full client.
            from openai import AsyncOpenAI

            kwargs["openai_client"] = AsyncOpenAI(
                base_url=api_base, api_key=api_key or _provider_resolved_key(provider_cls))
        else:
            raise ValueError(f"Provider {provider_name!r} does not support a custom api_base")
    if api_key and "openai_client" not in kwargs and "api_key" in parameters:
        kwargs["api_key"] = api_key

    try:
        provider = provider_cls(**kwargs)
    except Exception:
        if list(kwargs) != ["base_url"] or "api_key" not in parameters:
            raise
        # The provider found no key of its own (each looks in its own place,
        # so it is asked rather than guessed at): a local endpoint that needs
        # no auth takes a placeholder.
        provider = provider_cls(**kwargs, api_key="unset")
    return infer_model(f"{provider_name}:{model_name}", provider_factory=lambda _: provider)


def _build_kilo_model(model_name: str, api_base: str | None, api_key: str | None) -> Model:
    """A model on Kilo's gateway, keyless unless a key is stored or in KILO_API_KEY.

    Plain chat completions: the gateway speaks OpenRouter's dialect but
    leaves out the ``provider`` field pydantic-ai's OpenRouterModel requires.
    """
    from pydantic_ai.models.openai import OpenAIChatModel
    from pydantic_ai.providers.openai import OpenAIProvider

    # The OpenAI client insists on some key; the gateway takes a request
    # with an unknown one as anonymous.
    key = api_key or os.environ.get("KILO_API_KEY") or "anonymous"
    provider = OpenAIProvider(base_url=api_base or KILO_API_BASE, api_key=key)
    window = _KILO_MODELS.get(model_name)
    return OpenAIChatModel(model_name, provider=provider,
                           profile={"context_window": window} if window else None)


def takes_thinking(model: Model) -> bool:
    """Whether a thinking level asked of this model changes what it does.

    Not when its profile offers no such setting, as with most models behind a
    gateway or a custom endpoint, and not when the model fixes its own, as
    Antigravity's do from the level in their name.
    """
    profile = model.profile
    return (not getattr(model, "fixed_thinking", False)
            and bool(profile.get("supports_thinking") or profile.get("thinking_always_enabled")))


def request_settings(model: Model, cache_key: str | None = None,
                     thinking: str | None = None) -> dict:
    """The settings every request carries.

    ``thinking`` is one of config.THINKING_LEVELS, asked of the models that
    take one; pydantic-ai puts it in each provider's own terms, and a level a
    provider lacks becomes the nearest it has.

    ``cache_key`` names the conversation the request belongs to. OpenAI
    spreads requests over machines that each keep their own prompt cache, and
    without a key to route by, a request often lands where its prefix was
    never seen and is billed in full. Anthropic caches only what a request
    marks, and charges extra to write it, so a request that belongs to no
    conversation marks nothing.
    """
    settings: dict = {"extra_headers": {"User-Agent": user_agent()}}
    if thinking and takes_thinking(model):
        settings["thinking"] = False if thinking == "off" else thinking
    if cache_key and model.system == "openai":
        settings["openai_prompt_cache_key"] = cache_key
    elif cache_key and model.system == "anthropic":
        # Marked block by block rather than with the one top-level field,
        # which endpoints that only speak Anthropic's format may not know.
        settings.update(anthropic_cache_tool_definitions=True,
                        anthropic_cache_instructions=True, anthropic_cache_messages=True)
    elif cache_key and (setting := getattr(model, "session_setting", None)):
        settings[setting] = cache_key
    return settings


async def request_once(model: Model, messages: list[ModelMessage], settings: dict,
                       tools: Sequence = ()) -> ModelResponse:
    """One request outside the turn loop, not streamed and not retried: nobody
    watches its words arrive, and the caller decides what a failure means."""
    return await model_request(
        model,
        messages,
        model_settings=settings,
        model_request_parameters=ModelRequestParameters(
            function_tools=list(tools), allow_text_output=True),
    )


async def ask_once(model: Model, messages: list[ModelMessage], *, max_tokens: int,
                   tools: Sequence = (), cache_key: str | None = None) -> str:
    """A request_once answered as plain text. A reply holding only tool calls
    comes back as the empty string."""
    response = await request_once(
        model, messages, {"max_tokens": max_tokens, **request_settings(model, cache_key)}, tools)
    return response_text(response)


def response_text(response: ModelResponse) -> str:
    return "".join(part.content for part in response.parts if isinstance(part, TextPart))
