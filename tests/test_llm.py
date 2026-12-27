import json
import os
import unittest
from unittest.mock import patch

from pydantic_ai.exceptions import ModelHTTPError
from pydantic_ai.models import ModelRequestParameters

from paimon.llm import (build_model, is_provider_available, request_once, request_settings, split_model_string,
                        takes_thinking)


class SplitModelStringTest(unittest.TestCase):
    def test_accepts_colon_and_legacy_slash(self) -> None:
        self.assertEqual(split_model_string("zai:glm-5.2"), ("zai", "glm-5.2"))
        self.assertEqual(split_model_string("zai/glm-5.2"), ("zai", "glm-5.2"))

    def test_colon_wins_when_both_separators_appear(self) -> None:
        self.assertEqual(split_model_string("gateway/openai:gpt-4o"), ("gateway/openai", "gpt-4o"))

    def test_unqualified_name_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            split_model_string("glm-5.2")


class BuildModelTest(unittest.TestCase):
    def test_zai_with_custom_endpoint(self) -> None:
        model = build_model("zai/glm-5.2", api_base="https://api.z.ai/api/coding/paas/v4", api_key="k")
        self.assertEqual(type(model).__name__, "ZaiModel")
        self.assertEqual(model.model_name, "glm-5.2")
        self.assertEqual(model.base_url, "https://api.z.ai/api/coding/paas/v4/")
        # The Z.ai profile drives reasoning_content passthrough; the migration
        # depends on these being set for GLM models.
        self.assertEqual(model.profile.get("openai_chat_thinking_field"), "reasoning_content")
        self.assertEqual(model.profile.get("openai_chat_send_back_thinking_parts"), "field")

    def test_openai_provider_takes_base_url_directly(self) -> None:
        model = build_model("openai:gpt-4o", api_base="http://localhost:8080/v1", api_key="k")
        self.assertEqual(model.base_url, "http://localhost:8080/v1/")

    def test_provider_prefix_picks_the_wire_dialect(self) -> None:
        # Same endpoint host, same model name: only the prefix decides whether
        # the request speaks OpenAI chat completions or Anthropic messages.
        openai_style = build_model("zai:glm-5.2", api_base="https://api.z.ai/api/coding/paas/v4", api_key="k")
        anthropic_style = build_model("anthropic:glm-5.2", api_base="https://api.z.ai/api/anthropic", api_key="k")
        self.assertEqual(type(openai_style).__name__, "ZaiModel")
        self.assertEqual(type(anthropic_style).__name__, "AnthropicModel")
        self.assertEqual(anthropic_style.model_name, "glm-5.2")
        self.assertEqual(anthropic_style.base_url, "https://api.z.ai/api/anthropic/")

    def test_custom_base_falls_back_to_the_providers_env_key(self) -> None:
        """AUTH-1: a custom endpoint must not mask ZAI_API_KEY and friends."""
        with patch.dict("os.environ", {"ZAI_API_KEY": "sk-from-env"}):
            model = build_model("zai:glm-5.2", api_base="http://localhost:8080/v4")
        self.assertEqual(model.client.api_key, "sk-from-env")

    def test_custom_base_prefers_the_configured_key_over_env(self) -> None:
        with patch.dict("os.environ", {"ZAI_API_KEY": "sk-from-env"}):
            model = build_model("zai:glm-5.2", api_base="http://localhost:8080/v4",
                                api_key="sk-configured")
        self.assertEqual(model.client.api_key, "sk-configured")

    def test_custom_base_without_any_key_still_builds(self) -> None:
        """Local endpoints that need no auth keep working on a placeholder.

        The environment keeps its system variables: Windows cannot build an
        SSL context without them, and importing a provider may import a
        library that builds one."""
        without_keys = {k: v for k, v in os.environ.items() if not k.endswith("_API_KEY")}
        with patch.dict("os.environ", without_keys, clear=True):
            model = build_model("zai:glm-5.2", api_base="http://localhost:8080/v4")
        self.assertEqual(model.client.api_key, "unset")

    def test_custom_base_leaves_the_key_to_a_provider_that_finds_its_own(self) -> None:
        """Google's client keeps its key where no other provider does: it must
        be asked for it, not second-guessed into a placeholder."""
        with patch.dict("os.environ", {"GOOGLE_API_KEY": "g-from-env"}):
            os.environ.pop("GEMINI_API_KEY", None)
            model = build_model("google:gemini-3-pro", api_base="http://localhost:8080")
        self.assertEqual(model.client._api_client.api_key, "g-from-env")

    def test_custom_base_takes_anthropics_bearer_token(self) -> None:
        with patch.dict("os.environ", {"ANTHROPIC_AUTH_TOKEN": "tok"}):
            os.environ.pop("ANTHROPIC_API_KEY", None)
            model = build_model("anthropic:claude-opus-5-5", api_base="http://localhost:8080")
        self.assertEqual(model.client.auth_token, "tok")
        self.assertIsNone(model.client.api_key)

    def test_custom_base_without_any_key_builds_anthropic_too(self) -> None:
        without_keys = {k: v for k, v in os.environ.items()
                        if not k.endswith(("_API_KEY", "_AUTH_TOKEN"))}
        with patch.dict("os.environ", without_keys, clear=True):
            model = build_model("anthropic:claude-opus-5-5", api_base="http://localhost:8080")
        self.assertEqual(model.client.api_key, "unset")

    def test_missing_sdk_reports_the_provider_by_name(self) -> None:
        with patch("paimon.llm.infer_provider_class", side_effect=ImportError("missing SDK")):
            with self.assertRaises(ValueError) as caught:
                build_model("bedrock:anthropic.claude-opus-4", api_key="k")
        self.assertIn("bedrock", str(caught.exception))
        self.assertIn("missing SDK", str(caught.exception))


class ThinkingTest(unittest.TestCase):
    def test_a_level_is_asked_of_a_model_that_takes_one(self) -> None:
        model = build_model("anthropic:claude-opus-4-6", api_key="k")
        self.assertTrue(takes_thinking(model))
        self.assertEqual(request_settings(model, thinking="high")["thinking"], "high")
        self.assertIs(request_settings(model, thinking="off")["thinking"], False)

    def test_no_level_asks_for_nothing(self) -> None:
        model = build_model("anthropic:claude-opus-4-6", api_key="k")
        self.assertNotIn("thinking", request_settings(model))

    def test_a_model_without_the_setting_is_asked_nothing(self) -> None:
        model = build_model("openai:gpt-4o", api_key="k")
        self.assertFalse(takes_thinking(model))
        self.assertNotIn("thinking", request_settings(model, thinking="high"))

    def test_a_model_that_fixes_its_own_level_is_asked_nothing(self) -> None:
        model = build_model("anthropic:claude-opus-4-6", api_key="k")
        model.fixed_thinking = True
        self.assertNotIn("thinking", request_settings(model, thinking="high"))

    def test_the_level_reaches_the_provider_in_its_own_terms(self) -> None:
        import warnings

        model = build_model("openai:gpt-5.6-sol", api_key="k")
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            _, parameters = model.prepare_request(
                request_settings(model, thinking="low"), ModelRequestParameters())
        self.assertEqual(parameters.thinking, "low")


class AnthropicCacheTest(unittest.IsolatedAsyncioTestCase):
    async def _body(self, cache_key: str | None) -> dict:
        import httpx2
        from anthropic import AsyncAnthropic
        from pydantic_ai.messages import ModelRequest, SystemPromptPart, UserPromptPart
        from pydantic_ai.models import override_allow_model_requests
        from pydantic_ai.models.anthropic import AnthropicModel
        from pydantic_ai.providers.anthropic import AnthropicProvider
        from pydantic_ai.tools import ToolDefinition

        sent = []

        def handle(request):
            sent.append(json.loads(request.content))
            return httpx2.Response(400, json={"error": {"message": "seen enough"}})

        client = AsyncAnthropic(api_key="k", max_retries=0, http_client=httpx2.AsyncClient(
            transport=httpx2.MockTransport(handle)))
        model = AnthropicModel("claude-opus-4-6", provider=AnthropicProvider(anthropic_client=client))
        with override_allow_model_requests(True), self.assertRaises(ModelHTTPError):
            await request_once(
                model, [ModelRequest(parts=[SystemPromptPart("system"), UserPromptPart("hi")])],
                request_settings(model, cache_key), [ToolDefinition(name="shell")])
        return sent[0]

    async def test_a_conversation_is_marked_for_the_cache(self) -> None:
        body = await self._body("session-1")
        for block in (body["tools"][-1], body["system"][-1], body["messages"][-1]["content"][-1]):
            self.assertEqual(block["cache_control"]["type"], "ephemeral")
        self.assertNotIn("cache_control", body)

    async def test_a_request_of_its_own_pays_for_no_cache_write(self) -> None:
        self.assertNotIn("cache_control", json.dumps(await self._body(None)))


class ProviderAvailabilityTest(unittest.TestCase):
    def test_shipped_dialects_are_available(self) -> None:
        self.assertTrue(is_provider_available("openai"))
        self.assertTrue(is_provider_available("anthropic"))

    def test_missing_sdk_and_unknown_providers_are_unavailable(self) -> None:
        # Extra SDKs in a developer's environment must not change this case.
        with patch("paimon.llm.infer_provider_class", side_effect=ImportError("missing SDK")):
            self.assertFalse(is_provider_available("bedrock"))
        self.assertFalse(is_provider_available("no-such-provider"))

    def test_login_only_offers_available_providers(self) -> None:
        from paimon.login import _providers

        with patch("paimon.llm.known_models", return_value=[
            "zai:model", "anthropic:one", "bedrock:model", "anthropic:two", "unqualified",
        ]), patch("paimon.login.is_provider_available", side_effect=lambda name: name != "bedrock"):
            self.assertEqual(_providers(), ["kilo", "anthropic", "antigravity", "chatgpt", "zai"])


class KiloTest(unittest.TestCase):
    def test_builds_without_any_key(self) -> None:
        with patch.dict("os.environ", {}, clear=True):
            model = build_model("kilo:cohere/north-mini-code:free")
        self.assertEqual(type(model).__name__, "OpenAIChatModel")
        self.assertEqual(model.model_name, "cohere/north-mini-code:free")
        self.assertEqual(model.base_url, "https://ai-gateway.kilo.ai/api/v1/")
        self.assertEqual(model.client.api_key, "anonymous")

    def test_a_stored_key_beats_the_environment(self) -> None:
        with patch.dict("os.environ", {"KILO_API_KEY": "from-env"}):
            self.assertEqual(build_model("kilo:kilo-auto/free").client.api_key, "from-env")
            self.assertEqual(build_model("kilo:kilo-auto/free", api_key="stored").client.api_key,
                             "stored")

    def test_listed_models_know_their_window_and_others_still_build(self) -> None:
        self.assertEqual(build_model("kilo:cohere/north-mini-code:free").context_window, 256_000)
        self.assertEqual(build_model("kilo:anthropic/claude-sonnet-5.5").model_name,
                         "anthropic/claude-sonnet-5.5")

    def test_is_available_and_lists_its_free_models(self) -> None:
        from paimon.llm import models_for

        self.assertTrue(is_provider_available("kilo"))
        models = models_for("kilo")
        self.assertEqual(models[0], "cohere/north-mini-code:free")
        self.assertTrue(all("free" in name for name in models))

