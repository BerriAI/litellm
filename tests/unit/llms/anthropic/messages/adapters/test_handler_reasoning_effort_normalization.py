"""Boundary coverage for reasoning effort normalization on the ``/v1/messages`` adapter.

``test_reasoning_effort_fields.py`` pins ``normalize_reasoning_effort_value`` itself. These tests
sit one layer out, on the kwargs the handler actually hands to ``litellm.acompletion``, so the
regression they guard is the one a caller sees: a tier the proxy advertises has to be the tier that
leaves the adapter, in the shape the target expects.
"""

import functools
import json
import logging
from collections.abc import Mapping, Sequence
from typing import Final

import httpx
import pytest
import respx

import litellm
from litellm.constants import (
    DEFAULT_REASONING_EFFORT_HIGH_THINKING_BUDGET,
    DEFAULT_REASONING_EFFORT_LOW_THINKING_BUDGET,
    DEFAULT_REASONING_EFFORT_MAX_THINKING_BUDGET,
    DEFAULT_REASONING_EFFORT_MEDIUM_THINKING_BUDGET,
)
from litellm.litellm_core_utils.reasoning_effort_utils import reasoning_effort_level
from litellm.llms.anthropic.messages.adapters.handler import (
    LiteLLMMessagesToCompletionTransformationHandler,
)
from litellm.llms.anthropic.messages.utils import maps_bare_output_effort, model_reasoning_efforts
from litellm.llms.vertex_ai.gemini.vertex_and_google_ai_studio_gemini import VertexGeminiConfig
from litellm.router import Router
from litellm.utils import reasoning_effort_with_summary_alias, supports_none_reasoning_effort, supports_reasoning

MESSAGES = [{"role": "user", "content": "hello"}]


def _reasoning_effort_sent(model: str, provider: str, reasoning_effort: object) -> object:
    completion_kwargs, _ = LiteLLMMessagesToCompletionTransformationHandler._prepare_completion_kwargs(
        max_tokens=1024,
        messages=MESSAGES,
        model=model,
        metadata=None,
        stop_sequences=None,
        stream=False,
        system=None,
        temperature=None,
        thinking=None,
        tool_choice=None,
        tools=None,
        top_k=None,
        top_p=None,
        output_format=None,
        extra_kwargs={"custom_llm_provider": provider, "reasoning_effort": reasoning_effort},
    )
    return completion_kwargs.get("reasoning_effort")


def _completion_kwargs_for_thinking(
    model: str,
    provider: str | None,
    thinking: dict[str, object],
    *,
    tools: list[dict[str, object]] | None = None,
    api_base: str | None = None,
    model_info: dict[str, str] | None = None,
) -> Mapping[str, object]:
    extra_kwargs: Final = {
        key: value
        for key, value in (("custom_llm_provider", provider), ("api_base", api_base), ("model_info", model_info))
        if value is not None
    }
    completion_kwargs, _ = LiteLLMMessagesToCompletionTransformationHandler._prepare_completion_kwargs(
        max_tokens=1024,
        messages=MESSAGES,
        model=model,
        metadata=None,
        stop_sequences=None,
        stream=False,
        system=None,
        temperature=None,
        thinking=thinking,
        tool_choice=None,
        tools=tools,
        top_k=None,
        top_p=None,
        output_format=None,
        extra_kwargs=extra_kwargs,
    )
    return completion_kwargs


def _reasoning_effort_sent_for_thinking(
    model: str,
    provider: str | None,
    thinking: dict[str, object],
    *,
    tools: list[dict[str, object]] | None = None,
    api_base: str | None = None,
    model_info: dict[str, str] | None = None,
) -> object:
    return _completion_kwargs_for_thinking(
        model, provider, thinking, tools=tools, api_base=api_base, model_info=model_info
    ).get("reasoning_effort")


SUMMARIZED_THINKING = {"type": "enabled", "budget_tokens": 4096, "summary": "auto"}
PLAIN_THINKING = {"type": "enabled", "budget_tokens": 4096}
MULTIPLY_TOOL = {
    "name": "multiply",
    "description": "Multiply two integers",
    "input_schema": {"type": "object", "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}}},
}


class TestAThinkingSummaryAskReachesGemini:
    """Gemini maps a summary ask to ``includeThoughts``, so ``gemini_include_thoughts_default`` only
    decides for a ``/v1/messages`` request that asks for nothing, the same as on chat completions."""

    @pytest.mark.parametrize(
        "model, provider",
        [("gemini/gemini-3.1-pro-preview", "gemini"), ("vertex_ai/gemini-2.5-flash", "vertex_ai")],
    )
    @pytest.mark.parametrize(
        "thinking, sends_thoughts",
        [
            (SUMMARIZED_THINKING, True),
            ({**PLAIN_THINKING, "display": "summarized"}, True),
            ({**PLAIN_THINKING, "display": "updates"}, True),
            ({**PLAIN_THINKING, "display": "omitted"}, False),
            (PLAIN_THINKING, False),
            ({"type": "disabled", "display": "summarized"}, False),
        ],
    )
    def test_the_request_ask_beats_the_gateway_default(
        self,
        local_model_cost_map: None,
        monkeypatch: pytest.MonkeyPatch,
        model: str,
        provider: str,
        thinking: dict[str, object],
        sends_thoughts: bool,
    ) -> None:
        monkeypatch.setattr(litellm, "gemini_include_thoughts_default", False)

        sent: Final = _completion_kwargs_for_thinking(model, provider, thinking)
        gemini: Final = VertexGeminiConfig()
        reasoning_effort: Final = reasoning_effort_with_summary_alias(
            sent.get("reasoning_effort"), sent, accepts_summary=gemini.accepts_reasoning_summary_in_reasoning_effort
        )
        mapped: Final = gemini.map_openai_params(
            {"reasoning_effort": reasoning_effort}, {}, model.split("/", 1)[1], True
        )

        assert mapped["thinkingConfig"]["includeThoughts"] is sends_thoughts
        assert not isinstance(sent.get("reasoning_effort"), dict)

    def test_auto_summary_leaves_the_gateway_default_in_charge(
        self, local_model_cost_map: None, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(litellm, "gemini_include_thoughts_default", False)
        monkeypatch.setenv("LITELLM_REASONING_AUTO_SUMMARY", "true")

        sent: Final = _reasoning_effort_sent_for_thinking("gemini/gemini-3.1-pro-preview", "gemini", PLAIN_THINKING)

        assert sent == "high"

    def test_a_display_ask_leaves_other_chat_targets_on_the_plain_tier(self, local_model_cost_map: None) -> None:
        sent: Final = _reasoning_effort_sent_for_thinking(
            "databricks/databricks-qwen35-122b-a10b", "databricks", {**PLAIN_THINKING, "display": "summarized"}
        )

        assert sent == "high"


class TestTheSummaryWrappingOnlyRidesTheResponsesBridge:
    """Only the Responses API takes ``reasoning_effort`` as a dict. Databricks answered the wrapped
    ``{"effort", "summary"}`` with ``field 'reasoning_effort' expects input with json type 'string'
    but got 'object'``, so a target that stays on chat completions has to get the plain tier and a
    target the bridge picks up has to keep the summary it can honor."""

    @pytest.mark.parametrize(
        "model, provider",
        [
            ("databricks/databricks-qwen35-122b-a10b", "databricks"),
            ("databricks-qwen35-122b-a10b", "databricks"),
            ("fireworks_ai/kimi-k3", "fireworks_ai"),
        ],
    )
    def test_a_chat_target_gets_the_plain_tier(self, local_model_cost_map: None, model: str, provider: str) -> None:
        assert _reasoning_effort_sent_for_thinking(model, provider, SUMMARIZED_THINKING) == "high"

    def test_auto_summary_stays_a_plain_tier_on_a_chat_target(
        self, local_model_cost_map: None, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("LITELLM_REASONING_AUTO_SUMMARY", "true")

        sent: Final = _reasoning_effort_sent_for_thinking(
            "databricks/databricks-qwen35-122b-a10b", "databricks", PLAIN_THINKING
        )

        assert sent == "high"

    def test_a_chat_pinned_deployment_gets_the_plain_tier_on_a_responses_row(
        self, local_model_cost_map: None, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A ``mode: chat`` pin sends that deployment to chat completions even though its shared row
        says ``responses``, so the adapter has to read the pin too or chat gets the Responses-only dict."""
        monkeypatch.setenv("LITELLM_REASONING_AUTO_SUMMARY", "true")
        model: Final = "bedrock_mantle/openai.gpt-5.4"

        unpinned = _reasoning_effort_sent_for_thinking(model, "bedrock_mantle", PLAIN_THINKING)
        pinned = _reasoning_effort_sent_for_thinking(
            model, "bedrock_mantle", PLAIN_THINKING, model_info={"id": "pinned-id", "mode": "chat"}
        )

        assert isinstance(unpinned, dict)
        assert pinned == "high"

    @pytest.mark.parametrize(
        "model, provider",
        [
            ("azure/responses/gpt-5-mini", "azure"),
            ("gpt-5-mini", "openai"),
            ("databricks/databricks-gpt-5-5", "databricks"),
        ],
    )
    def test_a_bridged_target_keeps_the_summary(self, local_model_cost_map: None, model: str, provider: str) -> None:
        sent: Final = _reasoning_effort_sent_for_thinking(model, provider, SUMMARIZED_THINKING)

        assert sent == {"effort": "high", "summary": "auto"}

    def test_auto_summary_still_reaches_a_bridged_target(
        self, local_model_cost_map: None, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("LITELLM_REASONING_AUTO_SUMMARY", "true")

        sent: Final = _reasoning_effort_sent_for_thinking("azure/responses/gpt-5-mini", "azure", PLAIN_THINKING)

        assert sent == {"effort": "high", "summary": "detailed"}

    @pytest.mark.parametrize(
        "model, provider, summary",
        [
            ("bedrock_mantle/openai.gpt-5.4", "bedrock_mantle", "auto"),
            ("azure/responses/gpt-5-mini", "azure", "detailed"),
        ],
    )
    def test_auto_summary_asks_each_bridged_target_for_a_level_it_accepts(
        self, local_model_cost_map: None, monkeypatch: pytest.MonkeyPatch, model: str, provider: str, summary: str
    ) -> None:
        """Mantle's OpenAI path accepts only ``auto``, so the opt-in summary must not send it ``detailed``."""
        monkeypatch.setenv("LITELLM_REASONING_AUTO_SUMMARY", "true")

        sent = _reasoning_effort_sent_for_thinking(model, provider, PLAIN_THINKING)

        assert sent == {"effort": "high", "summary": summary}

    @pytest.mark.parametrize(
        "api_base, expected",
        [
            ("https://foo.services.ai.azure.com/openai/v1", "high"),
            ("https://foo.eastus.models.ai.azure.com", {"effort": "high", "summary": "auto"}),
        ],
    )
    def test_a_foundry_deployment_is_judged_by_its_api_base(
        self, local_model_cost_map: None, api_base: str, expected: object
    ) -> None:
        """``completion()`` keeps a gpt-5.5 deployment with function tools on Foundry's chat route when
        its ``api_base`` is a Foundry OpenAI host, and bridges it to Responses when the base makes it an
        Azure OpenAI deployment. The adapter has to read the same ``api_base`` to land on the same call."""
        sent: Final = _reasoning_effort_sent_for_thinking(
            "azure_ai/gpt-5.5", "azure_ai", SUMMARIZED_THINKING, tools=[MULTIPLY_TOOL], api_base=api_base
        )

        assert sent == expected

    def test_a_provider_resolved_from_the_api_base_gets_the_plain_tier(self, local_model_cost_map: None) -> None:
        sent: Final = _reasoning_effort_sent_for_thinking(
            "kimi-k3", None, SUMMARIZED_THINKING, api_base="https://api.together.xyz/v1"
        )

        assert sent == "high"

    def test_a_chained_gateway_keeps_the_dict_for_its_own_bridge(self, local_model_cost_map: None) -> None:
        sent: Final = _reasoning_effort_sent_for_thinking("litellm_proxy/gpt-5.4", "litellm_proxy", SUMMARIZED_THINKING)

        assert sent == {"effort": "high", "summary": "auto"}


class TestTheNormalizedTierIsTheTierSent:
    """The bug in the caller's terms: a proxy advertising kimi-k3 ``max`` accepted the request and
    then put ``high`` on the wire. Every spelling of the entry has to survive the adapter, including
    the provider-prefixed model name the handler is actually called with."""

    @pytest.mark.parametrize(
        "model, provider",
        [
            ("kimi-k3", "moonshot"),
            ("kimi-k3", "fireworks_ai"),
            ("fireworks_ai/kimi-k3", "fireworks_ai"),
            ("kimi-k3-us", "fireworks_ai"),
            ("FW-Kimi-K3", "azure_ai"),
        ],
    )
    def test_a_declared_tier_reaches_the_outgoing_request(self, local_model_cost_map, model, provider):
        assert _reasoning_effort_sent(model, provider, "max") == "max"

    @pytest.mark.parametrize("effort, expected", [("xhigh", "high"), ("minimal", "low")])
    def test_a_tier_the_entry_does_not_declare_still_degrades(self, local_model_cost_map, effort, expected):
        assert _reasoning_effort_sent("kimi-k3", "fireworks_ai", effort) == expected

    def test_the_fallback_is_a_tier_the_deployment_accepts(self, local_model_cost_map):
        """gpt-5.5-pro refuses ``low``, the floor the ``minimal`` chain used to stop on, so stopping
        there would have sent a level the model map says the model rejects."""
        assert _reasoning_effort_sent("gpt-5.5-pro", "azure", "minimal") == "medium"

    @pytest.mark.parametrize(
        "model, provider, expected",
        [("kimi-k3", "fireworks_ai", "max"), ("gpt-5-mini", "azure", "high")],
    )
    def test_the_dict_form_normalizes_effort_and_keeps_its_siblings(
        self, local_model_cost_map, model, provider, expected
    ):
        sent: Final = _reasoning_effort_sent(model, provider, {"effort": "max", "summary": "detailed"})

        assert sent == {"effort": expected, "summary": "detailed"}

    @pytest.mark.parametrize(
        "model, provider, effort, expected",
        [("claude-opus-4-7", "anthropic", "max", "max"), ("gpt-5-mini", "azure", "max", "high")],
    )
    def test_an_entry_on_the_per_level_flags_is_unchanged(
        self, local_model_cost_map, model, provider, effort, expected
    ):
        assert _reasoning_effort_sent(model, provider, effort) == expected

    @pytest.mark.parametrize(
        "model, provider",
        [
            ("gpt-5.5", "azure_ai"),
            ("azure_ai/gpt-5.5", "azure_ai"),
            ("gpt-5.6", "azure"),
            ("us/gpt-5.6", "azure"),
        ],
    )
    def test_an_azure_hosted_deployment_without_the_flag_drops_to_the_tier_it_accepts(
        self, local_model_cost_map, model, provider
    ):
        """Chat Completions answers ``max`` on gpt-5.6 with a 400 naming ``none`` through ``xhigh``
        (OpenAI, 2026-10-01) and none of these Azure rows declares the level, so the adapter sends
        the tier below instead of the rejected one."""
        assert _reasoning_effort_sent(model, provider, "max") == "xhigh"

    @pytest.mark.parametrize(
        "model, provider",
        [
            ("gpt-6-astra", "azure_ai"),
            ("azure_ai/gpt-6-astra", "azure_ai"),
            ("gpt-6-astra", "azure"),
            ("us/gpt-6-astra", "azure"),
            ("eu/gpt-6-astra", "azure"),
        ],
    )
    def test_an_azure_hosted_astra_deployment_drops_to_the_tier_its_chat_route_accepts(
        self, local_model_cost_map: None, model: str, provider: str
    ) -> None:
        """A Foundry gpt-6-astra answers a Chat Completions ``max`` with a 400 naming low through
        xhigh while honoring the same level on the Responses route (2026-10-01). The row's flag is
        route-blind, so it keeps max off and the adapter, which cannot know which route the call
        takes, sends the tier below instead of the level chat rejects."""
        assert _reasoning_effort_sent(model, provider, "max") == "xhigh"

    def test_the_openai_hosted_twin_still_sends_max(self, local_model_cost_map):
        assert _reasoning_effort_sent("gpt-6-astra", "openai", "max") == "max"


_CHAT_COMPLETION: Final = {
    "id": "chatcmpl-1",
    "object": "chat.completion",
    "created": 1,
    "model": "my-kimi",
    "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
    "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
}
_RESPONSE: Final = {
    "id": "resp_1",
    "object": "response",
    "created_at": 1,
    "status": "completed",
    "model": "gpt-5.5-pro",
    "output": [
        {
            "type": "message",
            "id": "msg_1",
            "status": "completed",
            "role": "assistant",
            "content": [{"type": "output_text", "text": "ok", "annotations": ()}],
        }
    ],
    "usage": {"input_tokens": 1, "output_tokens": 1, "total_tokens": 2},
}
_KIMI_LEVELS: Final = {"reasoning_effort_levels": ["low", "high", "max", "none"]}
_SELF_HOSTED: Final = {
    "model": "hosted_vllm/my-kimi",
    "api_base": "https://vllm.example.test/v1",
    "api_key": "fake-key",
}
_VLLM_CHAT_URL: Final = r"https://vllm\.example\.test/v1/chat/completions"
_MALFORMED_BUDGET_TARGETS: Final = [
    pytest.param(_SELF_HOSTED, _KIMI_LEVELS, _VLLM_CHAT_URL, _CHAT_COMPLETION, id="declaring-hosted_vllm"),
    pytest.param(_SELF_HOSTED, {}, _VLLM_CHAT_URL, _CHAT_COMPLETION, id="hosted_vllm"),
    pytest.param(
        {"model": "fireworks_ai/accounts/fireworks/models/kimi-k3", "api_key": "fake-key"},
        {},
        r"https://api\.fireworks\.ai/inference/v1/chat/completions",
        _CHAT_COMPLETION,
        id="fireworks_ai",
    ),
    pytest.param(
        {"model": "openai/gpt-5.5-pro", "api_key": "fake-key"},
        {},
        r"https://api\.openai\.com/v1/responses",
        _RESPONSE,
        id="openai-responses-bridge",
    ),
]


async def _body_sent_upstream(
    respx_mock: respx.MockRouter,
    litellm_params: Mapping[str, object],
    model_info: Mapping[str, object],
    upstream_url: str,
    upstream_body: Mapping[str, object],
    messages: Sequence[Mapping[str, object]] = MESSAGES,
    **messages_params: object,
) -> Mapping[str, object]:
    route: Final = respx_mock.post(url__regex=upstream_url).mock(return_value=httpx.Response(200, json=upstream_body))
    router: Final = Router(
        model_list=[{"model_name": "group", "litellm_params": {**litellm_params}, "model_info": {**model_info}}]
    )
    await router.aanthropic_messages(model="group", messages=messages, max_tokens=4096, **messages_params)
    return json.loads(route.calls.last.request.read())


class TestADeclaredDeploymentRoundsTheMessagesTierOntoItsLevels:
    @pytest.fixture(autouse=True)
    def _httpx_transport(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "messages_params, expected",
        [
            ({"thinking": {"type": "enabled", "budget_tokens": 2048}}, "high"),
            ({"thinking": {"type": "adaptive"}, "output_config": {"effort": "xhigh"}}, "max"),
        ],
    )
    async def test_a_self_hosted_deployment_receives_its_declared_level(
        self, respx_mock: respx.MockRouter, messages_params: Mapping[str, object], expected: str
    ) -> None:
        sent: Final = await _body_sent_upstream(
            respx_mock,
            {"model": "hosted_vllm/my-kimi", "api_base": "https://vllm.example.test/v1", "api_key": "fake-key"},
            _KIMI_LEVELS,
            r"https://vllm\.example\.test/v1/chat/completions",
            _CHAT_COMPLETION,
            **messages_params,
        )

        assert sent["reasoning_effort"] == expected

    @pytest.mark.asyncio
    @pytest.mark.parametrize("model_info", [_KIMI_LEVELS, {}])
    async def test_a_claude_named_self_hosted_deployment_maps_a_budget_like_any_other_model_name(
        self, respx_mock: respx.MockRouter, model_info: Mapping[str, object]
    ) -> None:
        thinking: Final = {"type": "enabled", "budget_tokens": 9000}

        claude_named: Final = await _body_sent_upstream(
            respx_mock,
            {**_SELF_HOSTED, "model": "hosted_vllm/claude-opus-5-5"},
            model_info,
            _VLLM_CHAT_URL,
            _CHAT_COMPLETION,
            thinking=thinking,
        )
        kimi_named: Final = await _body_sent_upstream(
            respx_mock, _SELF_HOSTED, model_info, _VLLM_CHAT_URL, _CHAT_COMPLETION, thinking=thinking
        )

        assert claude_named["reasoning_effort"] == kimi_named["reasoning_effort"]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("budget", ["2048", True])
    @pytest.mark.parametrize("litellm_params, model_info, upstream_url, upstream_body", _MALFORMED_BUDGET_TARGETS)
    async def test_a_non_numeric_budget_is_rejected_with_a_400(
        self,
        local_model_cost_map: None,
        respx_mock: respx.MockRouter,
        litellm_params: Mapping[str, object],
        model_info: Mapping[str, object],
        upstream_url: str,
        upstream_body: Mapping[str, object],
        budget: object,
    ) -> None:
        with pytest.raises(litellm.BadRequestError, match=r"thinking\.budget_tokens must be a number") as rejected:
            await _body_sent_upstream(
                respx_mock,
                litellm_params,
                model_info,
                upstream_url,
                upstream_body,
                thinking={"type": "enabled", "budget_tokens": budget},
            )

        assert rejected.value.status_code == 400

    @pytest.mark.asyncio
    @pytest.mark.parametrize("budget", ["2048", True])
    @pytest.mark.parametrize("litellm_params, model_info, upstream_url, upstream_body", _MALFORMED_BUDGET_TARGETS)
    async def test_drop_params_drops_a_non_numeric_budget_with_one_warning(
        self,
        local_model_cost_map: None,
        respx_mock: respx.MockRouter,
        caplog: pytest.LogCaptureFixture,
        litellm_params: Mapping[str, object],
        model_info: Mapping[str, object],
        upstream_url: str,
        upstream_body: Mapping[str, object],
        budget: object,
    ) -> None:
        with caplog.at_level(logging.WARNING, logger="LiteLLM"):
            sent: Final = await _body_sent_upstream(
                respx_mock,
                {**litellm_params, "drop_params": True},
                model_info,
                upstream_url,
                upstream_body,
                thinking={"type": "enabled", "budget_tokens": budget},
            )

        assert not {"reasoning_effort", "reasoning", "thinking"} & sent.keys()
        dropped: Final = [record.getMessage() for record in caplog.records if "Dropping" in record.getMessage()]
        assert len(dropped) == 1
        assert f"thinking.budget_tokens={budget!r}" in dropped[0]
        assert "(drop_params=True)" in dropped[0]
        assert str(litellm_params["model"]).split("/", 1)[1] in dropped[0]

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "model, api_base, upstream_url, upstream_body, effort_path",
        [
            ("openai/gpt-5.5-pro", None, r"https://api\.openai\.com/v1/responses", _RESPONSE, ("reasoning", "effort")),
            (
                "hosted_vllm/my-kimi",
                "https://vllm.example.test/v1",
                r"https://vllm\.example\.test/v1/chat/completions",
                _CHAT_COMPLETION,
                ("reasoning_effort",),
            ),
        ],
    )
    async def test_the_deployment_declaration_beats_the_flag_based_chain(
        self,
        local_model_cost_map: None,
        respx_mock: respx.MockRouter,
        model: str,
        api_base: str | None,
        upstream_url: str,
        upstream_body: Mapping[str, object],
        effort_path: tuple[str, ...],
    ) -> None:
        """The map says gpt-5.5-pro refuses minimal and knows nothing of my-kimi, so the chain alone
        would send medium and low."""
        route: Final = respx_mock.post(url__regex=upstream_url).mock(
            return_value=httpx.Response(200, json=upstream_body)
        )

        await litellm.anthropic.messages.acreate(
            model=model,
            api_base=api_base,
            api_key="fake-key",
            messages=MESSAGES,
            max_tokens=4096,
            thinking={"type": "adaptive"},
            output_config={"effort": "minimal"},
            model_info={"reasoning_effort_levels": ["minimal", "medium", "high"]},
        )

        sent: Final = json.loads(route.calls.last.request.read())
        assert functools.reduce(lambda body, key: body[key], effort_path, sent) == "minimal"


TOOL_RESULT_TURN: Final = [
    {"role": "user", "content": "multiply 6 by 7"},
    {
        "role": "assistant",
        "content": [{"type": "tool_use", "id": "toolu_1", "name": "multiply", "input": {"a": 6, "b": 7}}],
    },
    {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "toolu_1", "content": "42"}]},
]
OPENAI_CHAT_TARGETS: Final = ["openai/gpt-5.1", "openai/gpt-5-mini"]
REASONING_OTHER_PROVIDER_CHAT_TARGETS: Final = [
    ("databricks/databricks-qwen35-122b-a10b", "databricks"),
    ("fireworks_ai/kimi-k3", "fireworks_ai"),
    ("gemini/gemini-3.1-pro-preview", "gemini"),
]
OTHER_PROVIDER_CHAT_TARGETS: Final = [
    *REASONING_OTHER_PROVIDER_CHAT_TARGETS,
    ("hosted_vllm/unmapped-model", "hosted_vllm"),
]


def _chat_completion_kwargs(
    model: str,
    provider: str,
    *,
    thinking: dict[str, object] | None,
    messages: list[dict[str, object]],
    output_config: dict[str, str] | None = None,
    reasoning_effort: str | None = None,
    drop_params: bool | None = None,
) -> Mapping[str, object]:
    extra_kwargs: Final = {
        key: value
        for key, value in (
            ("custom_llm_provider", provider),
            ("output_config", output_config),
            ("reasoning_effort", reasoning_effort),
            ("drop_params", drop_params),
        )
        if value is not None
    }
    completion_kwargs, _ = LiteLLMMessagesToCompletionTransformationHandler._prepare_completion_kwargs(
        max_tokens=1024,
        messages=messages,
        model=model,
        thinking=thinking,
        tools=[MULTIPLY_TOOL],
        extra_kwargs=extra_kwargs,
    )
    return completion_kwargs


def _lowest_accepted_level(model: str, *, drop_params: bool, between_tools: bool) -> str | None:
    levels: Final = model_reasoning_efforts(model, "openai")
    if levels is not None:
        return levels[0] if levels else None
    if between_tools:
        return None
    drops_unconfirmed_off: Final = (
        drop_params and supports_reasoning(model, "openai") and not supports_none_reasoning_effort(model, "openai")
    )
    return None if drops_unconfirmed_off else "none"


class TestAnOpenAIChatRouteRequestGetsTheResponsesBridgeThinkingControls:
    @pytest.mark.parametrize("model", OPENAI_CHAT_TARGETS)
    @pytest.mark.parametrize("output_config, tier", [(None, "high"), ({"effort": "low"}, "low")])
    def test_between_tools_reasons_after_a_tool_result_at_the_declared_tier_or_high(
        self, local_model_cost_map: None, model: str, output_config: dict[str, str] | None, tier: str
    ) -> None:
        sent: Final = _chat_completion_kwargs(
            model, "openai", thinking={"type": "between_tools"}, messages=TOOL_RESULT_TURN, output_config=output_config
        )

        assert sent["reasoning_effort"] == tier

    @pytest.mark.parametrize("model", [*OPENAI_CHAT_TARGETS, "openai/gpt-6.1-sol", "openai/gpt-4.1", "openai/o3"])
    @pytest.mark.parametrize(
        "thinking",
        [{"type": "disabled"}, {"type": "between_tools", "summary": "concise"}],
        ids=["disabled", "between_tools-first-turn"],
    )
    @pytest.mark.parametrize("drop_params", [False, True], ids=["no-drop_params", "drop_params"])
    def test_reasoning_off_is_the_lowest_level_the_model_accepts(
        self, local_model_cost_map: None, model: str, thinking: dict[str, object], drop_params: bool
    ) -> None:
        sent: Final = _chat_completion_kwargs(
            model,
            "openai",
            thinking=thinking,
            messages=MESSAGES,
            output_config={"effort": "high"},
            drop_params=drop_params,
        )

        assert sent.get("reasoning_effort") == _lowest_accepted_level(
            model, drop_params=drop_params, between_tools=thinking["type"] == "between_tools"
        )

    @pytest.mark.parametrize("model", [*OPENAI_CHAT_TARGETS, "openai/gpt-4.1", "openai/o3"])
    def test_a_bare_output_effort_is_the_tier_when_the_model_reasons_unasked(
        self, local_model_cost_map: None, model: str
    ) -> None:
        sent: Final = _chat_completion_kwargs(
            model, "openai", thinking=None, messages=MESSAGES, output_config={"effort": "high"}
        )

        assert sent.get("reasoning_effort") == (
            "high" if maps_bare_output_effort(model, "openai", deployment_model_info=None) else None
        )

    def test_an_explicit_reasoning_effort_beats_a_bare_output_effort(self, local_model_cost_map: None) -> None:
        sent: Final = _chat_completion_kwargs(
            "openai/gpt-5-mini",
            "openai",
            thinking=None,
            messages=MESSAGES,
            output_config={"effort": "high"},
            reasoning_effort="low",
        )

        assert sent["reasoning_effort"] == "low"

    def test_a_bare_output_effort_stays_off_a_model_whose_chat_config_takes_no_reasoning_effort(
        self, local_model_cost_map: None
    ) -> None:
        assert "reasoning_effort" not in (
            litellm.get_supported_openai_params(model="gpt-5-chat-latest", custom_llm_provider="openai") or ()
        )

        sent: Final = _chat_completion_kwargs(
            "openai/gpt-5-chat-latest", "openai", thinking=None, messages=MESSAGES, output_config={"effort": "medium"}
        )

        assert "reasoning_effort" not in sent

    @pytest.mark.parametrize("drop_params", [True, False], ids=["drop_params", "no-drop_params"])
    @pytest.mark.parametrize(
        "thinking, reasoning_effort",
        [(None, None), ({"type": "adaptive"}, None), ({"type": "adaptive"}, "low")],
        ids=["bare-effort", "adaptive", "adaptive-over-a-pinned-effort"],
    )
    def test_an_effort_no_reasoning_api_defines_is_dropped_only_under_drop_params(
        self,
        local_model_cost_map: None,
        drop_params: bool,
        thinking: dict[str, object] | None,
        reasoning_effort: str | None,
    ) -> None:
        sent: Final = _chat_completion_kwargs(
            "openai/gpt-5-mini",
            "openai",
            thinking=thinking,
            messages=MESSAGES,
            output_config={"effort": "turbo"},
            reasoning_effort=reasoning_effort,
            drop_params=drop_params,
        )

        assert sent.get("reasoning_effort") == (None if drop_params else "turbo")

    @pytest.mark.parametrize("model, provider", OTHER_PROVIDER_CHAT_TARGETS)
    @pytest.mark.parametrize("messages", [TOOL_RESULT_TURN, MESSAGES], ids=["after-a-tool-result", "first-turn"])
    def test_another_provider_keeps_ignoring_between_tools(
        self, local_model_cost_map: None, model: str, provider: str, messages: list[dict[str, object]]
    ) -> None:
        sent: Final = _chat_completion_kwargs(
            model, provider, thinking={"type": "between_tools"}, messages=messages, output_config={"effort": "high"}
        )

        assert "reasoning_effort" not in sent

    @pytest.mark.parametrize("model, provider", REASONING_OTHER_PROVIDER_CHAT_TARGETS)
    def test_a_bare_output_effort_reaches_another_provider_that_takes_reasoning_effort(
        self, local_model_cost_map: None, model: str, provider: str
    ) -> None:
        sent: Final = _chat_completion_kwargs(
            model, provider, thinking=None, messages=MESSAGES, output_config={"effort": "high"}
        )

        assert reasoning_effort_level(sent.get("reasoning_effort")) == "high"

    @pytest.mark.parametrize(
        "thinking, messages",
        [(None, MESSAGES), ({"type": "between_tools"}, TOOL_RESULT_TURN), ({"type": "between_tools"}, MESSAGES)],
        ids=["bare-effort", "between_tools-after-a-tool-result", "between_tools-first-turn"],
    )
    def test_a_claude_target_still_gets_no_reasoning_effort(
        self, local_model_cost_map: None, thinking: dict[str, object] | None, messages: list[dict[str, object]]
    ) -> None:
        sent: Final = _chat_completion_kwargs(
            "anthropic/claude-sonnet-4-5",
            "anthropic",
            thinking=thinking,
            messages=messages,
            output_config={"effort": "high"},
        )

        assert "reasoning_effort" not in sent


class TestAClientNoneOnAReasoningDeploymentThatNeverConfirmedIt:
    @pytest.mark.parametrize("drop_params", [True, False], ids=["drop_params", "no-drop_params"])
    @pytest.mark.parametrize(
        "thinking, messages",
        [({"type": "adaptive"}, MESSAGES), ({"type": "between_tools"}, TOOL_RESULT_TURN)],
        ids=["adaptive", "between_tools-after-a-tool-result"],
    )
    def test_the_chat_route_drops_it_only_under_drop_params(
        self,
        local_model_cost_map: None,
        drop_params: bool,
        thinking: dict[str, object],
        messages: list[dict[str, object]],
    ) -> None:
        completion_kwargs, _ = LiteLLMMessagesToCompletionTransformationHandler._prepare_completion_kwargs(
            max_tokens=1024,
            messages=messages,
            model="openai/reasoner-without-levels",
            thinking=thinking,
            tools=[MULTIPLY_TOOL],
            extra_kwargs={
                "custom_llm_provider": "openai",
                "output_config": {"effort": "none"},
                "drop_params": drop_params,
                "model_info": {"supports_reasoning": True},
            },
        )

        assert completion_kwargs.get("reasoning_effort") == (None if drop_params else "none")

    @pytest.mark.parametrize("drop_params", [True, False], ids=["drop_params", "no-drop_params"])
    def test_the_chat_route_keeps_a_pinned_effort_out_when_drop_params_drops_disabled(
        self, local_model_cost_map: None, drop_params: bool
    ) -> None:
        completion_kwargs, _ = LiteLLMMessagesToCompletionTransformationHandler._prepare_completion_kwargs(
            max_tokens=1024,
            messages=MESSAGES,
            model="openai/reasoner-without-levels",
            thinking={"type": "disabled"},
            extra_kwargs={
                "custom_llm_provider": "openai",
                "drop_params": drop_params,
                "reasoning_effort": "high",
                "model_info": {"supports_reasoning": True},
            },
        )

        assert completion_kwargs.get("reasoning_effort") == (None if drop_params else "none")


_OFF_MAP_OPENAI_DEPLOYMENT: Final = {
    "model": "openai/off-map-hybrid-reasoner",
    "api_base": "https://compatible.example.test/v1",
    "api_key": "fake-key",
}


class TestDisabledOnAnOffMapOpenAIDeployment:
    @pytest.fixture(autouse=True)
    def _httpx_transport(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)

    @pytest.mark.asyncio
    async def test_the_chat_route_sends_reasoning_effort_none(
        self, respx_mock: respx.MockRouter, local_model_cost_map: None
    ) -> None:
        sent: Final = await _body_sent_upstream(
            respx_mock,
            _OFF_MAP_OPENAI_DEPLOYMENT,
            {},
            r"https://compatible\.example\.test/v1/chat/completions",
            _CHAT_COMPLETION,
            thinking={"type": "disabled"},
            stop_sequences=["STOP"],
        )

        assert sent["reasoning_effort"] == "none"

    @pytest.mark.asyncio
    async def test_the_chat_route_sends_none_when_the_operator_sets_the_deployment_mode(
        self, respx_mock: respx.MockRouter, local_model_cost_map: None
    ) -> None:
        sent: Final = await _body_sent_upstream(
            respx_mock,
            {**_OFF_MAP_OPENAI_DEPLOYMENT, "model": "openai/vendor/off-map-hybrid-reasoner"},
            {"mode": "responses"},
            r"https://compatible\.example\.test/v1/responses",
            _RESPONSE,
            thinking={"type": "disabled"},
            stop_sequences=["STOP"],
        )

        assert sent["reasoning"]["effort"] == "none"

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "messages_params",
        [{"thinking": {"type": "disabled"}}, {"thinking": {"type": "adaptive"}, "output_config": {"effort": "none"}}],
        ids=["disabled", "adaptive-effort-none"],
    )
    @pytest.mark.parametrize("model", ["openai/off-map-hybrid-reasoner", "openai/vendor/off-map-hybrid-reasoner"])
    async def test_the_responses_bridge_sends_none_where_its_transformation_accepts_it(
        self,
        respx_mock: respx.MockRouter,
        local_model_cost_map: None,
        messages_params: Mapping[str, object],
        model: str,
    ) -> None:
        sent: Final = await _body_sent_upstream(
            respx_mock,
            {**_OFF_MAP_OPENAI_DEPLOYMENT, "model": model},
            {},
            r"https://compatible\.example\.test/v1/responses",
            _RESPONSE,
            **messages_params,
        )

        assert sent["reasoning"] == {"effort": "none"}

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "uses_chat_route, reasoning_key",
        [(True, "reasoning_effort"), (False, "reasoning")],
        ids=["chat-route", "responses-bridge"],
    )
    async def test_a_first_turn_between_tools_leaves_reasoning_to_the_model(
        self, respx_mock: respx.MockRouter, local_model_cost_map: None, uses_chat_route: bool, reasoning_key: str
    ) -> None:
        sent: Final = await _body_sent_upstream(
            respx_mock,
            {**_OFF_MAP_OPENAI_DEPLOYMENT, "model": "openai/vendor/off-map-hybrid-reasoner"},
            {},
            rf"https://compatible\.example\.test/v1/{'chat/completions' if uses_chat_route else 'responses'}",
            _CHAT_COMPLETION if uses_chat_route else _RESPONSE,
            thinking={"type": "between_tools"},
            stop_sequences=["STOP"] if uses_chat_route else None,
        )

        assert reasoning_key not in sent


async def _bodies_sent_alone_and_beside_a_sibling(
    respx_mock: respx.MockRouter,
    litellm_params: Mapping[str, object],
    sibling_model_info: Mapping[str, object],
    upstream_url: str,
    upstream_body: Mapping[str, object],
    **messages_params: object,
) -> tuple[Mapping[str, object], Mapping[str, object]]:
    route: Final = respx_mock.post(url__regex=upstream_url).mock(return_value=httpx.Response(200, json=upstream_body))
    deployment: Final = {"model_name": "group", "litellm_params": {**litellm_params}, "model_info": {}}
    sibling: Final = {
        "model_name": "sibling",
        "litellm_params": {**litellm_params},
        "model_info": {**sibling_model_info},
    }
    await Router(model_list=[deployment]).aanthropic_messages(
        model="group", messages=MESSAGES, max_tokens=4096, **messages_params
    )
    alone: Final = json.loads(route.calls.last.request.read())
    await Router(model_list=[sibling, deployment]).aanthropic_messages(
        model="group", messages=MESSAGES, max_tokens=4096, **messages_params
    )
    return alone, json.loads(route.calls.last.request.read())


class TestASiblingDeploymentLeavesTheOffSwitchAlone:
    @pytest.fixture(autouse=True)
    def _httpx_transport(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "litellm_params, api_base",
        [
            (
                {**_OFF_MAP_OPENAI_DEPLOYMENT, "model": "openai/vendor/off-map-hybrid-reasoner"},
                r"https://compatible\.example\.test/v1",
            ),
            ({"model": "openai/gpt-5-mini", "api_key": "fake-key"}, r"https://api\.openai\.com/v1"),
        ],
        ids=["off-map", "catalog"],
    )
    @pytest.mark.parametrize(
        "uses_chat_route, reasoning_key",
        [(True, "reasoning_effort"), (False, "reasoning")],
        ids=["chat-route", "responses-bridge"],
    )
    async def test_a_first_turn_between_tools_sends_what_the_deployment_sends_alone(
        self,
        respx_mock: respx.MockRouter,
        local_model_cost_map: None,
        monkeypatch: pytest.MonkeyPatch,
        litellm_params: Mapping[str, object],
        api_base: str,
        uses_chat_route: bool,
        reasoning_key: str,
    ) -> None:
        upstream_url: Final = f"{api_base}/{'chat/completions' if uses_chat_route else 'responses'}"
        upstream_body: Final = _CHAT_COMPLETION if uses_chat_route else _RESPONSE
        monkeypatch.setattr(litellm, "use_chat_completions_url_for_anthropic_messages", uses_chat_route)

        alone, beside = await _bodies_sent_alone_and_beside_a_sibling(
            respx_mock,
            litellm_params,
            {"supports_none_reasoning_effort": True},
            upstream_url,
            upstream_body,
            thinking={"type": "between_tools"},
        )

        assert beside.get(reasoning_key) == alone.get(reasoning_key)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "messages_params",
    [{"thinking": "enabled"}, {"thinking": "", "output_config": {"effort": "low"}}],
    ids=["truthy", "falsy-with-effort"],
)
async def test_a_non_object_thinking_still_reaches_the_responses_bridge(
    respx_mock: respx.MockRouter,
    local_model_cost_map: None,
    monkeypatch: pytest.MonkeyPatch,
    messages_params: Mapping[str, object],
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)

    sent: Final = await _body_sent_upstream(
        respx_mock,
        {"model": "openai/gpt-5-mini", "api_key": "fake-key"},
        {},
        r"https://api\.openai\.com/v1/responses",
        _RESPONSE,
        **messages_params,
    )

    assert sent["model"] == "gpt-5-mini"


_CLIENT_EFFORT_NONE: Final = [
    {"thinking": {"type": "adaptive"}, "output_config": {"effort": "none"}},
    {"output_config": {"effort": "none"}},
]


class TestAClientEffortNoneFollowsTheUnsupportedValueRule:
    @pytest.fixture(autouse=True)
    def _httpx_transport(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)

    @pytest.mark.asyncio
    @pytest.mark.parametrize("messages_params", _CLIENT_EFFORT_NONE, ids=["adaptive", "bare"])
    @pytest.mark.parametrize(
        "uses_chat_route, reasoning_key",
        [(True, "reasoning_effort"), (False, "reasoning")],
        ids=["chat-route", "responses-bridge"],
    )
    async def test_drop_params_drops_it_on_a_model_that_refuses_none(
        self,
        respx_mock: respx.MockRouter,
        local_model_cost_map: None,
        monkeypatch: pytest.MonkeyPatch,
        messages_params: Mapping[str, object],
        uses_chat_route: bool,
        reasoning_key: str,
    ) -> None:
        monkeypatch.setattr(litellm, "use_chat_completions_url_for_anthropic_messages", uses_chat_route)

        sent: Final = await _body_sent_upstream(
            respx_mock,
            {"model": "openai/gpt-5-mini", "api_key": "fake-key", "drop_params": True},
            {},
            rf"https://api\.openai\.com/v1/{'chat/completions' if uses_chat_route else 'responses'}",
            _CHAT_COMPLETION if uses_chat_route else _RESPONSE,
            **messages_params,
        )

        assert reasoning_key not in sent

    @pytest.mark.asyncio
    @pytest.mark.parametrize("messages_params", _CLIENT_EFFORT_NONE, ids=["adaptive", "bare"])
    @pytest.mark.parametrize("uses_chat_route", [True, False], ids=["chat-route", "responses-bridge"])
    async def test_without_drop_params_it_answers_400(
        self,
        respx_mock: respx.MockRouter,
        local_model_cost_map: None,
        monkeypatch: pytest.MonkeyPatch,
        messages_params: Mapping[str, object],
        uses_chat_route: bool,
    ) -> None:
        monkeypatch.setattr(litellm, "use_chat_completions_url_for_anthropic_messages", uses_chat_route)

        with pytest.raises(litellm.UnsupportedParamsError, match="effort=none is not supported for gpt-5-mini"):
            await _body_sent_upstream(
                respx_mock,
                {"model": "openai/gpt-5-mini", "api_key": "fake-key"},
                {},
                rf"https://api\.openai\.com/v1/{'chat/completions' if uses_chat_route else 'responses'}",
                _CHAT_COMPLETION if uses_chat_route else _RESPONSE,
                **messages_params,
            )


class TestTheOffSwitchUsesMinimalOnlyWhereTheDeploymentConfirmsIt:
    @pytest.fixture(autouse=True)
    def _httpx_transport(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "model_info, expected",
        [
            ({"supports_none_reasoning_effort": False}, "low"),
            ({"reasoning_effort_levels": ["minimal", "low", "medium", "high"]}, "minimal"),
        ],
        ids=["none-flag-only", "declared-levels"],
    )
    @pytest.mark.parametrize(
        "thinking", [{"type": "disabled"}, {"type": "between_tools"}], ids=["disabled", "between_tools"]
    )
    @pytest.mark.parametrize("uses_chat_route", [True, False], ids=["chat-route", "responses-bridge"])
    @pytest.mark.parametrize("drop_params", [False, True], ids=["no-drop_params", "drop_params"])
    async def test_an_o3_deployment_gets_the_lowest_level_it_confirms(
        self,
        respx_mock: respx.MockRouter,
        local_model_cost_map: None,
        monkeypatch: pytest.MonkeyPatch,
        model_info: Mapping[str, object],
        expected: str,
        thinking: Mapping[str, object],
        uses_chat_route: bool,
        drop_params: bool,
    ) -> None:
        monkeypatch.setattr(litellm, "use_chat_completions_url_for_anthropic_messages", uses_chat_route)

        sent: Final = await _body_sent_upstream(
            respx_mock,
            {"model": "openai/o3", "api_key": "fake-key", "drop_params": drop_params},
            model_info,
            rf"https://api\.openai\.com/v1/{'chat/completions' if uses_chat_route else 'responses'}",
            _CHAT_COMPLETION if uses_chat_route else _RESPONSE,
            thinking=thinking,
        )

        assert (sent["reasoning_effort"] if uses_chat_route else sent["reasoning"]["effort"]) == expected


_XAI_CHAT_COMPLETIONS: Final = r"https://api\.x\.ai/v1/chat/completions"


class TestThinkingOffOnXai:
    @pytest.fixture(autouse=True)
    def _httpx_transport(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "model", ["xai/grok-4.7", "xai/grok-4.7-latest", "xai/grok-latest", "xai/grok-build-latest", "xai/grok-4.5"]
    )
    @pytest.mark.parametrize("drop_params", [False, True], ids=["no-drop_params", "drop_params"])
    async def test_disabled_sends_the_lowest_level_the_model_accepts(
        self, respx_mock: respx.MockRouter, local_model_cost_map: None, model: str, drop_params: bool
    ) -> None:
        sent: Final = await _body_sent_upstream(
            respx_mock,
            {"model": model, "api_key": "fake-key", "drop_params": drop_params},
            {},
            _XAI_CHAT_COMPLETIONS,
            _CHAT_COMPLETION,
            thinking={"type": "disabled"},
        )

        # api.x.ai answered 400 to reasoning_effort none and 200 to low on grok-4.5 and grok-4.7, checked 2026-12-25
        assert sent["reasoning_effort"] == "low"

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "model, model_info",
        [
            ("xai/grok-4.3", {}),
            ("xai/grok-4-latest", {"supports_reasoning": True}),
            ("xai/grok-4.20-0309-reasoning", {}),
            ("xai/grok-4.3", {"base_model": "xai/grok-latest"}),
        ],
    )
    async def test_disabled_sends_none_to_a_grok_older_than_4_5(
        self, respx_mock: respx.MockRouter, local_model_cost_map: None, model: str, model_info: dict[str, object]
    ) -> None:
        sent: Final = await _body_sent_upstream(
            respx_mock,
            {"model": model, "api_key": "fake-key"},
            model_info,
            _XAI_CHAT_COMPLETIONS,
            _CHAT_COMPLETION,
            thinking={"type": "disabled"},
        )

        assert sent["reasoning_effort"] == "none"

    @pytest.mark.asyncio
    @pytest.mark.parametrize("drop_params", [False, True], ids=["no-drop_params", "drop_params"])
    async def test_disabled_sends_none_to_a_deployment_that_confirms_it(
        self, respx_mock: respx.MockRouter, local_model_cost_map: None, drop_params: bool
    ) -> None:
        sent: Final = await _body_sent_upstream(
            respx_mock,
            {"model": "xai/grok-4.7", "api_key": "fake-key", "drop_params": drop_params},
            {"supports_none_reasoning_effort": True},
            _XAI_CHAT_COMPLETIONS,
            _CHAT_COMPLETION,
            thinking={"type": "disabled"},
        )

        assert sent["reasoning_effort"] == "none"

    @pytest.mark.asyncio
    @pytest.mark.parametrize("pinned_effort", [{}, {"reasoning_effort": "high"}], ids=["no-pin", "pinned-high"])
    async def test_disabled_keeps_none_for_a_deployment_that_declares_no_levels(
        self, respx_mock: respx.MockRouter, local_model_cost_map: None, pinned_effort: dict[str, str]
    ) -> None:
        sent: Final = await _body_sent_upstream(
            respx_mock,
            {"model": "xai/grok-4.3", "api_key": "fake-key", **pinned_effort},
            {"reasoning_effort_levels": []},
            _XAI_CHAT_COMPLETIONS,
            _CHAT_COMPLETION,
            thinking={"type": "disabled"},
        )

        assert sent.get("reasoning_effort") == "none"

    @pytest.mark.asyncio
    @pytest.mark.parametrize("messages_params", _CLIENT_EFFORT_NONE, ids=["adaptive", "bare"])
    @pytest.mark.parametrize("drop_params", [False, True], ids=["no-drop_params", "drop_params"])
    async def test_a_client_effort_none_is_dropped_only_under_drop_params(
        self,
        respx_mock: respx.MockRouter,
        local_model_cost_map: None,
        messages_params: Mapping[str, object],
        drop_params: bool,
    ) -> None:
        sent: Final = await _body_sent_upstream(
            respx_mock,
            {"model": "xai/grok-4.7", "api_key": "fake-key", "drop_params": drop_params},
            {},
            _XAI_CHAT_COMPLETIONS,
            _CHAT_COMPLETION,
            **messages_params,
        )

        assert sent.get("reasoning_effort") == (None if drop_params else "none")


@pytest.mark.parametrize("model, provider", [("moonshot/kimi-k3", "moonshot"), ("gemini/gemini-2.5-flash", "gemini")])
def test_disabled_still_sends_none_to_a_chat_provider_that_maps_it_itself(
    local_model_cost_map: None, model: str, provider: str
) -> None:
    sent: Final = _chat_completion_kwargs(model, provider, thinking={"type": "disabled"}, messages=MESSAGES)

    assert sent["reasoning_effort"] == "none"


@pytest.mark.parametrize("drop_params", [True, False], ids=["drop_params", "no-drop_params"])
def test_an_explicit_effort_the_model_raises_beside_a_thinking_budget_is_sent_as_beside_adaptive_thinking(
    azure_model_without_low_tiers: str, drop_params: bool
) -> None:
    def sent_effort(thinking: Mapping[str, object]) -> object:
        completion_kwargs, _ = LiteLLMMessagesToCompletionTransformationHandler._prepare_completion_kwargs(
            max_tokens=6000,
            messages=MESSAGES,
            model=azure_model_without_low_tiers,
            thinking=dict(thinking),
            extra_kwargs={"drop_params": drop_params, "output_config": {"effort": "minimal"}},
        )
        return completion_kwargs.get("reasoning_effort")

    beside_a_budget: Final = sent_effort(
        {"type": "enabled", "budget_tokens": DEFAULT_REASONING_EFFORT_LOW_THINKING_BUDGET}
    )
    assert beside_a_budget is not None
    assert beside_a_budget == sent_effort({"type": "adaptive"})


def test_drop_params_rounds_an_explicit_effort_the_model_can_take_instead_of_sending_the_budgets(
    azure_model_without_minimal: str,
) -> None:
    def sent_effort(*, drop_params: bool) -> object:
        completion_kwargs, _ = LiteLLMMessagesToCompletionTransformationHandler._prepare_completion_kwargs(
            max_tokens=6000,
            messages=MESSAGES,
            model=azure_model_without_minimal,
            thinking={"type": "enabled", "budget_tokens": DEFAULT_REASONING_EFFORT_MEDIUM_THINKING_BUDGET},
            extra_kwargs={"drop_params": drop_params, "output_config": {"effort": "minimal"}},
        )
        return completion_kwargs.get("reasoning_effort")

    assert sent_effort(drop_params=True) == sent_effort(drop_params=False) == "low"


@pytest.mark.parametrize("drop_params", [True, False], ids=["drop_params", "no-drop_params"])
@pytest.mark.parametrize(
    "base_model_kwargs",
    [{"base_model": "azure/gpt-5.4-pro"}, {"model_info": {"base_model": "azure/gpt-5.4-pro"}}],
    ids=["litellm_params", "model_info"],
)
def test_a_custom_named_deployment_gets_the_effort_its_base_model_gets_beside_a_thinking_budget(
    base_model_kwargs: dict[str, object], drop_params: bool
) -> None:
    def sent_effort(model: str, deployment_kwargs: Mapping[str, object]) -> object:
        completion_kwargs, _ = LiteLLMMessagesToCompletionTransformationHandler._prepare_completion_kwargs(
            max_tokens=6000,
            messages=MESSAGES,
            model=model,
            thinking={"type": "enabled", "budget_tokens": DEFAULT_REASONING_EFFORT_HIGH_THINKING_BUDGET},
            extra_kwargs={
                "custom_llm_provider": "azure",
                "drop_params": drop_params,
                "output_config": {"effort": "minimal"},
                **deployment_kwargs,
            },
        )
        return completion_kwargs.get("reasoning_effort")

    assert sent_effort("azure/my-pro-deployment", base_model_kwargs) == sent_effort("azure/gpt-5.4-pro", {})


@pytest.mark.parametrize(
    "base_model_kwargs",
    [{"base_model": "azure/o4-mini"}, {"model_info": {"base_model": "azure/o4-mini"}}],
    ids=["litellm_params", "model_info"],
)
def test_a_custom_named_deployment_gets_a_bare_effort_when_its_base_model_reasons(
    base_model_kwargs: dict[str, object],
) -> None:
    def sent_effort(model: str, deployment_kwargs: Mapping[str, object]) -> object:
        completion_kwargs, _ = LiteLLMMessagesToCompletionTransformationHandler._prepare_completion_kwargs(
            max_tokens=6000,
            messages=MESSAGES,
            model=model,
            extra_kwargs={"custom_llm_provider": "azure", "output_config": {"effort": "high"}, **deployment_kwargs},
        )
        return completion_kwargs.get("reasoning_effort")

    effort_for_the_base_model: Final = sent_effort("azure/o4-mini", {})

    assert effort_for_the_base_model is not None
    assert sent_effort("azure/my-deployment", base_model_kwargs) == effort_for_the_base_model


@pytest.mark.parametrize(
    "base_model_kwargs",
    [
        {"base_model": "databricks/databricks-claude-opus-5-5"},
        {"model_info": {"base_model": "databricks/databricks-claude-opus-5-5"}},
    ],
    ids=["litellm_params", "model_info"],
)
def test_a_custom_named_deployment_gets_its_base_models_declared_default_for_effortless_adaptive_thinking(
    base_model_kwargs: dict[str, object],
) -> None:
    completion_kwargs, _ = LiteLLMMessagesToCompletionTransformationHandler._prepare_completion_kwargs(
        max_tokens=6000,
        messages=MESSAGES,
        model="databricks/my-serving-endpoint",
        thinking={"type": "adaptive"},
        extra_kwargs={"custom_llm_provider": "databricks", **base_model_kwargs},
    )

    assert (
        completion_kwargs.get("reasoning_effort")
        == litellm.get_model_info("databricks/databricks-claude-opus-5-5")["default_reasoning_effort"]
    )


_GEMINI_RESPONSE: Final = {
    "candidates": [{"content": {"role": "model", "parts": [{"text": "ok"}]}, "finishReason": "STOP"}],
    "usageMetadata": {"promptTokenCount": 1, "candidatesTokenCount": 1, "totalTokenCount": 2},
}
_EVERY_LEVEL: Final = {"reasoning_effort_levels": ["minimal", "low", "medium", "high", "xhigh", "max"]}
_CLAUDE_CODE_MAX_THINKING_TOKENS: Final = 31999
_EFFORT_TARGETS: Final = [
    pytest.param(_SELF_HOSTED, {}, _VLLM_CHAT_URL, _CHAT_COMPLETION, id="hosted_vllm"),
    pytest.param(_SELF_HOSTED, _EVERY_LEVEL, _VLLM_CHAT_URL, _CHAT_COMPLETION, id="hosted_vllm-declaring-every-level"),
    pytest.param(
        {"model": "gemini/gemini-4-hydrogen", "api_key": "fake-key"},
        {},
        r"https://generativelanguage\.googleapis\.com/.*",
        _GEMINI_RESPONSE,
        id="gemini",
    ),
    pytest.param(
        {"model": "openai/gpt-5.5", "api_key": "fake-key"},
        {},
        r"https://api\.openai\.com/v1/responses",
        _RESPONSE,
        id="openai-responses-bridge",
    ),
]

_MAX_EFFORT_TARGET: Final = pytest.param(
    {"model": "openai/gpt-6-sol", "api_key": "fake-key"},
    {},
    r"https://api\.openai\.com/v1/responses",
    _RESPONSE,
    id="openai-responses-bridge-accepting-max",
)


_GROQ_GPT_OSS: Final = {"model": "groq/openai/gpt-oss-20b", "api_key": "fake-key"}
_GROQ_CHAT_URL: Final = r"https://api\.groq\.com/openai/v1/chat/completions"
_GROQ_CHAT_COMPLETION: Final = {**_CHAT_COMPLETION, "service_tier": "on_demand"}
_REFUSING_TARGETS: Final = [
    pytest.param(_GROQ_GPT_OSS, _GROQ_CHAT_URL, _GROQ_CHAT_COMPLETION, id="groq-chat-bridge"),
    pytest.param(
        {"model": "gemini/gemini-2.5-pro", "api_key": "fake-key"},
        r"https://generativelanguage\.googleapis\.com/.*",
        _GEMINI_RESPONSE,
        id="gemini-chat-bridge",
    ),
    pytest.param(
        {"model": "openai/o3-mini", "api_key": "fake-key"},
        r"https://api\.openai\.com/v1/responses",
        _RESPONSE,
        id="openai-responses-bridge",
    ),
]


def _reasoning_in(body: Mapping[str, object]) -> object:
    generation_config: Final = body.get("generationConfig")
    if isinstance(generation_config, Mapping):
        return generation_config.get("thinkingConfig")
    reasoning: Final = body.get("reasoning")
    return reasoning.get("effort") if isinstance(reasoning, Mapping) else body.get("reasoning_effort")


class TestTheEffortBesideThinkingReachesTheTarget:
    @pytest.fixture(autouse=True)
    def _httpx_transport(self, monkeypatch: pytest.MonkeyPatch, local_model_cost_map: None) -> None:
        monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)

    @pytest.mark.asyncio
    @pytest.mark.parametrize("litellm_params, model_info, upstream_url, upstream_body", _EFFORT_TARGETS)
    @pytest.mark.parametrize(
        "deployment_effort, effort",
        [("low", "low"), ({"effort": "low", "summary": "auto"}, "low")],
        ids=["low", "low-with-a-summary"],
    )
    async def test_effortless_adaptive_thinking_gets_the_deployment_reasoning_effort(
        self,
        respx_mock: respx.MockRouter,
        litellm_params: Mapping[str, object],
        model_info: Mapping[str, object],
        upstream_url: str,
        upstream_body: Mapping[str, object],
        deployment_effort: object,
        effort: str,
    ) -> None:
        async def sent(deployment: Mapping[str, object], **messages_params: object) -> object:
            body: Final = await _body_sent_upstream(
                respx_mock,
                deployment,
                model_info,
                upstream_url,
                upstream_body,
                thinking={"type": "adaptive"},
                **messages_params,
            )
            return _reasoning_in(body)

        assert await sent({**litellm_params, "reasoning_effort": deployment_effort}) == await sent(
            litellm_params, output_config={"effort": effort}
        )

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "uses_chat_route, upstream_url, upstream_body",
        [
            (True, r"https://api\.openai\.com/v1/chat/completions", _CHAT_COMPLETION),
            (False, r"https://api\.openai\.com/v1/responses", _RESPONSE),
        ],
        ids=["chat-route", "responses-bridge"],
    )
    @pytest.mark.parametrize("deployment_effort", ["low", "medium"])
    async def test_between_tools_after_a_tool_result_gets_the_deployment_reasoning_effort(
        self,
        respx_mock: respx.MockRouter,
        monkeypatch: pytest.MonkeyPatch,
        uses_chat_route: bool,
        upstream_url: str,
        upstream_body: Mapping[str, object],
        deployment_effort: str,
    ) -> None:
        monkeypatch.setattr(litellm, "use_chat_completions_url_for_anthropic_messages", uses_chat_route)
        deployment: Final = {"model": "openai/gpt-5-mini", "api_key": "fake-key"}

        async def sent(litellm_params: Mapping[str, object], **messages_params: object) -> object:
            body: Final = await _body_sent_upstream(
                respx_mock,
                litellm_params,
                {},
                upstream_url,
                upstream_body,
                messages=TOOL_RESULT_TURN,
                tools=[MULTIPLY_TOOL],
                thinking={"type": "between_tools"},
                **messages_params,
            )
            return _reasoning_in(body)

        assert await sent({**deployment, "reasoning_effort": deployment_effort}) == await sent(
            deployment, output_config={"effort": deployment_effort}
        )

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "uses_chat_route, upstream_url, upstream_body",
        [
            (True, r"https://api\.openai\.com/v1/chat/completions", _CHAT_COMPLETION),
            (False, r"https://api\.openai\.com/v1/responses", _RESPONSE),
        ],
        ids=["chat-route", "responses-bridge"],
    )
    async def test_between_tools_after_a_tool_result_gets_the_models_declared_default(
        self,
        respx_mock: respx.MockRouter,
        monkeypatch: pytest.MonkeyPatch,
        uses_chat_route: bool,
        upstream_url: str,
        upstream_body: Mapping[str, object],
    ) -> None:
        monkeypatch.setattr(litellm, "use_chat_completions_url_for_anthropic_messages", uses_chat_route)
        deployment: Final = {"model": "openai/gpt-5-mini", "api_key": "fake-key"}

        async def sent(model_info: Mapping[str, object], **messages_params: object) -> object:
            body: Final = await _body_sent_upstream(
                respx_mock,
                deployment,
                model_info,
                upstream_url,
                upstream_body,
                messages=TOOL_RESULT_TURN,
                tools=[MULTIPLY_TOOL],
                thinking={"type": "between_tools"},
                **messages_params,
            )
            return _reasoning_in(body)

        assert await sent({"default_reasoning_effort": "low"}) == await sent({}, output_config={"effort": "low"})

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "uses_chat_route, upstream_url, upstream_body",
        [
            (True, r"https://api\.openai\.com/v1/chat/completions", _CHAT_COMPLETION),
            (False, r"https://api\.openai\.com/v1/responses", _RESPONSE),
        ],
        ids=["chat-route", "responses-bridge"],
    )
    @pytest.mark.parametrize(
        "messages_params",
        [
            {"thinking": {"type": "adaptive"}},
            {"thinking": {"type": "between_tools"}, "messages": TOOL_RESULT_TURN, "tools": [MULTIPLY_TOOL]},
        ],
        ids=["adaptive", "between-tools-after-a-tool-result"],
    )
    @pytest.mark.parametrize("drop_params", [True, False], ids=["drop_params", "no-drop_params"])
    async def test_a_deployment_default_reasoning_effort_leaves_the_target_at_its_own_default(
        self,
        respx_mock: respx.MockRouter,
        monkeypatch: pytest.MonkeyPatch,
        uses_chat_route: bool,
        upstream_url: str,
        upstream_body: Mapping[str, object],
        messages_params: Mapping[str, object],
        drop_params: bool,
    ) -> None:
        monkeypatch.setattr(litellm, "use_chat_completions_url_for_anthropic_messages", uses_chat_route)
        body: Final = await _body_sent_upstream(
            respx_mock,
            {
                "model": "openai/gpt-5-mini",
                "api_key": "fake-key",
                "reasoning_effort": "default",
                "drop_params": drop_params,
            },
            {},
            upstream_url,
            upstream_body,
            **messages_params,
        )

        assert _reasoning_in(body) is None

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "model", ["openai/gpt-5-mini", "openai/claude-sonnet-4-5"], ids=["gpt-5-mini", "claude-named-model"]
    )
    @pytest.mark.parametrize(
        "messages_params",
        [
            {"thinking": {"type": "adaptive", "display": "summarized"}},
            {"thinking": {"type": "between_tools"}, "messages": TOOL_RESULT_TURN, "tools": [MULTIPLY_TOOL]},
        ],
        ids=["adaptive-summarized", "between-tools-after-a-tool-result"],
    )
    @pytest.mark.parametrize("drop_params", [True, False], ids=["drop_params", "no-drop_params"])
    async def test_a_deployment_default_reasoning_effort_withholds_only_the_effort_on_the_responses_bridge(
        self,
        respx_mock: respx.MockRouter,
        monkeypatch: pytest.MonkeyPatch,
        model: str,
        messages_params: Mapping[str, object],
        drop_params: bool,
    ) -> None:
        monkeypatch.setattr(litellm, "use_chat_completions_url_for_anthropic_messages", False)

        async def reasoning_sent(deployment_effort: str) -> Mapping[str, object]:
            body: Final = await _body_sent_upstream(
                respx_mock,
                {
                    "model": model,
                    "api_key": "fake-key",
                    "reasoning_effort": deployment_effort,
                    "drop_params": drop_params,
                },
                {},
                r"https://api\.openai\.com/v1/responses",
                _RESPONSE,
                **messages_params,
            )
            reasoning: Final = body.get("reasoning")
            return reasoning if isinstance(reasoning, Mapping) else {}

        with_a_level: Final = await reasoning_sent("low")
        at_its_own_default: Final = await reasoning_sent("default")

        assert with_a_level["effort"] == "low"
        assert at_its_own_default == {key: value for key, value in with_a_level.items() if key != "effort"}
        assert at_its_own_default["summary"]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("litellm_params, model_info, upstream_url, upstream_body", _EFFORT_TARGETS)
    async def test_a_request_effort_beside_adaptive_thinking_beats_the_deployment_reasoning_effort(
        self,
        respx_mock: respx.MockRouter,
        litellm_params: Mapping[str, object],
        model_info: Mapping[str, object],
        upstream_url: str,
        upstream_body: Mapping[str, object],
    ) -> None:
        async def sent(deployment: Mapping[str, object]) -> object:
            body: Final = await _body_sent_upstream(
                respx_mock,
                deployment,
                model_info,
                upstream_url,
                upstream_body,
                thinking={"type": "adaptive"},
                output_config={"effort": "high"},
            )
            return _reasoning_in(body)

        assert await sent({**litellm_params, "reasoning_effort": "low"}) == await sent(litellm_params)

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "litellm_params, model_info, upstream_url, upstream_body", [*_EFFORT_TARGETS, _MAX_EFFORT_TARGET]
    )
    @pytest.mark.parametrize("effort", ["high", "xhigh", "max"])
    @pytest.mark.parametrize(
        "budget_tokens",
        [
            DEFAULT_REASONING_EFFORT_MEDIUM_THINKING_BUDGET,
            DEFAULT_REASONING_EFFORT_MAX_THINKING_BUDGET - 1,
            DEFAULT_REASONING_EFFORT_MAX_THINKING_BUDGET,
            _CLAUDE_CODE_MAX_THINKING_TOKENS,
        ],
    )
    async def test_an_explicit_effort_beside_a_thinking_budget_is_sent_as_beside_adaptive_thinking(
        self,
        respx_mock: respx.MockRouter,
        litellm_params: Mapping[str, object],
        model_info: Mapping[str, object],
        upstream_url: str,
        upstream_body: Mapping[str, object],
        budget_tokens: int,
        effort: str,
    ) -> None:
        async def sent(thinking: Mapping[str, object]) -> object:
            body: Final = await _body_sent_upstream(
                respx_mock,
                litellm_params,
                model_info,
                upstream_url,
                upstream_body,
                thinking=thinking,
                output_config={"effort": effort},
            )
            return _reasoning_in(body)

        assert await sent({"type": "enabled", "budget_tokens": budget_tokens}) == await sent({"type": "adaptive"})

    @pytest.mark.asyncio
    @pytest.mark.parametrize("litellm_params, model_info, upstream_url, upstream_body", _EFFORT_TARGETS)
    async def test_a_stronger_effort_beside_a_small_thinking_budget_changes_what_the_target_receives(
        self,
        respx_mock: respx.MockRouter,
        litellm_params: Mapping[str, object],
        model_info: Mapping[str, object],
        upstream_url: str,
        upstream_body: Mapping[str, object],
    ) -> None:
        async def sent(**messages_params: object) -> object:
            body: Final = await _body_sent_upstream(
                respx_mock,
                litellm_params,
                model_info,
                upstream_url,
                upstream_body,
                thinking={"type": "enabled", "budget_tokens": DEFAULT_REASONING_EFFORT_MEDIUM_THINKING_BUDGET},
                **messages_params,
            )
            return _reasoning_in(body)

        assert await sent(output_config={"effort": "high"}) != await sent()

    @pytest.mark.asyncio
    @pytest.mark.parametrize("litellm_params, model_info, upstream_url, upstream_body", _EFFORT_TARGETS)
    async def test_effortless_adaptive_thinking_without_a_deployment_effort_gets_anthropics_high_default(
        self,
        respx_mock: respx.MockRouter,
        litellm_params: Mapping[str, object],
        model_info: Mapping[str, object],
        upstream_url: str,
        upstream_body: Mapping[str, object],
    ) -> None:
        async def sent(**messages_params: object) -> object:
            body: Final = await _body_sent_upstream(
                respx_mock,
                litellm_params,
                model_info,
                upstream_url,
                upstream_body,
                thinking={"type": "adaptive"},
                **messages_params,
            )
            return _reasoning_in(body)

        assert await sent() == await sent(output_config={"effort": "high"})

    @pytest.mark.asyncio
    @pytest.mark.parametrize("litellm_params, model_info, upstream_url, upstream_body", _EFFORT_TARGETS)
    @pytest.mark.parametrize(
        "declared_default, effort", [("low", "low"), ("none", "high")], ids=["declared-low", "declared-none"]
    )
    async def test_effortless_adaptive_thinking_gets_the_models_declared_default_unless_it_is_none(
        self,
        respx_mock: respx.MockRouter,
        litellm_params: Mapping[str, object],
        model_info: Mapping[str, object],
        upstream_url: str,
        upstream_body: Mapping[str, object],
        declared_default: str,
        effort: str,
    ) -> None:
        async def sent(declared_model_info: Mapping[str, object], **messages_params: object) -> object:
            body: Final = await _body_sent_upstream(
                respx_mock,
                litellm_params,
                declared_model_info,
                upstream_url,
                upstream_body,
                thinking={"type": "adaptive"},
                **messages_params,
            )
            return _reasoning_in(body)

        assert await sent({**model_info, "default_reasoning_effort": declared_default}) == await sent(
            model_info, output_config={"effort": effort}
        )

    @pytest.mark.asyncio
    @pytest.mark.parametrize("model", ["kyma/claude-opus-5.5", "kyma/claude-haiku-5.5"])
    async def test_effortless_adaptive_thinking_on_a_claude_model_served_over_reasoning_effort_gets_its_declared_default(
        self, respx_mock: respx.MockRouter, model: str
    ) -> None:
        body: Final = await _body_sent_upstream(
            respx_mock,
            {"model": model, "api_key": "fake-key"},
            {},
            r"https://kymaapi\.com/v1/chat/completions",
            _CHAT_COMPLETION,
            thinking={"type": "adaptive"},
        )

        assert body.get("reasoning_effort") == litellm.get_model_info(model)["default_reasoning_effort"]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("deployment_effort", ["turbo", "none"])
    @pytest.mark.parametrize("litellm_params, upstream_url, upstream_body", _REFUSING_TARGETS)
    async def test_drop_params_leaves_the_target_at_its_own_default_when_it_cannot_take_the_deployment_effort(
        self,
        respx_mock: respx.MockRouter,
        litellm_params: Mapping[str, object],
        upstream_url: str,
        upstream_body: Mapping[str, object],
        deployment_effort: str,
    ) -> None:
        body: Final = await _body_sent_upstream(
            respx_mock,
            {**litellm_params, "drop_params": True, "reasoning_effort": deployment_effort},
            {},
            upstream_url,
            upstream_body,
            thinking={"type": "adaptive"},
        )

        assert _reasoning_in(body) is None

    @pytest.mark.asyncio
    async def test_without_drop_params_the_deployment_effort_is_sent_as_configured(
        self, respx_mock: respx.MockRouter
    ) -> None:
        body: Final = await _body_sent_upstream(
            respx_mock,
            {**_GROQ_GPT_OSS, "reasoning_effort": "none"},
            {},
            _GROQ_CHAT_URL,
            _GROQ_CHAT_COMPLETION,
            thinking={"type": "adaptive"},
        )

        assert body.get("reasoning_effort") == "none"


class TestABareEffortOnAModelTheCostMapDoesNotList:
    @pytest.fixture(autouse=True)
    def _httpx_transport(self, monkeypatch: pytest.MonkeyPatch, local_model_cost_map: None) -> None:
        monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)

    @pytest.mark.asyncio
    @pytest.mark.parametrize("drop_params", [True, False], ids=["drop_params", "no-drop_params"])
    @pytest.mark.parametrize(
        "model_info, effort",
        [
            ({}, None),
            ({"supports_reasoning": True}, "high"),
            ({"reasoning_effort_levels": ["none", "low", "high"], "reasoning_effort_rounding": "down"}, "high"),
            ({"reasoning_effort_levels": ["none"]}, None),
            ({"reasoning_effort_levels": ["low", "high"], "supports_reasoning": False}, None),
        ],
        ids=["undeclared", "declared-to-reason", "declaring-its-levels", "declaring-only-none", "declared-not-to-reason"],
    )
    async def test_it_is_sent_only_once_the_deployment_says_the_model_reasons(
        self,
        respx_mock: respx.MockRouter,
        drop_params: bool,
        model_info: Mapping[str, object],
        effort: str | None,
    ) -> None:
        body: Final = await _body_sent_upstream(
            respx_mock,
            {**_SELF_HOSTED, "drop_params": drop_params},
            model_info,
            _VLLM_CHAT_URL,
            _CHAT_COMPLETION,
            output_config={"effort": "high"},
        )

        assert body.get("reasoning_effort") == effort


def _gemini_reply_with_thoughts_only_when_asked(request: httpx.Request) -> httpx.Response:
    generation_config: Final = json.loads(request.read()).get("generationConfig", {})
    asks_for_thoughts: Final = generation_config.get("thinkingConfig", {}).get("includeThoughts") is True
    thought: Final = [{"text": "48 times 99 is 4800 minus 48.", "thought": True}] if asks_for_thoughts else []
    return httpx.Response(
        200,
        json={
            "candidates": [
                {"content": {"role": "model", "parts": [*thought, {"text": "4752"}]}, "finishReason": "STOP"}
            ],
            "usageMetadata": {"promptTokenCount": 1, "candidatesTokenCount": 1, "totalTokenCount": 2},
        },
    )


class TestABareEffortOnGemini:
    @pytest.fixture(autouse=True)
    def _httpx_transport(self, monkeypatch: pytest.MonkeyPatch, local_model_cost_map: None) -> None:
        monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)

    @pytest.mark.asyncio
    @pytest.mark.parametrize("model", ["gemini/gemini-4-hydrogen", "gemini/gemini-2.5-flash"])
    @pytest.mark.parametrize(
        "thinking, block_types",
        [(None, ["text"]), ({"type": "adaptive"}, ["thinking", "text"])],
        ids=["no-thinking", "adaptive-thinking"],
    )
    async def test_it_sets_the_thinking_depth_and_returns_thinking_only_when_the_client_asked(
        self,
        respx_mock: respx.MockRouter,
        model: str,
        thinking: Mapping[str, object] | None,
        block_types: list[str],
    ) -> None:
        route: Final = respx_mock.post(url__regex=r"https://generativelanguage\.googleapis\.com/.*").mock(
            side_effect=_gemini_reply_with_thoughts_only_when_asked
        )
        router: Final = Router(
            model_list=[{"model_name": "group", "litellm_params": {"model": model, "api_key": "fake-key"}}]
        )
        thinking_param: Final = {} if thinking is None else {"thinking": thinking}

        response: Final = await router.aanthropic_messages(
            model="group", messages=MESSAGES, max_tokens=4096, output_config={"effort": "high"}, **thinking_param
        )
        thinking_config: Final = json.loads(route.calls.last.request.read())["generationConfig"]["thinkingConfig"]

        assert [block["type"] for block in response["content"]] == block_types
        assert thinking_config.keys() & {"thinkingLevel", "thinkingBudget"}
