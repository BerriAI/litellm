import logging
from collections.abc import Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import Final
from unittest.mock import patch

import httpx
import pytest
import respx
from litellm.llms.vertex_ai.vertex_ai_partner_models.anthropic.experimental_pass_through.transformation import (
    VertexAIPartnerModelsAnthropicMessagesConfig,
)
from pydantic import JsonValue

import litellm
from litellm import anthropic_beta_headers_manager
from litellm.litellm_core_utils.litellm_logging import Logging
from litellm.llms.anthropic.common_utils import DROP_UNPAIRED_ADVISOR_BLOCKS_WARNING, AnthropicError
from litellm.llms.anthropic.messages.native.transformation import (
    AnthropicMessagesConfig,
)
from litellm.llms.anthropic.messages.native.utils import AnthropicMessagesRequestUtils
from litellm.llms.azure_ai.anthropic.messages_transformation import AzureAnthropicMessagesConfig
from litellm.llms.bedrock.messages.invoke_transformations.anthropic_claude_transformation import (
    AmazonAnthropicClaudeMessagesConfig,
)
from litellm.llms.bedrock_mantle.messages.transformation import BedrockMantleAnthropicMessagesConfig
from litellm.llms.deepseek.messages.transformation import DeepSeekAnthropicMessagesConfig
from litellm.llms.minimax.messages.transformation import MinimaxMessagesConfig
from litellm.llms.openai_like.messages.transformation import OpenAILikeAnthropicMessagesConfig
from litellm.llms.tencent.messages.transformation import TencentAnthropicMessagesConfig
from litellm.types.llms.anthropic import ANTHROPIC_BETA_HEADER_VALUES, AnthropicFinishReason
from litellm.types.llms.anthropic_tool_search import get_tool_search_beta_header
from litellm.types.router import GenericLiteLLMParams
from tests.unit.llms.anthropic.test_anthropic_wif import write_token_file

_WIF_PARAMS: Final[dict] = {
    "anthropic_federation_rule_id": "fdrl_abc123",
    "anthropic_organization_id": "org-uuid-1",
    "anthropic_identity_token_file": "/var/run/secrets/identity-token",
}


@pytest.mark.parametrize("config", (AnthropicMessagesConfig(), OpenAILikeAnthropicMessagesConfig()), ids=type)
@pytest.mark.parametrize(
    ("stop_reason", "stop_fields", "expected_stop_sequence"),
    (
        pytest.param("end_turn", {}, None, id="end_turn_missing"),
        pytest.param("max_tokens", {}, None, id="max_tokens_missing"),
        pytest.param("tool_use", {}, None, id="tool_use_missing"),
        pytest.param("end_turn", {"stop_sequence": None}, None, id="explicit_null"),
        pytest.param("stop_sequence", {"stop_sequence": ", 7"}, ", 7", id="matched_stop"),
    ),
)
def test_native_response_defaults_stop_sequence_without_changing_other_fields(
    config: AnthropicMessagesConfig,
    stop_reason: AnthropicFinishReason,
    stop_fields: Mapping[str, str | None],
    expected_stop_sequence: str | None,
) -> None:
    upstream: Final[dict[str, JsonValue]] = {
        "id": "msg_test",
        "type": "message",
        "role": "assistant",
        "model": "test-model",
        "content": [{"type": "text", "text": "ok"}],
        "stop_reason": stop_reason,
        "usage": {"input_tokens": 19, "output_tokens": 42},
        **stop_fields,
    }
    logging_obj: Final = Logging(
        model="test-model",
        messages=[],
        stream=False,
        call_type="anthropic_messages",
        start_time=datetime(2026, 1, 1, tzinfo=timezone.utc),
        litellm_call_id="test-call",
        function_id="test-function",
    )
    response: Final = config.transform_anthropic_messages_response(
        model="test-model", raw_response=httpx.Response(200, json=upstream), logging_obj=logging_obj
    )

    assert response == {
        **upstream,
        "stop_sequence": expected_stop_sequence,
    }


_EMPTY_SCHEMA: Final[dict[str, object]] = {"type": "object", "properties": {}}


@pytest.mark.parametrize(
    "config_class",
    [AnthropicMessagesConfig, VertexAIPartnerModelsAnthropicMessagesConfig],
)
@pytest.mark.parametrize(
    ("drop_params", "expected_eager_tool"),
    [
        (True, {"name": "A", "input_schema": _EMPTY_SCHEMA}),
        (False, {"name": "A", "input_schema": _EMPTY_SCHEMA, "custom": {"eager_input_streaming": True}}),
    ],
)
def test_messages_request_hoists_wrapped_defer_loading_and_drops_custom_only_under_drop_params(
    config_class: type[AnthropicMessagesConfig], drop_params: bool, expected_eager_tool: dict[str, object]
) -> None:
    tools: Final[list[dict[str, object]]] = [
        {"name": "A", "input_schema": _EMPTY_SCHEMA, "custom": {"eager_input_streaming": True}},
        {"name": "B", "input_schema": _EMPTY_SCHEMA, "custom": {"defer_loading": True}},
        {"name": "C", "input_schema": _EMPTY_SCHEMA, "custom": {"defer_loading": True, "eager_input_streaming": True}},
        {"name": "D", "input_schema": _EMPTY_SCHEMA},
    ]
    optional_params: Final[dict[str, object]] = {"max_tokens": 50, "tools": tools}

    request: Final = config_class().transform_anthropic_messages_request(
        model="claude-haiku-5-5",
        messages=[{"role": "user", "content": "Hi"}],
        anthropic_messages_optional_request_params=optional_params,
        litellm_params=GenericLiteLLMParams(drop_params=drop_params),
        headers={},
    )

    assert request["tools"] == [
        expected_eager_tool,
        {"name": "B", "input_schema": _EMPTY_SCHEMA, "defer_loading": True},
        {
            "name": "C",
            "input_schema": _EMPTY_SCHEMA,
            "defer_loading": True,
            **({} if drop_params else {"custom": {"eager_input_streaming": True}}),
        },
        {"name": "D", "input_schema": _EMPTY_SCHEMA},
    ]
    assert tools[0]["custom"] == {"eager_input_streaming": True}
    assert optional_params["tools"] is tools


@pytest.mark.parametrize(
    ("config", "model"),
    [
        (DeepSeekAnthropicMessagesConfig(), "deepseek-chat"),
        (MinimaxMessagesConfig(), "MiniMax-M2"),
        (AnthropicMessagesConfig(), "deepseek-chat"),
        (OpenAILikeAnthropicMessagesConfig(), "anthropic/claude-haiku-4.5"),
    ],
)
@pytest.mark.parametrize("drop_params", [True, False])
def test_messages_request_never_defers_tools_off_claude(
    config: AnthropicMessagesConfig, model: str, drop_params: bool
) -> None:
    wrapped_tool: Final[dict[str, object]] = {
        "name": "A",
        "input_schema": _EMPTY_SCHEMA,
        "custom": {"defer_loading": True},
    }

    request: Final = config.transform_anthropic_messages_request(
        model=model,
        messages=[{"role": "user", "content": "Hi"}],
        anthropic_messages_optional_request_params={"max_tokens": 50, "tools": [wrapped_tool]},
        litellm_params=GenericLiteLLMParams(drop_params=drop_params),
        headers={},
    )

    assert request["tools"] == [{"name": "A", "input_schema": _EMPTY_SCHEMA} if drop_params else wrapped_tool]


def test_minimax_validate_environment_never_attaches_anthropic_wif_credential(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Regression test: before the fix, an Anthropic-WIF-configured proxy would mint a real
    Anthropic federation token inside MiniMax's inherited validate_anthropic_messages_environment
    and send it as the Authorization header on the MiniMax-routed request. With no MiniMax
    credential of its own the deployment must fail closed on the missing key instead."""
    monkeypatch.setenv("ANTHROPIC_FEDERATION_RULE_ID", "fdrl_prod")
    monkeypatch.setenv("ANTHROPIC_ORGANIZATION_ID", "org-prod-uuid")
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_AUTH_TOKEN", raising=False)
    monkeypatch.delenv("MINIMAX_API_KEY", raising=False)
    token_file = write_token_file(tmp_path, "jwt-assertion-value")
    litellm_params = {"anthropic_identity_token_file": str(token_file)}

    with pytest.raises(litellm.AuthenticationError, match="Missing Anthropic API Key"):
        MinimaxMessagesConfig().validate_anthropic_messages_environment(
            headers={},
            model="MiniMax-M2.1",
            messages=[],
            optional_params={},
            litellm_params=litellm_params,
            api_key=None,
            api_base="https://api.minimax.io/anthropic",
        )


def test_tencent_validate_environment_never_attaches_anthropic_wif_credential(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ANTHROPIC_FEDERATION_RULE_ID", "fdrl_prod")
    monkeypatch.setenv("ANTHROPIC_ORGANIZATION_ID", "org-prod-uuid")
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_AUTH_TOKEN", raising=False)
    monkeypatch.delenv("TENCENT_API_KEY", raising=False)
    token_file = write_token_file(tmp_path, "jwt-assertion-value")
    litellm_params = {"anthropic_identity_token_file": str(token_file)}

    monkeypatch.setattr(litellm, "api_key", None)
    with pytest.raises(litellm.AuthenticationError, match="Missing Anthropic API Key"):
        TencentAnthropicMessagesConfig().validate_anthropic_messages_environment(
            headers={},
            model="deepseek-v4-pro",
            messages=[],
            optional_params={},
            litellm_params=litellm_params,
            api_key=None,
            api_base="https://tokenhub-intl.tencentcloudmaas.com",
        )


DANGEROUS_TOOL_USE_BETA: Final = "dangerous-tool-use-2026-09-03"
AUTO_MODE_SAFEGUARDS: Final = [
    {"type": "dangerous_tool_use", "classifier_context": {"v": 1, "permission_mode": "auto"}}
]


def _classifier_configs() -> tuple[AnthropicMessagesConfig, ...]:
    from litellm.llms.azure_ai.anthropic.messages_transformation import AzureAnthropicMessagesConfig
    from litellm.llms.databricks.messages.transformation import DatabricksAnthropicMessagesConfig

    return (AnthropicMessagesConfig(), AzureAnthropicMessagesConfig(), DatabricksAnthropicMessagesConfig())


class _BetaMapRejectsTheClassifierConfig(AnthropicMessagesConfig):
    @property
    def custom_llm_provider(self) -> str | None:
        return "bedrock_converse"


def _no_classifier_configs() -> tuple[AnthropicMessagesConfig, ...]:
    from litellm.llms.openai_like.json_loader import JSONProviderRegistry
    from litellm.llms.openai_like.messages.transformation import JSONProviderAnthropicMessagesConfig

    sail: Final = JSONProviderRegistry.get("sail")
    assert sail is not None
    return (JSONProviderAnthropicMessagesConfig(sail), _BetaMapRejectsTheClassifierConfig())


def _configs_that_forward_safeguards_as_sent() -> tuple[AnthropicMessagesConfig, ...]:
    from litellm.llms.deepseek.messages.transformation import DeepSeekAnthropicMessagesConfig
    from litellm.llms.github_copilot.messages.transformation import GithubCopilotAnthropicMessagesConfig
    from litellm.llms.openai_like.messages.transformation import OpenAILikeAnthropicMessagesConfig

    return (
        DeepSeekAnthropicMessagesConfig(),
        GithubCopilotAnthropicMessagesConfig(),
        MinimaxMessagesConfig(),
        OpenAILikeAnthropicMessagesConfig(),
    )


def _safeguards_request(config: AnthropicMessagesConfig, litellm_params: GenericLiteLLMParams | None = None) -> dict:
    return config.transform_anthropic_messages_request(
        model="claude-sonnet-4-6",
        messages=[{"role": "user", "content": "Use the Bash tool to run: echo hello"}],
        anthropic_messages_optional_request_params={"max_tokens": 64, "safeguards": list(AUTO_MODE_SAFEGUARDS)},
        litellm_params=litellm_params or GenericLiteLLMParams(),
        headers={},
    )


def _beta_header(config: AnthropicMessagesConfig, client_beta: str) -> dict:
    return config._update_headers_with_anthropic_beta(
        headers={"anthropic-beta": client_beta}, optional_params={}, messages=[]
    )


def _derived_beta_header(config: AnthropicMessagesConfig) -> dict:
    return config._update_headers_with_anthropic_beta(
        headers={}, optional_params={"safeguards": list(AUTO_MODE_SAFEGUARDS)}, messages=[]
    )


_COMPACT_EDIT_BETA: Final = ANTHROPIC_BETA_HEADER_VALUES.COMPACT_2026_01_12.value
_CLEARING_EDIT_BETA: Final = ANTHROPIC_BETA_HEADER_VALUES.CONTEXT_MANAGEMENT_2025_06_27.value


@pytest.mark.parametrize(
    ("context_management", "betas"),
    (
        pytest.param({"edits": [{"type": "compact_20260112"}]}, {_COMPACT_EDIT_BETA}, id="compact"),
        pytest.param({"edits": [{"type": "clear_tool_uses_20250919"}]}, {_CLEARING_EDIT_BETA}, id="clearing"),
        pytest.param(
            {"edits": [{"type": "compact_20260112"}, {"type": "clear_thinking_20251015"}]},
            {_COMPACT_EDIT_BETA, _CLEARING_EDIT_BETA},
            id="both",
        ),
        pytest.param(
            [{"type": "compaction", "compact_threshold": 150000}], {_COMPACT_EDIT_BETA}, id="openai_list_form"
        ),
    ),
)
def test_context_management_edits_add_the_beta_each_edit_needs(
    context_management: JsonValue, betas: set[str], local_beta_headers_config: None
) -> None:
    headers: Final = AnthropicMessagesConfig()._update_headers_with_anthropic_beta(
        headers={}, optional_params={"context_management": context_management}, messages=[]
    )

    assert set(headers["anthropic-beta"].split(",")) == betas


_UNMAPPABLE_LIST_FORM: Final = [{"type": "clear_tool_uses_20250919"}]


@pytest.mark.parametrize("config_class", [AnthropicMessagesConfig, VertexAIPartnerModelsAnthropicMessagesConfig])
@pytest.mark.parametrize(
    ("context_management", "drop_params", "forwarded"),
    (
        pytest.param(_UNMAPPABLE_LIST_FORM, True, None, id="unmappable_dropped_under_drop_params"),
        pytest.param(_UNMAPPABLE_LIST_FORM, False, _UNMAPPABLE_LIST_FORM, id="unmappable_kept_for_the_provider_400"),
        pytest.param(
            [{"type": "compaction"}],
            True,
            {"edits": [{"type": "compact_20260112"}]},
            id="mappable_still_mapped_under_drop_params",
        ),
    ),
)
def test_context_management_the_list_form_cannot_map_is_dropped_only_under_drop_params(
    config_class: type[AnthropicMessagesConfig], context_management: JsonValue, drop_params: bool, forwarded: JsonValue
) -> None:
    request: Final = config_class().transform_anthropic_messages_request(
        model="claude-haiku-5-5",
        messages=[{"role": "user", "content": "Hi"}],
        anthropic_messages_optional_request_params={"max_tokens": 50, "context_management": context_management},
        litellm_params=GenericLiteLLMParams(drop_params=drop_params),
        headers={},
    )

    assert request.get("context_management") == forwarded


@pytest.mark.parametrize("config", _classifier_configs(), ids=type)
def test_routes_whose_platform_runs_the_classifier_keep_safeguards_and_the_beta(
    config: AnthropicMessagesConfig, local_beta_headers_config: None
) -> None:
    """Claude Code's auto mode sends `safeguards` with dangerous-tool-use-2026-09-03 and reads
    `safeguard_results` back. Anthropic, Azure AI Foundry, and Databricks serving endpoints
    honour the pair (probed live 2026-10-12), so both halves must reach them unchanged."""
    assert _safeguards_request(config)["safeguards"] == AUTO_MODE_SAFEGUARDS
    assert _beta_header(config, DANGEROUS_TOOL_USE_BETA)["anthropic-beta"] == DANGEROUS_TOOL_USE_BETA
    assert _derived_beta_header(config)["anthropic-beta"] == DANGEROUS_TOOL_USE_BETA


@pytest.mark.parametrize("config", _configs_that_forward_safeguards_as_sent(), ids=type)
def test_unjudged_routes_forward_safeguards_and_the_beta_as_sent(
    config: AnthropicMessagesConfig, local_beta_headers_config: None
) -> None:
    """A platform the beta header map has no column for, or a deployment the operator opted into
    /v1/messages passthrough, was never judged, so the request reaches it the way the caller
    sent it, as it did before the pair could be dropped."""
    assert _safeguards_request(config)["safeguards"] == AUTO_MODE_SAFEGUARDS
    assert _beta_header(config, DANGEROUS_TOOL_USE_BETA)["anthropic-beta"] == DANGEROUS_TOOL_USE_BETA
    assert _derived_beta_header(config)["anthropic-beta"] == DANGEROUS_TOOL_USE_BETA


_CLASSIFIER_SETTINGS: Final = {"safeguards_classifier_model": "classifier"}


@pytest.mark.parametrize("config", _no_classifier_configs(), ids=type)
@pytest.mark.parametrize(
    ("litellm_params", "global_drop_params", "general_settings", "forwarded"),
    (
        pytest.param(GenericLiteLLMParams(), False, {}, AUTO_MODE_SAFEGUARDS, id="as_sent"),
        pytest.param(GenericLiteLLMParams(drop_params=True), False, {}, None, id="deployment_drop_params"),
        pytest.param(GenericLiteLLMParams(), True, {}, None, id="global_drop_params"),
        pytest.param(GenericLiteLLMParams(), False, _CLASSIFIER_SETTINGS, None, id="proxy_classifier"),
    ),
)
def test_a_route_without_the_classifier_drops_safeguards_only_under_drop_params_or_the_proxy_classifier(
    config: AnthropicMessagesConfig,
    litellm_params: GenericLiteLLMParams,
    global_drop_params: bool,
    general_settings: Mapping[str, str],
    forwarded: list[dict] | None,
    monkeypatch: pytest.MonkeyPatch,
    local_beta_headers_config: None,
) -> None:
    """A platform without the classifier answers 400 to `safeguards`, which is how litellm treats any
    unsupported param: dropped under drop_params, forwarded as sent without it. The proxy's own
    classifier answers in the platform's place, so the field is dropped then too."""
    monkeypatch.setattr(litellm, "drop_params", global_drop_params)
    with patch("litellm.proxy.proxy_server.general_settings", general_settings):
        request: Final = _safeguards_request(config, litellm_params)
    assert request.get("safeguards") == forwarded


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("drop_params", "forwarded", "forwarded_beta"),
    (
        pytest.param(False, AUTO_MODE_SAFEGUARDS, f"context-1m-2025-08-07,{DANGEROUS_TOOL_USE_BETA}", id="as_sent"),
        pytest.param(True, None, "context-1m-2025-08-07", id="drop_params"),
    ),
)
async def test_a_json_provider_gets_safeguards_and_the_beta_together_unless_drop_params_drops_both(
    drop_params: bool, forwarded: list[dict] | None, forwarded_beta: str, local_beta_headers_config: None
) -> None:
    """JSON-configured OpenAI-compatible providers forward every beta header untouched, so under
    drop_params the request transform itself drops the beta along with the field."""
    import json

    import httpx

    from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler

    received: Final[list[httpx.Request]] = []  # mutable-ok: the fake platform records what litellm sent

    def platform_answers(request: httpx.Request) -> httpx.Response:
        received.append(request)
        return httpx.Response(
            status_code=200,
            headers={"content-type": "application/json"},
            json={
                "id": "msg_01",
                "type": "message",
                "role": "assistant",
                "model": "claude-sonnet-4-6",
                "content": [{"type": "text", "text": "hello"}],
                "stop_reason": "end_turn",
                "stop_sequence": None,
                "usage": {"input_tokens": 12, "output_tokens": 6},
            },
            request=request,
        )

    upstream: Final = AsyncHTTPHandler(transport=httpx.MockTransport(platform_answers))
    try:
        response = await litellm.anthropic.messages.acreate(
            max_tokens=64,
            messages=[{"role": "user", "content": "Use the Bash tool to run: echo hello"}],
            model="sail/claude-sonnet-4-6",
            api_key="test-api-key",
            api_base="https://sail.example.test/v1",
            safeguards=list(AUTO_MODE_SAFEGUARDS),
            extra_headers={"anthropic-beta": f"context-1m-2025-08-07,{DANGEROUS_TOOL_USE_BETA}"},
            drop_params=drop_params,
            client=upstream,
        )
    finally:
        await upstream.close()

    assert len(received) == 1
    sent: Final = received[0]
    assert json.loads(sent.content).get("safeguards") == forwarded
    assert sent.headers["anthropic-beta"] == forwarded_beta
    assert "safeguard_results" not in response
    assert response["content"][0]["text"] == "hello"


@pytest.mark.parametrize(
    ("drop_params", "expected_tool_result_content"),
    [
        (True, [{"type": "text", "text": "sunny"}]),
        (None, [{"type": "text", "text": 5}, {"type": "text", "text": "sunny"}]),
    ],
    ids=["drop_params", "no_drop_params"],
)
def test_drop_params_drops_a_non_string_tool_result_text_on_the_native_request(
    drop_params, expected_tool_result_content
):
    messages = [
        {"role": "user", "content": "What is the weather?"},
        {
            "role": "assistant",
            "content": [{"type": "tool_use", "id": "toolu_01", "name": "get_weather", "input": {}}],
        },
        {
            "role": "user",
            "content": [
                {
                    "type": "tool_result",
                    "tool_use_id": "toolu_01",
                    "content": [{"type": "text", "text": 5}, {"type": "text", "text": "sunny"}],
                }
            ],
        },
    ]

    request = AnthropicMessagesConfig().transform_anthropic_messages_request(
        model="claude-sonnet-4-5",
        messages=messages,
        anthropic_messages_optional_request_params={"max_tokens": 64},
        litellm_params=GenericLiteLLMParams(drop_params=drop_params),
        headers={},
    )

    assert request["messages"][2]["content"][0]["content"] == expected_tool_result_content


def test_drop_params_forwards_a_non_object_message_item_as_sent_on_the_native_request():
    tool_result_turn = {
        "role": "user",
        "content": [
            {
                "type": "tool_result",
                "tool_use_id": "toolu_01",
                "content": [{"type": "text", "text": None}, {"type": "text", "text": "sunny"}],
            }
        ],
    }

    request = AnthropicMessagesConfig().transform_anthropic_messages_request(
        model="claude-sonnet-4-5",
        messages=[{"role": "user", "content": "What is the weather?"}, 7, tool_result_turn],
        anthropic_messages_optional_request_params={"max_tokens": 64},
        litellm_params=GenericLiteLLMParams(drop_params=True),
        headers={},
    )

    assert request["messages"][1] == 7
    assert request["messages"][2]["content"][0]["content"] == [{"type": "text", "text": "sunny"}]


def test_native_response_keeps_input_transformations() -> None:
    input_transformations: Final[list[JsonValue]] = [{"type": "thinking_block_binding", "count": 2}]
    upstream: Final[dict[str, JsonValue]] = {
        "id": "msg_test",
        "type": "message",
        "role": "assistant",
        "model": "claude-sonnet-4-6",
        "content": [{"type": "text", "text": "ok"}],
        "stop_reason": "end_turn",
        "stop_sequence": None,
        "usage": {"input_tokens": 19, "output_tokens": 42},
        "input_transformations": input_transformations,
    }
    logging_obj: Final = Logging(
        model="claude-sonnet-4-6",
        messages=[],
        stream=False,
        call_type="anthropic_messages",
        start_time=datetime(2026, 1, 1, tzinfo=timezone.utc),
        litellm_call_id="test-call",
        function_id="test-function",
    )

    response: Final = AnthropicMessagesConfig().transform_anthropic_messages_response(
        model="claude-sonnet-4-6", raw_response=httpx.Response(200, json=upstream), logging_obj=logging_obj
    )

    assert response["input_transformations"] == input_transformations


BINDING_AND_DISPLAY_BETAS: Final = "thinking-binding-controls-2026-08-01,thinking-display-updates-2026-08-18"


def test_messages_headers_add_the_binding_beta_when_thinking_carries_block_binding() -> None:
    headers: Final = AnthropicMessagesConfig()._update_headers_with_anthropic_beta(
        headers={},
        optional_params={"thinking": {"type": "adaptive", "block_binding": {"prefix_mismatch_behavior": "error"}}},
        messages=[],
    )
    assert "thinking-binding-controls-2026-08-01" in headers["anthropic-beta"].split(",")


def test_messages_headers_add_no_binding_beta_without_block_binding() -> None:
    headers: Final = AnthropicMessagesConfig()._update_headers_with_anthropic_beta(
        headers={}, optional_params={"thinking": {"type": "adaptive"}}, messages=[]
    )
    assert "thinking-binding-controls-2026-08-01" not in headers.get("anthropic-beta", "")


def _bound_adaptive_request(headers: dict[str, str], drop_params: bool | None = True) -> dict[str, object]:
    thinking: Final = {
        "type": "adaptive",
        "block_binding": {"prefix_mismatch_behavior": "error"},
        "display": "updates",
    }
    optional_params: Final = {"max_tokens": 64, "thinking": thinking}
    request: Final = AnthropicMessagesConfig().transform_anthropic_messages_request(
        model="claude-opus-4-8",
        messages=[{"role": "user", "content": "hi"}],
        anthropic_messages_optional_request_params=optional_params,
        litellm_params=GenericLiteLLMParams(drop_params=drop_params),
        headers=headers,
    )
    assert thinking == {
        "type": "adaptive",
        "block_binding": {"prefix_mismatch_behavior": "error"},
        "display": "updates",
    }, "the caller's thinking dict must survive for a fallback leg"
    return request


def test_messages_request_keeps_beta_gated_thinking_fields_when_the_final_header_carries_the_betas() -> None:
    request: Final = _bound_adaptive_request({"anthropic-beta": BINDING_AND_DISPLAY_BETAS})
    assert request["thinking"] == {
        "type": "adaptive",
        "block_binding": {"prefix_mismatch_behavior": "error"},
        "display": "updates",
    }


def test_messages_request_drops_beta_gated_thinking_fields_the_final_header_does_not_carry(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level(logging.WARNING, logger="LiteLLM"):
        request: Final = _bound_adaptive_request({"anthropic-beta": "thinking-binding-controls-2026-08-01"})
    assert request["thinking"] == {"type": "adaptive", "block_binding": {"prefix_mismatch_behavior": "error"}}
    assert any("thinking.display=updates" in record.getMessage() for record in caplog.records)


def test_messages_request_sends_beta_gated_thinking_fields_as_is_without_drop_params(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)
    request: Final = _bound_adaptive_request({}, drop_params=None)
    assert request["thinking"] == {
        "type": "adaptive",
        "block_binding": {"prefix_mismatch_behavior": "error"},
        "display": "updates",
    }


def test_messages_request_drops_clear_at_from_a_mid_conversation_system_turn_without_its_beta() -> None:
    system_turn: Final = {"role": "system", "content": "be terse", "clear_at": "end_turn"}
    request: Final = AnthropicMessagesConfig().transform_anthropic_messages_request(
        model="claude-opus-4-8",
        messages=[{"role": "user", "content": "hi"}, system_turn, {"role": "user", "content": "go"}],
        anthropic_messages_optional_request_params={"max_tokens": 64},
        litellm_params=GenericLiteLLMParams(drop_params=True),
        headers={"anthropic-beta": "mid-conversation-system-2026-07-01"},
    )
    assert request["messages"][1] == {"role": "system", "content": "be terse"}
    assert system_turn == {"role": "system", "content": "be terse", "clear_at": "end_turn"}


def test_a_provider_without_a_beta_headers_row_forwards_beta_gated_fields_under_drop_params(
    local_beta_headers_config: None,
) -> None:
    thinking: Final = {"type": "enabled", "budget_tokens": 1024, "display": "updates"}
    request: Final = MinimaxMessagesConfig().transform_anthropic_messages_request(
        model="MiniMax-M2",
        messages=[
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "Hello"},
            {"role": "user", "content": "how are you"},
            {"role": "system", "content": "Answer in French", "output_config": {"effort": "low"}},
        ],
        anthropic_messages_optional_request_params={"max_tokens": 64, "thinking": dict(thinking)},
        litellm_params=GenericLiteLLMParams(drop_params=True),
        headers={},
    )
    assert request["thinking"] == thinking
    assert request["messages"][-1]["output_config"] == {"effort": "low"}


def test_a_first_party_messages_request_never_fetches_the_remote_beta_headers_config(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("LITELLM_LOCAL_ANTHROPIC_BETA_HEADERS", raising=False)
    monkeypatch.setattr(anthropic_beta_headers_manager, "_BETA_HEADERS_CONFIG", None)

    with respx.mock(assert_all_called=False) as router:
        remote_config: Final = router.get(litellm.anthropic_beta_headers_url).mock(
            return_value=httpx.Response(200, json={})
        )
        request: Final = AnthropicMessagesConfig().transform_anthropic_messages_request(
            model="claude-opus-4-8",
            messages=[
                {"role": "user", "content": "hi"},
                {"role": "system", "content": "be terse", "clear_at": "end_turn"},
                {"role": "user", "content": "go"},
            ],
            anthropic_messages_optional_request_params={"max_tokens": 64},
            litellm_params=GenericLiteLLMParams(drop_params=True),
            headers={},
        )

    assert request["messages"][1] == {"role": "system", "content": "be terse"}
    assert not remote_config.called


MESSAGE_THREADS_BETA: Final = "message-threads-2026-08-12"


@pytest.mark.parametrize(
    "thread",
    ({"type": "create"}, {"type": "continue", "previous_message_id": "msg_01previous"}),
    ids=("create", "continue"),
)
def test_messages_request_forwards_the_thread_field_to_anthropic(thread: dict[str, str]) -> None:
    request: Final = AnthropicMessagesConfig().transform_anthropic_messages_request(  # pyright: ignore[reportUnknownMemberType]  # bare-dict signature
        model="claude-opus-4-8",
        messages=[{"role": "user", "content": "what did I just say"}],
        anthropic_messages_optional_request_params={"max_tokens": 64, "thread": dict(thread)},
        litellm_params=GenericLiteLLMParams(),
        headers={},
    )
    assert request["thread"] == thread
    assert request["messages"] == [{"role": "user", "content": "what did I just say"}]


def test_messages_headers_add_the_message_threads_beta_next_to_the_callers_betas() -> None:
    headers: Final = AnthropicMessagesConfig()._update_headers_with_anthropic_beta(  # pyright: ignore[reportUnknownMemberType]  # bare-dict signature
        headers={"anthropic-beta": "context-1m-2025-08-07"},
        optional_params={"thread": {"type": "continue", "previous_message_id": "msg_01previous"}},
        messages=[],
    )
    assert headers["anthropic-beta"] == f"context-1m-2025-08-07,{MESSAGE_THREADS_BETA}"


def test_messages_headers_add_no_message_threads_beta_without_a_thread() -> None:
    headers: Final = AnthropicMessagesConfig()._update_headers_with_anthropic_beta(  # pyright: ignore[reportUnknownMemberType]  # bare-dict signature
        headers={}, optional_params={"max_tokens": 64}, messages=[]
    )
    assert MESSAGE_THREADS_BETA not in headers.get("anthropic-beta", "")  # pyright: ignore[reportUnknownMemberType]  # bare-dict result


RESUMPTION_BETA: Final = "resumption-2026-10-08"
RESUMPTION_FIELDS: Final = (
    {"resumption": {"type": "enabled"}},
    {"server_timeout_minutes": 30},
    {"resumption": {"type": "enabled"}, "server_timeout_minutes": 30},
)


@pytest.mark.parametrize("fields", RESUMPTION_FIELDS, ids=("resumption", "server_timeout_minutes", "both"))
def test_messages_request_forwards_the_resumption_fields_to_anthropic(fields: dict[str, object]) -> None:
    config: Final = AnthropicMessagesConfig()
    assert set(fields) <= set(config.get_supported_anthropic_messages_params("claude-opus-4-8"))
    request: Final = config.transform_anthropic_messages_request(  # pyright: ignore[reportUnknownMemberType]  # bare-dict signature
        model="claude-opus-4-8",
        messages=[{"role": "user", "content": "keep going"}],
        anthropic_messages_optional_request_params={"max_tokens": 64, **fields},
        litellm_params=GenericLiteLLMParams(),
        headers={},
    )
    assert {key: request[key] for key in fields} == fields  # pyright: ignore[reportUnknownVariableType]  # bare-dict result


def _databricks_messages_config() -> AnthropicMessagesConfig:
    from litellm.llms.databricks.messages.transformation import DatabricksAnthropicMessagesConfig

    return DatabricksAnthropicMessagesConfig()


@pytest.mark.parametrize(
    "config",
    (_databricks_messages_config(), DeepSeekAnthropicMessagesConfig()),
    ids=("databricks", "deepseek"),
)
def test_messages_request_drops_the_resumption_fields_where_the_beta_map_has_no_cell(
    config: AnthropicMessagesConfig,
) -> None:
    request: Final = config.transform_anthropic_messages_request(  # pyright: ignore[reportUnknownMemberType]  # bare-dict signature
        model="claude-opus-4-8",
        messages=[{"role": "user", "content": "keep going"}],
        anthropic_messages_optional_request_params={
            "max_tokens": 64,
            "resumption": {"type": "enabled"},
            "server_timeout_minutes": 30,
        },
        litellm_params=GenericLiteLLMParams(),
        headers={},
    )
    assert {"resumption", "server_timeout_minutes"}.isdisjoint(request)


@pytest.mark.parametrize(
    ("config", "provider", "model"),
    (
        (VertexAIPartnerModelsAnthropicMessagesConfig(), "vertex_ai", "claude-haiku-5-5"),  # pyright: ignore[reportUnknownArgumentType]  # the Vertex config module is untyped
        (AzureAnthropicMessagesConfig(), "azure_ai", "claude-sonnet-5-5"),
        (BedrockMantleAnthropicMessagesConfig(), "bedrock_mantle", "anthropic.claude-sonnet-5"),
    ),
    ids=("vertex_ai", "azure_ai", "bedrock_mantle"),
)
@pytest.mark.parametrize("fields", RESUMPTION_FIELDS, ids=("resumption", "server_timeout_minutes", "both"))
def test_messages_request_keeps_the_resumption_fields_and_header_beta_on_hosts_that_serve_it(
    local_beta_headers_config: None,
    config: AnthropicMessagesConfig,
    provider: str,
    model: str,
    fields: dict[str, object],
) -> None:
    headers: Final = config._update_headers_with_anthropic_beta(  # pyright: ignore[reportUnknownMemberType]  # bare-dict signature
        headers={}, optional_params=dict(fields), custom_llm_provider=provider, messages=[]
    )
    request: Final = config.transform_anthropic_messages_request(  # pyright: ignore[reportUnknownMemberType]  # bare-dict signature
        model=model,
        messages=[{"role": "user", "content": "keep going"}],
        anthropic_messages_optional_request_params={"max_tokens": 64, **fields},
        litellm_params=GenericLiteLLMParams(),
        headers=dict(headers),  # pyright: ignore[reportUnknownArgumentType]  # bare-dict result
    )

    assert RESUMPTION_BETA in headers["anthropic-beta"].split(",")  # pyright: ignore[reportUnknownMemberType]  # bare-dict result
    assert {key: request.get(key) for key in fields} == fields  # pyright: ignore[reportUnknownMemberType]  # bare-dict result


@pytest.mark.parametrize("fields", RESUMPTION_FIELDS, ids=("resumption", "server_timeout_minutes", "both"))
def test_bedrock_invoke_messages_request_keeps_the_resumption_fields_with_the_body_beta(
    local_model_cost_map: None, local_beta_headers_config: None, fields: dict[str, object]
) -> None:
    request: Final = AmazonAnthropicClaudeMessagesConfig().transform_anthropic_messages_request(  # pyright: ignore[reportUnknownMemberType]  # bare-dict signature
        model="us.anthropic.claude-haiku-5-5",
        messages=[{"role": "user", "content": "keep going"}],
        anthropic_messages_optional_request_params={"max_tokens": 64, **fields},
        litellm_params=GenericLiteLLMParams(),
        headers={},
    )

    assert RESUMPTION_BETA in request["anthropic_beta"]  # pyright: ignore[reportOperatorIssue]  # bare-dict result
    assert {key: request.get(key) for key in fields} == fields


@pytest.mark.parametrize(
    ("config", "provider", "model"),
    (
        (AzureAnthropicMessagesConfig(), "azure_ai", "claude-sonnet-5-5"),
        (BedrockMantleAnthropicMessagesConfig(), "bedrock_mantle", "anthropic.claude-sonnet-5"),
    ),
    ids=("azure_ai", "bedrock_mantle"),
)
def test_messages_request_drops_the_resumption_fields_when_the_loaded_beta_map_stops_forwarding_the_beta(
    monkeypatch: pytest.MonkeyPatch, config: AnthropicMessagesConfig, provider: str, model: str
) -> None:
    bundled: Final = anthropic_beta_headers_manager.GetAnthropicBetaHeadersConfig.load_local_beta_headers_config()
    older_map: Final = {**bundled, provider: {**bundled[provider], RESUMPTION_BETA: None}}
    monkeypatch.setattr(anthropic_beta_headers_manager, "_BETA_HEADERS_CONFIG", older_map)

    request: Final = config.transform_anthropic_messages_request(  # pyright: ignore[reportUnknownMemberType]  # bare-dict signature
        model=model,
        messages=[{"role": "user", "content": "keep going"}],
        anthropic_messages_optional_request_params={
            "max_tokens": 64,
            "resumption": {"type": "enabled"},
            "server_timeout_minutes": 30,
        },
        litellm_params=GenericLiteLLMParams(),
        headers={"anthropic-beta": RESUMPTION_BETA},
    )

    assert {"resumption", "server_timeout_minutes"}.isdisjoint(request)
    assert RESUMPTION_BETA not in (request.get("anthropic_beta") or ())  # pyright: ignore[reportUnknownMemberType, reportUnknownArgumentType]  # bare-dict result


@pytest.mark.parametrize(
    ("model", "model_info", "served"),
    (
        ("us.anthropic.claude-haiku-5-5", None, True),
        ("us.anthropic.claude-sonnet-5-6", None, False),
        ("us.anthropic.claude-haiku-5-5", {"bedrock_supports_resumption": False}, False),
        ("us.anthropic.claude-sonnet-5-6", {"bedrock_supports_resumption": True}, True),
    ),
    ids=("flagged_model", "unflagged_model", "deployment_turns_it_off", "deployment_turns_it_on"),
)
@pytest.mark.parametrize(
    ("fields", "client_betas"),
    (({"resumption": {"type": "enabled"}, "server_timeout_minutes": 30}, ""), ({}, RESUMPTION_BETA)),
    ids=("fields", "client_header_only"),
)
def test_bedrock_invoke_forwards_resumption_only_on_models_that_serve_it(
    local_model_cost_map: None,
    local_beta_headers_config: None,
    model: str,
    model_info: dict[str, object] | None,
    served: bool,
    fields: dict[str, object],
    client_betas: str,
) -> None:
    request: Final = AmazonAnthropicClaudeMessagesConfig().transform_anthropic_messages_request(  # pyright: ignore[reportUnknownMemberType]  # bare-dict signature
        model=model,
        messages=[{"role": "user", "content": "keep going"}],
        anthropic_messages_optional_request_params={"max_tokens": 64, **fields},
        litellm_params=GenericLiteLLMParams(model_info=model_info),
        headers={"anthropic-beta": client_betas} if client_betas else {},
    )

    assert (RESUMPTION_BETA in (request.get("anthropic_beta") or ())) is served  # pyright: ignore[reportUnknownMemberType, reportUnknownArgumentType]  # bare-dict result
    assert {key: request.get(key) for key in fields} == (fields if served else dict.fromkeys(fields))  # pyright: ignore[reportUnknownMemberType]  # bare-dict result


@pytest.mark.parametrize(
    ("model", "aws_region_name"),
    (
        ("us-gov.anthropic.claude-sonnet-4-5-20250929-v1:0", None),
        ("us-gov-west-1/anthropic.claude-sonnet-4-5-20250929-v1:0", None),
        ("anthropic.claude-sonnet-4-5-20250929-v1:0", "us-gov-west-1"),
    ),
    ids=("gov_profile", "gov_region_path", "gov_region_param"),
)
def test_bedrock_invoke_never_forwards_resumption_to_govcloud(
    local_model_cost_map: None, local_beta_headers_config: None, model: str, aws_region_name: str | None
) -> None:
    request: Final = AmazonAnthropicClaudeMessagesConfig().transform_anthropic_messages_request(  # pyright: ignore[reportUnknownMemberType]  # bare-dict signature
        model=model,
        messages=[{"role": "user", "content": "keep going"}],
        anthropic_messages_optional_request_params={"max_tokens": 64, "resumption": {"type": "enabled"}},
        litellm_params=GenericLiteLLMParams(aws_region_name=aws_region_name),
        headers={"anthropic-beta": RESUMPTION_BETA},
    )

    assert RESUMPTION_BETA not in (request.get("anthropic_beta") or ())  # pyright: ignore[reportUnknownMemberType, reportUnknownArgumentType]  # bare-dict result
    assert "resumption" not in request


def test_messages_request_params_keep_the_resumption_fields_from_the_body() -> None:
    requested: Final = AnthropicMessagesRequestUtils.get_requested_anthropic_messages_optional_param(
        {"max_tokens": 64, "resumption": {"type": "enabled"}, "server_timeout_minutes": 30, "not_a_param": 1}
    )
    assert requested["resumption"] == {"type": "enabled"}
    assert requested["server_timeout_minutes"] == 30
    assert "not_a_param" not in requested


@pytest.mark.parametrize("fields", RESUMPTION_FIELDS, ids=("resumption", "server_timeout_minutes", "both"))
def test_messages_headers_add_the_resumption_beta_next_to_the_callers_betas(fields: dict[str, object]) -> None:
    headers: Final = AnthropicMessagesConfig()._update_headers_with_anthropic_beta(  # pyright: ignore[reportUnknownMemberType]  # bare-dict signature
        headers={"anthropic-beta": "context-1m-2025-08-07"}, optional_params=dict(fields), messages=[]
    )
    assert headers["anthropic-beta"] == f"context-1m-2025-08-07,{RESUMPTION_BETA}"


def test_messages_headers_add_no_resumption_beta_without_the_resumption_fields() -> None:
    headers: Final = AnthropicMessagesConfig()._update_headers_with_anthropic_beta(  # pyright: ignore[reportUnknownMemberType]  # bare-dict signature
        headers={}, optional_params={"max_tokens": 64}, messages=[]
    )
    assert RESUMPTION_BETA not in headers.get("anthropic-beta", "")  # pyright: ignore[reportUnknownMemberType]  # bare-dict result


@pytest.mark.parametrize("provider", ("bedrock_converse", "databricks"))
def test_messages_headers_add_no_resumption_beta_where_the_beta_map_has_no_cell(provider: str) -> None:
    headers: Final = AnthropicMessagesConfig()._update_headers_with_anthropic_beta(  # pyright: ignore[reportUnknownMemberType]  # bare-dict signature
        headers={},
        optional_params={"server_timeout_minutes": 30},
        custom_llm_provider=provider,
        messages=[],
    )
    assert RESUMPTION_BETA not in headers.get("anthropic-beta", "")  # pyright: ignore[reportUnknownMemberType]  # bare-dict result


TOOL_SEARCH_TOOLS: Final = (
    {"type": "tool_search_tool_regex_20251119", "name": "tool_search_tool_regex"},
    {"type": "advisor_20260301", "name": "advisor", "model": "claude-opus-4-8"},
)
TURN_WITH_OUTPUT_CONFIG: Final = (
    {"role": "user", "content": "be brief", "output_config": {"effort": "low"}},
    {
        "role": "system",
        "content": [{"type": "tool_addition", "tool": {"type": "tool_reference", "tool_name": "lookup_record"}}],
    },
)


def test_a_thread_create_turn_takes_betas_from_its_tools_and_messages() -> None:
    headers: Final = AnthropicMessagesConfig()._update_headers_with_anthropic_beta(  # pyright: ignore[reportUnknownMemberType]  # bare-dict signature
        headers={"anthropic-beta": "context-1m-2025-08-07"},
        optional_params={"thread": {"type": "create"}, "system": "be terse", "tools": list(TOOL_SEARCH_TOOLS)},
        messages=list(TURN_WITH_OUTPUT_CONFIG),
    )
    assert set(headers["anthropic-beta"].split(",")) == {  # pyright: ignore[reportUnknownMemberType, reportUnknownArgumentType]  # bare-dict result
        "context-1m-2025-08-07",
        MESSAGE_THREADS_BETA,
        get_tool_search_beta_header("anthropic"),
        "advisor-tool-2026-03-01",
        "per-turn-control-2026-07-01",
        "mid-conversation-tool-changes-2026-07-01",
    }


def test_a_thread_continue_turn_takes_no_betas_from_its_new_messages() -> None:
    headers: Final = AnthropicMessagesConfig()._update_headers_with_anthropic_beta(  # pyright: ignore[reportUnknownMemberType]  # bare-dict signature
        headers={"anthropic-beta": "context-1m-2025-08-07"},
        optional_params={"thread": {"type": "continue", "previous_message_id": "msg_01p"}},
        messages=list(TURN_WITH_OUTPUT_CONFIG),
    )
    assert headers["anthropic-beta"] == f"context-1m-2025-08-07,{MESSAGE_THREADS_BETA}"


def test_a_request_without_a_thread_still_takes_betas_from_its_tools_and_messages() -> None:
    headers: Final = AnthropicMessagesConfig()._update_headers_with_anthropic_beta(  # pyright: ignore[reportUnknownMemberType]  # bare-dict signature
        headers={}, optional_params={"tools": list(TOOL_SEARCH_TOOLS)}, messages=list(TURN_WITH_OUTPUT_CONFIG)
    )
    assert set(headers["anthropic-beta"].split(",")) >= {  # pyright: ignore[reportUnknownMemberType, reportUnknownArgumentType]  # bare-dict result
        get_tool_search_beta_header("anthropic"),
        "advisor-tool-2026-03-01",
        "per-turn-control-2026-07-01",
        "mid-conversation-tool-changes-2026-07-01",
    }


def _advisor_turn() -> list[dict[str, object]]:
    return [
        {
            "role": "assistant",
            "content": [
                {"type": "server_tool_use", "id": "srvtoolu_01", "name": "advisor", "input": {}},
                {
                    "type": "advisor_tool_result",
                    "tool_use_id": "srvtoolu_01",
                    "content": [{"type": "text", "text": "ok"}],
                },
                {"type": "text", "text": "done"},
            ],
        },
        {"role": "user", "content": "and now?"},
    ]


def test_a_thread_continue_turn_keeps_advisor_blocks_the_stored_tools_still_explain() -> None:
    request: Final = AnthropicMessagesConfig().transform_anthropic_messages_request(  # pyright: ignore[reportUnknownMemberType]  # bare-dict signature
        model="claude-opus-4-8",
        messages=_advisor_turn(),
        anthropic_messages_optional_request_params={
            "max_tokens": 64,
            "thread": {"type": "continue", "previous_message_id": "msg_01previous"},
        },
        litellm_params=GenericLiteLLMParams(),
        headers={},
    )
    assert request["messages"][0]["content"] == _advisor_turn()[0]["content"]


def test_a_request_without_a_thread_still_strips_advisor_blocks_when_the_tool_is_absent() -> None:
    request: Final = AnthropicMessagesConfig().transform_anthropic_messages_request(  # pyright: ignore[reportUnknownMemberType]  # bare-dict signature
        model="claude-opus-4-8",
        messages=_advisor_turn(),
        anthropic_messages_optional_request_params={"max_tokens": 64},
        litellm_params=GenericLiteLLMParams(),
        headers={},
    )
    assert request["messages"][0]["content"] == [{"type": "text", "text": "done"}]


_LIST_ID_ADVISOR_TURN: Final = (
    {"type": "server_tool_use", "id": "srvtoolu_01", "name": "advisor", "input": {}},
    {"type": "advisor_tool_result", "tool_use_id": ["srvtoolu_01"], "content": "ok"},
    {"type": "text", "text": "done"},
)


@pytest.mark.parametrize(
    ("drop_params", "expected", "warned"),
    [
        pytest.param(None, list(_LIST_ID_ADVISOR_TURN[1:]), [], id="kept-for-the-provider"),
        pytest.param(
            True,
            [{"type": "text", "text": "done"}],
            [DROP_UNPAIRED_ADVISOR_BLOCKS_WARNING % (1, "claude-opus-4-8")],
            id="dropped-under-drop-params",
        ),
    ],
)
def test_an_advisor_block_with_a_list_id_is_dropped_only_under_drop_params(
    caplog: pytest.LogCaptureFixture, drop_params: bool | None, expected: list[dict[str, object]], warned: list[str]
) -> None:
    with caplog.at_level(logging.WARNING, logger="LiteLLM"):
        request: Final = AnthropicMessagesConfig().transform_anthropic_messages_request(  # pyright: ignore[reportUnknownMemberType]  # bare-dict signature
            model="claude-opus-4-8",
            messages=[
                {"role": "assistant", "content": list(_LIST_ID_ADVISOR_TURN)},
                {"role": "user", "content": "and now?"},
            ],
            anthropic_messages_optional_request_params={"max_tokens": 64},
            litellm_params=GenericLiteLLMParams(drop_params=drop_params),
            headers={},
        )

    warnings: Final = [record.getMessage() for record in caplog.records if "advisor block" in record.getMessage()]
    assert (request["messages"][0]["content"], warnings) == (expected, warned)


@pytest.mark.parametrize(
    "model, expected",
    [
        ("claude-sonnet-5", {"type": "disabled"}),
        ("claude-haiku-4-5", None),
        ("claude-sonnet-5-5", {"type": "between_tools"}),
    ],
)
@pytest.mark.parametrize("drop_params", [False, True])
def test_none_disables_only_optional_default_thinking(
    model: str, expected: dict[str, str] | None, drop_params: bool
) -> None:
    params: Final[dict[str, object]] = {"reasoning_effort": "none", "output_config": {"effort": "high"}}
    AnthropicMessagesConfig()._translate_reasoning_effort_to_anthropic(model, params, 1024, "anthropic", drop_params)
    assert params == ({"thinking": expected} if expected is not None else {})


@pytest.mark.parametrize("drop_params", [False, True])
def test_always_on_none_requires_drop_params(drop_params: bool) -> None:
    params: Final[dict[str, object]] = {"reasoning_effort": "none"}
    if not drop_params:
        with pytest.raises(AnthropicError, match=r"cannot disable thinking.*drop_params") as error:
            AnthropicMessagesConfig()._translate_reasoning_effort_to_anthropic(
                "claude-fable-5-1", params, 1024, "anthropic", drop_params
            )
        assert error.value.status_code == 400
        return
    AnthropicMessagesConfig()._translate_reasoning_effort_to_anthropic(
        "claude-fable-5-1", params, 1024, "anthropic", drop_params
    )
    assert params == {}


_SAMPLING_PARAMS: Final[dict[str, object]] = {"temperature": 1, "top_p": 0.9, "top_k": 40}
_CLAUDE_ROUTES_ON_ANTHROPIC_API_VERSIONS: Final = (
    pytest.param(AnthropicMessagesConfig, "claude-sonnet-4-6", id="anthropic"),
    pytest.param(AzureAnthropicMessagesConfig, "claude-sonnet-4-6", id="azure_ai"),
)


def _request_with_sampling_params(
    config: AnthropicMessagesConfig, model: str, version: str, drop_params: bool, api_base: str | None = None
) -> dict[str, object]:
    return config.transform_anthropic_messages_request(
        model=model,
        messages=[{"role": "user", "content": "Hi"}],
        anthropic_messages_optional_request_params={"max_tokens": 16, **_SAMPLING_PARAMS},
        litellm_params=GenericLiteLLMParams(drop_params=drop_params, api_base=api_base),
        headers={"Anthropic-Version": version},
    )


@pytest.mark.parametrize(("config_class", "model"), _CLAUDE_ROUTES_ON_ANTHROPIC_API_VERSIONS)
def test_a_claude_route_drops_sampling_params_under_drop_params_from_anthropic_version_2026_10_21(
    config_class: type[AnthropicMessagesConfig], model: str
) -> None:
    request: Final = _request_with_sampling_params(config_class(), model, "2026-10-21", drop_params=True)

    assert request.keys().isdisjoint(_SAMPLING_PARAMS)
    assert request["max_tokens"] == 16


@pytest.mark.parametrize(("config_class", "model"), _CLAUDE_ROUTES_ON_ANTHROPIC_API_VERSIONS)
def test_a_claude_route_answers_400_naming_the_sampling_params_under_anthropic_version_2026_10_21(
    config_class: type[AnthropicMessagesConfig], model: str
) -> None:
    with pytest.raises(litellm.UnsupportedParamsError) as raised:
        _request_with_sampling_params(config_class(), model, "2026-10-21", drop_params=False)

    assert raised.value.status_code == 400
    assert raised.value.message.startswith(
        f"litellm.UnsupportedParamsError: {model} does not support temperature=1. anthropic-version 2026-10-21 "
        "removed temperature, top_p and top_k."
    )


def test_a_later_dated_anthropic_version_also_drops_sampling_params() -> None:
    request: Final = _request_with_sampling_params(
        AnthropicMessagesConfig(), "claude-sonnet-4-6", "2027-01-15", drop_params=True
    )

    assert request.keys().isdisjoint(_SAMPLING_PARAMS)


@pytest.mark.parametrize(
    ("config_class", "model", "version"),
    [
        pytest.param(AnthropicMessagesConfig, "claude-sonnet-4-6", "2023-06-01", id="anthropic-2023-06-01"),
        pytest.param(AnthropicMessagesConfig, "claude-sonnet-4-6", "2026-10-20", id="anthropic-day-before"),
        pytest.param(AnthropicMessagesConfig, "claude-sonnet-4-6", "latest", id="anthropic-undated"),
        pytest.param(AzureAnthropicMessagesConfig, "claude-sonnet-4-6", "2023-06-01", id="azure_ai-2023-06-01"),
        pytest.param(
            AmazonAnthropicClaudeMessagesConfig,
            "anthropic.claude-sonnet-4-6",
            "2026-10-21",
            id="bedrock_invoke-sends-its-own-version",
        ),
        pytest.param(MinimaxMessagesConfig, "MiniMax-M2", "2026-10-21", id="non-anthropic-platform"),
    ],
)
def test_sampling_params_reach_an_upstream_whose_api_version_still_takes_them(
    config_class: type[AnthropicMessagesConfig], model: str, version: str
) -> None:
    request: Final = _request_with_sampling_params(config_class(), model, version, drop_params=False)

    assert {name: request.get(name) for name in _SAMPLING_PARAMS} == _SAMPLING_PARAMS


@pytest.mark.parametrize("drop_params", [True, False], ids=["drop_params", "no_drop_params"])
@pytest.mark.parametrize(
    ("config_class", "model", "api_base"),
    [
        pytest.param(
            AnthropicMessagesConfig, "deepseek-v4-flash", "https://api.deepseek.com/anthropic", id="anthropic-deepseek"
        ),
        pytest.param(AnthropicMessagesConfig, "MiniMax-M3", "https://api.minimax.io/anthropic", id="anthropic-minimax"),
        pytest.param(
            AnthropicMessagesConfig,
            "claude-sonnet-4-6",
            "https://api.anthropic.com.example/v1",
            id="anthropic-lookalike-host",
        ),
        pytest.param(
            OpenAILikeAnthropicMessagesConfig,
            "deepseek-v4-flash",
            "https://api.deepseek.com/anthropic",
            id="openai_like-passthrough",
        ),
    ],
)
def test_a_third_party_anthropic_api_base_receives_sampling_params_under_anthropic_version_2026_10_21(
    config_class: type[AnthropicMessagesConfig], model: str, api_base: str, drop_params: bool
) -> None:
    request: Final = _request_with_sampling_params(config_class(), model, "2026-10-21", drop_params, api_base)

    assert {name: request.get(name) for name in _SAMPLING_PARAMS} == _SAMPLING_PARAMS


@pytest.mark.parametrize("drop_params", [True, False], ids=["drop_params", "no_drop_params"])
@pytest.mark.parametrize("env_name", ["ANTHROPIC_API_BASE", "ANTHROPIC_BASE_URL"])
def test_a_third_party_anthropic_base_from_the_environment_receives_sampling_params_under_2026_10_21(
    monkeypatch: pytest.MonkeyPatch, env_name: str, drop_params: bool
) -> None:
    monkeypatch.setenv(env_name, "https://api.minimax.io/anthropic")

    request: Final = _request_with_sampling_params(AnthropicMessagesConfig(), "MiniMax-M3", "2026-10-21", drop_params)

    assert {name: request.get(name) for name in _SAMPLING_PARAMS} == _SAMPLING_PARAMS


@pytest.mark.parametrize(
    "api_base",
    [
        pytest.param("https://api.anthropic.com", id="anthropic"),
        pytest.param("https://API.Anthropic.com/v1/messages", id="anthropic-any-case"),
        pytest.param("https://team.services.ai.azure.com/anthropic", id="foundry"),
    ],
)
def test_anthropic_s_own_api_base_keeps_the_anthropic_version_2026_10_21_sampling_gate(api_base: str) -> None:
    dropped: Final = _request_with_sampling_params(
        AnthropicMessagesConfig(), "claude-sonnet-4-6", "2026-10-21", drop_params=True, api_base=api_base
    )
    assert dropped.keys().isdisjoint(_SAMPLING_PARAMS)

    with pytest.raises(litellm.UnsupportedParamsError, match=r"anthropic-version 2026-10-21 removed temperature"):
        _request_with_sampling_params(
            AnthropicMessagesConfig(), "claude-sonnet-4-6", "2026-10-21", drop_params=False, api_base=api_base
        )


def test_an_anthropic_base_from_the_environment_keeps_the_anthropic_version_2026_10_21_sampling_gate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "https://api.anthropic.com/")

    request: Final = _request_with_sampling_params(
        AnthropicMessagesConfig(), "claude-sonnet-4-6", "2026-10-21", drop_params=True
    )

    assert request.keys().isdisjoint(_SAMPLING_PARAMS)


ADVISOR_ROUTER_MODELS: Final = (
    {"model_name": "code/claude-opus-4-8", "litellm_params": {"model": "anthropic/claude-opus-4-8"}},
    {"model_name": "bare-opus", "litellm_params": {"model": "claude-opus-4-8"}},
    {"model_name": "wild/*", "litellm_params": {"model": "anthropic/*"}},
    {"model_name": "bedrock-opus", "litellm_params": {"model": "bedrock/us.anthropic.claude-opus-4-8"}},
    {"model_name": "mixed-opus", "litellm_params": {"model": "bedrock/us.anthropic.claude-opus-4-8"}},
    {"model_name": "mixed-opus", "litellm_params": {"model": "anthropic/claude-opus-4-8"}},
    {"model_name": "bare-mixed-opus", "litellm_params": {"model": "gpt-4o"}},
    {"model_name": "bare-mixed-opus", "litellm_params": {"model": "claude-opus-4-8"}},
    {"model_name": "bare-gpt", "litellm_params": {"model": "gpt-4o"}},
)


@pytest.mark.parametrize(
    ("advisor_model", "sent_model"),
    [
        ("code/claude-opus-4-8", "claude-opus-4-8"),
        ("opus-alias", "claude-opus-4-8"),
        ("bare-opus", "claude-opus-4-8"),
        ("wild/claude-opus-4-8", "claude-opus-4-8"),
        ("mixed-opus", "claude-opus-4-8"),
        ("bare-mixed-opus", "claude-opus-4-8"),
        ("bare-gpt", "bare-gpt"),
        ("bedrock-opus", "bedrock-opus"),
        ("claude-opus-4-8", "claude-opus-4-8"),
        ("claude-not-in-the-router", "claude-not-in-the-router"),
    ],
)
def test_an_advisor_tool_reaches_anthropic_with_the_model_its_proxy_model_group_serves(
    monkeypatch: pytest.MonkeyPatch, advisor_model: str, sent_model: str
) -> None:
    import litellm.proxy.proxy_server as proxy_server
    from litellm import Router

    monkeypatch.setattr(
        proxy_server,
        "llm_router",
        Router(model_list=list(ADVISOR_ROUTER_MODELS), model_group_alias={"opus-alias": "code/claude-opus-4-8"}),
    )
    lookup_tool: Final = {"name": "lookup_record", "input_schema": {"type": "object", "properties": {}}}
    advisor_tool: Final = {"type": "advisor_20260301", "name": "advisor", "model": advisor_model, "max_uses": 2}

    request: Final = AnthropicMessagesConfig().transform_anthropic_messages_request(
        model="claude-sonnet-5",
        messages=[{"role": "user", "content": "is 91 prime"}],
        anthropic_messages_optional_request_params={"max_tokens": 64, "tools": [lookup_tool, advisor_tool]},
        litellm_params=GenericLiteLLMParams(),
        headers={},
    )

    assert request["tools"] == [lookup_tool, {**advisor_tool, "model": sent_model}]
    assert advisor_tool["model"] == advisor_model, "the caller's tool must not be rewritten in place"


def test_an_advisor_tool_keeps_its_model_when_no_proxy_router_is_running(monkeypatch: pytest.MonkeyPatch) -> None:
    import litellm.proxy.proxy_server as proxy_server

    monkeypatch.setattr(proxy_server, "llm_router", None)
    advisor_tool: Final = {"type": "advisor_20260301", "name": "advisor", "model": "code/claude-opus-4-8"}

    request: Final = AnthropicMessagesConfig().transform_anthropic_messages_request(
        model="claude-sonnet-5",
        messages=[{"role": "user", "content": "is 91 prime"}],
        anthropic_messages_optional_request_params={"max_tokens": 64, "tools": [advisor_tool]},
        litellm_params=GenericLiteLLMParams(),
        headers={},
    )

    assert request["tools"] == [advisor_tool]


TEAM_ADVISOR_ROUTER_MODELS: Final = (
    {"model_name": "shared-advisor", "litellm_params": {"model": "anthropic/claude-opus-4-8"}},
    {
        "model_name": "model_name_team-a_1",
        "litellm_params": {"model": "anthropic/claude-opus-4-7"},
        "model_info": {"team_id": "team-a", "team_public_model_name": "team-advisor"},
    },
    {
        "model_name": "model_name_team-b_1",
        "litellm_params": {"model": "anthropic/claude-opus-4-6"},
        "model_info": {"team_id": "team-b", "team_public_model_name": "team-advisor"},
    },
    {
        "model_name": "model_name_team-a_2",
        "litellm_params": {"model": "anthropic/claude-opus-4-7"},
        "model_info": {"team_id": "team-a", "team_public_model_name": "shared-advisor"},
    },
    {
        "model_name": "model_name_team-b_2",
        "litellm_params": {"model": "anthropic/*"},
        "model_info": {"team_id": "team-b", "team_public_model_name": "team-wild/*"},
    },
    {"model_name": "both-wild/*", "litellm_params": {"model": "anthropic/*"}},
    {
        "model_name": "model_name_team-b_3",
        "litellm_params": {"model": "anthropic/claude-opus-4-6"},
        "model_info": {"team_id": "team-b", "team_public_model_name": "both-wild/*"},
    },
    {"model_name": "advisor-*", "litellm_params": {"model": "openai/*"}},
    {"model_name": "shadowed-*", "litellm_params": {"model": "anthropic/claude-sonnet-5"}},
    {"model_name": "shadowed-advisor", "litellm_params": {"model": "anthropic/claude-opus-4-8"}},
    {
        "model_name": "model_name_team-a_3",
        "litellm_params": {"model": "openai/gpt-4o"},
        "model_info": {"team_id": "team-a", "team_public_model_name": "shadowed-advisor"},
    },
    {
        "model_name": "model_name_team-b_4",
        "litellm_params": {"model": "bedrock/us.anthropic.claude-opus-4-8"},
        "model_info": {"team_id": "team-b", "team_public_model_name": "shadowed-advisor"},
    },
)


@pytest.mark.parametrize("metadata_bucket", ["metadata", "litellm_metadata"])
@pytest.mark.parametrize(
    ("team_id", "advisor_model", "sent_model"),
    [
        ("team-a", "team-advisor", "claude-opus-4-7"),
        ("team-b", "team-advisor", "claude-opus-4-6"),
        ("team-c", "team-advisor", "team-advisor"),
        (None, "team-advisor", "team-advisor"),
        ("team-a", "shared-advisor", "claude-opus-4-7"),
        ("team-a", "shared-alias", "claude-opus-4-7"),
        ("team-b", "shared-advisor", "claude-opus-4-8"),
        (None, "shared-advisor", "claude-opus-4-8"),
        ("team-b", "team-wild/claude-opus-4-8", "claude-opus-4-8"),
        ("team-a", "team-wild/claude-opus-4-8", "team-wild/claude-opus-4-8"),
        ("team-b", "both-wild/claude-opus-4-8", "claude-opus-4-6"),
        ("team-a", "both-wild/claude-opus-4-8", "claude-opus-4-8"),
        (None, "both-wild/claude-opus-4-8", "claude-opus-4-8"),
        (None, "advisor-group", "claude-opus-4-8"),
        ("team-a", "advisor-group", "claude-opus-4-8"),
        ("team-a", "advisor-group-alias", "claude-opus-4-8"),
        ("team-a", "shadowed-advisor", "claude-opus-4-8"),
        ("team-b", "shadowed-advisor", "claude-opus-4-8"),
        ("team-a", "model_name_team-b_1", "model_name_team-b_1"),
        ("team-a", "shadowed-by-wildcard-only", "claude-sonnet-5"),
    ],
)
def test_an_advisor_tool_reaches_anthropic_with_the_model_the_callers_team_serves_under_that_name(
    monkeypatch: pytest.MonkeyPatch, metadata_bucket: str, team_id: str | None, advisor_model: str, sent_model: str
) -> None:
    import litellm.proxy.proxy_server as proxy_server
    from litellm import Router

    monkeypatch.setattr(
        proxy_server,
        "llm_router",
        Router(
            model_list=list(TEAM_ADVISOR_ROUTER_MODELS),
            model_group_alias={"shared-alias": "shared-advisor", "advisor-group-alias": "advisor-group"},
            routing_groups=[
                {"group_name": "advisor-group", "models": ["shared-advisor"], "routing_strategy": "simple-shuffle"}
            ],
        ),
    )
    advisor_tool: Final = {"type": "advisor_20260301", "name": "advisor", "model": advisor_model}

    request: Final = AnthropicMessagesConfig().transform_anthropic_messages_request(
        model="claude-sonnet-5",
        messages=[{"role": "user", "content": "is 91 prime"}],
        anthropic_messages_optional_request_params={"max_tokens": 64, "tools": [advisor_tool]},
        litellm_params=GenericLiteLLMParams(**{metadata_bucket: {"user_api_key_team_id": team_id}}),
        headers={},
    )

    assert request["tools"] == [{**advisor_tool, "model": sent_model}]


def test_an_admin_without_a_team_keeps_an_advisor_name_that_several_teams_own(monkeypatch: pytest.MonkeyPatch) -> None:
    import litellm.proxy.proxy_server as proxy_server
    from litellm import Router
    from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth

    monkeypatch.setattr(proxy_server, "llm_router", Router(model_list=list(TEAM_ADVISOR_ROUTER_MODELS)))
    advisor_tool: Final = {"type": "advisor_20260301", "name": "advisor", "model": "team-advisor"}
    admin: Final = UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN)

    request: Final = AnthropicMessagesConfig().transform_anthropic_messages_request(
        model="claude-sonnet-5",
        messages=[{"role": "user", "content": "is 91 prime"}],
        anthropic_messages_optional_request_params={"max_tokens": 64, "tools": [advisor_tool]},
        litellm_params=GenericLiteLLMParams(metadata={"user_api_key_auth": admin}),
        headers={},
    )

    assert request["tools"] == [advisor_tool]
