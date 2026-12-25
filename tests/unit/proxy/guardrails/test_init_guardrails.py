import json
from collections.abc import Mapping
from pathlib import Path
from typing import Final, Literal
from unittest.mock import MagicMock, patch

import pytest


from litellm.proxy.guardrails.guardrail_hooks.custom_code.custom_code_guardrail import CustomCodeCompilationError
from litellm.integrations.custom_guardrail import CustomGuardrail
from litellm.proxy.guardrails.guardrail_registry import (
    CustomGuardrailPathError,
    InMemoryGuardrailHandler,
    _guardrail_path_error,
)
from litellm.proxy.guardrails.init_guardrails import GuardrailInitializationError, init_guardrails_v2
from litellm.proxy.types_utils.utils import get_instance_fn
from litellm.types.guardrails import Mode, SupportedGuardrailIntegrations


def test_init_guardrails_v2_registers_panw_mcp_output_scanner(monkeypatch: pytest.MonkeyPatch) -> None:
    import litellm
    from litellm.proxy.guardrails import guardrail_registry
    from litellm.proxy.guardrails.guardrail_hooks.panw_prisma_airs import PanwPrismaAirsHandler
    from litellm.types.guardrails import GuardrailEventHooks

    monkeypatch.setenv("LITELLM_STRICT_GUARDRAIL_MODES", "true")
    monkeypatch.setattr(guardrail_registry, "IN_MEMORY_GUARDRAIL_HANDLER", InMemoryGuardrailHandler())
    init_guardrails_v2(
        all_guardrails=[
            {
                "guardrail_name": "panw-mcp-output",
                "litellm_params": {
                    "guardrail": "panw_prisma_airs",
                    "mode": "post_mcp_call",
                    "default_on": True,
                    "api_key": "test-panw-key",
                    "profile_name": "test-profile",
                },
            }
        ]
    )
    scanners: Final = tuple(
        callback
        for callback in litellm.callbacks
        if isinstance(callback, PanwPrismaAirsHandler) and callback.guardrail_name == "panw-mcp-output"
    )
    assert len(scanners) == 1, "PANW MCP output scanning must be registered at startup"
    assert scanners[0].should_run_guardrail({}, GuardrailEventHooks.post_mcp_call) is True
    assert scanners[0].should_run_guardrail({}, GuardrailEventHooks.post_call) is False


def test_initialize_presidio_guardrail():
    """
    Test that initialize_guardrail correctly uses registered initializers
    for presidio guardrail
    """
    # Setup test data for a non-custom guardrail (using Presidio as an example)
    test_guardrail = {
        "guardrail_name": "test_presidio_guardrail",
        "litellm_params": {
            "guardrail": SupportedGuardrailIntegrations.PRESIDIO.value,
            "mode": "pre_call",
            "presidio_analyzer_api_base": "https://fakelink.com/v1/presidio/analyze",
            "presidio_anonymizer_api_base": "https://fakelink.com/v1/presidio/anonymize",
        },
    }

    # Call the initialize_guardrail method
    guardrail_handler = InMemoryGuardrailHandler()
    result = guardrail_handler.initialize_guardrail(
        guardrail=test_guardrail,
    )

    assert result["guardrail_name"] == "test_presidio_guardrail"
    assert result["litellm_params"].guardrail == SupportedGuardrailIntegrations.PRESIDIO.value
    assert result["litellm_params"].mode == "pre_call"


def test_initialize_bedrock_forwards_chunk_budget_chars():
    """Regression: `chunk_budget_chars` set in config.yaml must reach the guardrail.

    The field lives on BedrockGuardrailConfigModel, so LitellmParams parsed it and the
    Admin UI rendered it, but initialize_bedrock enumerates its kwargs explicitly and
    dropped it. The setting validated and then silently did nothing. Asserting through
    initialize_guardrail rather than the constructor is the point: constructing
    BedrockGuardrail directly bypasses the only path a user can actually reach.
    """
    import litellm
    from litellm.proxy.guardrails.guardrail_hooks.bedrock_guardrails import BedrockGuardrail

    test_guardrail = {
        "guardrail_name": "test_bedrock_chunk_budget",
        "litellm_params": {
            "guardrail": SupportedGuardrailIntegrations.BEDROCK.value,
            "mode": "pre_call",
            "guardrailIdentifier": "test-guardrail",
            "guardrailVersion": "DRAFT",
            "chunk_budget_chars": 60_000,
        },
    }

    guardrail_handler = InMemoryGuardrailHandler()
    guardrail_handler.initialize_guardrail(guardrail=test_guardrail)

    initialized = [
        callback
        for callback in litellm.callbacks
        if isinstance(callback, BedrockGuardrail) and callback.guardrail_name == "test_bedrock_chunk_budget"
    ]
    assert initialized, "bedrock guardrail was not registered as a callback"
    assert initialized[-1].chunk_budget_chars == 60_000


def test_initialize_bedrock_forwards_contextual_grounding_from_messages():
    """`contextual_grounding_from_messages: true` in config.yaml must make the post-call
    payload carry the plain system prompt and user turn as grounding_source and query."""
    import litellm
    from litellm.proxy.guardrails.guardrail_hooks.bedrock_guardrails import BedrockGuardrail
    from litellm.types.utils import Choices, Message, ModelResponse

    test_guardrail = {
        "guardrail_name": "test_bedrock_grounding_from_messages",
        "litellm_params": {
            "guardrail": SupportedGuardrailIntegrations.BEDROCK.value,
            "mode": "post_call",
            "guardrailIdentifier": "test-guardrail",
            "guardrailVersion": "DRAFT",
            "contextual_grounding_from_messages": True,
        },
    }
    messages = [
        {"role": "system", "content": "Returns are accepted for 30 days."},
        {"role": "user", "content": "How long is the return window?"},
    ]
    response = ModelResponse(
        choices=[Choices(index=0, message=Message(role="assistant", content="30 days."), finish_reason="stop")]
    )
    expected_request = {
        "source": "OUTPUT",
        "content": [
            {"text": {"text": "Returns are accepted for 30 days.", "qualifiers": ["grounding_source"]}},
            {"text": {"text": "How long is the return window?", "qualifiers": ["query"]}},
            {"text": {"text": "30 days.", "qualifiers": ["guard_content"]}},
        ],
    }

    guardrail_handler = InMemoryGuardrailHandler()
    guardrail_handler.initialize_guardrail(guardrail=test_guardrail)

    initialized = [
        callback
        for callback in litellm.callbacks
        if isinstance(callback, BedrockGuardrail) and callback.guardrail_name == "test_bedrock_grounding_from_messages"
    ]
    assert initialized, "bedrock guardrail was not registered as a callback"
    actual_request = initialized[-1].convert_to_bedrock_format(source="OUTPUT", response=response, messages=messages)
    assert json.loads(json.dumps(actual_request)) == expected_request


def test_initialize_guardrail_preserves_guardrail_info():
    """
    Regression (LIT-2529): initialize_guardrail must carry guardrail_info into the
    stored in-memory Guardrail. Dropping it left the Guardrail Monitor's usage
    endpoints unable to render type/description for YAML-defined guardrails.
    """
    test_guardrail = {
        "guardrail_name": "test_presidio_with_info",
        "litellm_params": {
            "guardrail": SupportedGuardrailIntegrations.PRESIDIO.value,
            "mode": "pre_call",
            "presidio_analyzer_api_base": "https://fakelink.com/v1/presidio/analyze",
            "presidio_anonymizer_api_base": "https://fakelink.com/v1/presidio/anonymize",
        },
        "guardrail_info": {"type": "PII", "description": "masks PII"},
    }

    guardrail_handler = InMemoryGuardrailHandler()
    result = guardrail_handler.initialize_guardrail(guardrail=test_guardrail)

    assert result is not None
    assert result["guardrail_info"] == {"type": "PII", "description": "masks PII"}
    stored = guardrail_handler.IN_MEMORY_GUARDRAILS[result["guardrail_id"]]
    assert stored["guardrail_info"] == {"type": "PII", "description": "masks PII"}


@pytest.mark.parametrize(
    "config_value, expected",
    [(True, True), (False, False), (None, False)],
)
def test_initialize_guardrail_sets_run_in_parallel(config_value, expected):
    """run_in_parallel from litellm_params must reach the built guardrail instance."""
    litellm_params = {
        "guardrail": SupportedGuardrailIntegrations.PRESIDIO.value,
        "mode": "pre_call",
        "presidio_analyzer_api_base": "https://fakelink.com/v1/presidio/analyze",
        "presidio_anonymizer_api_base": "https://fakelink.com/v1/presidio/anonymize",
    }
    if config_value is not None:
        litellm_params["run_in_parallel"] = config_value

    guardrail_handler = InMemoryGuardrailHandler()
    result = guardrail_handler.initialize_guardrail(
        guardrail={"guardrail_name": "test_parallel_flag", "litellm_params": litellm_params},
    )

    custom_guardrail = guardrail_handler.guardrail_id_to_custom_guardrail[result["guardrail_id"]]
    assert custom_guardrail.run_in_parallel is expected


def test_initialize_presidio_forwards_analyze_chunk_size_bytes():
    """Regression (LIT-4785): `presidio_analyze_chunk_size_bytes` set in
    config.yaml must reach the guardrail instance. The field lives on
    PresidioConfigModel, so LitellmParams parses it, but initialize_presidio
    enumerates its constructor kwargs explicitly and would silently drop it.
    """
    import litellm
    from litellm.proxy.guardrails.guardrail_hooks.presidio import (
        OPTIONAL_PresidioPIIMasking,
    )

    test_guardrail = {
        "guardrail_name": "test_presidio_chunk_size",
        "litellm_params": {
            "guardrail": SupportedGuardrailIntegrations.PRESIDIO.value,
            "mode": "pre_call",
            "presidio_analyzer_api_base": "https://fakelink.com/v1/presidio/analyze",
            "presidio_anonymizer_api_base": "https://fakelink.com/v1/presidio/anonymize",
            "presidio_analyze_chunk_size_bytes": 250_000,
        },
    }

    guardrail_handler = InMemoryGuardrailHandler()
    guardrail_handler.initialize_guardrail(guardrail=test_guardrail)

    initialized = [
        callback
        for callback in litellm.callbacks
        if isinstance(callback, OPTIONAL_PresidioPIIMasking) and callback.guardrail_name == "test_presidio_chunk_size"
    ]
    assert initialized, "presidio guardrail was not registered as a callback"
    assert initialized[-1].presidio_analyze_chunk_size_bytes == 250_000


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "mode, filter_scope, expect_output_scanned",
    [
        ("pre_mcp_call", None, False),
        (["pre_mcp_call", "post_mcp_call"], None, False),
        ({"tags": {"team:mcp": "pre_mcp_call"}, "default": ["pre_mcp_call", "post_mcp_call"]}, None, False),
        ({"tags": {"team:mcp": ["pre_mcp_call"]}, "default": "pre_call"}, None, True),
        ({"tags": {}}, None, False),
        ("pre_mcp_call", "both", True),
        ("pre_mcp_call", "output", True),
        ("pre_call", None, True),
    ],
)
async def test_initialize_presidio_mcp_only_mode_skips_post_call_output_scan(
    mode, filter_scope, expect_output_scanned, monkeypatch
):
    """Regression: an MCP-only Presidio guardrail used to also scan the LLM
    response on post_call, so a blocked MCP tool call that the model repeated in
    its answer turned the whole request into an HTTP 400 instead of a 200."""
    from litellm.proxy._types import UserAPIKeyAuth
    from litellm.types.guardrails import GuardrailEventHooks
    from litellm.types.utils import Choices, Message, ModelResponse

    monkeypatch.setattr("litellm.proxy.proxy_server.premium_user", True)
    llm_answer = "Call me at 415-555-2671"
    litellm_params = {
        "guardrail": SupportedGuardrailIntegrations.PRESIDIO.value,
        "mode": mode,
        "presidio_analyzer_api_base": "https://fakelink.com/v1/presidio/analyze",
        "presidio_anonymizer_api_base": "https://fakelink.com/v1/presidio/anonymize",
        "mock_redacted_text": {"text": "Call me at <PHONE_NUMBER>", "items": []},
        "default_on": True,
    }
    if filter_scope is not None:
        litellm_params["presidio_filter_scope"] = filter_scope

    guardrail_handler = InMemoryGuardrailHandler()
    result = guardrail_handler.initialize_guardrail(
        guardrail={"guardrail_name": "test_presidio_mcp_scope", "litellm_params": litellm_params}
    )
    guardrail_id = result["guardrail_id"]
    callbacks = [
        guardrail_handler.guardrail_id_to_custom_guardrail[guardrail_id],
        *guardrail_handler.guardrail_id_to_sibling_callbacks[guardrail_id],
    ]

    request_data = {"metadata": {}}
    response = ModelResponse(
        choices=[Choices(message=Message(role="assistant", content=llm_answer), index=0, finish_reason="stop")]
    )
    for callback in callbacks:
        if callback.should_run_guardrail(data=request_data, event_type=GuardrailEventHooks.post_call):
            await callback.async_post_call_success_hook(
                data=request_data, user_api_key_dict=UserAPIKeyAuth(), response=response
            )

    assert (response.choices[0].message.content != llm_answer) is expect_output_scanned


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "mode, filter_scope, expect_client_response_masked, expect_logged_request_masked",
    [
        ("logging_only", None, False, True),
        (["logging_only"], None, False, True),
        ({"tags": {"team:audit": "logging_only"}, "default": "logging_only"}, None, False, True),
        ("logging_only", "output", False, False),
        (["logging_only", "pre_call"], None, True, True),
    ],
)
async def test_initialize_presidio_logging_only_masks_the_log_and_not_the_client_response(
    mode: str | list[str] | dict[str, object],
    filter_scope: Literal["input", "output", "both"] | None,
    expect_client_response_masked: bool,
    expect_logged_request_masked: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.proxy._types import UserAPIKeyAuth
    from litellm.proxy.guardrails.guardrail_hooks.unified_guardrail.unified_guardrail import UnifiedLLMGuardrails
    from litellm.proxy.guardrails.guardrail_initializers import initialize_presidio
    from litellm.types.guardrails import GuardrailEventHooks, LitellmParams
    from litellm.types.utils import Choices, Message, ModelResponse

    monkeypatch.setattr("litellm.proxy.proxy_server.premium_user", True)
    llm_answer: Final = "Call me at 415-555-2671"
    masked_answer: Final = "Call me at <PHONE_NUMBER>"
    callbacks: Final = initialize_presidio(
        LitellmParams(
            guardrail="presidio",
            mode=mode,
            default_on=True,
            presidio_filter_scope=filter_scope,
            presidio_analyzer_api_base="https://example.invalid/analyze",
            presidio_anonymizer_api_base="https://example.invalid/anonymize",
            mock_redacted_text={"text": masked_answer, "items": []},
        ),
        {"guardrail_name": "logging_only_scope"},
    )

    def _answer() -> ModelResponse:
        return ModelResponse(
            choices=[Choices(message=Message(role="assistant", content=llm_answer), index=0, finish_reason="stop")]
        )

    client_response: Final = _answer()
    data: Final[dict[str, object]] = {"metadata": {}}
    for callback in callbacks:
        if callback.should_run_guardrail(data=data, event_type=GuardrailEventHooks.post_call):
            data["guardrail_to_apply"] = callback
            await UnifiedLLMGuardrails().async_post_call_success_hook(
                data, UserAPIKeyAuth(request_route="/v1/chat/completions"), client_response
            )

    logged_request: Final[dict[str, object]] = {"messages": [{"role": "user", "content": llm_answer}], "metadata": {}}
    logged_responses: Final = [
        (await callback.async_logging_hook(kwargs=logged_request, result=_answer(), call_type="acompletion"))[1]
        for callback in callbacks
        if callback.should_run_guardrail(data={"metadata": {}}, event_type=GuardrailEventHooks.logging_only)
    ]

    case: Final = f"mode={mode!r} filter_scope={filter_scope!r}"
    assert client_response.choices[0].message.content == (
        masked_answer if expect_client_response_masked else llm_answer
    ), f"client response for {case}"
    assert [response.choices[0].message.content for response in logged_responses] == [masked_answer], (
        f"logged response for {case}"
    )
    assert logged_request["messages"] == [
        {"role": "user", "content": masked_answer if expect_logged_request_masked else llm_answer}
    ], f"logged request for {case}"


@pytest.mark.asyncio
async def test_initialize_presidio_logging_only_masks_the_logged_responses_api_answer_and_not_the_client_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.proxy.guardrails.guardrail_initializers import initialize_presidio
    from litellm.types.guardrails import GuardrailEventHooks, LitellmParams
    from litellm.types.llms.openai import ResponsesAPIResponse

    monkeypatch.setattr("litellm.proxy.proxy_server.premium_user", True)
    llm_answer: Final = "Call me at 415-555-2671"
    masked_answer: Final = "Call me at <PHONE_NUMBER>"
    callbacks: Final = initialize_presidio(
        LitellmParams(
            guardrail="presidio",
            mode="logging_only",
            default_on=True,
            presidio_analyzer_api_base="https://example.invalid/analyze",
            presidio_anonymizer_api_base="https://example.invalid/anonymize",
            mock_redacted_text={"text": masked_answer, "items": []},
        ),
        {"guardrail_name": "logging_only_scope"},
    )
    client_response: Final = ResponsesAPIResponse(
        id="resp_1",
        created_at=0,
        model="gpt-4o-mini",
        object="response",
        output=[
            {
                "type": "message",
                "id": "msg_1",
                "status": "completed",
                "role": "assistant",
                "content": [{"type": "output_text", "text": llm_answer, "annotations": []}],
            }
        ],
        parallel_tool_calls=False,
        tool_choice="auto",
        tools=[],
    )

    logged: Final = [
        (await callback.async_logging_hook(kwargs={"metadata": {}}, result=client_response, call_type="aresponses"))[1]
        for callback in callbacks
        if callback.should_run_guardrail(data={"metadata": {}}, event_type=GuardrailEventHooks.logging_only)
    ]

    assert [response.output[0].content[0].text for response in logged] == [masked_answer]
    assert client_response.output[0].content[0].text == llm_answer


@pytest.mark.asyncio
async def test_initialize_presidio_logging_only_masks_the_logged_messages_api_answer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.proxy.guardrails.guardrail_initializers import initialize_presidio
    from litellm.types.guardrails import GuardrailEventHooks, LitellmParams
    from litellm.types.utils import Choices, Message, ModelResponse

    monkeypatch.setattr("litellm.proxy.proxy_server.premium_user", True)
    llm_answer: Final = "Call me at 415-555-2671"
    masked_answer: Final = "Call me at <PHONE_NUMBER>"
    callbacks: Final = initialize_presidio(
        LitellmParams(
            guardrail="presidio",
            mode="logging_only",
            default_on=True,
            presidio_analyzer_api_base="https://example.invalid/analyze",
            presidio_anonymizer_api_base="https://example.invalid/anonymize",
            mock_redacted_text={"text": masked_answer, "items": []},
        ),
        {"guardrail_name": "logging_only_scope"},
    )
    logged_answer: Final = ModelResponse(choices=[Choices(message=Message(role="assistant", content=llm_answer))])

    logged: Final = [
        (
            await callback.async_logging_hook(
                kwargs={"metadata": {}}, result=logged_answer, call_type="anthropic_messages"
            )
        )[1]
        for callback in callbacks
        if callback.should_run_guardrail(data={"metadata": {}}, event_type=GuardrailEventHooks.logging_only)
    ]

    assert [response.choices[0].message.content for response in logged] == [masked_answer]


@pytest.mark.parametrize(
    "config_value, expected",
    [(True, True), (False, False), (None, False)],
)
def test_initialize_guardrail_sets_scan_raw_request(config_value, expected):
    """scan_raw_request from litellm_params must reach the built guardrail instance,
    same wiring as run_in_parallel."""
    litellm_params = {
        "guardrail": SupportedGuardrailIntegrations.PRESIDIO.value,
        "mode": "pre_call",
        "presidio_analyzer_api_base": "https://fakelink.com/v1/presidio/analyze",
        "presidio_anonymizer_api_base": "https://fakelink.com/v1/presidio/anonymize",
    }
    if config_value is not None:
        litellm_params["scan_raw_request"] = config_value

    guardrail_handler = InMemoryGuardrailHandler()
    result = guardrail_handler.initialize_guardrail(
        guardrail={"guardrail_name": "test_scan_raw_request_flag", "litellm_params": litellm_params},
    )

    custom_guardrail = guardrail_handler.guardrail_id_to_custom_guardrail[result["guardrail_id"]]
    assert custom_guardrail.scan_raw_request is expected


def test_init_guardrails_v2_skips_invalid_guardrail_instead_of_crashing_boot():
    """
    Regression: one guardrail with an invalid litellm_params combination (Lakera's
    on_flagged="inject_system_message" with payload=False, which LakeraAIGuardrail's
    __init__ rejects with ValueError since masking can't happen without payload data)
    must not take down the entire proxy at startup. init_guardrails_v2 previously had
    no try/except around initialize_guardrail, so this ValueError propagated all the
    way through proxy_server.py's load_config and crashed the whole process, including
    every other, correctly-configured guardrail in the list.

    mode="during_call" + on_flagged="inject_system_message" is deliberately NOT used
    here anymore (maintainer finding on BerriAI/litellm#34940): that combination is
    now accepted at construction time, since async_moderation_hook already degrades
    it gracefully at runtime instead of needing a config-time rejection.
    """
    from litellm.proxy.guardrails.guardrail_registry import IN_MEMORY_GUARDRAIL_HANDLER

    IN_MEMORY_GUARDRAIL_HANDLER.IN_MEMORY_GUARDRAILS.clear()
    IN_MEMORY_GUARDRAIL_HANDLER.guardrail_id_to_custom_guardrail.clear()

    all_guardrails = [
        {
            "guardrail_name": "broken_lakera_advisory",
            "litellm_params": {
                "guardrail": SupportedGuardrailIntegrations.LAKERA_V2.value,
                "mode": "pre_call",
                "on_flagged": "inject_system_message",
                "payload": False,
                "api_key": "fake-key",
            },
        },
        {
            "guardrail_name": "healthy_presidio",
            "litellm_params": {
                "guardrail": SupportedGuardrailIntegrations.PRESIDIO.value,
                "mode": "pre_call",
                "presidio_analyzer_api_base": "https://fakelink.com/v1/presidio/analyze",
                "presidio_anonymizer_api_base": "https://fakelink.com/v1/presidio/anonymize",
            },
        },
    ]

    init_guardrails_v2(all_guardrails=all_guardrails)

    guardrail_names = {
        guardrail["guardrail_name"] for guardrail in IN_MEMORY_GUARDRAIL_HANDLER.IN_MEMORY_GUARDRAILS.values()
    }
    assert "broken_lakera_advisory" not in guardrail_names
    assert "healthy_presidio" in guardrail_names


def test_init_guardrails_v2_keeps_guardrail_whose_env_values_are_blank():
    """
    Regression: a config.yaml guardrail with `default_on: os.environ/GUARDRAIL_DEFAULT_ON` and
    that variable exported blank (a Helm `value: ""`) resolved to "", pydantic rejected it on the
    bool field, and the proxy logged the guardrail and booted without it. Blank now means unset,
    so the guardrail boots with its defaults.
    """
    from litellm.proxy.guardrails.guardrail_registry import IN_MEMORY_GUARDRAIL_HANDLER

    IN_MEMORY_GUARDRAIL_HANDLER.IN_MEMORY_GUARDRAILS.clear()
    IN_MEMORY_GUARDRAIL_HANDLER.guardrail_id_to_custom_guardrail.clear()

    all_guardrails = [
        {
            "guardrail_name": "presidio_with_blank_env_values",
            "litellm_params": {
                "guardrail": SupportedGuardrailIntegrations.PRESIDIO.value,
                "mode": "pre_call",
                "default_on": "",
                "mask_request_content": "",
                "presidio_analyzer_api_base": "https://fakelink.com/v1/presidio/analyze",
                "presidio_anonymizer_api_base": "https://fakelink.com/v1/presidio/anonymize",
            },
        },
    ]

    init_guardrails_v2(all_guardrails=all_guardrails)

    initialized = {
        guardrail["guardrail_name"]: guardrail
        for guardrail in IN_MEMORY_GUARDRAIL_HANDLER.IN_MEMORY_GUARDRAILS.values()
    }
    assert "presidio_with_blank_env_values" in initialized
    litellm_params = initialized["presidio_with_blank_env_values"]["litellm_params"]
    assert litellm_params.default_on is False
    assert litellm_params.mask_request_content is None


_GUARDRAIL_WITH_AN_IGNORED_SETTING: Final = "presidio-with-an-ignored-setting"
_SETTINGS_IGNORED_AT_CONFIG_LOAD: Final = (
    pytest.param(
        {"mode": "logging_only", "logging_only_scope": "both"}, "logging_only_scope", id="scope_not_input_or_output"
    ),
    pytest.param(
        {"mode": "logging_only", "logging_only_continue_on_input_failure": "sometimes"},
        "logging_only_continue_on_input_failure",
        id="continue_flag_not_a_boolean",
    ),
    pytest.param(
        {"mode": "pre_call", "logging_only_scope": "input"}, "logging_only_scope", id="scope_without_logging_only_mode"
    ),
    pytest.param(
        {"mode": "logging_only", "logging_only_scope": "input"},
        "logging_only_scope",
        id="scope_on_a_guardrail_whose_logging_hook_scans_on_its_own",
    ),
    pytest.param(
        {"mode": "pre_call", "logging_only_continue_on_input_failure": True},
        "logging_only_continue_on_input_failure",
        id="continue_flag_without_logging_only_mode",
    ),
    pytest.param(
        {"mode": "post_call", "scan_tool_descriptions_as_text": True},
        "scan_tool_descriptions_as_text",
        id="tool_descriptions_without_a_request_scan",
    ),
)


def _presidio_guardrail_with(settings: Mapping[str, object]) -> Mapping[str, object]:
    return {
        "guardrail_name": _GUARDRAIL_WITH_AN_IGNORED_SETTING,
        "litellm_params": {
            "guardrail": SupportedGuardrailIntegrations.PRESIDIO.value,
            "presidio_analyzer_api_base": "https://fakelink.com/v1/presidio/analyze",
            "presidio_anonymizer_api_base": "https://fakelink.com/v1/presidio/anonymize",
            **settings,
        },
    }


def test_init_guardrails_v2_names_every_guardrail_that_fails_when_failing_on_invalid_guardrails() -> None:
    broken: Final = tuple(
        {"guardrail_name": name, "litellm_params": {"guardrail": "not-a-guardrail", "mode": "pre_call"}}
        for name in ("first-bad", "second-bad")
    )

    with pytest.raises(GuardrailInitializationError) as refused:
        init_guardrails_v2(all_guardrails=broken, fail_on_invalid_guardrail=True)

    assert "'first-bad'" in str(refused.value), str(refused.value)
    assert "'second-bad'" in str(refused.value), str(refused.value)


def test_init_guardrails_v2_joins_failures_whose_errors_end_with_a_period_into_readable_sentences(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("PANW_PRISMA_AIRS_API_KEY", raising=False)
    guardrails: Final = (
        {
            "guardrail_name": "panw-without-key",
            "litellm_params": {"guardrail": SupportedGuardrailIntegrations.PANW_PRISMA_AIRS.value, "mode": "pre_call"},
        },
        {"guardrail_name": "unknown-kind", "litellm_params": {"guardrail": "not-a-guardrail", "mode": "pre_call"}},
    )

    with pytest.raises(GuardrailInitializationError) as refused:
        init_guardrails_v2(all_guardrails=guardrails, fail_on_invalid_guardrail=True)

    message: Final = str(refused.value)
    assert str(refused.value.__cause__).endswith("."), f"the first error must end with a period: {refused.value.__cause__}"
    assert ".." not in message, message
    assert ". Guardrail 'unknown-kind' also failed to initialize: " in message, message


def test_init_guardrails_v2_logs_a_skipped_guardrail_before_a_later_guardrail_stops_startup(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    for name in ("APORIA_API_KEY", "APORIA_API_BASE", "APORIO_API_KEY", "APORIO_API_BASE"):
        monkeypatch.delenv(name, raising=False)
    guardrails: Final = (
        {"guardrail_name": "unknown-kind", "litellm_params": {"guardrail": "not-a-guardrail", "mode": "pre_call"}},
        {
            "guardrail_name": "aporia-without-key",
            "litellm_params": {"guardrail": SupportedGuardrailIntegrations.APORIA.value, "mode": "pre_call"},
        },
    )

    with pytest.raises(KeyError):
        init_guardrails_v2(all_guardrails=guardrails)

    assert "Skipping guardrail 'unknown-kind'" in caplog.text, caplog.text


@pytest.mark.parametrize(
    "stream_scope", (pytest.param("not_a_scope", id="unknown_scope"), pytest.param(7, id="not_a_string"))
)
def test_init_guardrails_v2_refuses_an_invalid_stream_scope_only_when_failing_on_invalid_guardrails(
    stream_scope: object, caplog: pytest.LogCaptureFixture
) -> None:
    from litellm.proxy.guardrails.guardrail_registry import IN_MEMORY_GUARDRAIL_HANDLER

    IN_MEMORY_GUARDRAIL_HANDLER.IN_MEMORY_GUARDRAILS.clear()
    IN_MEMORY_GUARDRAIL_HANDLER.guardrail_id_to_custom_guardrail.clear()
    guardrail: Final = _presidio_guardrail_with({"mode": "pre_call", "stream_scope": stream_scope})

    with pytest.raises(GuardrailInitializationError, match=f"'{_GUARDRAIL_WITH_AN_IGNORED_SETTING}'") as refused:
        init_guardrails_v2(all_guardrails=[guardrail], fail_on_invalid_guardrail=True)
    assert "stream_scope" in str(refused.value), str(refused.value)
    assert not IN_MEMORY_GUARDRAIL_HANDLER.IN_MEMORY_GUARDRAILS

    init_guardrails_v2(all_guardrails=[guardrail])

    loaded_names: Final = {
        loaded["guardrail_name"] for loaded in IN_MEMORY_GUARDRAIL_HANDLER.IN_MEMORY_GUARDRAILS.values()
    }
    assert _GUARDRAIL_WITH_AN_IGNORED_SETTING in loaded_names, f"the guardrail must still load, loaded {loaded_names}"
    assert "Ignoring invalid stored stream_scope" in caplog.text


@pytest.mark.parametrize("stream_scope", (pytest.param("", id="empty"), pytest.param("   ", id="whitespace")))
def test_init_guardrails_v2_loads_a_blank_stream_scope_with_the_default_scope_when_failing_on_invalid_guardrails(
    stream_scope: str,
) -> None:
    from litellm.proxy.guardrails.guardrail_registry import IN_MEMORY_GUARDRAIL_HANDLER
    from litellm.types.guardrails import DEFAULT_GUARDRAIL_STREAM_SCOPE

    IN_MEMORY_GUARDRAIL_HANDLER.IN_MEMORY_GUARDRAILS.clear()
    IN_MEMORY_GUARDRAIL_HANDLER.guardrail_id_to_custom_guardrail.clear()

    init_guardrails_v2(
        all_guardrails=[_presidio_guardrail_with({"mode": "pre_call", "stream_scope": stream_scope})],
        fail_on_invalid_guardrail=True,
    )

    loaded: Final = tuple(IN_MEMORY_GUARDRAIL_HANDLER.guardrail_id_to_custom_guardrail.values())
    assert len(loaded) == 1, loaded
    assert (loaded[0].stream_scope_default, loaded[0].stream_scope_by_hook) == (DEFAULT_GUARDRAIL_STREAM_SCOPE, ())


def test_init_guardrails_v2_names_a_guardrail_whose_setup_raises_any_error_only_when_failing_on_invalid_guardrails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for name in ("APORIA_API_KEY", "APORIA_API_BASE", "APORIO_API_KEY", "APORIO_API_BASE"):
        monkeypatch.delenv(name, raising=False)
    aporia: Final = {
        "guardrail_name": "aporia-check",
        "litellm_params": {"guardrail": SupportedGuardrailIntegrations.APORIA.value, "mode": "pre_call"},
    }

    with pytest.raises(GuardrailInitializationError, match="'aporia-check'") as refused:
        init_guardrails_v2(all_guardrails=[aporia], fail_on_invalid_guardrail=True)
    assert isinstance(refused.value.__cause__, KeyError), f"got {refused.value.__cause__!r}"

    with pytest.raises(KeyError):
        init_guardrails_v2(all_guardrails=[aporia])


@pytest.mark.parametrize(("settings", "setting_name"), _SETTINGS_IGNORED_AT_CONFIG_LOAD)
def test_init_guardrails_v2_refuses_a_setting_it_would_ignore_when_failing_on_invalid_guardrails(
    settings: Mapping[str, object], setting_name: str
) -> None:
    with pytest.raises(GuardrailInitializationError, match=f"'{_GUARDRAIL_WITH_AN_IGNORED_SETTING}'") as refused:
        init_guardrails_v2(all_guardrails=[_presidio_guardrail_with(settings)], fail_on_invalid_guardrail=True)

    assert isinstance(refused.value.__cause__, ValueError), f"got {refused.value.__cause__!r}"
    assert setting_name in str(refused.value), f"the startup error must name {setting_name}: {refused.value}"


@pytest.mark.parametrize(("settings", "setting_name"), _SETTINGS_IGNORED_AT_CONFIG_LOAD)
def test_init_guardrails_v2_loads_the_guardrail_and_ignores_the_invalid_setting_by_default(
    settings: Mapping[str, object], setting_name: str, caplog: pytest.LogCaptureFixture
) -> None:
    from litellm.proxy.guardrails.guardrail_registry import IN_MEMORY_GUARDRAIL_HANDLER

    IN_MEMORY_GUARDRAIL_HANDLER.IN_MEMORY_GUARDRAILS.clear()
    IN_MEMORY_GUARDRAIL_HANDLER.guardrail_id_to_custom_guardrail.clear()

    init_guardrails_v2(all_guardrails=[_presidio_guardrail_with(settings)])

    loaded_ids: Final = {
        guardrail["guardrail_name"]: guardrail["guardrail_id"]
        for guardrail in IN_MEMORY_GUARDRAIL_HANDLER.IN_MEMORY_GUARDRAILS.values()
    }
    assert _GUARDRAIL_WITH_AN_IGNORED_SETTING in loaded_ids, f"the guardrail must still load, loaded {loaded_ids}"
    callback: Final = IN_MEMORY_GUARDRAIL_HANDLER.guardrail_id_to_custom_guardrail[
        loaded_ids[_GUARDRAIL_WITH_AN_IGNORED_SETTING]
    ]
    applied_value: Final = getattr(callback, setting_name)
    assert not applied_value, f"{setting_name} must be ignored, got {applied_value!r}"
    assert f"Ignoring {setting_name}" in caplog.text


def test_init_guardrails_v2_stops_boot_when_a_custom_code_guardrail_does_not_compile():
    from litellm.proxy.guardrails.guardrail_registry import IN_MEMORY_GUARDRAIL_HANDLER

    IN_MEMORY_GUARDRAIL_HANDLER.IN_MEMORY_GUARDRAILS.clear()
    IN_MEMORY_GUARDRAIL_HANDLER.guardrail_id_to_custom_guardrail.clear()

    all_guardrails = [
        {
            "guardrail_name": "custom-code-without-apply-guardrail",
            "litellm_params": {
                "guardrail": SupportedGuardrailIntegrations.CUSTOM_CODE.value,
                "mode": "pre_call",
                "custom_code": "x = 1\n",
            },
        },
    ]

    with pytest.raises(CustomCodeCompilationError, match="apply_guardrail"):
        init_guardrails_v2(all_guardrails=all_guardrails)


@pytest.mark.parametrize(
    ("module_source", "class_path"),
    [
        (
            "from litellm.integrations.custom_guardrail import CustomGuardrail\n\n\n"
            "class MyGuardrail(CustomGuardrail):\n"
            "    pass\n\n\n"
            "proxy_handler_instance = MyGuardrail()\n",
            "custom_callbacks.MyGuardrail",
        ),
        (
            "from litellm.integrations.custom_guardrail import CustomGuardrail as Handler\n\n"
            "proxy_handler_instance = Handler()\n",
            "litellm.integrations.custom_guardrail.CustomGuardrail",
        ),
    ],
    ids=["class_defined_in_module", "class_imported_under_alias"],
)
def test_init_guardrails_v2_stops_boot_when_a_custom_guardrail_path_names_an_instance(
    tmp_path: Path, module_source: str, class_path: str
) -> None:
    (tmp_path / "custom_callbacks.py").write_text(module_source)
    config_file_path: Final = str(tmp_path / "config.yaml")
    all_guardrails: Final = [
        {
            "guardrail_name": "my-guard",
            "litellm_params": {"guardrail": "custom_callbacks.proxy_handler_instance", "mode": "pre_call"},
        },
    ]

    with pytest.raises(CustomGuardrailPathError) as exc_info:
        init_guardrails_v2(all_guardrails=all_guardrails, config_file_path=config_file_path)

    message: Final = str(exc_info.value)
    assert "'my-guard'" in message
    assert "custom_callbacks.proxy_handler_instance" in message
    assert f"guardrail: {class_path}`" in message
    assert "constructor arguments under litellm_params" in message
    assert "**kwargs" not in message
    assert issubclass(get_instance_fn(class_path, config_file_path=config_file_path), CustomGuardrail)


def test_init_guardrails_v2_tells_an_instance_with_a_no_argument_init_to_accept_kwargs(tmp_path: Path) -> None:
    (tmp_path / "custom_callbacks.py").write_text(
        "from litellm.integrations.custom_guardrail import CustomGuardrail\n\n\n"
        "class Blocker(CustomGuardrail):\n"
        "    def __init__(self):\n"
        "        super().__init__(guardrail_name='my-guard', event_hook='pre_call', default_on=True)\n\n\n"
        "proxy_handler_instance = Blocker()\n"
    )
    all_guardrails: Final = [
        {
            "guardrail_name": "my-guard",
            "litellm_params": {"guardrail": "custom_callbacks.proxy_handler_instance", "mode": "pre_call"},
        },
    ]

    with pytest.raises(CustomGuardrailPathError) as exc_info:
        init_guardrails_v2(all_guardrails=all_guardrails, config_file_path=str(tmp_path / "config.yaml"))

    message: Final = str(exc_info.value)
    assert "`guardrail: custom_callbacks.Blocker`" in message
    assert "Blocker.__init__ does not accept them, so give it **kwargs" in message


def test_custom_guardrail_path_error_hints_the_class_in_the_same_remote_module() -> None:
    class RemoteGuardrail(CustomGuardrail):
        __module__ = "guardrails/custom_callbacks"

    error: Final = _guardrail_path_error(
        "my-guard", "s3://my-bucket/guardrails/custom_callbacks.proxy_handler_instance", RemoteGuardrail()
    )

    assert "`guardrail: s3://my-bucket/guardrails/custom_callbacks.RemoteGuardrail`" in str(error)


def test_init_guardrails_v2_points_a_custom_logger_instance_at_litellm_settings_callbacks(tmp_path: Path) -> None:
    (tmp_path / "custom_callbacks.py").write_text(
        "from litellm.integrations.custom_logger import CustomLogger\n\n\n"
        "class MyCustomHandler(CustomLogger):\n"
        "    pass\n\n\n"
        "proxy_handler_instance = MyCustomHandler()\n"
    )
    all_guardrails: Final = [
        {
            "guardrail_name": "my-guard",
            "litellm_params": {"guardrail": "custom_callbacks.proxy_handler_instance", "mode": "pre_call"},
        },
    ]

    with pytest.raises(CustomGuardrailPathError) as exc_info:
        init_guardrails_v2(all_guardrails=all_guardrails, config_file_path=str(tmp_path / "config.yaml"))

    message: Final = str(exc_info.value)
    assert "'my-guard'" in message
    assert "list `custom_callbacks.proxy_handler_instance` under litellm_settings.callbacks" in message
    assert "subclass CustomGuardrail" in message
    assert "custom_callbacks.MyCustomHandler" not in message


def test_init_guardrails_v2_stops_boot_when_a_custom_guardrail_path_names_a_non_callable_value(tmp_path: Path) -> None:
    (tmp_path / "custom_callbacks.py").write_text("guardrail_settings = {'mode': 'pre_call'}\n")
    all_guardrails: Final = [
        {
            "guardrail_name": "my-guard",
            "litellm_params": {"guardrail": "custom_callbacks.guardrail_settings", "mode": "pre_call"},
        },
    ]

    with pytest.raises(
        CustomGuardrailPathError,
        match=r"^Guardrail 'my-guard' sets guardrail: custom_callbacks\.guardrail_settings, which is a dict value",
    ):
        init_guardrails_v2(all_guardrails=all_guardrails, config_file_path=str(tmp_path / "config.yaml"))


@pytest.mark.parametrize(
    "factory_source",
    [
        "def make_guardrail(**kwargs):\n    return MyGuardrail(**kwargs)\n",
        "class GuardrailFactory:\n"
        "    def __call__(self, **kwargs):\n"
        "        return MyGuardrail(**kwargs)\n\n\n"
        "make_guardrail = GuardrailFactory()\n",
    ],
    ids=["function", "callable_instance"],
)
def test_initialize_guardrail_builds_a_custom_guardrail_from_a_factory(tmp_path: Path, factory_source: str) -> None:
    (tmp_path / "custom_callbacks.py").write_text(
        "from litellm.integrations.custom_guardrail import CustomGuardrail\n\n\n"
        "class MyGuardrail(CustomGuardrail):\n"
        "    pass\n\n\n" + factory_source
    )
    handler: Final = InMemoryGuardrailHandler()

    handler.initialize_guardrail(
        guardrail={
            "guardrail_name": "my-guard",
            "litellm_params": {"guardrail": "custom_callbacks.make_guardrail", "mode": "pre_call"},
        },
        config_file_path=str(tmp_path / "config.yaml"),
    )

    (built,) = handler.guardrail_id_to_custom_guardrail.values()
    assert type(built).__name__ == "MyGuardrail"
    assert built.guardrail_name == "my-guard"


def test_init_guardrails_v2_accepts_during_call_advisory_mode():
    """
    Maintainer finding on BerriAI/litellm#34940: on_flagged='inject_system_message'
    with mode='during_call' must construct successfully now -- async_moderation_hook
    already masks whatever's maskable and falls back to a log-only warning when the
    advisory itself can't be delivered, so rejecting this combination at config time
    disabled a guardrail that runtime already handles safely.
    """
    from litellm.proxy.guardrails.guardrail_registry import IN_MEMORY_GUARDRAIL_HANDLER

    IN_MEMORY_GUARDRAIL_HANDLER.IN_MEMORY_GUARDRAILS.clear()
    IN_MEMORY_GUARDRAIL_HANDLER.guardrail_id_to_custom_guardrail.clear()

    all_guardrails = [
        {
            "guardrail_name": "during_call_advisory",
            "litellm_params": {
                "guardrail": SupportedGuardrailIntegrations.LAKERA_V2.value,
                "mode": "during_call",
                "on_flagged": "inject_system_message",
                "api_key": "fake-key",
            },
        },
    ]

    init_guardrails_v2(all_guardrails=all_guardrails)

    guardrail_names = {
        guardrail["guardrail_name"] for guardrail in IN_MEMORY_GUARDRAIL_HANDLER.IN_MEMORY_GUARDRAILS.values()
    }
    assert "during_call_advisory" in guardrail_names


def test_init_guardrails_v2_skips_guardrail_with_malformed_advisory_template():
    """
    Regression: a malformed advisory_system_message (missing the {reason} placeholder
    LakeraAIGuardrail's __init__ requires) is a second, independent trigger for the same
    uncaught-ValueError-crashes-boot root cause as the during_call+inject_system_message
    case above. Both must be caught by init_guardrails_v2, not just one.
    """
    from litellm.proxy.guardrails.guardrail_registry import IN_MEMORY_GUARDRAIL_HANDLER

    IN_MEMORY_GUARDRAIL_HANDLER.IN_MEMORY_GUARDRAILS.clear()
    IN_MEMORY_GUARDRAIL_HANDLER.guardrail_id_to_custom_guardrail.clear()

    all_guardrails = [
        {
            "guardrail_name": "broken_lakera_template",
            "litellm_params": {
                "guardrail": SupportedGuardrailIntegrations.LAKERA_V2.value,
                "mode": "pre_call",
                "on_flagged": "inject_system_message",
                "advisory_system_message": "This request was flagged, no placeholder here",
                "api_key": "fake-key",
            },
        },
        {
            "guardrail_name": "healthy_presidio",
            "litellm_params": {
                "guardrail": SupportedGuardrailIntegrations.PRESIDIO.value,
                "mode": "pre_call",
                "presidio_analyzer_api_base": "https://fakelink.com/v1/presidio/analyze",
                "presidio_anonymizer_api_base": "https://fakelink.com/v1/presidio/anonymize",
            },
        },
    ]

    init_guardrails_v2(all_guardrails=all_guardrails)

    guardrail_names = {
        guardrail["guardrail_name"] for guardrail in IN_MEMORY_GUARDRAIL_HANDLER.IN_MEMORY_GUARDRAILS.values()
    }
    assert "broken_lakera_template" not in guardrail_names
    assert "healthy_presidio" in guardrail_names


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "mode,tags,restore,scope,tokens,expected,expected_calls",
    [
        ({"tags": {"team:mcp": "pre_mcp_call"}, "default": "pre_call"}, ["team:mcp"], False, None, {}, "raw", 0),
        ({"tags": {"team:mcp": "pre_mcp_call"}, "default": "pre_call"}, ["other"], False, None, {}, "masked", 1),
        ({"tags": {"team:mcp": "pre_mcp_call"}, "default": "pre_call"}, [], False, None, {}, "masked", 1),
        ({"tags": {"team:mcp": "pre_mcp_call"}}, [], False, None, {}, "raw", 0),
        ("pre_mcp_call", [], True, None, {}, "raw", 1),
        ("pre_mcp_call", [], True, None, {"restored": "twice", "raw": "restored"}, "restored", 1),
        ("pre_mcp_call", [], False, "output", {"raw": "restored"}, "masked", 1),
        ({"tags": {"team:mcp": "pre_mcp_call"}}, ["team:mcp"], False, "output", {}, "masked", 1),
        ({"tags": {"team:mcp": "pre_mcp_call"}}, [], False, "output", {}, "raw", 0),
    ],
)
async def test_presidio_initialized_output_dispatch(
    mode: str | list[str] | Mode,
    tags: list[str],
    restore: bool,
    scope: Literal["input", "output", "both"] | None,
    tokens: dict[str, str],
    expected: str,
    expected_calls: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from typing import Final

    from litellm.proxy._types import UserAPIKeyAuth
    from litellm.proxy.guardrails.guardrail_hooks.unified_guardrail.unified_guardrail import UnifiedLLMGuardrails
    from litellm.proxy.guardrails.guardrail_initializers import initialize_presidio
    from litellm.types.guardrails import GuardrailEventHooks, LitellmParams
    from litellm.types.utils import Choices, Message, ModelResponse

    monkeypatch.setattr("litellm.proxy.proxy_server.premium_user", True)
    params: Final = LitellmParams(
        guardrail="presidio",
        mode=mode,
        default_on=True,
        output_parse_pii=restore,
        presidio_filter_scope=scope,
        presidio_analyzer_api_base="https://example.invalid/analyze",
        presidio_anonymizer_api_base="https://example.invalid/anonymize",
        mock_redacted_text={"text": "masked", "items": []},
    )
    callbacks: Final = initialize_presidio(params, {"guardrail_name": "output_dispatch"})
    data: Final = {"metadata": {"tags": tags, "pii_tokens": tokens}}
    response: Final = ModelResponse(choices=[Choices(message=Message(role="assistant", content="raw"), index=0)])
    selected: Final = tuple(
        callback for callback in callbacks if callback.should_run_guardrail(data, GuardrailEventHooks.post_call)
    )
    for callback in selected:
        data["guardrail_to_apply"] = callback
        await UnifiedLLMGuardrails().async_post_call_success_hook(
            data, UserAPIKeyAuth(request_route="/v1/chat/completions"), response
        )
    assert response.choices[0].message.content == expected
    assert len(selected) == expected_calls


def test_init_guardrails_v2_publishes_initialized_guardrail_to_the_proxy_router(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import litellm
    from litellm.proxy import proxy_server
    from litellm.proxy.guardrails import guardrail_registry
    from litellm.proxy.guardrails.guardrail_hooks.aporia_ai import AporiaGuardrail

    router: Final = litellm.Router(model_list=[])
    monkeypatch.setattr(guardrail_registry, "IN_MEMORY_GUARDRAIL_HANDLER", InMemoryGuardrailHandler())
    monkeypatch.setattr(proxy_server, "llm_router", router)

    init_guardrails_v2(
        all_guardrails=[
            {
                "guardrail_name": "aporia-guard",
                "guardrail_id": "aporia-1",
                "litellm_params": {
                    "guardrail": "aporia",
                    "mode": "during_call",
                    "default_on": True,
                    "api_key": "aporia-key",
                    "api_base": "https://aporia.example.test/project-1",
                },
            }
        ]
    )

    (registered,) = (callback for callback in litellm.callbacks if isinstance(callback, AporiaGuardrail))
    assert router.get_available_guardrail("aporia-guard") == {
        "guardrail_name": "aporia-guard",
        "litellm_params": {
            "guardrail": "aporia",
            "mode": "during_call",
            "api_key": "aporia-key",
            "api_base": "https://aporia.example.test/project-1",
        },
        "callback": registered,
        "id": "aporia-1",
    }


def _aporia_copy(name: str, project: str) -> dict[str, object]:
    return {
        "guardrail_name": name,
        "litellm_params": {
            "guardrail": "aporia",
            "mode": "during_call",
            "api_key": "aporia-key",
            "api_base": f"https://aporia.example.test/{project}",
        },
    }


def test_init_guardrails_v2_warns_when_one_guardrail_name_lists_different_guardrail_types(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, tmp_path: Path
) -> None:
    import litellm
    from litellm.proxy import proxy_server
    from litellm.proxy.guardrails import guardrail_registry

    router: Final = litellm.Router(model_list=[])
    monkeypatch.setattr(guardrail_registry, "IN_MEMORY_GUARDRAIL_HANDLER", InMemoryGuardrailHandler())
    monkeypatch.setattr(proxy_server, "llm_router", router)
    presidio: Final = {
        "guardrail_name": "safety",
        "litellm_params": {
            "guardrail": "presidio",
            "mode": "pre_call",
            "presidio_analyzer_api_base": "https://presidio.invalid/analyze",
            "presidio_anonymizer_api_base": "https://presidio.invalid/anonymize",
        },
    }

    (tmp_path / "custom_callbacks.py").write_text(
        "from litellm.integrations.custom_guardrail import CustomGuardrail\n\n\n"
        "class PIIFilterA(CustomGuardrail):\n    pass\n\n\n"
        "class PIIFilterB(CustomGuardrail):\n    pass\n"
    )
    custom_ab_test: Final = [
        {"guardrail_name": "pii-filter", "litellm_params": {"guardrail": f"custom_callbacks.{name}", "mode": "pre_call"}}
        for name in ("PIIFilterA", "PIIFilterB")
    ]

    init_guardrails_v2(
        all_guardrails=[
            _aporia_copy("safety", "a"),
            presidio,
            _aporia_copy("aporia-pool", "east"),
            _aporia_copy("aporia-pool", "west"),
            *custom_ab_test,
        ],
        llm_router=router,
        config_file_path=str(tmp_path / "config.yaml"),
    )

    warnings: Final = [
        record.getMessage() for record in caplog.records if "different guardrail types" in record.getMessage()
    ]
    assert len(warnings) == 1, warnings
    assert "'safety'" in warnings[0] and "aporia" in warnings[0] and "presidio" in warnings[0], warnings[0]


def test_init_guardrails_v2_warns_when_another_guardrail_sits_between_copies_of_one_name(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    import litellm
    from litellm.proxy import proxy_server
    from litellm.proxy.guardrails import guardrail_registry

    router: Final = litellm.Router(model_list=[])
    monkeypatch.setattr(guardrail_registry, "IN_MEMORY_GUARDRAIL_HANDLER", InMemoryGuardrailHandler())
    monkeypatch.setattr(proxy_server, "llm_router", router)

    init_guardrails_v2(
        all_guardrails=[
            _aporia_copy("split-pool", "east"),
            _aporia_copy("between", "a"),
            _aporia_copy("split-pool", "west"),
            _aporia_copy("next-to-each-other", "east"),
            _aporia_copy("next-to-each-other", "west"),
        ],
        llm_router=router,
    )

    warnings: Final = [
        record.getMessage() for record in caplog.records if "listed between them" in record.getMessage()
    ]
    assert len(warnings) == 1, warnings
    assert "'split-pool'" in warnings[0], warnings[0]
