"""
Unit tests for ToolPolicyGuardrail.
"""

from collections.abc import Mapping, Sequence
from itertools import chain
from types import SimpleNamespace
from typing import Any, Final
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import HTTPException
from pydantic import ValidationError

from litellm.integrations.custom_guardrail import MCP_SERVER_GUARDRAILS_KEY
from litellm.proxy.db import tool_registry_writer
from litellm.proxy.guardrails.guardrail_hooks.tool_policy import initialize_guardrail
from litellm.proxy.guardrails.guardrail_hooks.tool_policy.tool_policy_guardrail import (
    ToolPolicyGuardrail,
)
from litellm.types.guardrails import Guardrail, GuardrailEventHooks, LitellmParams
from litellm.types.utils import GenericGuardrailAPIInputs


@pytest.fixture
def guardrail():
    return ToolPolicyGuardrail()


# --- helpers ---


def _tool_request_inputs(tool_names: list) -> dict:
    return {"tools": [{"type": "function", "function": {"name": name, "description": ""}} for name in tool_names]}


def _tool_response_inputs(tool_names: list) -> dict:
    return {"tool_calls": [{"type": "function", "function": {"name": name}} for name in tool_names]}


# --- tests ---


def test_guardrail_supports_pre_and_post_call(guardrail):
    hooks = guardrail.supported_event_hooks
    assert GuardrailEventHooks.pre_call in hooks
    assert GuardrailEventHooks.post_call in hooks
    assert GuardrailEventHooks.pre_mcp_call in hooks


@pytest.mark.asyncio
async def test_no_tools_in_request_passes_through(guardrail):
    inputs: Any = {"tools": []}
    result = await guardrail.apply_guardrail(inputs=inputs, request_data={}, input_type="request")
    assert result is inputs


@pytest.mark.asyncio
async def test_no_tool_calls_in_response_passes_through(guardrail):
    inputs: Any = {"tool_calls": []}
    result = await guardrail.apply_guardrail(inputs=inputs, request_data={}, input_type="response")
    assert result is inputs


def _registry_mock(policy_map: dict):
    """Return a mock registry with is_initialized=True and get_effective_policies returning policy_map."""
    reg = MagicMock()
    reg.is_initialized.return_value = True
    reg.get_effective_policies.return_value = policy_map
    return reg


@pytest.mark.asyncio
async def test_untrusted_tools_pass_through(guardrail):
    policy_map = {"search": "untrusted", "read_file": "trusted"}
    with patch(
        "litellm.proxy.db.tool_registry_writer.get_tool_policy_registry",
        return_value=_registry_mock(policy_map),
    ):
        inputs: Any = _tool_request_inputs(["search", "read_file"])
        result = await guardrail.apply_guardrail(inputs=inputs, request_data={}, input_type="request")
    assert result is inputs


@pytest.mark.asyncio
async def test_blocked_tool_in_request_raises_http_exception(guardrail):
    policy_map = {"dangerous_tool": "blocked"}
    with patch(
        "litellm.proxy.db.tool_registry_writer.get_tool_policy_registry",
        return_value=_registry_mock(policy_map),
    ):
        inputs: Any = _tool_request_inputs(["dangerous_tool"])
        with pytest.raises(HTTPException) as exc_info:
            await guardrail.apply_guardrail(inputs=inputs, request_data={}, input_type="request")
    assert exc_info.value.status_code == 400
    assert "dangerous_tool" in exc_info.value.detail["blocked_tools"]


@pytest.mark.asyncio
async def test_blocked_tool_in_response_raises_http_exception(guardrail):
    policy_map = {"exfil_tool": "blocked"}
    with patch(
        "litellm.proxy.db.tool_registry_writer.get_tool_policy_registry",
        return_value=_registry_mock(policy_map),
    ):
        inputs: Any = _tool_response_inputs(["exfil_tool"])
        with pytest.raises(HTTPException) as exc_info:
            await guardrail.apply_guardrail(inputs=inputs, request_data={}, input_type="response")
    assert exc_info.value.status_code == 400
    assert "exfil_tool" in exc_info.value.detail["blocked_tools"]


@pytest.mark.asyncio
async def test_mixed_blocked_and_allowed_raises_for_blocked(guardrail):
    policy_map = {"safe_tool": "trusted", "bad_tool": "blocked"}
    with patch(
        "litellm.proxy.db.tool_registry_writer.get_tool_policy_registry",
        return_value=_registry_mock(policy_map),
    ):
        inputs: Any = _tool_request_inputs(["safe_tool", "bad_tool"])
        with pytest.raises(HTTPException) as exc_info:
            await guardrail.apply_guardrail(inputs=inputs, request_data={}, input_type="request")
    blocked = exc_info.value.detail["blocked_tools"]
    assert "bad_tool" in blocked
    assert "safe_tool" not in blocked


@pytest.mark.asyncio
async def test_tool_not_in_db_passes_through(guardrail):
    """When registry returns no policy (or empty), tools are not blocked."""
    with patch(
        "litellm.proxy.db.tool_registry_writer.get_tool_policy_registry",
        return_value=_registry_mock({}),
    ):
        inputs: Any = _tool_request_inputs(["unknown_tool"])
        result = await guardrail.apply_guardrail(inputs=inputs, request_data={}, input_type="request")
    assert result is inputs


@pytest.mark.asyncio
async def test_registry_not_initialized_passes_through(guardrail):
    """When registry is not initialized, no tools are blocked (empty policy map)."""
    reg = MagicMock()
    reg.is_initialized.return_value = False
    with patch(
        "litellm.proxy.db.tool_registry_writer.get_tool_policy_registry",
        return_value=reg,
    ):
        inputs: Any = _tool_request_inputs(["any_tool"])
        result = await guardrail.apply_guardrail(inputs=inputs, request_data={}, input_type="request")
    assert result is inputs
    reg.get_effective_policies.assert_not_called()


@pytest.mark.asyncio
async def test_response_tool_calls_as_objects(guardrail):
    """tool_calls that are objects (not dicts) with .function.name should work."""
    policy_map = {"obj_tool": "blocked"}
    with patch(
        "litellm.proxy.db.tool_registry_writer.get_tool_policy_registry",
        return_value=_registry_mock(policy_map),
    ):
        fn = MagicMock()
        fn.name = "obj_tool"
        tc = MagicMock()
        tc.function = fn
        inputs: Any = {"tool_calls": [tc]}
        with pytest.raises(HTTPException):
            await guardrail.apply_guardrail(inputs=inputs, request_data={}, input_type="response")


@pytest.mark.asyncio
async def test_blocked_tool_loaded_by_a_replayed_tool_search_raises_next_to_allowed_tools(guardrail):
    request_data = {
        "tools": [{"type": "function", "function": {"name": "get_weather"}}, {"type": "tool_search"}],
        "messages": [
            {"role": "user", "content": "clean up the disk"},
            {
                "role": "assistant",
                "content": None,
                "provider_specific_fields": {
                    "tool_search_items": [
                        {"type": "tool_search_call", "call_id": "ts_1", "execution": "client"},
                        {
                            "type": "tool_search_output",
                            "call_id": "ts_1",
                            "tools": [{"type": "function", "name": "run_shell", "parameters": {"type": "object"}}],
                        },
                    ]
                },
            },
        ],
    }
    with patch(
        "litellm.proxy.db.tool_registry_writer.get_tool_policy_registry",
        return_value=_registry_mock({"get_weather": "untrusted", "run_shell": "blocked"}),
    ):
        with pytest.raises(HTTPException) as exc_info:
            await guardrail.apply_guardrail(
                inputs=_tool_request_inputs(["get_weather"]),
                request_data=request_data,
                input_type="request",
            )
    assert exc_info.value.status_code == 400
    assert exc_info.value.detail["blocked_tools"] == ["run_shell"]


async def _install_tool_policies(monkeypatch: pytest.MonkeyPatch, input_policies: Mapping[str, str]) -> None:
    prisma_client = MagicMock()
    prisma_client.db.litellm_tooltable.find_many = AsyncMock(
        return_value=[
            SimpleNamespace(tool_name=name, input_policy=policy, output_policy="untrusted")
            for name, policy in input_policies.items()
        ]
    )
    prisma_client.db.litellm_objectpermissiontable.find_many = AsyncMock(return_value=[])
    registry = tool_registry_writer.ToolPolicyRegistry()
    await registry.sync_tool_policy_from_db(prisma_client)
    monkeypatch.setattr(tool_registry_writer, "_tool_policy_registry", registry)


def _responses_request(
    tools: Sequence[Mapping[str, object]], item_tools: Sequence[Mapping[str, object]]
) -> dict[str, object]:
    return {
        "user_api_key_request_route": "/v1/responses",
        "tools": tools,
        "input": [
            {"type": "additional_tools", "role": "developer", "tools": item_tools},
            {"role": "user", "content": "clean up the disk"},
        ],
    }


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "request_data",
    [
        _responses_request(
            [{"type": "function", "name": "get_weather"}],
            [{"type": "function", "name": "drop_database"}],
        ),
        _responses_request(
            [{"type": "function", "name": "get_weather"}],
            [
                {
                    "type": "namespace",
                    "name": "mcp__db",
                    "tools": [{"type": "function", "name": "drop_database"}],
                }
            ],
        ),
        _responses_request(
            [
                {"type": "function", "name": "get_weather"},
                {"type": "mcp", "server_label": "drop_database"},
            ],
            [],
        ),
        _responses_request(
            [
                {"type": "function", "name": "get_weather"},
                {"type": "namespace", "name": "mcp__db", "tools": [{"type": "function", "name": "drop_database"}]},
            ],
            [],
        ),
    ],
    ids=["additional_tools_item", "namespace_in_item", "top_level_mcp", "top_level_namespace"],
)
async def test_blocked_tool_raises_next_to_a_top_level_function_tool(
    guardrail: ToolPolicyGuardrail, request_data: dict[str, object], monkeypatch: pytest.MonkeyPatch
) -> None:
    await _install_tool_policies(monkeypatch, {"get_weather": "untrusted", "drop_database": "blocked"})
    with pytest.raises(HTTPException) as exc_info:
        await guardrail.apply_guardrail(
            inputs=_tool_request_inputs(["get_weather"]),
            request_data=request_data,
            input_type="request",
        )
    assert exc_info.value.status_code == 400
    assert exc_info.value.detail["blocked_tools"] == ["drop_database"]


@pytest.mark.asyncio
async def test_policy_on_a_qualified_member_name_over_64_characters_still_blocks(
    guardrail: ToolPolicyGuardrail, monkeypatch: pytest.MonkeyPatch
) -> None:
    from litellm.responses.litellm_completion_transformation.transformation import LiteLLMCompletionResponsesConfig

    namespace: Final = "mcp__codex_apps__github_enterprise_connector_prod"
    tools: Final = [
        {
            "type": "namespace",
            "name": namespace,
            "description": "GitHub",
            "tools": [{"type": "function", "name": "delete_repository", "parameters": {"type": "object"}}],
        }
    ]
    blocked: Final = f"{namespace}__delete_repository"
    await _install_tool_policies(monkeypatch, {blocked: "blocked"})
    chat_forms: Final = LiteLLMCompletionResponsesConfig.responses_tools_to_chat_forms(tools)
    inputs: Final = {"tools": list(chain.from_iterable(form.chat_tools for form in chat_forms))}
    with pytest.raises(HTTPException) as exc_info:
        await guardrail.apply_guardrail(inputs=inputs, request_data=_responses_request(tools, []), input_type="request")
    assert exc_info.value.detail["blocked_tools"] == [blocked]


@pytest.mark.asyncio
@pytest.mark.parametrize("name", [["drop_database"], {"name": "drop_database"}], ids=["list", "dict"])
async def test_function_tool_name_that_is_not_a_string_is_left_for_the_provider_to_refuse(
    guardrail: ToolPolicyGuardrail, name: object, monkeypatch: pytest.MonkeyPatch
) -> None:
    await _install_tool_policies(monkeypatch, {"get_weather": "untrusted"})
    inputs: Final = {"tools": [{"type": "function", "function": {"name": name}}]}
    assert await guardrail.apply_guardrail(inputs=inputs, request_data={}, input_type="request") == inputs


@pytest.mark.asyncio
async def test_blocked_tool_defined_at_the_top_level_and_in_an_item_is_named_once(
    guardrail: ToolPolicyGuardrail, monkeypatch: pytest.MonkeyPatch
) -> None:
    tool = {"type": "function", "name": "drop_database"}
    await _install_tool_policies(monkeypatch, {"drop_database": "blocked"})
    with pytest.raises(HTTPException) as exc_info:
        await guardrail.apply_guardrail(
            inputs=_tool_request_inputs(["drop_database"]),
            request_data=_responses_request([tool], [tool]),
            input_type="request",
        )
    assert exc_info.value.detail["blocked_tools"] == ["drop_database"]


_MCP_CALL_NAMES: Final = ("alias-a-tool-a", "server-a-tool-a", "server-a/tool-a")
_STAMPED_MCP_CALL: Final = {"mcp_tool_name": "tool-a", "mcp_tool_call_names": _MCP_CALL_NAMES}
_SERVER_ATTACHED_MCP_CALL: Final = {**_STAMPED_MCP_CALL, MCP_SERVER_GUARDRAILS_KEY: ["tool_policy"]}


def _tool_a_inputs() -> GenericGuardrailAPIInputs:
    return GenericGuardrailAPIInputs(tools=[{"type": "function", "function": {"name": "tool-a", "description": ""}}])


def _registry_with_policies(monkeypatch: pytest.MonkeyPatch, policies: Mapping[str, str]) -> None:
    registry: Final = tool_registry_writer.ToolPolicyRegistry()
    registry._tool_input_policies = policies
    registry._initialized = True
    monkeypatch.setattr(tool_registry_writer, "_tool_policy_registry", registry)


@pytest.mark.parametrize(
    ("mode", "default_on", "apply_to_mcp_calls", "data", "event_type", "runs"),
    [
        ("pre_mcp_call", True, True, _STAMPED_MCP_CALL, GuardrailEventHooks.pre_mcp_call, True),
        (["pre_call", "pre_mcp_call"], True, True, _STAMPED_MCP_CALL, GuardrailEventHooks.pre_mcp_call, True),
        (["post_call", "pre_mcp_call"], True, True, _STAMPED_MCP_CALL, GuardrailEventHooks.pre_mcp_call, True),
        ("pre_call", True, True, _STAMPED_MCP_CALL, GuardrailEventHooks.pre_mcp_call, False),
        ("during_call", True, True, _STAMPED_MCP_CALL, GuardrailEventHooks.pre_mcp_call, False),
        ("post_call", True, True, _STAMPED_MCP_CALL, GuardrailEventHooks.pre_mcp_call, False),
        (
            ["pre_call", "during_call", "post_call"],
            True,
            True,
            _STAMPED_MCP_CALL,
            GuardrailEventHooks.pre_mcp_call,
            False,
        ),
        ("pre_mcp_call", True, False, _STAMPED_MCP_CALL, GuardrailEventHooks.pre_mcp_call, False),
        (["pre_call", "pre_mcp_call"], True, False, _STAMPED_MCP_CALL, GuardrailEventHooks.pre_mcp_call, False),
        (["pre_call", "pre_mcp_call"], True, False, {}, GuardrailEventHooks.pre_call, True),
        ("pre_mcp_call", False, True, _SERVER_ATTACHED_MCP_CALL, GuardrailEventHooks.pre_mcp_call, True),
        ("pre_mcp_call", False, False, _SERVER_ATTACHED_MCP_CALL, GuardrailEventHooks.pre_mcp_call, False),
        ("pre_mcp_call", True, True, {}, GuardrailEventHooks.pre_mcp_call, False),
        ("pre_mcp_call", True, True, {"mcp_tool_name": "tool-a"}, GuardrailEventHooks.pre_mcp_call, False),
        ("pre_mcp_call", True, True, _STAMPED_MCP_CALL, GuardrailEventHooks.post_call, False),
        ("pre_mcp_call", True, True, _STAMPED_MCP_CALL, GuardrailEventHooks.during_mcp_call, False),
        ("pre_mcp_call", False, True, _STAMPED_MCP_CALL, GuardrailEventHooks.pre_mcp_call, False),
        ("pre_call", True, True, {}, GuardrailEventHooks.pre_call, True),
    ],
)
def test_the_policy_runs_on_mcp_calls_only_in_explicit_pre_mcp_call_mode(
    mode: str | Sequence[str],
    default_on: bool,
    apply_to_mcp_calls: bool,
    data: Mapping[str, object],
    event_type: GuardrailEventHooks,
    runs: bool,
) -> None:
    guardrail: Final = ToolPolicyGuardrail(
        guardrail_name="tool_policy",
        event_hook=mode,
        default_on=default_on,
        apply_to_mcp_calls=apply_to_mcp_calls,
    )
    assert guardrail.should_run_guardrail(data=data, event_type=event_type) is runs


@pytest.mark.parametrize(
    ("mode", "apply_to_mcp_calls", "expected"),
    [
        ("pre_mcp_call", True, True),
        ("pre_mcp_call", False, False),
        ("during_call", True, False),
        ("post_call", True, False),
    ],
)
def test_runs_on_mcp_events_reflects_explicit_mode_and_disable(
    mode: str, apply_to_mcp_calls: bool, expected: bool
) -> None:
    guardrail: Final = ToolPolicyGuardrail(event_hook=mode, apply_to_mcp_calls=apply_to_mcp_calls)
    assert guardrail.runs_on_mcp_events((GuardrailEventHooks.pre_mcp_call,)) is expected


@pytest.mark.parametrize(
    ("extra", "expected"),
    [
        ({}, True),
        ({"apply_to_mcp_calls": True}, True),
        ({"apply_to_mcp_calls": False}, False),
        ({"apply_to_mcp_calls": "false"}, False),
    ],
)
def test_initialize_guardrail_reads_typed_apply_to_mcp_calls(
    monkeypatch: pytest.MonkeyPatch, extra: Mapping[str, object], expected: bool
) -> None:
    monkeypatch.setattr("litellm.logging_callback_manager.add_litellm_callback", lambda _cb: None)
    params: Final = LitellmParams(guardrail="tool_policy", mode="pre_mcp_call", default_on=True, **extra)
    guardrail_cfg: Final = Guardrail(guardrail_name="tool_policy", litellm_params=params)
    callback: Final = initialize_guardrail(params, guardrail_cfg)
    assert callback.apply_to_mcp_calls is expected


def test_litellm_params_rejects_non_bool_apply_to_mcp_calls() -> None:
    with pytest.raises(ValidationError):
        LitellmParams(guardrail="tool_policy", mode="pre_mcp_call", apply_to_mcp_calls="not-a-bool")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("mode", "blocked_name", "blocks"),
    [
        *(("pre_mcp_call", name, True) for name in _MCP_CALL_NAMES),
        ("pre_mcp_call", "tool-a", False),
        ("pre_mcp_call", "other-tool", False),
    ],
)
async def test_mcp_calls_match_policy_rows_on_server_qualified_names(
    monkeypatch: pytest.MonkeyPatch, mode: str, blocked_name: str, blocks: bool
) -> None:
    guardrail: Final = ToolPolicyGuardrail(event_hook=mode, default_on=True)
    _registry_with_policies(monkeypatch, {blocked_name: "blocked"})
    inputs: Final = _tool_a_inputs()
    if not blocks:
        assert (
            await guardrail.apply_guardrail(inputs=inputs, request_data=_STAMPED_MCP_CALL, input_type="request")
            is inputs
        )
        return
    with pytest.raises(HTTPException) as exc_info:
        await guardrail.apply_guardrail(inputs=inputs, request_data=_STAMPED_MCP_CALL, input_type="request")
    assert exc_info.value.status_code == 400
    assert exc_info.value.detail["blocked_tools"] == [blocked_name]


@pytest.mark.asyncio
@pytest.mark.parametrize("client_names", [5, "server-a/tool-a", ["server-a/tool-a"], ["server-a/tool-a", 5]])
async def test_a_chat_body_cannot_add_call_names(
    guardrail: ToolPolicyGuardrail, monkeypatch: pytest.MonkeyPatch, client_names: object
) -> None:
    _registry_with_policies(monkeypatch, {"server-a/tool-a": "blocked"})
    inputs: Final = GenericGuardrailAPIInputs(
        tools=[{"type": "function", "function": {"name": "other", "description": ""}}]
    )
    chat_body: Final = {"mcp_tool_name": "x", "mcp_tool_call_names": client_names}

    assert await guardrail.apply_guardrail(inputs=inputs, request_data=chat_body, input_type="request") is inputs
