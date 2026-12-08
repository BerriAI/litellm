from typing import Final

import pytest

import litellm
from tests.test_litellm_rust.messages.data import MESSAGES, MESSAGES_RESPONSE, call
from tests.test_litellm_rust.support.recording_server import RecordingServer
from tests.test_litellm_rust.support.routing import assert_served_natively

pytestmark = pytest.mark.requires_rust_extension

CAPABILITY_MODEL: Final = "claude-test-runtime-capabilities"


def sent(server: RecordingServer) -> tuple[dict[str, object], dict[str, str]]:
    assert_served_natively(server)
    request: Final = server.requests[0]
    assert isinstance(request.body, dict)
    return request.body, request.headers


def capabilities(monkeypatch: pytest.MonkeyPatch, *, sampling: bool) -> None:
    monkeypatch.setitem(
        litellm.model_cost,
        CAPABILITY_MODEL,
        {"litellm_provider": "anthropic", "mode": "chat", "supports_sampling_params": sampling},
    )


@pytest.mark.asyncio
async def test_replayed_history_is_cleaned_but_keeps_a_claude_models_tool_ids_on_a_custom_base(
    server: RecordingServer,
) -> None:
    history: Final = [
        {"role": "user", "content": "run it"},
        {
            "role": "assistant",
            "content": [
                {"type": "text", "text": ""},
                {
                    "type": "tool_use",
                    "id": "functions.Bash:0",
                    "name": "Bash",
                    "input": {},
                    "provider_specific_fields": {"x": 1},
                },
            ],
        },
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "functions.Bash:0", "content": "ok"}]},
    ]

    await call(server, messages=history)

    body, _ = sent(server)
    assert body["messages"] == [
        {"role": "user", "content": "run it"},
        {"role": "assistant", "content": [{"type": "tool_use", "id": "functions.Bash:0", "name": "Bash", "input": {}}]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "functions.Bash:0", "content": "ok"}]},
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", [True, False])
async def test_replayed_tool_ids_reach_a_non_claude_model_on_its_own_host_unchanged(
    server: RecordingServer, asynchronous: bool
) -> None:
    history: Final = [
        {"role": "user", "content": "run it"},
        {"role": "assistant", "content": [{"type": "tool_use", "id": "functions.Bash:0", "name": "Bash", "input": {}}]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "functions.Bash:0", "content": "ok"}]},
    ]

    await call(server, asynchronous=asynchronous, model="anthropic/moonshotai/kimi-k2.7-code", messages=history)

    body, _ = sent(server)
    assert body["messages"] == history


@pytest.mark.asyncio
async def test_provider_specific_headers_scoped_to_anthropic_reach_the_wire(server: RecordingServer) -> None:
    await call(
        server,
        provider_specific_header=[
            {"custom_llm_provider": "anthropic, azure_ai", "extra_headers": {"x-scoped": "yes"}},
            {"custom_llm_provider": "openai", "extra_headers": {"x-other": "no"}},
        ],
    )

    _, headers = sent(server)
    assert headers["x-scoped"] == "yes"
    assert "x-other" not in headers


@pytest.mark.asyncio
async def test_scoped_headers_override_extra_headers_which_override_forwarded_headers(server: RecordingServer) -> None:
    await call(
        server,
        headers={"x-priority": "forwarded", "x-forwarded-only": "kept"},
        extra_headers={"x-priority": "extra", "x-extra-only": "kept"},
        provider_specific_header={"custom_llm_provider": "anthropic", "extra_headers": {"x-priority": "scoped"}},
    )

    _, headers = sent(server)
    assert {name: headers.get(name) for name in ("x-priority", "x-forwarded-only", "x-extra-only")} == {
        "x-priority": "scoped",
        "x-forwarded-only": "kept",
        "x-extra-only": "kept",
    }


@pytest.mark.asyncio
async def test_model_capabilities_are_read_from_model_cost_at_call_time(
    server: RecordingServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    server.expected_requests = 2
    model: Final = f"anthropic/{CAPABILITY_MODEL}"

    capabilities(monkeypatch, sampling=True)
    await call(server, model=model, temperature=0.2, drop_params=True)
    capabilities(monkeypatch, sampling=False)
    await call(server, model=model, temperature=0.2, drop_params=True)

    assert_served_natively(server, count=2)
    first, second = (request.body for request in server.requests)
    assert isinstance(first, dict)
    assert first["temperature"] == 0.2
    assert second == {name: value for name, value in first.items() if name != "temperature"}


@pytest.mark.asyncio
async def test_global_drop_params_drops_unsupported_params(
    server: RecordingServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    capabilities(monkeypatch, sampling=False)
    monkeypatch.setattr(litellm, "drop_params", True)

    await call(server, model=f"anthropic/{CAPABILITY_MODEL}", top_k=5)

    body, _ = sent(server)
    assert "top_k" not in body


@pytest.mark.asyncio
async def test_unsupported_params_are_rejected_before_io_without_drop_params(
    server: RecordingServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    capabilities(monkeypatch, sampling=False)
    monkeypatch.setattr(litellm, "drop_params", False)
    server.expected_requests = 0

    with pytest.raises(litellm.BadRequestError, match="top_k"):
        await call(server, model=f"anthropic/{CAPABILITY_MODEL}", top_k=5)

    assert server.requests == []


@pytest.mark.asyncio
async def test_an_unknown_deferred_tools_setting_is_rejected_before_io_without_drop_params(
    server: RecordingServer,
) -> None:
    server.expected_requests = 0

    with pytest.raises(litellm.BadRequestError, match="passthrough, native, emulate, drop"):
        await call(server, model_info={"deferred_tools": "loaded"})

    assert server.requests == []


@pytest.mark.asyncio
async def test_an_unknown_deferred_tools_setting_is_ignored_under_drop_params(server: RecordingServer) -> None:
    await call(server, model_info={"deferred_tools": "loaded"}, drop_params=True)

    sent(server)


@pytest.mark.asyncio
@pytest.mark.parametrize("setting", ["emulate", "native", "drop"])
async def test_a_deferred_tools_setting_but_passthrough_is_rejected_before_io_without_drop_params(
    server: RecordingServer, setting: str
) -> None:
    server.expected_requests = 0

    with pytest.raises(litellm.BadRequestError, match="Provider anthropic takes /v1/messages natively"):
        await call(server, model_info={"deferred_tools": setting})

    assert server.requests == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "setting, drop_params",
    [("passthrough", False), ("emulate", True)],
    ids=["passthrough", "emulate_under_drop_params"],
)
async def test_a_native_messages_route_sends_deferred_tools_as_sent_under_passthrough_or_drop_params(
    server: RecordingServer, setting: str, drop_params: bool
) -> None:
    tools: Final = [{"name": "Lookup", "input_schema": {"type": "object"}, "defer_loading": True}]

    await call(server, model_info={"deferred_tools": setting}, drop_params=drop_params, tools=tools)

    body, _ = sent(server)
    assert body["tools"] == tools


@pytest.mark.asyncio
async def test_a_positional_model_sends_deferred_tools_as_sent_under_passthrough(server: RecordingServer) -> None:
    tools: Final = [{"name": "Lookup", "input_schema": {"type": "object"}, "defer_loading": True}]

    await litellm.anthropic_messages(
        16,
        list(MESSAGES),
        "anthropic/claude-test",
        tools=tools,
        model_info={"deferred_tools": "passthrough"},
        api_key="test-key",
        api_base=server.base_url,
    )

    body, _ = sent(server)
    assert body["tools"] == tools


@pytest.mark.asyncio
async def test_a_positional_model_with_an_unusable_deferred_tools_setting_is_rejected_before_io(
    server: RecordingServer,
) -> None:
    server.expected_requests = 0

    with pytest.raises(litellm.BadRequestError, match="Provider anthropic takes /v1/messages natively"):
        await litellm.anthropic_messages(
            16,
            list(MESSAGES),
            "anthropic/claude-test",
            model_info={"deferred_tools": "emulate"},
            api_key="test-key",
            api_base=server.base_url,
        )

    assert server.requests == []


@pytest.mark.asyncio
async def test_optional_positional_body_parameters_reach_the_wire(server: RecordingServer) -> None:
    metadata: Final = {"user_id": "caller"}
    args: Final = (16, list(MESSAGES), "anthropic/claude-test", metadata, None, False, "Be brief", 0.25)

    response: Final = await litellm.anthropic_messages(*args, api_key="test-key", api_base=server.base_url)

    assert isinstance(response, dict)
    assert response["id"] == MESSAGES_RESPONSE["id"]
    body, _ = sent(server)
    assert (body["metadata"], body["system"], body["temperature"]) == (args[3], args[6], args[7])
