import re
from typing import Final

import httpx
import pytest

import litellm
from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler
from litellm.types.utils import admin_api_key_secret_reference
from tests.test_litellm_rust.messages.data import MESSAGES, MESSAGES_RESPONSE, call
from tests.test_litellm_rust.support.recording_server import RecordingServer, ResponseSpec
from tests.test_litellm_rust.support.routing import assert_served_natively

pytestmark = pytest.mark.requires_rust_extension

CAPABILITY_MODEL: Final = "claude-test-runtime-capabilities"
CLAMP_MODEL: Final = "claude-test-max-tokens-clamp"
AWS: Final = {
    "aws_access_key_id": "test",
    "aws_secret_access_key": "test",
    "aws_region_name": "us-east-1",
}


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


@pytest.mark.parametrize(
    ("model", "sent_id"),
    [
        pytest.param("anthropic/claude-sonnet-5", "functions.Bash:0", id="claude-name"),
        pytest.param("anthropic/kimi-k2", "functions.Bash:0", id="other-model"),
    ],
)
@pytest.mark.asyncio
async def test_replayed_tool_ids_are_kept_for_any_model_name_on_a_custom_base(
    server: RecordingServer, model: str, sent_id: str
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

    await call(server, model=model, messages=history)

    body, _ = sent(server)
    assert body["messages"] == [
        {"role": "user", "content": "run it"},
        {"role": "assistant", "content": [{"type": "tool_use", "id": sent_id, "name": "Bash", "input": {}}]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": sent_id, "content": "ok"}]},
    ]


@pytest.mark.asyncio
async def test_a_success_body_that_is_not_a_message_passes_through(server: RecordingServer) -> None:
    overloaded: Final = {"type": "error", "error": {"type": "overloaded_error", "message": "Overloaded"}}
    server.default_response = ResponseSpec(body=overloaded)

    response: Final = await call(server)

    assert_served_natively(server, response)
    assert isinstance(response, dict)
    assert {name: value for name, value in response.items() if name != "_hidden_params"} == {
        **overloaded,
        "stop_sequence": None,
    }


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
@pytest.mark.parametrize(
    ("model", "extra"),
    (
        ("edenai/openai/gpt-5", {}),
        ("aiand/any-model", {}),
        ("hosted_vllm/any-model", {"model_info": {"supported_endpoints": ["/v1/messages"]}}),
    ),
)
async def test_headers_scoped_to_a_native_messages_route_never_reach_other_routes(
    server: RecordingServer, model: str, extra: dict[str, object]
) -> None:
    provider: Final = model.partition("/")[0]
    await call(
        server,
        model=model,
        provider_specific_header=[
            {"custom_llm_provider": provider, "extra_headers": {"x-scoped": "yes"}},
            {
                "custom_llm_provider": provider,
                "extra_headers": {"authorization": "Bearer caller", "x-native": "no"},
                "native_anthropic_messages_only": True,
            },
        ],
        **extra,
    )

    _, headers = sent(server)
    assert headers["x-scoped"] == "yes"
    assert "x-native" not in headers
    assert headers["authorization"] != "Bearer caller"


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
async def test_optional_positional_body_parameters_reach_the_wire(server: RecordingServer) -> None:
    metadata: Final = {"user_id": "caller"}
    args: Final = (16, list(MESSAGES), "anthropic/claude-test", metadata, None, False, "Be brief", 0.25)

    response: Final = await litellm.anthropic_messages(*args, api_key="test-key", api_base=server.base_url)

    assert isinstance(response, dict)
    assert response["id"] == MESSAGES_RESPONSE["id"]
    body, _ = sent(server)
    assert (body["metadata"], body["system"], body["temperature"]) == (args[3], args[6], args[7])


@pytest.mark.asyncio
async def test_modify_params_clamps_a_positional_max_tokens_like_its_keyword_twin(
    server: RecordingServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    server.expected_requests = 2
    monkeypatch.setattr(litellm, "modify_params", True)
    monkeypatch.setitem(
        litellm.model_cost,
        CLAMP_MODEL,
        {"litellm_provider": "anthropic", "mode": "chat", "max_input_tokens": 200_000, "max_output_tokens": 1_000},
    )
    model: Final = f"anthropic/{CLAMP_MODEL}"

    await litellm.anthropic_messages(
        max_tokens=500_000, messages=list(MESSAGES), model=model, api_key="test-key", api_base=server.base_url
    )
    await litellm.anthropic_messages(500_000, list(MESSAGES), model, api_key="test-key", api_base=server.base_url)

    assert_served_natively(server, count=2)
    bodies: Final = [request.body for request in server.requests]
    assert [body["max_tokens"] for body in bodies if isinstance(body, dict)] == [1_000, 1_000]


@pytest.mark.asyncio
async def test_the_secret_behind_an_admin_oidc_env_api_key_reaches_the_provider(
    server: RecordingServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ANTHROPIC_SA_TOKEN", "env-token")
    reference: Final = admin_api_key_secret_reference(
        {"api_key": "oidc/env/ANTHROPIC_SA_TOKEN", "api_base": server.base_url}
    )["api_key"]

    await call(server, api_key=reference)

    _, headers = sent(server)
    assert headers["x-api-key"] == "env-token"


EFFORT_ONLY_SYSTEM_TURN: Final = {"role": "system", "content": [], "output_config": {"effort": "low"}}


@pytest.mark.parametrize(
    ("in_cost_map", "model_info", "sent_system"),
    [
        pytest.param(True, None, [EFFORT_ONLY_SYSTEM_TURN], id="cost_map_decides_without_a_deployment_flag"),
        pytest.param(True, {"supports_per_turn_effort": False}, [], id="deployment_turns_it_off"),
        pytest.param(False, {"supports_per_turn_effort": True}, [EFFORT_ONLY_SYSTEM_TURN], id="deployment_turns_it_on"),
    ],
)
@pytest.mark.asyncio
async def test_a_deployment_model_info_decides_whether_message_output_config_is_sent(
    in_cost_map: bool,
    model_info: dict[str, object] | None,
    sent_system: list[dict[str, object]],
    server: RecordingServer,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(
        litellm.model_cost,
        CAPABILITY_MODEL,
        {
            "litellm_provider": "anthropic",
            "mode": "chat",
            "supports_mid_conversation_system": True,
            "supports_per_turn_effort": in_cost_map,
        },
    )
    turns: Final = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}]

    await call(
        server,
        model=f"anthropic/{CAPABILITY_MODEL}",
        messages=[*turns, dict(EFFORT_ONLY_SYSTEM_TURN), {"role": "user", "content": "continue"}],
        extra_headers={"anthropic-beta": "per-turn-control-2026-07-01"},
        drop_params=True,
        model_info=model_info,
    )

    body, _ = sent(server)
    assert body["messages"] == [*turns, *sent_system, {"role": "user", "content": "continue"}]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("model", "thinking", "effort", "kept"),
    [
        pytest.param(
            "anthropic/claude-sonnet-4-5", {"type": "enabled", "budget_tokens": 1024}, {}, False, id="thinking-dropped"
        ),
        pytest.param(
            "hostinger_router/claude-sonnet-5",
            {"type": "enabled", "budget_tokens": 2000},
            {},
            True,
            id="registry-model-thinks-by-default",
        ),
        pytest.param(
            "aiand/claude-sonnet-4-5",
            {"type": "enabled", "budget_tokens": 1024},
            {},
            False,
            id="registry-thinking-dropped",
        ),
        pytest.param("anthropic/claude-sonnet-5-5", {"type": "adaptive"}, {}, True, id="model-thinks-by-default"),
        pytest.param("anthropic/claude-sonnet-4-5", None, {}, True, id="no-thinking-sent"),
        pytest.param(
            "anthropic/claude-sonnet-4-5",
            {"type": "adaptive"},
            {"output_config": {"effort": "high"}},
            True,
            id="effort-turns-thinking-back-on",
        ),
    ],
)
async def test_a_dropped_thinking_takes_the_clear_thinking_edit_along(
    server: RecordingServer,
    model: str,
    thinking: dict[str, object] | None,
    effort: dict[str, object],
    kept: bool,
) -> None:
    clear_thinking: Final = {"type": "clear_thinking_20251015"}
    clear_tool_uses: Final = {"type": "clear_tool_uses_20250919"}

    await call(
        server,
        model=model,
        max_tokens=4096,
        thinking=thinking,
        context_management={"edits": [clear_thinking, clear_tool_uses]},
        additional_drop_params=["thinking"],
        **effort,
    )

    body, _ = sent(server)
    assert body["context_management"] == {"edits": [*([clear_thinking] if kept else []), clear_tool_uses]}


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", (False, True), ids=("whole", "stream"))
@pytest.mark.parametrize(
    ("api_base", "text"),
    [
        pytest.param("http://[bad", "Invalid IPv6 URL", id="open-bracket"),
        pytest.param("http://[zz]/", "'zz' does not appear to be an IPv4 or IPv6 address", id="not-an-address"),
        pytest.param(
            "http://\u2100.com",
            "netloc '\u2100.com' contains invalid characters under NFKC normalization",
            id="normalized-delimiter",
        ),
    ],
)
async def test_an_api_base_urlsplit_refuses_raises_its_value_error(
    server: RecordingServer, stream: bool, api_base: str, text: str
) -> None:
    server.expected_requests = 0
    with pytest.raises(ValueError, match=re.escape(text)) as raised:
        await call(server, api_base=api_base, stream=stream)

    assert type(raised.value) is ValueError


class _UrlRecorder(AsyncHTTPHandler):
    def __init__(self) -> None:
        super().__init__()
        self.urls: Final[list[str]] = []

    async def post(self, url: str, **_: object) -> httpx.Response:  # kwargs-ok: stands in for the handler's own post
        self.urls.append(url)
        return httpx.Response(200, json=MESSAGES_RESPONSE, request=httpx.Request("POST", "http://sent.example"))


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("params", "sent_url"),
    [
        pytest.param(
            {"model": "anthropic/claude-sonnet-4-5", "api_base": " http://h/ "},
            " http://h/ /v1/messages",
            id="anthropic-spaces",
        ),
        pytest.param(
            {"model": "anthropic/claude-sonnet-4-5", "api_base": "http://h/v1/messages\n"},
            "http://h/v1/messages\n",
            id="anthropic-route-before-a-newline",
        ),
        pytest.param(
            {"model": "bedrock/anthropic.claude-sonnet-4-5-20250929-v1:0", "api_base": " http://h ", **AWS},
            " http://h /model/anthropic.claude-sonnet-4-5-20250929-v1:0/invoke",
            id="bedrock-spaces",
        ),
        pytest.param(
            {"model": "bedrock/mantle/anthropic.claude-sonnet-4-5", "api_base": "\x1fhttp://h\x1f", **AWS},
            "\x1fhttp://h\x1f/anthropic/v1/messages",
            id="bedrock-mantle-python-only-whitespace",
        ),
        pytest.param(
            {"model": "anthropic/claude-sonnet-4-5", "api_base": "http://h"}, "http://h/v1/messages", id="clean"
        ),
    ],
)
async def test_pythons_client_is_sent_the_api_base_as_the_caller_wrote_it(
    server: RecordingServer, params: dict[str, object], sent_url: str
) -> None:
    server.expected_requests = 0
    client: Final = _UrlRecorder()

    await call(server, client=client, **params)

    assert client.urls == [sent_url]


@pytest.mark.asyncio
@pytest.mark.parametrize("value", ("caf\u00e9", "a\u200d\u200db"))
async def test_a_header_pythons_codec_refuses_carries_the_codec_error(server: RecordingServer, value: str) -> None:
    server.expected_requests = 0
    with pytest.raises(UnicodeEncodeError) as expected:
        value.encode("ascii")

    with pytest.raises(Exception) as raised:  # noqa: PT011, B017  # the mapped class is main's, the chained text is what is pinned
        await call(server, extra_headers={"x-tag": value})

    assert str(expected.value) in str(raised.value)
