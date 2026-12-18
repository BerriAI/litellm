import json
import uuid
from typing import Final

import anthropic
import pytest
from integration._support.client import Gateway
from integration._support.safeguards_rig import native_message, native_stream_frames, text_block
from integration._support.wire import Reply, Wire, wire_server
from pydantic import JsonValue, TypeAdapter

from litellm.constants import (
    DEFAULT_REASONING_EFFORT_HIGH_THINKING_BUDGET,
    DEFAULT_REASONING_EFFORT_LOW_THINKING_BUDGET,
)

_JSON_OBJECT: Final = TypeAdapter(dict[str, JsonValue])
_ADAPTIVE: Final[dict[str, JsonValue]] = {"type": "adaptive"}
_LEGACY: Final[dict[str, JsonValue]] = {"type": "enabled", "budget_tokens": 1024}
_EFFORT_LOW: Final[dict[str, JsonValue]] = {"effort": "low"}
_CLAUDE_CODE_FIELDS: Final[dict[str, JsonValue]] = {"output_config": _EFFORT_LOW, "temperature": 0.2}
_LOW_BUDGET: Final[dict[str, JsonValue]] = {
    "type": "enabled",
    "budget_tokens": DEFAULT_REASONING_EFFORT_LOW_THINKING_BUDGET,
}
_MAX_TOKENS: Final = 4096
_HIGH_BUDGET: Final[dict[str, JsonValue]] = {
    "type": "enabled",
    "budget_tokens": min(DEFAULT_REASONING_EFFORT_HIGH_THINKING_BUDGET, _MAX_TOKENS - 1),
}


def _reply(identity: str, backend: str, stream: bool) -> Reply:
    message: Final = native_message(identity, content=(text_block("Done."),), stop_reason="end_turn", model=backend)
    if stream:
        return Reply(content_type="text/event-stream", chunks=native_stream_frames(message))
    return Reply(body=json.dumps(message).encode())


def _only_body(wire: Wire) -> dict[str, JsonValue]:
    received: Final = wire.drain()
    assert [(request.method, request.target) for request in received] == [("POST", "/v1/messages")]
    return _JSON_OBJECT.validate_json(received[0].body)


@pytest.mark.parametrize(
    ("flags", "call_flagged", "thinking", "extra_fields", "stream", "expected"),
    [
        pytest.param(
            {"supports_adaptive_thinking": True},
            True,
            _ADAPTIVE,
            _CLAUDE_CODE_FIELDS,
            False,
            (_ADAPTIVE, _EFFORT_LOW, 0.2),
            id="adaptive-flag-forwards-effort",
        ),
        pytest.param(
            {"supports_adaptive_thinking": True},
            True,
            _ADAPTIVE,
            _CLAUDE_CODE_FIELDS,
            True,
            (_ADAPTIVE, _EFFORT_LOW, 0.2),
            id="adaptive-flag-forwards-effort-stream",
        ),
        pytest.param(
            {"supports_reasoning": True},
            True,
            _ADAPTIVE,
            _CLAUDE_CODE_FIELDS,
            False,
            (_LOW_BUDGET, None, None),
            id="reasoning-flag-translates-to-budget",
        ),
        pytest.param(
            {"supports_adaptive_thinking": True, "supports_reasoning": True},
            False,
            _ADAPTIVE,
            _CLAUDE_CODE_FIELDS,
            False,
            (None, None, 0.2),
            id="unflagged-twin-still-strips",
        ),
        pytest.param(
            {"supports_adaptive_thinking": True},
            True,
            _LEGACY,
            {"temperature": 0.2},
            False,
            (_LEGACY, None, None),
            id="legacy-thinking-verbatim",
        ),
        pytest.param(
            {"supports_adaptive_thinking": True},
            True,
            None,
            {"reasoning_effort": "high", "temperature": 0.2},
            False,
            (_HIGH_BUDGET, None, None),
            id="adaptive-flag-reasoning-effort-alias-drops-temperature",
        ),
        pytest.param(
            {"supports_reasoning": True},
            True,
            None,
            _CLAUDE_CODE_FIELDS,
            False,
            (_LOW_BUDGET, None, None),
            id="reasoning-flag-translates-effort-only-to-budget",
        ),
        pytest.param(
            {"supports_reasoning": True},
            True,
            {"type": "disabled"},
            {"output_config": _EFFORT_LOW},
            False,
            (None, None, None),
            id="reasoning-flag-keeps-disabled-thinking",
        ),
        pytest.param(
            {"supports_reasoning": True},
            True,
            None,
            {"output_config": {"effort": "unreleased-effort-level"}},
            False,
            (None, None, None),
            id="reasoning-flag-drops-unknown-effort",
        ),
    ],
)
async def test_native_passthrough_honors_the_called_deployments_reasoning_flags(
    gateway: Gateway,
    flags: dict[str, JsonValue],
    call_flagged: bool,
    thinking: dict[str, JsonValue] | None,
    extra_fields: dict[str, JsonValue],
    stream: bool,
    expected: tuple[JsonValue, JsonValue, JsonValue],
) -> None:
    marker: Final = uuid.uuid4().hex
    backend: Final = f"example/reasoning-model-{marker}"
    with wire_server(lambda _: _reply(marker, backend, stream)) as wire, gateway.scenario() as scenario:
        flagged, unflagged = (
            scenario.model(
                model=f"hosted_vllm/{backend}",
                api_base=wire.url + "/v1",
                api_key="synthetic-hosted-vllm-key",
                drop_params=True,
                model_info={"supported_endpoints": ["/v1/messages", "/v1/chat/completions"], **extra},
            )
            for extra in (flags, {})
        )
        client: Final = anthropic.AsyncAnthropic(
            base_url=str(gateway.client.base_url), api_key=gateway.key, max_retries=0
        )
        response: Final = await client.messages.create(
            model=flagged if call_flagged else unflagged,
            max_tokens=_MAX_TOKENS,
            messages=[{"role": "user", "content": f"Say done {marker}"}],
            extra_body=extra_fields if thinking is None else {**extra_fields, "thinking": thinking},
            stream=stream,
        )
        if isinstance(response, anthropic.AsyncStream):
            assert [event.type async for event in response][-1] == "message_stop"
        else:
            assert response.id == f"msg_{marker}"
        body: Final = _only_body(wire)
        assert (body.get("thinking"), body.get("output_config"), body.get("temperature")) == expected
