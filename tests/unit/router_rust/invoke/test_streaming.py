from collections.abc import AsyncIterator, Iterator
from types import MappingProxyType
from typing import Final

import pytest

import litellm
from litellm.responses.streaming_iterator import drain_logging_tasks
from litellm.router_config import build_router_config
from litellm.router_python_host import python_host
from litellm.router_rust.core import RustCore
from litellm.router_rust.invoke.streaming import StreamAttempt, wrap_anthropic_stream
from litellm.types.utils import StandardLoggingPayload
from tests.unit.test_router.core.scripted_host import ScriptedHost, deployment, rate_limit, rust_core
from tests.unit.test_router.core.streaming_helpers import chat_stream, collect_texts, request_logging


@pytest.fixture
def stream_attempt() -> Iterator[StreamAttempt]:
    core: Final = RustCore.build(build_router_config(MappingProxyType({"model_list": []})), python_host)
    yield StreamAttempt(
        core=core,
        op="anthropic_messages",
        request=MappingProxyType({"model": "claude"}),
        kwargs=MappingProxyType({"stream": True}),
        group="claude",
        order=None,
        depth=0,
        level=0,
        deployment_id=None,
        attempted_retries=0,
    )
    core.retire()


@pytest.mark.asyncio
async def test_a_deeply_nested_line_with_a_usage_key_does_not_end_the_messages_stream(stream_attempt: StreamAttempt):
    frames: Final = (
        b'event: message_start\ndata: {"type":"message_start","message":{"usage":{"input_tokens":7}}}\n\n',
        b'event: content_block_delta\ndata: {"type":"content_block_delta","index":0,'
        b'"delta":{"type":"text_delta","text":"hi"}}\n\n',
        b'event: message_delta\ndata: {"type":"message_delta","usage":' + b"[" * 100_000 + b"]" * 100_000 + b"}\n\n",
        b'event: message_delta\ndata: {"type":"message_delta","delta":{"stop_reason":"end_turn"},'
        b'"usage":{"output_tokens":5}}\n\n',
        b'event: message_stop\ndata: {"type":"message_stop"}\n\n',
    )

    async def upstream() -> AsyncIterator[bytes]:
        for frame in frames:
            yield frame

    relayed: Final = b"".join([chunk async for chunk in wrap_anthropic_stream(stream_attempt, upstream())])

    assert relayed == b"".join(frames)


_FALLBACK_MODEL: Final = "gpt-6.2-sol"
_FALLBACK_REPLY: Final = "The lighthouse keeper lights the lamp at dusk and keeps it burning until dawn."


@pytest.mark.asyncio
async def test_a_stream_a_fallback_serves_after_a_failure_before_any_content_logs_the_fallbacks_price():
    request_logging_obj: Final = request_logging()
    host: Final = ScriptedHost()
    host.answer("openai/a", chat_stream(leading_role_chunk=True, error=rate_limit(), fail_after=1))
    host.answer(_FALLBACK_MODEL, litellm.acompletion)
    core: Final = rust_core(
        host,
        model_list=[deployment("a", "a"), deployment("b", "b", model=_FALLBACK_MODEL, mock_response=_FALLBACK_REPLY)],
        fallbacks=[{"a": ["b"]}],
        num_retries=0,
    )
    stream: Final = await core.acompletion(  # pyright: ignore[reportAttributeAccessIssue, reportUnknownMemberType, reportUnknownVariableType]  # endpoint method
        model="a",
        messages=[{"role": "user", "content": "Tell me about the lighthouse keeper"}],
        stream=True,
        litellm_logging_obj=request_logging_obj,
    )

    reply: Final = await collect_texts(stream)
    await drain_logging_tasks()

    logged: Final[StandardLoggingPayload] = request_logging_obj.model_call_details["standard_logging_object"]
    rates: Final = litellm.model_cost[_FALLBACK_MODEL]
    assert (host.deployments_called(), reply, logged["status"]) == (["a", "b"], _FALLBACK_REPLY, "success")
    assert logged["completion_tokens"] > 0
    assert logged["response_cost"] == pytest.approx(
        logged["prompt_tokens"] * rates["input_cost_per_token"]
        + logged["completion_tokens"] * rates["output_cost_per_token"]
    )
