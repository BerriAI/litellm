"""
Characterization of /v1/messages streaming through a router core: lifecycle frames held back while a
retry or fallback can still take over, except ``message_start``, sent live while only a retry can,
provider ``event: error`` frames, raised stream errors, safeguard refusals, same-group stream retries and
their budget, and the hidden params the returned stream carries.

Scripted streams are async iterators of raw SSE byte frames (``streaming_helpers.anthropic_stream``).
"""

import asyncio
from datetime import datetime
from unittest.mock import MagicMock
from collections.abc import AsyncIterator, Callable, Mapping
from typing import Final

import httpx
import pytest
from pydantic import TypeAdapter

import litellm
from litellm.caching.caching import DualCache
from litellm.exceptions import MidStreamFallbackError
from litellm.integrations.custom_logger import CustomLogger
from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLogging
from litellm.litellm_core_utils.logging_worker import GLOBAL_LOGGING_WORKER
from litellm.proxy._types import UserAPIKeyAuth
from litellm.proxy.common_request_processing import ProxyBaseLLMRequestProcessing
from litellm.proxy.pass_through_endpoints.streaming_handler import PassThroughStreamingHandler
from litellm.proxy.utils import ProxyLogging
from litellm.router_core import RouterCore
from litellm.router_rust.invoke.streaming import FallbackAwareAnthropicMessagesStream
from litellm.types.passthrough_endpoints.pass_through_endpoints import EndpointType
from litellm.types.router import RetryPolicy
from litellm.types.utils import Usage
from tests.unit.test_router.core.scripted_host import (
    ScriptedHost,
    agentic_followup_failure,
    auth_error,
    bad_request,
    context_window,
    deployment,
    not_found,
    permission_denied,
    rate_limit,
    server_error,
)
from tests.unit.test_router.core.streaming_helpers import (
    BLOCK_START,
    MESSAGE_START,
    MESSAGE_STOP,
    MESSAGES,
    PING,
    ByteStream,
    anthropic_stream,
    collect_bytes,
    drain_into,
    error_frame,
    install_meteorjson_stub_if_missing,
    refusal_delta,
    request_logging,
    sse,
    text_delta,
)

install_meteorjson_stub_if_missing()

MakeCore = Callable[..., RouterCore]
GROUPS_AB: Final = [deployment("a", "a"), deployment("b", "b")]
REFUSAL_DETAILS: Final = {"type": "refusal", "category": "cyber"}


THINKING_START: Final = sse(
    "content_block_start",
    {"type": "content_block_start", "index": 0, "content_block": {"type": "thinking", "thinking": "", "signature": ""}},
)
SIGNATURE_DELTA: Final = sse(
    "content_block_delta",
    {"type": "content_block_delta", "index": 0, "delta": {"type": "signature_delta", "signature": "sig"}},
)
BLOCK_STOP: Final = sse("content_block_stop", {"type": "content_block_stop", "index": 0})
SSE_COMMENT: Final = b": upstream keepalive\n\n"
DATA_ONLY_PING: Final = b'data: {"type": "ping"}\n\n'
RETRY_MESSAGE_START: Final = sse(
    "message_start",
    {
        "type": "message_start",
        "message": {
            "id": "msg_2",
            "type": "message",
            "role": "assistant",
            "content": [],
            "usage": {"input_tokens": 1, "cache_read_input_tokens": 9},
        },
    },
)


def tool_use_start(tool_use_id: str) -> bytes:
    block: Final[Mapping[str, object]] = {"type": "tool_use", "id": tool_use_id, "name": "lookup", "input": {}}
    return sse("content_block_start", {"type": "content_block_start", "index": 0, "content_block": block})


def redacted_thinking_start(data: str) -> bytes:
    block: Final = {"type": "redacted_thinking", "data": data}
    return sse("content_block_start", {"type": "content_block_start", "index": 0, "content_block": block})


def input_json_delta(partial_json: str) -> bytes:
    delta: Final = {"type": "input_json_delta", "partial_json": partial_json}
    return sse("content_block_delta", {"type": "content_block_delta", "index": 0, "delta": delta})


def recording_stream(
    received: list[bytes], reads: list[tuple[bytes, ...]], *frames: bytes
) -> Callable[..., AsyncIterator[bytes]]:
    async def stream() -> AsyncIterator[bytes]:
        for frame in frames:
            reads.append(tuple(received))
            yield frame

    def answer(**_request: object) -> AsyncIterator[bytes]:  # kwargs-ok: the host passes the request kwargs
        return stream()

    return answer


async def read_into(stream: object, received: list[bytes]) -> None:
    assert isinstance(stream, FallbackAwareAnthropicMessagesStream)
    async for frame in stream:
        received.append(frame)


def event_names(frames: list[bytes]) -> list[bytes]:
    return [frame.split(b"\n", 1)[0].removeprefix(b"event: ") for frame in frames]


def fallback_ok(opened: list[ByteStream] | None = None) -> Callable[..., ByteStream]:
    return anthropic_stream(
        MESSAGE_START,
        text_delta("B"),
        MESSAGE_STOP,
        hidden_params={"model_id": "b-stream", "additional_headers": {"x-provider-request-id": "req-b"}},
        opened=opened,
    )


def answered_ok(opened: list[ByteStream] | None = None) -> Callable[..., ByteStream]:
    return anthropic_stream(MESSAGE_START, text_delta("A"), MESSAGE_STOP, opened=opened)


async def open_stream(core: RouterCore, **request: object) -> object:  # kwargs-ok: request kwargs
    return await core.aanthropic_messages(model="a", messages=MESSAGES, max_tokens=5, stream=True, **request)  # pyright: ignore[reportAttributeAccessIssue]  # endpoint method


def hidden(stream: object) -> Mapping[str, object]:
    return getattr(stream, "_hidden_params")


def headers(stream: object) -> Mapping[str, object]:
    return hidden(stream)["additional_headers"]  # pyright: ignore[reportReturnType]  # a dict of headers


# --- provider error frames before content ------------------------------------------------------


async def test_an_error_frame_before_content_falls_back_and_drops_the_primarys_held_frames(
    make_core: MakeCore, host: ScriptedHost
) -> None:
    host.answer("openai/a", anthropic_stream(MESSAGE_START, BLOCK_START, error_frame()))
    host.answer("openai/b", fallback_ok())
    core = make_core(model_list=GROUPS_AB, fallbacks=[{"a": ["b"]}], num_retries=0)
    frames = await collect_bytes(await open_stream(core))
    assert frames == [MESSAGE_START, text_delta("B"), MESSAGE_STOP]
    assert host.deployments_called() == ["a", "b"]


async def test_an_error_frame_before_content_with_nothing_to_take_over_is_forwarded_verbatim(
    make_core: MakeCore, host: ScriptedHost
) -> None:
    host.answer("openai/a", anthropic_stream(MESSAGE_START, error_frame()))
    core = make_core(model_list=GROUPS_AB, num_retries=0)
    frames = await collect_bytes(await open_stream(core))
    assert frames == [MESSAGE_START, error_frame()]
    assert host.deployments_called() == ["a"]


async def test_an_error_frame_split_across_byte_chunks_is_still_recognised(
    make_core: MakeCore, host: ScriptedHost
) -> None:
    frame = error_frame()
    host.answer("openai/a", anthropic_stream(MESSAGE_START, frame[:25], frame[25:]))
    host.answer("openai/b", fallback_ok())
    core = make_core(model_list=GROUPS_AB, fallbacks=[{"a": ["b"]}], num_retries=0)
    frames = await collect_bytes(await open_stream(core))
    assert frames == [MESSAGE_START, text_delta("B"), MESSAGE_STOP]
    assert host.deployments_called() == ["a", "b"]


async def test_an_error_frame_after_content_is_forwarded_without_fallback(
    make_core: MakeCore, host: ScriptedHost
) -> None:
    host.answer("openai/a", anthropic_stream(MESSAGE_START, text_delta("x"), error_frame()))
    host.answer("openai/b", fallback_ok())
    core = make_core(model_list=GROUPS_AB, fallbacks=[{"a": ["b"]}], num_retries=0)
    frames = await collect_bytes(await open_stream(core))
    assert frames == [MESSAGE_START, text_delta("x"), error_frame()]
    assert host.deployments_called() == ["a"]


async def test_a_non_retriable_error_frame_is_forwarded_even_with_a_fallback(
    make_core: MakeCore, host: ScriptedHost
) -> None:
    frame = error_frame("invalid_request_error", "bad request")
    host.answer("openai/a", anthropic_stream(MESSAGE_START, frame))
    host.answer("openai/b", fallback_ok())
    core = make_core(model_list=GROUPS_AB, fallbacks=[{"a": ["b"]}], num_retries=0)
    frames = await collect_bytes(await open_stream(core))
    assert frames == [MESSAGE_START, frame]
    assert host.deployments_called() == ["a"]


@pytest.mark.parametrize("error_type", ("authentication_error", "permission_error", "not_found_error"))
async def test_a_refusal_error_frame_before_content_falls_back(
    error_type: str, make_core: MakeCore, host: ScriptedHost
) -> None:
    host.answer("openai/a", anthropic_stream(MESSAGE_START, error_frame(error_type, "Access denied.")))
    host.answer("openai/b", fallback_ok())
    core: Final = make_core(model_list=GROUPS_AB, fallbacks=[{"a": ["b"]}], num_retries=0)
    frames: Final = await collect_bytes(await open_stream(core))
    assert (frames, host.deployments_called()) == ([MESSAGE_START, text_delta("B"), MESSAGE_STOP], ["a", "b"])


async def test_a_permission_error_frame_before_content_is_retried_on_another_deployment(
    make_core: MakeCore, host: ScriptedHost
) -> None:
    host.answer("*", anthropic_stream(MESSAGE_START, error_frame("permission_error", "Access denied.")), answered_ok())
    core: Final = make_core(model_list=[deployment("a", "a1"), deployment("a", "a2")], num_retries=2)
    frames: Final = await collect_bytes(await open_stream(core))
    assert frames == [MESSAGE_START, text_delta("A"), MESSAGE_STOP]
    assert sorted(map(str, host.deployments_called())) == ["a1", "a2"]


async def test_a_permission_error_frame_before_content_with_nothing_to_take_over_is_raised_once(
    make_core: MakeCore, host: ScriptedHost
) -> None:
    host.answer("openai/a", anthropic_stream(MESSAGE_START, error_frame("permission_error", "Access denied.")))
    core: Final = make_core(model_list=[deployment("a", "a")], num_retries=2)
    stream: Final = await open_stream(core)
    with pytest.raises(litellm.PermissionDeniedError) as raised:
        await collect_bytes(stream)
    assert (raised.value.status_code, host.deployments_called()) == (403, ["a"])


async def test_disable_fallbacks_forwards_a_retriable_error_frame(make_core: MakeCore, host: ScriptedHost) -> None:
    host.answer("openai/a", anthropic_stream(MESSAGE_START, error_frame()))
    host.answer("openai/b", fallback_ok())
    core = make_core(model_list=GROUPS_AB, fallbacks=[{"a": ["b"]}], num_retries=0)
    frames = await collect_bytes(await open_stream(core, disable_fallbacks=True))
    assert frames == [MESSAGE_START, error_frame()]
    assert host.deployments_called() == ["a"]


async def test_when_the_fallback_after_an_error_frame_fails_the_frames_error_is_raised(
    make_core: MakeCore, host: ScriptedHost
) -> None:
    host.answer("openai/a", anthropic_stream(MESSAGE_START, error_frame("overloaded_error", "primary overloaded")))
    host.answer("openai/b", server_error())
    core = make_core(model_list=GROUPS_AB, fallbacks=[{"a": ["b"]}], num_retries=0)
    stream = await open_stream(core)
    with pytest.raises(litellm.InternalServerError, match="primary overloaded"):
        await collect_bytes(stream)
    assert host.deployments_called() == ["a", "b"]


# --- held lifecycle frames --------------------------------------------------------------------


async def test_a_ping_is_forwarded_live_while_lifecycle_frames_are_held(
    make_core: MakeCore, host: ScriptedHost
) -> None:
    host.answer("openai/a", anthropic_stream(MESSAGE_START, PING, error_frame()))
    host.answer("openai/b", fallback_ok())
    core = make_core(model_list=GROUPS_AB, fallbacks=[{"a": ["b"]}], num_retries=0)
    frames = await collect_bytes(await open_stream(core))
    assert frames == [PING, MESSAGE_START, text_delta("B"), MESSAGE_STOP]


async def test_with_nothing_to_take_over_every_frame_is_forwarded_live_in_order(
    make_core: MakeCore, host: ScriptedHost
) -> None:
    host.answer("openai/a", anthropic_stream(MESSAGE_START, PING, BLOCK_START, error_frame()))
    core = make_core(model_list=GROUPS_AB, num_retries=0)
    frames = await collect_bytes(await open_stream(core))
    assert frames == [MESSAGE_START, PING, BLOCK_START, error_frame()]


async def test_held_frames_are_flushed_in_order_when_content_arrives(make_core: MakeCore, host: ScriptedHost) -> None:
    host.answer("openai/a", anthropic_stream(MESSAGE_START, BLOCK_START, text_delta("A"), MESSAGE_STOP))
    core = make_core(model_list=GROUPS_AB, fallbacks=[{"a": ["b"]}], num_retries=0)
    frames = await collect_bytes(await open_stream(core))
    assert frames == [MESSAGE_START, BLOCK_START, text_delta("A"), MESSAGE_STOP]
    assert host.deployments_called() == ["a"]


@pytest.mark.parametrize(
    "router_arguments",
    [{"fallbacks": [{"a": ["b"]}], "num_retries": 0}, {"num_retries": 2}],
    ids=["held-for-a-fallback", "message-start-live-for-a-retry"],
)
async def test_lifecycle_frames_reach_the_client_in_order_when_the_stream_ends_without_content(
    make_core: MakeCore, host: ScriptedHost, router_arguments: dict[str, object]
) -> None:
    host.answer("openai/a", anthropic_stream(MESSAGE_START, BLOCK_START, MESSAGE_STOP))
    core = make_core(model_list=GROUPS_AB, **router_arguments)
    frames = await collect_bytes(await open_stream(core))
    assert frames == [MESSAGE_START, BLOCK_START, MESSAGE_STOP]
    assert host.deployments_called() == ["a"]


@pytest.mark.parametrize(
    "router_arguments",
    [{"fallbacks": [{"a": ["b"]}], "num_retries": 0}, {"num_retries": 2}],
    ids=["held-for-a-fallback", "message-start-live-for-a-retry"],
)
async def test_two_hundred_frames_before_content_commit_the_stream_so_a_later_error_frame_is_forwarded(
    make_core: MakeCore, host: ScriptedHost, router_arguments: dict[str, object]
) -> None:
    host.answer("openai/a", anthropic_stream(MESSAGE_START, *([BLOCK_START] * 200), error_frame()))
    host.answer("openai/b", fallback_ok())
    core = make_core(model_list=GROUPS_AB, **router_arguments)
    frames = await collect_bytes(await open_stream(core))
    assert frames == [MESSAGE_START, *([BLOCK_START] * 200), error_frame()]
    assert host.deployments_called() == ["a"]


# --- raised stream errors ----------------------------------------------------------------------


async def test_a_raised_rate_limit_before_content_falls_back(make_core: MakeCore, host: ScriptedHost) -> None:
    host.answer("openai/a", anthropic_stream(MESSAGE_START, error=rate_limit()))
    host.answer("openai/b", fallback_ok())
    core = make_core(model_list=GROUPS_AB, fallbacks=[{"a": ["b"]}], num_retries=0)
    frames = await collect_bytes(await open_stream(core))
    assert frames == [MESSAGE_START, text_delta("B"), MESSAGE_STOP]
    assert host.deployments_called() == ["a", "b"]


async def test_a_raised_bad_request_before_content_is_raised_without_fallback(
    make_core: MakeCore, host: ScriptedHost
) -> None:
    host.answer("openai/a", anthropic_stream(MESSAGE_START, error=bad_request(message="raised 400")))
    host.answer("openai/b", fallback_ok())
    core = make_core(model_list=GROUPS_AB, fallbacks=[{"a": ["b"]}], num_retries=0)
    stream = await open_stream(core)
    with pytest.raises(litellm.BadRequestError, match="raised 400"):
        await collect_bytes(stream)
    assert host.deployments_called() == ["a"]


async def test_a_raised_error_after_content_is_raised_without_fallback(make_core: MakeCore, host: ScriptedHost) -> None:
    host.answer("openai/a", anthropic_stream(MESSAGE_START, text_delta("x"), error=rate_limit(message="after")))
    host.answer("openai/b", fallback_ok())
    core = make_core(model_list=GROUPS_AB, fallbacks=[{"a": ["b"]}], num_retries=0)
    stream = await open_stream(core)
    with pytest.raises(litellm.RateLimitError, match="after"):
        await collect_bytes(stream)
    assert host.deployments_called() == ["a"]


async def test_a_bridged_cut_past_its_first_chunk_forwards_the_held_frames_and_raises_without_a_fallback(
    make_core: MakeCore, host: ScriptedHost
) -> None:
    cut: Final = MidStreamFallbackError(
        message="cut", model="a", llm_provider="openai", original_exception=server_error("a"), is_pre_first_chunk=False
    )
    host.answer("openai/a", anthropic_stream(MESSAGE_START, BLOCK_START, error=cut))
    host.answer("openai/b", fallback_ok())
    core = make_core(model_list=GROUPS_AB, fallbacks=[{"a": ["b"]}], num_retries=0)
    seen: list[object] = []
    with pytest.raises(litellm.InternalServerError):
        await drain_into(await open_stream(core), seen)
    assert seen == [MESSAGE_START, BLOCK_START]
    assert host.deployments_called() == ["a"]


async def test_a_raised_server_error_before_content_is_retried_within_the_group(
    make_core: MakeCore, host: ScriptedHost
) -> None:
    host.answer("*", anthropic_stream(MESSAGE_START, error=server_error()), answered_ok())
    core = make_core(model_list=[deployment("a", "a1"), deployment("a", "a2")], num_retries=1)
    frames = await collect_bytes(await open_stream(core))
    assert frames == [MESSAGE_START, text_delta("A"), MESSAGE_STOP]
    assert len(host.deployments_called()) == 2
    assert len(host.sleeps) == 1


@pytest.mark.parametrize("refusal", (auth_error, permission_denied, not_found))
async def test_a_raised_refusal_before_content_falls_back(
    refusal: Callable[[], Exception], make_core: MakeCore, host: ScriptedHost
) -> None:
    host.answer("openai/a", anthropic_stream(MESSAGE_START, error=refusal()))
    host.answer("openai/b", fallback_ok())
    core = make_core(model_list=GROUPS_AB, fallbacks=[{"a": ["b"]}], num_retries=0)
    frames = await collect_bytes(await open_stream(core))
    assert frames == [MESSAGE_START, text_delta("B"), MESSAGE_STOP]
    assert host.deployments_called() == ["a", "b"]


async def test_a_raised_permission_denied_before_content_is_retried_on_another_deployment(
    make_core: MakeCore, host: ScriptedHost
) -> None:
    host.answer("*", anthropic_stream(MESSAGE_START, error=permission_denied()), answered_ok())
    core = make_core(model_list=[deployment("a", "a1"), deployment("a", "a2")], num_retries=2)
    frames = await collect_bytes(await open_stream(core))
    assert frames == [MESSAGE_START, text_delta("A"), MESSAGE_STOP]
    assert sorted(map(str, host.deployments_called())) == ["a1", "a2"]


async def test_a_raised_permission_denied_on_two_retried_streams_is_answered_by_the_deployment_that_never_refused(
    make_core: MakeCore, host: ScriptedHost
) -> None:
    host.answer("openai/a1", anthropic_stream(MESSAGE_START, error=permission_denied()))
    host.answer("openai/a2", anthropic_stream(MESSAGE_START, error=permission_denied()))
    host.answer("openai/a3", answered_ok())
    core: Final = make_core(
        model_list=[
            deployment("a", "a1", weight=1000),
            deployment("a", "a2", weight=1000),
            deployment("a", "a3", weight=1),
        ],
        num_retries=2,
    )
    frames: Final = await collect_bytes(await open_stream(core))
    called: Final = host.deployments_called()
    assert (frames, called[-1], len(set(called)) == len(called)) == (
        [MESSAGE_START, text_delta("A"), MESSAGE_STOP],
        "a3",
        True,
    )


async def test_a_raised_permission_denied_before_content_with_nothing_to_take_over_is_raised_once(
    make_core: MakeCore, host: ScriptedHost
) -> None:
    host.answer("openai/a", anthropic_stream(MESSAGE_START, error=permission_denied()))
    core = make_core(model_list=[deployment("a", "a")], num_retries=2)
    stream = await open_stream(core)
    with pytest.raises(litellm.PermissionDeniedError) as raised:
        await collect_bytes(stream)
    assert raised.value.status_code == 403
    assert host.deployments_called() == ["a"]


# --- same-group stream retries -----------------------------------------------------------------


async def test_a_failed_agentic_followup_before_content_skips_the_retries_for_the_fallback(
    make_core: MakeCore, host: ScriptedHost
) -> None:
    failed: Final = agentic_followup_failure(server_error())
    host.answer("openai/a", anthropic_stream(MESSAGE_START, error=failed), answered_ok())
    host.answer("openai/b", fallback_ok())
    core = make_core(model_list=GROUPS_AB, fallbacks=[{"a": ["b"]}], num_retries=2)
    frames = await collect_bytes(await open_stream(core))
    assert frames == [MESSAGE_START, text_delta("B"), MESSAGE_STOP]
    assert host.deployments_called() == ["a", "b"]
    assert host.sleeps == []


async def test_a_stream_retry_carries_the_superseded_attempt_usage(make_core: MakeCore, host: ScriptedHost) -> None:
    logging_obj: Final = request_logging()
    usage: Final = Usage(prompt_tokens=1, completion_tokens=1, total_tokens=2)
    failing: Final = anthropic_stream(MESSAGE_START, error=server_error())

    def fails_after_usage(**kwargs: object) -> ByteStream:  # kwargs-ok: the request
        logging_obj.model_call_details["combined_usage_object"] = usage
        return failing(**kwargs)

    host.answer("openai/a", fails_after_usage, answered_ok())
    core = make_core(model_list=[deployment("a", "a")], num_retries=1)
    await collect_bytes(await open_stream(core, litellm_logging_obj=logging_obj))
    assert host.deployments_called() == ["a", "a"]
    assert logging_obj.model_call_details["failed_attempts_usage"] == ((usage, 0.0),)


async def test_an_error_frame_before_content_is_retried_within_the_group(
    make_core: MakeCore, host: ScriptedHost
) -> None:
    host.answer("openai/a", anthropic_stream(MESSAGE_START, error_frame()), answered_ok())
    core = make_core(model_list=[deployment("a", "a")], num_retries=2)
    stream = await open_stream(core)
    frames = await collect_bytes(stream)
    assert frames == [MESSAGE_START, text_delta("A"), MESSAGE_STOP]
    assert host.deployments_called() == ["a", "a"]
    assert len(host.sleeps) == 1
    assert headers(stream)["x-litellm-attempted-retries"] == 1
    assert headers(stream)["x-litellm-max-retries"] == 2


async def test_a_retry_policy_grants_stream_retries_when_num_retries_is_zero(
    make_core: MakeCore, host: ScriptedHost
) -> None:
    host.answer("openai/a", anthropic_stream(MESSAGE_START, error_frame("rate_limit_error", "slow")), answered_ok())
    core = make_core(
        model_list=[deployment("a", "a")], num_retries=0, retry_policy=RetryPolicy(RateLimitErrorRetries=2)
    )
    stream = await open_stream(core)
    frames = await collect_bytes(stream)
    assert frames == [MESSAGE_START, text_delta("A"), MESSAGE_STOP]
    assert host.deployments_called() == ["a", "a"]
    assert headers(stream)["x-litellm-max-retries"] == 2


async def test_request_num_retries_zero_opts_out_of_the_retry_policy_for_a_stream(
    make_core: MakeCore, host: ScriptedHost
) -> None:
    frame = error_frame("rate_limit_error", "slow")
    host.answer("openai/a", anthropic_stream(MESSAGE_START, frame), answered_ok())
    core = make_core(
        model_list=[deployment("a", "a")], num_retries=0, retry_policy=RetryPolicy(RateLimitErrorRetries=2)
    )
    frames = await collect_bytes(await open_stream(core, num_retries=0))
    assert frames == [MESSAGE_START, frame]
    assert host.deployments_called() == ["a"]


async def test_the_deployment_num_retries_is_the_stream_retry_budget(make_core: MakeCore, host: ScriptedHost) -> None:
    host.answer("openai/a", anthropic_stream(MESSAGE_START, error_frame()), answered_ok())
    core = make_core(model_list=[deployment("a", "a", num_retries=1)], num_retries=0)
    stream = await open_stream(core)
    frames = await collect_bytes(stream)
    assert frames == [MESSAGE_START, text_delta("A"), MESSAGE_STOP]
    assert headers(stream)["x-litellm-max-retries"] == 1


async def test_stream_retries_stop_at_the_budget_and_forward_the_last_error_frame(
    make_core: MakeCore, host: ScriptedHost
) -> None:
    host.answer("openai/a", anthropic_stream(MESSAGE_START, error_frame()))
    core = make_core(model_list=[deployment("a", "a")], num_retries=2)
    frames = await collect_bytes(await open_stream(core))
    assert frames == [MESSAGE_START, error_frame()]
    assert host.deployments_called() == ["a", "a", "a"]
    assert len(host.sleeps) == 2


async def test_spent_stream_retries_hand_over_to_the_fallback_chain(make_core: MakeCore, host: ScriptedHost) -> None:
    host.answer("openai/a", anthropic_stream(MESSAGE_START, error_frame()))
    host.answer("openai/b", fallback_ok())
    core = make_core(model_list=GROUPS_AB, fallbacks=[{"a": ["b"]}], num_retries=1)
    stream = await open_stream(core)
    frames = await collect_bytes(stream)
    assert frames == [MESSAGE_START, text_delta("B"), MESSAGE_STOP]
    assert host.deployments_called() == ["a", "a", "b"]
    assert len(host.sleeps) == 1


async def test_a_superseded_attempt_and_every_later_stream_are_closed(make_core: MakeCore, host: ScriptedHost) -> None:
    opened: list[ByteStream] = []
    host.answer("openai/a", anthropic_stream(MESSAGE_START, error_frame(), opened=opened))
    host.answer("openai/b", fallback_ok(opened))
    core = make_core(model_list=GROUPS_AB, fallbacks=[{"a": ["b"]}], num_retries=1)
    await collect_bytes(await open_stream(core))
    assert len(opened) == 3
    assert all(stream.closed for stream in opened)


# --- message_start sent live while only a retry can take over --------------------------------


@pytest.mark.parametrize(
    ("frames", "before_content"),
    [
        ((MESSAGE_START, THINKING_START, SIGNATURE_DELTA, BLOCK_STOP, MESSAGE_STOP), MESSAGE_START),
        (
            (SSE_COMMENT, MESSAGE_START, THINKING_START, SIGNATURE_DELTA, BLOCK_STOP, MESSAGE_STOP),
            SSE_COMMENT + MESSAGE_START,
        ),
        (
            (
                MESSAGE_START[:20],
                MESSAGE_START[20:] + THINKING_START[:15],
                THINKING_START[15:],
                SIGNATURE_DELTA,
                BLOCK_STOP,
                MESSAGE_STOP,
            ),
            MESSAGE_START,
        ),
        (
            (SSE_COMMENT + MESSAGE_START + THINKING_START, SIGNATURE_DELTA, BLOCK_STOP, MESSAGE_STOP),
            SSE_COMMENT + MESSAGE_START,
        ),
    ],
    ids=["whole-frames", "after-an-sse-comment", "split-across-chunks", "sharing-a-chunk-with-a-block-start"],
)
async def test_with_only_a_retry_left_message_start_reaches_the_client_before_content_and_block_starts_wait(
    make_core: MakeCore, host: ScriptedHost, frames: tuple[bytes, ...], before_content: bytes
) -> None:
    received: list[bytes] = []
    reads: list[tuple[bytes, ...]] = []
    host.answer("openai/a", recording_stream(received, reads, *frames))
    core = make_core(model_list=[deployment("a", "a")], num_retries=2)
    await read_into(await open_stream(core), received)
    assert b"".join(reads[frames.index(SIGNATURE_DELTA)]) == before_content
    assert b"".join(received) == b"".join(frames)


async def test_with_only_a_retry_left_decoded_event_chunks_reach_the_client_without_a_retry(
    make_core: MakeCore, host: ScriptedHost
) -> None:
    events: Final[tuple[Mapping[str, object], ...]] = (
        {"type": "message_start", "message": {"id": "msg_1", "type": "message", "role": "assistant", "content": []}},
        {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
        {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "A"}},
        {"type": "content_block_stop", "index": 0},
        {"type": "message_stop"},
    )

    async def decoded_events() -> AsyncIterator[Mapping[str, object]]:
        for event in events:
            yield event

    def answer(
        **_request: object,
    ) -> AsyncIterator[Mapping[str, object]]:  # kwargs-ok: the host passes the request kwargs
        return decoded_events()

    host.answer("openai/a", answer)
    core = make_core(model_list=[deployment("a", "a")], num_retries=2)
    stream: Final = await open_stream(core)
    assert isinstance(stream, FallbackAwareAnthropicMessagesStream)
    assert [event async for event in stream] == list(events)
    assert host.deployments_called() == ["a"]


@pytest.mark.parametrize(
    ("router_arguments", "request_kwargs"),
    [
        ({"fallbacks": [{"a": ["b"]}]}, {}),
        ({"content_policy_fallbacks": [{"a": ["b"]}]}, {}),
        ({"default_fallbacks": ["b"]}, {"fallbacks": []}),
        ({"enable_weighted_failover": True}, {}),
    ],
    ids=["fallbacks", "content-policy-fallbacks", "refusal-fallback-only", "weighted-failover"],
)
async def test_with_a_fallback_left_lifecycle_frames_are_held_until_content_even_with_retries(
    make_core: MakeCore, host: ScriptedHost, router_arguments: dict[str, object], request_kwargs: dict[str, object]
) -> None:
    received: list[bytes] = []
    reads: list[tuple[bytes, ...]] = []
    frames: Final = (MESSAGE_START, THINKING_START, PING, SIGNATURE_DELTA, BLOCK_STOP, MESSAGE_STOP)
    host.answer("openai/a", recording_stream(received, reads, *frames))
    core = make_core(model_list=GROUPS_AB, num_retries=2, **router_arguments)
    await read_into(await open_stream(core, **request_kwargs), received)
    assert reads[frames.index(SIGNATURE_DELTA)] == (PING,)
    assert received == [PING, MESSAGE_START, THINKING_START, SIGNATURE_DELTA, BLOCK_STOP, MESSAGE_STOP]


@pytest.mark.parametrize(
    "thread",
    [{"type": "create"}, {"type": "continue", "previous_message_id": "msg_0"}],
    ids=["create", "continue"],
)
async def test_a_threaded_request_gets_the_message_start_of_the_retry_that_answers_it(
    make_core: MakeCore, host: ScriptedHost, thread: dict[str, object]
) -> None:
    host.answer(
        "openai/a",
        anthropic_stream(MESSAGE_START, THINKING_START, PING, error_frame()),
        anthropic_stream(RETRY_MESSAGE_START, THINKING_START, SIGNATURE_DELTA, BLOCK_STOP, MESSAGE_STOP),
    )
    core = make_core(model_list=[deployment("a", "a")], num_retries=1)
    frames = await collect_bytes(await open_stream(core, thread=thread))
    assert b"".join(frames) == PING + RETRY_MESSAGE_START + THINKING_START + SIGNATURE_DELTA + BLOCK_STOP + MESSAGE_STOP


@pytest.mark.parametrize(
    ("router_arguments", "request_kwargs", "live", "held"),
    [
        ({"num_retries": 2}, {}, MESSAGE_START, THINKING_START + PING),
        ({"fallbacks": [{"a": ["b"]}], "num_retries": 2}, {}, b"", MESSAGE_START + THINKING_START + PING),
        ({"num_retries": 2}, {"thread": {"type": "create"}}, b"", MESSAGE_START + THINKING_START + PING),
    ],
    ids=["retry-only", "with-a-fallback", "threaded"],
)
async def test_a_ping_sharing_a_chunk_with_message_start_goes_out_before_content_only_with_message_start(
    make_core: MakeCore,
    host: ScriptedHost,
    router_arguments: dict[str, object],
    request_kwargs: dict[str, object],
    live: bytes,
    held: bytes,
) -> None:
    received: list[bytes] = []
    reads: list[tuple[bytes, ...]] = []
    frames: Final = (MESSAGE_START + THINKING_START + PING, SIGNATURE_DELTA, BLOCK_STOP, MESSAGE_STOP)
    host.answer("openai/a", recording_stream(received, reads, *frames))
    core = make_core(model_list=GROUPS_AB, **router_arguments)
    await read_into(await open_stream(core, **request_kwargs), received)
    assert b"".join(reads[frames.index(SIGNATURE_DELTA)]) == live
    assert b"".join(received) == live + held + SIGNATURE_DELTA + BLOCK_STOP + MESSAGE_STOP


async def test_a_retry_after_a_live_message_start_keeps_a_ping_that_shares_a_read_with_a_held_block_start(
    make_core: MakeCore, host: ScriptedHost
) -> None:
    host.answer(
        "openai/a",
        anthropic_stream(MESSAGE_START + THINKING_START + PING, error_frame()),
        anthropic_stream(RETRY_MESSAGE_START + THINKING_START + PING, SIGNATURE_DELTA, BLOCK_STOP, MESSAGE_STOP),
    )
    core = make_core(model_list=[deployment("a", "a")], num_retries=1)
    frames = await collect_bytes(await open_stream(core))
    assert b"".join(frames) == MESSAGE_START + THINKING_START + PING + SIGNATURE_DELTA + BLOCK_STOP + MESSAGE_STOP
    assert host.deployments_called() == ["a", "a"]


@pytest.mark.parametrize(
    ("router_arguments", "request_kwargs"),
    [
        ({"num_retries": 2}, {}),
        ({"fallbacks": [{"a": ["b"]}], "num_retries": 2}, {}),
        ({"num_retries": 2}, {"thread": {"type": "create"}}),
    ],
    ids=["retry-only", "with-a-fallback", "threaded"],
)
async def test_a_content_delta_split_across_reads_reaches_the_client_before_the_next_read(
    make_core: MakeCore,
    host: ScriptedHost,
    router_arguments: dict[str, object],
    request_kwargs: dict[str, object],
) -> None:
    received: list[bytes] = []
    reads: list[tuple[bytes, ...]] = []
    split_at: Final = len(b"event: content_bl")
    frames: Final = (
        MESSAGE_START + THINKING_START,
        SIGNATURE_DELTA[:split_at],
        SIGNATURE_DELTA[split_at:],
        BLOCK_STOP,
        MESSAGE_STOP,
    )
    host.answer("openai/a", recording_stream(received, reads, *frames))
    core = make_core(model_list=GROUPS_AB, **router_arguments)
    await read_into(await open_stream(core, **request_kwargs), received)
    assert b"".join(reads[frames.index(BLOCK_STOP)]) == MESSAGE_START + THINKING_START + SIGNATURE_DELTA
    assert b"".join(received) == MESSAGE_START + THINKING_START + SIGNATURE_DELTA + BLOCK_STOP + MESSAGE_STOP


@pytest.mark.parametrize(
    ("first_block", "retry_block", "delta"),
    [
        (THINKING_START, THINKING_START, SIGNATURE_DELTA),
        (THINKING_START, BLOCK_START, text_delta("A")),
        (redacted_thinking_start("abc") + BLOCK_STOP, redacted_thinking_start("xyz") + BLOCK_STOP, text_delta("A")),
        (tool_use_start("toolu_1"), tool_use_start("toolu_2"), input_json_delta("{}")),
    ],
    ids=["thinking", "text-after-thinking", "redacted-thinking-with-new-data", "tool-use-with-a-new-id"],
)
async def test_a_retry_after_a_live_message_start_drops_its_own_and_sends_its_blocks_in_place_of_the_held_ones(
    make_core: MakeCore, host: ScriptedHost, first_block: bytes, retry_block: bytes, delta: bytes
) -> None:
    host.answer(
        "openai/a",
        anthropic_stream(MESSAGE_START, first_block, PING, error_frame()),
        anthropic_stream(
            PING, RETRY_MESSAGE_START[:25], RETRY_MESSAGE_START[25:] + retry_block, delta, BLOCK_STOP, MESSAGE_STOP
        ),
    )
    core = make_core(model_list=[deployment("a", "a")], num_retries=1)
    frames = await collect_bytes(await open_stream(core))
    assert b"".join(frames) == MESSAGE_START + PING + PING + retry_block + delta + BLOCK_STOP + MESSAGE_STOP
    assert host.deployments_called() == ["a", "a"]


@pytest.mark.parametrize("per_attempt_logging", [False, True], ids=["proxy", "sdk-router"])
@pytest.mark.parametrize("retry_records_its_own_id", [False, True], ids=["native", "bridged"])
@pytest.mark.parametrize("cut_attempts", [1, 2], ids=["one-retry", "two-retries"])
async def test_a_retry_after_a_live_message_start_logs_the_message_id_the_client_saw(
    make_core: MakeCore,
    host: ScriptedHost,
    retry_records_its_own_id: bool,
    cut_attempts: int,
    per_attempt_logging: bool,
) -> None:
    shared_logging: Final = request_logging()
    opened: Final[list[ByteStream]] = []

    def logging_of(stream: ByteStream) -> LiteLLMLogging:
        logging_obj: Final = stream.logging_obj if per_attempt_logging else shared_logging
        assert logging_obj is not None
        return logging_obj

    def opened_as(minted_id: str | None, *frames: bytes) -> Callable[..., ByteStream]:
        answer: Final = anthropic_stream(*frames, opened=opened, logged=per_attempt_logging)

        def record_then_answer(**kwargs: object) -> ByteStream:  # kwargs-ok: the request
            stream: Final = answer(**kwargs)
            if retry_records_its_own_id and minted_id is not None:
                logging_of(stream).record_streamed_anthropic_message_id(minted_id)
            return stream

        return record_then_answer

    cut_retries: Final = [
        opened_as(f"msg_cut_{n}", RETRY_MESSAGE_START, THINKING_START, error_frame()) for n in range(1, cut_attempts)
    ]
    host.answer(
        "openai/a",
        opened_as(None, MESSAGE_START, THINKING_START, error_frame()),
        *cut_retries,
        opened_as("msg_answered", RETRY_MESSAGE_START, text_delta("A"), MESSAGE_STOP),
    )
    core = make_core(model_list=[deployment("a", "a")], num_retries=cut_attempts)
    request: Final = {} if per_attempt_logging else {"litellm_logging_obj": shared_logging}
    frames = await collect_bytes(await open_stream(core, **request))
    assert frames == [MESSAGE_START, text_delta("A"), MESSAGE_STOP]
    assert len(opened) == cut_attempts + 1
    assert logging_of(opened[-1]).streamed_anthropic_message_id == "msg_1"


@pytest.mark.parametrize(
    "retry_event_lines",
    [
        b"event:message_start\n",
        b"id: 7\nevent: message_start\n",
        b": note\r\nevent: message_start\r\n",
        b"",
        b"\nevent: message_start\n",
        b"event: message\n",
        b"event:\n",
        b"event: ping\nevent: message_start\n",
        b"event: message_start\nevent: ping\n",
    ],
    ids=[
        "no-space-after-colon",
        "id-line-first",
        "comment-line-first-crlf",
        "data-only",
        "leading-empty-line",
        "default-event-name",
        "empty-event-name",
        "last-event-line-wins",
        "data-names-message-start-under-a-ping-event-line",
    ],
)
async def test_a_retry_after_a_live_message_start_drops_its_own_in_any_valid_sse_spelling(
    make_core: MakeCore, host: ScriptedHost, retry_event_lines: bytes
) -> None:
    retry_message_start: Final = retry_event_lines + RETRY_MESSAGE_START.removeprefix(b"event: message_start\n")
    host.answer(
        "openai/a",
        anthropic_stream(MESSAGE_START, error_frame()),
        anthropic_stream(retry_message_start, text_delta("A"), MESSAGE_STOP),
    )
    core = make_core(model_list=[deployment("a", "a")], num_retries=1)
    frames = await collect_bytes(await open_stream(core))
    assert frames == [MESSAGE_START, text_delta("A"), MESSAGE_STOP]
    assert host.deployments_called() == ["a", "a"]


async def test_a_retry_after_a_live_message_start_drops_its_data_only_one_when_its_type_is_json_escaped(
    make_core: MakeCore, host: ScriptedHost
) -> None:
    escaped_message_start: Final = (
        b'data: {"type": "message\\u005fstart", "message": {"id": "msg_2", "type": "message", "content": []}}\n\n'
    )
    host.answer(
        "openai/a",
        anthropic_stream(MESSAGE_START, error_frame()),
        anthropic_stream(escaped_message_start, text_delta("A"), MESSAGE_STOP),
    )
    core: Final = make_core(model_list=[deployment("a", "a")], num_retries=1)
    frames: Final = await collect_bytes(await open_stream(core))
    assert frames == [MESSAGE_START, text_delta("A"), MESSAGE_STOP]


@pytest.mark.parametrize(
    "retry_keepalive",
    [
        b"id: 7\n" + PING,
        b": note\n" + PING,
        DATA_ONLY_PING,
        b"retry: 3000\n\n",
        b"id: 7\n\n",
    ],
    ids=[
        "ping-id-line-first",
        "ping-comment-line-first",
        "ping-data-only",
        "retry-field-only",
        "id-field-only",
    ],
)
@pytest.mark.parametrize(
    "retry_event_lines", [b"event: message_start\n", b""], ids=["start-with-event-line", "start-data-only"]
)
async def test_a_retry_after_a_live_message_start_drops_its_own_behind_a_keepalive_in_any_valid_sse_spelling(
    make_core: MakeCore, host: ScriptedHost, retry_keepalive: bytes, retry_event_lines: bytes
) -> None:
    retry_message_start: Final = retry_event_lines + RETRY_MESSAGE_START.removeprefix(b"event: message_start\n")
    host.answer(
        "openai/a",
        anthropic_stream(MESSAGE_START, error_frame()),
        anthropic_stream(retry_keepalive, retry_message_start, text_delta("A"), MESSAGE_STOP),
    )
    core = make_core(model_list=[deployment("a", "a")], num_retries=1)
    frames = await collect_bytes(await open_stream(core))
    assert b"".join(frames) == MESSAGE_START + retry_keepalive + text_delta("A") + MESSAGE_STOP
    assert host.deployments_called() == ["a", "a"]


@pytest.mark.parametrize(
    "retry_first_start",
    [
        b"event: message_start\n\n",
        b"event: ping\n" + RETRY_MESSAGE_START.removeprefix(b"event: message_start\n"),
    ],
    ids=["start-event-line-without-data", "start-data-under-a-ping-event-line"],
)
@pytest.mark.parametrize(
    "retry_event_lines", [b"event: message_start\n", b""], ids=["start-with-event-line", "start-data-only"]
)
async def test_a_retry_after_a_live_message_start_drops_every_start_it_sends_before_its_output(
    make_core: MakeCore, host: ScriptedHost, retry_first_start: bytes, retry_event_lines: bytes
) -> None:
    retry_message_start: Final = retry_event_lines + RETRY_MESSAGE_START.removeprefix(b"event: message_start\n")
    host.answer(
        "openai/a",
        anthropic_stream(MESSAGE_START, error_frame()),
        anthropic_stream(retry_first_start, retry_message_start, text_delta("A"), MESSAGE_STOP),
    )
    core: Final = make_core(model_list=[deployment("a", "a")], num_retries=1)
    frames: Final = await collect_bytes(await open_stream(core))
    assert frames == [MESSAGE_START, text_delta("A"), MESSAGE_STOP]


@pytest.mark.parametrize(
    "retry_preamble",
    [b'event: metadata\ndata: {"type": "metadata"}\n\n', b'data: {"type": "metadata"}\n\n'],
    ids=["named-event", "data-only-event"],
)
@pytest.mark.parametrize(
    "retry_event_lines", [b"event: message_start\n", b""], ids=["start-with-event-line", "start-data-only"]
)
async def test_a_retry_after_a_live_message_start_drops_its_own_behind_an_event_that_is_not_output(
    make_core: MakeCore, host: ScriptedHost, retry_preamble: bytes, retry_event_lines: bytes
) -> None:
    retry_message_start: Final = retry_event_lines + RETRY_MESSAGE_START.removeprefix(b"event: message_start\n")
    host.answer(
        "openai/a",
        anthropic_stream(MESSAGE_START, error_frame()),
        anthropic_stream(retry_preamble, retry_message_start, text_delta("A"), MESSAGE_STOP),
    )
    core = make_core(model_list=[deployment("a", "a")], num_retries=1)
    frames = await collect_bytes(await open_stream(core))
    assert b"".join(frames) == MESSAGE_START + retry_preamble + text_delta("A") + MESSAGE_STOP
    assert host.deployments_called() == ["a", "a"]


async def test_a_message_start_frame_whose_last_event_line_names_another_event_is_held_for_the_retry(
    make_core: MakeCore, host: ScriptedHost
) -> None:
    start_relabeled_as_ping: Final = b"event: message_start\nevent: ping\n" + MESSAGE_START.removeprefix(
        b"event: message_start\n"
    )
    host.answer(
        "openai/a",
        anthropic_stream(start_relabeled_as_ping, error_frame()),
        anthropic_stream(RETRY_MESSAGE_START, text_delta("A"), MESSAGE_STOP),
    )
    core = make_core(model_list=[deployment("a", "a")], num_retries=1)
    frames = await collect_bytes(await open_stream(core))
    assert b"".join(frames) == RETRY_MESSAGE_START + text_delta("A") + MESSAGE_STOP
    assert host.deployments_called() == ["a", "a"]


@pytest.mark.parametrize(
    "retry_event_lines", [b"event: message_start\n", b""], ids=["retry-with-event-line", "retry-data-only"]
)
async def test_a_data_only_first_message_start_is_held_so_the_client_gets_the_retrys_own(
    make_core: MakeCore, host: ScriptedHost, retry_event_lines: bytes
) -> None:
    data_only_message_start: Final = MESSAGE_START.removeprefix(b"event: message_start\n")
    retry_message_start: Final = retry_event_lines + RETRY_MESSAGE_START.removeprefix(b"event: message_start\n")
    host.answer(
        "openai/a",
        anthropic_stream(data_only_message_start, error_frame()),
        anthropic_stream(retry_message_start, text_delta("A"), MESSAGE_STOP),
    )
    core = make_core(model_list=[deployment("a", "a")], num_retries=1)
    frames = await collect_bytes(await open_stream(core))
    assert frames == [retry_message_start, text_delta("A"), MESSAGE_STOP]
    assert host.deployments_called() == ["a", "a"]


async def test_a_keepalive_sharing_a_chunk_with_the_retrys_message_start_still_reaches_the_client(
    make_core: MakeCore, host: ScriptedHost
) -> None:
    host.answer(
        "openai/a",
        anthropic_stream(MESSAGE_START, error_frame()),
        anthropic_stream(SSE_COMMENT + RETRY_MESSAGE_START, text_delta("A"), MESSAGE_STOP),
    )
    core = make_core(model_list=[deployment("a", "a")], num_retries=1)
    frames = await collect_bytes(await open_stream(core))
    assert b"".join(frames) == MESSAGE_START + SSE_COMMENT + text_delta("A") + MESSAGE_STOP


async def test_a_second_retry_after_a_live_message_start_reaches_the_client_with_a_single_message_start(
    make_core: MakeCore, host: ScriptedHost
) -> None:
    host.answer(
        "openai/a",
        anthropic_stream(MESSAGE_START, error_frame()),
        anthropic_stream(RETRY_MESSAGE_START, error_frame()),
        anthropic_stream(RETRY_MESSAGE_START, text_delta("A"), MESSAGE_STOP),
    )
    core = make_core(model_list=[deployment("a", "a")], num_retries=2)
    frames = await collect_bytes(await open_stream(core))
    assert frames == [MESSAGE_START, text_delta("A"), MESSAGE_STOP]
    assert host.deployments_called() == ["a", "a", "a"]


async def test_a_last_retry_cut_inside_its_message_start_sends_no_second_message_start_before_raising(
    make_core: MakeCore, host: ScriptedHost
) -> None:
    host.answer(
        "openai/a",
        anthropic_stream(MESSAGE_START, error_frame()),
        anthropic_stream(RETRY_MESSAGE_START[:30], error=server_error()),
    )
    core = make_core(model_list=[deployment("a", "a")], num_retries=1)
    seen: list[object] = []
    with pytest.raises(litellm.InternalServerError):
        await drain_into(await open_stream(core), seen)
    assert seen == [MESSAGE_START]


async def test_a_context_window_fallback_answers_with_its_own_message_start(
    make_core: MakeCore, host: ScriptedHost
) -> None:
    bridged_cut: Final = MidStreamFallbackError(
        message="too long",
        model="a",
        llm_provider="openai",
        original_exception=context_window("a"),
        is_pre_first_chunk=True,
    )
    host.answer("openai/a", anthropic_stream(MESSAGE_START, error=bridged_cut))
    host.answer("openai/b", anthropic_stream(RETRY_MESSAGE_START, text_delta("B"), MESSAGE_STOP))
    core = make_core(model_list=GROUPS_AB, context_window_fallbacks=[{"a": ["b"]}], num_retries=2)
    frames = await collect_bytes(await open_stream(core))
    assert frames == [RETRY_MESSAGE_START, text_delta("B"), MESSAGE_STOP]
    assert host.deployments_called() == ["a", "b"]


CONTEXT_WINDOW_FRAME: Final = error_frame("invalid_request_error", "too long")


async def test_a_bridged_context_window_error_frame_before_content_falls_back_through_the_context_window_chain(
    make_core: MakeCore, host: ScriptedHost
) -> None:
    host.answer("openai/a", anthropic_stream(MESSAGE_START, CONTEXT_WINDOW_FRAME, stream_failure=context_window("a")))
    host.answer("openai/b", anthropic_stream(RETRY_MESSAGE_START, text_delta("B"), MESSAGE_STOP))
    core = make_core(model_list=GROUPS_AB, context_window_fallbacks=[{"a": ["b"]}], num_retries=0)
    frames = await collect_bytes(await open_stream(core))
    assert frames == [RETRY_MESSAGE_START, text_delta("B"), MESSAGE_STOP]
    assert host.deployments_called() == ["a", "b"]


@pytest.mark.parametrize(
    ("chain", "called"),
    [
        pytest.param([{"model": "a", "max_tokens": 4}, "b"], ["a", "a", "b"], id="past a dict target of its own group"),
        pytest.param(["b", "c"], ["a", "b", "c"], id="once through groups that are all too small"),
    ],
)
async def test_streams_that_all_overflow_try_each_context_window_target_once(
    chain: list[object], called: list[str], make_core: MakeCore, host: ScriptedHost
) -> None:
    def overflows(name: str) -> Callable[..., ByteStream]:
        return anthropic_stream(MESSAGE_START, CONTEXT_WINDOW_FRAME, stream_failure=context_window(name))

    host.answer("openai/a", overflows("a"), overflows("a"))
    host.answer("openai/b", overflows("b"))
    host.answer("openai/c", overflows("c"))
    core: Final = make_core(
        model_list=[*GROUPS_AB, deployment("c", "c")], context_window_fallbacks=[{"a": chain}], num_retries=0
    )
    frames: Final = await collect_bytes(await open_stream(core))
    assert frames == [MESSAGE_START, CONTEXT_WINDOW_FRAME]
    assert host.deployments_called() == called


async def test_a_fallback_after_an_overflowed_dict_target_sends_the_params_that_target_set(
    make_core: MakeCore, host: ScriptedHost
) -> None:
    host.answer("openai/a", anthropic_stream(MESSAGE_START, CONTEXT_WINDOW_FRAME, stream_failure=context_window("a")))
    host.answer("openai/b", anthropic_stream(MESSAGE_START, CONTEXT_WINDOW_FRAME, stream_failure=context_window("b")))
    core: Final = make_core(
        model_list=[*GROUPS_AB, deployment("c", "c")],
        context_window_fallbacks=[{"a": [{"model": "b", "max_tokens": 4}, "c"]}],
        num_retries=0,
    )
    host.answer("openai/c", fallback_ok())
    await collect_bytes(await open_stream(core))
    assert [(call.deployment_id, call.kwargs["max_tokens"] == 4) for call in host.calls_to()] == [
        ("a", False),
        ("b", True),
        ("c", True),
    ]


async def test_a_stream_awaits_its_fallback_only_while_the_fallback_opens(
    make_core: MakeCore, host: ScriptedHost
) -> None:
    streams: Final[list[FallbackAwareAnthropicMessagesStream]] = []
    awaited_while_opening: Final[list[bool]] = []

    def open_fallback(**request: object) -> ByteStream:  # kwargs-ok: the host passes the request kwargs
        awaited_while_opening.append(streams[0].awaits_fallback)
        return fallback_ok()(**request)

    host.answer("openai/a", anthropic_stream(MESSAGE_START, CONTEXT_WINDOW_FRAME, stream_failure=context_window("a")))
    host.answer("openai/b", open_fallback)
    core: Final = make_core(model_list=GROUPS_AB, context_window_fallbacks=[{"a": ["b"]}], num_retries=0)
    stream: Final = await open_stream(core)
    assert isinstance(stream, FallbackAwareAnthropicMessagesStream)
    streams.append(stream)
    awaited_before: Final = stream.awaits_fallback
    await collect_bytes(stream)
    assert (awaited_before, awaited_while_opening, stream.awaits_fallback) == (False, [True], False)
    assert hidden(stream)["model_id"] == "b-stream"


async def test_a_stream_still_awaits_its_fallback_while_the_fallbacks_frames_before_content_are_held(
    make_core: MakeCore, host: ScriptedHost
) -> None:
    streams: Final[list[FallbackAwareAnthropicMessagesStream]] = []
    awaited_at_each_read: Final[list[bool]] = []

    class RecordsEachRead(ByteStream):
        async def __anext__(self) -> bytes:
            awaited_at_each_read.append(streams[0].awaits_fallback)
            return await super().__anext__()

    host.answer("openai/a", anthropic_stream(error=context_window("a")))
    host.answer("openai/b", lambda **_: RecordsEachRead((MESSAGE_START, text_delta("B"), MESSAGE_STOP), None, None))
    core: Final = make_core(model_list=GROUPS_AB, context_window_fallbacks=[{"a": ["b"]}], num_retries=0)
    stream: Final = await open_stream(core)
    assert isinstance(stream, FallbackAwareAnthropicMessagesStream)
    streams.append(stream)
    assert await collect_bytes(stream) == [MESSAGE_START, text_delta("B"), MESSAGE_STOP]
    assert awaited_at_each_read[:3] == [True, True, False]


async def test_no_keepalive_ping_is_sent_while_a_stream_awaits_its_fallback() -> None:
    ping_was_held: Final = asyncio.Event()

    class AwaitingFallback(ByteStream):
        @property
        def awaits_fallback(self) -> bool:
            ping_was_held.set()
            return True

        async def __anext__(self) -> bytes:
            await ping_was_held.wait()
            return await super().__anext__()

    sent: Final = ProxyBaseLLMRequestProcessing.async_sse_data_generator(
        response=AwaitingFallback((MESSAGE_START, MESSAGE_STOP), None, None),
        user_api_key_dict=UserAPIKeyAuth(api_key="hashed"),
        request_data={"model": "a"},
        proxy_logging_obj=ProxyLogging(user_api_key_cache=DualCache()),
        keepalive_ping_interval_seconds=0.01,
    )
    first: Final = await anext(sent)
    await sent.aclose()
    assert "message_start" in str(first)


async def test_headers_read_before_the_last_fallbacks_first_frame_name_the_last_fallback(
    make_core: MakeCore, host: ScriptedHost
) -> None:
    opened: Final = asyncio.Event()
    released: Final = asyncio.Event()

    class SlowToStart(ByteStream):
        async def __anext__(self) -> bytes:
            opened.set()
            await released.wait()
            return await super().__anext__()

    host.answer("openai/a", anthropic_stream(MESSAGE_START, CONTEXT_WINDOW_FRAME, stream_failure=context_window("a")))
    host.answer("openai/b", anthropic_stream(MESSAGE_START, CONTEXT_WINDOW_FRAME, stream_failure=context_window("b")))
    host.answer("openai/c", anthropic_stream(MESSAGE_START, CONTEXT_WINDOW_FRAME, stream_failure=context_window("c")))
    host.answer(
        "openai/d", lambda **_: SlowToStart((MESSAGE_START, text_delta("D"), MESSAGE_STOP), None, {"model_id": "d"})
    )
    core: Final = make_core(
        model_list=[*GROUPS_AB, deployment("c", "c"), deployment("d", "d")],
        context_window_fallbacks=[{"a": ["b", "c", "d"]}],
        num_retries=0,
    )
    stream: Final = await open_stream(core)
    assert isinstance(stream, FallbackAwareAnthropicMessagesStream)
    reading: Final = asyncio.ensure_future(collect_bytes(stream))
    await asyncio.wait_for(opened.wait(), timeout=5)
    stream.follow_source_attribution()
    served_before_the_first_frame: Final = hidden(stream)["model_id"]
    released.set()
    assert await reading == [MESSAGE_START, text_delta("D"), MESSAGE_STOP]
    assert served_before_the_first_frame == "d"


async def test_a_bridged_context_window_error_frame_before_content_falls_back_through_the_regular_chain(
    make_core: MakeCore, host: ScriptedHost
) -> None:
    host.answer(
        "openai/a", anthropic_stream(MESSAGE_START, CONTEXT_WINDOW_FRAME, stream_failure=context_window("a"))
    )
    host.answer("openai/b", anthropic_stream(RETRY_MESSAGE_START, text_delta("B"), MESSAGE_STOP))
    core = make_core(model_list=GROUPS_AB, fallbacks=[{"a": ["b"]}], num_retries=0)
    frames = await collect_bytes(await open_stream(core))
    assert frames == [RETRY_MESSAGE_START, text_delta("B"), MESSAGE_STOP]
    assert host.deployments_called() == ["a", "b"]


@pytest.mark.parametrize(
    "settings",
    [
        pytest.param({"context_window_fallbacks": [{"a": ["b"]}]}, id="the context window chain"),
        pytest.param({"fallbacks": [{"a": ["b"]}]}, id="the regular chain"),
    ],
)
async def test_a_context_window_error_raised_before_content_falls_back(
    settings: dict[str, object], make_core: MakeCore, host: ScriptedHost
) -> None:
    host.answer("openai/a", anthropic_stream(MESSAGE_START, error=context_window("a")))
    host.answer("openai/b", anthropic_stream(RETRY_MESSAGE_START, text_delta("B"), MESSAGE_STOP))
    core = make_core(model_list=GROUPS_AB, num_retries=0, **settings)
    frames = await collect_bytes(await open_stream(core))
    assert frames == [RETRY_MESSAGE_START, text_delta("B"), MESSAGE_STOP]
    assert host.deployments_called() == ["a", "b"]


async def test_no_frame_reaches_the_client_when_the_fallback_also_overflows_before_content(
    make_core: MakeCore, host: ScriptedHost
) -> None:
    host.answer("openai/a", anthropic_stream(MESSAGE_START, error=context_window("a")))
    host.answer("openai/b", anthropic_stream(RETRY_MESSAGE_START, error=context_window("b")))
    core = make_core(model_list=GROUPS_AB, context_window_fallbacks=[{"a": ["b"]}], num_retries=0)
    stream = await open_stream(core)
    with pytest.raises(litellm.ContextWindowExceededError):
        await anext(aiter(stream))
    assert host.deployments_called() == ["a", "b"]


@pytest.mark.parametrize("keepalive", [PING, SSE_COMMENT])
async def test_a_keepalive_from_a_fallback_that_then_overflows_before_content_reaches_no_client_and_stays_awaited(
    make_core: MakeCore, host: ScriptedHost, keepalive: bytes
) -> None:
    host.answer("openai/a", anthropic_stream(error=context_window("a")))
    host.answer("openai/b", anthropic_stream(RETRY_MESSAGE_START, keepalive, error=context_window("b")))
    core: Final = make_core(model_list=GROUPS_AB, context_window_fallbacks=[{"a": ["b"]}], num_retries=0)
    stream: Final = await open_stream(core)
    assert isinstance(stream, FallbackAwareAnthropicMessagesStream)
    with pytest.raises(litellm.ContextWindowExceededError):
        await anext(aiter(stream))
    assert stream.awaits_fallback is True


async def test_no_frame_reaches_the_client_when_the_context_window_fallback_sends_an_error_frame_before_content(
    make_core: MakeCore, host: ScriptedHost
) -> None:
    host.answer("openai/a", anthropic_stream(MESSAGE_START, error=context_window("a")))
    host.answer("openai/b", anthropic_stream(RETRY_MESSAGE_START, error_frame()))
    core = make_core(model_list=GROUPS_AB, context_window_fallbacks=[{"a": ["b"]}], num_retries=0)
    stream = await open_stream(core)
    with pytest.raises(litellm.InternalServerError, match="Overloaded"):
        await anext(aiter(stream))
    assert host.deployments_called() == ["a", "b"]


class _OutcomeRecorder(CustomLogger):
    def __init__(self) -> None:
        super().__init__()
        self.outcomes: Final[list[str]] = []

    async def async_log_success_event(self, kwargs: object, response_obj: object, start_time: object, end_time: object) -> None:
        self.outcomes.append("success")

    async def async_log_failure_event(self, kwargs: object, response_obj: object, start_time: object, end_time: object) -> None:
        self.outcomes.append("failure")


async def test_a_context_window_fallback_that_sends_an_error_frame_before_content_logs_no_success(
    make_core: MakeCore, host: ScriptedHost
) -> None:
    recorder: Final = _OutcomeRecorder()
    fallback_logging: Final = LiteLLMLogging(
        model="claude-sonnet-5",
        messages=MESSAGES,
        stream=True,
        call_type="anthropic_messages",
        start_time=datetime(2026, 1, 1),
        litellm_call_id="fallback-error-frame",
        function_id="fallback-error-frame",
        dynamic_async_success_callbacks=[recorder],
        dynamic_async_failure_callbacks=[recorder],
    )

    async def fallback_frames() -> AsyncIterator[bytes]:
        yield RETRY_MESSAGE_START
        yield error_frame()

    upstream: Final = MagicMock(spec=httpx.Response)
    upstream.status_code = 200
    upstream.aiter_bytes = fallback_frames

    def fallback_stream(**_request: object) -> AsyncIterator[bytes]:  # kwargs-ok: the host passes the request kwargs
        return PassThroughStreamingHandler.chunk_processor(
            response=upstream,
            request_body={"model": "claude-sonnet-5", "stream": True},
            litellm_logging_obj=fallback_logging,
            endpoint_type=EndpointType.ANTHROPIC,
            start_time=datetime(2026, 1, 1),
            passthrough_success_handler_obj=MagicMock(),
            url_route="/v1/messages",
        )

    host.answer("openai/a", anthropic_stream(MESSAGE_START, error=context_window("a")))
    host.answer("openai/b", fallback_stream)
    core = make_core(model_list=GROUPS_AB, context_window_fallbacks=[{"a": ["b"]}], num_retries=0)
    stream = await open_stream(core)
    with pytest.raises(litellm.InternalServerError, match="Overloaded"):
        await anext(aiter(stream))
    await asyncio.wait_for(GLOBAL_LOGGING_WORKER.flush(), timeout=10.0)
    assert recorder.outcomes == ["failure"]


async def test_every_retry_of_a_failed_context_window_fallback_has_recorded_its_tokens_when_the_error_reaches_the_caller(
    make_core: MakeCore, host: ScriptedHost
) -> None:
    attempts: Final[list[LiteLLMLogging]] = []
    message_start: Final = sse(
        "message_start",
        {
            "type": "message_start",
            "message": {
                "id": "msg_2",
                "type": "message",
                "role": "assistant",
                "model": "claude-sonnet-4-5",
                "content": [],
                "usage": {"input_tokens": 1000, "output_tokens": 0},
            },
        },
    )

    async def overloaded_after_reading_the_prompt() -> AsyncIterator[bytes]:
        yield message_start
        yield error_frame()

    upstream: Final = MagicMock(spec=httpx.Response)
    upstream.status_code = 200
    upstream.aiter_bytes = overloaded_after_reading_the_prompt

    def fallback_stream(**_request: object) -> AsyncIterator[bytes]:
        attempt_logging: Final = LiteLLMLogging(
            model="claude-sonnet-4-5",
            messages=MESSAGES,
            stream=True,
            call_type="anthropic_messages",
            start_time=datetime(2026, 1, 1),
            litellm_call_id=f"fallback-attempt-{len(attempts)}",
            function_id="fallback-attempt",
        )
        attempts.append(attempt_logging)
        return PassThroughStreamingHandler.chunk_processor(
            response=upstream,
            request_body={"model": "claude-sonnet-4-5", "stream": True},
            litellm_logging_obj=attempt_logging,
            endpoint_type=EndpointType.ANTHROPIC,
            start_time=datetime(2026, 1, 1),
            passthrough_success_handler_obj=MagicMock(),
            url_route="/v1/messages",
        )

    host.answer("openai/a", anthropic_stream(MESSAGE_START, error=context_window("a")))
    host.answer("openai/b", fallback_stream)
    core = make_core(model_list=GROUPS_AB, context_window_fallbacks=[{"a": ["b"]}], num_retries=2)
    stream = await open_stream(core)
    with pytest.raises(litellm.InternalServerError, match="Overloaded"):
        await anext(aiter(stream))
    recorded: Final = [attempt.model_call_details.get("combined_usage_object") for attempt in attempts]
    assert [getattr(usage, "prompt_tokens", None) for usage in recorded] == [1000, 1000, 1000], (
        "an attempt whose tokens are recorded after the request's failure is billed is left off the bill"
    )


async def test_the_provider_error_behind_a_bridged_error_frame_surfaces_when_the_context_window_fallback_fails(
    make_core: MakeCore, host: ScriptedHost
) -> None:
    host.answer("openai/a", anthropic_stream(MESSAGE_START, error=context_window("a")))
    host.answer("openai/b", anthropic_stream(RETRY_MESSAGE_START, error_frame(), stream_failure=context_window("b")))
    core = make_core(model_list=GROUPS_AB, context_window_fallbacks=[{"a": ["b"]}], num_retries=0)
    stream = await open_stream(core)
    with pytest.raises(litellm.ContextWindowExceededError, match="too long"):
        await anext(aiter(stream))
    assert host.deployments_called() == ["a", "b"]


async def test_the_provider_error_surfaces_when_the_second_context_window_fallback_writes_the_bridged_error_frame(
    make_core: MakeCore, host: ScriptedHost
) -> None:
    host.answer("openai/a", anthropic_stream(MESSAGE_START, error=context_window("a")))
    host.answer("openai/b", anthropic_stream(RETRY_MESSAGE_START, error_frame(), stream_failure=context_window("b")))
    host.answer("openai/c", anthropic_stream(RETRY_MESSAGE_START, error_frame(), stream_failure=context_window("c")))
    core = make_core(
        model_list=[*GROUPS_AB, deployment("c", "c")],
        context_window_fallbacks=[{"a": ["b"]}, {"b": ["c"]}],
        num_retries=0,
    )
    stream = await open_stream(core)
    with pytest.raises(litellm.ContextWindowExceededError, match="too long"):
        await anext(aiter(stream))
    assert host.deployments_called()[:3] == ["a", "b", "c"]


async def test_the_fallback_message_start_still_reaches_the_client_when_an_error_frame_fallback_fails_before_content(
    make_core: MakeCore, host: ScriptedHost
) -> None:
    host.answer("openai/a", anthropic_stream(MESSAGE_START, error_frame()))
    host.answer("openai/b", anthropic_stream(RETRY_MESSAGE_START, error=context_window("b")))
    core = make_core(model_list=GROUPS_AB, fallbacks=[{"a": ["b"]}], num_retries=0)
    stream = aiter(await open_stream(core))
    assert await anext(stream) == RETRY_MESSAGE_START
    with pytest.raises(litellm.ContextWindowExceededError):
        await anext(stream)


async def test_a_context_window_error_raised_before_content_reaches_the_caller_when_its_chain_has_no_target(
    make_core: MakeCore, host: ScriptedHost
) -> None:
    host.answer("openai/a", anthropic_stream(MESSAGE_START, error=context_window("a")))
    host.answer("openai/b", fallback_ok())
    core = make_core(model_list=GROUPS_AB, context_window_fallbacks=[{"a": ["b"]}], max_fallbacks=0, num_retries=0)
    with pytest.raises(litellm.ContextWindowExceededError):
        await collect_bytes(await open_stream(core))
    assert host.deployments_called() == ["a"]


@pytest.mark.parametrize(
    "settings",
    [
        pytest.param({"context_window_fallbacks": [{"a": ["a"]}]}, id="a chain naming only the group itself"),
        pytest.param({"context_window_fallbacks": [{"a": []}], "fallbacks": [{"a": ["b"]}]}, id="an empty chain"),
        pytest.param({"context_window_fallbacks": [{"a": ["b"]}], "max_fallbacks": 0}, id="max_fallbacks of zero"),
    ],
)
async def test_a_bridged_context_window_error_frame_is_forwarded_when_its_chain_has_no_target_to_run(
    settings: dict[str, object], make_core: MakeCore, host: ScriptedHost
) -> None:
    host.answer(
        "openai/a", anthropic_stream(MESSAGE_START, CONTEXT_WINDOW_FRAME, stream_failure=context_window("a"))
    )
    host.answer("openai/b", fallback_ok())
    core = make_core(model_list=GROUPS_AB, num_retries=0, **settings)
    frames = await collect_bytes(await open_stream(core))
    assert frames == [MESSAGE_START, CONTEXT_WINDOW_FRAME]
    assert host.deployments_called() == ["a"]


async def test_a_raised_error_before_content_keeps_its_message_start_when_only_a_context_window_chain_is_set(
    make_core: MakeCore, host: ScriptedHost
) -> None:
    host.answer("openai/a", anthropic_stream(MESSAGE_START, error=litellm.InternalServerError("boom", "openai", "a")))
    host.answer("openai/b", fallback_ok())
    core = make_core(model_list=GROUPS_AB, context_window_fallbacks=[{"a": ["b"]}], num_retries=0)
    seen: list[object] = []
    stream: Final = await open_stream(core)
    with pytest.raises(litellm.InternalServerError):
        await drain_into(stream, seen)
    assert seen == [MESSAGE_START]
    assert host.deployments_called() == ["a"]


async def test_a_bridged_context_window_error_frame_is_forwarded_when_only_a_content_policy_chain_is_set(
    make_core: MakeCore, host: ScriptedHost
) -> None:
    host.answer(
        "openai/a", anthropic_stream(MESSAGE_START, CONTEXT_WINDOW_FRAME, stream_failure=context_window("a"))
    )
    host.answer("openai/b", fallback_ok())
    core = make_core(model_list=GROUPS_AB, content_policy_fallbacks=[{"a": ["b"]}], num_retries=0)
    frames = await collect_bytes(await open_stream(core))
    assert frames == [MESSAGE_START, CONTEXT_WINDOW_FRAME]
    assert host.deployments_called() == ["a"]


async def test_a_bridged_context_window_error_frame_after_content_is_forwarded_without_fallback(
    make_core: MakeCore, host: ScriptedHost
) -> None:
    host.answer(
        "openai/a",
        anthropic_stream(MESSAGE_START, text_delta("x"), CONTEXT_WINDOW_FRAME, stream_failure=context_window("a")),
    )
    host.answer("openai/b", fallback_ok())
    core = make_core(model_list=GROUPS_AB, context_window_fallbacks=[{"a": ["b"]}], num_retries=0)
    frames = await collect_bytes(await open_stream(core))
    assert frames == [MESSAGE_START, text_delta("x"), CONTEXT_WINDOW_FRAME]
    assert host.deployments_called() == ["a"]


async def test_a_bridged_context_window_error_frame_without_a_context_window_chain_is_forwarded(
    make_core: MakeCore, host: ScriptedHost
) -> None:
    host.answer("openai/a", anthropic_stream(MESSAGE_START, CONTEXT_WINDOW_FRAME, stream_failure=context_window("a")))
    core = make_core(model_list=GROUPS_AB, num_retries=0)
    frames = await collect_bytes(await open_stream(core))
    assert frames == [MESSAGE_START, CONTEXT_WINDOW_FRAME]
    assert host.deployments_called() == ["a"]


@pytest.mark.parametrize(
    ("first_attempt", "expected"),
    [
        ((DATA_ONLY_PING, MESSAGE_START), [RETRY_MESSAGE_START, text_delta("A"), MESSAGE_STOP]),
        ((MESSAGE_START, DATA_ONLY_PING), [MESSAGE_START, text_delta("A"), MESSAGE_STOP]),
    ],
    ids=["before-message-start", "after-message-start"],
)
async def test_an_unrecognized_frame_before_content_is_held_and_leaves_the_retry_available(
    make_core: MakeCore, host: ScriptedHost, first_attempt: tuple[bytes, ...], expected: list[bytes]
) -> None:
    host.answer(
        "openai/a",
        anthropic_stream(*first_attempt, error_frame()),
        anthropic_stream(RETRY_MESSAGE_START, text_delta("A"), MESSAGE_STOP),
    )
    core = make_core(model_list=[deployment("a", "a")], num_retries=1)
    frames = await collect_bytes(await open_stream(core))
    assert frames == expected
    assert host.deployments_called() == ["a", "a"]


async def test_a_split_error_frame_after_a_live_message_start_is_retried(
    make_core: MakeCore, host: ScriptedHost
) -> None:
    frame = error_frame()
    host.answer("openai/a", anthropic_stream(MESSAGE_START, frame[:30], frame[30:]), answered_ok())
    core = make_core(model_list=[deployment("a", "a")], num_retries=2)
    frames = await collect_bytes(await open_stream(core))
    assert frames == [MESSAGE_START, text_delta("A"), MESSAGE_STOP]
    assert host.deployments_called() == ["a", "a"]


async def test_a_retry_that_errors_before_its_message_start_forwards_its_error_frame(
    make_core: MakeCore, host: ScriptedHost
) -> None:
    retry_error: Final = error_frame("api_error", "retry failed")
    host.answer("openai/a", anthropic_stream(MESSAGE_START, error_frame()), anthropic_stream(retry_error))
    core = make_core(model_list=[deployment("a", "a")], num_retries=1)
    frames = await collect_bytes(await open_stream(core))
    assert frames == [MESSAGE_START, retry_error]
    assert host.deployments_called() == ["a", "a"]


# --- safeguard refusals ------------------------------------------------------------------------


async def test_a_refusal_with_stop_details_before_content_falls_back(make_core: MakeCore, host: ScriptedHost) -> None:
    host.answer("openai/a", anthropic_stream(MESSAGE_START, refusal_delta(REFUSAL_DETAILS), MESSAGE_STOP))
    host.answer("openai/b", fallback_ok())
    core = make_core(model_list=GROUPS_AB, fallbacks=[{"a": ["b"]}], num_retries=0)
    frames = await collect_bytes(await open_stream(core))
    assert frames == [MESSAGE_START, text_delta("B"), MESSAGE_STOP]
    assert host.deployments_called() == ["a", "b"]


async def test_a_refusal_falls_back_through_the_content_policy_chain(make_core: MakeCore, host: ScriptedHost) -> None:
    host.answer("openai/a", anthropic_stream(MESSAGE_START, refusal_delta(REFUSAL_DETAILS), MESSAGE_STOP))
    host.answer("openai/b", fallback_ok())
    core = make_core(model_list=GROUPS_AB, content_policy_fallbacks=[{"a": ["b"]}], num_retries=0)
    frames = await collect_bytes(await open_stream(core))
    assert frames == [MESSAGE_START, text_delta("B"), MESSAGE_STOP]
    assert host.deployments_called() == ["a", "b"]


async def test_a_refusal_without_stop_details_is_forwarded(make_core: MakeCore, host: ScriptedHost) -> None:
    host.answer("openai/a", anthropic_stream(MESSAGE_START, refusal_delta(), MESSAGE_STOP))
    host.answer("openai/b", fallback_ok())
    core = make_core(model_list=GROUPS_AB, fallbacks=[{"a": ["b"]}], num_retries=0)
    frames = await collect_bytes(await open_stream(core))
    assert frames == [MESSAGE_START, refusal_delta(), MESSAGE_STOP]
    assert host.deployments_called() == ["a"]


@pytest.mark.parametrize(
    ("router_arguments", "request_kwargs"),
    [({"fallbacks": [{"a": ["b"]}]}, {"disable_fallbacks": True}), ({}, {})],
    ids=["fallbacks-disabled", "no-fallbacks"],
)
async def test_a_refusal_with_no_reachable_fallback_is_forwarded(
    make_core: MakeCore, host: ScriptedHost, router_arguments: dict[str, object], request_kwargs: dict[str, object]
) -> None:
    host.answer("openai/a", anthropic_stream(MESSAGE_START, refusal_delta(REFUSAL_DETAILS), MESSAGE_STOP))
    host.answer("openai/b", fallback_ok())
    core = make_core(model_list=GROUPS_AB, num_retries=0, **router_arguments)
    frames = await collect_bytes(await open_stream(core, **request_kwargs))
    assert frames == [MESSAGE_START, refusal_delta(REFUSAL_DETAILS), MESSAGE_STOP]
    assert host.deployments_called() == ["a"]


async def test_a_refusal_after_content_is_forwarded(make_core: MakeCore, host: ScriptedHost) -> None:
    host.answer("openai/a", anthropic_stream(MESSAGE_START, text_delta("x"), refusal_delta(REFUSAL_DETAILS)))
    host.answer("openai/b", fallback_ok())
    core = make_core(model_list=GROUPS_AB, fallbacks=[{"a": ["b"]}], num_retries=0)
    frames = await collect_bytes(await open_stream(core))
    assert frames == [MESSAGE_START, text_delta("x"), refusal_delta(REFUSAL_DETAILS)]
    assert host.deployments_called() == ["a"]


# --- what the fallback hands back --------------------------------------------------------------


async def test_a_fallback_that_answers_without_streaming_is_replayed_as_an_sse_lifecycle(
    make_core: MakeCore, host: ScriptedHost
) -> None:
    host.answer("openai/a", anthropic_stream(MESSAGE_START, error_frame()))
    host.answer(
        "openai/b",
        {
            "id": "msg_b",
            "type": "message",
            "role": "assistant",
            "model": "b",
            "content": [{"type": "text", "text": "B"}],
            "stop_reason": "end_turn",
            "stop_sequence": None,
            "usage": {"input_tokens": 1, "output_tokens": 1},
        },
    )
    core = make_core(model_list=GROUPS_AB, fallbacks=[{"a": ["b"]}], num_retries=0)
    frames = await collect_bytes(await open_stream(core))
    assert event_names(frames) == [
        b"message_start",
        b"content_block_start",
        b"content_block_delta",
        b"content_block_stop",
        b"message_delta",
        b"message_stop",
    ]
    assert b'"B"' in frames[2]


async def test_a_retry_that_answers_without_streaming_after_a_live_message_start_is_replayed_without_its_own(
    make_core: MakeCore, host: ScriptedHost
) -> None:
    host.answer(
        "openai/a",
        anthropic_stream(MESSAGE_START, error_frame()),
        {
            "id": "msg_2",
            "type": "message",
            "role": "assistant",
            "model": "a",
            "content": [{"type": "text", "text": "A"}],
            "stop_reason": "end_turn",
            "stop_sequence": None,
            "usage": {"input_tokens": 1, "output_tokens": 1},
        },
    )
    core = make_core(model_list=[deployment("a", "a")], num_retries=1)
    frames = await collect_bytes(await open_stream(core))
    assert frames[0] == MESSAGE_START
    assert event_names(frames) == [
        b"message_start",
        b"content_block_start",
        b"content_block_delta",
        b"content_block_stop",
        b"message_delta",
        b"message_stop",
    ]
    assert host.deployments_called() == ["a", "a"]


# --- hidden params on the returned stream ------------------------------------------------------


async def test_a_stream_without_recovery_reports_the_serving_deployment(
    make_core: MakeCore, host: ScriptedHost
) -> None:
    host.answer("openai/a", answered_ok())
    core = make_core(model_list=GROUPS_AB, fallbacks=[{"a": ["b"]}], num_retries=0)
    stream = await open_stream(core)
    await collect_bytes(stream)
    assert hidden(stream)["model_id"] == "a"
    assert headers(stream) == {
        "x-litellm-model-group": "a",
        "x-litellm-attempted-retries": 0,
        "x-litellm-attempted-fallbacks": 0,
    }


async def test_after_a_stream_fallback_the_stream_carries_the_fallbacks_hidden_params_and_headers(
    make_core: MakeCore, host: ScriptedHost
) -> None:
    host.answer("openai/a", anthropic_stream(MESSAGE_START, error_frame()))
    host.answer("openai/b", fallback_ok())
    core = make_core(model_list=GROUPS_AB, fallbacks=[{"a": ["b"]}], num_retries=0)
    stream = await open_stream(core)
    await collect_bytes(stream)
    assert hidden(stream)["model_id"] == "b-stream"
    assert headers(stream) == {
        "x-litellm-model-group": "b",
        "x-litellm-attempted-retries": 0,
        "x-litellm-attempted-fallbacks": 1,
        "x-provider-request-id": "req-b",
    }


async def test_after_retries_then_a_fallback_the_retry_budget_header_lingers(
    make_core: MakeCore, host: ScriptedHost
) -> None:
    host.answer("openai/a", anthropic_stream(MESSAGE_START, error_frame()))
    host.answer("openai/b", answered_ok())
    core = make_core(model_list=GROUPS_AB, fallbacks=[{"a": ["b"]}], num_retries=1)
    stream = await open_stream(core)
    await collect_bytes(stream)
    assert headers(stream) == {
        "x-litellm-model-group": "b",
        "x-litellm-attempted-retries": 0,
        "x-litellm-attempted-fallbacks": 1,
        "x-litellm-max-retries": 1,
    }


async def test_a_stream_retry_keeps_reporting_the_first_deployment_when_the_retry_has_no_hidden_params(
    make_core: MakeCore, host: ScriptedHost
) -> None:
    host.answer("*", anthropic_stream(MESSAGE_START, error=server_error()), answered_ok())
    core = make_core(model_list=[deployment("a", "a1"), deployment("a", "a2")], num_retries=1)
    stream = await open_stream(core)
    await collect_bytes(stream)
    first, _retried = host.deployments_called()
    assert hidden(stream)["model_id"] == first
    assert headers(stream)["x-litellm-attempted-retries"] == 1


PRIMARY_RATE_LIMITED: Final = "litellm.RateLimitError: slow down"
OUTCOME: Final = "\n\nLiteLLM: model group 'a' failed with the error above. Fallback to b also failed: "
FALLBACK_FRAME_DOWN: Final = error_frame("api_error", "fallback down")


def frame_error_message(frame: bytes) -> str:
    data_line: Final = next(line for line in frame.split(b"\n") if line.startswith(b"data: "))
    payload: Final = TypeAdapter(dict[str, dict[str, str] | str]).validate_json(data_line.removeprefix(b"data: "))
    error: Final = payload["error"]
    assert isinstance(error, dict)
    assert error["type"] == "api_error"
    return error["message"]


def with_router_debug(make_core: MakeCore, host: ScriptedHost) -> RouterCore:
    host.set_dynamic(expose_router_debug_in_errors=True)
    return make_core(model_list=GROUPS_AB, fallbacks=[{"a": ["b"]}], num_retries=0)


async def test_a_fallback_stream_raising_before_content_carries_the_primarys_error_and_the_outcome(
    make_core: MakeCore, host: ScriptedHost
) -> None:
    host.answer("openai/a", rate_limit())
    host.answer("openai/b", anthropic_stream(MESSAGE_START, error=server_error()))
    core = with_router_debug(make_core, host)
    seen: list[object] = []
    with pytest.raises(litellm.InternalServerError) as raised:
        await drain_into(await open_stream(core), seen)
    assert seen == [MESSAGE_START]
    assert raised.value.message == f"{PRIMARY_RATE_LIMITED}{OUTCOME}litellm.InternalServerError: boom"
    assert host.deployments_called() == ["a", "b"]


async def test_a_fallback_streams_error_frame_before_content_carries_the_primarys_error_and_the_outcome(
    make_core: MakeCore, host: ScriptedHost
) -> None:
    host.answer("openai/a", rate_limit())
    host.answer("openai/b", anthropic_stream(MESSAGE_START, FALLBACK_FRAME_DOWN))
    core = with_router_debug(make_core, host)
    frames = await collect_bytes(await open_stream(core))
    assert event_names(frames) == [b"message_start", b"error"]
    message = frame_error_message(frames[1])
    assert message.startswith(f"{PRIMARY_RATE_LIMITED}{OUTCOME}")
    assert "fallback down" in message.removeprefix(f"{PRIMARY_RATE_LIMITED}{OUTCOME}")


async def test_a_primary_error_frame_whose_fallback_fails_to_open_carries_the_outcome(
    make_core: MakeCore, host: ScriptedHost
) -> None:
    host.answer("openai/a", anthropic_stream(MESSAGE_START, error_frame("overloaded_error", "primary overloaded")))
    host.answer("openai/b", server_error())
    core = with_router_debug(make_core, host)
    with pytest.raises(litellm.InternalServerError, match="primary overloaded") as raised:
        await collect_bytes(await open_stream(core))
    assert raised.value.message.endswith(f"{OUTCOME}litellm.InternalServerError: boom")


async def test_a_primary_error_frame_whose_fallback_stream_fails_before_content_carries_both_errors(
    make_core: MakeCore, host: ScriptedHost
) -> None:
    host.answer("openai/a", anthropic_stream(MESSAGE_START, error_frame("overloaded_error", "primary overloaded")))
    host.answer("openai/b", anthropic_stream(MESSAGE_START, FALLBACK_FRAME_DOWN))
    core = with_router_debug(make_core, host)
    frames = await collect_bytes(await open_stream(core))
    assert event_names(frames) == [b"message_start", b"error"]
    primary, _, fallback = frame_error_message(frames[1]).partition(OUTCOME)
    assert "primary overloaded" in primary
    assert "fallback down" in fallback


async def test_a_fallback_streams_error_frame_after_content_is_forwarded_verbatim(
    make_core: MakeCore, host: ScriptedHost
) -> None:
    host.answer("openai/a", rate_limit())
    host.answer("openai/b", anthropic_stream(MESSAGE_START, text_delta("B"), FALLBACK_FRAME_DOWN))
    core = with_router_debug(make_core, host)
    frames = await collect_bytes(await open_stream(core))
    assert frames == [MESSAGE_START, text_delta("B"), FALLBACK_FRAME_DOWN]


async def test_a_fallback_stream_raising_after_content_raises_its_own_error(
    make_core: MakeCore, host: ScriptedHost
) -> None:
    host.answer("openai/a", rate_limit())
    host.answer("openai/b", anthropic_stream(MESSAGE_START, text_delta("B"), error=server_error()))
    core = with_router_debug(make_core, host)
    with pytest.raises(litellm.InternalServerError) as raised:
        await collect_bytes(await open_stream(core))
    assert raised.value.message == "litellm.InternalServerError: boom"


async def test_an_error_frame_with_no_fallback_is_forwarded_verbatim_under_router_debug(
    make_core: MakeCore, host: ScriptedHost
) -> None:
    host.set_dynamic(expose_router_debug_in_errors=True)
    host.answer("openai/a", anthropic_stream(MESSAGE_START, FALLBACK_FRAME_DOWN))
    core = make_core(model_list=GROUPS_AB, num_retries=0)
    frames = await collect_bytes(await open_stream(core))
    assert frames == [MESSAGE_START, FALLBACK_FRAME_DOWN]


async def test_without_router_debug_a_fallback_streams_error_frame_is_forwarded_verbatim(
    make_core: MakeCore, host: ScriptedHost
) -> None:
    host.answer("openai/a", rate_limit())
    host.answer("openai/b", anthropic_stream(MESSAGE_START, FALLBACK_FRAME_DOWN))
    core = make_core(model_list=GROUPS_AB, fallbacks=[{"a": ["b"]}], num_retries=0)
    frames = await collect_bytes(await open_stream(core))
    assert frames == [MESSAGE_START, FALLBACK_FRAME_DOWN]


TOOL_USE_START: Final = sse(
    "content_block_start",
    {
        "type": "content_block_start",
        "index": 0,
        "content_block": {"type": "tool_use", "id": "t1", "name": "f", "input": {}},
    },
)


@pytest.mark.parametrize(
    "content",
    [
        (text_delta("B")[:3], text_delta("B")[3:]),
        (text_delta("B")[:10], text_delta("B")[10:]),
        (text_delta("B")[:20], text_delta("B")[20:]),
        (TOOL_USE_START,),
        (BLOCK_START,),
    ],
    ids=["text_delta_split_at_3", "text_delta_split_at_10", "text_delta_split_at_20", "tool_use_start", "text_start"],
)
async def test_a_fallback_stream_raising_after_any_frame_past_message_start_raises_its_own_error(
    make_core: MakeCore, host: ScriptedHost, content: tuple[bytes, ...]
) -> None:
    host.answer("openai/a", rate_limit())
    host.answer("openai/b", anthropic_stream(MESSAGE_START, *content, error=server_error()))
    core = with_router_debug(make_core, host)
    with pytest.raises(litellm.InternalServerError) as raised:
        await collect_bytes(await open_stream(core))
    assert raised.value.message == "litellm.InternalServerError: boom"


@pytest.mark.parametrize(
    "content",
    [
        (text_delta("B")[:3], text_delta("B")[3:]),
        (text_delta("B")[:20], text_delta("B")[20:]),
        (TOOL_USE_START,),
    ],
    ids=["text_delta_split_at_3", "text_delta_split_at_20", "tool_use_start"],
)
async def test_a_fallback_streams_error_frame_after_any_frame_past_message_start_is_forwarded_verbatim(
    make_core: MakeCore, host: ScriptedHost, content: tuple[bytes, ...]
) -> None:
    host.answer("openai/a", rate_limit())
    host.answer("openai/b", anthropic_stream(MESSAGE_START, *content, FALLBACK_FRAME_DOWN))
    core = with_router_debug(make_core, host)
    frames = await collect_bytes(await open_stream(core))
    assert b"".join(frames) == b"".join((MESSAGE_START, *content, FALLBACK_FRAME_DOWN))


@pytest.mark.parametrize(
    "chunks",
    [
        (MESSAGE_START, text_delta("B") + FALLBACK_FRAME_DOWN),
        (MESSAGE_START + text_delta("B") + FALLBACK_FRAME_DOWN,),
    ],
    ids=["delta_and_error_in_one_chunk", "start_delta_and_error_in_one_chunk"],
)
async def test_a_fallback_streams_error_frame_sharing_a_chunk_with_content_is_forwarded_verbatim(
    make_core: MakeCore, host: ScriptedHost, chunks: tuple[bytes, ...]
) -> None:
    host.answer("openai/a", rate_limit())
    host.answer("openai/b", anthropic_stream(*chunks))
    core = with_router_debug(make_core, host)
    frames = await collect_bytes(await open_stream(core))
    assert b"".join(frames) == MESSAGE_START + text_delta("B") + FALLBACK_FRAME_DOWN


@pytest.mark.parametrize("cut_at", [5, 25, 50])
async def test_a_fallback_streams_error_frame_split_across_chunks_carries_the_primarys_error(
    make_core: MakeCore, host: ScriptedHost, cut_at: int
) -> None:
    host.answer("openai/a", rate_limit())
    host.answer(
        "openai/b",
        anthropic_stream(MESSAGE_START, FALLBACK_FRAME_DOWN[:cut_at], FALLBACK_FRAME_DOWN[cut_at:]),
    )
    core = with_router_debug(make_core, host)
    frames = await collect_bytes(await open_stream(core))
    assert event_names(frames) == [b"message_start", b"error"]
    message = frame_error_message(frames[1])
    assert message.startswith(f"{PRIMARY_RATE_LIMITED}{OUTCOME}")
    assert "fallback down" in message.removeprefix(f"{PRIMARY_RATE_LIMITED}{OUTCOME}")


async def test_a_fallback_streams_crlf_error_frame_keeps_its_line_endings(
    make_core: MakeCore, host: ScriptedHost
) -> None:
    host.answer("openai/a", rate_limit())
    host.answer("openai/b", anthropic_stream(MESSAGE_START, FALLBACK_FRAME_DOWN.replace(b"\n", b"\r\n")))
    core = with_router_debug(make_core, host)
    frames = await collect_bytes(await open_stream(core))
    assert frames[1].count(b"\r\n") == FALLBACK_FRAME_DOWN.count(b"\n")
    assert OUTCOME.replace("\n", "\\n") in frames[1].decode()


async def test_a_fallback_stream_ending_inside_a_frame_still_forwards_every_byte(
    make_core: MakeCore, host: ScriptedHost
) -> None:
    delta = text_delta("B")
    host.answer("openai/a", rate_limit())
    host.answer("openai/b", anthropic_stream(MESSAGE_START, delta[:30]))
    core = with_router_debug(make_core, host)
    frames = await collect_bytes(await open_stream(core))
    assert b"".join(frames) == MESSAGE_START + delta[:30]


async def test_a_fallback_stream_raising_inside_a_frame_forwards_the_partial_frame_then_raises(
    make_core: MakeCore, host: ScriptedHost
) -> None:
    delta = text_delta("B")
    host.answer("openai/a", rate_limit())
    host.answer("openai/b", anthropic_stream(MESSAGE_START, delta[:30], error=server_error()))
    core = with_router_debug(make_core, host)
    seen: list[object] = []
    with pytest.raises(litellm.InternalServerError) as raised:
        await drain_into(await open_stream(core), seen)
    assert seen == [MESSAGE_START, delta[:30]]
    assert raised.value.message == "litellm.InternalServerError: boom"


async def test_a_fallback_streams_combined_error_frame_redacts_internal_details_of_the_primary(
    make_core: MakeCore, host: ScriptedHost
) -> None:
    host.answer("openai/a", rate_limit(message="failed at /etc/service/keys on db.internal"))
    host.answer("openai/b", anthropic_stream(MESSAGE_START, FALLBACK_FRAME_DOWN))
    core = with_router_debug(make_core, host)
    frames = await collect_bytes(await open_stream(core))
    message = frame_error_message(frames[1])
    assert "/etc/service/keys" not in message
    assert "db.internal" not in message
    assert OUTCOME in message


async def test_a_fallback_groups_stream_retry_failing_before_content_carries_the_primarys_error(
    make_core: MakeCore, host: ScriptedHost
) -> None:
    host.answer("openai/a", rate_limit())
    host.answer("openai/b", anthropic_stream(MESSAGE_START, error=server_error()))
    host.set_dynamic(expose_router_debug_in_errors=True)
    core = make_core(model_list=GROUPS_AB, fallbacks=[{"a": ["b"]}], num_retries=1)
    with pytest.raises(litellm.InternalServerError) as raised:
        await collect_bytes(await open_stream(core))
    assert host.deployments_called().count("b") == 2
    assert raised.value.message.startswith(f"{PRIMARY_RATE_LIMITED}{OUTCOME}")
    assert "boom" in raised.value.message.removeprefix(f"{PRIMARY_RATE_LIMITED}{OUTCOME}")


async def test_a_fallback_stream_raising_inside_its_message_start_carries_the_primarys_error(
    make_core: MakeCore, host: ScriptedHost
) -> None:
    host.answer("openai/a", rate_limit())
    host.answer("openai/b", anthropic_stream(MESSAGE_START[:30], error=server_error()))
    core = with_router_debug(make_core, host)
    seen: list[object] = []
    with pytest.raises(litellm.InternalServerError) as raised:
        await drain_into(await open_stream(core), seen)
    assert seen == [MESSAGE_START[:30]]
    assert raised.value.message == f"{PRIMARY_RATE_LIMITED}{OUTCOME}litellm.InternalServerError: boom"


async def test_a_traceback_in_the_primarys_error_keeps_the_fallback_outcome(
    make_core: MakeCore, host: ScriptedHost
) -> None:
    host.answer("openai/a", rate_limit(message="slow down\nTraceback (most recent call last):\n  File secret.py"))
    host.answer("openai/b", anthropic_stream(MESSAGE_START, error=server_error()))
    core = with_router_debug(make_core, host)
    with pytest.raises(litellm.InternalServerError) as raised:
        await collect_bytes(await open_stream(core))
    assert raised.value.message == f"{PRIMARY_RATE_LIMITED}{OUTCOME}litellm.InternalServerError: boom"


async def test_a_fallback_groups_retried_stream_with_a_split_error_frame_carries_the_primarys_error(
    make_core: MakeCore, host: ScriptedHost
) -> None:
    host.answer("openai/a", rate_limit())
    host.answer("openai/b", anthropic_stream(MESSAGE_START, FALLBACK_FRAME_DOWN[:25], FALLBACK_FRAME_DOWN[25:]))
    host.set_dynamic(expose_router_debug_in_errors=True)
    core = make_core(model_list=GROUPS_AB, fallbacks=[{"a": ["b"]}], num_retries=1)
    frames = await collect_bytes(await open_stream(core))
    assert host.deployments_called().count("b") == 2
    assert event_names(frames) == [b"message_start", b"error"]
    assert frame_error_message(frames[1]).startswith(f"{PRIMARY_RATE_LIMITED}{OUTCOME}")
