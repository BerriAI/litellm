"""
Characterization of chat-completion streaming through a router core: the first chunk read inside the
attempt, mid-stream errors and their fallback, mid-stream continuation, the sync twin, and the stream
timeout sent to the host.

Each scripted stream is a ``CustomStreamWrapper`` built by ``streaming_helpers.chat_stream``; a stream
that raises before its first chunk fails inside the attempt (retries and fallbacks run as for any error),
while one that raises later fails while the caller iterates.
"""

import asyncio
import threading
from collections.abc import AsyncIterator, Callable, Mapping, Sequence
from itertools import chain
from typing import Final, NoReturn
from unittest.mock import patch

import httpx2 as httpx
import pytest
from fastapi import HTTPException
from openai.types.chat import ChatCompletionChunk

import litellm
from litellm.exceptions import MidStreamFallbackError
from litellm.integrations.custom_logger import CustomLogger
from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLogging
from litellm.litellm_core_utils.streaming_handler import CustomStreamWrapper
from litellm.llms.custom_httpx.http_handler import MaskedHTTPStatusError
from litellm.llms.vertex_ai.common_utils import VertexAIError
from litellm.router_core import RouterCore
from litellm.types.utils import ModelResponseStream, Usage
from tests.unit.test_router.core.scripted_host import (
    ScriptedHost,
    bad_request,
    content_policy,
    context_window,
    deployment,
    rate_limit,
    server_error,
)
from tests.unit.test_router.core.streaming_helpers import (
    MESSAGES,
    chat_stream,
    collect_texts,
    collect_texts_sync,
    drain_into,
    finish_chunk,
    request_logging,
    role_chunk,
    text_chunk,
)

MakeCore = Callable[..., RouterCore]
PREFILL_MODEL: Final = "anthropic/claude-sonnet-4-5"
"""A model whose deployments accept an assistant prefill, so a continuation may land on them."""
GROUPS_AB: Final = [deployment("a", "a"), deployment("b", "b")]
T1_PUBLIC: Final = {"team_id": "T1", "team_public_model_name": "tp"}
T2_PUBLIC: Final = {"team_id": "T2", "team_public_model_name": "tp"}
INTERLEAVED_TEAM_TIERS: Final = [
    deployment("t1-first", "t1-first", order=1, model_info=T1_PUBLIC),
    deployment("t2-first", "t2-first", order=2, model_info=T2_PUBLIC),
    deployment("t1-second", "t1-second", order=3, model_info=T1_PUBLIC),
]


def build(make_core: MakeCore, **arguments: object) -> RouterCore:  # kwargs-ok: the router's constructor arguments
    return make_core(**{"model_list": GROUPS_AB, "fallbacks": [{"a": ["b"]}], "num_retries": 0, **arguments})


async def open_stream(core: RouterCore, **request: object) -> object:  # kwargs-ok: request kwargs
    return await core.acompletion(model="a", messages=MESSAGES, stream=True, **request)  # pyright: ignore[reportAttributeAccessIssue]  # endpoint method


def headers(response: object) -> Mapping[str, object]:
    return getattr(response, "_hidden_params")["additional_headers"]


def model_id(response: object) -> object:
    return getattr(response, "_hidden_params").get("model_id")


# --- the first chunk is read inside the attempt -----------------------------------------------


async def test_a_stream_that_fails_on_its_first_chunk_is_retried_inside_the_attempt(
    make_core: MakeCore, host: ScriptedHost
) -> None:
    host.answer("openai/a", chat_stream("x", error=rate_limit(), fail_after=0), chat_stream("ok"))
    core = make_core(model_list=[deployment("a", "a")], num_retries=2)
    stream = await open_stream(core)
    assert await collect_texts(stream) == "ok"
    assert host.deployments_called() == ["a", "a"]
    assert len(host.sleeps) == 1
    assert headers(stream)["x-litellm-attempted-retries"] == 1


async def test_a_stream_that_fails_on_its_first_chunk_falls_back_after_its_retries(
    make_core: MakeCore, host: ScriptedHost
) -> None:
    host.answer("openai/a", chat_stream("x", error=rate_limit(), fail_after=0))
    host.answer("openai/b", chat_stream("B"))
    core = build(make_core, num_retries=2)
    stream = await open_stream(core)
    assert await collect_texts(stream) == "B"
    assert host.deployments_called() == ["a", "a", "a", "b"]
    assert len(host.sleeps) == 3
    assert model_id(stream) == "b"
    assert headers(stream)["x-litellm-attempted-fallbacks"] == 1


async def test_a_first_chunk_failure_with_nowhere_to_go_raises_the_provider_error_from_the_call(
    make_core: MakeCore, host: ScriptedHost
) -> None:
    host.answer("openai/a", chat_stream("x", error=rate_limit(message="first chunk"), fail_after=0))
    core = make_core(model_list=[deployment("a", "a")], num_retries=0)
    with pytest.raises(litellm.RateLimitError, match="first chunk"):
        await open_stream(core)


async def test_a_first_chunk_bad_request_is_raised_from_the_call_without_retry(
    make_core: MakeCore, host: ScriptedHost
) -> None:
    host.answer("openai/a", chat_stream("x", error=bad_request(message="nope"), fail_after=0))
    core = make_core(model_list=GROUPS_AB, num_retries=2)
    with pytest.raises(litellm.BadRequestError, match="nope"):
        await open_stream(core)
    assert host.deployments_called() == ["a"]


GEMINI_REJECTION: Final = b'{"error": {"code": 400, "message": "gemini said no", "status": "INVALID_ARGUMENT"}}'
GEMINI_CONTEXT_WINDOW_REJECTION: Final = (
    b'{"error": {"code": 400, "message": "The input token count (1200000) exceeds the maximum number of tokens'
    b' allowed (1048576).", "status": "INVALID_ARGUMENT"}}'
)


def _gemini_stream_that_fails_to_open(sync: bool, body: bytes = GEMINI_REJECTION) -> Callable[..., CustomStreamWrapper]:
    request: Final = httpx.Request("POST", "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash")
    sync_error: Final = MaskedHTTPStatusError(
        httpx.HTTPStatusError("gemini said no", request=request, response=httpx.Response(400, request=request)),
        message=body.decode(),
        text=body.decode(),
    )

    def make_sync_call(client: object) -> NoReturn:
        raise sync_error

    async def make_call(client: object) -> NoReturn:
        raise VertexAIError(status_code=400, message=body.decode(), headers=None)

    def answer(**_request: object) -> CustomStreamWrapper:  # kwargs-ok: the host passes the request kwargs
        return CustomStreamWrapper(
            completion_stream=None,
            model="gemini-2.5-flash",
            custom_llm_provider="gemini",
            logging_obj=request_logging(),
            make_call=make_sync_call if sync else make_call,
        )

    return answer


async def test_a_gemini_stream_that_fails_to_open_raises_the_mapped_bad_request(
    make_core: MakeCore, host: ScriptedHost
) -> None:
    host.answer("openai/a", _gemini_stream_that_fails_to_open(sync=False))
    core: Final = make_core(model_list=[deployment("a", "a")], num_retries=0)
    with pytest.raises(litellm.BadRequestError, match="gemini said no"):
        await open_stream(core)


def test_a_sync_gemini_stream_that_fails_to_open_raises_the_mapped_bad_request(
    make_core: MakeCore, host: ScriptedHost
) -> None:
    host.answer("openai/a", _gemini_stream_that_fails_to_open(sync=True))
    core: Final = make_core(model_list=[deployment("a", "a")], num_retries=0)
    with pytest.raises(litellm.BadRequestError, match="gemini said no"):
        core.completion(model="a", messages=MESSAGES, stream=True)  # pyright: ignore[reportAttributeAccessIssue]  # endpoint method


async def test_a_gemini_stream_that_fails_to_open_on_its_context_window_uses_the_context_window_chain(
    make_core: MakeCore, host: ScriptedHost
) -> None:
    host.answer("openai/a", _gemini_stream_that_fails_to_open(sync=False, body=GEMINI_CONTEXT_WINDOW_REJECTION))
    host.answer("openai/b", chat_stream("B"))
    core: Final = build(make_core, fallbacks=None, context_window_fallbacks=[{"a": ["b"]}])
    assert await collect_texts(await open_stream(core)) == "B"
    assert host.deployments_called() == ["a", "b"]


async def test_the_first_chunk_already_read_is_still_delivered_to_the_caller(
    make_core: MakeCore, host: ScriptedHost
) -> None:
    host.answer("openai/a", chat_stream("first", "second", "third"))
    core = make_core(model_list=[deployment("a", "a")])
    stream = await open_stream(core)
    assert await collect_texts(stream) == "firstsecondthird"


async def test_a_stream_that_ends_without_any_chunk_or_finish_reason_ends_quietly_without_text(
    make_core: MakeCore, host: ScriptedHost
) -> None:
    host.answer("openai/a", chat_stream(finish=False))
    host.answer("openai/b", chat_stream("B"))
    core = build(make_core)
    stream = await open_stream(core)
    assert await collect_texts(stream) == ""
    assert host.deployments_called() == ["a"]


async def test_a_stream_that_ends_after_content_without_a_finish_reason_raises_while_iterating(
    make_core: MakeCore, host: ScriptedHost
) -> None:
    host.answer("openai/a", chat_stream("partial", finish=False))
    core = build(make_core)
    stream = await open_stream(core)
    with pytest.raises(litellm.APIConnectionError, match="Stream ended before a finish_reason was received"):
        await collect_texts(stream)
    assert host.deployments_called() == ["a"]


# --- mid-stream errors -------------------------------------------------------------------------


async def test_a_mid_stream_error_after_content_raises_the_provider_error_not_mid_stream_fallback_error(
    make_core: MakeCore, host: ScriptedHost
) -> None:
    host.answer("openai/a", chat_stream("he", "llo", error=rate_limit(message="cut after content")))
    host.answer("openai/b", chat_stream("B"))
    core = build(make_core)
    stream = await open_stream(core)
    with pytest.raises(litellm.RateLimitError, match="cut after content") as raised:
        await collect_texts(stream)
    assert not isinstance(raised.value, MidStreamFallbackError)
    assert host.deployments_called() == ["a"]


async def test_a_mid_stream_error_after_content_delivers_the_text_before_it(
    make_core: MakeCore, host: ScriptedHost
) -> None:
    host.answer("openai/a", chat_stream("he", "llo", error=rate_limit()))
    core = build(make_core)
    stream = await open_stream(core)
    received: list[object] = []
    with pytest.raises(litellm.RateLimitError):
        await drain_into(stream, received)
    assert "".join(getattr(chunk, "choices")[0].delta.content or "" for chunk in received) == "hello"


async def test_a_mid_stream_error_before_content_falls_back_to_the_next_group(
    make_core: MakeCore, host: ScriptedHost
) -> None:
    host.answer("openai/a", chat_stream(error=rate_limit(), leading_role_chunk=True))
    host.answer("openai/b", chat_stream("B"))
    core = build(make_core)
    stream = await open_stream(core)
    assert await collect_texts(stream) == "B"
    assert host.deployments_called() == ["a", "b"]


def packed_chat_stream(
    *chunks: Sequence[Mapping[str, object]], error: BaseException | None = None
) -> Callable[..., CustomStreamWrapper]:
    async def upstream() -> AsyncIterator[ChatCompletionChunk]:
        for choices in chunks:
            yield ChatCompletionChunk.model_validate(
                {"id": "chatcmpl-packed", "object": "chat.completion.chunk", "created": 1, "model": "d1"}
                | {"choices": choices}
            )
        if error is not None:
            raise error

    def answer(**_request: object) -> CustomStreamWrapper:  # kwargs-ok: the host passes the request kwargs
        return CustomStreamWrapper(
            completion_stream=upstream(), model="d1", custom_llm_provider="openai", logging_obj=request_logging("d1")
        )

    return answer


def two_choice_answer() -> Callable[..., CustomStreamWrapper]:
    return packed_chat_stream(
        *([{"index": index, "delta": {"role": "assistant", "content": "B"}}] for index in (0, 1)),
        *([{"index": index, "delta": {}, "finish_reason": "stop"}] for index in (0, 1)),
    )


async def test_a_mid_stream_fallback_after_a_packed_token_id_chunk_gives_each_choice_its_role_once(
    make_core: MakeCore, host: ScriptedHost
) -> None:
    host.answer(
        "openai/a",
        packed_chat_stream(
            [
                {"index": 0, "delta": {}, "finish_reason": None, "token_ids": [1]},
                {"index": 1, "delta": {}, "finish_reason": None, "token_ids": [2]},
            ],
            error=rate_limit(),
        ),
    )
    host.answer("openai/b", two_choice_answer())
    stream: Final = await open_stream(build(make_core), n=2)

    served: Final = [chunk async for chunk in stream]  # pyright: ignore[reportGeneralTypeIssues]  # an async stream
    choices: Final = tuple(chain.from_iterable(chunk.choices for chunk in served))
    assert sorted(choice.index for choice in choices if choice.delta.role == "assistant") == [0, 1], served
    assert host.deployments_called() == ["a", "b"]


async def test_a_mid_stream_error_after_a_packed_choice_finishes_raises_instead_of_sending_that_finish_again(
    make_core: MakeCore, host: ScriptedHost
) -> None:
    host.answer(
        "openai/a",
        packed_chat_stream(
            [{"index": 0, "delta": {}, "token_ids": [1]}, {"index": 1, "delta": {}, "finish_reason": "length"}],
            error=rate_limit(message="cut after a finish"),
        ),
    )
    host.answer("openai/b", two_choice_answer())
    stream: Final = await open_stream(build(make_core), n=2)

    received: Final[list[object]] = []
    with pytest.raises(litellm.RateLimitError, match="cut after a finish"):
        await drain_into(stream, received)
    choices: Final = tuple(chain.from_iterable(getattr(chunk, "choices") for chunk in received))
    assert [choice.finish_reason for choice in choices if choice.index == 1 and choice.finish_reason] == ["length"]
    assert host.deployments_called() == ["a"]


async def test_a_mid_stream_error_before_content_does_not_retry_the_same_group(
    make_core: MakeCore, host: ScriptedHost
) -> None:
    host.answer("openai/a", chat_stream(error=rate_limit(), leading_role_chunk=True))
    host.answer("openai/b", chat_stream("B"))
    core = build(make_core, num_retries=2)
    stream = await open_stream(core)
    assert await collect_texts(stream) == "B"
    assert host.deployments_called() == ["a", "b"]
    assert host.sleeps == []


async def test_a_mid_stream_fallback_sends_the_original_messages_to_the_fallback(
    make_core: MakeCore, host: ScriptedHost
) -> None:
    host.answer("openai/a", chat_stream(error=rate_limit(), leading_role_chunk=True))
    host.answer("openai/b", chat_stream("B"))
    core = build(make_core)
    stream = await open_stream(core)
    await collect_texts(stream)
    fallback_call = host.calls_to("acompletion")[1]
    assert fallback_call.kwargs["messages"] == MESSAGES
    assert fallback_call.model_group == "b"
    assert fallback_call.kwargs["stream"] is True


async def test_a_mid_stream_error_before_content_without_fallbacks_raises_the_provider_error(
    make_core: MakeCore, host: ScriptedHost
) -> None:
    host.answer("openai/a", chat_stream(error=rate_limit(message="no fallback"), leading_role_chunk=True))
    core = make_core(model_list=GROUPS_AB, num_retries=0)
    stream = await open_stream(core)
    with pytest.raises(litellm.RateLimitError, match="no fallback") as raised:
        await collect_texts(stream)
    assert not isinstance(raised.value, MidStreamFallbackError)
    assert host.deployments_called() == ["a"]


async def test_disable_fallbacks_on_the_request_raises_a_mid_stream_error_before_content(
    make_core: MakeCore, host: ScriptedHost
) -> None:
    host.answer("openai/a", chat_stream(error=rate_limit(message="disabled"), leading_role_chunk=True))
    host.answer("openai/b", chat_stream("B"))
    core = build(make_core)
    stream = await open_stream(core, disable_fallbacks=True)
    with pytest.raises(litellm.RateLimitError, match="disabled"):
        await collect_texts(stream)
    assert host.deployments_called() == ["a"]


async def test_a_per_request_fallback_list_is_used_for_a_mid_stream_fallback(
    make_core: MakeCore, host: ScriptedHost
) -> None:
    host.answer("openai/a", chat_stream(error=rate_limit(), leading_role_chunk=True))
    host.answer("openai/c", chat_stream("C"))
    core = build(make_core, model_list=[*GROUPS_AB, deployment("c", "c")])
    stream = await open_stream(core, fallbacks=["c"])
    assert await collect_texts(stream) == "C"
    assert host.deployments_called() == ["a", "c"]


async def test_a_mid_stream_fallback_walks_the_chain_until_a_group_answers(
    make_core: MakeCore, host: ScriptedHost
) -> None:
    host.answer("openai/a", chat_stream(error=rate_limit(), leading_role_chunk=True))
    host.answer("openai/b", server_error())
    host.answer("openai/c", chat_stream("C"))
    core = build(make_core, model_list=[*GROUPS_AB, deployment("c", "c")], fallbacks=[{"a": ["b", "c"]}])
    stream = await open_stream(core)
    assert await collect_texts(stream) == "C"
    assert host.deployments_called() == ["a", "b", "c"]


async def test_when_the_mid_stream_fallback_also_fails_the_primary_provider_error_is_raised(
    make_core: MakeCore, host: ScriptedHost
) -> None:
    host.answer("openai/a", chat_stream(error=rate_limit(message="primary"), leading_role_chunk=True))
    host.answer("openai/b", server_error())
    core = build(make_core)
    stream = await open_stream(core)
    with pytest.raises(litellm.RateLimitError, match="primary"):
        await collect_texts(stream)
    assert host.deployments_called() == ["a", "b"]


async def test_a_mid_stream_server_error_before_content_falls_through_order_tiers(
    make_core: MakeCore, host: ScriptedHost
) -> None:
    host.answer("openai/a1", chat_stream(error=server_error(), leading_role_chunk=True))
    host.answer("openai/a2", chat_stream("A2"))
    core = make_core(model_list=[deployment("a", "a1", order=1), deployment("a", "a2", order=2)], num_retries=0)
    stream = await open_stream(core)
    assert await collect_texts(stream) == "A2"
    assert host.deployments_called() == ["a1", "a2"]
    assert model_id(stream) == "a2"
    assert headers(stream)["x-litellm-model-group"] == "a"


async def test_a_precontent_error_and_failed_order_fallback_open_report_each_provider_error_once(
    make_core: MakeCore, host: ScriptedHost
) -> None:
    host.set_dynamic(expose_router_debug_in_errors=True)
    host.answer("openai/a1", chat_stream(error=rate_limit(message="first failure"), leading_role_chunk=True))
    host.answer("openai/a2", rate_limit(message="terminal failure"))
    core = make_core(model_list=[deployment("a", "a1", order=1), deployment("a", "a2", order=2)], num_retries=0)

    with pytest.raises(litellm.RateLimitError) as raised:
        await collect_texts(await open_stream(core))

    assert raised.value.status_code == 429
    assert raised.value.message == (
        "litellm.RateLimitError: first failure\n\n"
        "LiteLLM: model group 'a' failed with the error above. Deployment at order 2 in model group 'a' also failed: "
        "litellm.RateLimitError: terminal failure"
    )
    assert host.deployments_called() == ["a1", "a2"]


async def open_team_stream(core: RouterCore, bucket: str) -> object:
    return await core.acompletion(  # pyright: ignore[reportAttributeAccessIssue]  # endpoint method
        model="tp", messages=MESSAGES, stream=True, **{bucket: {"user_api_key_team_id": "T1"}}
    )


@pytest.mark.parametrize("bucket", ["metadata", "litellm_metadata"])
async def test_a_mid_stream_error_before_content_falls_through_the_callers_team_order_tiers(
    make_core: MakeCore, host: ScriptedHost, bucket: str
) -> None:
    host.answer("openai/t1-first", chat_stream(error=server_error(), leading_role_chunk=True))
    host.answer("openai/t2-first", chat_stream("T2"))
    host.answer("openai/t1-second", chat_stream("T1"))
    core: Final = make_core(model_list=INTERLEAVED_TEAM_TIERS, num_retries=0)
    stream: Final = await open_team_stream(core, bucket)
    assert await collect_texts(stream) == "T1"
    assert host.deployments_called() == ["t1-first", "t1-second"]


@pytest.mark.parametrize("bucket", ["metadata", "litellm_metadata"])
async def test_a_mid_stream_error_after_content_on_a_team_tier_is_raised_without_fallback(
    make_core: MakeCore, host: ScriptedHost, bucket: str
) -> None:
    host.answer("openai/t1-first", chat_stream("partial", error=rate_limit(message="cut after content")))
    host.answer("openai/t1-second", chat_stream("T1"))
    core: Final = make_core(model_list=INTERLEAVED_TEAM_TIERS, num_retries=0)
    stream: Final = await open_team_stream(core, bucket)
    with pytest.raises(litellm.RateLimitError, match="cut after content"):
        await collect_texts(stream)
    assert host.deployments_called() == ["t1-first"]


async def test_a_mid_stream_bad_request_before_content_is_raised_without_fallback(
    make_core: MakeCore, host: ScriptedHost
) -> None:
    host.answer("openai/a", chat_stream(error=bad_request(message="client error"), leading_role_chunk=True))
    host.answer("openai/b", chat_stream("B"))
    core = build(make_core)
    stream = await open_stream(core)
    with pytest.raises(litellm.BadRequestError, match="client error"):
        await collect_texts(stream)
    assert host.deployments_called() == ["a"]


async def test_a_mid_stream_content_policy_error_before_content_is_raised_without_fallback(
    make_core: MakeCore, host: ScriptedHost
) -> None:
    host.answer("openai/a", chat_stream(error=content_policy(), leading_role_chunk=True))
    host.answer("openai/b", chat_stream("B"))
    core = build(make_core, fallbacks=None, content_policy_fallbacks=[{"a": ["b"]}])
    stream = await open_stream(core)
    with pytest.raises(litellm.ContentPolicyViolationError):
        await collect_texts(stream)
    assert host.deployments_called() == ["a"]


async def test_a_mid_stream_context_window_error_before_content_uses_the_context_window_chain(
    make_core: MakeCore, host: ScriptedHost
) -> None:
    host.answer("openai/a", chat_stream(error=context_window(), leading_role_chunk=True))
    host.answer("openai/b", chat_stream("B"))
    core = build(make_core, fallbacks=None, context_window_fallbacks=[{"a": ["b"]}])
    stream = await open_stream(core)
    assert await collect_texts(stream) == "B"
    assert host.deployments_called() == ["a", "b"]


async def test_a_mid_stream_context_window_error_after_content_is_raised(
    make_core: MakeCore, host: ScriptedHost
) -> None:
    host.answer("openai/a", chat_stream("x", error=context_window()))
    host.answer("openai/b", chat_stream("B"))
    core = build(make_core, context_window_fallbacks=[{"a": ["b"]}])
    stream = await open_stream(core)
    with pytest.raises(litellm.ContextWindowExceededError):
        await collect_texts(stream)
    assert host.deployments_called() == ["a"]


# --- a stream the provider's content filter ends ------------------------------------------------


def content_filtered_stream(*texts: str, sync: bool = False) -> Callable[..., CustomStreamWrapper]:
    return chat_stream(*texts, leading_role_chunk=True, finish_reason="content_filter", sync=sync)


async def finish_reasons(stream: object) -> tuple[str | None, ...]:
    return tuple([chunk.choices[0].finish_reason async for chunk in stream if chunk.choices])  # pyright: ignore[reportAttributeAccessIssue, reportGeneralTypeIssues]  # a chat stream


@pytest.mark.parametrize(
    ("arguments", "expected"),
    [
        ({"fallbacks": None, "content_policy_fallbacks": [{"a": ["b"]}]}, ["a", "b"]),
        ({"fallbacks": None, "default_fallbacks": ["b"]}, ["a", "b"]),
        ({"fallbacks": [{"a": ["b"]}]}, ["a"]),
        ({"content_policy_fallbacks": [{"other": ["b"]}]}, ["a"]),
    ],
    ids=["content-policy-chain", "default-fallbacks", "general-chain-only", "unmatched-content-policy-chain"],
)
async def test_a_stream_filtered_before_content_falls_back_when_a_content_policy_fallback_resolves(
    make_core: MakeCore, host: ScriptedHost, arguments: Mapping[str, object], expected: Sequence[str]
) -> None:
    host.answer("openai/a", content_filtered_stream())
    host.answer("openai/b", chat_stream("B"))
    stream: Final = await open_stream(build(make_core, **arguments))

    reasons: Final = await finish_reasons(stream)

    assert host.deployments_called() == expected
    assert reasons[-1] == ("content_filter" if expected == ["a"] else "stop")
    assert ("content_filter" in reasons) is (expected == ["a"])


async def test_a_stream_filtered_before_content_reports_the_deployment_that_answered_instead(
    make_core: MakeCore, host: ScriptedHost
) -> None:
    host.answer("openai/a", content_filtered_stream())
    host.answer("openai/b", chat_stream("B"))
    stream: Final = await open_stream(build(make_core, fallbacks=None, content_policy_fallbacks=[{"a": ["b"]}]))

    assert await collect_texts(stream) == "B"
    assert model_id(stream) == "b"
    assert headers(stream)["x-litellm-attempted-fallbacks"] == 1


def answering_on_the_shared_logging_object(
    opened: list[CustomStreamWrapper], sync: bool = False
) -> Callable[..., CustomStreamWrapper]:
    """A fallback that answers "B" on the logging object of the attempt it answers for, as a proxy request's
    attempts share one."""

    async def achunks() -> AsyncIterator[object]:
        yield text_chunk("B")
        yield finish_chunk()

    def answer(**_request: object) -> CustomStreamWrapper:  # kwargs-ok: the host passes the request kwargs
        return CustomStreamWrapper(
            completion_stream=iter([text_chunk("B"), finish_chunk()]) if sync else achunks(),
            model="b",
            custom_llm_provider="openai",
            logging_obj=opened[0].logging_obj,
        )

    return answer


def owed_tokens(blocked: CustomStreamWrapper) -> list[int]:
    blocked.logging_obj.carry_failed_attempt_usage(content_policy_fallback=True)
    return [usage.total_tokens for usage, _cost in blocked.logging_obj.failed_attempts_owed_on_success]


async def test_a_stream_filtered_before_content_is_billed_on_the_fallback_that_answers(
    make_core: MakeCore, host: ScriptedHost
) -> None:
    opened: Final[list[CustomStreamWrapper]] = []
    blocked_usage: Final = {"prompt_tokens": 4, "completion_tokens": 0, "total_tokens": 4}
    host.answer(
        "openai/a",
        recorded(chat_stream(leading_role_chunk=True, finish_reason="content_filter", usage=blocked_usage), opened),
    )
    host.answer("openai/b", answering_on_the_shared_logging_object(opened))
    stream: Final = await open_stream(build(make_core, fallbacks=None, content_policy_fallbacks=[{"a": ["b"]}]))

    assert await collect_texts(stream) == "B"
    assert owed_tokens(opened[0]) == [4]


def filtered_then_usage(sync: bool = False) -> Callable[..., CustomStreamWrapper]:
    """A stream blocked before any output, whose provider sends its usage (9 tokens) after the finish."""

    def blocked_chunks() -> list[object]:
        usage_chunk: Final = finish_chunk(
            "content_filter", usage={"prompt_tokens": 9, "completion_tokens": 0, "total_tokens": 9}
        )
        usage_chunk.choices = []
        return [role_chunk(), finish_chunk("content_filter"), usage_chunk]

    async def achunks() -> AsyncIterator[object]:
        for chunk in blocked_chunks():
            yield chunk

    def answer(**_request: object) -> CustomStreamWrapper:  # kwargs-ok: the host passes the request kwargs
        return CustomStreamWrapper(
            completion_stream=iter(blocked_chunks()) if sync else achunks(),
            model="a",
            custom_llm_provider="openai",
            logging_obj=request_logging("a"),
            stream_options={"include_usage": True},
        )

    return answer


class SuccessLogs(CustomLogger):
    """The model, total tokens, and first choice's finish reason of each response litellm logs as a success."""

    def __init__(self) -> None:
        super().__init__()
        self._rows: Final[list[tuple[object, int, object]]] = []
        self._logged: Final = threading.Condition()

    def _record(self, kwargs: Mapping[str, object], response_obj: object) -> None:
        with self._logged:
            self._rows.append(
                (kwargs.get("model"), response_obj.usage.total_tokens, response_obj.choices[0].finish_reason)  # pyright: ignore[reportAttributeAccessIssue]  # a ModelResponse
            )
            self._logged.notify_all()

    def log_success_event(
        self, kwargs: Mapping[str, object], response_obj: object, start_time: object, end_time: object
    ) -> None:
        self._record(kwargs, response_obj)

    async def async_log_success_event(
        self, kwargs: Mapping[str, object], response_obj: object, start_time: object, end_time: object
    ) -> None:
        self._record(kwargs, response_obj)

    def rows(self, expected: int) -> list[tuple[object, int, object]]:
        """The rows logged, in model order, once ``expected`` of them arrived from the logging threads."""
        with self._logged:
            self._logged.wait_for(lambda: len(self._rows) >= expected, timeout=10)
            return sorted(self._rows, key=str)

    async def arows(self, expected: int) -> list[tuple[object, int, object]]:
        """``rows`` for logs that run as tasks on the test's own event loop."""
        for _ in range(1000):
            if len(self._rows) >= expected:
                break
            await asyncio.sleep(0)
        return sorted(self._rows, key=str)


def failing_on_the_shared_logging_object(opened: list[CustomStreamWrapper]) -> Callable[..., NoReturn]:
    """A fallback that fails after taking over the logging object of the attempt it answers for, as a proxy
    request's attempts share one."""

    def answer(**_request: object) -> NoReturn:  # kwargs-ok: the host passes the request kwargs
        opened[0].logging_obj.carry_failed_attempt_usage(content_policy_fallback=True)
        opened[0].logging_obj.model_call_details["model"] = "b"
        raise server_error()

    return answer


@pytest.fixture
def success_logs(monkeypatch: pytest.MonkeyPatch) -> SuccessLogs:
    logs: Final = SuccessLogs()
    monkeypatch.setattr(litellm, "success_callback", [logs])
    monkeypatch.setattr(litellm, "_async_success_callback", [logs])
    return logs


async def test_a_stream_filtered_before_content_is_billed_the_usage_sent_after_its_finish(
    make_core: MakeCore, host: ScriptedHost
) -> None:
    opened: Final[list[CustomStreamWrapper]] = []

    host.answer("openai/a", recorded(filtered_then_usage(), opened))
    host.answer("openai/b", answering_on_the_shared_logging_object(opened))
    stream: Final = await open_stream(build(make_core, fallbacks=None, content_policy_fallbacks=[{"a": ["b"]}]))

    assert await collect_texts(stream) == "B"
    assert owed_tokens(opened[0]) == [9]


async def test_a_stream_filtered_before_content_logs_itself_when_its_fallback_logs_on_another_object(
    make_core: MakeCore, host: ScriptedHost, success_logs: SuccessLogs
) -> None:
    opened: Final[list[CustomStreamWrapper]] = []
    host.answer("openai/a", recorded(filtered_then_usage(), opened))
    host.answer("openai/b", chat_stream("B", logged=True))
    stream: Final = await open_stream(build(make_core, fallbacks=None, content_policy_fallbacks=[{"a": ["b"]}]))

    assert await collect_texts(stream) == "B"
    await opened[0].logging_obj.stream_success_logged()
    assert await success_logs.arows(expected=1) == [("a", 9, "content_filter")]


def test_sync_stream_filtered_before_content_logs_itself_when_its_fallback_logs_on_another_object(
    make_core: MakeCore, host: ScriptedHost, success_logs: SuccessLogs
) -> None:
    host.answer("openai/a", filtered_then_usage(sync=True))
    host.answer("openai/b", chat_stream("B", sync=True, logged=True))
    core: Final = build(make_core, fallbacks=None, content_policy_fallbacks=[{"a": ["b"]}])
    stream: Final = core.completion(model="a", messages=MESSAGES, stream=True)  # pyright: ignore[reportAttributeAccessIssue]  # endpoint method

    assert "".join(chunk.choices[0].delta.content or "" for chunk in stream if chunk.choices) == "B"
    assert success_logs.rows(expected=1) == [("a", 9, "content_filter")]


async def test_a_stream_filtered_before_content_logs_itself_when_the_caller_closes_its_fallback_early(
    make_core: MakeCore, host: ScriptedHost, success_logs: SuccessLogs
) -> None:
    opened: Final[list[CustomStreamWrapper]] = []
    host.answer("openai/a", recorded(filtered_then_usage(), opened))
    host.answer("openai/b", chat_stream("B", "C", logged=True))
    stream: Final = await open_stream(build(make_core, fallbacks=None, content_policy_fallbacks=[{"a": ["b"]}]))

    await anext(aiter(stream))
    await stream.aclose()
    await opened[0].logging_obj.stream_success_logged()
    assert await success_logs.arows(expected=1) == [("a", 9, "content_filter")]


def test_sync_stream_filtered_before_content_logs_itself_when_the_caller_closes_its_fallback_early(
    make_core: MakeCore, host: ScriptedHost, success_logs: SuccessLogs
) -> None:
    host.answer("openai/a", filtered_then_usage(sync=True))
    host.answer("openai/b", chat_stream("B", "C", sync=True, logged=True))
    core: Final = build(make_core, fallbacks=None, content_policy_fallbacks=[{"a": ["b"]}])
    stream: Final = core.completion(model="a", messages=MESSAGES, stream=True)  # pyright: ignore[reportAttributeAccessIssue]  # endpoint method

    next(iter(stream))
    stream.close()
    assert success_logs.rows(expected=1) == [("a", 9, "content_filter")]


async def test_a_stream_filtered_before_content_keeps_and_logs_its_usage_when_the_fallback_fails(
    make_core: MakeCore, host: ScriptedHost, success_logs: SuccessLogs
) -> None:
    opened: Final[list[CustomStreamWrapper]] = []
    host.answer("openai/a", recorded(filtered_then_usage(), opened))
    host.answer("openai/b", failing_on_the_shared_logging_object(opened))
    stream: Final = await open_stream(build(make_core, fallbacks=None, content_policy_fallbacks=[{"a": ["b"]}]))

    chunks: Final = [chunk async for chunk in stream]
    await opened[0].logging_obj.stream_success_logged()

    assert [chunk.usage.total_tokens for chunk in chunks if getattr(chunk, "usage", None)] == [9]
    assert await success_logs.arows(expected=1) == [("a", 9, "content_filter")]


def test_sync_stream_filtered_before_content_keeps_and_logs_its_usage_when_the_fallback_fails(
    make_core: MakeCore, host: ScriptedHost, success_logs: SuccessLogs
) -> None:
    opened: Final[list[CustomStreamWrapper]] = []
    host.answer("openai/a", recorded(filtered_then_usage(sync=True), opened))
    host.answer("openai/b", failing_on_the_shared_logging_object(opened))
    core: Final = build(make_core, fallbacks=None, content_policy_fallbacks=[{"a": ["b"]}])
    stream: Final = core.completion(model="a", messages=MESSAGES, stream=True)  # pyright: ignore[reportAttributeAccessIssue]  # endpoint method

    chunks: Final = list(stream)

    assert [chunk.usage.total_tokens for chunk in chunks if getattr(chunk, "usage", None)] == [9]
    assert success_logs.rows(expected=1) == [("a", 9, "content_filter")]


class ReadsAfterItsFinish(CustomStreamWrapper):
    """A provider stream that notes in ``reads`` each read made after it handed out its ``content_filter`` finish."""

    def __init__(self, reads: list[str], chunks: object) -> None:
        super().__init__(
            completion_stream=chunks, model="a", custom_llm_provider="openai", logging_obj=request_logging("a")
        )
        self._reads: Final = reads
        self._finished = False

    def _note(self, chunk: ModelResponseStream) -> ModelResponseStream:
        self._finished = self._finished or any(choice.finish_reason == "content_filter" for choice in chunk.choices)
        return chunk

    def __next__(self) -> ModelResponseStream:
        if self._finished:
            self._reads.append("a")
        return self._note(super().__next__())

    async def __anext__(self) -> ModelResponseStream:
        if self._finished:
            self._reads.append("a")
        return self._note(await super().__anext__())


def filtered_noting_later_reads(reads: list[str], sync: bool = False) -> Callable[..., CustomStreamWrapper]:
    async def achunks() -> AsyncIterator[object]:
        yield role_chunk()
        yield finish_chunk("content_filter")

    def answer(**_request: object) -> CustomStreamWrapper:  # kwargs-ok: the host passes the request kwargs
        return ReadsAfterItsFinish(reads, iter([role_chunk(), finish_chunk("content_filter")]) if sync else achunks())

    return answer


async def test_a_fallback_answer_is_sent_before_the_blocked_stream_it_replaces_is_read_to_its_end(
    make_core: MakeCore, host: ScriptedHost
) -> None:
    reads: Final[list[str]] = []
    host.answer("openai/a", filtered_noting_later_reads(reads))
    host.answer("openai/b", chat_stream("B"))
    stream: Final = await open_stream(build(make_core, fallbacks=None, content_policy_fallbacks=[{"a": ["b"]}]))

    reads_before_the_answer: Final = [
        list(reads) async for chunk in stream if chunk.choices and chunk.choices[0].delta.content == "B"
    ]

    assert (reads_before_the_answer, reads) == ([[]], ["a"])


def test_sync_fallback_answer_is_sent_before_the_blocked_stream_it_replaces_is_read_to_its_end(
    make_core: MakeCore, host: ScriptedHost
) -> None:
    reads: Final[list[str]] = []
    host.answer("openai/a", filtered_noting_later_reads(reads, sync=True))
    host.answer("openai/b", chat_stream("B", sync=True))
    core: Final = build(make_core, fallbacks=None, content_policy_fallbacks=[{"a": ["b"]}])
    stream: Final = core.completion(model="a", messages=MESSAGES, stream=True)  # pyright: ignore[reportAttributeAccessIssue]  # endpoint method

    reads_before_the_answer: Final = [
        list(reads) for chunk in stream if chunk.choices and chunk.choices[0].delta.content == "B"
    ]

    assert (reads_before_the_answer, reads) == ([[]], ["a"])


async def test_without_a_fallback_a_first_output_deadline_still_reads_a_filtered_stream_to_its_end(
    make_core: MakeCore, host: ScriptedHost
) -> None:
    reads: Final[list[str]] = []
    host.answer("openai/a", filtered_noting_later_reads(reads))

    stream: Final = await open_stream(build(make_core, fallbacks=None), stream_ttft_timeout=30)

    assert reads == ["a"], "the cost headers are written from a stream that was read to its end"
    assert [reason for reason in await finish_reasons(stream) if reason] == ["content_filter"]


def test_sync_without_a_fallback_a_first_output_deadline_still_reads_a_filtered_stream_to_its_end(
    make_core: MakeCore, host: ScriptedHost
) -> None:
    reads: Final[list[str]] = []
    host.answer("openai/a", filtered_noting_later_reads(reads, sync=True))
    core: Final = build(make_core, fallbacks=None)

    stream: Final = core.completion(model="a", messages=MESSAGES, stream=True, stream_ttft_timeout=30)  # pyright: ignore[reportAttributeAccessIssue]  # endpoint method

    assert reads == ["a"], "the cost headers are written from a stream that was read to its end"
    reasons: Final = [chunk.choices[0].finish_reason for chunk in stream if chunk.choices]
    assert [reason for reason in reasons if reason] == ["content_filter"]


async def test_a_stream_filtered_before_content_under_a_first_output_deadline_is_logged_by_its_fallback_alone(
    make_core: MakeCore, host: ScriptedHost, success_logs: SuccessLogs
) -> None:
    opened: Final[list[CustomStreamWrapper]] = []
    host.answer("openai/a", recorded(filtered_then_usage(), opened))
    host.answer("openai/b", answering_on_the_shared_logging_object(opened))
    core: Final = build(make_core, fallbacks=None, content_policy_fallbacks=[{"a": ["b"]}])
    stream: Final = await open_stream(core, stream_ttft_timeout=30)

    assert await collect_texts(stream) == "B"
    await opened[0].logging_obj.stream_success_logged()
    assert await success_logs.arows(expected=1) == [("a", 9, "stop")]


def test_sync_stream_filtered_before_content_under_a_first_output_deadline_is_logged_by_its_fallback_alone(
    make_core: MakeCore, host: ScriptedHost, success_logs: SuccessLogs
) -> None:
    opened: Final[list[CustomStreamWrapper]] = []
    host.answer("openai/a", recorded(filtered_then_usage(sync=True), opened))
    host.answer("openai/b", answering_on_the_shared_logging_object(opened, sync=True))
    core: Final = build(make_core, fallbacks=None, content_policy_fallbacks=[{"a": ["b"]}])
    stream: Final = core.completion(model="a", messages=MESSAGES, stream=True, stream_ttft_timeout=30)  # pyright: ignore[reportAttributeAccessIssue]  # endpoint method

    assert "".join(chunk.choices[0].delta.content or "" for chunk in stream if chunk.choices) == "B"
    assert success_logs.rows(expected=1) == [("a", 9, "stop")]


async def test_a_stream_filtered_before_content_keeps_its_own_ending_when_the_fallback_fails(
    make_core: MakeCore, host: ScriptedHost
) -> None:
    host.answer("openai/a", chat_stream(leading_role_chunk=True, finish_reason="content_filter"))
    host.answer("openai/b", server_error())
    stream: Final = await open_stream(build(make_core, fallbacks=None, content_policy_fallbacks=[{"a": ["b"]}]))

    assert [reason for reason in await finish_reasons(stream) if reason] == ["content_filter"]
    assert host.deployments_called() == ["a", "b"]


def test_sync_stream_filtered_before_content_keeps_its_own_ending_when_the_fallback_fails(
    make_core: MakeCore, host: ScriptedHost
) -> None:
    host.answer("openai/a", chat_stream(leading_role_chunk=True, finish_reason="content_filter", sync=True))
    host.answer("openai/b", server_error())
    core: Final = build(make_core, fallbacks=None, content_policy_fallbacks=[{"a": ["b"]}])
    stream: Final = core.completion(model="a", messages=MESSAGES, stream=True)  # pyright: ignore[reportAttributeAccessIssue]  # endpoint method

    reasons: Final = [chunk.choices[0].finish_reason for chunk in stream if chunk.choices]
    assert [reason for reason in reasons if reason] == ["content_filter"]
    assert host.deployments_called() == ["a", "b"]


async def test_a_stream_filtered_after_content_keeps_its_text_and_does_not_fall_back(
    make_core: MakeCore, host: ScriptedHost
) -> None:
    host.answer("openai/a", content_filtered_stream("part"))
    host.answer("openai/b", chat_stream("B"))
    core: Final = build(make_core, fallbacks=None, content_policy_fallbacks=[{"a": ["b"]}])

    chunks: Final = [chunk async for chunk in await open_stream(core)]  # pyright: ignore[reportGeneralTypeIssues]  # a chat stream

    assert [chunk.choices[0].delta.content for chunk in chunks][:2] == ["", "part"]
    assert chunks[-1].choices[0].finish_reason == "content_filter"
    assert host.deployments_called() == ["a"]


async def test_an_unfiltered_stream_keeps_every_chunk_while_a_content_policy_fallback_is_configured(
    make_core: MakeCore, host: ScriptedHost
) -> None:
    async def chunks_with(content_policy_fallbacks: object) -> Sequence[tuple[object, object]]:
        host.answer("openai/a", chat_stream("he", "llo", leading_role_chunk=True))
        core: Final = build(make_core, fallbacks=None, content_policy_fallbacks=content_policy_fallbacks)
        stream: Final = await open_stream(core)
        return [(chunk.choices[0].delta.content, chunk.choices[0].finish_reason) async for chunk in stream]  # pyright: ignore[reportGeneralTypeIssues, reportAttributeAccessIssue]  # a chat stream

    assert await chunks_with([{"a": ["b"]}]) == await chunks_with(None)


async def test_the_last_filtered_stream_is_returned_when_every_content_policy_fallback_is_filtered(
    make_core: MakeCore, host: ScriptedHost
) -> None:
    host.answer("openai/a", content_filtered_stream())
    host.answer("openai/b", content_filtered_stream())
    stream: Final = await open_stream(build(make_core, fallbacks=None, content_policy_fallbacks=[{"a": ["b"]}]))

    assert (await finish_reasons(stream))[-1] == "content_filter"
    assert host.deployments_called() == ["a", "b"]


async def test_a_filtered_stream_with_fallbacks_disabled_reaches_the_caller(
    make_core: MakeCore, host: ScriptedHost
) -> None:
    host.answer("openai/a", content_filtered_stream())
    core: Final = build(make_core, fallbacks=None, content_policy_fallbacks=[{"a": ["b"]}])

    assert (await finish_reasons(await open_stream(core, disable_fallbacks=True)))[-1] == "content_filter"
    assert host.deployments_called() == ["a"]


def test_a_sync_stream_filtered_before_content_falls_back(make_core: MakeCore, host: ScriptedHost) -> None:
    host.answer("openai/a", content_filtered_stream(sync=True))
    host.answer("openai/b", chat_stream("B", sync=True))
    core: Final = build(make_core, fallbacks=None, content_policy_fallbacks=[{"a": ["b"]}])

    stream: Final = core.completion(model="a", messages=MESSAGES, stream=True)  # pyright: ignore[reportAttributeAccessIssue]  # endpoint method

    assert collect_texts_sync(stream) == "B"
    assert host.deployments_called("completion") == ["a", "b"]


def test_a_sync_stream_filtered_after_content_does_not_fall_back(make_core: MakeCore, host: ScriptedHost) -> None:
    host.answer("openai/a", content_filtered_stream("part", sync=True))
    core: Final = build(make_core, fallbacks=None, content_policy_fallbacks=[{"a": ["b"]}])

    stream: Final = core.completion(model="a", messages=MESSAGES, stream=True)  # pyright: ignore[reportAttributeAccessIssue]  # endpoint method

    assert collect_texts_sync(stream) == "part"
    assert host.deployments_called("completion") == ["a"]


# --- hidden params on a streamed response -----------------------------------------------------


async def test_a_stream_without_fallback_reports_the_serving_deployment(
    make_core: MakeCore, host: ScriptedHost
) -> None:
    host.answer("openai/a", chat_stream("x"))
    core = build(make_core)
    stream = await open_stream(core)
    await collect_texts(stream)
    assert model_id(stream) == "a"
    assert headers(stream)["x-litellm-model-group"] == "a"
    assert headers(stream)["x-litellm-attempted-fallbacks"] == 0


async def test_after_a_mid_stream_fallback_the_stream_reports_the_fallback_deployment(
    make_core: MakeCore, host: ScriptedHost
) -> None:
    host.answer("openai/a", chat_stream(error=rate_limit(), leading_role_chunk=True))
    host.answer("openai/b", chat_stream("B"))
    core = build(make_core)
    stream = await open_stream(core)
    await collect_texts(stream)
    assert model_id(stream) == "b"
    assert headers(stream) == {
        "x-litellm-model-group": "b",
        "x-litellm-attempted-retries": 0,
        "x-litellm-attempted-fallbacks": 1,
    }


async def test_after_a_mid_stream_fallback_each_fallback_chunk_carries_the_fallback_deployment(
    make_core: MakeCore, host: ScriptedHost
) -> None:
    host.answer("openai/a", chat_stream(error=rate_limit(), leading_role_chunk=True))
    host.answer("openai/b", chat_stream("B"))
    core = build(make_core)
    stream = await open_stream(core)
    chunks = [chunk async for chunk in stream]  # pyright: ignore[reportGeneralTypeIssues]  # an async stream
    fallback_chunks = chunks[1:]
    assert fallback_chunks
    assert all(chunk._hidden_params.get("model_id") == "b" for chunk in fallback_chunks)
    assert fallback_chunks[-1]._hidden_params["additional_headers"]["x-litellm-model-group"] == "b"


async def test_when_the_mid_stream_fallback_fails_the_stream_still_reports_the_primary(
    make_core: MakeCore, host: ScriptedHost
) -> None:
    host.answer("openai/a", chat_stream(error=rate_limit(), leading_role_chunk=True))
    host.answer("openai/b", server_error())
    core = build(make_core)
    stream = await open_stream(core)
    with pytest.raises(litellm.RateLimitError):
        await collect_texts(stream)
    assert model_id(stream) == "a"
    assert headers(stream)["x-litellm-model-group"] == "a"


# --- mid-stream continuation -------------------------------------------------------------------


def continuation_core(make_core: MakeCore, **arguments: object) -> RouterCore:  # kwargs-ok: constructor arguments
    return build(
        make_core,
        model_list=[deployment("a", "a"), deployment("b", "b", model=PREFILL_MODEL)],
        enable_mid_stream_fallback_continuation=True,
        **arguments,
    )


async def test_continuation_off_by_default_raises_after_content(make_core: MakeCore, host: ScriptedHost) -> None:
    host.answer("openai/a", chat_stream("he", "llo", error=rate_limit(message="cut")))
    host.answer(PREFILL_MODEL, chat_stream(" world"))
    core = build(make_core, model_list=[deployment("a", "a"), deployment("b", "b", model=PREFILL_MODEL)])
    stream = await open_stream(core)
    with pytest.raises(litellm.RateLimitError, match="cut"):
        await collect_texts(stream)
    assert host.deployments_called() == ["a"]


async def test_continuation_continues_after_content_on_a_prefill_capable_fallback(
    make_core: MakeCore, host: ScriptedHost
) -> None:
    host.answer("openai/a", chat_stream("he", "llo", error=rate_limit()))
    host.answer(PREFILL_MODEL, chat_stream(" world"))
    core = continuation_core(make_core)
    stream = await open_stream(core)
    assert await collect_texts(stream) == "hello world"
    assert host.deployments_called() == ["a", "b"]


async def test_continuation_rejects_an_unknown_guardrail_before_calling_fallback(
    make_core: MakeCore, host: ScriptedHost
) -> None:
    from litellm.proxy._types import UserAPIKeyAuth
    from litellm.proxy.request_auth_context import REQUEST_AUTH

    host.answer("openai/a", chat_stream("he", "llo", error=rate_limit()))
    host.answer(PREFILL_MODEL, chat_stream(" world"))
    core: Final = make_core(
        model_list=[
            deployment("a", "a"),
            deployment("b", "b", model=PREFILL_MODEL, guardrails=["unknown-stream-guard"]),
        ],
        fallbacks=[{"a": ["b"]}],
        num_retries=0,
        enable_mid_stream_fallback_continuation=True,
    )
    token: Final = REQUEST_AUTH.set(UserAPIKeyAuth(api_key="test-key"))
    try:
        with patch("litellm.proxy.proxy_server.general_settings", {"reject_unregistered_guardrails": True}):
            stream: Final = await open_stream(core)
            with pytest.raises(HTTPException, match="unknown-stream-guard") as exc:
                await collect_texts(stream)
            assert exc.value.status_code == 400
        assert host.deployments_called() == ["a"]
    finally:
        REQUEST_AUTH.reset(token)


async def test_continuation_sends_the_partial_text_as_an_assistant_prefill(
    make_core: MakeCore, host: ScriptedHost
) -> None:
    host.answer("openai/a", chat_stream("he", "llo", error=rate_limit()))
    host.answer(PREFILL_MODEL, chat_stream(" world"))
    core = continuation_core(make_core)
    stream = await open_stream(core)
    await collect_texts(stream)
    assert host.calls[1].kwargs["messages"] == [*MESSAGES, {"role": "assistant", "content": "hello", "prefix": True}]


async def test_continuation_extends_a_trailing_prefill_turn_in_place(make_core: MakeCore, host: ScriptedHost) -> None:
    host.answer("openai/a", chat_stream("Once", " upon", error=rate_limit()))
    host.answer(PREFILL_MODEL, chat_stream(" a time"))
    core = continuation_core(make_core)
    messages = [*MESSAGES, {"role": "assistant", "content": "Once", "prefix": True}]
    stream = await core.acompletion(model="a", messages=messages, stream=True)  # pyright: ignore[reportAttributeAccessIssue]  # endpoint method
    await collect_texts(stream)
    sent = host.calls[1].kwargs["messages"]
    assert sent[-1] == {"role": "assistant", "content": "Once upon", "prefix": True}
    assert len(sent) == 2


async def test_continuation_declines_when_the_request_ends_in_a_plain_assistant_turn(
    make_core: MakeCore, host: ScriptedHost
) -> None:
    host.answer("openai/a", chat_stream("x", error=rate_limit(message="cut")))
    host.answer(PREFILL_MODEL, chat_stream("y"))
    core = continuation_core(make_core)
    messages = [*MESSAGES, {"role": "assistant", "content": "earlier"}]
    stream = await core.acompletion(model="a", messages=messages, stream=True)  # pyright: ignore[reportAttributeAccessIssue]  # endpoint method
    with pytest.raises(litellm.RateLimitError, match="cut"):
        await collect_texts(stream)
    assert host.deployments_called() == ["a"]


async def test_continuation_reduces_the_output_ceiling_by_the_tokens_already_emitted(
    make_core: MakeCore, host: ScriptedHost
) -> None:
    host.answer("openai/a", chat_stream("hello", " there", error=rate_limit()))
    host.answer(PREFILL_MODEL, chat_stream(" friend"))
    core = continuation_core(make_core)
    stream = await open_stream(core, max_tokens=50)
    await collect_texts(stream)
    assert [call.kwargs["max_tokens"] for call in host.calls] == [50, 48]


async def test_continuation_raises_the_provider_error_when_the_output_ceiling_is_spent(
    make_core: MakeCore, host: ScriptedHost
) -> None:
    host.answer("openai/a", chat_stream("hello", " there", error=rate_limit(message="spent")))
    host.answer(PREFILL_MODEL, chat_stream(" friend"))
    core = continuation_core(make_core)
    stream = await open_stream(core, max_tokens=2)
    with pytest.raises(litellm.RateLimitError, match="spent"):
        await collect_texts(stream)
    assert host.deployments_called() == ["a"]


async def test_continuation_never_lands_on_a_fallback_that_cannot_take_a_prefill(
    make_core: MakeCore, host: ScriptedHost
) -> None:
    host.answer("openai/a", chat_stream("he", "llo", error=rate_limit(message="no prefill target")))
    host.answer("openai/b", chat_stream("B"))
    core = build(make_core, enable_mid_stream_fallback_continuation=True)
    stream = await open_stream(core)
    with pytest.raises(litellm.RateLimitError, match="no prefill target"):
        await collect_texts(stream)
    assert host.deployments_called() == ["a"]


@pytest.mark.parametrize(
    "request_kwargs",
    [
        {"response_format": {"type": "json_object"}},
        {"tool_choice": "required", "tools": [{"type": "function", "function": {"name": "f", "parameters": {}}}]},
    ],
    ids=["json-response-format", "forced-tool-choice"],
)
async def test_continuation_declines_a_constrained_request(
    make_core: MakeCore, host: ScriptedHost, request_kwargs: dict[str, object]
) -> None:
    host.answer("openai/a", chat_stream("he", "llo", error=rate_limit(message="constrained")))
    host.answer(PREFILL_MODEL, chat_stream(" world"))
    core = continuation_core(make_core)
    stream = await open_stream(core, **request_kwargs)
    with pytest.raises(litellm.RateLimitError, match="constrained"):
        await collect_texts(stream)
    assert host.deployments_called() == ["a"]


async def test_continuation_declines_a_fallback_target_that_overrides_request_params(
    make_core: MakeCore, host: ScriptedHost
) -> None:
    host.answer("openai/a", chat_stream("he", "llo", error=rate_limit(message="override")))
    host.answer(PREFILL_MODEL, chat_stream(" world"))
    core = continuation_core(make_core, fallbacks=[{"a": [{"model": "b", "temperature": 0.1}]}])
    stream = await open_stream(core)
    with pytest.raises(litellm.RateLimitError, match="override"):
        await collect_texts(stream)
    assert host.deployments_called() == ["a"]


async def test_continuation_reads_the_request_fallbacks_over_the_routers(
    make_core: MakeCore, host: ScriptedHost
) -> None:
    host.answer("openai/a", chat_stream("he", "llo", error=rate_limit(message="request override")))
    host.answer(PREFILL_MODEL, chat_stream(" world"))
    core = continuation_core(make_core, fallbacks=[{"a": ["b"]}])
    stream = await open_stream(core, fallbacks=[{"model": "b", "messages": [{"role": "user", "content": "again"}]}])
    with pytest.raises(litellm.RateLimitError, match="request override"):
        await collect_texts(stream)
    assert host.deployments_called() == ["a"]


async def test_continuation_runs_a_plain_fallback_for_an_error_before_content(
    make_core: MakeCore, host: ScriptedHost
) -> None:
    host.answer("openai/a", chat_stream(error=rate_limit(), leading_role_chunk=True))
    host.answer(PREFILL_MODEL, chat_stream("B"))
    core = continuation_core(make_core)
    stream = await open_stream(core)
    assert await collect_texts(stream) == "B"
    assert host.calls[1].kwargs["messages"] == MESSAGES


def recorded(
    answer: Callable[..., CustomStreamWrapper], opened: list[CustomStreamWrapper]
) -> Callable[..., CustomStreamWrapper]:
    """``answer``, keeping the stream it opens so a test can read that stream's logging object."""

    def record(**request: object) -> CustomStreamWrapper:  # kwargs-ok: the host passes the request kwargs
        stream: Final = answer(**request)
        opened.append(stream)
        return stream

    return record


def owe_a_served_round(logging_obj: LiteLLMLogging) -> None:
    """What an agentic follow-up that failed leaves on the attempt: a stash its success log must also bill."""
    logging_obj.record_served_rounds_for_failure(((Usage(prompt_tokens=1, completion_tokens=1, total_tokens=2), 0.5),))


async def test_continuation_bills_the_priced_partial_on_the_fallbacks_log(
    make_core: MakeCore, host: ScriptedHost, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(LiteLLMLogging, "response_cost_calculator", lambda *_args, **_kwargs: 0.25)
    opened: Final[list[CustomStreamWrapper]] = []
    host.answer("openai/a", chat_stream("he", "llo", error=rate_limit()))
    host.answer(PREFILL_MODEL, recorded(chat_stream(" world"), opened))
    core = continuation_core(make_core)
    assert await collect_texts(await open_stream(core)) == "hello world"
    details: Final = opened[0].logging_obj.model_call_details
    partial_usage: Final = details["continued_partial_usage"]
    assert isinstance(partial_usage, Usage) and partial_usage.completion_tokens > 0
    assert details["continued_partial_cost"] == 0.25
    assert details["continued_response_id"]


async def test_continuation_leaves_the_cut_streams_stash_for_the_failure_log_only(
    make_core: MakeCore, host: ScriptedHost
) -> None:
    opened: Final[list[CustomStreamWrapper]] = []
    host.answer("openai/a", recorded(chat_stream("he", "llo", error=rate_limit()), opened))
    host.answer(PREFILL_MODEL, chat_stream(" world"))
    core = continuation_core(make_core)
    stream = await open_stream(core)
    cut_logging: Final = opened[0].logging_obj
    owe_a_served_round(cut_logging)
    assert await collect_texts(stream) == "hello world"
    cut_logging.carry_failed_attempt_usage()
    assert cut_logging._failed_attempts_owed_on_success == ()  # pyright: ignore[reportPrivateUsage]  # the continuation bills it, so the success log must not
    assert len(cut_logging.model_call_details["failed_attempts_usage"]) == 1


async def test_a_plain_fallback_before_content_leaves_the_stash_owed_on_success(
    make_core: MakeCore, host: ScriptedHost
) -> None:
    opened: Final[list[CustomStreamWrapper]] = []
    host.answer("openai/a", recorded(chat_stream(error=rate_limit(), leading_role_chunk=True), opened))
    host.answer(PREFILL_MODEL, chat_stream("B"))
    core = continuation_core(make_core)
    stream = await open_stream(core)
    cut_logging: Final = opened[0].logging_obj
    owe_a_served_round(cut_logging)
    assert await collect_texts(stream) == "B"
    cut_logging.carry_failed_attempt_usage()
    assert len(cut_logging._failed_attempts_owed_on_success) == 1  # pyright: ignore[reportPrivateUsage]  # nothing else bills it


# --- the deployment slot held by an open stream -----------------------------------------------


async def test_an_open_stream_holds_its_max_parallel_requests_slot_until_consumed(
    make_core: MakeCore, host: ScriptedHost
) -> None:
    host.answer("openai/a", chat_stream("x"))
    core = make_core(model_list=[deployment("a", "a", max_parallel_requests=1)], num_retries=0)
    first = await open_stream(core)
    with pytest.raises(litellm.RateLimitError):
        await asyncio.wait_for(open_stream(core), 5)
    await collect_texts(first)
    second = await asyncio.wait_for(open_stream(core), 5)
    assert await collect_texts(second) == "x"


# --- the sync twin -----------------------------------------------------------------------------


def test_sync_stream_falls_back_on_a_mid_stream_error_before_content(make_core: MakeCore, host: ScriptedHost) -> None:
    host.answer("openai/a", chat_stream(error=rate_limit(), leading_role_chunk=True, sync=True))
    host.answer("openai/b", chat_stream("B", sync=True))
    core = build(make_core)
    stream = core.completion(model="a", messages=MESSAGES, stream=True)  # pyright: ignore[reportAttributeAccessIssue]  # endpoint method
    assert collect_texts_sync(stream) == "B"
    assert [(call.op, call.deployment_id) for call in host.calls] == [("completion", "a"), ("completion", "b")]
    assert model_id(stream) == "b"


def test_sync_stream_raises_the_provider_error_after_content(make_core: MakeCore, host: ScriptedHost) -> None:
    host.answer("openai/a", chat_stream("x", error=rate_limit(message="sync cut"), sync=True))
    host.answer("openai/b", chat_stream("B", sync=True))
    core = build(make_core)
    stream = core.completion(model="a", messages=MESSAGES, stream=True)  # pyright: ignore[reportAttributeAccessIssue]  # endpoint method
    with pytest.raises(litellm.RateLimitError, match="sync cut"):
        collect_texts_sync(stream)
    assert host.deployments_called() == ["a"]


def test_sync_stream_never_continues_after_content_even_with_continuation_on(
    make_core: MakeCore, host: ScriptedHost
) -> None:
    host.answer("openai/a", chat_stream("he", "llo", error=rate_limit(message="sync no continuation"), sync=True))
    host.answer(PREFILL_MODEL, chat_stream(" world", sync=True))
    core = continuation_core(make_core)
    stream = core.completion(model="a", messages=MESSAGES, stream=True)  # pyright: ignore[reportAttributeAccessIssue]  # endpoint method
    with pytest.raises(litellm.RateLimitError, match="sync no continuation"):
        collect_texts_sync(stream)
    assert host.deployments_called() == ["a"]


def test_sync_stream_disable_fallbacks_raises_a_mid_stream_error_before_content(
    make_core: MakeCore, host: ScriptedHost
) -> None:
    host.answer("openai/a", chat_stream(error=rate_limit(message="sync disabled"), leading_role_chunk=True, sync=True))
    host.answer("openai/b", chat_stream("B", sync=True))
    core = build(make_core)
    stream = core.completion(model="a", messages=MESSAGES, stream=True, disable_fallbacks=True)  # pyright: ignore[reportAttributeAccessIssue]  # endpoint method
    with pytest.raises(litellm.RateLimitError, match="sync disabled"):
        collect_texts_sync(stream)
    assert host.deployments_called() == ["a"]


def test_sync_stream_first_chunk_failure_falls_back_inside_the_call(make_core: MakeCore, host: ScriptedHost) -> None:
    host.answer("openai/a", chat_stream("x", error=rate_limit(), fail_after=0, sync=True))
    host.answer("openai/b", chat_stream("B", sync=True))
    core = build(make_core)
    stream = core.completion(model="a", messages=MESSAGES, stream=True)  # pyright: ignore[reportAttributeAccessIssue]  # endpoint method
    assert collect_texts_sync(stream) == "B"
    assert host.deployments_called() == ["a", "b"]


def test_sync_stream_when_the_fallback_fails_raises_the_primary_error(make_core: MakeCore, host: ScriptedHost) -> None:
    host.answer("openai/a", chat_stream(error=rate_limit(message="sync primary"), leading_role_chunk=True, sync=True))
    host.answer("openai/b", server_error())
    core = build(make_core)
    stream = core.completion(model="a", messages=MESSAGES, stream=True)  # pyright: ignore[reportAttributeAccessIssue]  # endpoint method
    with pytest.raises(litellm.RateLimitError, match="sync primary"):
        collect_texts_sync(stream)
    assert host.deployments_called() == ["a", "b"]


# --- the stream timeout sent to the host -------------------------------------------------------


@pytest.mark.parametrize(
    ("router_arguments", "deployment_params", "request_kwargs", "expected"),
    [
        ({"stream_timeout": 4}, {}, {}, 4),
        ({"stream_timeout": 4}, {"stream_timeout": 3}, {}, 3.0),
        ({"stream_timeout": 4}, {"stream_timeout": 3}, {"stream_timeout": 2}, 2),
        ({}, {"stream_timeout_by_service_tier": {"flex": 9}, "stream_timeout": 3}, {"service_tier": "flex"}, 9.0),
        ({}, {"stream_timeout_by_service_tier": {"flex": 9}, "stream_timeout": 3}, {"service_tier": "auto"}, 3.0),
        (
            {},
            {"stream_timeout_by_service_tier": {"flex": 9}},
            {"service_tier": "flex", "stream_timeout": 2},
            2,
        ),
        ({"default_litellm_params": {"stream_timeout": 8}}, {}, {}, 8),
    ],
    ids=[
        "router",
        "deployment-over-router",
        "request-over-deployment",
        "service-tier-over-deployment",
        "unmatched-service-tier-uses-deployment",
        "request-over-service-tier",
        "default-litellm-params",
    ],
)
async def test_the_stream_timeout_comes_from_request_then_tier_then_deployment_then_router(
    make_core: MakeCore,
    host: ScriptedHost,
    router_arguments: dict[str, object],
    deployment_params: dict[str, object],
    request_kwargs: dict[str, object],
    expected: float,
) -> None:
    host.answer("openai/a", chat_stream("x"))
    core = make_core(model_list=[deployment("a", "a", **deployment_params)], **router_arguments)
    stream = await open_stream(core, **request_kwargs)
    await collect_texts(stream)
    assert host.calls[0].kwargs["stream_timeout"] == expected


@pytest.mark.parametrize("router_arguments", [{}, {"timeout": 42}], ids=["no-router-timeout", "router-timeout"])
async def test_without_any_stream_timeout_none_is_sent_and_the_plain_timeout_applies(
    make_core: MakeCore, host: ScriptedHost, router_arguments: dict[str, object]
) -> None:
    host.answer("openai/a", chat_stream("x"))
    core = make_core(model_list=[deployment("a", "a")], **router_arguments)
    stream = await open_stream(core)
    await collect_texts(stream)
    sent = host.calls[0].kwargs
    assert "stream_timeout" not in sent
    assert sent["timeout"] == router_arguments.get("timeout", 6000.0)


async def test_a_non_streaming_request_sends_no_stream_timeout(make_core: MakeCore, host: ScriptedHost) -> None:
    core = make_core(model_list=[deployment("a", "a")], stream_timeout=4)
    await core.acompletion(model="a", messages=MESSAGES)  # pyright: ignore[reportAttributeAccessIssue]  # endpoint method
    assert "stream_timeout" not in host.calls[0].kwargs


AGENTS_AND_THEIR_GROUP: Final = [
    deployment("agent", "a1", model="litellm_agent/g"),
    deployment("agent", "a2", model="litellm_agent/g"),
    deployment("g", "g"),
    deployment("agent-backup", "agent-backup"),
    deployment("g-backup", "g-backup"),
]
AGENT_AND_GROUP_FALLBACKS: Final = [{"agent": ["agent-backup"]}, {"g": ["g-backup"]}]


async def test_an_agents_stream_that_fails_before_content_falls_back_by_the_agents_list(
    make_core: MakeCore, host: ScriptedHost
) -> None:
    host.answer("openai/g", chat_stream(error=server_error("g"), leading_role_chunk=True))
    host.answer("openai/agent-backup", chat_stream("B"))
    core = build(make_core, model_list=AGENTS_AND_THEIR_GROUP, fallbacks=AGENT_AND_GROUP_FALLBACKS)
    stream = await core.acompletion(model="agent", messages=MESSAGES, stream=True)  # pyright: ignore[reportAttributeAccessIssue]  # endpoint method
    assert await collect_texts(stream) == "B"
    assert [call.model for call in host.calls] == ["openai/g", "openai/agent-backup"]


def test_an_agents_sync_stream_that_fails_before_content_falls_back_by_the_agents_list(
    make_core: MakeCore, host: ScriptedHost
) -> None:
    host.answer("openai/g", chat_stream(error=server_error("g"), leading_role_chunk=True, sync=True))
    host.answer("openai/agent-backup", chat_stream("B", sync=True))
    core = build(make_core, model_list=AGENTS_AND_THEIR_GROUP, fallbacks=AGENT_AND_GROUP_FALLBACKS)
    stream = core.completion(model="agent", messages=MESSAGES, stream=True)  # pyright: ignore[reportAttributeAccessIssue]  # endpoint method
    assert collect_texts_sync(stream) == "B"
    assert [call.model for call in host.calls] == ["openai/g", "openai/agent-backup"]
