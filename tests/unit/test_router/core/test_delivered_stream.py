"""Delivered stream failures are not silently re-opened when the flag is on (#55036)."""

from typing import Final

import httpx
import pytest

import litellm
from tests.unit.test_router.core.retries_health_helpers import MakeCore
from tests.unit.test_router.core.scripted_host import ScriptedHost, deployment
from tests.unit.test_router.core.streaming_helpers import (
    MESSAGES,
    MESSAGE_START,
    MESSAGE_STOP,
    anthropic_stream,
    chat_stream,
    collect_bytes,
    drain_into,
    error_frame,
    text_delta,
)
from tests.unit.test_router.core.test_delivered_no_resend import delivered_connection_lost

_ANTHROPIC_REQUEST = httpx.Request("POST", "https://api.anthropic.com/v1/messages")


def build(make_core: MakeCore, **arguments: object):
    return make_core(
        **{
            "model_list": [deployment("a", "a"), deployment("b", "b")],
            "fallbacks": [{"a": ["b"]}],
            "num_retries": 2,
            **arguments,
        }
    )


def _delivered() -> litellm.InternalServerError:
    try:
        delivered_connection_lost()
    except litellm.InternalServerError as err:
        return err
    raise AssertionError("unreachable")


def _delivered_connection() -> litellm.APIConnectionError:
    """Mid-stream connection loss with a delivered (read-phase) chain."""
    import httpx

    request = httpx.Request("POST", "https://api.openai.com/v1/chat/completions")
    err = litellm.APIConnectionError(message="connection lost", llm_provider="openai", model="gpt-4o")
    err.__context__ = httpx.ReadError("lost mid-stream", request=request)
    return err


@pytest.mark.asyncio
async def test_delivered_stream_failure_opens_once(make_core: MakeCore, host: ScriptedHost) -> None:
    """Role-only chunks then a delivered read loss: legacy falls back (no content
    committed), the flag suppresses the re-open."""
    host.answer("openai/a", chat_stream(error=_delivered(), leading_role_chunk=True))
    host.answer("openai/b", chat_stream("fallback full"))
    core: Final = build(make_core)

    stream: Final = await core.acompletion(
        model="a", messages=MESSAGES, stream=True, never_resend_delivered=True
    )
    seen: list[object] = []
    with pytest.raises(litellm.InternalServerError) as exc_info:
        await drain_into(stream, seen)

    assert host.deployments_called() == ["a"]
    assert getattr(exc_info.value, "suppressed_resend", None) is not None
    # I6: the yielded role chunk is preserved, and no fallback content follows it.
    assert len(seen) == 1
    assert "fallback full" not in repr(seen)



async def _open_anthropic(core, **request):
    return await core.aanthropic_messages(model="a", messages=MESSAGES, max_tokens=5, stream=True, **request)


def _transport_loss() -> httpx.ReadError:
    return httpx.ReadError("lost mid-stream", request=_ANTHROPIC_REQUEST)


@pytest.mark.asyncio
async def test_anthropic_retry_gate_suppresses_delivered(make_core, host: ScriptedHost) -> None:
    """T1: the `retry_in_group` Rust gate — same-group retry of a delivered
    mid-stream loss does not re-open."""
    host.answer("openai/a", anthropic_stream(MESSAGE_START, error=_transport_loss()))
    core = make_core(model_list=[deployment("a", "a")], num_retries=2)

    with pytest.raises(httpx.ReadError) as exc_info:
        await collect_bytes(await _open_anthropic(core, never_resend_delivered=True))

    assert host.deployments_called() == ["a"]
    assert getattr(exc_info.value, "suppressed_resend", None) == "possibly-delivered"


@pytest.mark.asyncio
async def test_stream_not_delivered_still_recovers(make_core, host: ScriptedHost) -> None:
    """T2: over-suppression guard — a connect-phase mid-stream failure still
    falls back with the flag on."""
    err = litellm.APIConnectionError(message="m", llm_provider="openai", model="gpt-4o")
    err.__context__ = httpx.ConnectError("refused")
    host.answer("openai/a", chat_stream(error=err, leading_role_chunk=True))
    host.answer("openai/b", chat_stream("fallback full"))
    core = build(make_core)

    stream = await core.acompletion(model="a", messages=MESSAGES, stream=True, never_resend_delivered=True)
    seen: list[object] = []
    await drain_into(stream, seen)

    assert host.deployments_called() == ["a", "b"]


@pytest.mark.asyncio
async def test_unmapped_delivered_trigger_suppresses(make_core, host: ScriptedHost) -> None:
    """T4: an unmapped provider error (no litellm mapping layer) with delivered
    evidence suppresses; the walk must accept unmapped input."""
    host.answer("openai/a", chat_stream(error=_delivered_connection(), leading_role_chunk=True))
    host.answer("openai/b", chat_stream("fallback full"))
    core = build(make_core)

    stream = await core.acompletion(model="a", messages=MESSAGES, stream=True, never_resend_delivered=True)
    seen: list[object] = []
    with pytest.raises(litellm.APIConnectionError) as exc_info:
        await drain_into(stream, seen)

    assert host.deployments_called() == ["a"]
    assert getattr(exc_info.value, "suppressed_resend", None) is not None


@pytest.mark.asyncio
async def test_error_frame_verdict_still_recovers_with_flag(make_core, host: ScriptedHost) -> None:
    """A provider verdict frame (known outcome, sidecarred) keeps legacy
    recovery with the flag on — entering recovery also proves the kind-only
    pre-checks still admit it."""
    host.answer("openai/a", anthropic_stream(MESSAGE_START, error_frame()))
    host.answer("openai/b", anthropic_stream(MESSAGE_START, text_delta("B"), MESSAGE_STOP))
    core = make_core(
        model_list=[deployment("a", "a"), deployment("b", "b")],
        fallbacks=[{"a": ["b"]}],
        num_retries=0,
    )

    frames = await collect_bytes(await _open_anthropic(core, never_resend_delivered=True))

    assert host.deployments_called() == ["a", "b"]
    assert b"".join(frames).count(b"B") >= 1


def _connect_mapped() -> litellm.APIConnectionError:
    err = litellm.APIConnectionError(message="m", llm_provider="openai", model="gpt-4o")
    err.__context__ = httpx.ConnectError("refused")
    return err


@pytest.mark.asyncio
async def test_anthropic_retry_reopens_not_delivered(make_core, host: ScriptedHost) -> None:
    """M1: retry-path recovery direction — a connect-phase loss re-opens with
    the flag on (same-group retries, budget 2 → 3 opens)."""
    host.answer("openai/a", anthropic_stream(MESSAGE_START, error=_connect_mapped()))
    core = make_core(model_list=[deployment("a", "a")], num_retries=2)

    with pytest.raises(litellm.APIConnectionError):
        await collect_bytes(await _open_anthropic(core, never_resend_delivered=True))

    assert host.deployments_called() == ["a", "a", "a"]


@pytest.mark.asyncio
async def test_responses_retry_suppresses_delivered(make_core, host: ScriptedHost) -> None:
    """M1: responses retry path — a delivered mid-stream loss does not re-open
    (legacy re-opens 3×: verified flag-off `['a', 'a', 'a']`)."""
    from litellm.exceptions import MidStreamFallbackError

    from tests.unit.test_router.core.streaming_helpers import Event, responses_stream

    inner = litellm.APIConnectionError(message="m", llm_provider="openai", model="gpt-4o")
    inner.__context__ = httpx.ReadError("lost", request=_ANTHROPIC_REQUEST)
    trigger = MidStreamFallbackError(
        message="cut",
        model="d1",
        llm_provider="openai",
        original_exception=inner,
        generated_content="",
        is_pre_first_chunk=True,
    )
    host.answer(
        "openai/a",
        responses_stream(Event("response.created"), Event("response.in_progress"), error=trigger),
    )
    core = make_core(model_list=[deployment("a", "a")], num_retries=2)

    stream = await core.aresponses(model="a", input="hi", stream=True, never_resend_delivered=True)
    with pytest.raises(litellm.APIConnectionError) as exc_info:
        async for _ in stream:
            pass

    assert host.deployments_called() == ["a"]
    assert getattr(exc_info.value, "suppressed_resend", None) is not None
