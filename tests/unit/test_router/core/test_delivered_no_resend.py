"""Delivered requests are never resent when the opt-in flag is on (#55036)."""

from typing import Final, TypeVar

import httpx
import pytest

import litellm
from litellm.litellm_core_utils.exception_mapping_utils import PROVIDER_ORIGIN_STATUS_ATTRIBUTE
from litellm.llms.openai.common_utils import request_may_be_delivered
from litellm.router_utils.fallback_event_handlers import should_suppress_resend
from tests.unit.test_router.core.retries_health_helpers import MakeCore, attempt, fresh
from litellm.router_rust.invoke.endpoints import (
    SUPPRESSED_RESEND_HEADER,
    SUPPRESSED_RESEND_REASON,
)
from tests.unit.test_router.core.scripted_host import (
    ScriptedHost,
    bad_request,
    content_policy,
    context_window,
    deployment,
    server_error,
    timeout,
)

_REQUEST: Final = httpx.Request("POST", "https://api.anthropic.com/v1/messages")


def delivered_connection_lost() -> litellm.InternalServerError:
    """Production-shaped mapped error: httpx.ReadError -> provider error (cause)
    -> mapped error (bare raise, so the evidence sits in __context__)."""
    try:
        try:
            raise httpx.ReadError("server closed connection without response", request=_REQUEST)
        except httpx.ReadError as transport:
            raise litellm.APIConnectionError(
                message="connection lost", llm_provider="anthropic", model="claude"
            ) from transport
    except litellm.APIConnectionError:
        raise litellm.InternalServerError(message="overloaded", llm_provider="anthropic", model="claude")


@pytest.mark.asyncio
async def test_delivered_failure_sends_once(make_core: MakeCore, host: ScriptedHost) -> None:
    core: Final = make_core(
        model_list=[deployment("g", "a"), deployment("h", "b")],
        num_retries=2,
        fallbacks=[{"g": ["h"]}],
    )
    host.answer("openai/a", fresh(delivered_connection_lost))

    error: Final = await attempt(core, model="g", never_resend_delivered=True)

    assert isinstance(error, litellm.InternalServerError)
    assert len(host.calls_to("acompletion")) == 1
    assert host.deployments_called("acompletion") == ["a"]
    assert getattr(error, "suppressed_resend", None) is not None


def _mapped_over(cause: BaseException) -> litellm.APIConnectionError:
    """Single-hop mapped error, as `exception_type` raises it: bare raise, so the
    httpx evidence sits in `__context__`."""
    try:
        raise cause
    except Exception:
        try:
            raise litellm.APIConnectionError(message="wire failed", llm_provider="openai", model="gpt-4o")
        except litellm.APIConnectionError as mapped:
            return mapped


def _two_hop_mapped(cause: BaseException) -> litellm.InternalServerError:
    """Provider-then-mapped shape: provider error `from` httpx, mapped error bare."""
    try:
        try:
            raise cause
        except Exception as transport:
            raise litellm.APIConnectionError(
                message="connection lost", llm_provider="openai", model="gpt-4o"
            ) from transport
    except litellm.APIConnectionError:
        try:
            raise litellm.InternalServerError(message="boom", llm_provider="openai", model="gpt-4o")
        except litellm.InternalServerError as mapped:
            return mapped


def _raise(builder):
    """Scripted outcome that raises what the builder returns."""

    def outcome(**_request):
        raise builder()

    return outcome


_ErrorT = TypeVar("_ErrorT", bound=Exception)


def _with_origin(error: _ErrorT, status: int) -> _ErrorT:
    """Attach the provider-origin sidecar the way mapping does for real responses."""
    setattr(error, PROVIDER_ORIGIN_STATUS_ATTRIBUTE, status)
    return error


@pytest.mark.parametrize(
    "cause",
    [
        httpx.ConnectError("refused"),
        httpx.ConnectTimeout("connect timed out"),
        httpx.PoolTimeout("pool timed out"),
        httpx.ProxyError("proxy refused"),
        httpx.WriteTimeout("write timed out"),
        httpx.WriteError("write failed"),
        httpx.LocalProtocolError("local protocol"),
        httpx.UnsupportedProtocol("unsupported"),
    ],
)
def test_connect_write_phase_is_not_delivered(cause: httpx.TransportError) -> None:
    assert request_may_be_delivered(_mapped_over(cause)) is False
    assert request_may_be_delivered(_two_hop_mapped(cause)) is False


def test_bare_timeout_exception_is_delivered() -> None:
    assert request_may_be_delivered(httpx.TimeoutException("timed out")) is True


def test_unmapped_sdk_status_error_resends() -> None:
    import openai

    err = openai.APIStatusError(
        message="bad gateway",
        response=httpx.Response(502, request=_REQUEST),
        body=None,
    )
    assert request_may_be_delivered(err) is False


@pytest.mark.parametrize(
    "cause",
    [
        httpx.ReadError("closed", request=_REQUEST),
        httpx.RemoteProtocolError("peer closed", request=_REQUEST),
        httpx.ReadTimeout("read timed out"),
    ],
)
def test_read_phase_is_delivered(cause: httpx.TransportError) -> None:
    assert request_may_be_delivered(_mapped_over(cause)) is True
    assert request_may_be_delivered(_two_hop_mapped(cause)) is True


def test_real_response_is_a_known_outcome() -> None:
    response = httpx.Response(500, request=_REQUEST)
    assert request_may_be_delivered(httpx.HTTPStatusError("boom", request=_REQUEST, response=response)) is False


def test_no_evidence_defaults_to_delivered() -> None:
    assert request_may_be_delivered(litellm.APIConnectionError(message="?", llm_provider="x", model="y")) is True


def test_cycle_terminates() -> None:
    first: litellm.APIConnectionError = litellm.APIConnectionError(message="a", llm_provider="x", model="y")
    second: litellm.APIConnectionError = litellm.APIConnectionError(message="b", llm_provider="x", model="y")
    first.__context__ = second
    second.__context__ = first
    assert request_may_be_delivered(first) is True


def test_nearest_evidence_wins_over_stale_tail() -> None:
    """The hop's first failure is appended at the chain tail; the current attempt's
    evidence (nearest) decides, not the stale tail."""
    stale = httpx.ConnectError("old refused")
    current = httpx.ReadError("lost now", request=_REQUEST)
    current.__context__ = stale
    mapped = litellm.APIConnectionError(message="m", llm_provider="x", model="y")
    mapped.__context__ = current
    assert request_may_be_delivered(mapped) is True


def test_nearest_evidence_wins_over_stale_tail_reversed() -> None:
    """Same rule in the other direction: a current connect failure resends even
    when the stale tail shows a delivered read loss."""
    stale = httpx.ReadError("old loss", request=_REQUEST)
    current = httpx.ConnectError("refused now")
    current.__context__ = stale
    mapped = litellm.APIConnectionError(message="m", llm_provider="x", model="y")
    mapped.__context__ = current
    assert request_may_be_delivered(mapped) is False


def test_cycle_with_evidence_terminates() -> None:
    first = litellm.APIConnectionError(message="a", llm_provider="x", model="y")
    wire = httpx.ReadError("lost", request=_REQUEST)
    first.__context__ = wire
    wire.__context__ = first
    assert request_may_be_delivered(first) is True


def test_sidecar_marks_real_responses_resendable() -> None:
    err = _with_origin(litellm.InternalServerError(message="boom", llm_provider="x", model="y"), 500)
    assert should_suppress_resend(True, "acompletion", err) is False


def test_flag_off_never_suppresses() -> None:
    err = _two_hop_mapped(httpx.ReadError("lost", request=_REQUEST))
    assert should_suppress_resend(False, "acompletion", err) is False


def _server_error_with_response() -> litellm.InternalServerError:
    err = litellm.InternalServerError(
        message="boom",
        llm_provider="openai",
        model="gpt-4o",
        response=httpx.Response(500, request=_REQUEST),
    )
    return _with_origin(err, 500)


def _timeout_over(cause: httpx.TimeoutException) -> litellm.Timeout:
    try:
        raise cause
    except httpx.TimeoutException:
        try:
            raise litellm.Timeout(message="timed out", llm_provider="openai", model="gpt-4o")
        except litellm.Timeout as mapped:
            return mapped


def _connect_error_mapped() -> litellm.APIConnectionError:
    return _mapped_over(httpx.ConnectError("refused"))


def _unlisted_transport() -> litellm.APIConnectionError:
    try:
        raise RuntimeError("aiohttp-ish connector failure")
    except RuntimeError:
        try:
            raise litellm.APIConnectionError(message="wire failed", llm_provider="openai", model="gpt-4o")
        except litellm.APIConnectionError as mapped:
            return mapped


def _rate_limit_with_response() -> litellm.RateLimitError:
    err = litellm.RateLimitError(
        message="slow down",
        llm_provider="openai",
        model="gpt-4o",
        response=httpx.Response(429, request=_REQUEST),
    )
    return _with_origin(err, 429)


def _non_retryable_with_response(builder, status: int):
    def build():
        err = builder()
        err.response = httpx.Response(status, request=_REQUEST)
        return _with_origin(err, status)

    return build


@pytest.mark.parametrize(
    ("builder", "expected_calls", "stamped"),
    [
        (_server_error_with_response, 3, False),
        (lambda: _timeout_over(httpx.ConnectTimeout("c")), 3, False),
        (lambda: _timeout_over(httpx.PoolTimeout("p")), 3, False),
        (lambda: _timeout_over(httpx.WriteTimeout("w")), 3, False),
        (lambda: _timeout_over(httpx.ReadTimeout("r")), 1, True),
        (timeout, 1, True),
        (delivered_connection_lost, 1, True),
        (_connect_error_mapped, 3, False),
        (_non_retryable_with_response(context_window, 413), 1, False),
        (_non_retryable_with_response(content_policy, 400), 1, False),
        (_non_retryable_with_response(bad_request, 400), 1, False),
        (_rate_limit_with_response, 3, False),
        (_unlisted_transport, 1, True),
        (server_error, 1, True),
    ],
)
@pytest.mark.asyncio
async def test_flag_on_matrix(
    make_core: MakeCore, host: ScriptedHost, builder, expected_calls: int, stamped: bool
) -> None:
    core: Final = make_core(model_list=[deployment("g", "a")], num_retries=2)
    host.answer("openai/a", _raise(builder))

    error: Final = await attempt(core, model="g", never_resend_delivered=True)

    assert len(host.calls_to("acompletion")) == expected_calls
    reason = getattr(error, "suppressed_resend", None)
    assert (reason is not None) is stamped
    headers = getattr(error, "headers", None) or {}
    if stamped:
        assert reason == SUPPRESSED_RESEND_REASON
        assert headers.get(SUPPRESSED_RESEND_HEADER) == SUPPRESSED_RESEND_REASON
    else:
        assert SUPPRESSED_RESEND_HEADER not in headers


@pytest.mark.asyncio
async def test_pre_output_delivered_failure_suppresses_via_unary_path(
    make_core: MakeCore, host: ScriptedHost
) -> None:
    """Stage-1 coverage (filed here, not with stream recovery): a first-chunk
    read failure fails the attempt itself, so the unary gates suppress it."""
    from tests.unit.test_router.core.streaming_helpers import MESSAGES, chat_stream

    try:
        delivered_connection_lost()
    except litellm.InternalServerError as delivered:
        host.answer("openai/a", chat_stream(error=delivered))
    host.answer("openai/b", chat_stream("fallback full"))
    core: Final = make_core(
        model_list=[deployment("g", "a"), deployment("h", "b")],
        num_retries=2,
        fallbacks=[{"g": ["h"]}],
    )

    with pytest.raises(litellm.InternalServerError) as exc_info:
        await core.acompletion(model="a", messages=MESSAGES, stream=True, never_resend_delivered=True)

    assert host.deployments_called("acompletion") == ["a"]
    assert getattr(exc_info.value, "suppressed_resend", None) is not None
