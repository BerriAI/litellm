"""
The stream wrappers of the Rust router core: host-side objects around a streamed response.

Every attempt the Rust core runs that returns a stream is wrapped here before the core sees the
outcome, the way the Python router wraps each attempt's stream:

- a chat, image or generateContent stream has its first chunk read inside the attempt, so a stream that fails before
  any token fails the attempt and the core retries or falls back as for any error
- a chat, ``/v1/messages`` or Responses stream that fails later, before the caller received content,
  hands the failure back to the core: the core decides whether a same-group retry or a fallback takes
  over (``RouterCoreHandle.stream_policy`` / ``retry_stream`` / ``fallback_stream``), and the wrapper
  splices what that call returns into the stream the caller already holds

Each wrapper also reports its stream's outcome to the core when the stream ends, as litellm's stream
logging reports it to the Python router's callbacks: the attempt that returned the stream counted
only its request (the attempt answer is ``deferred``), so the success with the stream's final tokens,
or a failure the stream raised after it opened, is recorded then (``StreamAttempt.report_success`` /
``report_failure``). A stream closed before it ends reports nothing, except a speech stream, which
litellm logs as a success.

The wrappers decide nothing about routing: what may take over, the retry budget and every
deployment pick come from the core. They hold live Python iterators, frames and hidden params,
which is why they live in the host. Ported from the Python router's ``_acompletion_streaming_iterator``,
``_completion_streaming_iterator``, ``_aanthropic_messages_streaming_iterator`` and
``_aresponses_streaming_iterator``, without importing it.
"""

import asyncio
import concurrent.futures
import contextlib
import contextvars
import dataclasses
import functools
import itertools
import json
import queue
import threading
import time
import traceback
import weakref
from collections.abc import (
    AsyncGenerator,
    AsyncIterable,
    AsyncIterator,
    Awaitable,
    Callable,
    Coroutine,
    Generator,
    Iterable,
    Iterator,
    Mapping,
    Sequence,
)
from collections.abc import Set as AbstractSet
from datetime import datetime, timezone
from typing import (
    TYPE_CHECKING,
    Final,
    Generic,
    NoReturn,
    Protocol,
    TypeAlias,
    TypeVar,
    cast,  # noqa: TID251  # untyped stream iterators and provider chunk lists
    runtime_checkable,
)

import anyio
import httpx
from anyio.to_thread import run_sync
from openai import Stream as OpenAIStream
from openai.types.responses import ResponseFunctionWebSearch

import litellm
import litellm.exceptions as litellm_exceptions
from litellm._internal_context import resent_on
from litellm._logging import routed_request_correlation, verbose_router_logger
from litellm.exceptions import MidStreamFallbackError, is_stream_ttft_expiry
from litellm.files.types import FileContentStreamingResult
from litellm.google_genai.streaming_iterator import AsyncGoogleGenAIGenerateContentStreamingIterator
from litellm.images.streaming import AsyncImageStream, ImageStream
from litellm.integrations.custom_guardrail import is_guardrail_intervention
from litellm.litellm_core_utils.add_retry_fallback_headers import (
    add_retry_headers_to_response,
    get_hidden_params_dict,
    replace_complexity_router_headers,
)
from litellm.litellm_core_utils.asyncify import can_block_current_thread, handing_human_steps_to, run_async_function
from litellm.litellm_core_utils.core_helpers import (
    FinishEvidence,
    as_object_list,
    as_str_mapping,
    attribute_items,
    finish_evidence_of,
    stamp_litellm_bill_on_usage,
    without,
)
from litellm.litellm_core_utils.hidden_params import HIDDEN_PARAMS_ATTR, get_hidden_params, set_hidden_params
from litellm.litellm_core_utils.on_end_byte_stream import StreamClosedEarly, StreamCompleted, StreamEnd, StreamFailed
from litellm.litellm_core_utils.streaming_chunk_builder_utils import chunk_has_reported_usage
from litellm.litellm_core_utils.streaming_handler import CustomStreamWrapper
from litellm.litellm_core_utils.total_deadline import TotalDeadline, under_total_deadline
from litellm.llms.anthropic.chat.handler import ModelResponseIterator as AnthropicStreamIterator
from litellm.llms.anthropic.common_utils import anthropic_server_call_fields, is_signed_or_visible_thinking_block
from litellm.llms.anthropic.messages.native.utils import openai_chat_refusal_text
from litellm.llms.base_llm.base_model_iterator import BaseModelResponseIterator
from litellm.llms.custom_httpx.first_output_deadline import (
    FirstOutputDeadlinePassed,
    FirstOutputDue,
    call_due_by,
)
from litellm.llms.custom_httpx.stream_close import (
    AsyncStreamCleanup,
    AsyncStreamCloser,
    FirstOutputWatch,
    SupportsAclose,
    SupportsClose,
    SyncStreamCleanup,
    SyncStreamThatClosesItsResponse,
    aclose_if_supported,
    close_async_stream,
    close_if_supported,
)
from litellm.responses.streaming_iterator import BaseResponsesAPIStreamingIterator
from litellm.router_rust.invoke.slots import hold_slot_until_closed
from litellm.router_rust.surface.health import failure_already_logged, logged_call
from litellm.types.llms.openai import ResponsesAPIStreamEvents
from litellm.types.utils import CostBreakdown, ModelResponse, ModelResponseStream, Usage

if TYPE_CHECKING:
    from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLogging
    from litellm.redis.stores.router_pod_sessions import PodAttemptLease
    from litellm.router_python_host import PythonHost
    from litellm.router_rust.core import RustCore
    from litellm.router_utils.pre_call_checks.continuation_prefill_check import ContinuationOutput, ContinuedPartial
    from litellm.types.llms.openai import ResponseAPIUsage, ResponseIncompleteEvent, ResponsesAPIResponse

# A stream that never emits content or an error could grow a held-frame buffer without bound, so
# hitting either cap commits the stream instead.
MAX_BUFFERED_PRE_CONTENT_ANTHROPIC_CHUNKS: Final = 200
MAX_HELD_PRE_OUTPUT_RESPONSES_EVENTS: Final = 200
MAX_HELD_PRE_OUTPUT_CHAT_CHUNKS: Final = 200
_RESPONSES_EMPTY_ANNOUNCEMENT_EVENT_TYPES: Final = frozenset(
    {"response.output_item.added", "response.content_part.added", "response.reasoning_summary_part.added"}
)

_RESPONSES_FAILURE_EVENT_TYPES: Final = (ResponsesAPIStreamEvents.RESPONSE_FAILED, ResponsesAPIStreamEvents.ERROR)
_RESPONSES_TERMINAL_EVENT_TYPES: Final = (
    ResponsesAPIStreamEvents.RESPONSE_COMPLETED,
    ResponsesAPIStreamEvents.RESPONSE_INCOMPLETE,
    ResponsesAPIStreamEvents.RESPONSE_FAILED,
)

# The hidden params and headers a fallback's response carries, as dicts the proxy writes into.
_Prepared: TypeAlias = "tuple[dict[str, object], dict[str, object]]"
_RestT = TypeVar("_RestT", Iterator[object], AsyncIterator[object])


# --- the attempt a stream came from -------------------------------------------------------------


@dataclasses.dataclass(slots=True)
class StreamAttempt:
    """The attempt that returned a stream, and the core that can still recover it.

    ``request`` is the call's prepared request, the one every attempt of the call is built from;
    ``kwargs`` are this attempt's own kwargs. The origin fields are what the core reads to decide
    what may take over a failure of this stream.
    """

    core: "RustCore"
    op: str
    request: Mapping[str, object]
    kwargs: Mapping[str, object]
    group: str
    order: int | None
    depth: int
    level: int
    deployment_id: str | None
    attempted_retries: int
    committed_budget: int | None = None
    # The group a pre-routing hook selected for ``group``, which a fallback lookup keys on first.
    routed: str | None = None
    refused_ids: tuple[str, ...] = ()
    provider_refused_window: bool = False
    failover_excluded: tuple[str, ...] = ()
    # The fallback targets tried on the way to this stream. A dict target can carry an api key.
    attempted_targets: tuple[object, ...] = dataclasses.field(default=(), repr=False)
    # The params the dict targets on the way to this stream merged into the request.
    params: Mapping[str, object] | None = dataclasses.field(default=None, repr=False)
    slot: contextlib.ExitStack | None = None
    explain_failure: "Callable[[BaseException], tuple[str, str] | None] | None" = None
    # Set by the wrapper that reports the stream's outcome when it ends; the attempt's answer is then
    # deferred and counts only the request and the tokens read so far (``counted_tokens``).
    reports_outcome: bool = False
    # Whether the logging object had logged a failure when the wrapper took the stream: an earlier
    # attempt's failure puts this one's report under the fallback path's exits, the stream's own log
    # of its failure does not.
    failure_logged_before: frozenset[str] = frozenset()
    generic: bool = False
    counted_tokens: int = 0
    counted_cached_tokens: int = 0
    # The provider the walk that opened this stream first sent the caller's key to, for a recovery walk to keep.
    caller_key_origin: str | None = None
    # The sync call's total_timeout, which still decides whether a fallback starts after the call has returned.
    total_deadline: TotalDeadline | None = None
    # Made for an attempt on a ``litellm_agent/`` deployment, whose own stream recovers in its place.
    behind_an_agent: bool = False
    outcome_reported: bool = False
    # A text-completion stream's provider error before its first chunk counts nothing, as it does when
    # the client reads that chunk, so only the router's own first-output expiry is held against it.
    first_read_error_counts_nothing: bool = False
    # The background recording of the stream's failure, which a same-group retry waits for so it
    # picks with the failed deployment already cooled down.
    failure_recording: "asyncio.Task[None] | None" = None
    pod_lease: "PodAttemptLease | None" = None
    # The fallbacks that led to this stream, each logged with how the stream ended. ``None`` until a
    # wrapper that logs them takes the stream: the call then logs them itself, when the hop returns.
    fallback_hops: "tuple[Callable[[bool], Coroutine[object, object, None]], ...] | None" = None
    _release_slot: Callable[[], None] | None = None

    def hold_stream_slot(self, owner: object) -> None:
        if self.slot is not None:
            self._release_slot = weakref.finalize(owner, self.slot.pop_all().close)

    async def release_stream_resources(self) -> None:
        if self._release_slot is not None:
            self._release_slot()
        await self.aclose_pod_lease()

    def hold_pod_lease(self) -> None:
        if self.pod_lease is not None:
            self.pod_lease.transfer()

    def close_pod_lease(self) -> None:
        if self.pod_lease is not None:
            self.pod_lease.close()

    def release_tpm_hold(self) -> None:
        """Hands back the attempt's usage-based-routing-v2 tpm hold once its stream ends, however it ends."""
        from litellm.router_strategy.lowest_tpm_rpm_v2 import release_tpm_hold, tpm_hold_id

        try:
            selector: Final = self.core._prefetch_usage_selector(self.group, self.request)  # pyright: ignore[reportPrivateUsage]  # the attempt serves its own core
        except Exception:  # noqa: BLE001  # no selector, no hold
            return
        _ = release_tpm_hold(selector, tpm_hold_id(self.kwargs))

    async def aclose_pod_lease(self) -> None:
        if self.pod_lease is not None:
            with anyio.CancelScope(shield=True):
                await self.pod_lease.aclose()

    @property
    def model_group(self) -> str:
        return self.group

    def origin(self) -> Mapping[str, object]:
        return {
            "group": self.group,
            "order": self.order,
            "depth": self.depth,
            "level": self.level,
            "deployment_id": self.deployment_id,
            "attempted_retries": self.attempted_retries,
            "committed_budget": self.committed_budget,
            "routed": self.routed,
            "refused_ids": list(self.refused_ids),
            "provider_refused_window": self.provider_refused_window,
            "failover_excluded": list(self.failover_excluded),
            "attempted_targets": list(self.attempted_targets),
            "params": self.params,
        }

    def policy(self, trigger: BaseException | None = None) -> Mapping[str, object]:
        return self.core.stream_policy(self.request, self.origin(), trigger)

    def can_retry(self) -> bool:
        return self.policy().get("can_retry") is True

    def can_fall_back(self) -> bool:
        return self.policy().get("can_fall_back") is True

    def refusal_fallback_available(self) -> bool:
        return self.policy().get("refusal_fallback") is True

    def content_filter_fallback_available(self) -> bool:
        return self.policy().get("content_filter_fallback") is True

    def retry_budget(self, trigger: BaseException) -> tuple[int, bool]:
        policy: Final = self.policy(trigger)
        budget: Final = policy.get("retry_budget")
        return (budget if isinstance(budget, int) else 0), policy.get("policy_applies") is True

    def should_retry_status(self, status_code: int) -> bool:
        return bool(self.core._host.invoke("should_retry")(status_code))  # pyright: ignore[reportPrivateUsage, reportUnknownMemberType]  # the wrapper serves its own core's host

    async def fallback(self, trigger: BaseException, request: Mapping[str, object] | None = None) -> object:
        """The fallback walk for this stream's failure; raises when no fallback answers."""
        await self.release_stream_resources()
        return await self.core.recover_stream(
            "fallback",
            self.op,
            request or self.request,
            {**self.origin(), "resumes_output": request is not None},
            trigger,
            caller_key_origin=self.caller_key_origin,
        )

    def total_timeout_spent(self) -> bool:
        return self.total_deadline is not None and self.total_deadline.remaining() == 0

    def fallback_sync(self, trigger: BaseException) -> object:
        self.close_pod_lease()
        with under_total_deadline(self.total_deadline):
            return self.core.recover_stream_sync(
                "fallback", self.op, self.request, self.origin(), trigger, caller_key_origin=self.caller_key_origin
            )

    async def retry(self, trigger: BaseException) -> "tuple[object, int, int] | BaseException":
        """A same-group retry: the retried response with the retry count and budget, or the newest failure."""
        await self.release_stream_resources()
        retried: Final = await self.core.retry_stream(
            self.op,
            self.request,
            self.origin(),
            trigger,
            pod_scope=self.core.pod_scope(
                self.core.called_pod(self.deployment_id, self.kwargs, sync=False), sync=False
            ),
            caller_key_origin=self.caller_key_origin,
        )
        if len(retried) == 3:
            return retried
        failure, self.failover_excluded = retried
        return failure

    # -- the stream's outcome, reported once when it ends --------------------------------------

    def logged(self) -> dict[str, object]:  # mutable-ok: litellm's logging kwargs
        """The logging kwargs litellm's stream logging hands the outcome callbacks, for this attempt."""
        from litellm.constants import ROUTER_USAGE_COUNTED_TOKENS_METADATA_KEY

        kwargs: Final = self.kwargs
        metadata: Final = as_str_mapping(kwargs.get("litellm_metadata")) or as_str_mapping(kwargs.get("metadata")) or {}
        return {
            "call_type": self.op,
            "litellm_params": {
                "metadata": {**metadata, ROUTER_USAGE_COUNTED_TOKENS_METADATA_KEY: self.counted_tokens},
                "model_info": kwargs.get("model_info") or {},
                "api_base": kwargs.get("api_base"),
                "client_side_timeout": kwargs.get("client_side_timeout"),
                "client_side_stream_ttft_timeout": kwargs.get("client_side_stream_ttft_timeout"),
                "stream_ttft_timeout": kwargs.get("stream_ttft_timeout"),
                "timeout": kwargs.get("timeout"),
                **({"cooldown_time": kwargs["cooldown_time"]} if "cooldown_time" in kwargs else {}),
            },
        }

    def failure_logged(self, error: BaseException) -> dict[str, object]:  # mutable-ok: litellm's logging kwargs
        return {**logged_call(self.op, self.kwargs), **self.logged(), "exception": provider_error(error)}

    def _callbacks(self, *, sync: bool) -> Mapping[str, bool]:
        """The outcome callbacks that run for this attempt when its stream ends."""
        return self.core.outcome_callbacks(self.kwargs, sync=sync)

    def take_outcome(self) -> None:
        """The wrapper reports this attempt's outcome when its stream ends."""
        self.reports_outcome = True
        self.failure_logged_before = frozenset(
            event for event in ("async_failure", "sync_failure") if failure_already_logged(self.kwargs, event)
        )

    def _claim(self) -> bool:
        if not self.reports_outcome or self.outcome_reported:
            return False
        self.outcome_reported = True
        return True

    def take_fallbacks(self, *hops: Callable[[bool], Coroutine[object, object, None]]) -> None:
        """The wrapper logs the fallbacks that led to this stream, and these of them, when it ends."""
        self.fallback_hops = (*(self.fallback_hops or ()), *hops)

    async def log_fallbacks(self, *, succeeded: bool) -> None:
        hops: Final = self.fallback_hops or ()
        if hops:
            self.fallback_hops = ()
        for hop in hops:
            await hop(succeeded)

    def log_fallbacks_sync(self, *, succeeded: bool) -> None:
        if self.fallback_hops:
            run_async_function(self.log_fallbacks, succeeded=succeeded)

    def __del__(self) -> None:
        if not self.fallback_hops:
            return
        try:
            _ = asyncio.get_running_loop()
        except RuntimeError:
            self.log_fallbacks_sync(succeeded=True)
            return
        _ = _record_in_background(self.log_fallbacks(succeeded=True))

    def report_success(self, total_tokens: int, last: object = None, cache_read: int | None = None) -> None:
        """The stream ended: count its success and the tokens the attempt did not count, and re-pin
        the session on ``last``, the stream's final item (``deployment_callback_on_success``), in the
        background."""
        from litellm.router_utils.pre_call_checks.io_token_rate_limit_check import cache_read_tokens

        if self._claim():
            logged: Final = {**self.logged(), "standard_logging_object": {"total_tokens": total_tokens}}
            cached: Final = max(
                0, (cache_read_tokens({}, last) if cache_read is None else cache_read) - self.counted_cached_tokens
            )
            _record_in_background(
                self.core.report_stream_success(logged, last, self._callbacks(sync=False), cached_tokens=cached)
            )

    def _exempt(self, error: BaseException, event: str) -> bool:
        """A failure after an earlier attempt's logged one takes the fallback path's exits, read from
        the logging object as the wrapper took the stream: the stream's own failure log marks the same
        object before this runs."""
        return event in self.failure_logged_before and self.core.blocked_failure_exempt(
            provider_error(error), self.kwargs, self.generic
        )

    def report_failure(self, error: BaseException) -> None:
        """The stream failed after it opened: count the failure, cool down by the rules and count one
        more request (``async_deployment_callback_on_failure``), in the background."""
        if self._claim() and not self._exempt(error, "async_failure"):
            self.failure_recording = _record_in_background(
                self.core.report_stream_failure(
                    self.failure_logged(error), self._callbacks(sync=False), sent=self.request
                )
            )

    async def failure_recorded(self) -> None:
        """Wait for the stream's failure to be recorded, if one is being recorded."""
        recording: Final = self.failure_recording
        if recording is not None and not recording.done():
            _ = await asyncio.wait({recording})

    def report_first_chunk_failure(self, error: BaseException) -> None:
        """The stream failed before its attempt returned it. ``_dispatch_stream_failure`` logs that in
        a task of its own, so the record reads the error as the router left it by then, with its
        routing note when no real suspension came first. The attempt checked the logging object."""
        if self.first_read_error_counts_nothing and not is_stream_ttft_expiry(error):
            return
        self.failure_recording = _record_in_background(
            self.core.report_stream_failure(self.failure_logged(error), self._callbacks(sync=False), sent=self.request)
        )

    def report_success_sync(self) -> None:
        """A sync stream ended: a sync call's success callback counts the success alone."""
        if self._claim():
            _record_now(lambda: self.core.report_stream_success_sync(self.logged(), self._callbacks(sync=True)))

    def report_failure_sync(self, error: BaseException) -> None:
        """A sync stream failed after it opened: counted and cooled down, with no request counted."""
        if self._claim() and not self._exempt(error, "sync_failure"):
            logged: Final = self.failure_logged(error)
            _record_now(
                lambda: self.core.report_stream_failure_sync(logged, self._callbacks(sync=True), sent=self.request)
            )


# --- reporting a stream's outcome ---------------------------------------------------------------

# The background recordings still running, held so none is collected before it finishes.
_RECORDINGS: Final[set["asyncio.Task[None]"]] = set()  # mutable-ok: tasks leave it when they finish


def provider_error(error: BaseException) -> BaseException:
    """The provider's own error, which the failure rules classify, rather than the router's envelope."""
    if isinstance(error, MidStreamFallbackError) and error.original_exception is not None:
        return error.original_exception
    return error


def _record_in_background(recording: Coroutine[object, None, object]) -> "asyncio.Task[None]":
    """Run a recording through the core's async cache driver without holding up the stream, as litellm
    schedules its stream logging."""

    async def run() -> None:
        try:
            _ = await recording
        except Exception as error:  # noqa: BLE001  # a recording never fails the stream
            verbose_router_logger.warning("a stream's outcome was not recorded: %s", error)

    task: Final = asyncio.get_running_loop().create_task(run())
    _RECORDINGS.add(task)
    task.add_done_callback(_RECORDINGS.discard)
    return task


def _record_now(recording: Callable[[], object]) -> None:
    try:
        _ = recording()
    except Exception as error:  # noqa: BLE001  # see _record_in_background
        verbose_router_logger.warning("a stream's outcome was not recorded: %s", error)


_ItemT = TypeVar("_ItemT")
_StepT = TypeVar("_StepT")


async def _anext_before(
    items: AsyncIterator[_ItemT],
    deadline: float,
    expired: Callable[[], MidStreamFallbackError],
    watch: FirstOutputWatch,
) -> _ItemT:
    """``items``' next item, or the router's expiry once ``deadline`` passes first. Any other error, a
    provider's own ``TimeoutError`` included, propagates unchanged."""
    scope: Final = anyio.CancelScope(deadline=deadline)
    with watch.read(scope), scope:
        return await items.__anext__()
    raise expired()


async def _until_first_output(
    items: AsyncIterator[_ItemT],
    deadline: float,
    has_output: Callable[[_ItemT], bool],
    expired: Callable[[], MidStreamFallbackError],
) -> AsyncGenerator[_ItemT, None]:
    watch: Final = FirstOutputWatch()
    while True:
        if deadline - anyio.current_time() <= 0:
            raise expired()
        try:
            item = await _anext_before(items, deadline, expired, watch)
        except StopAsyncIteration:
            return
        yield item
        if watch.arrived or has_output(item):
            async for following in items:
                yield following
            return


async def _areported(
    attempt: StreamAttempt,
    items: AsyncIterable[_ItemT],
    total_tokens: Callable[[object], int],
    observe: Callable[[object], None] | None = None,
    *,
    fails_before_first_item: bool = True,
    cache_read_tokens: Callable[[object], int] | None = None,
) -> AsyncGenerator[_ItemT, None]:
    """``items``, reporting the attempt's stream once they end: a success with the tokens
    ``total_tokens`` reads off the last item, or the failure they raise, unless they raise it before
    their first item and ``fails_before_first_item`` is off. Closed early, nothing is reported. The
    wrapper marks the attempt (``reports_outcome``) when it wraps the stream, before the attempt
    answers."""
    last: object = None  # rebind-ok: the newest item
    started = False  # rebind-ok: whether an item came
    try:
        async for item in items:
            last = item
            started = True
            if observe is not None:
                observe(item)
            yield item
    except Exception as error:
        if started or fails_before_first_item:
            attempt.report_failure(error)
        else:
            attempt.outcome_reported = True  # rebind-ok: a stream that never opened counts nothing
        raise
    finally:
        attempt.release_tpm_hold()
    attempt.report_success(total_tokens(last), last, None if cache_read_tokens is None else cache_read_tokens(last))


def _reported(attempt: StreamAttempt, items: Iterable[_ItemT]) -> Generator[_ItemT, None, None]:
    """``_areported`` for a sync stream, whose success counts no tokens."""
    try:
        yield from items
    except Exception as error:
        attempt.report_failure_sync(error)
        raise
    attempt.report_success_sync()


def _alogging_fallbacks(
    attempt: StreamAttempt, items: AsyncGenerator[_ItemT, None], is_error: Callable[[_ItemT], bool] | None = None
) -> AsyncGenerator[_ItemT, None]:
    """``items``, logging the fallbacks that led to the stream once it ends: failed when it raises or
    sends the caller an ``is_error`` event, successful when it finishes or its reader leaves."""
    attempt.take_fallbacks()

    async def logged() -> AsyncGenerator[_ItemT, None]:
        try:
            async for item in items:
                if is_error is not None and attempt.fallback_hops and is_error(item):
                    await attempt.log_fallbacks(succeeded=False)
                yield item
        except Exception:
            with anyio.CancelScope(shield=True):
                await attempt.log_fallbacks(succeeded=False)
            raise
        finally:
            with anyio.CancelScope(shield=True):
                try:
                    await items.aclose()
                finally:
                    await attempt.log_fallbacks(succeeded=True)

    return logged()


def _logging_fallbacks(attempt: StreamAttempt, items: Generator[_ItemT, None, None]) -> Generator[_ItemT, None, None]:
    """``_alogging_fallbacks`` for a sync stream."""
    attempt.take_fallbacks()

    def logged() -> Generator[_ItemT, None, None]:
        try:
            yield from items
        except Exception:
            attempt.log_fallbacks_sync(succeeded=False)
            raise
        finally:
            attempt.log_fallbacks_sync(succeeded=True)

    return logged()


def _usage_total_tokens(usage: object) -> int:
    mapping: Final = as_str_mapping(usage)
    tokens: Final[object] = mapping.get("total_tokens") if mapping is not None else getattr(usage, "total_tokens", None)
    return tokens if isinstance(tokens, int) and not isinstance(tokens, bool) and tokens > 0 else 0


def _first_usage_with_tokens(*usages: object) -> object:
    return next((usage for usage in usages if _usage_total_tokens(usage)), None)


def _usage_cache_read_tokens(usage: object) -> int:
    from litellm.router_utils.pre_call_checks.io_token_rate_limit_check import cache_read_tokens

    return cache_read_tokens({}, {"usage": usage})


def _logged_cache_read_tokens(logged: object) -> int:
    from litellm.router_utils.pre_call_checks.io_token_rate_limit_check import cache_read_tokens

    return cache_read_tokens({"standard_logging_object": logged}, None)


def _chat_usage(last: object) -> object:
    """The usage of a finished chat stream: its usage chunk's, else the final usage its last
    chunk's hidden params carry once the stream assembled its response."""
    return _first_usage_with_tokens(getattr(last, "usage", None), (get_hidden_params(last) or {}).get("usage"))


def _chat_total_tokens(last: object) -> int:
    return _usage_total_tokens(_chat_usage(last))


def _chat_cache_read_tokens(last: object) -> int:
    return _usage_cache_read_tokens(_chat_usage(last))


def _responses_usage(last: object, source: object) -> object:
    """The usage of a finished Responses stream: its terminal event's response usage."""
    return _first_usage_with_tokens(
        *(
            getattr(getattr(event, "response", None), "usage", None)
            for event in (last, getattr(source, "completed_response", None))
        )
    )


def _responses_total_tokens(last: object, source: object) -> int:
    return _usage_total_tokens(_responses_usage(last, source))


class _AnthropicStreamUsage:
    """The usage a ``/v1/messages`` stream reports in its frames, as litellm logs it: the prompt's input,
    cache-read and cache-write tokens on ``message_start`` (a ``message_delta`` may restate them), and the
    cumulative output tokens on each ``message_delta``. A frame split across byte chunks is read once its
    line completes."""

    __slots__ = ("_open_line", "_output", "_prompt")

    def __init__(self) -> None:
        self._open_line = b""
        self._prompt: dict[str, int] = {}  # mutable-ok: the newest count per prompt field
        self._output = 0

    def observe(self, chunk: object) -> None:
        if not isinstance(chunk, (bytes, bytearray)):
            return
        *lines, self._open_line = (self._open_line + bytes(chunk)).split(b"\n")
        for line in lines:
            if line.startswith(b"data:") and b'"usage"' in line:
                self._read(line[len(b"data:") :])

    def _read(self, payload: bytes) -> None:
        try:
            event: Final[object] = json.loads(payload)  # pyright: ignore[reportAny]  # plain JSON
        except (ValueError, RecursionError):
            return
        frame: Final = as_str_mapping(event) or {}
        kind: Final = frame.get("type")
        usage: Final = as_str_mapping(
            (as_str_mapping(frame.get("message")) or {}).get("usage") if kind == "message_start" else frame.get("usage")
        )
        if usage is None or kind not in ("message_start", "message_delta"):
            return
        for field in ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens"):
            count = usage.get(field)
            if isinstance(count, int) and not isinstance(count, bool):
                self._prompt[field] = count
        output: Final = usage.get("output_tokens")
        if isinstance(output, int) and not isinstance(output, bool):
            self._output = output

    def total_tokens(self, _last: object = None) -> int:
        return sum(self._prompt.values()) + self._output

    def cache_read_tokens(self, _last: object = None) -> int:
        return self._prompt.get("cache_read_input_tokens", 0)


# --- the first chunk ----------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True, slots=True)
class _FirstChunk(Generic[_RestT]):
    """The chunk an attempt already read off a stream (None: the provider closed it empty), the chunks
    without model output it held before that one, and the iterator they were read from, which carries on
    after them."""

    chunk: object
    rest: _RestT
    held: tuple[object, ...] = ()


def _mid_stream_retry_trigger(error: MidStreamFallbackError) -> Exception:
    """The provider's own error, which is what the retry policy and the retry rules classify."""
    return error.original_exception if error.original_exception is not None else error


def _chat_chunk_is_output(chunk: object) -> bool:
    delta: Final = _first_choice_delta(chunk)
    return (
        _delta_has_any(delta, _FIRST_OUTPUT_DELTA_KEYS)
        or any(is_signed_or_visible_thinking_block(block) for block in attribute_items(delta, "thinking_blocks"))
        or any(_is_visible_or_signed_reasoning_detail(detail) for detail in attribute_items(delta, "reasoning_details"))
        or bool(anthropic_server_call_fields(delta))
        or openai_chat_refusal_text(delta) is not None
    )


def _chat_chunk_is_content_filtered(chunk: object) -> bool:
    """Whether the chunk ends the first choice the way ``_Driver._blocked`` reads a whole response."""
    return any(
        getattr(choice, "index", None) == 0 and getattr(choice, "finish_reason", None) == "content_filter"
        for choice in _chunk_choices(chunk)
    )


def _chat_chunk_ends_preamble(chunk: object) -> bool:
    return _chat_chunk_is_output(chunk) or _chat_chunk_is_content_filtered(chunk)


def _first_output_ends(attempt: StreamAttempt) -> Callable[[object], bool]:
    """What ends a chat attempt's wait for its first output: model output, or the ``content_filter`` finish a
    fallback would answer. Without that fallback the wait reads on, so the stream is handed over read to its end."""
    return _chat_chunk_ends_preamble if attempt.content_filter_fallback_available() else _chat_chunk_is_output


def _is_visible_or_signed_reasoning_detail(detail: object) -> bool:
    fields: Final = as_str_mapping(detail)
    return fields is not None and bool(fields.get("text") or fields.get("summary") or fields.get("signature"))


async def _aread_until(
    rest: AsyncIterator[object], is_first: Callable[[object], bool]
) -> _FirstChunk[AsyncIterator[object]]:
    held: tuple[object, ...] = ()  # rebind-ok: the chunks before the first one, in order
    while True:
        try:
            chunk: object = await rest.__anext__()
        except StopAsyncIteration:
            return _FirstChunk(chunk=None, rest=rest, held=held)
        if is_first(chunk) or len(held) + 1 >= MAX_HELD_PRE_OUTPUT_CHAT_CHUNKS:
            return _FirstChunk(chunk=chunk, rest=rest, held=held)
        held = (*held, chunk)


async def _aread_first_chunk(
    stream: AsyncIterable[object],
    deadline: float | None = None,
    expired: Callable[[], MidStreamFallbackError] | None = None,
    is_first_output: Callable[[object], bool] = _chat_chunk_is_output,
) -> _FirstChunk[AsyncIterator[object]]:
    """Read the first chunk while the attempt still holds the request, so a stream that fails before
    any token fails the attempt. Under a first-output deadline, the chunks without model output before it
    are held too, so a stream that misses the deadline fails the attempt before the client sees any of
    them. Iterates the way ``async for`` does: one ``__aiter__`` call, then ``__anext__`` on what it
    returned."""
    timed: Final = deadline is not None and expired is not None
    rest: Final = (
        _until_first_output(stream.__aiter__(), deadline, is_first_output, expired)
        if deadline is not None and expired is not None
        else stream.__aiter__()
    )
    try:
        return await _aread_until(rest, is_first_output if timed else lambda _chunk: True)
    except MidStreamFallbackError as e:
        raise _mid_stream_retry_trigger(e) from e


def _read_first_chunk(stream: CustomStreamWrapper) -> _FirstChunk[Iterator[object]]:
    rest: Final = iter(stream)
    try:
        return _FirstChunk(chunk=next(rest), rest=rest)
    except StopIteration:
        return _FirstChunk(chunk=None, rest=rest)
    except MidStreamFallbackError as e:
        raise _mid_stream_retry_trigger(e) from e


def _read_until(rest: Iterator[object], is_first: Callable[[object], bool]) -> _FirstChunk[Iterator[object]]:
    held: tuple[object, ...] = ()  # rebind-ok: the chunks before the first one, in order
    while True:
        try:
            chunk: object = next(rest)
        except StopIteration:
            return _FirstChunk(chunk=None, rest=rest, held=held)
        if is_first(chunk) or len(held) + 1 >= MAX_HELD_PRE_OUTPUT_CHAT_CHUNKS:
            return _FirstChunk(chunk=chunk, rest=rest, held=held)
        held = (*held, chunk)


class _FirstOutputReadAbandoned(BaseException):
    pass


def _settle(done: concurrent.futures.Future[_ItemT], step: Callable[[], _ItemT]) -> None:
    try:
        value: Final = step()
    except BaseException as error:  # noqa: BLE001  # handed to the thread waiting on the step, which raises it
        done.set_exception(error)
        return
    done.set_result(value)


def _restarting_the_deadline_after(step: Callable[[], _StepT], due: FirstOutputDue) -> _StepT:
    try:
        return step()
    finally:
        due.restart()


# A signal that arrives just before a blocking wait does not wake it, so its handler only runs once the wait times out
_LONGEST_WAIT_DEAF_TO_CTRL_C: Final = 1.0


def _next_wake_before(
    wakes: "queue.SimpleQueue[Callable[[], None] | None]", due: FirstOutputDue
) -> Callable[[], None] | None:
    while True:
        try:
            return wakes.get(timeout=min(_LONGEST_WAIT_DEAF_TO_CTRL_C, max(0.0, due.at - time.monotonic())))
        except queue.Empty:
            if time.monotonic() >= due.at:
                return None


def _call_before(
    call: Callable[[], _ItemT], due: FirstOutputDue, close_late: Callable[[_ItemT | None], None]
) -> _ItemT:
    if due.at - time.monotonic() <= 0:
        due.cut()
        close_late(None)
        raise _FirstOutputReadAbandoned
    answer: Final[concurrent.futures.Future[_ItemT]] = concurrent.futures.Future()
    wakes: Final = queue.SimpleQueue[Callable[[], None] | None]()
    abandoned: Final[concurrent.futures.Future[None]] = concurrent.futures.Future()
    caller_can_wait_for_a_human: Final = can_block_current_thread()

    def on_the_callers_thread(step: Callable[[], _StepT]) -> _StepT:
        done: Final[concurrent.futures.Future[_StepT]] = concurrent.futures.Future()
        abandoned.add_done_callback(lambda _abandoned: done.cancel())
        wakes.put(functools.partial(_settle, done, functools.partial(_restarting_the_deadline_after, step, due)))
        try:
            _ = done.exception()
        except concurrent.futures.CancelledError:
            raise FirstOutputDeadlinePassed("The first output deadline passed before a human could be asked") from None
        return done.result()

    def answer_the_caller() -> None:
        try:
            value: Final = (
                handing_human_steps_to(on_the_callers_thread, call) if caller_can_wait_for_a_human else call()
            )
        except BaseException as error:  # noqa: BLE001  # handed to the waiting thread, which raises it
            if answer.set_running_or_notify_cancel():
                answer.set_exception(error)
            else:
                close_late(None)
            return
        if answer.set_running_or_notify_cancel():
            answer.set_result(value)
        else:
            close_late(value)

    def read() -> None:
        try:
            answer_the_caller()
        finally:
            wakes.put(None)

    try:
        threading.Thread(target=contextvars.copy_context().run, args=(read,), daemon=True).start()
        for wake in iter(functools.partial(_next_wake_before, wakes, due), None):
            wake()
        if answer.cancel() or (answer.exception() is not None and time.monotonic() >= due.at):
            raise _FirstOutputReadAbandoned
    except BaseException:
        abandoned.set_result(None)
        due.cut()
        raise
    return answer.result()


def _source_response(source: object) -> httpx.Response | None:
    match source:
        case OpenAIStream():
            return source.response
        case AnthropicStreamIterator():
            return source.response
        case BaseModelResponseIterator():
            return source.http_response
        case SyncStreamThatClosesItsResponse():
            return source.response
        case _:
            return None


@dataclasses.dataclass(frozen=True, slots=True)
class _FirstOutputGate:
    source: Iterator[object]
    due: FirstOutputDue
    stream: CustomStreamWrapper

    def __next__(self) -> object:
        return _call_before(lambda: next(self.source), self.due, lambda _late: self.stream.close())

    def close(self) -> None:
        close_if_supported(self.source)


def _read_through_gate(
    stream: CustomStreamWrapper, due: FirstOutputDue, is_first_output: Callable[[object], bool]
) -> _FirstChunk[Iterator[object]]:
    def fetch() -> None:
        call_due_by(due, stream.fetch_sync_stream)

    if stream.completion_stream is None and stream.make_call is not None:  # pyright: ignore[reportUnknownMemberType]  # untyped attributes
        _call_before(fetch, due, lambda _late: stream.close())
    source: Final = cast("object", stream.completion_stream)  # cast-ok: an untyped attribute
    if not isinstance(source, Iterator):
        return _read_until(iter(stream), is_first_output)
    chunks: Final = cast("Iterator[object]", source)  # cast-ok: a provider's chunks
    response: Final = _source_response(chunks)
    if response is not None:
        due.record(response)
    gate: Final = _FirstOutputGate(chunks, due, stream)
    stream.completion_stream = gate  # rebind-ok: the stream reads its provider through the deadline
    taken: Final = _read_until(iter(stream), is_first_output)
    if stream.completion_stream is gate:
        stream.completion_stream = source  # rebind-ok: output arrived, so the provider is read directly again
    return taken


def _read_first_output_sync(
    attempt: StreamAttempt, stream: CustomStreamWrapper, first_output: "SyncFirstOutputDeadline"
) -> _FirstChunk[Iterator[object]]:
    try:
        return _read_through_gate(stream, first_output.due, _first_output_ends(attempt))
    except _FirstOutputReadAbandoned:
        raise _mid_stream_retry_trigger(
            _first_output_expiry_logged(
                attempt,
                first_output.seconds,
                lambda timeout: _log_first_output_miss_sync(
                    attempt, stream.logging_obj, stream.partial_response(), timeout
                ),
            )
        ) from None
    except MidStreamFallbackError as e:
        raise _mid_stream_retry_trigger(e) from e


def _generator_read_from_first_output_sync(
    attempt: StreamAttempt, chunks: Generator[object, None, None], first_output: "SyncFirstOutputDeadline"
) -> Iterator[object]:
    due: Final = first_output.due
    try:
        taken: Final = _call_before(
            lambda: _call_logging_its_miss_once(attempt, due, lambda: _read_until(chunks, _chat_chunk_is_output)),
            due,
            lambda _late: chunks.close(),
        )
    except _FirstOutputReadAbandoned:
        raise first_output_expiry_sync(attempt, FirstOutputMissed(first_output)) from None
    return _ChunksAfterFirstOutput(chunks=chunks, replayed=_chunks_with_first(chunks, taken))


@dataclasses.dataclass(frozen=True, slots=True)
class _ChunksAfterFirstOutput:
    chunks: Generator[object, None, None]
    replayed: Iterator[object]

    def __iter__(self) -> Iterator[object]:
        return self

    def __next__(self) -> object:
        return next(self.replayed)

    def close(self) -> None:
        try:
            close_if_supported(self.replayed)
        finally:
            self.chunks.close()


def _chunks_with_first(model_response: Iterable[object], taken: _FirstChunk[Iterator[object]]) -> Iterator[object]:
    yield from taken.held
    if taken.chunk is None:
        return
    yield taken.chunk
    yield from taken.rest


async def _achunks_with_first(
    model_response: AsyncIterable[object], taken: _FirstChunk[AsyncIterator[object]]
) -> AsyncIterator[object]:
    for held_chunk in taken.held:
        yield held_chunk
    if taken.chunk is None:
        return
    yield taken.chunk
    async for item in taken.rest:
        yield item


# --- shared helpers -----------------------------------------------------------------------------


_CONTENT_DELTA_KEYS: Final = (
    "content",
    "tool_calls",
    "function_call",
    "reasoning_content",
    "reasoning_details",
    "thinking_blocks",
    "reasoning_items",
    "audio",
    "images",
    "annotations",
    "refusal",
)


_FIRST_OUTPUT_DELTA_KEYS: Final = tuple(
    key for key in _CONTENT_DELTA_KEYS if key not in ("thinking_blocks", "reasoning_details")
)


def _delta_has_any(delta: object, keys: tuple[str, ...]) -> bool:
    get: Final[object] = getattr(delta, "get", None)
    if not callable(get):
        return False
    for key in keys:
        value: object = get(key)
        if value:
            return True
    return False


def _delta_has_content(delta: object) -> bool:
    return _delta_has_any(delta, _CONTENT_DELTA_KEYS)


def _first_choice_delta(chunk: object) -> object:
    choices: Final[object] = getattr(chunk, "choices", None)
    if not isinstance(choices, Sequence) or not choices:
        return None
    return getattr(choices[0], "delta", None)  # pyright: ignore[reportUnknownArgumentType]  # a chunk choice


def _chunk_choices(chunk: object) -> Sequence[object]:
    choices: Final[object] = getattr(chunk, "choices", None)
    return choices if isinstance(choices, Sequence) else ()  # pyright: ignore[reportUnknownVariableType]  # a chunk's choices


def _choice_shows_output(choice: object) -> bool:
    return _delta_has_content(getattr(choice, "delta", None)) or bool(getattr(choice, "finish_reason", None))


def _stream_chunks_have_generated_content(chunks: Sequence[object]) -> bool:
    return any(_choice_shows_output(choice) for choice in itertools.chain.from_iterable(map(_chunk_choices, chunks)))


def _raise_original_mid_stream_error(e: MidStreamFallbackError) -> NoReturn:
    """Surface the provider error the stream wrapper carried instead of the internal MidStreamFallbackError."""
    if e.original_exception is not None:
        raise e.original_exception from e
    raise e


def _raise_a_guardrail_block(retried: BaseException, trigger: Exception) -> None:
    """A guardrail's block of a retry is its answer to the caller, so no fallback gets to replace it."""
    if retried is not trigger and isinstance(retried, Exception) and is_guardrail_intervention(retried):
        raise retried


def _raise_fallback_failure(error: Exception) -> NoReturn:
    """What a stream's recovery ends on: the error the fallback's own stream raised, or the failure
    a walk that served nothing was handed; never the internal MidStreamFallbackError."""
    if isinstance(error, MidStreamFallbackError) and error.original_exception is not None:
        raise error.original_exception from error
    raise error


def _walk_outcome(error: Exception, trigger_message: str | None) -> str:
    from litellm.litellm_core_utils.routing_common_utils import carries_fallback_failure

    if not isinstance(error, MidStreamFallbackError) or error.original_exception is None or trigger_message is None:
        return ""
    if not error.message.startswith(trigger_message):
        return ""
    outcome: Final = error.message[len(trigger_message) :]
    return outcome if carries_fallback_failure(outcome) else ""


def _client_failure_message(primary_message: str, outcome: str) -> str:
    from litellm._logging import redact_internal_details_from_client_message

    return "".join(map(redact_internal_details_from_client_message, (primary_message, outcome)))


def _failure_message(
    attempt: StreamAttempt, error: Exception, surfaced: BaseException, trigger_message: str | None
) -> str | None:
    if attempt.explain_failure is not None:
        explained: Final = attempt.explain_failure(surfaced)
        return _client_failure_message(*explained) if explained is not None else None
    outcome: Final = _walk_outcome(error, trigger_message)
    surfaced_message: Final[object] = getattr(surfaced, "message", None)
    if not outcome or not isinstance(surfaced_message, str):
        return None
    return _client_failure_message(surfaced_message, outcome)


def _raise_stream_failure(
    attempt: StreamAttempt, error: Exception, before_content: bool, trigger_message: str | None = None
) -> NoReturn:
    surfaced: Final = provider_error(error)
    message: Final = _failure_message(attempt, error, surfaced, trigger_message) if before_content else None
    if message is not None and hasattr(surfaced, "message"):
        surfaced.message = message  # pyright: ignore[reportAttributeAccessIssue]  # checked above
    if surfaced is error:
        raise error
    raise surfaced from error


def _stream_pre_content_error(error: Exception, model: str, llm_provider: str = "anthropic") -> MidStreamFallbackError:
    """The envelope the fallback chain judges a failure by when the client has received no content yet."""
    return MidStreamFallbackError(
        message=str(error),
        model=model,
        llm_provider=llm_provider,
        original_exception=error,
        is_pre_first_chunk=True,
    )


def _context_window_stream_fallback_error(
    error: "MidStreamFallbackError | litellm_exceptions.ContextWindowExceededError",
    model: object,
    llm_provider: str,
    has_output: bool,
) -> MidStreamFallbackError:
    if isinstance(error, litellm_exceptions.ContextWindowExceededError):
        if has_output:
            raise error
        return _stream_pre_content_error(error, model if isinstance(model, str) else "", llm_provider)
    if isinstance(error.original_exception, litellm_exceptions.ContextWindowExceededError) and (
        has_output or error.generated_content or error.emitted_disqualifying_content
    ):
        raise error.original_exception
    return error


class _FilteredBeforeOutputError(MidStreamFallbackError):
    """A stream the provider blocked before any output, with the chunks it ended on, which the client still
    gets when no fallback answers, followed by the rest of that stream, whose end logs what the provider billed
    through the attempt's own copy of the logging object, which a fallback has since taken over."""

    blocked_chunks: tuple[object, ...] = ()
    blocked_stream: CustomStreamWrapper | None = None
    blocked_logging: "LiteLLMLogging | None" = None


def _content_filter_stream_error(
    attempt: StreamAttempt,
    model_response: CustomStreamWrapper,
    blocked: _FirstChunk[_RestT],
    blocked_logging: "LiteLLMLogging",
    trailing: tuple[object, ...] = (),
) -> _FilteredBeforeOutputError:
    llm_provider: Final = model_response.custom_llm_provider or ""
    error: Final = _FilteredBeforeOutputError(
        message="Response output was blocked.",
        model=attempt.group,
        llm_provider=llm_provider,
        original_exception=litellm_exceptions.ContentPolicyViolationError(
            message="Response output was blocked.", model=attempt.group, llm_provider=llm_provider
        ),
        is_pre_first_chunk=True,
    )
    error.blocked_chunks = (*blocked.held, blocked.chunk, *trailing)
    error.blocked_stream = model_response
    error.blocked_logging = blocked_logging
    return error


def _unanswered_block(
    error: MidStreamFallbackError, fallback_response: object, fallback_error: Exception
) -> _FilteredBeforeOutputError:
    """The blocked stream no fallback opened a stream to answer, else the fallback's failure raises."""
    if isinstance(error, _FilteredBeforeOutputError) and fallback_response is None:
        return error
    _raise_fallback_failure(fallback_error)


async def _ablocked_ending(
    error: MidStreamFallbackError, fallback_response: object, fallback_error: Exception
) -> AsyncIterator[object]:
    blocked: Final = _unanswered_block(error, fallback_response, fallback_error)
    for chunk in blocked.blocked_chunks:
        yield chunk
    stream: Final = blocked.blocked_stream
    if stream is not None and blocked.blocked_logging is not None:
        stream.logging_obj = blocked.blocked_logging
        async for chunk in stream:
            yield chunk


def _blocked_ending(
    error: MidStreamFallbackError, fallback_response: object, fallback_error: Exception
) -> Iterator[object]:
    blocked: Final = _unanswered_block(error, fallback_response, fallback_error)
    yield from blocked.blocked_chunks
    stream: Final = blocked.blocked_stream
    if stream is not None and blocked.blocked_logging is not None:
        stream.logging_obj = blocked.blocked_logging
        yield from stream


def _close_unless_it_may_end_the_stream(error: MidStreamFallbackError, close: Callable[[], None]) -> None:
    """A blocked stream stays open while its fallback runs, since it ends the response when that fallback fails."""
    if not isinstance(error, _FilteredBeforeOutputError):
        close()


def _blocked_stream_logging_apart(
    error: MidStreamFallbackError, fallback_response: object
) -> CustomStreamWrapper | None:
    """The blocked stream, logging as its own attempt, when the fallback that answers logs through another logging
    object (an SDK call), so its own log is the only one that carries what the blocked provider billed. Attempts
    of a proxy request share one, and the fallback's log carries it."""
    if not isinstance(error, _FilteredBeforeOutputError) or error.blocked_stream is None:
        return None
    if (
        fallback_response is None
        or error.blocked_logging is None
        or getattr(fallback_response, "logging_obj", None) is error.blocked_stream.logging_obj
    ):
        return None
    stream: Final = error.blocked_stream
    stream.logging_obj = error.blocked_logging
    return stream


async def _alog_blocked_stream_apart(error: MidStreamFallbackError, fallback_response: object) -> None:
    stream: Final = _blocked_stream_logging_apart(error, fallback_response)
    if stream is not None:
        with contextlib.suppress(Exception):
            async for _ in stream:
                pass


async def _alog_blocked_stream_apart_on_close(error: MidStreamFallbackError, fallback_response: object) -> None:
    """``_alog_blocked_stream_apart`` that also runs once the caller closed or cancelled the fallback's answer,
    bounded as the proxy's read of a stream after its client disconnected is."""
    from litellm.constants import CHAT_COMPLETIONS_DETACHED_STREAM_DRAIN_TIMEOUT_SECONDS

    with anyio.move_on_after(CHAT_COMPLETIONS_DETACHED_STREAM_DRAIN_TIMEOUT_SECONDS, shield=True):
        await _alog_blocked_stream_apart(error, fallback_response)


def _log_blocked_stream_apart(error: MidStreamFallbackError, fallback_response: object) -> None:
    stream: Final = _blocked_stream_logging_apart(error, fallback_response)
    if stream is not None:
        with contextlib.suppress(Exception):
            for _ in stream:
                pass


def _is_filtered_before_output(chunk: object) -> bool:
    return _chat_chunk_is_content_filtered(chunk) and not _chat_chunk_is_output(chunk)


def _owes_a_usage_chunk(model_response: CustomStreamWrapper) -> bool:
    """Whether the next read is the usage chunk an async stream sends after its finish, which comes before the
    read that ends the stream and logs it. A sync stream logs its end on that same read."""
    return model_response.send_stream_usage and not model_response.sent_stream_usage


async def _aread_trailing_usage(model_response: CustomStreamWrapper, rest: AsyncIterator[object]) -> tuple[object, ...]:
    if _owes_a_usage_chunk(model_response):
        with contextlib.suppress(Exception):
            usage_chunk: Final = await anext(rest, None)
            return () if usage_chunk is None else (usage_chunk,)
    return ()


def _owe_blocked_attempt(model_response: CustomStreamWrapper) -> None:
    """What the provider billed for a stream it blocked is owed by the attempt that answers instead, the way a
    blocked whole response is."""
    blocked: Final = model_response.partial_response()
    served: Final = model_response.logging_obj.served_round(blocked) if blocked is not None else None
    model_response.logging_obj.record_served_rounds_for_failure(() if served is None else (served,))


async def _achat_chunks(
    attempt: StreamAttempt, model_response: CustomStreamWrapper, first_chunk: _FirstChunk[AsyncIterator[object]]
) -> AsyncIterator[object]:
    """The attempt's chunks. Where a fallback would answer a content-filtered response, the chunks before the
    first output are held, so a stream the provider filters before any output fails over as that response does."""
    chunks: Final = _achunks_with_first(model_response, first_chunk)
    if not attempt.content_filter_fallback_available():
        async for item in chunks:
            yield item
        return
    taken: Final = await _aread_until(chunks, _chat_chunk_ends_preamble)
    if _is_filtered_before_output(taken.chunk):
        trailing: Final = await _aread_trailing_usage(model_response, taken.rest)
        blocked_logging: Final = model_response.logging_obj.attempt_scoped_copy()
        _owe_blocked_attempt(model_response)
        raise _content_filter_stream_error(attempt, model_response, taken, blocked_logging, trailing)
    async for item in _achunks_with_first(model_response, taken):
        yield item


def _chat_chunks(
    attempt: StreamAttempt, model_response: CustomStreamWrapper, first_chunk: _FirstChunk[Iterator[object]]
) -> Iterator[object]:
    chunks: Final = _chunks_with_first(model_response, first_chunk)
    if not attempt.content_filter_fallback_available():
        yield from chunks
        return
    taken: Final = _read_until(chunks, _chat_chunk_ends_preamble)
    if _is_filtered_before_output(taken.chunk):
        blocked_logging: Final = model_response.logging_obj.attempt_scoped_copy()
        _owe_blocked_attempt(model_response)
        raise _content_filter_stream_error(attempt, model_response, taken, blocked_logging)
    yield from _chunks_with_first(model_response, taken)


_ERRORS_WITH_THEIR_OWN_FALLBACK_LIST: Final = (
    litellm_exceptions.ContextWindowExceededError,
    litellm_exceptions.ContentPolicyViolationError,
)


def _is_context_window(error: "MidStreamFallbackError | litellm_exceptions.ContextWindowExceededError") -> bool:
    return isinstance(error, litellm_exceptions.ContextWindowExceededError) or isinstance(
        error.original_exception, litellm_exceptions.ContextWindowExceededError
    )


def _fallback_trigger(e: MidStreamFallbackError, unwrapped: tuple[type[Exception], ...]) -> Exception:
    """The error the fallback walk dispatches on: the provider's own for the kinds with a list of their own."""
    return e.original_exception if isinstance(e.original_exception, unwrapped) else e


def _prepare_fallback_hidden_params(
    fallback_response: object,
) -> _Prepared:
    fallback_hidden_params: Final = get_hidden_params_dict(fallback_response)
    fallback_headers: Final = fallback_hidden_params.get("additional_headers")
    if not isinstance(fallback_headers, dict):
        return fallback_hidden_params, {}
    return fallback_hidden_params, cast("dict[str, object]", fallback_headers)  # cast-ok: a dict of headers


def _apply_fallback_hidden_params_to_item(
    fallback_item: object,
    prepared_fallback_hidden_params: _Prepared,
) -> None:
    if fallback_item is None or not hasattr(fallback_item, HIDDEN_PARAMS_ATTR):
        return
    fallback_hidden_params, fallback_headers = prepared_fallback_hidden_params
    item_hidden_params: Final = get_hidden_params_dict(fallback_item)
    item_headers: object = item_hidden_params.get("additional_headers")  # rebind-ok: replaced when not a dict
    if not isinstance(item_headers, dict):
        item_headers = {}  # rebind-ok: rebound as the stream advances
    set_hidden_params(
        fallback_item,
        {
            **item_hidden_params,
            **fallback_hidden_params,
            "response_cost": item_hidden_params.get("response_cost"),
            "additional_headers": {**cast("dict[str, object]", item_headers), **fallback_headers},  # cast-ok: checked
        },
    )


def _combine_fallback_item_usage(fallback_item: object, complete_response_object_usage: Usage | None) -> None:
    if fallback_item and isinstance(fallback_item, ModelResponseStream) and hasattr(fallback_item, "usage"):
        _combine_fallback_usage(fallback_item, complete_response_object_usage)


def _combine_fallback_usage(fallback_item: ModelResponseStream, complete_response_object_usage: Usage | None) -> None:
    """Merge partial-stream usage with fallback-stream usage on the chunk. A usage given as a plain
    dict comes out all-zero: ``combine_usage_objects`` reads token counts as attributes."""
    from litellm.cost.realtime.calculator import BaseTokenUsageProcessor

    usage: Final = cast("Usage | None", getattr(fallback_item, "usage", None))  # cast-ok: a chunk's usage
    usage_objects: Final = [usage] if usage is not None else []
    if complete_response_object_usage is not None:
        usage_objects.append(complete_response_object_usage)
    fallback_item.usage = BaseTokenUsageProcessor.combine_usage_objects(usage_objects=usage_objects)  # pyright: ignore[reportAttributeAccessIssue]  # usage is not a declared chunk field  # rebind-ok: the Python router rewrites the chunk's usage in place


# --- mid-stream continuation --------------------------------------------------------------------

CONTINUATION_FLAG: Final = "enable_mid_stream_fallback_continuation"
NO_FLAG: Final = object()
# The routing-body key naming the deployments a continuation may not land on (``continuation_deployments``).
CONTINUATION_EXCLUDED_IDS: Final = "continuation_excluded_ids"


def continuation_flag(value: object) -> bool:
    """``_is_flag_enabled``: True, or a string ``str_to_bool`` reads as True."""
    from litellm.secret_managers.main import str_to_bool

    return value is True or (isinstance(value, str) and str_to_bool(value) is True)


def register_continuation_prefill_check(host: "PythonHost") -> None:
    """``_register_continuation_prefill_check``: process-global on purpose, as in the Python router."""
    from litellm.router_utils.pre_call_checks.continuation_prefill_check import ContinuationPrefillDeploymentCheck

    host.callbacks.add_litellm_callback(ContinuationPrefillDeploymentCheck())


def continuation_routing(core: "RustCore", request: Mapping[str, object]) -> Mapping[str, object]:
    """The routing fields of a continuation request: the deployments that cannot continue it, which the
    core leaves out of selection the way ``continuation_deployments`` filters the healthy list."""
    from litellm.litellm_core_utils.routing_common_utils import MID_STREAM_CONTINUATION_KWARG
    from litellm.router_utils.pre_call_checks.continuation_prefill_check import (
        MID_STREAM_CONTINUATION_MARKER,
        deployment_can_continue,
    )

    if request.get(MID_STREAM_CONTINUATION_KWARG) is not MID_STREAM_CONTINUATION_MARKER:
        return {}
    registry: Final = core.registry()
    excluded: Final = [
        deployment.model_info.id
        for record_id in _record_ids(registry.all())
        if (deployment := registry.deployment(str(record_id))) is not None
        and not deployment_can_continue(deployment.model_dump(exclude_none=True))
    ]
    return {"body": {CONTINUATION_EXCLUDED_IDS: excluded}}


def _record_id(record: Mapping[str, object]) -> object:
    model_info: Final = record.get("model_info")
    return model_info.get("id") if isinstance(model_info, Mapping) else None  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]  # a plain record


def _record_ids(records: Iterable[Mapping[str, object]]) -> Iterator[object]:
    return (_record_id(record) for record in records)


def _record_model_names(records: Iterable[Mapping[str, object]]) -> AbstractSet[object]:
    return {record.get("model_name") for record in records}


def _names_deployment_that_cannot_continue(core: "RustCore", target: object) -> bool:
    from litellm.router_utils.fallback_event_handlers import fallback_target_name
    from litellm.router_utils.pre_call_checks.continuation_prefill_check import deployment_can_continue

    name: Final = fallback_target_name(target)
    registry: Final = core.registry()
    model_names: Final = _record_model_names(registry.all())
    if name is None or name in model_names or not registry.has_deployment(name):
        return False
    deployment: Final = registry.deployment(name)
    return deployment is not None and not deployment_can_continue(deployment.model_dump(exclude_none=True))


def _mid_stream_continuation_eligible(
    attempt: StreamAttempt, e: MidStreamFallbackError, cut_deployment_id: object
) -> bool:
    """``_mid_stream_continuation_eligible``: whether a stream that broke after plain assistant text may
    continue via prefill."""
    from litellm.integrations.custom_guardrail import CustomGuardrail
    from litellm.router_utils.fallback_event_handlers import (
        continuation_fallback_targets,
        fallback_lookup_groups,
        fallback_target_overrides_request_params,
    )
    from litellm.router_utils.pre_call_checks.continuation_prefill_check import constrains_continuation
    from litellm.types.guardrails import GuardrailEventHooks

    core: Final = attempt.core
    if not core.enable_mid_stream_fallback_continuation:
        return False
    if not e.generated_content or e.emitted_disqualifying_content:
        return False
    if isinstance(e.original_exception, litellm_exceptions.ContentPolicyViolationError):
        return False
    if isinstance(cut_deployment_id, str) and not core.registry().has_deployment(cut_deployment_id):
        return False
    if constrains_continuation(_params_sent_to_deployment(attempt, cut_deployment_id)):
        return False
    request: Final = attempt.request
    requested_group: Final = request.get("model")
    lookup_groups: Final = fallback_lookup_groups(
        request, requested_group if isinstance(requested_group, str) else None
    )
    targets: Final = continuation_fallback_targets(
        request.get("fallbacks", core.settings().fallbacks),  # pyright: ignore[reportUnknownMemberType, reportUnknownArgumentType]  # the request's list replaces the router's
        lookup_groups,
    )
    if any(fallback_target_overrides_request_params(target) for target in targets):
        return False
    if any(_names_deployment_that_cannot_continue(core, target) for target in targets):
        return False
    return not any(
        isinstance(callback, CustomGuardrail)
        and callback._event_hook_is_event_type(  # pyright: ignore[reportPrivateUsage]  # the only check of a guardrail's hooks
            GuardrailEventHooks.post_call
        )
        for callback in core._host.callback_list("callbacks")  # pyright: ignore[reportPrivateUsage, reportArgumentType]  # the core's own host; read as getattr(litellm, name)
    )


def _extend_trailing_text_block(blocks: Sequence[Mapping[str, object]], text: str) -> Sequence[Mapping[str, object]]:
    """Continue the last text block in place so the prefill reads as the text the caller already received."""
    last: Final = blocks[-1] if blocks else None
    if last is not None and last.get("type") == "text" and isinstance(last_text := last.get("text"), str):
        return [*blocks[:-1], {**last, "text": f"{last_text}{text}"}]
    return [*blocks, {"type": "text", "text": text}]


def _build_completion_continuation_input(
    messages: Sequence[Mapping[str, object]], generated_content: str
) -> Sequence[Mapping[str, object]] | None:
    """The partial output as an assistant prefill, or a trailing ``prefix: True`` assistant turn extended in
    place. None when the request ends in a plain assistant turn, in a prefill turn whose content this cannot
    extend, or when the cut came mid-echo of the prefill."""
    from pydantic import TypeAdapter, ValidationError

    from litellm.router_utils.pre_call_checks.continuation_prefill_check import continued_text

    last: Final = messages[-1] if messages else None
    if last is None or last.get("role") != "assistant":
        return [*messages, {"role": "assistant", "content": generated_content, "prefix": True}]
    if last.get("prefix") is not True:
        return None
    new_text: Final = continued_text(last, generated_content)
    if new_text is None:
        return None
    content: Final = last.get("content")
    if content is None or isinstance(content, str):
        return [*messages[:-1], {**last, "content": f"{content or ''}{new_text}", "prefix": True}]
    try:
        blocks: Final = TypeAdapter(list[dict[str, object]]).validate_python(content)
    except ValidationError:
        return None
    return [*messages[:-1], {**last, "content": _extend_trailing_text_block(blocks, new_text), "prefix": True}]


def _price_cut_partial(cut_stream: CustomStreamWrapper, partial_response: object) -> "ContinuedPartial | None":
    """Price the cut stream's partial, plus any partial it inherited, before a fallback can reuse its logging."""
    from litellm.cost.realtime.calculator import BaseTokenUsageProcessor
    from litellm.router_utils.pre_call_checks.continuation_prefill_check import ContinuedPartial

    cut_logging: Final = cut_stream.logging_obj
    partial_usage: Final = getattr(partial_response, "usage", None)
    if partial_response is None or not isinstance(partial_usage, Usage):
        return None
    details: Final = cut_logging.model_call_details
    inherited_usage: Final = details.get("continued_partial_usage")
    inherited_cost: Final = details.get("continued_partial_cost")
    inherited_id: Final = details.get("continued_response_id")
    priced_partial: Final = partial_response.model_copy(  # pyright: ignore[reportAttributeAccessIssue, reportUnknownMemberType, reportUnknownVariableType]  # a ModelResponse
        update={"model": cut_stream.model} if cut_stream.model else {}  # pyright: ignore[reportUnknownMemberType]  # untyped attribute
    )
    priced_partial._hidden_params = without(  # pyright: ignore[reportUnknownMemberType]  # no public accessor
        get_hidden_params_dict(partial_response), "response_cost"
    )
    return ContinuedPartial(
        usage=BaseTokenUsageProcessor.combine_usage_objects(
            usage_objects=[partial_usage, inherited_usage] if isinstance(inherited_usage, Usage) else [partial_usage]
        ),
        response_cost=(cut_logging.response_cost_calculator(result=priced_partial) or 0.0)  # pyright: ignore[reportUnknownArgumentType]  # a ModelResponse
        + (inherited_cost if isinstance(inherited_cost, float) else 0.0),
        response_id=inherited_id if isinstance(inherited_id, str) else str(getattr(partial_response, "id", "")),
    )


def _carry_partial_spend_to_fallback(fallback_response: object, cut_partial: "ContinuedPartial | None") -> None:
    """Bill what the cut legs consumed on the continuation's success log."""
    from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLogging

    fallback_logging: Final = getattr(fallback_response, "logging_obj", None)
    if cut_partial is None or not isinstance(fallback_logging, LiteLLMLogging):
        return
    fallback_logging.record_continued_partial(
        usage=cut_partial.usage,  # pyright: ignore[reportUnknownMemberType, reportUnknownArgumentType]  # a Usage
        response_cost=cut_partial.response_cost,
        response_id=cut_partial.response_id,
    )


@dataclasses.dataclass(frozen=True, slots=True)
class _Continuation:
    """What a chat continuation sends the fallback and splices back."""

    request: Mapping[str, object]
    output: "ContinuationOutput"
    partial: "ContinuedPartial | None"
    usage: Usage | None


async def _chat_continuation(
    attempt: StreamAttempt, e: MidStreamFallbackError, model_response: CustomStreamWrapper
) -> _Continuation:
    """The request a fallback continues a chat stream from, once it broke after content. Raises the
    provider's error when the continuation is declined or the output ceiling is spent."""
    from litellm.constants import MID_STREAM_FAILURE_LOG_WAIT_SECONDS
    from litellm.litellm_core_utils.routing_common_utils import MID_STREAM_CONTINUATION_KWARG
    from litellm.main import (
        stream_chunk_builder,  # pyright: ignore[reportUnknownVariableType]  # untyped chunk list argument
    )
    from litellm.router_utils.pre_call_checks.continuation_prefill_check import (
        MID_STREAM_CONTINUATION_MARKER,
        ContinuationOutput,
        continuation_output_ceilings,
    )

    request: Final = attempt.request
    raw_messages: Final = request.get("messages")
    messages: Final = cast("list[Mapping[str, object]]", raw_messages or [])  # cast-ok: chat messages
    complete: Final = stream_chunk_builder(chunks=model_response.chunks, messages=messages)  # pyright: ignore[reportUnknownArgumentType]  # provider chunk list
    usage: Final = cast("Usage | None", getattr(complete, "usage", None))  # cast-ok: a built response's usage
    continuation_messages: Final = _build_completion_continuation_input(messages, e.generated_content)
    output: Final = (
        ContinuationOutput(
            e.generated_content,
            continuation_messages[-1],
            str(request.get("model") or ""),
            complete,
            checks_post_call_rules=request.get(MID_STREAM_CONTINUATION_KWARG) is not MID_STREAM_CONTINUATION_MARKER,
        )
        if continuation_messages is not None
        else None
    )
    partial: Final = _price_cut_partial(model_response, complete) if output is not None else None
    if partial is not None:
        model_response.logging_obj.mark_stash_billed_by_continuation()
    emitted_tokens: Final = int(getattr(usage, "completion_tokens", 0) or 0)
    reduced: Final = continuation_output_ceilings(request, emitted_tokens)
    if reduced is None or continuation_messages is None or output is None:
        _raise_original_mid_stream_error(e)
    await model_response.wait_for_failure_logging(timeout=MID_STREAM_FAILURE_LOG_WAIT_SECONDS)
    return _Continuation(
        request={
            **request,
            **reduced,
            "messages": continuation_messages,
            MID_STREAM_CONTINUATION_KWARG: MID_STREAM_CONTINUATION_MARKER,
        },
        output=output,
        partial=partial,
        usage=usage,
    )


# --- chat completions ---------------------------------------------------------------------------


class FallbackAwareStreamWrapper(CustomStreamWrapper):
    """A chat stream built around the attempt the core picked first, which repoints itself when a
    fallback takes over."""

    fallback_headers_adopted: bool = False
    _source_stream: CustomStreamWrapper
    _served_stream: CustomStreamWrapper | None = None
    _own_chunks: list[ModelResponseStream]  # mutable-ok: the parent's chunks type, appended to
    _own_model: object
    _own_custom_llm_provider: str | None
    _own_messages: object

    @property
    def finish_evidence(self) -> FinishEvidence:
        served: Final = self._served_stream
        return served.finish_evidence if served is not None else self._source_stream.finish_evidence

    @property
    def chunks(self) -> list[ModelResponseStream]:  # pyright: ignore[reportIncompatibleVariableOverride]  # delegates to adopted fallback stream  # mutable-ok: same list type as the parent's chunks
        served: Final = self._served_stream
        return served.chunks if served is not None else self._own_chunks

    @chunks.setter
    def chunks(self, value: list[ModelResponseStream]) -> None:  # pyright: ignore[reportIncompatibleVariableOverride]  # the parent's plain attribute  # mutable-ok: same list type as the parent's chunks
        self._own_chunks = value

    @property
    def model(self) -> object:  # pyright: ignore[reportIncompatibleVariableOverride]  # delegates to adopted fallback stream
        served: Final = self._served_stream
        return served.model if served is not None else self._own_model  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]  # the parent leaves model untyped

    @model.setter
    def model(self, value: object) -> None:
        self._own_model = value

    @property
    def custom_llm_provider(self) -> str | None:  # pyright: ignore[reportIncompatibleVariableOverride]  # delegates to adopted fallback stream
        served: Final = self._served_stream
        return served.custom_llm_provider if served is not None else self._own_custom_llm_provider

    @custom_llm_provider.setter
    def custom_llm_provider(self, value: str | None) -> None:
        self._own_custom_llm_provider = value

    @property
    def messages(self) -> object:  # pyright: ignore[reportIncompatibleVariableOverride]  # delegates to adopted fallback stream
        served: Final = self._served_stream
        return served.messages if served is not None else self._own_messages

    @messages.setter
    def messages(self, value: object) -> None:
        self._own_messages = value

    def adopt_fallback_response_headers(
        self,
        fallback_response: object,
        prepared_fallback_hidden_params: _Prepared,
    ) -> None:
        """Repoint this wrapper at the deployment that served the stream. Replaces rather than merges,
        so the failed attempt's request id, counters, ``model_id`` and ``api_base`` cannot leak."""
        self._response_headers = getattr(fallback_response, "_response_headers", None)
        fallback_hidden_params, fallback_headers = prepared_fallback_hidden_params
        if fallback_hidden_params:
            self._hidden_params = {**fallback_hidden_params, "additional_headers": dict(fallback_headers)}
            self._base_hidden_params = {**self._hidden_params, "response_cost": None}
        if isinstance(fallback_response, CustomStreamWrapper) and fallback_response is not self:
            self._served_stream = fallback_response
        self.fallback_headers_adopted = True

    def adopt_final_response_cost(self, served_stream: object) -> None:
        served_hidden_params: Final = get_hidden_params(served_stream) or {}
        if "response_cost" not in served_hidden_params:
            return
        served_cost: Final = served_hidden_params["response_cost"]
        carried_cost: Final = (
            0.0 if isinstance(served_stream, FallbackAwareStreamWrapper) else _continued_partial_cost(served_stream)
        )
        self._hidden_params["response_cost"] = (
            served_cost + carried_cost if isinstance(served_cost, (int, float)) else served_cost
        )


def _continued_partial_cost(stream: object) -> float:
    logging_obj: Final = _stream_logging(stream)
    partial_cost: Final = (
        logging_obj.model_call_details.get("continued_partial_cost") if logging_obj is not None else None
    )
    return partial_cost if isinstance(partial_cost, float) else 0.0


def _adopt_final_response_cost(wrapper_ref: "weakref.ref[FallbackAwareStreamWrapper]", served_stream: object) -> None:
    adopting_wrapper: Final = wrapper_ref()
    if adopting_wrapper is not None:
        adopting_wrapper.adopt_final_response_cost(served_stream)


def _adopt_fallback_response_headers(
    wrapper_ref: "weakref.ref[FallbackAwareStreamWrapper]", fallback_response: object
) -> _Prepared:
    prepared: Final = _prepare_fallback_hidden_params(fallback_response)
    adopting_wrapper: Final = wrapper_ref()
    if adopting_wrapper is not None:
        adopting_wrapper.adopt_fallback_response_headers(fallback_response, prepared)
    return prepared


def _chat_wrapper_init(
    wrapper: FallbackAwareStreamWrapper, stream: object, model_response: CustomStreamWrapper
) -> None:
    CustomStreamWrapper.__init__(  # pyright: ignore[reportUnknownMemberType]  # the base constructor is untyped
        wrapper,
        completion_stream=stream,
        model=model_response.model,  # pyright: ignore[reportUnknownMemberType]  # an untyped attribute
        custom_llm_provider=model_response.custom_llm_provider,
        logging_obj=model_response.logging_obj,
        _response_headers=getattr(model_response, "_response_headers", None),
    )
    inner_chunks: Final[object] = getattr(model_response, "chunks", None)
    if isinstance(inner_chunks, list):
        chunk_list: Final = cast("list[ModelResponseStream]", inner_chunks)  # cast-ok: the inner stream's chunks
        wrapper.chunks = chunk_list  # rebind-ok: initializes the wrapper being built
    hidden_params: Final = get_hidden_params(model_response)
    if hidden_params is not None:
        wrapper._hidden_params = dict(hidden_params)  # pyright: ignore[reportPrivateUsage]  # the wrapper's own field  # rebind-ok: initializes the wrapper being built


class _AsyncChatStream(FallbackAwareStreamWrapper):
    def __init__(  # pyright: ignore[reportMissingSuperCall]  # _chat_wrapper_init calls it
        self,
        generator: AsyncGenerator[object, None],
        model_response: CustomStreamWrapper,
        attempt: StreamAttempt,
        close_attempt: Callable[[], Awaitable[None]],
    ) -> None:
        _chat_wrapper_init(self, generator, model_response)
        self._source_stream = model_response
        self._async_generator: Final = generator
        self._attempt: Final = attempt
        self._close_attempt: Final = close_attempt
        self._closer: Final = AsyncStreamCloser()

    def arm_disconnect_drain(self) -> None:
        super().arm_disconnect_drain()
        self._source_stream.arm_disconnect_drain()

    def disconnect_drain_target(self) -> CustomStreamWrapper | None:
        return None if self.fallback_headers_adopted else self._source_stream.disconnect_drain_target()

    def report_disconnect_drain(self, last: object, error: Exception | None = None) -> None:
        if error is not None:
            self._attempt.report_failure(error)
        else:
            # a drain that began after the last chunk was returned reaches the end without an item,
            # and one stopped early has only the usage its partial spend was billed on
            usage: Final = _first_usage_with_tokens(_chat_usage(last), self._source_stream.final_usage())
            logged: Final = self._source_stream.logging_obj.model_call_details.get("standard_logging_object")
            if usage is None:
                self._attempt.report_success(_usage_total_tokens(logged), last, _logged_cache_read_tokens(logged))
            else:
                self._attempt.report_success(_usage_total_tokens(usage), last, _usage_cache_read_tokens(usage))

    def close(self) -> None:
        if self._attempt.pod_lease is None:
            super().close()
        else:
            try:
                close_async_stream(self.aclose)
            finally:
                self._restore_consumer_correlation_context(guarded=True)

    async def aclose(self) -> None:
        if self._attempt.pod_lease is None:
            await self._close_stream()
        else:
            try:
                await self._closer.aclose(self._close_stream)
            finally:
                self._restore_consumer_correlation_context(guarded=True)

    async def _close_stream(self) -> None:
        try:
            await super().aclose()
        finally:
            with anyio.CancelScope(shield=True):
                await self._close_attempt()

    def __aiter__(self) -> "_AsyncChatStream":  # pyright: ignore[reportIncompatibleMethodOverride]  # iterates the generator
        return self

    async def __anext__(self) -> object:  # pyright: ignore[reportIncompatibleMethodOverride]  # yields what the stream yields
        return await self._async_generator.__anext__()


class _SyncChatStream(FallbackAwareStreamWrapper):
    def __init__(  # pyright: ignore[reportMissingSuperCall]  # _chat_wrapper_init calls it
        self, generator: Generator[object, None, None], model_response: CustomStreamWrapper, attempt: StreamAttempt
    ) -> None:
        _chat_wrapper_init(self, generator, model_response)
        self._source_stream = model_response
        self.chunks = []  # the sync twin keeps no inner chunk list
        hidden_params: Final = get_hidden_params(model_response)
        if hidden_params is not None:
            self._hidden_params = dict(hidden_params)
        self._sync_generator: Final = generator
        self._attempt: Final = attempt

    def close(self) -> None:
        try:
            self._close_sources()
        finally:
            self._attempt.close_pod_lease()

    def _close_sources(self) -> None:
        try:
            super().close()
        finally:
            self._source_stream.close()

    async def aclose(self) -> None:
        if self._attempt.pod_lease is None:
            await super().aclose()
        else:
            try:
                self._close_sources()
            finally:
                await self._attempt.aclose_pod_lease()

    def __iter__(self) -> "_SyncChatStream":  # pyright: ignore[reportIncompatibleMethodOverride]  # iterates the generator
        return self

    def __next__(self) -> object:  # pyright: ignore[reportIncompatibleMethodOverride]  # yields what the stream yields
        return next(self._sync_generator)


def _chat_has_output(model_response: CustomStreamWrapper) -> bool:
    return bool(getattr(model_response, "response_uptil_now", "")) or _stream_chunks_have_generated_content(
        model_response.chunks
    )


def wrap_chat_stream(  # noqa: C901  # one function per Python wrapper it ports
    attempt: StreamAttempt,
    model_response: CustomStreamWrapper,
    first_chunk: _FirstChunk[AsyncIterator[object]],
    held_slot: contextlib.ExitStack | None = None,
) -> FallbackAwareStreamWrapper:
    """``_acompletion_streaming_iterator``: a mid-stream error before content falls back through the core;
    after content, the provider's error is raised. ``held_slot`` (the deployment's max_parallel_requests
    slot) is released when the stream is exhausted, closed, or falls back."""
    slot: Final = held_slot if held_slot is not None else contextlib.ExitStack()
    attempt.take_outcome()

    async def close_model_response() -> None:
        if not hasattr(model_response, "aclose"):
            return
        try:
            await model_response.aclose()
        except BaseException as e:  # noqa: BLE001  # closing is best-effort
            verbose_router_logger.debug("stream_with_fallbacks: error closing model_response: %s", e)

    async def close_attempt() -> None:
        try:
            await close_model_response()
        finally:
            slot.close()
            attempt.release_tpm_hold()
            await attempt.aclose_pod_lease()

    async def stream_with_fallbacks() -> AsyncGenerator[object, None]:
        fallback_response: object = None  # rebind-ok: tracked for cleanup
        try:
            async for item in _areported(
                attempt,
                _achat_chunks(attempt, model_response, first_chunk),
                _chat_total_tokens,
                cache_read_tokens=_chat_cache_read_tokens,
            ):
                yield item
            _adopt_final_response_cost(wrapper_ref, model_response)
        except (MidStreamFallbackError, litellm_exceptions.ContextWindowExceededError) as stream_error:
            e: Final = (
                _context_window_stream_fallback_error(
                    stream_error,
                    getattr(model_response, "model", ""),
                    model_response.custom_llm_provider or "",
                    _chat_has_output(model_response),
                )
                if _is_context_window(stream_error)
                else cast("MidStreamFallbackError", stream_error)  # cast-ok: not a context window error
            )
            with anyio.CancelScope(shield=True):
                if not isinstance(e, _FilteredBeforeOutputError):
                    await close_model_response()
                slot.close()
            if attempt.behind_an_agent:
                raise e
            committed: Final = bool(
                not e.is_pre_first_chunk
                and (e.generated_content or _stream_chunks_have_generated_content(model_response.chunks))
            )
            cut_deployment_id: Final = (get_hidden_params(model_response) or {}).get("model_id")
            if committed and not _mid_stream_continuation_eligible(attempt, e, cut_deployment_id):
                _raise_original_mid_stream_error(e)
            trigger: Final = _fallback_trigger(e, _ERRORS_WITH_THEIR_OWN_FALLBACK_LIST)
            try:
                continuation: Final = await _chat_continuation(attempt, e, model_response) if committed else None
                fallback_response = await attempt.fallback(  # rebind-ok: rebound as the stream advances
                    trigger, continuation.request if continuation is not None else None
                )
                if hasattr(fallback_response, "__aiter__"):
                    if continuation is not None:
                        _carry_partial_spend_to_fallback(fallback_response, continuation.partial)
                    prepared = _adopt_fallback_response_headers(wrapper_ref, fallback_response)  # rebind-ok: re-adopted
                    settled = False  # rebind-ok: rebound as the stream advances
                    fallback_stream: Final = cast("AsyncIterable[object]", fallback_response)  # cast-ok: checked
                    fallback_items: Final = (
                        continuation.output.splice(fallback_stream) if continuation is not None else fallback_stream
                    )
                    async for fallback_item in fallback_items:
                        if not settled:
                            settled = True
                            # a fallback that failed over again only repoints itself once it yields
                            prepared = _adopt_fallback_response_headers(wrapper_ref, fallback_response)
                        _apply_fallback_hidden_params_to_item(fallback_item, prepared)
                        _combine_fallback_item_usage(
                            fallback_item,
                            continuation.usage if continuation is not None else None,  # pyright: ignore[reportUnknownMemberType, reportUnknownArgumentType]  # a Usage
                        )
                        yield fallback_item
                    _adopt_final_response_cost(wrapper_ref, fallback_response)
                else:
                    # A fallback that answers without a stream yields None (an oddity kept as is).
                    yield None
            except Exception as fallback_error:  # noqa: BLE001  # as the Python wrapper: logged, then the stream's error raises
                with routed_request_correlation(attempt.request):
                    verbose_router_logger.error("Fallback also failed: %s", fallback_error)
                await _alog_blocked_stream_apart(e, fallback_response)
                async for blocked_chunk in _ablocked_ending(e, fallback_response, fallback_error):
                    yield blocked_chunk
            finally:
                await _alog_blocked_stream_apart_on_close(e, fallback_response)
        finally:
            # An attempt the proxy can still drain after a client disconnect stays open.
            # The wrapper's aclose closes it once the drain is done.
            keeps_attempt_open: Final = (
                fallback_response is None and model_response.disconnect_drain_target() is not None
            )
            with anyio.CancelScope(shield=True):
                if not keeps_attempt_open:
                    await close_attempt()
                if fallback_response is not None and hasattr(fallback_response, "aclose"):
                    try:
                        await fallback_response.aclose()  # pyright: ignore[reportAttributeAccessIssue, reportUnknownMemberType]  # checked above
                    except BaseException as close_error:  # noqa: BLE001  # closing is best-effort
                        verbose_router_logger.debug(
                            "stream_with_fallbacks: error closing fallback_response: %s", close_error
                        )

    wrapped_response: Final = _AsyncChatStream(
        _alogging_fallbacks(attempt, stream_with_fallbacks()), model_response, attempt, close_attempt
    )
    attempt.hold_pod_lease()
    # weak, so the generator closing over it does not keep the wrapper alive
    wrapper_ref: Final[weakref.ref[FallbackAwareStreamWrapper]] = weakref.ref(wrapped_response)
    return wrapped_response


def wrap_chat_stream_sync(
    attempt: StreamAttempt, model_response: CustomStreamWrapper, first_chunk: _FirstChunk[Iterator[object]]
) -> FallbackAwareStreamWrapper:
    """``_completion_streaming_iterator``: the sync twin, which never continues after content."""
    attempt.take_outcome()

    def close_model_response() -> None:
        try:
            model_response.close()
        except BaseException as close_error:  # noqa: BLE001  # closing is best-effort
            verbose_router_logger.debug("stream_with_fallbacks: error closing: %s", close_error)

    def stream_with_fallbacks() -> Generator[object, None, None]:
        fallback_response: object = None  # rebind-ok: tracked for cleanup
        try:
            yield from _reported(attempt, _chat_chunks(attempt, model_response, first_chunk))
            _adopt_final_response_cost(wrapper_ref, model_response)
        except (MidStreamFallbackError, litellm_exceptions.ContextWindowExceededError) as stream_error:
            e: Final = (
                _context_window_stream_fallback_error(
                    stream_error,
                    getattr(model_response, "model", ""),
                    model_response.custom_llm_provider or "",
                    _chat_has_output(model_response),
                )
                if _is_context_window(stream_error)
                else cast("MidStreamFallbackError", stream_error)  # cast-ok: not a context window error
            )
            if attempt.behind_an_agent:
                raise e
            if attempt.request.get("disable_fallbacks") is True or (
                not e.is_pre_first_chunk
                and (e.generated_content or _stream_chunks_have_generated_content(model_response.chunks))
            ):
                _raise_original_mid_stream_error(e)
            trigger: Final = _fallback_trigger(e, _ERRORS_WITH_THEIR_OWN_FALLBACK_LIST)
            skipped_for_total_timeout: Final = attempt.total_timeout_spent()
            try:
                _close_unless_it_may_end_the_stream(e, close_model_response)
                fallback_response = attempt.fallback_sync(trigger)  # rebind-ok: rebound as the stream advances
                if hasattr(fallback_response, "__iter__"):
                    prepared = _adopt_fallback_response_headers(wrapper_ref, fallback_response)  # rebind-ok: re-adopted
                    settled = False  # rebind-ok: rebound as the stream advances
                    for fallback_item in cast("Iterable[object]", fallback_response):  # cast-ok: checked
                        if not settled:
                            settled = True
                            prepared = _adopt_fallback_response_headers(wrapper_ref, fallback_response)
                        _apply_fallback_hidden_params_to_item(fallback_item, prepared)
                        if (
                            fallback_item
                            and isinstance(fallback_item, ModelResponseStream)
                            and hasattr(fallback_item, "usage")
                        ):
                            _combine_fallback_usage(fallback_item, None)
                        yield fallback_item
                    _adopt_final_response_cost(wrapper_ref, fallback_response)
                else:
                    yield None
            except Exception as fallback_error:  # noqa: BLE001  # as the Python wrapper: logged, then the stream's error raises
                if not skipped_for_total_timeout:
                    verbose_router_logger.error("Fallback also failed: %s", fallback_error)
                _log_blocked_stream_apart(e, fallback_response)
                yield from _blocked_ending(e, fallback_response, fallback_error)
            finally:
                _log_blocked_stream_apart(e, fallback_response)
        finally:
            close_model_response()
            close: Final = getattr(fallback_response, "close", None)
            if callable(close):
                try:
                    close()
                except BaseException as close_error:  # noqa: BLE001  # closing is best-effort
                    verbose_router_logger.debug("stream_with_fallbacks: error closing: %s", close_error)
            attempt.close_pod_lease()

    wrapped_response: Final = _SyncChatStream(
        _logging_fallbacks(attempt, stream_with_fallbacks()), model_response, attempt
    )
    attempt.hold_pod_lease()
    wrapper_ref: Final[weakref.ref[FallbackAwareStreamWrapper]] = weakref.ref(wrapped_response)
    return wrapped_response


# --- /v1/messages -------------------------------------------------------------------------------


class FallbackAwareAnthropicMessagesStream:
    """A ``/v1/messages`` byte stream that carries the ``_hidden_params`` the proxy reads its response
    headers off, through retries and fallbacks of the stream it wraps."""

    def __init__(
        self, async_generator: AsyncGenerator[bytes, None], source_iterator: object, attempt: StreamAttempt
    ) -> None:
        self._async_generator: Final = async_generator
        self._closer: Final = AsyncStreamCloser()
        self._iteration_started = False
        self._source_iterator: object = source_iterator
        self.attempt: Final = attempt
        self.fallback_headers_adopted = False
        self._hidden_params: dict[str, object] = dict(  # mutable-ok: the proxy writes headers into it
            getattr(source_iterator, "_hidden_params", None) or {}
        )
        self._followed_source_params: object = None
        self._opens_fallback = False
        self.client_message_id: str | None = None

    def note_client_message_start(self, chunk: object) -> None:
        if self.client_message_id is None and _opens_message_start(chunk):
            self.client_message_id = _message_start_id(chunk)

    def adopt_client_message_id(self, message_id: str) -> None:
        self.client_message_id = message_id

    @property
    def source_logging(self) -> "LiteLLMLogging | None":
        return _stream_logging(self._source_iterator)

    @property
    def has_buffered_provider_output(self) -> bool:
        return getattr(self._source_iterator, "has_buffered_provider_output", False) is True

    @property
    def relayed_no_provider_output(self) -> bool:
        return getattr(self._source_iterator, "relayed_no_provider_output", False) is True

    @property
    def chunks(self) -> object:
        return getattr(self._source_iterator, "chunks", None)

    @property
    def finish_evidence(self) -> FinishEvidence:
        return finish_evidence_of(self._source_iterator)

    @property
    def messages(self) -> object:
        return getattr(self._source_iterator, "messages", None)

    @property
    def model(self) -> object:
        return getattr(self._source_iterator, "model", None)

    def adopt_fallback_source(self, fallback_response: object) -> None:
        self._source_iterator = fallback_response
        self.fallback_headers_adopted = True

    def partial_response_on_disconnect(self) -> "ResponseIncompleteEvent | None":
        from litellm.responses.streaming_iterator import partial_responses_incomplete_event_on_disconnect

        return partial_responses_incomplete_event_on_disconnect(self._source_iterator)

    def await_fallback(self, awaited: bool) -> None:
        self._opens_fallback = awaited

    @property
    def awaits_fallback(self) -> bool:
        """Whether this stream failed and no fallback has answered yet, so its headers name the failed attempt."""
        return self._opens_fallback or getattr(self._source_iterator, "awaits_fallback", False) is True

    def follow_source_attribution(self) -> None:
        """Mirror the source's current attribution onto this wrapper whenever the source has adopted a
        new one: a retry's or a fallback's stream carries a wrapper of its own."""
        source: Final = self._source_iterator
        if isinstance(source, FallbackAwareAnthropicMessagesStream):
            source.follow_source_attribution()
        if not getattr(source, "fallback_headers_adopted", False):
            return
        source_params: Final = getattr(source, "_hidden_params", None)
        if source_params is None or source_params is self._followed_source_params:
            return
        self._followed_source_params = source_params
        hidden_params, headers = _prepare_fallback_hidden_params(source)
        self.merge_fallback_hidden_params(hidden_params, headers)

    def __aiter__(self) -> "FallbackAwareAnthropicMessagesStream":
        return self

    async def __anext__(self) -> bytes:
        self._iteration_started = True
        return await self._async_generator.__anext__()

    def close(self) -> None:
        close_async_stream(self.aclose)

    async def aclose(self) -> None:
        await self._closer.aclose(self._close_stream)

    async def _close_stream(self) -> None:
        try:
            await self._async_generator.aclose()
        finally:
            try:
                if not self._iteration_started:
                    await aclose_if_supported(self._source_iterator)
            finally:
                await self.attempt.aclose_pod_lease()

    def merge_fallback_hidden_params(
        self, fallback_hidden_params: Mapping[str, object], fallback_headers: Mapping[str, object]
    ) -> None:
        existing_headers: Final = cast(  # cast-ok: additional_headers is a dict when present
            "dict[str, object]", self._hidden_params.get("additional_headers") or {}
        )
        self._hidden_params = {
            **self._hidden_params,
            **fallback_hidden_params,
            "additional_headers": dict(replace_complexity_router_headers(existing_headers, fallback_headers)),
        }


def _anthropic_stream_can_be_taken_over(policy: Mapping[str, object]) -> bool:
    return any(policy.get(flag) is True for flag in ("can_retry", "can_fall_back", "context_window_takeover"))


def _anthropic_stream_sends_message_start_live(policy: Mapping[str, object], request: Mapping[str, object]) -> bool:
    return (
        policy.get("can_retry") is True
        and policy.get("can_fall_back") is not True
        and policy.get("refusal_fallback") is not True
        and policy.get("context_window_fallback") is not True
        and request.get("thread") is None
    )


def _anthropic_stream_error_has_no_takeover(policy: Mapping[str, object], stream_error: Exception) -> bool:
    """A stream held only for its context window chain is released on any other failure."""
    if policy.get("can_retry") is True or policy.get("can_fall_back") is True:
        return False
    cause: Final = stream_error.original_exception if isinstance(stream_error, MidStreamFallbackError) else stream_error
    return not isinstance(cause, litellm_exceptions.ContextWindowExceededError)


def _is_sse_comment_frame(chunk: object) -> bool:
    from litellm.llms.anthropic.messages.native.streaming_iterator import SSE_FRAME_TERMINATORS

    return (
        isinstance(chunk, (bytes, bytearray))
        and chunk.endswith(SSE_FRAME_TERMINATORS)
        and all(line.startswith(b":") or not line.strip() for line in chunk.splitlines())
    )


def _is_keepalive_frame(chunk: object) -> bool:
    from litellm.llms.anthropic.messages.native.streaming_iterator import is_anthropic_ping_chunk

    return is_anthropic_ping_chunk(chunk) or _is_sse_comment_frame(chunk)


_SSE_DEFAULT_EVENT_NAMES: Final = frozenset((b"", b"message"))


def _sse_data_type(frame: bytes) -> str | None:
    from litellm.llms.anthropic.messages.native.streaming_iterator import sse_frame_event

    event: Final = sse_frame_event(frame)
    event_type: Final = event.get("type") if event is not None else None
    return event_type if isinstance(event_type, str) else None


def _sse_named_event(frame: bytes) -> str | None:
    from litellm.llms.anthropic.messages.native.streaming_iterator import sse_event_name

    names: Final = tuple(name for name in map(sse_event_name, frame.splitlines()) if name is not None)
    if names and names[-1] not in _SSE_DEFAULT_EVENT_NAMES:
        return names[-1].decode("utf-8", "replace")
    return None


def _sse_frame_type(frame: bytes) -> str | None:
    return _sse_named_event(frame) or _sse_data_type(frame)


def _opens_message_start(chunk: object) -> bool:
    event: Final = as_str_mapping(chunk)
    if event is not None:
        return event.get("type") == "message_start"
    return (
        isinstance(chunk, (bytes, bytearray))
        and chunk.startswith(
            (
                b"event: message_start\n",
                b"event: message_start\r\n",
                b"event:message_start\n",
                b"event:message_start\r\n",
            )
        )
        and _sse_frame_type(bytes(chunk)) == "message_start"
    )


_RETRY_OUTPUT_FRAME_TYPES: Final = frozenset(
    (
        "content_block_start",
        "content_block_delta",
        "content_block_stop",
        "message_delta",
        "message_stop",
    )
)
_RETRY_AWAITED_FRAME_TYPE_NAMES: Final = (
    b"message_start",
    *(frame_type.encode() for frame_type in _RETRY_OUTPUT_FRAME_TYPES),
)


def _names_no_awaited_frame_type(frame: bytes) -> bool:
    return b"\\u" not in frame and not any(name in frame for name in _RETRY_AWAITED_FRAME_TYPE_NAMES)


def _dispatches_no_sse_event(frame: bytes) -> bool:
    return all(line.partition(b":")[0] != b"data" for line in frame.splitlines())


def _awaited_frame_type(chunk: object) -> str | None:
    if isinstance(chunk, (bytes, bytearray)):
        frame: Final = bytes(chunk)
        if _names_no_awaited_frame_type(frame):
            return None
        if _dispatches_no_sse_event(frame):
            return "message_start" if _sse_named_event(frame) == "message_start" else None
        data_type: Final = _sse_data_type(frame)
        return "message_start" if data_type == "message_start" else _sse_named_event(frame) or data_type
    event: Final = as_str_mapping(chunk)
    event_type: Final = event.get("type") if event is not None else None
    return event_type if isinstance(event_type, str) else None


def _message_start_id(chunk: object) -> str | None:
    from litellm.llms.anthropic.messages.native.streaming_iterator import sse_frame_event

    event: Final = as_str_mapping(chunk) or (
        sse_frame_event(bytes(chunk)) if isinstance(chunk, (bytes, bytearray)) else None
    )
    message: Final = as_str_mapping(event.get("message")) if event is not None else None
    message_id: Final = message.get("id") if message is not None else None
    return message_id if isinstance(message_id, str) else None


def _is_whole_message_start(chunk: object) -> bool:
    from litellm.llms.anthropic.messages.native.streaming_iterator import SSE_FRAME_TERMINATORS

    return _opens_message_start(chunk) and (
        not isinstance(chunk, (bytes, bytearray)) or chunk.endswith(SSE_FRAME_TERMINATORS)
    )


def _stands_apart(frame: object) -> bool:
    return not isinstance(frame, (bytes, bytearray)) or _opens_message_start(frame)


def _message_start_apart(frames: Sequence[bytes]) -> Iterator[bytes]:
    for apart, run in itertools.groupby(frames, key=_stands_apart):
        if apart:
            yield from run
        else:
            yield b"".join(run)


async def _whole_frames_by_read(source: AsyncIterator[bytes]) -> AsyncGenerator[bytes, None]:
    from litellm.llms.anthropic.messages.native.streaming_iterator import sse_frames_by_read

    reads: Final = sse_frames_by_read(source)
    try:
        async for frames in reads:
            for run in _message_start_apart(frames):
                yield run
    finally:
        await reads.aclose()


def _anthropic_stream_reads(
    source: AsyncIterator[bytes], sends_message_start_live: bool, retried: bool
) -> AsyncIterator[bytes]:
    from litellm.llms.anthropic.messages.native.streaming_iterator import sse_frames

    if sends_message_start_live:
        return _whole_frames_by_read(source)
    if retried:
        return sse_frames(source)
    return source


def _goes_out_live_while_held(chunk: object, holding: bool, message_start_live: bool, nothing_held: bool) -> bool:
    from litellm.llms.anthropic.messages.native.streaming_iterator import is_anthropic_ping_chunk

    if not holding:
        return False
    if not message_start_live:
        return is_anthropic_ping_chunk(chunk)
    return _is_keepalive_frame(chunk) or (nothing_held and _is_whole_message_start(chunk))


_ANTHROPIC_PREAMBLE_EVENT_NAMES: Final = frozenset((b"message_start", b"ping"))


def _is_anthropic_preamble_chunk(chunk: object) -> bool:
    event: Final = as_str_mapping(chunk)
    if event is not None:
        return event.get("type") in ("message_start", "ping")
    if not isinstance(chunk, (bytes, bytearray)):
        return False
    from litellm.llms.anthropic.messages.native.streaming_iterator import sse_event_name

    event_names: Final = tuple(name for name in map(sse_event_name, chunk.splitlines()) if name is not None)
    return (
        bool(event_names)
        and all(name in _ANTHROPIC_PREAMBLE_EVENT_NAMES for name in event_names)
        and chunk.startswith(b"event:")
    )


def _is_retriable_anthropic_status(status_code: int) -> bool:
    return status_code == 429 or status_code >= 500


def _anthropic_stream_error_is_gateway_verdict(chunk: object) -> bool:
    from litellm.llms.anthropic.messages.native.agentic_streaming_iterator import is_server_fulfilled_tool_leak_error

    return is_server_fulfilled_tool_leak_error(chunk)


def _holds_back_server_fulfilled_tools(source_iterator: object) -> bool:
    """Whether the stream runs tools LiteLLM fulfils itself (web search interception), so a refusal is delivered
    as is: a fallback would rerun the tools the loop already ran."""
    return getattr(source_iterator, "holds_back_server_fulfilled_tools", False) is True


def _anthropic_stream_should_decline_fallback(has_generated_content: bool, error: MidStreamFallbackError) -> bool:
    return has_generated_content or not error.is_pre_first_chunk


def _stream_raised_error_status(error: Exception) -> int | None:
    raw_status: Final = getattr(error, "status_code", None)
    if isinstance(raw_status, int):
        return raw_status
    if isinstance(raw_status, str) and raw_status.isdigit():
        return int(raw_status)
    response_status: Final = getattr(getattr(error, "response", None), "status_code", None)
    return response_status if isinstance(response_status, int) else None


def _stream_fallback_error_for_raised(
    attempt: StreamAttempt, error: Exception, model: str, has_generated_content: bool, llm_provider: str = "anthropic"
) -> MidStreamFallbackError | None:
    """The pre-stream retry rule (408, 409, 429, 5xx); None means the raise propagates unchanged."""
    if has_generated_content:
        return None
    status_code: Final = _stream_raised_error_status(error)
    if status_code is None or attempt.should_retry_status(status_code):
        return _stream_pre_content_error(error, model, llm_provider)
    return None


def _anthropic_fallback_error_for_raised(
    attempt: StreamAttempt, error: Exception, model: str, has_generated_content: bool
) -> MidStreamFallbackError | None:
    if (
        not has_generated_content
        and isinstance(error, litellm_exceptions.ContextWindowExceededError)
        and attempt.policy().get("context_window_takeover") is True
    ):
        return _stream_pre_content_error(error, model)
    return _stream_fallback_error_for_raised(attempt, error, model, has_generated_content)


def _stream_commits_now(chunk: object, has_generated_content: bool, buffered_chunk_count: int) -> bool:
    from litellm.llms.anthropic.messages.native.streaming_iterator import is_anthropic_content_delta_chunk

    if has_generated_content:
        return False
    return is_anthropic_content_delta_chunk(chunk) or buffered_chunk_count >= MAX_BUFFERED_PRE_CONTENT_ANTHROPIC_CHUNKS


def _bridged_stream_failure(source: object) -> Exception | None:
    """The provider's error behind an ``event: error`` frame the completion or Responses bridge wrote
    in its place, which litellm's stream logging logged. A native frame has none: litellm logs what the
    frame itself maps to (``anthropic_error_frame_exception``), once a takeover closes the stream."""
    failure: Final[object] = getattr(source, "stream_failure", None)
    return failure if isinstance(failure, Exception) else None


def _anthropic_recoverable_frame_error(
    attempt: StreamAttempt,
    error_event: tuple[str, str, int] | None,
    chunk: object,
    has_generated_content: bool,
    model_group: str,
    bridged_failure: Exception | None = None,
) -> Exception | None:
    """The exception a provider ``event: error`` frame before content recovers through when a retry of
    its class or a fallback can still take over; None forwards the frame as the provider sent it."""
    from litellm.llms.anthropic.common_utils import anthropic_error_frame_exception

    if has_generated_content or error_event is None:
        return None
    if isinstance(bridged_failure, litellm_exceptions.ContextWindowExceededError):
        return bridged_failure if attempt.policy().get("context_window_takeover") is True else None
    error_type, message, status_code = error_event
    if not _is_retriable_anthropic_status(status_code) or _anthropic_stream_error_is_gateway_verdict(chunk):
        return None
    frame_error: Final = anthropic_error_frame_exception(error_type, message, status_code, model_group)
    budget, _ = attempt.retry_budget(frame_error)
    if budget > attempt.attempted_retries:
        return frame_error
    if attempt.can_fall_back():
        return frame_error
    return None


def _error_line_with_message(line: bytes, message: str) -> bytes:
    from pydantic import TypeAdapter, ValidationError

    if not line.startswith(b"data:"):
        return line
    try:
        payload: Final = TypeAdapter(dict[str, object]).validate_json(line.removeprefix(b"data:"))
    except ValidationError:
        return line
    error: Final = as_str_mapping(payload.get("error"))
    if payload.get("type") != "error" or error is None:
        return line
    line_end: Final = b"\r" if line.endswith(b"\r") else b""
    return b"data: " + json.dumps({**payload, "error": {**error, "message": message}}).encode() + line_end


def _hop_error_frame(
    attempt: StreamAttempt,
    chunk: bytes,
    error_event: tuple[str, str, int],
    model: str,
    bridged_failure: Exception | None,
) -> bytes:
    from litellm.llms.anthropic.common_utils import anthropic_error_frame_exception

    if attempt.explain_failure is None or not isinstance(chunk, (bytes, bytearray)):  # pyright: ignore[reportUnnecessaryIsInstance]  # bridge-path chunks are not always bytes
        return chunk
    hop_error: Final = (
        bridged_failure if bridged_failure is not None else anthropic_error_frame_exception(*error_event, model)
    )
    explained: Final = attempt.explain_failure(provider_error(hop_error))
    if explained is None:
        return chunk
    message: Final = _client_failure_message(*explained)
    return b"\n".join(_error_line_with_message(line, message) for line in bytes(chunk).split(b"\n"))


def wrap_anthropic_stream(
    attempt: StreamAttempt,
    response: AsyncIterator[bytes],
    deadline: float | None = None,
    expired: Callable[[], MidStreamFallbackError] | None = None,
) -> FallbackAwareAnthropicMessagesStream:
    """``_aanthropic_messages_streaming_iterator``: while a retry or a fallback can still take over, pings
    go out live and every other frame is held until content, except that while only a retry can and the
    request has no message ``thread`` (whose next turn names the answering attempt's message id), the
    stream is read as whole SSE frames, ``message_start`` and keepalive frames go out live, and the retry
    drops its own ``message_start``; an error frame, a raised error or a safeguard refusal before content
    is retried in the group, then falls back, as the core decides."""
    from litellm.llms.anthropic.messages.native.fake_stream_iterator import FakeAnthropicMessagesStreamIterator
    from litellm.llms.anthropic.messages.native.streaming_iterator import (
        aclose_if_supported,
        aclose_superseded_attempt,
        anthropic_first_output_detector,
        parse_anthropic_error_event,
        parse_anthropic_refusal_stop_details,
    )
    from litellm.llms.anthropic.messages.native.utils import safeguard_refusal_error

    source_iterator: Final = response
    replays_a_finished_agentic_turn: Final = isinstance(source_iterator, FakeAnthropicMessagesStreamIterator)
    runs_an_agentic_loop: Final = replays_a_finished_agentic_turn or _holds_back_server_fulfilled_tools(source_iterator)
    model: Final = attempt.group
    usage: Final = _AnthropicStreamUsage()
    attempt.take_outcome()

    async def close_source(reads: AsyncIterator[bytes]) -> None:
        with anyio.CancelScope(shield=True), contextlib.suppress(BaseException):
            await aclose_if_supported(reads)
            await aclose_if_supported(source_iterator)

    async def close_superseded() -> None:
        with anyio.CancelScope(shield=True), contextlib.suppress(BaseException):
            await aclose_superseded_attempt(source_iterator)

    async def stream_with_fallbacks() -> AsyncGenerator[bytes, None]:
        policy: Final = attempt.policy()
        has_generated_content = not _anthropic_stream_can_be_taken_over(policy)  # rebind-ok: set at the commit
        sends_message_start_live: Final = _anthropic_stream_sends_message_start_live(policy, attempt.request)
        reads: Final = _anthropic_stream_reads(source_iterator, sends_message_start_live, attempt.level > 0)
        message_start_sent = False  # rebind-ok: set once message_start went out ahead of the held frames
        buffered: tuple[bytes, ...] = ()  # rebind-ok: flushed once committed or on decline
        content_seen = False  # rebind-ok: set at the first chunk past message_start and pings
        try:
            items: Final = (
                _until_first_output(reads, deadline, anthropic_first_output_detector(), expired)
                if deadline is not None and expired is not None
                else reads
            )
            async for chunk in _areported(
                attempt, items, usage.total_tokens, usage.observe, cache_read_tokens=usage.cache_read_tokens
            ):
                if _goes_out_live_while_held(chunk, not has_generated_content, sends_message_start_live, not buffered):
                    message_start_sent = message_start_sent or _opens_message_start(chunk)
                    wrapper.note_client_message_start(chunk)
                    yield chunk
                    continue
                before_content = not content_seen
                content_seen = content_seen or not _is_anthropic_preamble_chunk(chunk)
                # A transport can split one SSE data line across byte chunks, so pre-content detection
                # parses the held frames plus the current chunk.
                parse_window = (
                    b"".join(c for c in (*buffered, chunk) if isinstance(c, (bytes, bytearray)))  # pyright: ignore[reportUnnecessaryIsInstance]  # bridge-path chunks are not always bytes
                    if not has_generated_content and isinstance(chunk, (bytes, bytearray))  # pyright: ignore[reportUnnecessaryIsInstance]  # see above
                    else chunk
                )
                if _stream_commits_now(parse_window, has_generated_content, len(buffered)):
                    has_generated_content = True
                error_event = parse_anthropic_error_event(parse_window)
                bridged_failure = _bridged_stream_failure(source_iterator) if error_event is not None else None
                if bridged_failure is not None:
                    attempt.report_failure(bridged_failure)
                recoverable_frame_error = _anthropic_recoverable_frame_error(
                    attempt, error_event, chunk, has_generated_content, model, bridged_failure
                )
                refusal_stop_details = (
                    parse_anthropic_refusal_stop_details(parse_window)
                    if not has_generated_content and error_event is None
                    else None
                )
                if (
                    refusal_stop_details is not None
                    and not runs_an_agentic_loop
                    and attempt.refusal_fallback_available()
                ):
                    refusal_error = safeguard_refusal_error(model=model, stop_details=refusal_stop_details)
                    raise MidStreamFallbackError(
                        message=refusal_error.message,
                        model=model,
                        llm_provider="anthropic",
                        original_exception=refusal_error,
                        is_pre_first_chunk=True,
                    )
                if not has_generated_content and error_event is None:
                    buffered = (*buffered, chunk)
                    continue
                if recoverable_frame_error is not None and error_event is not None:
                    raise MidStreamFallbackError(
                        message=error_event[1],
                        model=model,
                        llm_provider="anthropic",
                        original_exception=recoverable_frame_error,
                        is_pre_first_chunk=True,
                    )
                for buffered_chunk in buffered:
                    yield buffered_chunk
                buffered = ()
                yield (
                    _hop_error_frame(attempt, chunk, error_event, model, bridged_failure)
                    if error_event is not None and before_content
                    else chunk
                )
            for buffered_chunk in buffered:
                yield buffered_chunk
        except Exception as stream_error:  # noqa: BLE001  # any raised provider error must reach the fallback gate
            recovery: Final = _anthropic_recover_stream_error(
                attempt,
                stream_error,
                _AnthropicStreamProgress(has_generated_content, content_seen, message_start_sent, buffered),
                model,
                wrapper,
                close_superseded,
            )
            try:
                async for item in recovery:
                    yield item
            finally:
                await _aclose_taken_over(recovery)
        finally:
            await close_source(reads)
            await attempt.aclose_pod_lease()

    wrapper: Final = FallbackAwareAnthropicMessagesStream(
        _alogging_fallbacks(
            attempt, stream_with_fallbacks(), lambda frame: parse_anthropic_error_event(frame) is not None
        ),
        source_iterator,
        attempt,
    )
    attempt.hold_pod_lease()
    return wrapper


async def _aclose_taken_over(recovery: AsyncGenerator[bytes, None]) -> None:
    """Closes the retry or fallback a stream was reading before that stream's own close returns. Left to
    the event loop, the attempt it holds would log its end, and record what it used, some time after the
    request's failure was billed."""
    with anyio.CancelScope(shield=True), contextlib.suppress(BaseException):
        await recovery.aclose()


@dataclasses.dataclass(frozen=True, slots=True)
class _AnthropicStreamProgress:
    has_generated_content: bool
    content_seen: bool
    message_start_sent: bool
    buffered: tuple[bytes, ...]


async def _anthropic_recover_stream_error(
    attempt: StreamAttempt,
    stream_error: Exception,
    progress: _AnthropicStreamProgress,
    model: str,
    wrapper: FallbackAwareAnthropicMessagesStream,
    close_superseded: Callable[[], Awaitable[None]],
) -> AsyncGenerator[bytes, None]:
    """Turns a source-iterator failure into a retry, a fallback, or the error reaching the caller."""
    declines: Final = isinstance(stream_error, MidStreamFallbackError) and _anthropic_stream_should_decline_fallback(
        progress.has_generated_content, stream_error
    )
    if declines or (
        not progress.has_generated_content and _anthropic_stream_error_has_no_takeover(attempt.policy(), stream_error)
    ):
        for buffered_chunk in progress.buffered:
            yield buffered_chunk
        _raise_stream_failure(attempt, stream_error, not progress.content_seen)
    fallback_error: Final = (
        stream_error
        if isinstance(stream_error, MidStreamFallbackError)
        else _anthropic_fallback_error_for_raised(attempt, stream_error, model, progress.has_generated_content)
    )
    if fallback_error is None:
        _raise_stream_failure(attempt, stream_error, not progress.content_seen)
    # A native error frame or a refusal the wrapper raised fails the attempt too (a raised error or a
    # bridged frame already did).
    attempt.report_failure(fallback_error)
    await close_superseded()
    await attempt.failure_recorded()
    retried: Final = await attempt.retry(_mid_stream_retry_trigger(fallback_error))
    if isinstance(retried, BaseException):
        _raise_a_guardrail_block(retried, _mid_stream_retry_trigger(fallback_error))
        last_error: Final = (
            fallback_error
            if retried is _mid_stream_retry_trigger(fallback_error)
            else _stream_pre_content_error(
                retried if isinstance(retried, Exception) else fallback_error, model, fallback_error.llm_provider
            )
        )
        holds_preamble: Final = (
            not progress.message_start_sent
            and not isinstance(stream_error, MidStreamFallbackError)
            and _stream_fallback_error_for_raised(attempt, stream_error, model, progress.has_generated_content) is None
        )
        fallback: Final = _anthropic_fallback_attempt(
            attempt, last_error, wrapper, progress.message_start_sent, holds_preamble=holds_preamble
        )
        try:
            async for item in fallback:
                yield item
        finally:
            await _aclose_taken_over(fallback)
        return
    response, attempted, budget = retried
    inner: Final = response
    if isinstance(inner, FallbackAwareAnthropicMessagesStream):
        inner.attempt.attempted_retries = attempted
        inner.attempt.explain_failure = attempt.explain_failure
        inner.attempt.committed_budget = budget
    retry: Final = _anthropic_yield_recovered(inner, wrapper, progress.message_start_sent, (attempted, budget))
    try:
        async for item in retry:
            yield item
    finally:
        await _aclose_taken_over(retry)


async def _anthropic_replayed_stream(response: object) -> AsyncGenerator[bytes, None]:
    from litellm.llms.anthropic.messages.native.streaming_iterator import anthropic_messages_response_as_sse_events

    for event in anthropic_messages_response_as_sse_events(response):  # pyright: ignore[reportArgumentType]  # the non-streaming shape by elimination
        yield event


def _keep_client_message_id(recovered: object, wrapper: FallbackAwareAnthropicMessagesStream) -> None:
    from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLogging

    message_id: Final = wrapper.client_message_id
    if message_id is None:
        return
    if isinstance(recovered, FallbackAwareAnthropicMessagesStream):
        recovered.adopt_client_message_id(message_id)
    for logging_obj in (wrapper.attempt.kwargs.get("litellm_logging_obj"), _anthropic_stream_logging(recovered)):
        if isinstance(logging_obj, LiteLLMLogging):
            logging_obj.record_streamed_anthropic_message_id(message_id)


async def _anthropic_yield_recovered(
    recovered: object,
    wrapper: FallbackAwareAnthropicMessagesStream,
    message_start_sent: bool,
    retry_counters: tuple[int, int] | None = None,
) -> AsyncGenerator[bytes, None]:
    """Hands a retry's or a fallback's response to the client through the wrapper, closing it after. A
    complete response for a streaming request is replayed as the SSE lifecycle a stream sends. When the
    client already has a ``message_start``, the response is read as whole frames, its own is dropped, and
    its spend row keeps the id the client saw."""
    from litellm.llms.anthropic.messages.native.streaming_iterator import aclose_if_supported, sse_frames

    hidden_params, headers = _prepare_fallback_hidden_params(recovered)
    wrapper.merge_fallback_hidden_params(hidden_params, headers)
    wrapper.adopt_fallback_source(recovered)
    if message_start_sent:
        _keep_client_message_id(recovered, wrapper)
    if retry_counters is not None:
        add_retry_headers_to_response(
            response=wrapper, attempted_retries=retry_counters[0], max_retries=retry_counters[1]
        )
    events: Final = (
        cast("AsyncIterator[bytes]", recovered)  # cast-ok: __aiter__ checked
        if hasattr(recovered, "__aiter__")
        else _anthropic_replayed_stream(recovered)
    )
    frames: Final = sse_frames(events) if message_start_sent else events
    awaiting_repeat = message_start_sent  # rebind-ok: until the response's first message output comes
    try:
        async for frame in frames:
            wrapper.follow_source_attribution()
            frame_type = _awaited_frame_type(frame) if awaiting_repeat else None
            awaiting_repeat = awaiting_repeat and frame_type not in _RETRY_OUTPUT_FRAME_TYPES
            if frame_type != "message_start":
                yield frame
    finally:
        with anyio.CancelScope(shield=True), contextlib.suppress(BaseException):
            await aclose_if_supported(frames)
            await aclose_if_supported(recovered)


def _provider_stream(source: object) -> object:
    stream = source  # rebind-ok: steps through each fallback wrapper to the stream it wraps
    while isinstance(stream, FallbackAwareAnthropicMessagesStream):
        stream = stream._source_iterator  # pyright: ignore[reportPrivateUsage]  # the stream it wraps
    return stream


async def _raise_a_held_error_frame(frame: bytes, source: object, model: str) -> None:
    """Raises the error a fallback's frame before content carries, after closing that fallback as a
    superseded attempt so its end-of-stream logging records the failure."""
    from litellm.llms.anthropic.common_utils import anthropic_error_frame_exception
    from litellm.llms.anthropic.messages.native.streaming_iterator import (
        aclose_superseded_attempt,
        parse_anthropic_error_event,
    )

    error_event: Final = parse_anthropic_error_event(frame)
    if error_event is not None:
        with anyio.CancelScope(shield=True), contextlib.suppress(BaseException):
            await aclose_superseded_attempt(source)
        raise _bridged_stream_failure(_provider_stream(source)) or anthropic_error_frame_exception(*error_event, model)


async def _anthropic_fallback_attempt(
    attempt: StreamAttempt,
    e: MidStreamFallbackError,
    wrapper: FallbackAwareAnthropicMessagesStream,
    message_start_sent: bool,
    *,
    holds_preamble: bool,
) -> AsyncGenerator[bytes, None]:
    """Re-enters the fallback walk for a ``/v1/messages`` stream error and yields what the fallback produces."""
    trigger: Final = _fallback_trigger(
        e, (litellm_exceptions.ContentPolicyViolationError, litellm_exceptions.ContextWindowExceededError)
    )
    trigger_message: Final = trigger.message if isinstance(trigger, MidStreamFallbackError) else None
    content_seen = False  # rebind-ok: set at the fallback's first chunk past message_start and pings
    held: tuple[bytes, ...] = ()  # rebind-ok: the fallback's frames before content, dropped when it fails
    holding = holds_preamble  # rebind-ok: cleared once a frame of the fallback reaches the client
    wrapper.await_fallback(True)
    try:
        fallback_response: Final = await attempt.fallback(trigger)
        wrapper.await_fallback(holding)
        recovered: Final = _anthropic_yield_recovered(fallback_response, wrapper, message_start_sent)
        try:
            async for fallback_item in recovered:
                if holding:
                    await _raise_a_held_error_frame(fallback_item, fallback_response, e.model)
                    if _is_anthropic_preamble_chunk(fallback_item) or _is_keepalive_frame(fallback_item):
                        held = (*held, fallback_item)
                        continue
                    holding = False
                    wrapper.await_fallback(False)
                    for held_item in held:
                        yield held_item
                content_seen = content_seen or not _is_anthropic_preamble_chunk(fallback_item)
                yield fallback_item
        finally:
            await _aclose_taken_over(recovered)
        wrapper.await_fallback(False)
        if holding:
            for held_item in held:
                yield held_item
    except Exception as fallback_error:  # noqa: BLE001  # as the Python wrapper: logged, then the stream's error raises
        with routed_request_correlation(attempt.request):
            verbose_router_logger.error("Anthropic messages streaming fallback also failed: %s", fallback_error)
        wrapper.await_fallback(holding)
        _raise_stream_failure(attempt, fallback_error, not content_seen, trigger_message)


# --- Responses API ------------------------------------------------------------------------------


def _responses_stream_holds_event(item: object, held_event_count: int) -> bool:
    from litellm.responses.streaming_iterator import PRE_OUTPUT_LIFECYCLE_EVENT_TYPES

    if held_event_count >= MAX_HELD_PRE_OUTPUT_RESPONSES_EVENTS:
        return False
    return getattr(item, "type", None) in PRE_OUTPUT_LIFECYCLE_EVENT_TYPES


def _responses_item_field(item: object, name: str) -> object:
    fields: Final = as_str_mapping(item)
    return fields.get(name) if fields is not None else getattr(item, name, None)


def _responses_parts_show_text(parts: object) -> bool:
    return any(_responses_item_field(part, "text") for part in as_object_list(parts) or ())


def _responses_event_is_model_output(item: object) -> bool:
    from litellm.responses.streaming_iterator import PRE_OUTPUT_LIFECYCLE_EVENT_TYPES

    event_type: Final = getattr(item, "type", None)
    if event_type in PRE_OUTPUT_LIFECYCLE_EVENT_TYPES or event_type in _RESPONSES_EMPTY_ANNOUNCEMENT_EVENT_TYPES:
        return False
    output_item: Final = getattr(item, "item", None)
    return (
        event_type != "response.output_item.done"
        or _responses_item_field(output_item, "type") != "reasoning"
        or any(_responses_parts_show_text(_responses_item_field(output_item, name)) for name in ("summary", "content"))
    )


def _responses_holds_before_output(
    item: object, held_event_count: int, timed_output: Callable[[object], bool] | None
) -> bool:
    if timed_output is None:
        return _responses_stream_holds_event(item, held_event_count)
    return held_event_count < MAX_HELD_PRE_OUTPUT_RESPONSES_EVENTS and not timed_output(item)


def _responses_event_announces_background_run(item: object) -> bool:
    return getattr(getattr(item, "response", None), "background", None) is True


def _mid_stream_error_before_output(error: MidStreamFallbackError) -> bool:
    return not error.generated_content or error.is_pre_first_chunk


def _extract_partial_responses_usage(source_iterator: BaseResponsesAPIStreamingIterator) -> "ResponseAPIUsage | None":
    """Partial token usage of a Responses stream that failed, normalized to ``ResponseAPIUsage``."""
    from litellm.responses.litellm_completion_transformation.streaming_iterator import (
        LiteLLMCompletionStreamingIterator,
    )
    from litellm.types.llms.openai import (
        ResponseAPIUsage,
        ResponseCompletedEvent,
        ResponseFailedEvent,
        ResponseIncompleteEvent,
    )

    if isinstance(source_iterator, LiteLLMCompletionStreamingIterator):
        collected: Final = source_iterator.collected_chat_completion_chunks
        chunks: Final = (
            collected
            if litellm.disable_token_counter is not True or any(map(chunk_has_reported_usage, collected))
            else None
        )
        if chunks:
            try:
                from litellm.main import (
                    stream_chunk_builder,  # pyright: ignore[reportUnknownVariableType]  # untyped chunk list
                )

                built: Final = stream_chunk_builder(chunks=chunks)
                chat: Final[object | None] = getattr(built, "usage", None) if built is not None else None
                if chat is not None:
                    prompt: Final = int(getattr(chat, "prompt_tokens", 0) or 0)
                    completion: Final = int(getattr(chat, "completion_tokens", 0) or 0)
                    total: Final = int(getattr(chat, "total_tokens", prompt + completion) or (prompt + completion))
                    return ResponseAPIUsage(input_tokens=prompt, output_tokens=completion, total_tokens=total)
            except Exception as error:  # noqa: BLE001  # the builder is best-effort
                verbose_router_logger.debug("partial usage of a failed Responses stream: %s", error)
    completed: Final = source_iterator.completed_response
    if isinstance(completed, (ResponseCompletedEvent, ResponseFailedEvent, ResponseIncompleteEvent)):
        return completed.response.usage
    return None


def _combine_responses_fallback_usage(fallback_item: object, partial_usage: "ResponseAPIUsage") -> None:
    from litellm.types.llms.openai import (
        ResponseAPIUsage,
        ResponseCompletedEvent,
        ResponseFailedEvent,
        ResponseIncompleteEvent,
    )

    if not isinstance(fallback_item, (ResponseCompletedEvent, ResponseFailedEvent, ResponseIncompleteEvent)):
        return
    response: Final = fallback_item.response
    if response.usage is None:
        return
    fb: Final = response.usage
    response.usage = ResponseAPIUsage(
        input_tokens=(partial_usage.input_tokens or 0) + (fb.input_tokens or 0),
        output_tokens=(partial_usage.output_tokens or 0) + (fb.output_tokens or 0),
        total_tokens=(partial_usage.total_tokens or 0) + (fb.total_tokens or 0),
    )


def _stream_logging(stream: object) -> "LiteLLMLogging | None":
    from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLogging

    logging_obj: Final = getattr(stream, "logging_obj", getattr(stream, "litellm_logging_obj", None))
    return logging_obj if isinstance(logging_obj, LiteLLMLogging) else None


def _anthropic_stream_logging(stream: object) -> "LiteLLMLogging | None":
    if isinstance(stream, FallbackAwareAnthropicMessagesStream):
        return stream.source_logging
    return _stream_logging(stream)


def _cost_breakdown_of(stream: object) -> CostBreakdown | None:
    logging_obj: Final = _stream_logging(stream)
    return None if logging_obj is None else logging_obj.cost_breakdown


@dataclasses.dataclass(frozen=True, slots=True)
class _PricedPartial:
    event: "ResponseIncompleteEvent"
    breakdown: CostBreakdown | None
    priced: bool

    @property
    def billed(self) -> "ResponsesAPIResponse":
        from litellm.responses.mcp.round_billing import billed_nothing

        return self.event.response if self.priced else billed_nothing(self.event.response)


def _priced_partial(stream: object) -> _PricedPartial | None:
    from litellm.responses.mcp.round_billing import has_billed_cost
    from litellm.responses.streaming_iterator import partial_responses_incomplete_event_on_disconnect

    event: Final = partial_responses_incomplete_event_on_disconnect(stream)
    if event is None:
        return None
    priced: Final = has_billed_cost(event.response)
    return _PricedPartial(event, _cost_breakdown_of(stream) if priced else None, priced)


def _held_partial(stream: object) -> _PricedPartial | None:
    logging_obj: Final = _stream_logging(stream)
    if logging_obj is None:
        return _priced_partial(stream)
    with logging_obj.pricing_left_unrecorded():
        return _priced_partial(stream)


def _breakdown_of_both(primary: _PricedPartial, current: _PricedPartial) -> CostBreakdown | None:
    from litellm.responses.mcp.round_billing import summed_cost_breakdown

    if not primary.priced:
        return current.breakdown
    if not current.priced:
        return primary.breakdown
    return summed_cost_breakdown(primary.billed, primary.breakdown, current.billed, current.breakdown)


def _billed_for_both_deployments(primary: _PricedPartial, current: _PricedPartial | None) -> _PricedPartial:
    from litellm.responses.mcp.round_billing import billed_for_every_round

    if current is None:
        return _PricedPartial(
            primary.event.model_copy(update={"response": primary.billed}), primary.breakdown, primary.priced
        )
    billed: Final = _usage_cost_as_billed(
        billed_for_every_round(primary.billed, primary.breakdown, current.billed, current.breakdown)
    )
    return _PricedPartial(
        current.event.model_copy(update={"response": billed}), _breakdown_of_both(primary, current), True
    )


def _usage_cost_as_billed(billed: "ResponsesAPIResponse") -> "ResponsesAPIResponse":
    hidden_params: Final = dict(get_hidden_params(billed) or {})
    cost: Final = hidden_params.get("response_cost")
    if billed.usage is None or not isinstance(cost, (int, float)):
        return billed
    stamped: Final = billed.model_copy(update={"usage": billed.usage.model_copy()})
    set_hidden_params(stamped, hidden_params)
    stamp_litellm_bill_on_usage(stamped, stamped.usage, float(cost))
    return stamped


def _params_sent_to_deployment(attempt: StreamAttempt, deployment_id: object) -> Mapping[str, object]:
    """The request as the deployment received it, merged in the order the attempt applies."""
    return attempt.core.params_sent_to_deployment(attempt.request, deployment_id)


class FallbackResponsesStreamWrapper(BaseResponsesAPIStreamingIterator):
    """Subclasses the base iterator only for isinstance checks; iteration is the generator's."""

    fallback_headers_adopted: bool = False

    def __init__(  # pyright: ignore[reportMissingSuperCall]  # no httpx response of its own
        self,
        async_generator: AsyncGenerator[object, None],
        attempt: StreamAttempt,
        source_iterator: BaseResponsesAPIStreamingIterator,
    ) -> None:
        self._async_generator: Final = async_generator
        self._closer: Final = AsyncStreamCloser()
        self.attempt: Final = attempt
        self._source_iterator: Final = source_iterator
        self._iteration_started = False
        self._billing_source: object = source_iterator
        self._primary_partial: _PricedPartial | None = None
        self._last_sequence_number = -1
        self.response = getattr(source_iterator, "response", None)  # pyright: ignore[reportAttributeAccessIssue]  # copied from the source
        self.model = getattr(source_iterator, "model", None)  # pyright: ignore[reportAttributeAccessIssue]  # see above
        self.logging_obj = getattr(
            source_iterator, "logging_obj", getattr(source_iterator, "litellm_logging_obj", None)
        )  # pyright: ignore[reportAttributeAccessIssue]  # see above
        self.finished = False
        self.responses_api_provider_config = getattr(source_iterator, "responses_api_provider_config", None)  # pyright: ignore[reportAttributeAccessIssue]  # see above
        self.completed_response = None
        self.start_time = getattr(source_iterator, "start_time", None) or datetime.now(timezone.utc).replace(
            tzinfo=None
        )
        self._failure_handled = False
        self._yielded_first_chunk = False
        self._generated_content = ""
        self._completed_response_cached = False
        self._completed_response_logged = False
        self._completed_response_cache_hit = None
        self._persist_completed_response_before_logging = True
        self._stream_created_time = time.time()
        self.litellm_metadata = getattr(source_iterator, "litellm_metadata", None)  # pyright: ignore[reportAttributeAccessIssue]  # see above
        self.custom_llm_provider = getattr(source_iterator, "custom_llm_provider", None)  # pyright: ignore[reportAttributeAccessIssue]  # see above
        self.request_data = getattr(source_iterator, "request_data", {}) or {}
        self.call_type = getattr(source_iterator, "call_type", None)  # pyright: ignore[reportAttributeAccessIssue]  # see above
        self._hidden_params = dict(getattr(source_iterator, "_hidden_params", None) or {})

    def adopt_fallback_headers(self, fallback_response: object) -> _Prepared:
        prepared: Final = _prepare_fallback_hidden_params(fallback_response)
        self._billing_source = fallback_response
        self._hidden_params = {**prepared[0], "additional_headers": prepared[1]}
        self.fallback_headers_adopted = True
        return prepared

    def provider_request_ids(self) -> httpx.Headers | None:
        from litellm.responses.streaming_iterator import provider_request_id_headers_of_responses_stream

        return provider_request_id_headers_of_responses_stream(self._billing_source)

    def record_relayed_reasoning(self, reasoning: str) -> None:
        if isinstance(self._billing_source, BaseResponsesAPIStreamingIterator):
            self._billing_source.record_relayed_reasoning(reasoning)

    def record_relayed_web_search_call(self, call: ResponseFunctionWebSearch) -> None:
        if isinstance(self._billing_source, BaseResponsesAPIStreamingIterator):
            self._billing_source.record_relayed_web_search_call(call)

    def usage_with_missing_counts_filled(self, usage: object) -> "ResponseAPIUsage | None":
        if isinstance(self._billing_source, BaseResponsesAPIStreamingIterator):
            return self._billing_source.usage_with_missing_counts_filled(usage)
        return None

    def hold_primary_partial(self) -> None:
        self._primary_partial = _held_partial(self._source_iterator)

    def outlive_consumer_until_settled(self) -> None:
        from litellm.responses.streaming_iterator import keep_responses_stream_open_for_disconnect_drain

        keep_responses_stream_open_for_disconnect_drain(self._source_iterator)

    async def settle_after_consumer_left(self, *, drain: bool) -> bool:
        from litellm.responses.streaming_iterator import settle_responses_stream_after_consumer_left

        primary_alone: Final = self._billing_source is self._source_iterator and self._primary_partial is None
        return await settle_responses_stream_after_consumer_left(self._source_iterator, drain=drain and primary_alone)

    def partial_response_on_disconnect(self) -> "ResponseIncompleteEvent | None":
        from litellm.responses.streaming_iterator import partial_responses_incomplete_event_on_disconnect

        fallback_connected: Final = self._billing_source is not self._source_iterator
        if not fallback_connected and self._primary_partial is None:
            return partial_responses_incomplete_event_on_disconnect(self._source_iterator)
        current: Final = _priced_partial(self._billing_source) if fallback_connected else None
        primary: Final = self._primary_partial or _priced_partial(self._source_iterator)
        if primary is None:
            return None if current is None else current.event
        billed: Final = _billed_for_both_deployments(primary, current)
        billing_logging: Final = _stream_logging(self)
        if billing_logging is not None:
            billing_logging.cost_breakdown = billed.breakdown
        return billed.event

    def __aiter__(self) -> "FallbackResponsesStreamWrapper":
        return self

    @property
    def yielded_first_chunk(self) -> bool:
        return self._yielded_first_chunk

    async def __anext__(self) -> object:  # pyright: ignore[reportIncompatibleMethodOverride]  # yields what the stream yields
        self._iteration_started = True
        try:
            chunk: Final = await self._async_generator.__anext__()
        except StopAsyncIteration:
            if self.completed_response is None:
                self.completed_response = getattr(self._source_iterator, "completed_response", None)
            raise
        if self.completed_response is None and getattr(chunk, "type", None) in _RESPONSES_TERMINAL_EVENT_TYPES:
            self.completed_response = chunk  # pyright: ignore[reportAttributeAccessIssue]  # the terminal event
        self._yielded_first_chunk = True
        sequence_number: Final = getattr(chunk, "sequence_number", None)
        if not isinstance(sequence_number, int):
            return chunk
        if not self.fallback_headers_adopted:
            self._last_sequence_number = max(self._last_sequence_number, sequence_number)
            return chunk
        self._last_sequence_number = max(self._last_sequence_number + 1, sequence_number)
        if self._last_sequence_number == sequence_number:
            return chunk
        return chunk.model_copy(update={"sequence_number": self._last_sequence_number})  # pyright: ignore[reportAttributeAccessIssue, reportUnknownMemberType, reportUnknownVariableType]  # a response event, the only item with a sequence_number

    def close(self) -> None:
        close_async_stream(self.aclose)

    async def aclose(self) -> None:
        await self._closer.aclose(self._close_stream)

    async def _close_stream(self) -> None:
        try:
            await self._async_generator.aclose()
        finally:
            if not self._iteration_started:
                await _close_responses_source(self.attempt, self._source_iterator)


async def _close_responses_source(attempt: StreamAttempt, source: BaseResponsesAPIStreamingIterator) -> None:
    with anyio.CancelScope(shield=True):
        try:
            await aclose_if_supported(source)
        except Exception as exc:  # noqa: BLE001  # closing is best-effort
            verbose_router_logger.debug("stream_with_fallbacks(aresponses): error closing source: %s", exc)
        finally:
            if not isinstance(source, _OwnsAsyncStreamCleanup):
                await attempt.release_stream_resources()


_ResponsesWrapperRef: TypeAlias = "weakref.ref[FallbackResponsesStreamWrapper]"


def _hold_primary_partial(wrapper_ref: _ResponsesWrapperRef) -> None:
    wrapper: Final = wrapper_ref()
    if wrapper is not None:
        wrapper.hold_primary_partial()


def _adopt_responses_fallback_headers(wrapper_ref: _ResponsesWrapperRef, fallback_response: object) -> _Prepared:
    wrapper: Final = wrapper_ref()
    if wrapper is None:
        return _prepare_fallback_hidden_params(fallback_response)
    return wrapper.adopt_fallback_headers(fallback_response)


def _responses_stream_fallback_error(
    stream_error: "MidStreamFallbackError | litellm_exceptions.ContextWindowExceededError",
    source_iterator: BaseResponsesAPIStreamingIterator,
    wrapper_ref: _ResponsesWrapperRef,
) -> MidStreamFallbackError:
    if not _is_context_window(stream_error):
        return cast("MidStreamFallbackError", stream_error)  # cast-ok: not a context window error
    wrapper: Final = wrapper_ref()
    return _context_window_stream_fallback_error(
        stream_error,
        source_iterator.model or "",
        source_iterator.custom_llm_provider or "",
        wrapper is not None and wrapper.yielded_first_chunk,
    )


def _open_responses_stream(
    attempt: StreamAttempt,
    source: BaseResponsesAPIStreamingIterator,
    deadline: float | None,
    expired: Callable[[], MidStreamFallbackError],
) -> object:
    hold_slot: Final = attempt.slot is not None and not is_cached_stream_response(source)
    if not attempt.request.get("stream"):
        if not hold_slot:
            return source
        attempt.hold_stream_slot(source)
        return _hold_async_stream_lease(attempt, source)
    wrapper: Final = wrap_responses_stream(attempt, source, deadline, expired)
    if hold_slot:
        attempt.hold_stream_slot(source)
    if isinstance(source, _OwnsAsyncStreamCleanup):
        _transfer_async_pod_lease(attempt, source.async_stream_cleanup)
    else:
        attempt.hold_pod_lease()
    return wrapper


def wrap_responses_stream(  # noqa: C901  # one function per Python wrapper it ports
    attempt: StreamAttempt,
    response: BaseResponsesAPIStreamingIterator,
    deadline: float | None = None,
    expired: Callable[[], MidStreamFallbackError] | None = None,
) -> BaseResponsesAPIStreamingIterator:
    """``_aresponses_streaming_iterator``: pre-output lifecycle events are held while a fallback can take
    over; a mid-stream error falls back through the core, continuing after text."""
    source_iterator: Final = response
    first_output_timed: Final = deadline is not None and expired is not None
    attempt.take_outcome()

    def background_stream_can_release(item: object) -> bool:
        from litellm.responses.streaming_iterator import ResponsesAPIStreamingIterator

        if (
            type(source_iterator) is not ResponsesAPIStreamingIterator
            or source_iterator.custom_llm_provider != "openai"
        ):
            return False
        if not _responses_event_announces_background_run(item):
            return False
        return not attempt.can_fall_back()

    def is_model_output(item: object) -> bool:
        return source_iterator.started_tool_call or _responses_event_is_model_output(item)

    async def stream_with_fallbacks() -> AsyncGenerator[object, None]:
        held: tuple[object, ...] = ()  # rebind-ok: flushed at first output, dropped on fallback
        response_id_exposed = False  # rebind-ok: set once, before an early-released event is yielded
        output_started = False  # rebind-ok: set at the first event that is not held
        try:
            source: Final = cast("AsyncIterator[object]", source_iterator)  # cast-ok: an async stream
            items: Final = (
                _until_first_output(source, deadline, is_model_output, expired)
                if deadline is not None and expired is not None
                else source
            )
            async for item in _areported(
                attempt,
                items,
                lambda last: _responses_total_tokens(last, source_iterator),
                cache_read_tokens=lambda last: _usage_cache_read_tokens(_responses_usage(last, source_iterator)),
            ):
                if not response_id_exposed and background_stream_can_release(item):
                    response_id_exposed = True
                if (
                    not output_started
                    and not response_id_exposed
                    and _responses_holds_before_output(item, len(held), is_model_output if first_output_timed else None)
                ):
                    held = (*held, item)
                    continue
                for held_event in held:
                    yield held_event
                held = ()
                output_started = True
                yield item
            for held_event in held:
                yield held_event
        except (MidStreamFallbackError, litellm_exceptions.ContextWindowExceededError) as stream_error:
            # no frame local for the error: its traceback holds this frame, so one would pin the request
            if response_id_exposed:
                _raise_released_stream_error(
                    attempt, _responses_stream_fallback_error(stream_error, source_iterator, wrapper_ref)
                )
            async with contextlib.aclosing(
                _responses_recover_stream_error(
                    attempt,
                    _responses_stream_fallback_error(stream_error, source_iterator, wrapper_ref),
                    source_iterator,
                    wrapper_ref,
                    held,
                    output_started,
                )
            ) as recovered_stream:
                async for recovered_item in recovered_stream:
                    yield recovered_item
        except Exception as stream_error:  # noqa: BLE001  # re-raised, with the walk's outcome on a fallback hop
            for held_event in held:
                yield held_event
            _raise_stream_failure(attempt, stream_error, before_content=not output_started)
        finally:
            attempt.explain_failure = None  # it holds the walk, which holds this stream
            await _close_responses_source(attempt, source_iterator)

    wrapper: Final = FallbackResponsesStreamWrapper(
        _alogging_fallbacks(
            attempt, stream_with_fallbacks(), lambda item: getattr(item, "type", None) in _RESPONSES_FAILURE_EVENT_TYPES
        ),
        attempt,
        source_iterator,
    )
    wrapper_ref: Final[_ResponsesWrapperRef] = weakref.ref(wrapper)
    return wrapper


def _raise_released_stream_error(attempt: StreamAttempt, e: MidStreamFallbackError) -> NoReturn:
    """A background stream whose response id is already out raises its provider error as is; a content
    policy refusal before output reads as the router's error would after the walk found no fallback."""
    from litellm.litellm_core_utils.routing_common_utils import format_content_policy_no_fallback_note
    from litellm.router_utils.fallback_event_handlers import fallback_lookup_groups, fallbacks_disabled_for_request

    original: Final = e.original_exception
    request: Final = attempt.request
    model_group: Final = request.get("model")
    if (
        attempt.core._host.dynamic().expose_router_debug_in_errors  # pyright: ignore[reportPrivateUsage]  # the attempt's own core
        and isinstance(original, litellm_exceptions.ContentPolicyViolationError)
        and isinstance(model_group, str)
        and not fallbacks_disabled_for_request(request)
        and _mid_stream_error_before_output(e)
    ):
        walked: Final = attempt.core._walked_fallbacks  # pyright: ignore[reportPrivateUsage]  # the attempt's own core
        original.message += format_content_policy_no_fallback_note(
            model_group,
            fallback_lookup_groups(request, model_group),
            request.get("content_policy_fallbacks", walked.get("content_policy_fallbacks")),
            request.get("fallbacks", walked.get("fallbacks")),
            attempt.depth > 0,
        )
    _raise_original_mid_stream_error(e)


def _responses_continuation_request(
    attempt: StreamAttempt, e: MidStreamFallbackError, source_iterator: BaseResponsesAPIStreamingIterator
) -> Mapping[str, object] | None:
    """The request a fallback continues from once a Responses stream broke after text, or None before
    output. Raises the primary's error when the output is constrained, a tool call began, a content
    filter cut it, or the output ceiling is spent."""
    from litellm.litellm_core_utils.token_counter import (
        token_counter,  # pyright: ignore[reportUnknownVariableType]  # untyped tokenizer argument
    )
    from litellm.router_utils.pre_call_checks.continuation_prefill_check import (
        RESPONSES_CONTINUATION_KWARG,
        ResponsesContinuation,
        constrains_responses_continuation,
        continuation_output_ceilings,
        responses_continuation_input,
    )

    if source_iterator.started_tool_call:
        _raise_original_mid_stream_error(e)
    if _mid_stream_error_before_output(e):
        return None
    if isinstance(e.original_exception, litellm_exceptions.ContentPolicyViolationError):
        _raise_original_mid_stream_error(e)
    cut_deployment_id: Final = (get_hidden_params(source_iterator) or {}).get("model_id")
    if constrains_responses_continuation(_params_sent_to_deployment(attempt, cut_deployment_id)):
        _raise_original_mid_stream_error(e)
    request: Final = attempt.request
    earlier: Final = request.get(RESPONSES_CONTINUATION_KWARG)
    continuation: Final = (
        earlier.extended(e.generated_content)
        if isinstance(earlier, ResponsesContinuation)
        else ResponsesContinuation(request.get("input"), e.generated_content)
    )
    emitted_tokens: Final = token_counter(model=e.model or "", text=e.generated_content)
    reduced: Final = continuation_output_ceilings(request, emitted_tokens)
    if reduced is None:
        _raise_original_mid_stream_error(e)
    return {
        **request,
        **reduced,
        RESPONSES_CONTINUATION_KWARG: continuation,
        "input": responses_continuation_input(continuation),
    }


def _responses_stream_retries(
    attempt: StreamAttempt,
    e: MidStreamFallbackError,
    source_iterator: BaseResponsesAPIStreamingIterator,
    output_started: bool,
) -> bool:
    """Whether a broken Responses stream retries in its own group first: it broke before the client
    received any event and before a tool call, with an error the retry rule takes (408, 409, 429, 5xx,
    or no status), as a ``/v1/messages`` stream does. After output the continuation fallback takes over
    instead."""
    if output_started or not _mid_stream_error_before_output(e) or source_iterator.started_tool_call:
        return False
    status_code: Final = _stream_raised_error_status(_mid_stream_retry_trigger(e))
    return status_code is None or attempt.should_retry_status(status_code)


async def _close_superseded_responses_source(source_iterator: BaseResponsesAPIStreamingIterator) -> None:
    from litellm.responses.streaming_iterator import settle_responses_stream_after_consumer_left

    with anyio.CancelScope(shield=True), contextlib.suppress(Exception):
        _ = await settle_responses_stream_after_consumer_left(source_iterator, drain=False)
        await aclose_if_supported(source_iterator)


def _responses_recovery_may_take_over(
    attempt: StreamAttempt,
    e: MidStreamFallbackError,
    source_iterator: BaseResponsesAPIStreamingIterator,
    output_started: bool,
) -> bool:
    if _responses_stream_retries(attempt, e, source_iterator, output_started):
        return True
    if output_started and _mid_stream_error_before_output(e):
        return False
    policy: Final = attempt.policy()
    return any(policy.get(flag) is True for flag in ("can_fall_back", "refusal_fallback", "context_window_fallback"))


async def _responses_recover_stream_error(
    attempt: StreamAttempt,
    e: MidStreamFallbackError,
    source_iterator: BaseResponsesAPIStreamingIterator,
    wrapper_ref: _ResponsesWrapperRef,
    held: tuple[object, ...],
    output_started: bool,
) -> AsyncGenerator[object, None]:
    """A Responses stream that broke before any output is retried in its own group, then falls back
    with the newest failure once the retries are spent. The primary's held lifecycle events are dropped
    when a retry or a fallback answers."""
    if _responses_recovery_may_take_over(attempt, e, source_iterator, output_started):
        _hold_primary_partial(wrapper_ref)
    last_error: MidStreamFallbackError = e  # rebind-ok: the newest failure once a retry also failed
    if _responses_stream_retries(attempt, e, source_iterator, output_started):
        await _close_superseded_responses_source(source_iterator)
        await attempt.failure_recorded()
        trigger: Final = _mid_stream_retry_trigger(e)
        retried: Final = await attempt.retry(trigger)
        if not isinstance(retried, BaseException):
            async for retried_item in _responses_yield_retried(retried, wrapper_ref, attempt.explain_failure):
                yield retried_item
            return
        _raise_a_guardrail_block(retried, trigger)
        if retried is not trigger:
            last_error = _stream_pre_content_error(  # rebind-ok: the retry failed again, so its failure is the newest
                retried if isinstance(retried, Exception) else e, e.model or "", e.llm_provider
            )
    async with contextlib.aclosing(
        _responses_fallback_attempt(attempt, last_error, source_iterator, wrapper_ref, held, output_started)
    ) as fallback_stream:
        async for fallback_item in fallback_stream:
            yield fallback_item


async def _responses_yield_retried(
    retried: tuple[object, int, int],
    wrapper_ref: _ResponsesWrapperRef,
    explain_failure: "Callable[[BaseException], tuple[str, str] | None] | None",
) -> AsyncGenerator[object, None]:
    """Hands a same-group retry's stream to the client through the wrapper, with the retry's headers, and
    closes it after. A retried stream that breaks again counts on from the retries already made, and when
    it recovers onto another source (its own fallback) the wrapper and the events follow that source."""
    response, attempted, budget = retried
    inner_attempt: Final = getattr(response, "attempt", None)
    if isinstance(inner_attempt, StreamAttempt):
        inner_attempt.attempted_retries = attempted
        inner_attempt.committed_budget = budget
        inner_attempt.explain_failure = explain_failure

    served_as: Final = _prepare_fallback_hidden_params(wrapper_ref())[1].get("x-litellm-model-group")

    def follow_source() -> _Prepared:
        prepared: Final = _adopt_responses_fallback_headers(wrapper_ref, response)
        if served_as is not None:
            _ = prepared[1].setdefault("x-litellm-model-group", served_as)
        wrapper: Final = wrapper_ref()
        if wrapper is None:
            return prepared
        newest: Final = prepared[1].get("x-litellm-attempted-retries")
        _ = add_retry_headers_to_response(
            response=wrapper,
            attempted_retries=max(attempted, newest) if isinstance(newest, int) else attempted,
            max_retries=budget,
        )
        return prepared

    followed: _Prepared = follow_source()  # rebind-ok: refreshed when the retried stream changes its source
    source: object = getattr(response, "_billing_source", None)  # rebind-ok: the retried stream's current source
    try:
        if hasattr(response, "__aiter__"):
            async for retried_item in cast("AsyncIterator[object]", response):  # cast-ok: __aiter__ checked above
                if (current_source := getattr(response, "_billing_source", None)) is not source:
                    source = current_source
                    followed = follow_source()
                _apply_fallback_hidden_params_to_item(retried_item, followed)
                yield retried_item
        else:
            yield response
    finally:
        if hasattr(response, "aclose"):
            with anyio.CancelScope(shield=True):
                try:
                    await aclose_if_supported(response)
                except Exception as exc:  # noqa: BLE001  # closing is best-effort
                    verbose_router_logger.debug("stream_with_fallbacks(aresponses): error closing retry: %s", exc)


async def _responses_fallback_attempt(
    attempt: StreamAttempt,
    e: MidStreamFallbackError,
    source_iterator: BaseResponsesAPIStreamingIterator,
    wrapper_ref: _ResponsesWrapperRef,
    held: tuple[object, ...],
    output_started: bool,
) -> AsyncGenerator[object, None]:
    """Re-enters the fallback walk for a mid-stream Responses error. The primary's held lifecycle events
    reach the client only when no fallback lands."""
    from litellm.router_utils.pre_call_checks.continuation_prefill_check import ResponsesContinuationSeam

    if output_started and _mid_stream_error_before_output(e):
        _raise_original_mid_stream_error(e)
    continued: Final = _responses_continuation_request(attempt, e, source_iterator)
    seam: Final = ResponsesContinuationSeam(e.generated_content if continued is not None else "")
    partial_usage: Final = _extract_partial_responses_usage(source_iterator)
    trigger: Final = _fallback_trigger(
        e, (litellm_exceptions.ContentPolicyViolationError, litellm_exceptions.ContextWindowExceededError)
    )
    trigger_message: Final = trigger.message if isinstance(trigger, MidStreamFallbackError) else None
    fallback_response: object = None  # rebind-ok: set once a fallback answered, closed at the end
    fallback_yielded = False  # rebind-ok: flipped on the first fallback item
    try:
        await _close_superseded_responses_source(source_iterator)
        fallback_response = await attempt.fallback(trigger, continued)  # rebind-ok: rebound as the stream advances
        hop: Final = getattr(fallback_response, "attempt", None)
        if output_started and isinstance(hop, StreamAttempt):
            hop.explain_failure = None
        prepared: Final = _adopt_responses_fallback_headers(wrapper_ref, fallback_response)
        if hasattr(fallback_response, "__aiter__"):
            spliced: Final = cast(  # cast-ok: the fallback's events
                "AsyncIterator[object]",
                seam.splice(fallback_response),  # pyright: ignore[reportArgumentType]  # an async stream
            )
            async for fallback_item in spliced:
                _apply_fallback_hidden_params_to_item(fallback_item, prepared)
                if partial_usage is not None:
                    _combine_responses_fallback_usage(fallback_item, partial_usage)
                fallback_yielded = True
                yield fallback_item
        else:
            fallback_yielded = True  # rebind-ok: rebound as the stream advances
            yield fallback_response
    except Exception as fallback_error:  # noqa: BLE001  # as the Python wrapper: logged, then the stream's error raises
        with routed_request_correlation(attempt.request):
            verbose_router_logger.error("Responses streaming fallback also failed: %s", fallback_error)
        if not fallback_yielded:
            for held_event in held:
                yield held_event
        _raise_stream_failure(
            attempt, fallback_error, not output_started and continued is None and not fallback_yielded, trigger_message
        )
    finally:
        if fallback_response is not None and hasattr(fallback_response, "aclose"):
            with anyio.CancelScope(shield=True):
                try:
                    await fallback_response.aclose()  # pyright: ignore[reportAttributeAccessIssue, reportUnknownMemberType]  # checked above
                except Exception as exc:  # noqa: BLE001  # closing is best-effort
                    verbose_router_logger.debug("stream_with_fallbacks(aresponses): error closing fallback: %s", exc)


def _reported_transcription_stream(attempt: StreamAttempt, response: object) -> object:
    """A transcription stream reports its attempt's outcome when it ends: a stream that fails after it
    opened cools its deployment down by the rules, as the router's failure callback does."""
    from litellm.litellm_core_utils.audio_utils.transcription_streaming import LoggingAsyncTranscriptionStream

    if not isinstance(response, LoggingAsyncTranscriptionStream):
        return response
    attempt.take_outcome()
    response._iterator = _areported(attempt, response._iterator, lambda _last: 0)  # pyright: ignore[reportPrivateUsage, reportAttributeAccessIssue]  # the stream's own iterator, wrapped
    return response


def _reported_speech_stream(attempt: StreamAttempt, response: object) -> object:
    """A speech response still pulling audio from the provider keeps its deployment's slot until the
    audio ends and reports its attempt's outcome then: a read that fails counts against the deployment
    and cools it down by the rules, as the router's failure callback does, and a caller hanging up
    counts nothing against it. A buffered response is done at the attempt, which counts it as any other."""

    def report(end: StreamEnd) -> None:
        match end:
            case StreamFailed(error=error):
                attempt.report_failure(error)
            case StreamCompleted() | StreamClosedEarly():
                attempt.report_success(0, response)

    slot: Final = attempt.slot if attempt.slot is not None else contextlib.ExitStack()
    if hold_slot_until_closed(response, slot, report, attempt.aclose_pod_lease):
        attempt.take_outcome()
        attempt.hold_pod_lease()
    return response


# --- the attempt hook ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True, slots=True)
class FirstOutputDeadline:
    seconds: float
    at: float


@dataclasses.dataclass(frozen=True, slots=True)
class SyncFirstOutputDeadline:
    seconds: float
    due: FirstOutputDue


@dataclasses.dataclass(frozen=True, slots=True)
class FirstOutputMissed:
    deadline: FirstOutputDeadline | SyncFirstOutputDeadline


def _streams_model_output(op: str, request: Mapping[str, object], kwargs: Mapping[str, object]) -> bool:
    if not kwargs.get("stream"):
        return False
    if op == "aresponses":
        return bool(request.get("stream")) and request.get("background") is not True
    return op in ("acompletion", "completion", "atext_completion", "aanthropic_messages", "anthropic_messages")


def _first_output_seconds(op: str, request: Mapping[str, object], kwargs: Mapping[str, object]) -> float | None:
    from litellm.router_rust.invoke.shaping import stream_ttft_timeout

    seconds: Final = stream_ttft_timeout(kwargs, {})
    return seconds if seconds is not None and _streams_model_output(op, request, kwargs) else None


def first_output_deadline(
    op: str, request: Mapping[str, object], kwargs: Mapping[str, object]
) -> FirstOutputDeadline | None:
    """``stream_ttft_timeout`` counted from now, when a streamed attempt's provider call starts."""
    seconds: Final = _first_output_seconds(op, request, kwargs)
    return None if seconds is None else FirstOutputDeadline(seconds=seconds, at=anyio.current_time() + seconds)


def _sync_first_output_deadline_in(attempt: StreamAttempt, seconds: float) -> SyncFirstOutputDeadline:
    return SyncFirstOutputDeadline(
        seconds=seconds,
        due=FirstOutputDue(seconds=seconds, missed=lambda: _first_output_timeout(attempt, seconds)),
    )


def first_output_deadline_sync(
    op: str, request: Mapping[str, object], attempt: StreamAttempt
) -> SyncFirstOutputDeadline | None:
    seconds: Final = _first_output_seconds(op, request, attempt.kwargs)
    return None if seconds is None else _sync_first_output_deadline_in(attempt, seconds)


def _shared_logging(attempt: StreamAttempt) -> "LiteLLMLogging | None":
    from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLogging

    shared: Final = attempt.kwargs.get("litellm_logging_obj")
    return shared if isinstance(shared, LiteLLMLogging) else None


def _call_logging_its_miss_once(attempt: StreamAttempt, due: FirstOutputDue, call: Callable[[], _ItemT]) -> _ItemT:
    with resent_on(is_stream_ttft_expiry) if _shared_logging(attempt) is not None else contextlib.nullcontext():
        return call_due_by(due, call)


def answered_before_sync(
    call: Callable[[], _ItemT], deadline: SyncFirstOutputDeadline | None, attempt: StreamAttempt
) -> "_ItemT | FirstOutputMissed":
    if deadline is None:
        return call()
    due: Final = deadline.due
    try:
        return _call_before(
            lambda: _call_logging_its_miss_once(attempt, due, call),
            due,
            lambda late: _log_late_answer_miss_then_close(attempt, due, late),
        )
    except _FirstOutputReadAbandoned:
        return FirstOutputMissed(deadline)


def _log_late_answer_miss_then_close(attempt: StreamAttempt, due: FirstOutputDue, late: object) -> None:
    if _shared_logging(attempt) is None:
        _log_first_output_miss_sync(attempt, _stream_logging(late), None, due.missed())
    close_if_supported(late)


async def answered_before(
    pending: Awaitable[_ItemT], deadline: FirstOutputDeadline | None
) -> "_ItemT | FirstOutputMissed":
    """The provider call's answer, or ``FirstOutputMissed`` when it has not answered by ``deadline``: a
    provider that holds its response headers until output is ready stalls here, before any stream exists."""
    if deadline is None:
        return await pending
    with anyio.CancelScope(deadline=deadline.at):
        return await pending
    return FirstOutputMissed(deadline)


def _first_output_expired(attempt: StreamAttempt, seconds: float | None, cut_stream: object) -> MidStreamFallbackError:
    return _first_output_expiry_logged(
        attempt, seconds, lambda timeout: _log_first_output_miss(attempt, timeout, cut_stream)
    )


def _first_output_timeout(attempt: StreamAttempt, seconds: float | None) -> litellm_exceptions.Timeout:
    from litellm.litellm_core_utils.get_llm_provider_logic import inferred_provider

    model: Final = str(attempt.kwargs.get("model", attempt.group))
    provider: Final = str(attempt.kwargs.get("custom_llm_provider") or inferred_provider(model) or "")
    timeout: Final = litellm_exceptions.Timeout(
        message=f"No model output within stream_ttft_timeout={seconds}s", model=model, llm_provider=provider
    )
    timeout.stream_ttft_expired = True  # pyright: ignore[reportAttributeAccessIssue]  # router-owned expiry marker
    timeout.stream_ttft_client_side = attempt.kwargs.get("client_side_stream_ttft_timeout") is True  # pyright: ignore[reportAttributeAccessIssue]  # who chose the deadline that fired
    return timeout


def _first_output_expiry_logged(
    attempt: StreamAttempt, seconds: float | None, log_miss: Callable[[Exception], None]
) -> MidStreamFallbackError:
    timeout: Final = _first_output_timeout(attempt, seconds)
    log_miss(timeout)
    return _stream_pre_content_error(timeout, timeout.model or "", timeout.llm_provider or "")


def _cut_chat_stream(cut_stream: object) -> CustomStreamWrapper | None:
    from litellm.responses.litellm_completion_transformation.streaming_iterator import (
        LiteLLMCompletionStreamingIterator,
    )

    match cut_stream:
        case CustomStreamWrapper():
            return cut_stream
        case LiteLLMCompletionStreamingIterator():
            return cut_stream.litellm_custom_stream_wrapper
        case _:
            return None


def _log_first_output_miss(attempt: StreamAttempt, timeout: Exception, cut_stream: object) -> None:
    """Run the failure callbacks for a missed deadline: the router abandons the provider call or stream
    before it fails, so nothing else logs this attempt's failure."""
    from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLogging

    logging_obj: Final = attempt.kwargs.get("litellm_logging_obj")
    if not isinstance(logging_obj, LiteLLMLogging):
        return
    chat_stream: Final = _cut_chat_stream(cut_stream)
    partial: Final = chat_stream.partial_response() if chat_stream is not None else None
    if isinstance(partial, ModelResponse):
        logging_obj.record_assembled_response_for_failure(partial)
    logging_obj.clear_completion_start_time()
    _ = _record_in_background(
        logging_obj.dispatch_attempt_failure_handlers(timeout, "".join(traceback.format_exception_only(timeout)))
    )


def _log_first_output_miss_sync(
    attempt: StreamAttempt, stream_logging: object, partial: object, timeout: Exception
) -> None:
    from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLogging

    shared: Final = _shared_logging(attempt)
    logging_obj: Final = shared or stream_logging
    if not isinstance(logging_obj, LiteLLMLogging):
        return
    if isinstance(partial, ModelResponse):
        logging_obj.record_assembled_response_for_failure(partial)
    logging_obj.clear_completion_start_time()
    logged_by: Final = logging_obj if shared is None else shared.attempt_scoped_copy()
    logged_by.failure_handler(timeout, "".join(traceback.format_exception_only(timeout)))


def first_output_expiry(attempt: StreamAttempt, missed: FirstOutputMissed) -> Exception:
    return _mid_stream_retry_trigger(_first_output_expired(attempt, missed.deadline.seconds, None))


def first_output_expiry_sync(attempt: StreamAttempt, missed: FirstOutputMissed) -> Exception:
    return _mid_stream_retry_trigger(
        _first_output_expiry_logged(
            attempt,
            missed.deadline.seconds,
            lambda timeout: _log_first_output_miss_sync(attempt, None, None, timeout),
        )
    )


async def open_attempt_stream(
    attempt: StreamAttempt, response: object, first_output: FirstOutputDeadline | None
) -> object:
    opened: Final = await _open_attempt_stream(attempt, response, first_output)
    if attempt.pod_lease is None or attempt.pod_lease.transferred:
        return opened
    if isinstance(opened, FileContentStreamingResult):
        leased_iterator: Final = _hold_async_stream_lease(attempt, opened.stream_iterator)
        return _with_file_iterator(opened, leased_iterator)
    return _hold_async_stream_lease(attempt, opened)


def _hold_async_stream_lease(attempt: StreamAttempt, opened: object) -> object:
    if isinstance(opened, _OwnsAsyncStreamCleanup):
        _transfer_async_pod_lease(attempt, opened.async_stream_cleanup)
        return opened
    if isinstance(opened, _AsyncStreamSource):
        stream: Final = _LeasedAsyncStream(opened)
        _transfer_async_pod_lease(attempt, stream.async_stream_cleanup)
        return stream
    return _hold_sync_stream_lease(attempt, opened)


def _with_file_iterator(response: FileContentStreamingResult, iterator: object) -> FileContentStreamingResult:
    if iterator is response.stream_iterator:
        return response
    if isinstance(iterator, (Iterator, AsyncIterator)):
        return FileContentStreamingResult(iterator, response.headers)  # pyright: ignore[reportArgumentType]  # the wrapper preserves the file's byte chunks
    return response


async def close_unclaimed_attempt_stream(response: object, attempt: StreamAttempt) -> None:
    stream: Final = response.stream_iterator if isinstance(response, FileContentStreamingResult) else response
    with anyio.CancelScope(shield=True):
        try:
            if isinstance(stream, SupportsAclose):
                await stream.aclose()
            else:
                await run_sync(close_if_supported, stream)
        except Exception as error:  # noqa: BLE001  # closing must not replace the handoff failure
            verbose_router_logger.debug("Error closing a stream before handoff: %s", error)
        finally:
            await attempt.aclose_pod_lease()


def close_unclaimed_attempt_stream_sync(response: object, attempt: StreamAttempt) -> None:
    stream: Final = response.stream_iterator if isinstance(response, FileContentStreamingResult) else response
    try:
        close_if_supported(stream)
    except Exception as error:  # noqa: BLE001  # closing must not replace the handoff failure
        verbose_router_logger.debug("Error closing a stream before handoff: %s", error)
    finally:
        attempt.close_pod_lease()


async def _open_attempt_stream(
    attempt: StreamAttempt, response: object, first_output: FirstOutputDeadline | None
) -> object:
    """What an attempt returns once its stream is wrapped: a chat, image or generateContent stream's first chunk is read
    here, so a stream that fails before any token raises inside the attempt."""
    from litellm.responses.streaming_iterator import BaseResponsesAPIStreamingIterator

    deadline: Final = first_output.at if first_output is not None else None
    seconds: Final = first_output.seconds if first_output is not None else None

    def expired() -> MidStreamFallbackError:
        return _first_output_expired(attempt, seconds, response)

    if attempt.op == "acompletion" and isinstance(response, CustomStreamWrapper):
        needs_fetch: Final = response.completion_stream is None and response.make_call is not None  # pyright: ignore[reportUnknownMemberType]  # untyped attributes
        if deadline is None and needs_fetch:
            await response.fetch_stream()

        async def read_with_cleanup(
            stream: CustomStreamWrapper, chat_deadline: float
        ) -> _FirstChunk[AsyncIterator[object]]:
            try:
                if needs_fetch:
                    fetch_scope: Final = anyio.CancelScope(deadline=chat_deadline)
                    with fetch_scope:
                        await stream.fetch_stream()
                    if fetch_scope.cancelled_caught:
                        raise _mid_stream_retry_trigger(expired())
                return await _aread_first_chunk(stream, chat_deadline, expired, _first_output_ends(attempt))
            except BaseException:
                with anyio.CancelScope(shield=True), contextlib.suppress(BaseException):
                    await stream.aclose()
                raise

        first_chunk: Final = (
            await _aread_first_chunk(response, deadline, expired)
            if deadline is None
            else await read_with_cleanup(response, deadline)
        )
        held_slot: Final = attempt.slot.pop_all() if attempt.slot is not None else contextlib.ExitStack()
        return wrap_chat_stream(attempt, response, first_chunk, held_slot)
    if isinstance(response, (AsyncImageStream, AsyncGoogleGenAIGenerateContentStreamingIterator)):
        await response.read_first_event()
        return response
    if attempt.op == "aspeech":
        return _reported_speech_stream(attempt, response)
    if not attempt.kwargs.get("stream"):
        return response
    if attempt.op == "atranscription":
        return _reported_transcription_stream(attempt, response)
    if attempt.op == "atext_completion":
        return await _open_text_completion_stream(attempt, response, first_output)
    if attempt.op == "aresponses" and isinstance(response, BaseResponsesAPIStreamingIterator):
        return _open_responses_stream(attempt, response, deadline, expired)
    if attempt.op in ("aanthropic_messages", "anthropic_messages") and hasattr(response, "__aiter__"):
        return wrap_anthropic_stream(
            attempt,
            cast("AsyncIterator[bytes]", response),  # cast-ok: a byte stream
            deadline,
            expired,
        )
    return response


@runtime_checkable
class _ReadsSourceStream(Protocol):
    @property
    def source_stream(self) -> object: ...


async def _open_text_completion_stream(
    attempt: StreamAttempt, response: object, first_output: FirstOutputDeadline | None
) -> object:
    from litellm.text_completions.streaming_iterator import TextCompletionStreamWrapper

    if first_output is None or not isinstance(response, TextCompletionStreamWrapper):
        return _reported_text_completion_stream(attempt, response)
    chunks: Final = cast("AsyncIterable[object]", response.completion_stream)  # cast-ok: an untyped attribute
    source: Final = chunks.source_stream if isinstance(chunks, _ReadsSourceStream) else None

    def expired() -> MidStreamFallbackError:
        return _first_output_expired(attempt, first_output.seconds, source)

    attempt.first_read_error_counts_nothing = True  # rebind-ok: the attempt carries how its failure is counted
    try:
        first_chunk: Final = await _aread_first_chunk(chunks, first_output.at, expired)
    except BaseException:
        with anyio.CancelScope(shield=True), contextlib.suppress(BaseException):
            await aclose_if_supported(chunks)
        raise
    return _reported_text_completion_stream(attempt, response, first_chunk)


def _reported_text_completion_stream(
    attempt: StreamAttempt, response: object, first_chunk: _FirstChunk[AsyncIterator[object]] | None = None
) -> object:
    """A text-completion stream reports its attempt's outcome when it ends, as litellm's logging
    does for it: a success with the stream's tokens, or a failure after the first chunk. One that
    fails before its first chunk counts nothing, as its logging carries no deployment then."""
    from litellm.text_completions.streaming_iterator import TextCompletionStreamWrapper

    if not isinstance(response, TextCompletionStreamWrapper):
        return response
    attempt.take_outcome()
    chunks: Final = cast("AsyncIterable[object]", response.completion_stream)  # cast-ok: an untyped attribute

    async def close() -> None:
        try:
            await aclose_if_supported(chunks)
        finally:
            await attempt.release_stream_resources()

    cached: Final = is_cached_stream_response(response)
    response.completion_stream = _areported(  # rebind-ok: the stream's own iterator, wrapped
        attempt,
        chunks if first_chunk is None else _achunks_with_first(chunks, first_chunk),
        _chat_total_tokens,
        fails_before_first_item=False,
        cache_read_tokens=_chat_cache_read_tokens,
    )
    if not cached and (attempt.slot is not None or attempt.pod_lease is not None):
        attempt.hold_stream_slot(response)
        response.set_async_close_callback(close)
        attempt.hold_pod_lease()
    return response


@runtime_checkable
class _OwnsAsyncStreamCleanup(Protocol):
    @property
    def async_stream_cleanup(self) -> AsyncStreamCleanup: ...


@runtime_checkable
class _AsyncStreamSource(Protocol):
    def __aiter__(self) -> AsyncIterator[object]: ...


class _LeasedAsyncStream:
    def __init__(self, source: _AsyncStreamSource) -> None:
        self.async_stream_cleanup: Final = AsyncStreamCleanup()
        self._source: Final = source
        self._iterator: Final = aiter(source)
        self._closer: Final = AsyncStreamCloser()
        hidden_params: Final = get_hidden_params(source)
        if hidden_params is not None:
            set_hidden_params(self, dict(hidden_params))

    def __getattr__(self, name: str) -> object:
        value: Final[object] = getattr(self._source, name)
        return value

    def __aiter__(self) -> "_LeasedAsyncStream":
        return self

    async def __anext__(self) -> object:
        async with self.async_stream_cleanup.close_on_iteration_end(self.aclose):
            return await anext(self._iterator)

    def close(self) -> None:
        close_async_stream(self.aclose)

    async def aclose(self) -> None:
        await self._closer.aclose(self._close_stream)

    async def _close_stream(self) -> None:
        try:
            try:
                if self._iterator is not self._source:
                    if isinstance(self._iterator, SupportsAclose):
                        await self._iterator.aclose()
                    elif isinstance(self._iterator, SupportsClose):
                        await run_sync(self._iterator.close)
            finally:
                if isinstance(self._source, SupportsAclose):
                    await self._source.aclose()
                elif isinstance(raw := getattr(self._source, "response", None), httpx.Response):
                    await raw.aclose()
                elif isinstance(self._source, SupportsClose):
                    await run_sync(self._source.close)
        finally:
            await self.async_stream_cleanup.aclose()


def _transfer_async_pod_lease(attempt: StreamAttempt, cleanup: AsyncStreamCleanup) -> None:
    cleanup.set_async_stream_close_callback(attempt.release_stream_resources)
    attempt.hold_pod_lease()


@runtime_checkable
class _OwnsSyncStreamCleanup(Protocol):
    @property
    def sync_stream_cleanup(self) -> SyncStreamCleanup: ...


@runtime_checkable
class _SyncStreamSource(Protocol):
    def __iter__(self) -> Iterator[object]: ...

    def __next__(self) -> object: ...


class _LeasedSyncStream:
    def __init__(self, source: _SyncStreamSource) -> None:
        self.sync_stream_cleanup: Final = SyncStreamCleanup()
        self._source: Final = source

    def __getattr__(self, name: str) -> object:
        value: Final[object] = getattr(self._source, name)
        return value

    def __iter__(self) -> "_LeasedSyncStream":
        return self

    def __next__(self) -> object:
        with self.sync_stream_cleanup.close_on_iteration_end(self.close):
            return next(self._source)

    def close(self) -> None:
        try:
            close_if_supported(self._source)
        finally:
            self.sync_stream_cleanup.close()

    async def aclose(self) -> None:
        try:
            if isinstance(self._source, SupportsAclose):
                await self._source.aclose()
            else:
                with anyio.CancelScope(shield=True):
                    await run_sync(close_if_supported, self._source)
        finally:
            with anyio.CancelScope(shield=True):
                await run_sync(self.sync_stream_cleanup.close)


def open_attempt_stream_sync(
    attempt: StreamAttempt, response: object, first_output: SyncFirstOutputDeadline | None
) -> object:
    try:
        return _open_attempt_stream_sync(attempt, response, first_output)
    finally:
        if first_output is not None:
            first_output.due.settle()


def _open_attempt_stream_sync(
    attempt: StreamAttempt, response: object, first_output: SyncFirstOutputDeadline | None
) -> object:
    if attempt.op == "completion" and isinstance(response, CustomStreamWrapper):
        if first_output is not None:
            return wrap_chat_stream_sync(attempt, response, _read_first_output_sync(attempt, response, first_output))
        if response.completion_stream is None and response.make_call is not None:  # pyright: ignore[reportUnknownMemberType]  # untyped attributes
            response.fetch_sync_stream()
        return wrap_chat_stream_sync(attempt, response, _read_first_chunk(response))
    if attempt.op == "completion" and first_output is not None and isinstance(response, Generator):
        chunks: Final = cast("Generator[object, None, None]", response)  # cast-ok: a provider's chunks
        return _hold_sync_stream_lease(attempt, _generator_read_from_first_output_sync(attempt, chunks, first_output))
    if isinstance(response, ImageStream):
        response.read_first_event()
    if isinstance(response, FileContentStreamingResult):
        leased_iterator: Final = _hold_sync_stream_lease(attempt, response.stream_iterator)
        return _with_file_iterator(response, leased_iterator)
    return _hold_sync_stream_lease(attempt, response)


def _hold_sync_stream_lease(attempt: StreamAttempt, response: object) -> object:
    if attempt.pod_lease is not None and not is_cached_stream_response(response):
        if hold_sync_text_stream_lease(response, attempt.pod_lease):
            return response
        if isinstance(response, _OwnsSyncStreamCleanup):
            response.sync_stream_cleanup.set_sync_close_callback(
                attempt.close_pod_lease, async_callback=attempt.aclose_pod_lease
            )
            attempt.hold_pod_lease()
        elif isinstance(response, _SyncStreamSource):
            stream: Final = _LeasedSyncStream(response)
            stream.sync_stream_cleanup.set_sync_close_callback(attempt.close_pod_lease)
            attempt.hold_pod_lease()
            return stream
    return response


def is_cached_stream_response(response: object) -> bool:
    from litellm.litellm_core_utils.hidden_params import served_from_cache

    return served_from_cache(response) or served_from_cache(getattr(response, "completion_stream", None))


def hold_sync_text_stream_lease(response: object, lease: "PodAttemptLease") -> bool:
    from litellm.text_completions.streaming_iterator import TextCompletionStreamWrapper

    if not isinstance(response, TextCompletionStreamWrapper) or is_cached_stream_response(response):
        return False
    response.set_close_callback(lease.close)
    response.set_async_close_callback(lease.aclose)
    lease.transfer()
    return True


def shape_attempt_kwargs(kwargs: Mapping[str, object], deployment: Mapping[str, object]) -> Mapping[str, object]:
    """A Responses continuation is shaped for the deployment the fallback landed on."""
    from litellm.router_utils.pre_call_checks.continuation_prefill_check import (
        RESPONSES_CONTINUATION_KWARG,
        responses_continuation_input_for,
    )

    if RESPONSES_CONTINUATION_KWARG not in kwargs:
        return kwargs
    shaped: Final = without(kwargs, RESPONSES_CONTINUATION_KWARG)
    shaped["input"] = responses_continuation_input_for(kwargs, deployment)
    return shaped


__all__ = [
    "MAX_BUFFERED_PRE_CONTENT_ANTHROPIC_CHUNKS",
    "MAX_HELD_PRE_OUTPUT_RESPONSES_EVENTS",
    "FallbackAwareAnthropicMessagesStream",
    "FallbackAwareStreamWrapper",
    "FirstOutputDeadline",
    "FirstOutputMissed",
    "StreamAttempt",
    "SyncFirstOutputDeadline",
    "answered_before",
    "close_unclaimed_attempt_stream",
    "close_unclaimed_attempt_stream_sync",
    "first_output_deadline",
    "first_output_deadline_sync",
    "first_output_expiry",
    "hold_sync_text_stream_lease",
    "open_attempt_stream",
    "open_attempt_stream_sync",
    "provider_error",
    "shape_attempt_kwargs",
]
