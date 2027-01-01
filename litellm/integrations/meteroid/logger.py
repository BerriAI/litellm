"""Bills each successful call in Meteroid, and optionally refuses calls Meteroid says the customer may not make."""

import asyncio
import time
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime
from itertools import accumulate
from typing import TYPE_CHECKING, ClassVar, Final

from litellm._logging import verbose_logger
from litellm.constants import NON_INFERENCE_CALL_TYPES
from litellm.integrations.custom_batch_logger import CustomBatchLogger
from litellm.integrations.meteroid.client import IngestOutage, MeteroidClient, ingest_batches
from litellm.integrations.meteroid.settings import configured_params, resolve_settings
from litellm.integrations.meteroid.sync_flusher import SyncFlusher
from litellm.integrations.meteroid.usage import customer_of, identities_before_call, usage_of
from litellm.litellm_core_utils.core_helpers import as_str_mapping
from litellm.litellm_core_utils.internal_call_metadata import (
    is_unbilled_non_inference_call_from_params,
    logged_event_key,
)
from litellm.litellm_core_utils.logging_worker import GLOBAL_LOGGING_WORKER
from litellm.llms.custom_httpx.http_handler import (
    get_async_httpx_client,  # pyright: ignore[reportUnknownVariableType]  # factory stub leaves params untyped
    get_httpx_client,  # pyright: ignore[reportUnknownVariableType]  # factory stub leaves params untyped
    httpxSpecialProvider,
)
from litellm.types.integrations.meteroid import (
    SETTINGS_REFRESH_SECONDS,
    AccessVerdict,
    BalanceCheck,
    CustomerSource,
    FeatureCheck,
    MeteroidInitParams,
    MeteroidSettings,
    QueuedCall,
)

if TYPE_CHECKING:
    from litellm.caching.dual_cache import DualCache
    from litellm.types.proxy.auth.user_api_key_auth import UserAPIKeyAuth
    from litellm.types.utils import CallTypesLiteral


# Pass whatever credit the customer has left: they spend nothing, and one out of credit must still be able
# to cancel a running batch or manage its files. Listed rather than the billed ones, so a call type LiteLLM
# adds later is checked.
_SPENDS_NOTHING: Final = NON_INFERENCE_CALL_TYPES | frozenset(
    {
        "retrieve_batch",
        "aretrieve_batch",
        "alist_batches",
        "cancel_batch",
        "acancel_batch",
        "create_file",
        "acreate_file",
        "file_list",
        "afile_list",
        "file_retrieve",
        "afile_retrieve",
        "file_content",
        "afile_content",
        "file_delete",
        "afile_delete",
    }
)


def _is_sync_call(kwargs: Mapping[str, object]) -> bool:
    from litellm.litellm_core_utils.litellm_logging import Logging

    return Logging.is_sync_litellm_request(as_str_mapping(kwargs.get("litellm_params")) or {})


def _admits(verdict: AccessVerdict, fail_open: bool) -> bool:
    match verdict.outcome:
        case "allowed":
            return True
        case "out_of_credit" | "limit_reached" | "not_on_plan" | "unknown":
            return False
        case "unavailable":
            return fail_open


def _until(reset_at: datetime | None) -> str:
    return f" until {reset_at:%Y-%m-%d}" if reset_at is not None else ""


def _refusal_reason(
    customer: str, check: BalanceCheck | FeatureCheck, verdict: AccessVerdict
) -> tuple[int | None, str]:
    """The status and message the caller gets: who is refused, and why, in a sentence.

    The status is ``None`` for credit or a limit used up, answered as LiteLLM answers its own budgets.
    """
    feature: Final = check.feature if isinstance(check, FeatureCheck) else None
    match verdict.outcome:
        case "out_of_credit":
            return None, f"the credit of {customer} is used up"
        case "limit_reached":
            return None, f"{customer} reached the limit of {feature} on its plan{_until(verdict.retry_at)}"
        case "not_on_plan":
            return 403, f"{feature} is not on the plan of {customer}"
        case "unknown" if feature is None:
            return 403, f"no customer {customer}"
        case "unknown":
            return 403, f"no customer {customer}, or no feature {feature}"
        case "allowed" | "unavailable":
            return 503, f"the access of {customer} could not be checked"


def _refusal(customer: str, check: BalanceCheck | FeatureCheck, verdict: AccessVerdict) -> Exception:
    from fastapi import HTTPException

    import litellm
    from litellm.proxy._types import ProxyErrorTypes, ProxyException

    status, reason = _refusal_reason(customer, check, verdict)
    message: Final = f"Meteroid: {reason}"
    if status is None:
        return ProxyException(
            message=message,
            type=ProxyErrorTypes.budget_exceeded,
            param=None,
            code=litellm.budget_exceeded_status_code,
        )
    return HTTPException(status_code=status, detail=message)


def _no_customer(sources: Sequence[CustomerSource]) -> Exception:
    # Checking calls means each call is paid for: one naming no customer is neither checked nor billed.
    from fastapi import HTTPException

    return HTTPException(
        status_code=403, detail=f"Meteroid: the call names no customer, looked at {', '.join(sources)}"
    )


class MeteroidLogger(CustomBatchLogger):
    # Usage is billed, not merely logged: a `no-log` request is billed like any other.
    runs_on_no_log_requests: ClassVar[bool] = True
    # Nor can a caller's x-litellm-disable-callbacks header skip it.
    callers_can_disable: ClassVar[bool] = False
    # Added from the Admin UI, the callback is registered for success logging only: it still checks calls.
    runs_pre_call_hooks_from_logging_registration: ClassVar[bool] = True

    def __init__(
        self,
        params: MeteroidInitParams | None = None,
        client: MeteroidClient | None = None,
        start_periodic_flush: bool = True,
        register_at_exit: Callable[[Callable[[], None]], object] = GLOBAL_LOGGING_WORKER.run_after_exit_flush,
    ) -> None:
        self.params: Final = params if params is not None else configured_params()
        resolved: Final = resolve_settings(self.params)  # refuse to start without a key, not at the first flush
        self._settings: MeteroidSettings = resolved
        self._settings_read_at: float = time.monotonic()
        self.client: Final = client or MeteroidClient(
            lambda: self.settings,
            http_client=get_async_httpx_client(llm_provider=httpxSpecialProvider.LoggingCallback),
            sync_http_client=get_httpx_client(),
        )
        super().__init__(  # pyright: ignore[reportUnknownMemberType]  # legacy base accepts untyped optional kwargs
            flush_lock=asyncio.Lock(),
            batch_size=resolved.batch_size,
            flush_interval=resolved.flush_interval,
        )
        self.log_queue: list[QueuedCall] = []  # mutable-ok: CustomBatchLogger drains it in place
        self.sync_flusher: Final = SyncFlusher(
            self.client.ingest_sync, resolved.batch_size, resolved.flush_interval, self.max_queue_size
        )
        self.outage: Final = IngestOutage()
        self._in_flight: int = 0
        self._flushing: bool = False
        self._batch_flush_task: asyncio.Task[None] | None = None
        # One check per customer at a time: a burst of a customer's calls before its verdict is cached would
        # otherwise each ask Meteroid.
        self._access_checks: Final[dict[str, asyncio.Task[AccessVerdict]]] = {}  # mutable-ok: checks running now
        self._periodic_flush_task: asyncio.Task[None] | None = (
            self._start_periodic_flush_task() if start_periodic_flush else None
        )
        register_at_exit(self.flush_at_exit)

    @property
    def settings(self) -> MeteroidSettings:
        """Re-read at most every ``SETTINGS_REFRESH_SECONDS``, so Admin UI edits apply without a restart."""
        now: Final = time.monotonic()
        if now - self._settings_read_at < SETTINGS_REFRESH_SECONDS:
            return self._settings
        try:
            self._settings = resolve_settings(self.params)
        except ValueError as error:
            verbose_logger.warning("Meteroid: %s; the last settings are kept", error)
        self._settings_read_at = now
        return self._settings

    def _start_periodic_flush_task(self) -> asyncio.Task[None] | None:
        try:
            loop: Final = asyncio.get_running_loop()
        except RuntimeError:
            return None
        return loop.create_task(self.periodic_flush())

    def _flush_task_is_alive(self) -> bool:
        task: Final = self._periodic_flush_task
        return task is not None and not task.done() and not task.get_loop().is_closed()

    def _start_batch_flush_task(self) -> None:
        if self._batch_flush_task is not None and not self._batch_flush_task.done():
            return
        self._batch_flush_task = asyncio.get_running_loop().create_task(self.flush_queue(skip_if_flushing=True))

    def _usage_of(self, kwargs: Mapping[str, object], response_obj: object) -> tuple[QueuedCall, ...]:
        """The call's usage to send. None for a call LiteLLM answered from its own cache, or for a read of a
        stored response, which reports the usage its create already billed: the provider charged nothing.
        Meteroid names the customer, and says why when it bills nothing."""
        payload: Final = as_str_mapping(kwargs.get("standard_logging_object"))
        if payload is None or payload.get("cache_hit") is True:
            return ()
        call_type: Final = kwargs.get("call_type")
        if is_unbilled_non_inference_call_from_params(
            call_type if isinstance(call_type, str) else None,
            as_str_mapping(kwargs.get("litellm_params")),
            response_obj,
        ):
            return ()
        logged_id: Final = payload.get("litellm_call_id") or kwargs.get("litellm_call_id") or payload.get("id")
        if not isinstance(logged_id, str) or not logged_id:
            verbose_logger.warning("Meteroid: a call without an id is not billed")
            return ()
        sources: Final = self.settings.customer_sources
        return (QueuedCall(usage_of(payload, logged_event_key(kwargs, logged_id), sources), sources),)

    def _enqueue(self, calls: Sequence[QueuedCall]) -> None:
        self.log_queue.extend(calls)
        overflow: Final = len(self.log_queue) - self.max_queue_size
        if overflow <= 0:
            return
        # The head of the queue is the batch being sent: drop the oldest calls behind it.
        del self.log_queue[self._in_flight : self._in_flight + overflow]
        verbose_logger.warning("Meteroid: queue over %s calls, dropped the oldest unsent", self.max_queue_size)

    async def async_log_success_event(
        self, kwargs: Mapping[str, object], response_obj: object, start_time: datetime, end_time: datetime
    ) -> None:
        try:
            calls: Final = self._usage_of(kwargs, response_obj)
            if not calls:
                return
            if not self._flush_task_is_alive():
                self._periodic_flush_task = self._start_periodic_flush_task()
            self._enqueue(calls)
            if len(self.log_queue) >= self.batch_size:
                self._start_batch_flush_task()
        except Exception:  # noqa: BLE001  # logging must never break the request path
            verbose_logger.exception("Meteroid: failed to queue a call's usage")

    def log_success_event(
        self, kwargs: Mapping[str, object], response_obj: object, start_time: datetime, end_time: datetime
    ) -> None:
        if not _is_sync_call(kwargs):
            return
        try:
            self.sync_flusher.put(self._usage_of(kwargs, response_obj))
        except Exception:  # noqa: BLE001  # logging must never break the request path
            verbose_logger.exception("Meteroid: failed to queue a call's usage")

    async def flush_queue(self, skip_if_flushing: bool = False) -> None:
        """The base logger's flush logs a traceback each time a send fails. Meteroid refusing calls for a while,
        as with its AI module off, is expected, so it is one warning here and the calls stay queued."""
        if self.flush_lock is None or (skip_if_flushing and self._flushing):
            return
        async with self.flush_lock:
            self._flushing = True
            try:
                await self.async_send_batch()
            except Exception:  # noqa: BLE001  # a bug sending must not stop the periodic flush; calls stay queued
                verbose_logger.exception("Meteroid: failed to send calls, they stay queued")
            finally:
                self._flushing = False
                self._in_flight = 0

    async def async_send_batch(self) -> None:
        """Sends the queue in requests of ``batch_size``. What Meteroid can't take now stays for the next flush."""
        pending: Final = tuple(self.log_queue)
        self._in_flight = len(pending)
        del self.log_queue[: await self._send(pending)]
        self.last_flush_time = time.time()

    async def _send(self, pending: tuple[QueuedCall, ...]) -> int:
        """How many of ``pending``, from the front, are done with: taken, or refused for good."""
        batches: Final = tuple(ingest_batches(pending, self.batch_size))
        for batch, start in zip(batches, accumulate((len(batch.calls) for batch in batches), initial=0)):
            failure = await self.client.ingest(batch)
            if failure is None:
                continue
            if failure.retryable:
                self.outage.report(failure, len(pending) - start)
                return start
            verbose_logger.error("Meteroid: dropping %s calls, %s", len(batch.calls), failure.detail)
        self.outage.clear()
        return len(pending)

    async def async_close_proxy(self) -> None:
        """Sends what is queued when the proxy shuts down gracefully: a restarting worker can stop before
        ``flush_at_exit`` runs, and the calls of the last flush window would go unbilled."""
        await self.flush_queue()

    def flush_at_exit(self) -> None:
        self.sync_flusher.drain()
        pending: Final = tuple(self.log_queue)
        batches: Final = tuple(ingest_batches(pending, self.batch_size))
        for batch, start in zip(batches, accumulate((len(batch.calls) for batch in batches), initial=0)):
            failure = self.client.ingest_sync(batch)
            if failure is not None:
                verbose_logger.error("Meteroid: %s calls lost at exit, %s", len(pending) - start, failure.detail)
                return
        self.log_queue.clear()

    async def async_pre_call_hook(
        self,
        user_api_key_dict: "UserAPIKeyAuth",
        cache: "DualCache",
        data: dict[str, object],  # mutable-ok: CustomLogger's hook hands over the request body as a dict
        call_type: "CallTypesLiteral",
    ) -> dict[str, object] | None:  # mutable-ok: the proxy forwards the returned body as a dict
        check: Final = self.settings.access_check
        if check is None or call_type in _SPENDS_NOTHING:
            return data
        customer: Final = self._customer_before_call(user_api_key_dict, data)
        if customer is None:
            raise _no_customer(self.settings.customer_sources)
        verdict: Final = await self._access_verdict(customer, check, cache)
        if _admits(verdict, self.settings.access_fail_open):
            return data
        raise _refusal(customer, check, verdict)

    def _customer_before_call(self, auth: "UserAPIKeyAuth", data: Mapping[str, object]) -> str | None:
        body_user: Final = data.get("user")
        identities: Final = identities_before_call(auth, body_user if isinstance(body_user, str) else None)
        return customer_of(identities, self.settings.customer_sources)

    async def _access_verdict(
        self, customer: str, check: BalanceCheck | FeatureCheck, cache: "DualCache"
    ) -> AccessVerdict:
        key: Final = f"meteroid:access:{check}:{customer}"
        cached: Final = await cache.async_get_cache(key, local_only=True)  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]  # DualCache leaves its reads untyped
        if isinstance(cached, AccessVerdict):
            return cached
        # Shielded: a caller that goes away must not cancel the check the others wait on.
        return await asyncio.shield(self._access_check(key, customer, check, cache))

    def _access_check(
        self, key: str, customer: str, check: BalanceCheck | FeatureCheck, cache: "DualCache"
    ) -> "asyncio.Task[AccessVerdict]":
        running: Final = self._access_checks.get(key)
        if running is not None and running.get_loop() is asyncio.get_running_loop():
            return running
        started: Final = asyncio.get_running_loop().create_task(self._checked_verdict(key, customer, check, cache))
        self._access_checks[key] = started
        started.add_done_callback(lambda done: self._forget_access_check(key, done))
        return started

    def _forget_access_check(self, key: str, done: "asyncio.Task[AccessVerdict]") -> None:
        if self._access_checks.get(key) is done:
            del self._access_checks[key]

    async def _checked_verdict(
        self, key: str, customer: str, check: BalanceCheck | FeatureCheck, cache: "DualCache"
    ) -> AccessVerdict:
        verdict: Final = await self.client.check_access(customer, check)
        if verdict.outcome == "unknown":
            verbose_logger.warning("Meteroid: Meteroid does not know %s (%s), its calls are refused", customer, check)
        if verdict.outcome != "unavailable" and verdict.cacheable:
            await cache.async_set_cache(key, verdict, local_only=True, ttl=self.settings.access_cache_seconds)
        return verdict
