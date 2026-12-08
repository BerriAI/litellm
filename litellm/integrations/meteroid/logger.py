"""Bills each successful call in Meteroid, and optionally refuses calls Meteroid says the customer may not make."""

import asyncio
import atexit
import time
from collections.abc import Mapping, Sequence
from datetime import datetime
from typing import TYPE_CHECKING, ClassVar, Final

from pydantic import ValidationError

from litellm._logging import verbose_logger
from litellm.integrations.custom_batch_logger import CustomBatchLogger
from litellm.integrations.meteroid.client import MeteroidClient, MeteroidIngestError
from litellm.integrations.meteroid.events import (
    LoggedCall,
    customer_of,
    events_for,
    identities_before_call,
)
from litellm.integrations.meteroid.settings import configured_params, resolve_settings
from litellm.integrations.meteroid.sync_flusher import SyncFlusher
from litellm.litellm_core_utils.core_helpers import as_str_mapping
from litellm.litellm_core_utils.internal_call_metadata import logged_event_key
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
    MeteroidEvent,
    MeteroidInitParams,
    MeteroidSettings,
)

if TYPE_CHECKING:
    from litellm.caching.dual_cache import DualCache
    from litellm.types.proxy.auth.user_api_key_auth import UserAPIKeyAuth
    from litellm.types.utils import CallTypesLiteral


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
    preserve_events_added_during_flush = True
    # Usage is billed, not merely logged: a `no-log` request is billed like any other.
    runs_on_no_log_requests: ClassVar[bool] = True

    def __init__(
        self,
        params: MeteroidInitParams | None = None,
        client: MeteroidClient | None = None,
        start_periodic_flush: bool = True,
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
        self.log_queue: list[MeteroidEvent] = []  # mutable-ok: CustomBatchLogger drains it in place
        self.sync_flusher: Final = SyncFlusher(
            self.client.ingest_sync, resolved.batch_size, resolved.flush_interval, self.max_queue_size
        )
        self._in_flight: int = 0
        self._flushing: bool = False
        self._batch_flush_task: asyncio.Task[None] | None = None
        self._periodic_flush_task: asyncio.Task[None] | None = (
            self._start_periodic_flush_task() if start_periodic_flush else None
        )
        atexit.register(self.flush_at_exit)

    def install_access_check(self) -> None:
        """The proxy asks only `litellm.callbacks` before a call. Added from the Admin UI, the callback is
        registered for logging alone, so with a check set it registers itself there too."""
        import litellm

        if self.settings.access_check is None or any(
            callback == "meteroid" or isinstance(callback, MeteroidLogger) for callback in litellm.callbacks
        ):
            return
        litellm.logging_callback_manager.add_litellm_callback(self)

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

    def _events_of(self, kwargs: Mapping[str, object]) -> tuple[MeteroidEvent, ...]:
        payload: Final = kwargs.get("standard_logging_object")
        if payload is None:
            return ()
        try:
            call: Final = LoggedCall.model_validate(payload)
        except ValidationError:
            verbose_logger.exception("Meteroid: the call's logging payload was not understood, not billed")
            return ()
        kwargs_call_id: Final = kwargs.get("litellm_call_id")
        call_id: Final = call.litellm_call_id or (kwargs_call_id if isinstance(kwargs_call_id, str) else None)
        request_id: Final = call_id or call.id
        if not request_id:
            verbose_logger.warning("Meteroid: a call without an id is not billed")
            return ()
        events: Final = events_for(call, logged_event_key(kwargs, request_id), self.settings)
        if not events:
            verbose_logger.warning(
                "Meteroid: call %s names no customer (looked at %s), not billed",
                request_id,
                ", ".join(self.settings.customer_sources),
            )
        return events

    def _enqueue(self, events: Sequence[MeteroidEvent]) -> None:
        self.log_queue.extend(events)
        overflow: Final = len(self.log_queue) - self.max_queue_size
        if overflow <= 0:
            return
        # The head of the queue is the batch being sent: drop the oldest events behind it.
        del self.log_queue[self._in_flight : self._in_flight + overflow]
        verbose_logger.warning("Meteroid: queue over %s events, dropped the oldest unsent", self.max_queue_size)

    async def async_log_success_event(
        self, kwargs: Mapping[str, object], response_obj: object, start_time: datetime, end_time: datetime
    ) -> None:
        try:
            events: Final = self._events_of(kwargs)
            if not events:
                return
            if not self._flush_task_is_alive():
                self._periodic_flush_task = self._start_periodic_flush_task()
            self._enqueue(events)
            if len(self.log_queue) >= self.batch_size:
                self._start_batch_flush_task()
        except Exception:  # noqa: BLE001  # logging must never break the request path
            verbose_logger.exception("Meteroid: failed to queue a call's events")

    def log_success_event(
        self, kwargs: Mapping[str, object], response_obj: object, start_time: datetime, end_time: datetime
    ) -> None:
        if not _is_sync_call(kwargs):
            return
        try:
            self.sync_flusher.put(self._events_of(kwargs))
        except Exception:  # noqa: BLE001  # logging must never break the request path
            verbose_logger.exception("Meteroid: failed to queue a call's events")

    async def flush_queue(self, skip_if_flushing: bool = False) -> None:
        if skip_if_flushing and self._flushing:
            return
        self._flushing = True
        try:
            await super().flush_queue()
        finally:
            self._flushing = False
            self._in_flight = 0

    async def async_send_batch(self) -> None:
        """Sends the queue in requests of ``batch_size``. Raising keeps what is unsent for the next flush."""
        pending: Final = tuple(self.log_queue)
        self._in_flight = len(pending)
        for start in range(0, len(pending), self.batch_size):
            chunk = pending[start : start + self.batch_size]
            failure = await self.client.ingest(chunk)
            if failure is None:
                continue
            if failure.retryable:
                del self.log_queue[:start]
                self._in_flight = len(pending) - start
                raise MeteroidIngestError(failure.detail)
            verbose_logger.error("Meteroid: dropping %s events, %s", len(chunk), failure.detail)

    def flush_at_exit(self) -> None:
        self.sync_flusher.drain()
        pending: Final = tuple(self.log_queue)
        for start in range(0, len(pending), self.batch_size):
            failure = self.client.ingest_sync(pending[start : start + self.batch_size])
            if failure is not None:
                verbose_logger.error("Meteroid: %s events lost at exit, %s", len(pending) - start, failure.detail)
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
        if check is None:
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
        verdict: Final = await self.client.check_access(customer, check)
        if verdict.outcome == "unknown":
            verbose_logger.warning("Meteroid: Meteroid does not know %s (%s), its calls are refused", customer, check)
        if verdict.outcome != "unavailable" and verdict.cacheable:
            await cache.async_set_cache(key, verdict, local_only=True, ttl=self.settings.access_cache_seconds)
        return verdict
