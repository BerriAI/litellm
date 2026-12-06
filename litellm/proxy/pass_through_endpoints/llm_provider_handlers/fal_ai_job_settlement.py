import asyncio
import re
from collections.abc import Mapping
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from typing import TYPE_CHECKING, Final

import httpx
from fastapi import HTTPException
from pydantic import TypeAdapter, ValidationError

from litellm._logging import verbose_proxy_logger
from litellm.interactions.background_cost_polling import background_cost_poll_intervals, background_spend_metadata
from litellm.litellm_core_utils.litellm_logging import Logging
from litellm.llms.custom_httpx.http_handler import (
    get_async_httpx_client,  # pyright: ignore[reportUnknownVariableType]  # client factory's optional params use a legacy dict
)
from litellm.llms.fal_ai.cost_calculator import (
    FAL_BILLABLE_UNITS_HEADER,
    fal_ai_passthrough_result_cost,
    fal_ai_passthrough_unit_rate,
    fal_ai_queue_app,
    fal_ai_queue_base,
)
from litellm.proxy.hooks.proxy_track_cost_callback import ProxyDBLogger
from litellm.types.llms.custom_http import httpxSpecialProvider
from litellm.types.passthrough_endpoints.pass_through_endpoints import PassthroughStandardLoggingPayload

from ..background_response_creator import (
    BackgroundResponseCreateContext,
    BackgroundResponseCreator,
    CreatorGone,
    CreatorLookupFailed,
    PrismaBackgroundResponseCreatorStore,
)
from .fal_ai_passthrough_logging_handler import FAL_AI_PROVIDER

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator

_RESPONSE: Final = TypeAdapter(dict[str, object])
_REQUEST_ID: Final = re.compile(r"[A-Za-z0-9_-]{1,128}")
_POLL_TIMEOUT: Final = 7800.0
_SWEEP_INTERVAL: Final = 120.0
_LEASE: Final = timedelta(seconds=300)
_RETENTION: Final = timedelta(days=30)
_MAX_ACTIVE_POLLS: Final = 1000


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _append_path(url: httpx.URL, suffix: str) -> httpx.URL:
    return url.copy_with(path=f"{url.path.rstrip('/')}/{suffix}", query=None, fragment=None)


def _queue_endpoint(url: httpx.URL) -> str:
    base: Final = httpx.URL(fal_ai_queue_base())
    if (url.scheme, url.host, url.port) != (base.scheme, base.host, base.port):
        return ""
    prefix: Final = f"{base.path.rstrip('/')}/"
    return url.path[len(prefix) :] if url.path.startswith(prefix) else ""


def _result_url(creator: BackgroundResponseCreator) -> httpx.URL:
    return _append_path(httpx.URL(creator.upstream_url), creator.response_id)


def _retriable(response: httpx.Response) -> bool:
    return response.status_code in {408, 409, 429} or response.status_code >= 500


class FalAIJobSettlement:
    def __init__(self) -> None:
        self._creators: Final = PrismaBackgroundResponseCreatorStore()
        self._active: Final[dict[str, asyncio.Task[None]]] = {}  # mutable-ok: retains the worker's active polling tasks
        self._reserved: Final[set[object]] = set()  # mutable-ok: tracks tasks holding a reserved poll slot

    def _at_capacity(self) -> bool:
        return len(self._reserved) + len(self._active) >= _MAX_ACTIVE_POLLS

    @asynccontextmanager
    async def admit_submit(self) -> "AsyncGenerator[None, None]":
        if isinstance(await self._creators.creator(""), CreatorLookupFailed):
            raise HTTPException(status_code=503, detail="Fal result-priced submissions require the billing database")
        if self._at_capacity():
            raise HTTPException(status_code=503, detail="Fal job settlement is at capacity")
        # Reserve a recovery task before forwarding a request Fal could accept.
        request_task: Final = asyncio.current_task()
        self._reserved.add(request_task)
        try:
            yield
        finally:
            self._reserved.discard(request_task)

    async def observe(self, response: httpx.Response, body: object, logging_obj: Logging, start_time: datetime) -> None:
        if not response.is_success:
            return
        endpoint: Final = _queue_endpoint(response.request.url)
        if response.request.method == "POST" and "/requests/" not in endpoint:
            rate: Final = fal_ai_passthrough_unit_rate(endpoint)
            submitted_id: Final = _RESPONSE.validate_python(body).get("request_id") if isinstance(body, dict) else None
            authorization: Final = response.request.headers.get("authorization")
            if (
                rate is not None
                and isinstance(submitted_id, str)
                and _REQUEST_ID.fullmatch(submitted_id)
                and authorization
            ):
                await self._register(endpoint, submitted_id, rate, authorization, logging_obj, start_time)
            return
        if response.request.method != "GET" or FAL_BILLABLE_UNITS_HEADER not in response.headers:
            return
        app, _, request_id = endpoint.partition("/requests/")
        if not app or not _REQUEST_ID.fullmatch(request_id):
            return
        creator: Final = await self._creators.creator(request_id)
        if (
            isinstance(creator, BackgroundResponseCreator)
            and creator.context.custom_llm_provider == FAL_AI_PROVIDER
            and _queue_endpoint(_result_url(creator)) == endpoint
        ):
            await self._settle(creator, response.headers)

    async def _register(
        self, model: str, request_id: str, rate: float, authorization: str, logging_obj: Logging, start_time: datetime
    ) -> None:
        collection: Final = _append_path(httpx.URL(fal_ai_queue_base()), f"{fal_ai_queue_app(model)}/requests")
        creator: Final = BackgroundResponseCreator(
            response_id=request_id,
            upstream_url=str(collection),
            context=BackgroundResponseCreateContext(
                model=model,
                custom_llm_provider=FAL_AI_PROVIDER,
                litellm_call_id=logging_obj.litellm_call_id,
                litellm_trace_id=logging_obj.litellm_trace_id,
                start_time=start_time,
                metadata=background_spend_metadata(logging_obj),
                unit_rate=rate,
            ),
        )
        lease: Final = _now() + _LEASE
        try:
            first_attempt: Final = await self._creators.register(creator, lease)
            inserted: Final = await self._creators.register(creator, lease) if first_attempt is None else first_attempt
        except asyncio.CancelledError:
            # Fal already returned a job ID. The worker can still record it.
            self._start(creator, authorization, register_before_poll=True)
            raise
        if inserted is None:
            self._start(creator, authorization, register_before_poll=True)
            raise HTTPException(
                status_code=503,
                detail=f"Fal accepted request {request_id} but LiteLLM could not record its billing information",
            )
        if inserted:
            self._start(creator, authorization)

    def _start(
        self,
        creator: BackgroundResponseCreator,
        authorization: str,
        *,
        register_before_poll: bool = False,
    ) -> None:
        request_id: Final = creator.response_id
        # Transfer the caller's reserved slot to polling.
        self._reserved.discard(asyncio.current_task())
        if request_id in self._active or self._at_capacity():
            return
        task: Final = asyncio.create_task(self._poll(creator, authorization, register_before_poll=register_before_poll))
        self._active[request_id] = task
        task.add_done_callback(lambda _: self._active.pop(request_id, None))

    async def _poll(
        self, creator: BackgroundResponseCreator, authorization: str, *, register_before_poll: bool
    ) -> None:
        url: Final = _result_url(creator)
        headers: Final = {"Authorization": authorization}
        client: Final = get_async_httpx_client(llm_provider=httpxSpecialProvider.PassThroughEndpoint).client
        pending_registration = register_before_poll  # rebind-ok: stop registering once the creator is durable
        unexpected_failure_seen = False  # rebind-ok: allow one more poll before giving up on an unexpected HTTP error
        try:
            for interval in background_cost_poll_intervals(5.0, 60.0, _POLL_TIMEOUT):
                await asyncio.sleep(interval)
                lease = _now() + _LEASE
                if pending_registration:
                    registered = await self._creators.register(creator, lease)
                    if registered is None:
                        continue
                    pending_registration = False
                elif isinstance(await self._creators.renew_lease(creator.response_id, lease), CreatorGone):
                    return
                try:
                    status_response: Final = await client.get(
                        _append_path(url, "status"), headers=headers, timeout=10, follow_redirects=False
                    )
                    if status_response.is_success:
                        if _RESPONSE.validate_json(status_response.content).get("status") != "COMPLETED":
                            continue
                        async with client.stream(
                            "GET", url, headers=headers, timeout=10, follow_redirects=False
                        ) as result:
                            if result.is_success:
                                if await self._settle(creator, result.headers):
                                    return
                                continue
                            if _retriable(result):
                                continue
                    elif _retriable(status_response):
                        continue
                    if unexpected_failure_seen:
                        break
                    unexpected_failure_seen = True
                except (httpx.HTTPError, ValidationError):
                    continue
            await self._creators.renew_lease(creator.response_id, _now() + timedelta(seconds=_POLL_TIMEOUT))
        except Exception:  # noqa: BLE001  # a later poll or client read can retry from the durable creator
            verbose_proxy_logger.exception("Fal job polling failed for %s", creator.response_id)

    async def _settle(self, creator: BackgroundResponseCreator, headers: Mapping[str, str]) -> bool:
        context: Final = creator.context
        rate: Final = (
            context.unit_rate if context.unit_rate is not None else fal_ai_passthrough_unit_rate(context.model)
        )
        cost: Final = None if rate is None else fal_ai_passthrough_result_cost(rate, headers)
        if cost is None:
            return False
        if not await self._bill(creator, cost):
            return False
        await self._creators.forget(creator.response_id)
        return True

    async def _bill(self, creator: BackgroundResponseCreator, cost: float) -> bool:
        context: Final = creator.context
        call_id: Final = f"{context.litellm_call_id}:fal-result"
        # This is an accounting event. The HTTP request already dispatched its callbacks.
        return await ProxyDBLogger().record_fal_result(
            creator.response_id,
            kwargs={
                "model": context.model,
                "custom_llm_provider": FAL_AI_PROVIDER,
                "call_type": "pass_through_endpoint",
                "litellm_call_id": call_id,
                "litellm_trace_id": context.litellm_trace_id,
                "litellm_params": {"metadata": dict(context.metadata)},
                "response_cost": cost,
                "passthrough_logging_payload": PassthroughStandardLoggingPayload(
                    url=str(_result_url(creator)), request_body={"model": context.model}, request_method="GET"
                ),
            },
            response_obj={"id": call_id},
            start_time=context.start_time,
            end_time=datetime.now(tz=context.start_time.tzinfo),
        )

    async def _sweep(self) -> None:
        from ..llm_passthrough_endpoints import passthrough_endpoint_router

        sweep_task: Final = asyncio.current_task()
        while True:
            try:
                now = _now()
                credential = passthrough_endpoint_router.get_credentials(
                    custom_llm_provider=FAL_AI_PROVIDER, region_name=None
                )
                if credential:
                    await self._creators.prune(now - _RETENTION)
                    creators = await self._creators.unleased(now - timedelta(seconds=_POLL_TIMEOUT), now)
                    for creator in creators:
                        if self._at_capacity():
                            break
                        if (
                            creator.context.custom_llm_provider == FAL_AI_PROVIDER
                            and _queue_endpoint(_result_url(creator))
                            and _REQUEST_ID.fullmatch(creator.response_id)
                            and creator.response_id not in self._active
                        ):
                            self._reserved.add(sweep_task)
                            try:
                                if await self._creators.take_lease(creator.response_id, now, now + _LEASE):
                                    self._start(creator, f"Key {credential}")
                            finally:
                                self._reserved.discard(sweep_task)
            except Exception:  # noqa: BLE001  # let the next sweep retry after a failed iteration
                verbose_proxy_logger.exception("Could not resume Fal job polling")
            await asyncio.sleep(_SWEEP_INTERVAL)

    @asynccontextmanager
    async def lifespan(self) -> "AsyncGenerator[None, None]":
        sweep: Final = asyncio.create_task(self._sweep())
        try:
            yield
        finally:
            tasks: Final = (sweep, *self._active.values())
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)


fal_ai_job_settlement: Final = FalAIJobSettlement()
