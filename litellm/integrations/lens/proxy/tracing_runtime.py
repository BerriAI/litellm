from collections.abc import AsyncGenerator, Callable, Mapping
from contextlib import asynccontextmanager
from functools import partial
from typing import Final

import httpx
from fastapi import HTTPException, Request
from pydantic import ConfigDict, TypeAdapter

import litellm
from litellm._logging import verbose_proxy_logger
from litellm.integrations.lens import TraceReceiver
from litellm.integrations.lens.exporter import LensExporter
from litellm.integrations.lens.gateway_callback import GatewayLensLogger, captures_messages
from litellm.integrations.lens.policy import CollectionState
from litellm.integrations.lens.remote import LensConnection, RemoteTraceStore
from litellm.integrations.lens.storage import LensTraceStorage

_RECEIVER_ADAPTER: Final[TypeAdapter[TraceReceiver | None]] = TypeAdapter(
    TraceReceiver | None, config=ConfigDict(arbitrary_types_allowed=True)
)
_UNAVAILABLE_DETAIL: Final = "Agent tracing is not enabled. Configure the Lens service and LITELLM_LENS_URL."


def require_receiver(tracing: TraceReceiver | None) -> TraceReceiver:
    if tracing is None:
        raise HTTPException(status_code=501, detail=_UNAVAILABLE_DETAIL)
    return tracing


async def provide_receiver(request: Request) -> TraceReceiver | None:
    return _RECEIVER_ADAPTER.validate_python(getattr(request.state, "tracing_receiver", None))


async def provide_storage(request: Request) -> LensTraceStorage | None:
    tracing: Final = await provide_receiver(request)
    return tracing.storage if tracing is not None else None


@asynccontextmanager
async def manage_tracing(
    enabled: bool,
    receiver_factory: Callable[[], TraceReceiver] | None = None,
    settings: Mapping[str, object] | None = None,
    client_factory: Callable[[LensConnection], httpx.AsyncClient] = LensConnection.lifespan_client,
) -> AsyncGenerator[TraceReceiver | None, None]:
    if not enabled:
        yield None
        return
    try:
        connection: Final = LensConnection.from_env()
    except ValueError as error:
        verbose_proxy_logger.error("Agent tracing store lens failed to start, tracing is disabled: %s", error)
        yield None
        return
    async with client_factory(connection) as client:
        tracing: Final = (
            receiver_factory()
            if receiver_factory
            else TraceReceiver(storage=LensTraceStorage(RemoteTraceStore(client)))
        )
        spend_logger: Final = LensExporter(
            client, captures_messages=partial(captures_messages, gateway_logger_settings())
        )
        async with _manage_collection(client), _export_requests(spend_logger):
            yield tracing


def gateway_logger_settings() -> Mapping[str, object]:
    settings: Final = (litellm.callback_settings or {}).get("lens", {})
    return {"message_logging": False, **settings}


def _register(logger: GatewayLensLogger | LensExporter) -> None:
    manager: Final = litellm.logging_callback_manager
    manager.add_litellm_callback(logger)
    manager.add_litellm_success_callback(logger)
    manager.add_litellm_failure_callback(logger)
    manager.add_litellm_async_success_callback(logger)
    manager.add_litellm_async_failure_callback(logger)


@asynccontextmanager
async def _manage_collection(client: httpx.AsyncClient) -> AsyncGenerator[None, None]:
    from litellm.proxy import proxy_server

    if proxy_server.prisma_client is None:
        yield None
        return
    writer: Final = proxy_server.prisma_client.writer_db
    trace_logger: Final = GatewayLensLogger(client, writer, gateway_logger_settings())

    def send_gateway_traces() -> None:
        trace_logger.start()
        _register(trace_logger)

    state: Final = CollectionState(writer, send_gateway_traces)
    proxy_server.app.state.lens_collection = state
    try:
        await state.refresh()
        state.start()
        yield None
    finally:
        await state.aclose()
        litellm.logging_callback_manager.remove_callback_from_all_lists(trace_logger)
        await trace_logger.aclose()
        del proxy_server.app.state.lens_collection


@asynccontextmanager
async def _export_requests(spend_logger: LensExporter) -> AsyncGenerator[None, None]:
    spend_logger.start()
    _register(spend_logger)
    verbose_proxy_logger.info("Agent tracing enabled (store=lens)")
    try:
        yield None
    finally:
        litellm.logging_callback_manager.remove_callback_from_all_lists(spend_logger)
        await spend_logger.aclose()
