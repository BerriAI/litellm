from datetime import datetime, timezone
from types import SimpleNamespace
from typing import Final

import httpx
import pytest

import litellm
from litellm.integrations.lens.collection import CollectionSettings
from litellm.integrations.lens.gateway_callback import GatewayLensLogger
from litellm.integrations.lens.policy import collection_state, managed_collection_active
from litellm.integrations.lens.proxy.tracing_runtime import manage_tracing
from litellm.integrations.lens.remote import LensConnection
from litellm.proxy import proxy_server
from litellm.types.proxy.auth.user_api_key_auth import UserAPIKeyAuth
from tests.unit.integrations.lens.collection_database import CollectionDatabase


def _trace_loggers() -> list[GatewayLensLogger]:
    return [callback for callback in litellm._async_success_callback if isinstance(callback, GatewayLensLogger)]


def _lens(connection: LensConnection) -> httpx.AsyncClient:
    return httpx.AsyncClient(
        base_url=connection.url, transport=httpx.MockTransport(lambda _request: httpx.Response(204))
    )


@pytest.mark.asyncio
async def test_gateway_traces_join_the_callbacks_only_after_an_administrator_picks_a_mode(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LITELLM_LENS_URL", "http://lens.test")
    monkeypatch.setenv("LITELLM_LENS_SERVICE_TOKEN", "test-service-token-with-32-characters")
    database: Final = CollectionDatabase(None, {})
    monkeypatch.setattr(proxy_server, "prisma_client", SimpleNamespace(writer_db=database))

    async with manage_tracing(enabled=True, client_factory=_lens):
        state: Final = collection_state()
        assert state is not None and state.settings == CollectionSettings()
        assert _trace_loggers() == [] and not managed_collection_active()
        database.mode = "selected"
        await state.refresh()
        (trace_logger,) = _trace_loggers()
        assert managed_collection_active() and trace_logger.task is not None

    assert _trace_loggers() == [] and collection_state() is None
    assert trace_logger.closed and trace_logger.task.done()


@pytest.mark.asyncio
async def test_a_gateway_without_a_database_keeps_its_existing_exports_and_no_collection_state(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LITELLM_LENS_URL", "http://lens.test")
    monkeypatch.setenv("LITELLM_LENS_SERVICE_TOKEN", "test-service-token-with-32-characters")
    monkeypatch.setattr(proxy_server, "prisma_client", None)

    async with manage_tracing(enabled=True, client_factory=_lens):
        assert collection_state() is None and not managed_collection_active() and _trace_loggers() == []


@pytest.mark.asyncio
async def test_traces_still_queued_at_shutdown_are_delivered_under_the_saved_rules(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LITELLM_LENS_URL", "http://lens.test")
    monkeypatch.setenv("LITELLM_LENS_SERVICE_TOKEN", "test-service-token-with-32-characters")
    database: Final = CollectionDatabase("everyone", {})
    monkeypatch.setattr(proxy_server, "prisma_client", SimpleNamespace(writer_db=database))
    trace_posts: Final[list[httpx.Request]] = []

    def lens(connection: LensConnection) -> httpx.AsyncClient:
        def receive(request: httpx.Request) -> httpx.Response:
            if request.url.path == "/v1/traces":
                trace_posts.append(request)
            return httpx.Response(200 if request.url.path == "/v1/traces" else 204)

        return httpx.AsyncClient(base_url=connection.url, transport=httpx.MockTransport(receive))

    at: Final = datetime(2026, 1, 1, tzinfo=timezone.utc)
    async with manage_tracing(enabled=True, client_factory=lens):
        (trace_logger,) = _trace_loggers()
        await trace_logger.async_log_success_event(
            {
                "call_type": "acompletion",
                "api_call_start_time": at,
                "litellm_params": {"metadata": {"user_api_key_auth": UserAPIKeyAuth(user_id="owner")}},
                "standard_logging_object": {
                    "id": "queued-at-shutdown",
                    "model": "test-model",
                    "call_type": "acompletion",
                },
            },
            None,
            at,
            at,
        )

    assert (len(trace_posts), trace_logger.spans_sent, trace_logger.spans_dropped) == (1, 1, 0)
