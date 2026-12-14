import asyncio

import httpx

from litellm.proxy.agent_discovery.reader import inventory_lifespan


def test_worker_connection_pool_belongs_to_each_lifespan(monkeypatch):
    events = []

    class Pool:
        def __init__(self, **kwargs):
            self.loop = asyncio.get_running_loop()

        async def __aenter__(self):
            events.append(("open", self.loop))
            return self

        async def __aexit__(self, *args):
            assert asyncio.get_running_loop() is self.loop
            events.append(("closed", self.loop))

        async def handle_async_request(self, request):
            assert asyncio.get_running_loop() is self.loop
            events.append(("read", self.loop))
            return httpx.Response(200)

    monkeypatch.setattr(httpx, "AsyncHTTPTransport", Pool)

    async def exercise():
        async with inventory_lifespan() as transport:
            assert transport is not None
            await transport.aclose()
            await transport.handle_async_request(httpx.Request("GET", "http://worker"))

    monkeypatch.setenv("DISCOVERY_SERVICE_URL", "http://worker")
    asyncio.run(exercise())
    asyncio.run(exercise())
    assert [event for event, _ in events] == ["open", "read", "closed"] * 2
    assert events[0][1] is not events[3][1]


def test_proxy_startup_provides_transport_before_lazy_routes_load(monkeypatch):
    from contextlib import asynccontextmanager

    from fastapi import APIRouter, FastAPI, Request
    from fastapi.testclient import TestClient

    from litellm.proxy import proxy_server

    @asynccontextmanager
    async def inner(app, resources):
        yield {"database": None, "tracing_receiver": None}

    monkeypatch.setattr(proxy_server, "_proxy_lifespan", inner)
    for enabled in (False, True):
        if enabled:
            monkeypatch.setenv("DISCOVERY_SERVICE_URL", "http://127.0.0.1:4874")
        else:
            monkeypatch.delenv("DISCOVERY_SERVICE_URL", raising=False)
        app = FastAPI(lifespan=proxy_server.proxy_startup_event)
        with TestClient(app) as client:
            router = APIRouter()

            @router.get("/first-read")
            def check(request: Request):
                return hasattr(request.state, "inventory_transport")

            app.include_router(router)
            assert client.get("/first-read").json() is enabled


def test_invalid_trust_file_disables_only_inventory(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("SSL_CERT_FILE", str(tmp_path / "missing"))

    async def exercise() -> None:
        async with inventory_lifespan() as transport:
            assert transport is None

    asyncio.run(exercise())


def test_worker_payload_matches_requested_source() -> None:
    import pytest

    from litellm.proxy.agent_discovery.reader import validate_snapshot

    valid = dict(
        source="demo",
        provider="vertex_ai",
        region="us-east1",
        account=None,
        project="demo-project",
        stale=False,
        retired=False,
        enabled=True,
        total=0,
        active_scan=None,
        published_at=None,
        scanning=False,
        failures=0,
        last_error=None,
        agents=[],
    )
    assert validate_snapshot(valid, "demo") == valid
    for invalid in (
        None,
        {},
        {**valid, "total": -1},
        {**valid, "source": "other"},
        {**valid, "enabled": 1},
        {**valid, "agents": [{}]},
    ):
        with pytest.raises(ValueError, match=r"validation error|invalid discovery inventory"):
            validate_snapshot(invalid, "demo")
