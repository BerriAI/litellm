import asyncio
import logging
import os
import sys
from collections.abc import Awaitable, Callable, Iterator
from pathlib import Path
from typing import Final
from urllib.parse import urlsplit, urlunsplit

import pytest
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient

from litellm._logging import verbose_proxy_logger
from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth
from litellm.proxy.agent_discovery.api import router
from litellm.proxy.agent_discovery.database import Store
from litellm.proxy.agent_discovery.records import Unavailable
from litellm.proxy.agent_discovery.sources import create, stop
from litellm.proxy.agent_discovery.startup import lifespan
from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
from tests.integration.management._discovery import (
    AWS,
    observer,
    saved,
)
from tests.integration.management._discovery_startup import isolated_store
from tests.unit.proxy.conftest import fips_mode, fips_openssl  # noqa: F401  # pytest fixtures

pytestmark: Final = pytest.mark.asyncio


@pytest.fixture
def store() -> Iterator[Store]:
    yield from isolated_store()


async def eventually(condition: Callable[[], Awaitable[bool]], within: float = 45) -> None:
    async def poll() -> None:
        while not await condition():
            await asyncio.sleep(0.05)

    await asyncio.wait_for(poll(), within)


async def test_discovery_reconnects_with_the_current_prisma_url(store: Store, monkeypatch: pytest.MonkeyPatch) -> None:
    app: Final = FastAPI()
    url: Final = os.environ["DATABASE_URL"]
    prefix: Final = url + ("&" if "?" in url else "?") + "pool_timeout=1&schema=public&application_name="
    monkeypatch.setenv("DATABASE_URL", prefix + "original")
    async with lifespan(app, lambda: None):
        active: Final[object] = getattr(app.state, "discovery", None)
        assert isinstance(active, Store)
        for name in ("original", "rotated", "refreshed"):
            monkeypatch.setenv("DATABASE_URL", prefix + name)
            async with active.transaction(read=True), observer(store) as db:
                result: Final = await db.execute(
                    """SELECT EXISTS (SELECT 1 FROM pg_stat_activity
                    WHERE datname=current_database() AND application_name=%s AND xact_start IS NOT NULL) AS connected""",
                    (name,),
                )
                assert await result.fetchone() == {"connected": True}
        monkeypatch.delenv("DATABASE_URL")
        with pytest.raises(Unavailable):
            async with active.transaction(read=True):
                pytest.fail("a missing database URL must not reuse old credentials")
        monkeypatch.setenv("DATABASE_URL", url)
    assert getattr(app.state, "discovery", None) is None


async def test_discovery_uses_the_public_schema_when_the_url_names_none(
    store: Store, monkeypatch: pytest.MonkeyPatch
) -> None:
    endpoint: Final = urlsplit(os.environ["DATABASE_URL"])
    monkeypatch.setenv("DATABASE_URL", urlunsplit(endpoint._replace(query="options=-csearch_path%3Dpg_catalog")))
    app: Final = FastAPI()
    async with lifespan(app, lambda: None):
        active: Final[object] = getattr(app.state, "discovery", None)
        assert isinstance(active, Store)
        await create(active, AWS)


@pytest.mark.parametrize(
    ("query", "starts"),
    [
        ("sslmode=require&sslaccept=strict", False),
        ("channel_binding=require", False),
        ("gssencmode=require", False),
        ("sslmode=require&sslidentity=client.p12", False),
        ("sslmode=require&sslaccept=strict&sslrootcert=ca.pem", False),
        ("sslmode=require&sslaccept=strict&sslcert=ca.pem", True),
        ("sslmode=require&sslaccept=accept_invalid_certs", True),
        ("sslmode=disable&sslaccept=strict", True),
    ],
)
async def test_discovery_stays_off_when_it_cannot_keep_the_tls_checks_of_the_url(
    store: Store, monkeypatch: pytest.MonkeyPatch, query: str, starts: bool
) -> None:
    monkeypatch.setenv("DATABASE_URL", "postgresql://user@127.0.0.1:1/none?" + query)
    async with lifespan(FastAPI(), lambda: None) as task:
        assert (task is not None) is starts


async def test_discovery_only_runs_during_a_configured_lifespan(
    store: Store, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(verbose_proxy_logger, "propagate", True)
    app: Final = FastAPI()
    with monkeypatch.context() as patch:
        patch.setenv("DATABASE_URL", "")
        async with lifespan(app, lambda: None) as task:
            assert task is None
            assert getattr(app.state, "discovery", None) is None
    assert "Check DATABASE_URL" in caplog.text
    source: Final = await create(store, AWS)
    # A proxy that cannot start a Python child serves what it has and claims nothing.
    monkeypatch.setattr(sys, "executable", str(tmp_path / "missing-python"))

    async def warned() -> bool:
        return "Discovery cannot scan" in caplog.text

    async with lifespan(app, lambda: None) as running_task:
        assert running_task is not None
        assert isinstance(getattr(app.state, "discovery", None), Store)
        await eventually(warned)
        assert (await saved(store, source.source_id)).attempted is None
    assert getattr(app.state, "discovery", None) is None


@pytest.mark.usefixtures("fips_mode")
async def test_discovery_stays_off_in_the_fips_build(
    store: Store, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(verbose_proxy_logger, "propagate", True)
    app: Final = FastAPI()
    async with lifespan(app, lambda: None) as task:
        assert task is None
        assert getattr(app.state, "discovery", None) is None
    warnings: Final = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert warnings == ["Discovery is off: the FIPS build of LiteLLM does not support it yet"]


async def test_discovery_routes_exist_only_during_configured_lifespan(
    store: Store, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    from litellm._logging import verbose_proxy_logger
    from litellm.proxy.agent_discovery.startup import lifespan

    monkeypatch.setattr(verbose_proxy_logger, "propagate", True)
    app: Final = FastAPI()
    app.include_router(router)
    assert callable(user_api_key_auth)
    app.dependency_overrides[user_api_key_auth] = lambda: UserAPIKeyAuth(
        user_role=LitellmUserRoles.PROXY_ADMIN_VIEW_ONLY, user_id="viewer"
    )
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test/v1/agents/discovery/") as client:
        with monkeypatch.context() as patch:
            patch.setenv("DATABASE_URL", "")
            async with lifespan(app, lambda: None) as task:
                assert task is None
                assert (await client.get("sources")).status_code == 404
        assert "Check DATABASE_URL" in caplog.text
        await create(store, AWS)
        with monkeypatch.context() as patch:
            patch.setattr(sys, "executable", str(tmp_path / "missing-python"))

            async def warned() -> bool:
                return "Discovery cannot scan" in caplog.text

            async with lifespan(app, lambda: None):
                await eventually(warned)
                blocked: Final = await client.get("sources")
                assert blocked.status_code == 200
                assert blocked.json()["sources"][0]["attempted"] is None
        assert await stop(store, True, "operator")
        async with lifespan(app, lambda: None):
            response: Final = await client.get("sources")
            assert response.status_code == 200, response.text
            assert response.json()["stopped"] is True
            assert response.headers["cache-control"] == "no-store"
        assert (await client.get("sources")).status_code == 404
