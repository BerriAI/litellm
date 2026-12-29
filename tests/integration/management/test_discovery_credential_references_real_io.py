"""A saved os.environ/ reference, through the real credentials API and Postgres."""

import os
from functools import partial
from typing import Final
from uuid import uuid4

import pytest
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient

import litellm
from litellm.caching.caching import DualCache
from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth
from litellm.proxy.agent_discovery.contracts import DiscoverySource
from litellm.proxy.agent_discovery.credentials import environment
from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
from litellm.proxy.common_utils.credential_hydration import hydrate_named_credential_authoritative
from litellm.proxy.credential_endpoints.endpoints import router as credential_router
from litellm.proxy.utils import PrismaClient, ProxyLogging
from litellm.repositories.database import Database

pytestmark: Final = pytest.mark.asyncio


@pytest.mark.parametrize("variable_is_set", [True, False], ids=["set", "unset"])
async def test_a_saved_reference_is_read_or_refused(monkeypatch: pytest.MonkeyPatch, variable_is_set: bool) -> None:
    monkeypatch.setenv("LITELLM_SALT_KEY", "discovery-credential-tests")
    monkeypatch.setenv("FINANCE_AWS_ID", "finance-id")
    monkeypatch.delenv("FINANCE_AWS_SECRET", raising=False)
    if variable_is_set:
        monkeypatch.setenv("FINANCE_AWS_SECRET", "finance-secret")
    # The proxy's own cloud access, which a scan must never fall back to.
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "proxy-own")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "proxy-own")
    monkeypatch.setattr(litellm, "credential_list", [])
    url: Final = os.environ["DATABASE_URL"]
    prisma: Final = PrismaClient(url, ProxyLogging(DualCache()))
    await prisma.connect()
    opened: Final = await Database.open(prisma, url, None, writer_connections=2, reader_connections=0)
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", prisma)
    app: Final = FastAPI()
    app.include_router(credential_router)
    app.dependency_overrides[user_api_key_auth] = lambda: UserAPIKeyAuth(
        user_role=LitellmUserRoles.PROXY_ADMIN, user_id="admin"
    )
    name: Final = f"finance-{uuid4().hex[:8]}"
    source: Final = DiscoverySource(
        name="prod", credential_name=name, provider="aws_agentcore", account="123456789012", region="us-east-1"
    )
    lookup: Final = partial(hydrate_named_credential_authoritative, prisma_client=prisma)
    values: Final = {
        "aws_access_key_id": "os.environ/FINANCE_AWS_ID",
        "aws_secret_access_key": "os.environ/FINANCE_AWS_SECRET",
    }
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as api:
        try:
            added: Final = await api.post(
                "/credentials", json={"credential_name": name, "credential_values": values, "credential_info": {}}
            )
            assert added.status_code == 200, added.text
            # Another replica, or this one restarted: nothing in memory.
            monkeypatch.setattr(litellm, "credential_list", [])
            if variable_is_set:
                assert await environment(source, lookup) == {
                    "AWS_ACCESS_KEY_ID": "finance-id",
                    "AWS_SECRET_ACCESS_KEY": "finance-secret",
                }
            else:
                with pytest.raises(ValueError, match="Unknown credential"):
                    await environment(source, lookup)
        finally:
            await api.delete(f"/credentials/{name}")
            await opened.aclose()
