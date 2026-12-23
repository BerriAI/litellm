"""Sending the same vendor server again and again keeps its OAuth client, whichever proxy takes each write.

A proxy that has discovered the issuer is simulated by leaving the issuer out of the write, as the route does."""

from __future__ import annotations

import itertools
import uuid
from collections.abc import Iterator, Mapping
from typing import Final

import pytest

from litellm.proxy._types import NewMCPServerRequest, UpdateMCPServerRequest
from litellm.proxy.mcp_server.db import create_mcp_server, decrypt_credentials, update_mcp_server
from litellm.proxy.utils import PrismaClient
from tests.integration._support.agent_database import migrated_database
from tests.integration._support.prisma_clients import connected_proxy_prisma

_ISSUER: Final = "https://app.vendor.example"
_URL: Final = "https://mcp.vendor.example/mcp"
_CLIENTS: Final = (
    {"client_id": "vendor-client", "client_secret": "vendor-secret"},
    {"client_id": "vendor-client"},
    {
        "client_id": "vendor-client",
        "client_secret": "vendor-secret",
        "token_endpoint_auth_method": "client_secret_post",
    },
)
# True: the proxy taking the write has discovered the issuer, so it drops the echoed one before writing.
_ORDERS: Final = tuple(itertools.product((False, True), repeat=4))


@pytest.fixture(scope="module")
def _migrated_database() -> Iterator[str]:
    with migrated_database() as url:
        yield url


@pytest.fixture
def database(_migrated_database: str, monkeypatch: pytest.MonkeyPatch) -> str:
    monkeypatch.setenv("DATABASE_URL", _migrated_database)
    monkeypatch.delenv("DIRECT_URL", raising=False)
    monkeypatch.setenv("LITELLM_SALT_KEY", "repeated-saves")
    return _migrated_database


async def _stored_client(prisma: PrismaClient, server_id: str) -> Mapping[str, object]:
    row: Final = await prisma.db.litellm_mcpservertable.find_unique(where={"server_id": server_id})
    assert row is not None
    credentials: Final = decrypt_credentials(dict(row.credentials or {}))
    return {key: value for key, value in credentials.items() if not key.startswith("dcr_")}


async def _save_repeatedly(prisma: PrismaClient, client: Mapping[str, str], order: tuple[bool, ...]) -> None:
    server_id: Final = f"repeated-{uuid.uuid4().hex}"
    server: Final = {
        "server_id": server_id,
        "transport": "http",
        "auth_type": "oauth2",
        "url": _URL,
        "credentials": client,
    }
    await create_mcp_server(prisma, NewMCPServerRequest.model_validate(server), "admin")
    for discovered in order:
        body = {**server, **({} if discovered else {"issuer": _ISSUER})}
        await update_mcp_server(prisma, UpdateMCPServerRequest.model_validate(body), "admin")

        assert await _stored_client(prisma, server_id) == client, order


@pytest.mark.asyncio
@pytest.mark.parametrize("client", _CLIENTS, ids=["confidential", "no-secret", "auth-method"])
async def test_the_same_save_on_any_proxy_never_loses_the_client(database: str, client: Mapping[str, str]) -> None:
    async with connected_proxy_prisma(database) as prisma:
        for order in _ORDERS:
            await _save_repeatedly(prisma, client, order)
