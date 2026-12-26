"""Profile rows and an in-process worker for the MCP server account contracts."""

import asyncio
import json
import os
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass
from hashlib import sha256
from typing import Final, LiteralString

import pytest
from integration._support.database import read_rows, write_rows
from integration._support.prisma_clients import connected_proxy_prisma
from pydantic import JsonValue

from litellm.proxy import proxy_server
from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache
from litellm.proxy.mcp_server.stored_auth_profiles import encrypt_auth_profiles
from litellm.proxy.utils import PrismaClient
from litellm.repositories.database import Database

SIGNING_VALUE: Final = "stub-signing-value"


def bearer_profile(identity: str, token: str | None = "stub-token") -> dict[str, JsonValue]:
    secret: Final[dict[str, JsonValue]] = {} if token is None else {"authentication_token": token}
    return {"id": identity, "auth_type": "bearer_token", **secret}


def machine_profile(
    identity: str, token_url: str = "https://issuer.invalid/token", client_secret: str | None = "stub-secret"
) -> dict[str, JsonValue]:
    secret: Final[dict[str, JsonValue]] = {} if client_secret is None else {"client_secret": client_secret}
    return {
        "id": identity,
        "auth_type": "oauth2",
        "oauth2_flow": "client_credentials",
        "client_id": "stub-client",
        "token_url": token_url,
        **secret,
    }


def store_profiles(
    server_id: str, profiles: Sequence[Mapping[str, JsonValue]], signing_value: str, *, touch: bool = True
) -> None:
    """Write the column as a save does, without the code under test."""
    rows: Final = encrypt_auth_profiles(server_id, tuple(profiles), None, signing_key=signing_value)
    assert isinstance(rows, tuple), rows
    write_additional_auth(server_id, json.dumps([dict(row) for row in rows]), touch=touch)


def write_additional_auth(server_id: str, value: str, *, touch: bool = True) -> None:
    stamp: Final[LiteralString] = ", updated_at = NOW() AT TIME ZONE 'UTC'" if touch else ""
    write_rows(
        'UPDATE "LiteLLM_MCPServerTable" SET additional_auth = %s::jsonb' + stamp + " WHERE server_id = %s",
        (value, server_id),
    )


def stored_profiles(server_id: str) -> JsonValue:
    (row,) = read_rows('SELECT additional_auth FROM "LiteLLM_MCPServerTable" WHERE server_id = %s', (server_id,))
    return row["additional_auth"]


def assign_key_by_sql(key: str, server_id: str, profile_id: str) -> None:
    """Write the grant as an assignment does, without the code under test."""
    write_rows(
        'UPDATE "LiteLLM_ObjectPermissionTable" SET mcp_auth_profiles = %s::jsonb WHERE object_permission_id = '
        '(SELECT object_permission_id FROM "LiteLLM_VerificationToken" WHERE token = %s)',
        (json.dumps({server_id: profile_id}), sha256(key.encode()).hexdigest()),
    )


@dataclass(frozen=True, slots=True)
class Pod:
    client: PrismaClient
    cache: UserApiKeyCache


@asynccontextmanager
async def local_pod(monkeypatch: pytest.MonkeyPatch, cache: UserApiKeyCache | None = None) -> AsyncIterator[Pod]:
    """This process as one proxy worker: a real database client and auth cache behind the runtime's globals."""
    async with connected_proxy_prisma() as client:
        database: Final = await Database.open(
            client, os.environ["DATABASE_URL"], None, writer_connections=2, reader_connections=0
        )
        try:
            held: Final = cache or UserApiKeyCache()
            monkeypatch.setattr(proxy_server, "prisma_client", client)
            monkeypatch.setattr(proxy_server, "user_api_key_cache", held)
            yield Pod(client, held)
        finally:
            await database.aclose()


@asynccontextmanager
async def stored_server(pod: Pod, **fields: object) -> AsyncIterator[str]:
    identity: Final = str(fields.get("server_id", f"profiles-{uuid.uuid4().hex}"))
    await pod.client.db.litellm_mcpservertable.create(
        data={
            "server_id": identity,
            "server_name": identity,
            "transport": "http",
            "url": "https://upstream.invalid/mcp",
            **fields,
        }
    )
    try:
        yield identity
    finally:
        await pod.client.db.litellm_mcpservertable.delete_many(where={"server_id": identity})


async def until(read: Callable[[], Awaitable[object]], expected: object, *, seconds: float = 10) -> None:
    deadline: Final = asyncio.get_running_loop().time() + seconds
    while (found := await read()) != expected:
        assert asyncio.get_running_loop().time() < deadline, f"still {found!r}, expected {expected!r}"
        await asyncio.sleep(0.05)
