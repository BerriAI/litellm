"""Profile rows and an in-process worker for the MCP server account contracts."""

import json
import os
from collections.abc import AsyncIterator, Mapping, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Final, LiteralString

import pytest
from integration._support.database import write_rows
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
