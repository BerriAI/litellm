import asyncio
import json
import uuid
from collections.abc import Iterator
from datetime import datetime, timedelta, timezone
from typing import Final

import pytest
from fastapi import HTTPException

from litellm.proxy.common_utils.periodic_reload_schedule import (
    claim_shared_run,
    clear_reload_interval,
    read_reload_schedule,
    write_reload_interval,
)
from litellm.proxy.mcp_server.db import (
    create_mcp_server_oauth_client_credentials_if_absent,
    get_mcp_server_oauth_client_credentials,
)
from litellm.proxy.mcp_server.toolset_db import get_mcp_toolset, get_mcp_toolset_by_name
from litellm.proxy.moyai_endpoints import _MOYAI_NONCE_CONFIG_PREFIX, _claim_connect_nonce
from litellm.proxy.proxy_server import TUNING_BASELINE_PARAM_NAME, ProxyStartupEvent
from litellm.repositories.strict_cache_refill import release_strict_cache_refill, require_strict_cache_refill
from tests.integration._support.agent_database import migrated_database
from tests.integration._support.database import read_rows, write_rows
from tests.integration._support.prisma_clients import connected_proxy_database


@pytest.fixture(scope="module")
def writer() -> Iterator[str]:
    with migrated_database() as url:
        yield url


@pytest.fixture(scope="module")
def replica() -> Iterator[str]:
    with migrated_database() as url:
        yield url


@pytest.mark.asyncio
async def test_only_the_first_nonce_claim_succeeds_and_a_replay_cannot_extend_its_expiry(writer: str) -> None:
    nonce: Final = uuid.uuid4().hex
    async with connected_proxy_database(writer) as client:
        await _claim_connect_nonce(client, nonce, 47)
        with pytest.raises(HTTPException) as rejected:
            await _claim_connect_nonce(client, nonce, 49)
    assert (rejected.value.status_code, rejected.value.detail) == (400, "Invalid Moyai connect code")
    assert read_rows(
        'SELECT param_value FROM "LiteLLM_Config" WHERE param_name = %s',
        (_MOYAI_NONCE_CONFIG_PREFIX + nonce,),
        database_url=writer,
    ) == [{"param_value": {"exp": 47}}]


@pytest.mark.asyncio
async def test_a_competing_oauth_registration_leaves_the_winning_client_intact(writer: str) -> None:
    server: Final = uuid.uuid4().hex
    register: Final = create_mcp_server_oauth_client_credentials_if_absent
    async with connected_proxy_database(writer) as client:
        assert await register(client, server, {"dcr_issuer": "first"})
        assert not await register(client, server, {"dcr_issuer": "second"})
        assert await get_mcp_server_oauth_client_credentials(client, server, use_writer=True) == {"dcr_issuer": "first"}


@pytest.mark.asyncio
async def test_startup_adopts_the_winning_baseline_before_it_reaches_the_replica(writer: str, replica: str) -> None:
    winner: Final = {"deployment": uuid.uuid4().hex}
    write_rows(
        'INSERT INTO "LiteLLM_Config" (param_name, param_value) VALUES (%s, %s::jsonb)',
        (TUNING_BASELINE_PARAM_NAME, json.dumps(winner)),
        database_url=writer,
    )
    async with connected_proxy_database(writer, replica) as client:
        assert await ProxyStartupEvent._load_heuristic_v1_tuning_baselines(client, []) == winner


@pytest.mark.asyncio
async def test_strict_toolset_reads_use_the_writer_only_during_refill(writer: str, replica: str) -> None:
    key: Final = uuid.uuid4().hex
    for url, origin in ((writer, "current"), (replica, "stale")):
        write_rows(
            'INSERT INTO "LiteLLM_MCPToolsetTable" (toolset_id, toolset_name, description) VALUES (%s, %s, %s)',
            (key, key, origin),
            database_url=url,
        )
    async with connected_proxy_database(writer, replica) as client:
        for lookup in (get_mcp_toolset, get_mcp_toolset_by_name):
            before: Final = await lookup(client, key)
            token: Final = require_strict_cache_refill()
            try:
                during: Final = await lookup(client, key)
            finally:
                release_strict_cache_refill(token)
            after: Final = await lookup(client, key)
            assert before and during and after
            assert (before.description, during.description, after.description) == ("stale", "current", "stale")


@pytest.mark.asyncio
async def test_one_pod_claims_a_reload_and_stale_snapshots_cannot_overwrite_admin_changes(writer: str) -> None:
    key: Final = uuid.uuid4().hex
    now: Final = datetime(2026, 1, 1, 1, 2, 3, 456789, tzinfo=timezone.utc)
    async with connected_proxy_database(writer) as client:
        await write_reload_interval(client, key, 4)
        initial: Final = await read_reload_schedule(client, key)
        assert initial is not None
        claims: Final = await asyncio.gather(*(claim_shared_run(client, key, initial, now) for _ in range(5)))
        assert sum(claims) == 1
        claimed: Final = await read_reload_schedule(client, key)
        assert claimed and claimed.last_run_at == now.replace(microsecond=456000)
        await write_reload_interval(client, key, 7)
        assert not await claim_shared_run(client, key, claimed, now + timedelta(hours=8))
        changed: Final = await read_reload_schedule(client, key)
        assert changed and changed.interval_hours == 7 and changed.last_run_at == claimed.last_run_at
        await clear_reload_interval(client, key)
        assert not await claim_shared_run(client, key, changed, now + timedelta(hours=10))
