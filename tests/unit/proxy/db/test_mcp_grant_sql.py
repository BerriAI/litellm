from types import SimpleNamespace
from typing import Final

import pytest

from litellm.proxy.db.mcp_grant_sql import grant_sql


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ("", '"public"'),
        ("?schema=Tenant-A", '"Tenant-A"'),
        ("?connection_limit=4&schema=app%241", '"app$1"'),
        ("?schema=Quoted%22Tenant", '"Quoted""Tenant"'),
    ],
)
def test_grant_reads_follow_the_reader_schema(monkeypatch: pytest.MonkeyPatch, query: str, expected: str) -> None:
    monkeypatch.setenv("DATABASE_URL", "postgresql://localhost/db?schema=writer")
    client: Final = SimpleNamespace(_datasource={"url": f"postgresql://localhost/db{query}"})
    sql: Final = grant_sql(client, 'SELECT * FROM {schema}."permissions" WHERE id = $1')
    assert sql == f'SELECT * FROM {expected}."permissions" WHERE id = $1'


def test_connected_writer_precedes_a_later_environment_change(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DATABASE_URL", "postgresql://localhost/db?schema=future")
    client: Final = SimpleNamespace(_engine_db_url="postgresql://localhost/db?schema=current")
    assert grant_sql(client, 'UPDATE {schema}."keys" SET name = $1') == 'UPDATE "current"."keys" SET name = $1'


def test_routed_grants_follow_the_active_read_target() -> None:
    from prisma import Prisma

    from litellm.proxy.db.prisma_client import PrismaWrapper
    from litellm.proxy.db.routing_prisma_wrapper import RoutingPrismaWrapper
    from litellm.repositories.strict_cache_refill import release_strict_cache_refill, require_strict_cache_refill

    writer: Final = PrismaWrapper(Prisma(datasource={"url": "postgresql://localhost/db?schema=writer"}))
    reader: Final = PrismaWrapper(Prisma(datasource={"url": "postgresql://localhost/db?schema=reader"}))
    routed: Final = RoutingPrismaWrapper(writer, reader)
    statement: Final = 'SELECT * FROM {schema}."permissions"'
    assert grant_sql(routed, statement) == 'SELECT * FROM "reader"."permissions"'
    token: Final = require_strict_cache_refill()
    try:
        assert grant_sql(routed, statement) == 'SELECT * FROM "writer"."permissions"'
    finally:
        release_strict_cache_refill(token)
