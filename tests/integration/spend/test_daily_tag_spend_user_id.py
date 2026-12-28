import os
from collections.abc import Iterator, Mapping
from typing import Final
from uuid import uuid4

import psycopg
import pytest

from psycopg import sql

from litellm.proxy.db.daily_spend_bulk_upsert import (
    DAILY_SPEND_TABLES,
    DailySpendTable,
    build_bulk_upsert,
    merge_by_conflict_key,
)

OLDER_RELEASE: Final[Mapping[str, str]] = {}
ALICE: Final[Mapping[str, str]] = {"user_id": "alice"}
BOB: Final[Mapping[str, str]] = {"user_id": "bob"}
NO_USER: Final[Mapping[str, str]] = {"user_id": ""}


@pytest.fixture
def database() -> Iterator[psycopg.Connection]:
    with psycopg.connect(os.environ["DATABASE_URL"], cursor_factory=psycopg.RawCursor) as connection:
        yield connection
        connection.rollback()


@pytest.mark.parametrize("table", [DAILY_SPEND_TABLES["tag"], DAILY_SPEND_TABLES["team"]], ids=["tag", "team"])
@pytest.mark.parametrize(
    ("writes", "stored"),
    [
        ((ALICE, ALICE), "alice"),
        ((OLDER_RELEASE, ALICE), "alice"),
        ((ALICE, OLDER_RELEASE), "alice"),
        ((OLDER_RELEASE, OLDER_RELEASE), None),
        ((ALICE, BOB), ""),
        ((ALICE, BOB, ALICE), ""),
        ((NO_USER, ALICE), ""),
        ((ALICE, NO_USER), ""),
        ((OLDER_RELEASE, ALICE, BOB), ""),
    ],
)
def test_a_stored_row_keeps_its_user_until_another_one_uses_the_same_key(
    database: psycopg.Connection, table: DailySpendTable, writes: tuple[Mapping[str, str], ...], stored: str | None
) -> None:
    entity: Final = f"entity-{uuid4().hex}"
    for write in writes:
        row = {table.entity_id_column: entity, "date": "2026-12-28", "api_key": "one-key", "api_requests": 1, **write}
        statement, params = build_bulk_upsert(table, merge_by_conflict_key(table, (row,)))
        database.execute(statement, params)

    assert database.execute(
        sql.SQL("SELECT user_id, api_requests FROM {} WHERE {} = $1").format(
            sql.Identifier(table.name), sql.Identifier(table.entity_id_column)
        ),
        (entity,),
    ).fetchall() == [(stored, len(writes))]
