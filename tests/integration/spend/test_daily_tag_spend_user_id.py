import os
from collections.abc import Iterator, Mapping
from typing import Final
from uuid import uuid4

import psycopg
import pytest

from litellm.proxy.db.daily_spend_bulk_upsert import DAILY_SPEND_TABLES, build_bulk_upsert, merge_by_conflict_key

TAG_TABLE: Final = DAILY_SPEND_TABLES["tag"]
OLDER_RELEASE: Final[Mapping[str, str]] = {}
ALICE: Final[Mapping[str, str]] = {"user_id": "alice"}
BOB: Final[Mapping[str, str]] = {"user_id": "bob"}
NO_USER: Final[Mapping[str, str]] = {"user_id": ""}


@pytest.fixture
def database() -> Iterator[psycopg.Connection]:
    with psycopg.connect(os.environ["DATABASE_URL"], cursor_factory=psycopg.RawCursor) as connection:
        yield connection
        connection.rollback()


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
def test_a_stored_tag_row_keeps_its_user_until_another_one_uses_the_same_key(
    database: psycopg.Connection, writes: tuple[Mapping[str, str], ...], stored: str | None
) -> None:
    tag: Final = f"tag-{uuid4().hex}"
    for write in writes:
        sql, params = build_bulk_upsert(
            TAG_TABLE,
            merge_by_conflict_key(
                TAG_TABLE, ({"tag": tag, "date": "2026-12-28", "api_key": "one-key", "api_requests": 1, **write},)
            ),
        )
        database.execute(sql, params)

    assert database.execute(
        'SELECT user_id, api_requests FROM "LiteLLM_DailyTagSpend" WHERE tag = $1', (tag,)
    ).fetchall() == [(stored, len(writes))]
