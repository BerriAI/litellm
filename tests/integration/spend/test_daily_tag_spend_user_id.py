import os
from collections.abc import Iterator, Mapping
from typing import Final
from uuid import uuid4

import psycopg
import pytest

from litellm.proxy.db.daily_spend_bulk_upsert import DAILY_SPEND_TABLES, build_bulk_upsert, merge_by_conflict_key

TAG_TABLE: Final = DAILY_SPEND_TABLES["tag"]
QUEUED_BY_AN_OLDER_RELEASE: Final[Mapping[str, object]] = {"api_requests": 1}
SAVINGS_ADJUSTMENT: Final[Mapping[str, object]] = {"api_requests": 0, "autorouter_savings_spend": 0.5}
ALICE: Final[Mapping[str, object]] = {"user_id": "alice", "api_requests": 1}
BOB: Final[Mapping[str, object]] = {"user_id": "bob", "api_requests": 1}
NO_USER: Final[Mapping[str, object]] = {"user_id": "", "api_requests": 1}
STORED: Final = """
    SELECT user_id, prompt_tokens, completion_tokens, api_requests, spend FROM "LiteLLM_DailyTagSpend" WHERE tag = $1
"""
WRITTEN_BY_AN_OLDER_RELEASE: Final = """
    INSERT INTO "LiteLLM_DailyTagSpend"
        (id, tag, date, api_key, model, custom_llm_provider, mcp_namespaced_tool_name, endpoint, prompt_tokens,
         completion_tokens, api_requests, spend, updated_at)
    VALUES (gen_random_uuid()::text, $1, '2026-12-28', 'one-key', '', '', '', '', $2, $3, $4, $5, now())
"""


@pytest.fixture
def database() -> Iterator[psycopg.Connection]:
    with psycopg.connect(os.environ["DATABASE_URL"], cursor_factory=psycopg.RawCursor) as connection:
        yield connection
        connection.rollback()


def _row(tag: str, write: Mapping[str, object]) -> Mapping[str, object]:
    return {"tag": tag, "date": "2026-12-28", "api_key": "one-key", **write}


def _flush(database: psycopg.Connection, *rows: Mapping[str, object]) -> None:
    statement, params = build_bulk_upsert(TAG_TABLE, merge_by_conflict_key(TAG_TABLE, rows))
    database.execute(statement, params)


@pytest.mark.parametrize("in_one_flush", [True, False], ids=["one_flush", "a_flush_each"])
@pytest.mark.parametrize(
    ("writes", "stored"),
    [
        ((ALICE, ALICE), "alice"),
        ((ALICE, BOB), ""),
        ((ALICE, BOB, ALICE), ""),
        ((NO_USER, ALICE), ""),
        ((ALICE, NO_USER), ""),
        ((QUEUED_BY_AN_OLDER_RELEASE, ALICE), ""),
        ((ALICE, QUEUED_BY_AN_OLDER_RELEASE), ""),
        ((ALICE, SAVINGS_ADJUSTMENT), "alice"),
        ((SAVINGS_ADJUSTMENT, ALICE), "alice"),
        ((SAVINGS_ADJUSTMENT,), None),
    ],
)
def test_a_stored_tag_row_names_a_user_only_while_all_of_its_usage_is_theirs(
    database: psycopg.Connection, writes: tuple[Mapping[str, object], ...], stored: str | None, in_one_flush: bool
) -> None:
    tag: Final = f"tag-{uuid4().hex}"
    rows: Final = tuple(_row(tag, write) for write in writes)
    for flush in (rows,) if in_one_flush else tuple((row,) for row in rows):
        _flush(database, *flush)

    assert database.execute(STORED, (tag,)).fetchall() == [
        (stored, 0, 0, sum(int(str(write["api_requests"])) for write in writes), 0.0)
    ]


@pytest.mark.parametrize(
    ("prompt_tokens", "completion_tokens", "requests", "spend"),
    [(5, 0, 0, 0.0), (0, 5, 0, 0.0), (0, 0, 5, 0.0), (0, 0, 0, 0.25)],
    ids=["prompt_tokens_only", "completion_tokens_only", "requests_only", "spend_only"],
)
def test_a_user_never_takes_over_the_usage_an_older_release_stored(
    database: psycopg.Connection, prompt_tokens: int, completion_tokens: int, requests: int, spend: float
) -> None:
    tag: Final = f"tag-{uuid4().hex}"
    database.execute(WRITTEN_BY_AN_OLDER_RELEASE, (tag, prompt_tokens, completion_tokens, requests, spend))
    _flush(database, _row(tag, ALICE))

    assert database.execute(STORED, (tag,)).fetchall() == [
        ("", prompt_tokens, completion_tokens, requests + 1, spend)
    ]
