import os
from typing import Final

import psycopg
import pytest
from litellm_proxy_extras.utils import ProxyExtrasDBManager
from psycopg import sql
from typing_extensions import LiteralString

_OWNERS: Final = (
    ("LiteLLM_UserTable", "user_id", "personal"),
    ("LiteLLM_TeamTable", "team_id", "team"),
    ("LiteLLM_OrganizationTable", "organization_id", "org"),
)


@pytest.fixture(autouse=True)
def owner_tables(unseeded_database: None) -> None:
    with psycopg.connect(os.environ["DATABASE_URL"]) as connection:
        connection.execute('CREATE TABLE "LiteLLM_MemoryTable" (scope TEXT, scope_id TEXT)')
        for table, column, _ in _OWNERS:
            connection.execute(
                sql.SQL("CREATE TABLE {} ({} TEXT PRIMARY KEY)").format(sql.Identifier(table), sql.Identifier(column))
            )


def _notes_left_after_owner_delete(table: str, column: str, scope: str) -> int:
    with psycopg.connect(os.environ["DATABASE_URL"]) as connection:
        connection.execute(sql.SQL("INSERT INTO {} VALUES ('owner')").format(sql.Identifier(table)))
        connection.execute("INSERT INTO \"LiteLLM_MemoryTable\" VALUES (%s, 'owner')", (scope,))
        connection.execute(
            sql.SQL("DELETE FROM {} WHERE {} = 'owner'").format(sql.Identifier(table), sql.Identifier(column))
        )
        return len(connection.execute('SELECT 1 FROM "LiteLLM_MemoryTable" WHERE scope = %s', (scope,)).fetchall())


@pytest.mark.parametrize(("table", "column", "scope"), _OWNERS)
def test_a_later_boot_succeeds_while_a_transaction_holds_an_owner_row(table: str, column: str, scope: str) -> None:
    assert ProxyExtrasDBManager.apply_memory_owner_deletion_triggers() is True
    with psycopg.connect(os.environ["DATABASE_URL"]) as holder:
        holder.execute(sql.SQL("INSERT INTO {} VALUES ('held')").format(sql.Identifier(table)))
        assert ProxyExtrasDBManager.apply_memory_owner_deletion_triggers() is True
    assert _notes_left_after_owner_delete(table, column, scope) == 0


@pytest.mark.parametrize(
    "damage",
    (
        'DROP TRIGGER litellm_delete_owned_memory ON "LiteLLM_TeamTable"',
        'ALTER TABLE "LiteLLM_TeamTable" DISABLE TRIGGER litellm_delete_owned_memory',
        "CREATE OR REPLACE FUNCTION litellm_delete_owned_memory() RETURNS TRIGGER AS "
        "$$ BEGIN RETURN NULL; END; $$ LANGUAGE plpgsql",
    ),
    ids=("missing", "disabled", "outdated-function"),
)
def test_a_later_boot_repairs_cleanup_that_no_longer_works(damage: LiteralString) -> None:
    assert ProxyExtrasDBManager.apply_memory_owner_deletion_triggers() is True
    with psycopg.connect(os.environ["DATABASE_URL"]) as connection:
        connection.execute(damage)
    assert _notes_left_after_owner_delete("LiteLLM_TeamTable", "team_id", "team") == 1
    with psycopg.connect(os.environ["DATABASE_URL"]) as connection:
        connection.execute('DELETE FROM "LiteLLM_MemoryTable"')

    assert ProxyExtrasDBManager.apply_memory_owner_deletion_triggers() is True

    assert _notes_left_after_owner_delete("LiteLLM_TeamTable", "team_id", "team") == 0
