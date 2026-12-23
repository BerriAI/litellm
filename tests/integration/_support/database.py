import os
import uuid
from collections.abc import Generator, Mapping
from contextlib import contextmanager
from types import MappingProxyType
from typing import Final, LiteralString
from urllib.parse import urlsplit, urlunsplit

import psycopg
from psycopg import sql
from psycopg.rows import dict_row
from pydantic import JsonValue, TypeAdapter

ROWS: Final = TypeAdapter(list[dict[str, JsonValue]])


def read_rows(
    query: str, parameters: tuple[str, ...], *, database_url: str | None = None
) -> list[dict[str, JsonValue]]:
    with psycopg.connect(database_url or os.environ["DATABASE_URL"], row_factory=dict_row) as connection:
        connection.execute("SET TRANSACTION READ ONLY")
        return ROWS.validate_python(connection.execute(query, parameters).fetchall())


_PERIOD_SPEND_ENTITIES: Final[Mapping[str, tuple[str, LiteralString]]] = MappingProxyType(
    {
        "LiteLLM_VerificationToken": ("key", "e.token"),
        "LiteLLM_TeamTable": ("team", "e.team_id"),
        "LiteLLM_UserTable": ("user", "e.user_id"),
        "LiteLLM_EndUserTable": ("end_user", "e.user_id"),
        "LiteLLM_OrganizationTable": ("organization", "e.organization_id"),
        "LiteLLM_TagTable": ("tag", "e.tag_name"),
        "LiteLLM_TeamMembership": ("team_member", "length(e.user_id) || ':' || e.user_id || ':' || e.team_id"),
    }
)


def period_spend(table: LiteralString, *, also: LiteralString = "") -> LiteralString:
    """A SELECT of what each row of the table spent this period, on the row and on its applied budget together.

    Append the WHERE clause, and name other columns of the row to return in `also`. The spend sits on the row while applied budgets are off and moves to the applied
    budget once they are on, so reading the row alone only works in one mode."""
    entity_type, entity_id = _PERIOD_SPEND_ENTITIES[table]
    return (
        'SELECT e.spend + COALESCE((SELECT SUM(a.spend) FROM "LiteLLM_AppliedBudget" AS a '
        "WHERE a.entity_type = '" + entity_type + "' AND a.entity_id = " + entity_id + " "
        "AND a.budget_id NOT LIKE 'applied-window:%%'), 0) AS spend" + (", " + also if also else "") + " "
        'FROM "' + table + '" AS e'
    )


def write_rows(query: LiteralString, parameters: tuple[str, ...], *, database_url: str | None = None) -> None:
    with psycopg.connect(database_url or os.environ["DATABASE_URL"]) as connection:
        connection.execute(query, parameters)


@contextmanager
def scratch_database(prefix: str = "integration") -> Generator[str]:
    name: Final = f"{prefix}_{uuid.uuid4().hex}"
    with psycopg.connect(os.environ["DATABASE_URL"], autocommit=True) as admin:
        admin.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(name)))
        try:
            yield urlunsplit(urlsplit(os.environ["DATABASE_URL"])._replace(path=f"/{name}"))
        finally:
            admin.execute(sql.SQL("DROP DATABASE {} WITH (FORCE)").format(sql.Identifier(name)))
