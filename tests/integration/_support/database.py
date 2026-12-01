import os
import uuid
from collections.abc import Generator
from contextlib import contextmanager
from typing import Final, LiteralString
from urllib.parse import urlsplit, urlunsplit

import psycopg
from psycopg import sql
from psycopg.rows import dict_row
from pydantic import JsonValue, TypeAdapter

REQUEST_LOG_INDEXES: Final = (
    "LiteLLM_SpendLogs_api_key_startTime_idx",
    "LiteLLM_SpendLogs_litellm_call_id_idx",
    "LiteLLM_DailyUserSpend_api_key_date_idx",
    "LiteLLM_EndUserTable_restricted_idx",
    "LiteLLM_SpendLogs_session_id_idx",
    "LiteLLM_SpendLogs_startTime_request_id_idx",
    "LiteLLM_SpendLogToolIndex_tool_name_start_time_idx",
    "LiteLLM_SpendLogToolIndex_start_time_idx",
)
ROWS: Final = TypeAdapter(list[dict[str, JsonValue]])


def read_rows(
    query: str, parameters: tuple[str, ...], *, database_url: str | None = None
) -> list[dict[str, JsonValue]]:
    with psycopg.connect(database_url or os.environ["DATABASE_URL"], row_factory=dict_row) as connection:
        connection.execute("SET TRANSACTION READ ONLY")
        return ROWS.validate_python(connection.execute(query, parameters).fetchall())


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
