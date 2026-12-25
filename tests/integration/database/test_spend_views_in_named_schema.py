from pathlib import Path
from typing import Final, LiteralString
from urllib.parse import urlsplit, urlunsplit

import psycopg
import pytest
from psycopg import sql
from integration._support.client import Gateway, eventually
from integration._support.database import scratch_database
from integration._support.process import DB_PUSH, owned_proxy_process

pytestmark: Final = pytest.mark.timeout(300)

SCHEMA: Final = "litellm"
DEFAULT_SCHEMA: Final = "public"
SCRATCH_ONLY: Final = ("DATABASE_URL_READ_REPLICA",)
VIEWS_FOUND: Final = "All necessary views exist!"
VIEWS_MISSING: Final = "Not all views exist in db"
VIEW_CHECK_SECONDS: Final = 60
SHADOW_ONE_VIEW_IN_USER_SCHEMA: Final = """
DO $$ BEGIN
    EXECUTE format('CREATE SCHEMA %I', current_user);
    EXECUTE format('CREATE VIEW %I."DailyTagSpend" AS SELECT 1 AS shadow', current_user);
END $$
"""


def _config(directory: Path) -> Path:
    config: Final = directory / "no_models.yaml"
    config.write_text("model_list: []\n")
    return config


def _spend_views(database_url: str) -> list[tuple[str, str]]:
    with psycopg.connect(database_url) as connection:
        return connection.execute(
            "SELECT schemaname, viewname FROM pg_views WHERE schemaname NOT IN ('pg_catalog', 'information_schema')"
            " ORDER BY viewname"
        ).fetchall()


def _record_spend(database_url: str, schema: str) -> None:
    table: Final = sql.Identifier(schema, "LiteLLM_SpendLogs")
    with psycopg.connect(database_url, autocommit=True) as connection:
        connection.execute(
            sql.SQL(
                'INSERT INTO {} (request_id, call_type, "startTime", "endTime", spend)'
                " SELECT 'request-' || n, 'acompletion', now(), now(), 0.01 FROM generate_series(1, 50) AS n"
            ).format(table)
        )
        connection.execute(sql.SQL("ANALYZE {}").format(table))


def _restart_log(
    gateway: Gateway,
    tmp_path: Path,
    database_url: str,
    proxy_database_url: str,
    schema: str,
    before_restart: LiteralString | None = None,
) -> str:
    environment: Final = {"DATABASE_URL": proxy_database_url, "LITELLM_LOG": "INFO"}
    (tmp_path / "first").mkdir()
    with owned_proxy_process(
        gateway,
        tmp_path / "first",
        environment,
        config=_config(tmp_path),
        remove_environment=SCRATCH_ONLY,
        database_setup=DB_PUSH,
    ):
        created: Final = eventually(
            lambda: _spend_views(database_url),
            lambda views: len(views) == 8,
            seconds=60,
        )
    assert [found for found, _ in created] == [schema] * 8, created
    _record_spend(database_url, schema)
    if before_restart is not None:
        with psycopg.connect(database_url, autocommit=True) as connection:
            connection.execute(before_restart)

    (tmp_path / "restart").mkdir()
    with owned_proxy_process(
        gateway,
        tmp_path / "restart",
        environment,
        config=_config(tmp_path),
        remove_environment=SCRATCH_ONLY,
        database_setup=DB_PUSH,
    ) as restarted:
        return eventually(
            lambda: restarted.log.read_text(errors="replace"),
            lambda text: VIEWS_FOUND in text or VIEWS_MISSING in text,
            seconds=VIEW_CHECK_SECONDS,
        )


def test_restart_finds_the_spend_views_in_the_schema_named_by_the_database_url(
    gateway: Gateway, tmp_path: Path
) -> None:
    with scratch_database() as database_url:
        with psycopg.connect(database_url, autocommit=True) as connection:
            connection.execute("CREATE SCHEMA litellm")
        parts: Final = urlsplit(database_url)
        pinned: Final = urlunsplit(parts._replace(query="&".join(filter(None, (parts.query, f"schema={SCHEMA}")))))
        log: Final = _restart_log(gateway, tmp_path, database_url, pinned, SCHEMA)
    assert VIEWS_MISSING not in log, log[-4000:]
    assert VIEWS_FOUND in log, log[-4000:]


def test_restart_finds_the_spend_views_behind_a_schema_named_after_the_database_user(
    gateway: Gateway, tmp_path: Path
) -> None:
    with scratch_database() as database_url:
        log: Final = _restart_log(
            gateway,
            tmp_path,
            database_url,
            database_url,
            DEFAULT_SCHEMA,
            before_restart=SHADOW_ONE_VIEW_IN_USER_SCHEMA,
        )
    assert VIEWS_MISSING not in log, log[-4000:]
    assert VIEWS_FOUND in log, log[-4000:]
