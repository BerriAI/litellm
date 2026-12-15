from pathlib import Path
from typing import Final
from urllib.parse import urlsplit, urlunsplit

import psycopg
import pytest
from integration._support.client import Gateway, eventually
from integration._support.database import scratch_database
from integration._support.process import DB_PUSH, owned_proxy_process

pytestmark: Final = pytest.mark.timeout(300)

SCHEMA: Final = "litellm"
SCRATCH_ONLY: Final = ("DATABASE_URL_READ_REPLICA",)
VIEWS_FOUND: Final = "All necessary views exist!"
VIEWS_MISSING: Final = "Not all views exist in db"
VIEW_CHECK_SECONDS: Final = 60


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


def _record_spend(database_url: str) -> None:
    with psycopg.connect(database_url, autocommit=True) as connection:
        connection.execute(
            'INSERT INTO litellm."LiteLLM_SpendLogs" (request_id, call_type, "startTime", "endTime", spend)'
            " SELECT 'request-' || n, 'acompletion', now(), now(), 0.01 FROM generate_series(1, 50) AS n"
        )
        connection.execute('ANALYZE litellm."LiteLLM_SpendLogs"')


def test_restart_finds_the_spend_views_in_the_schema_named_by_the_database_url(
    gateway: Gateway, tmp_path: Path
) -> None:
    with scratch_database() as database_url:
        with psycopg.connect(database_url, autocommit=True) as connection:
            connection.execute("CREATE SCHEMA litellm")
        parts: Final = urlsplit(database_url)
        environment: Final = {
            "DATABASE_URL": urlunsplit(parts._replace(query="&".join(filter(None, (parts.query, f"schema={SCHEMA}"))))),
            "LITELLM_LOG": "INFO",
        }
        (tmp_path / "first").mkdir()
        with owned_proxy_process(
            gateway,
            tmp_path / "first",
            environment,
            config=_config(tmp_path),
            remove_environment=SCRATCH_ONLY,
            database_setup=DB_PUSH,
        ):
            created: Final = eventually(lambda: _spend_views(database_url), lambda views: len(views) == 8, seconds=60)
        assert [schema for schema, _ in created] == [SCHEMA] * 8, created
        _record_spend(database_url)

        (tmp_path / "restart").mkdir()
        with owned_proxy_process(
            gateway,
            tmp_path / "restart",
            environment,
            config=_config(tmp_path),
            remove_environment=SCRATCH_ONLY,
            database_setup=DB_PUSH,
        ) as restarted:
            log: Final = eventually(
                lambda: restarted.log.read_text(errors="replace"),
                lambda text: VIEWS_FOUND in text or VIEWS_MISSING in text,
                seconds=VIEW_CHECK_SECONDS,
            )
        assert VIEWS_MISSING not in log, log[-4000:]
        assert VIEWS_FOUND in log, log[-4000:]
