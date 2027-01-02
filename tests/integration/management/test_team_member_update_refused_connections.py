"""`POST /team/member_update` while Postgres refuses every connection to the proxy's database."""

from __future__ import annotations

import os
import uuid
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path
from typing import Final
from urllib.parse import urlsplit

import httpx2 as httpx
import psycopg
import pytest
from psycopg import sql

from tests.integration._support.client import Gateway, eventually, object_value
from tests.integration._support.database import scratch_database
from tests.integration._support.process import owned_proxy_process

WORKERS: Final = 2
REQUESTS_DURING_REFUSAL: Final = 12


@contextmanager
def _refusing_connections(database_url: str) -> Generator[None]:
    name: Final = urlsplit(database_url).path.removeprefix("/")
    allow: Final = sql.SQL("ALTER DATABASE {} WITH ALLOW_CONNECTIONS {}")
    with psycopg.connect(os.environ["DATABASE_URL"], autocommit=True) as admin:
        admin.execute(allow.format(sql.Identifier(name), sql.Literal(False)))
        try:
            admin.execute("SELECT pg_terminate_backend(pid) FROM pg_stat_activity WHERE datname = %s", (name,))
            with pytest.raises(psycopg.OperationalError, match="is not currently accepting connections"):
                psycopg.connect(database_url)
            yield
        finally:
            admin.execute(allow.format(sql.Identifier(name), sql.Literal(True)))


def _update_member(gateway: Gateway, team_id: str, user_id: str) -> httpx.Response:
    return httpx.post(
        gateway.client.base_url.join("/team/member_update"),
        json={"team_id": team_id, "user_id": user_id, "role": "user"},
        headers={"Authorization": f"Bearer {gateway.key}"},
        timeout=30,
        trust_env=False,
    )


@pytest.mark.timeout(300)
def test_a_member_update_answers_503_while_the_database_refuses_connections_and_works_after(
    gateway: Gateway, tmp_path: Path
) -> None:
    user_id: Final = f"refused-{uuid.uuid4().hex}"
    with (
        scratch_database() as database_url,
        owned_proxy_process(
            gateway,
            tmp_path,
            {"DATABASE_URL": database_url},
            remove_environment=("DATABASE_URL_READ_REPLICA",),
            workers=WORKERS,
        ) as owned,
    ):
        proxy: Final = owned.gateway
        team: Final = proxy.post("/team/new", {"members_with_roles": [{"role": "user", "user_id": user_id}]})
        team_id: Final = str(team["team_id"])
        before: Final = _update_member(proxy, team_id, user_id)
        assert before.status_code == 200, before.text

        with _refusing_connections(database_url):
            refused: Final = tuple(_update_member(proxy, team_id, user_id) for _ in range(REQUESTS_DURING_REFUSAL))
        assert [
            (response.status_code, object_value(object_value(response.json())["error"])["type"]) for response in refused
        ] == [(503, "no_db_connection")] * REQUESTS_DURING_REFUSAL, [response.text for response in refused]

        eventually(
            lambda: _update_member(proxy, team_id, user_id),
            lambda response: response.status_code == 200,
            seconds=60,
        )
