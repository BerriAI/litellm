import os
import shutil
import subprocess
import sys
import uuid
from collections.abc import Iterator, Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import Final, TypeAlias

import psycopg
import pytest
from integration._support.database import scratch_database, write_rows
from psycopg.rows import dict_row

Rows: TypeAlias = tuple[Mapping[str, object], ...]
DECIDED_AT: Final = datetime(2026, 12, 11, tzinfo=timezone.utc)
PRISMA_DIR: Final = Path(__file__).resolve().parents[3] / "litellm" / "proxy-extras" / "litellm_proxy_extras"
MIGRATION: Final = "20261211000000_add_resource_versions"
AGENT_IDS: Final = ("agent-a", "agent-b", "agent-c")
INSERT_AGENT: Final = (
    'INSERT INTO "LiteLLM_AgentsTable" (agent_id, agent_name, agent_card_params, created_by, updated_by, spend) '
    "VALUES (%s, %s, '{\"url\": \"https://upstream.example\"}', 'admin', 'admin', 1.5)"
)
INSERT_VERSION: Final = (
    'INSERT INTO "LiteLLM_ResourceVersion" (id, resource_type, resource_id, config, made_from, version, status, '
    "created_by, decided_by, decided_at) VALUES (%s, %s, %s, %s, 0, %s, %s, 'alice', %s, %s)"
)


def _migrate(database_url: str, directory: Path, migrations: tuple[str, ...]) -> None:
    (directory / "migrations").mkdir(parents=True)
    shutil.copy(PRISMA_DIR / "schema.prisma", directory / "schema.prisma")
    shutil.copy(PRISMA_DIR / "migrations" / "migration_lock.toml", directory / "migrations" / "migration_lock.toml")
    for name in migrations:
        shutil.copytree(PRISMA_DIR / "migrations" / name, directory / "migrations" / name)
    subprocess.run(
        [sys.executable, "-I", "-m", "prisma", "migrate", "deploy", "--schema", str(directory / "schema.prisma")],
        check=True,
        capture_output=True,
        text=True,
        timeout=600,
        env={**os.environ, "DATABASE_URL": database_url},
    )


def _agents(database_url: str) -> Rows:
    with psycopg.connect(database_url, row_factory=dict_row) as connection:
        return tuple(connection.execute('SELECT * FROM "LiteLLM_AgentsTable" ORDER BY agent_id').fetchall())


@pytest.fixture(scope="module")
def upgraded(tmp_path_factory: pytest.TempPathFactory) -> Iterator[tuple[str, Rows]]:
    shipped: Final = tuple(sorted(path.name for path in (PRISMA_DIR / "migrations").iterdir() if path.is_dir()))
    with scratch_database("resource_versions") as database_url:
        _migrate(database_url, tmp_path_factory.mktemp("before"), tuple(name for name in shipped if name < MIGRATION))
        for agent_id in AGENT_IDS:
            write_rows(INSERT_AGENT, (agent_id, agent_id), database_url=database_url)
        before: Final = _agents(database_url)
        _migrate(database_url, tmp_path_factory.mktemp("after"), shipped)
        yield database_url, before


def test_upgrade_gives_every_agent_version_zero_and_changes_nothing_else(
    upgraded: tuple[str, Rows],
) -> None:
    database_url, before = upgraded
    after: Final = _agents(database_url)
    assert [row["version"] for row in after] == [0, 0, 0]
    assert tuple({column: value for column, value in row.items() if column != "version"} for row in after) == before


def _insert_version(
    database_url: str,
    row_id: str,
    version: int | None,
    status: str,
    decided_by: str | None,
    decided: bool,
    *,
    resource: tuple[str, str] = ("agent", "agent-a"),
    config: str | None = "{}",
) -> None:
    decided_at: Final = DECIDED_AT if decided else None
    write_rows(
        INSERT_VERSION, (row_id, *resource, config, version, status, decided_by, decided_at), database_url=database_url
    )


@pytest.mark.parametrize(
    ("version", "status", "decided_by", "decided"),
    [
        (None, "deployed", "bob", True),
        (1, "proposed", None, False),
        (None, "proposed", "bob", True),
        (None, "proposed", None, True),
        (None, "proposed", "bob", False),
        (None, "rejected", None, False),
        (None, "rejected", "bob", False),
        (None, "withdrawn", None, True),
    ],
    ids=(
        "deployed-without-version",
        "proposed-with-version",
        "proposed-decided",
        "proposed-dated",
        "proposed-decided-undated",
        "rejected-undecided",
        "rejected-undated",
        "withdrawn-without-decider",
    ),
)
def test_check_constraints_refuse_inconsistent_rows(
    upgraded: tuple[str, Rows],
    version: int | None,
    status: str,
    decided_by: str | None,
    decided: bool,
) -> None:
    database_url, _ = upgraded
    with pytest.raises(psycopg.errors.CheckViolation):
        _insert_version(database_url, f"bad-{uuid.uuid4().hex}", version, status, decided_by, decided)


def test_each_state_is_accepted_and_a_deployed_version_is_unique(
    upgraded: tuple[str, Rows],
) -> None:
    database_url, _ = upgraded
    for row_id, version, status, decided_by, decided in (
        ("proposed-1", None, "proposed", None, False),
        ("proposed-2", None, "proposed", None, False),
        ("withdrawn-1", None, "withdrawn", "alice", True),
        ("rejected-1", None, "rejected", "bob", True),
        ("deployed-1", 7, "deployed", "bob", True),
    ):
        _insert_version(database_url, row_id, version, status, decided_by, decided)
    _insert_version(database_url, "deleted-8", 8, "deployed", "bob", True, config=None)
    _insert_version(database_url, "other-agent-7", 7, "deployed", "bob", True, resource=("agent", "agent-b"))
    _insert_version(database_url, "other-type-7", 7, "deployed", "bob", True, resource=("mcp_server", "agent-a"))
    with pytest.raises(psycopg.errors.UniqueViolation):
        _insert_version(database_url, "deployed-again", 7, "deployed", "bob", True)
