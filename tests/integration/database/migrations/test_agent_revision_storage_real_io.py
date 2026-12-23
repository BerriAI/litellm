from __future__ import annotations

import os
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Final, TypeAlias

import psycopg
import pytest
from litellm_proxy_extras.prisma_toolchain import prisma_migrate_deploy_timeout, run_prisma
from psycopg import sql
from psycopg.errors import CheckViolation, LockNotAvailable, UniqueViolation

_EXTRAS: Final = Path(__file__).resolve().parents[4] / "litellm/proxy-extras/litellm_proxy_extras"
_MIGRATION: Final = "20261219000000_agent_revisions"
_RECOVERY: Final = "20261221000000_agent_recovered_baseline"
_CAPTURE: Final = "system:legacy-capture"
_Row: TypeAlias = dict[str, str | int | None]
_Connection: TypeAlias = psycopg.Connection[tuple[object, ...]]
_SAVE: Final[_Row] = {"kind": "admin_edit", "made_from": 1, "status": "deployed", "version": 2, "decided_by": "author"}
_BASELINE: Final[_Row] = {**_SAVE, "kind": "baseline", "made_from": None, "version": 0, "decided_by": _CAPTURE}
_EDIT: Final[_Row] = {
    "kind": "proposal_edit",
    "made_from": 1,
    "status": "proposed",
    "team_id": "team",
    "team_created_at": "2000-01-01 00:00:00+00",
}
_NEW: Final[_Row] = {**_EDIT, "kind": "proposal_create", "made_from": None}
_DEPLOYED: Final[_Row] = {"status": "deployed", "decided_by": "reviewer"}
_REJECTED: Final[_Row] = {"status": "rejected", "decided_by": "reviewer", "note": "revise"}
_WITHDRAWN: Final[_Row] = {"status": "withdrawn", "decided_by": "author"}
_VALID: Final[tuple[_Row, ...]] = (
    _BASELINE,
    {**_BASELINE, "version": 1},
    {**_BASELINE, "created_by": _CAPTURE},
    {**_SAVE, "kind": "admin_create", "made_from": None, "version": 1},
    _SAVE,
    {**_SAVE, "made_from": 2_147_483_646, "version": 2_147_483_647},
    {**_SAVE, "kind": "delete", "config": None},
    {**_SAVE, "kind": "rollback", "made_from": 2, "version": 3, "restored_from": 0},
    _NEW,
    {**_NEW, **_DEPLOYED, "version": 1},
    {**_NEW, **_REJECTED},
    {**_NEW, **_WITHDRAWN},
    _EDIT,
    {**_EDIT, **_DEPLOYED, "version": 2, "note": ""},
    {**_EDIT, **_REJECTED},
    {**_EDIT, **_WITHDRAWN},
)
_INVALID: Final[tuple[tuple[str, _Row], ...]] = (
    ("revision_version", {**_SAVE, "version": None}),
    ("revision_version", {**_SAVE, "version": 3}),
    ("revision_version", {**_SAVE, "made_from": -1, "version": 0}),
    ("revision_version", {**_BASELINE, "version": 2}),
    ("revision_version", {**_BASELINE, "made_from": 0}),
    ("revision_version", {**_SAVE, "kind": "admin_create", "version": 1}),
    ("revision_version", {**_EDIT, "version": 2}),
    ("revision_version", {**_EDIT, "made_from": None}),
    ("revision_version", {**_EDIT, **_DEPLOYED, "version": 3}),
    ("revision_version", {**_NEW, "made_from": 1}),
    ("revision_version", {**_NEW, **_DEPLOYED, "version": 2}),
    ("revision_restore", {**_SAVE, "kind": "rollback"}),
    ("revision_restore", {**_SAVE, "kind": "rollback", "restored_from": -1}),
    ("revision_restore", {**_SAVE, "kind": "rollback", "restored_from": 1}),
    ("revision_restore", {**_SAVE, "restored_from": 0}),
    ("revision_decision", {**_EDIT, "status": "unknown", "decided_by": "reviewer"}),
    ("revision_decision", {**_EDIT, "decided_by": "reviewer"}),
    ("revision_decision", {**_EDIT, "decided_at": "2000-01-02 00:00:00+00"}),
    ("revision_decision", {**_SAVE, "decided_at": None}),
    ("revision_decision", {**_SAVE, "decided_by": None}),
    ("revision_decision", {**_EDIT, **_REJECTED, "note": None}),
    ("revision_kind", {**_SAVE, "resource_type": "other"}),
    ("revision_kind", {**_SAVE, "kind": "unknown"}),
    ("revision_kind", {**_SAVE, "config": None}),
    ("revision_kind", {**_SAVE, "kind": "delete"}),
    ("revision_kind", {**_SAVE, "decided_by": "reviewer"}),
    ("revision_kind", {**_SAVE, "note": "why"}),
    ("revision_kind", {**_SAVE, "team_id": "team"}),
    ("revision_kind", {**_SAVE, "team_created_at": "2000-01-01 00:00:00+00"}),
    ("revision_kind", {**_BASELINE, "decided_by": "author"}),
    ("revision_kind", {**_EDIT, "team_id": None}),
    ("revision_kind", {**_EDIT, "team_created_at": None}),
    ("revision_kind", {**_EDIT, **_DEPLOYED, "version": 2, "decided_by": "author"}),
    ("revision_kind", {**_EDIT, **_REJECTED, "decided_by": "author"}),
    ("revision_kind", {**_EDIT, **_WITHDRAWN, "decided_by": "reviewer"}),
)


def _deploy(schema: Path) -> None:
    run_prisma(
        ["prisma", "migrate", "deploy", "--schema", str(schema)],
        timeout=prisma_migrate_deploy_timeout(),
        env=os.environ,
    )


def _insert(connection: _Connection, revision_id: str, agent_id: str, changes: _Row) -> None:
    row: Final[_Row] = {
        "id": revision_id,
        "resource_id": agent_id,
        "created_by": "author",
        "decided_at": "2000-01-02 00:00:00+00" if changes.get("decided_by") is not None else None,
        "config": "sealed",
        **changes,
    }
    connection.execute(
        sql.SQL('INSERT INTO "LiteLLM_AgentRevision" ({}) VALUES ({})').format(
            sql.SQL(", ").join(map(sql.Identifier, row)), sql.SQL(", ").join(sql.Placeholder() for _ in row)
        ),
        tuple(row.values()),
    )


def _insert_agent(connection: _Connection, agent_id: str) -> None:
    connection.execute(
        'INSERT INTO "LiteLLM_AgentsTable" (agent_id, agent_name, agent_card_params, created_by, updated_by) '
        "VALUES (%s, %s, '{}', 'author', 'author')",
        (agent_id, agent_id),
    )


def test_history_storage_accepts_every_real_transition_and_refuses_the_rest(tmp_path: Path) -> None:
    schema, migrations = tmp_path / "schema.prisma", tmp_path / "migrations"
    shutil.copyfile(_EXTRAS / schema.name, schema)
    shutil.copytree(_EXTRAS / migrations.name, migrations, ignore=shutil.ignore_patterns(_MIGRATION, _RECOVERY))
    _deploy(schema)
    with psycopg.connect(os.environ["DATABASE_URL"], autocommit=True) as connection:
        _insert_agent(connection, "older-than-history")
        shutil.copytree(_EXTRAS / migrations.name / _MIGRATION, migrations / _MIGRATION)
        _deploy(schema)
        _insert(connection, "pre-recovery", "legacy", _BASELINE)
        shutil.copytree(_EXTRAS / migrations.name / _RECOVERY, migrations / _RECOVERY)
        _deploy(schema)
        assert connection.execute(
            """SELECT version FROM "LiteLLM_AgentRevision" WHERE id='pre-recovery'"""
        ).fetchall() == [(0,)]
        _insert_agent(connection, "newer")
        versions: Final = 'SELECT agent_id, version FROM "LiteLLM_AgentsTable" ORDER BY agent_id'
        assert connection.execute(versions).fetchall() == [("newer", 0), ("older-than-history", 0)]

        for index, row in enumerate(_VALID):
            _insert(connection, f"valid-{index}", f"agent-{index}", row)
        for index, (constraint, row) in enumerate(_INVALID):
            with pytest.raises(CheckViolation) as violation:
                _insert(connection, f"invalid-{index}", f"invalid-{index}", row)
            assert violation.value.diag.constraint_name == constraint, row

        _insert(connection, "first-proposal", "agent", _EDIT)
        _insert(connection, "second-proposal", "agent", _EDIT)
        _insert(connection, "version-2", "agent", _SAVE)
        with pytest.raises(UniqueViolation):
            _insert(connection, "another-version-2", "agent", _SAVE)

        connection.execute((_EXTRAS / migrations.name / _MIGRATION / "migration.sql").read_bytes())
        connection.execute((_EXTRAS / migrations.name / _RECOVERY / "migration.sql").read_bytes())
        kept: Final = "SELECT id FROM \"LiteLLM_AgentRevision\" WHERE resource_id = 'agent' ORDER BY id"
        assert connection.execute(kept).fetchall() == [("first-proposal",), ("second-proposal",), ("version-2",)]


def _apply_history_migration() -> None:
    with psycopg.connect(os.environ["DATABASE_URL"]) as connection:
        connection.execute((_EXTRAS / "migrations" / _MIGRATION / "migration.sql").read_bytes())


def test_agent_reads_keep_answering_while_the_history_migration_waits_for_a_slow_query(tmp_path: Path) -> None:
    schema, migrations = tmp_path / "schema.prisma", tmp_path / "migrations"
    shutil.copyfile(_EXTRAS / schema.name, schema)
    shutil.copytree(_EXTRAS / migrations.name, migrations, ignore=shutil.ignore_patterns(_MIGRATION, _RECOVERY))
    _deploy(schema)
    agents: Final = 'SELECT count(*) FROM "LiteLLM_AgentsTable"'
    with (
        psycopg.connect(os.environ["DATABASE_URL"]) as slow_query,
        psycopg.connect(os.environ["DATABASE_URL"], autocommit=True) as reader,
        ThreadPoolExecutor(max_workers=1) as upgrade,
    ):
        slow_query.execute(agents)
        reader.execute("SET statement_timeout = '3s'")
        migration: Final = upgrade.submit(_apply_history_migration)
        reads = 0
        while not migration.done():
            assert reader.execute(agents).fetchall() == [(0,)]
            reads += 1
        assert reads > 0
        with pytest.raises(LockNotAvailable, match="canceling statement due to lock timeout"):
            migration.result()
        slow_query.rollback()
        _apply_history_migration()
        assert reader.execute('SELECT version FROM "LiteLLM_AgentsTable"').fetchall() == []
