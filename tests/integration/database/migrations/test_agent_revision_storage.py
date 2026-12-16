from __future__ import annotations

import os
import shutil
import subprocess
import threading
from pathlib import Path
from typing import Final

import psycopg
import pytest
from psycopg import sql
from psycopg.errors import CheckViolation, RaiseException, UniqueViolation

_EXTRAS: Final = Path(__file__).resolve().parents[4] / "litellm/proxy-extras/litellm_proxy_extras"
_MIGRATION: Final = "20261216000000_agent_revisions_and_team_generation"
_BASELINE_DECIDER: Final = "system:legacy-capture"
_DEPLOYED: Final[dict[str, str | int | None]] = {"status": "deployed", "version": 2, "decided_by": "author"}
_PROPOSAL: Final[dict[str, str | int | None]] = {"team_id": "team", "team_generation": 1}
_VALID: Final[tuple[dict[str, str | int | None], ...]] = (
    dict(
        _DEPLOYED, kind="baseline", made_from=None, version=0, created_by="orig-creator", decided_by=_BASELINE_DECIDER
    ),
    dict(
        _DEPLOYED,
        kind="baseline",
        made_from=None,
        version=0,
        created_by=_BASELINE_DECIDER,
        decided_by=_BASELINE_DECIDER,
    ),
    dict(_DEPLOYED, kind="admin_create", made_from=None, version=1),
    dict(_DEPLOYED, kind="admin_edit"),
    dict(_DEPLOYED, kind="delete", config=None),
    dict(_DEPLOYED, kind="rollback", made_from=2, version=3, restored_from=0),
    dict(_PROPOSAL, kind="proposal_create", made_from=None, status="proposed"),
    dict(_PROPOSAL, kind="proposal_create", made_from=None, status="deployed", version=1, decided_by="reviewer"),
    dict(_PROPOSAL, kind="proposal_create", made_from=None, status="withdrawn", decided_by="author"),
    dict(_PROPOSAL, kind="proposal_create", made_from=None, status="rejected", decided_by="reviewer", note="revise"),
    dict(_PROPOSAL, kind="proposal_edit", status="proposed"),
    dict(_PROPOSAL, kind="proposal_edit", status="deployed", version=2, decided_by="reviewer", note=""),
    dict(_PROPOSAL, kind="proposal_edit", status="withdrawn", decided_by="author"),
    dict(_PROPOSAL, kind="proposal_edit", status="rejected", decided_by="reviewer", note="revise"),
)
_INVALID: Final[tuple[tuple[str, dict[str, str | int | None]], ...]] = (
    ("revision_fields", dict(_DEPLOYED, resource_type="other")),
    ("revision_fields", dict(_DEPLOYED, id="")),
    ("revision_fields", dict(_DEPLOYED, resource_id=" ")),
    ("revision_fields", dict(_DEPLOYED, resource_id="\u00a0")),
    ("revision_fields", dict(_DEPLOYED, created_by="", decided_by="")),
    ("revision_fields", dict(_PROPOSAL, kind="proposal_edit", status="deployed", version=2, decided_by=" ")),
    ("revision_fields", dict(_PROPOSAL, kind="proposal_edit", status="proposed", team_id=" ")),
    ("revision_fields", dict(_PROPOSAL, kind="proposal_edit", status="proposed", team_generation=0)),
    ("revision_fields", dict(_PROPOSAL, kind="proposal_edit", status="proposed", team_generation=-1)),
    ("revision_fields", dict(_DEPLOYED, decided_at="2000-01-01 00:00:00+00")),
    ("revision_fields", dict(_DEPLOYED, config=None)),
    ("revision_fields", dict(_DEPLOYED, config="\t")),
    ("revision_fields", dict(_DEPLOYED, kind="delete")),
    ("revision_version", dict(_DEPLOYED, version=None)),
    ("revision_version", dict(_PROPOSAL, kind="proposal_edit", status="proposed", version=2)),
    ("revision_version", dict(_DEPLOYED, made_from=-1, version=0)),
    ("revision_version", dict(_DEPLOYED, made_from=1, version=-1)),
    ("revision_version", dict(_DEPLOYED, kind="baseline", made_from=None, version=1, decided_by=_BASELINE_DECIDER)),
    ("revision_version", dict(_DEPLOYED, kind="baseline", made_from=0, version=0, decided_by=_BASELINE_DECIDER)),
    ("revision_version", dict(_DEPLOYED, kind="admin_create", made_from=1, version=1)),
    ("revision_version", dict(_PROPOSAL, kind="proposal_create", status="proposed")),
    ("revision_version", dict(_PROPOSAL, kind="proposal_edit", status="proposed", made_from=None)),
    ("revision_version", dict(_DEPLOYED, made_from=2_147_483_647, version=2_147_483_647)),
    ("revision_restore", dict(_DEPLOYED, kind="rollback")),
    ("revision_restore", dict(_DEPLOYED, kind="rollback", restored_from=-1)),
    ("revision_restore", dict(_DEPLOYED, kind="rollback", restored_from=1)),
    ("revision_restore", dict(_DEPLOYED, restored_from=0)),
    ("revision_decision", dict(_PROPOSAL, kind="proposal_edit", status="unknown", decided_by="reviewer")),
    ("revision_decision", dict(_PROPOSAL, kind="proposal_edit", status="proposed", decided_by="reviewer")),
    (
        "revision_decision",
        dict(_PROPOSAL, kind="proposal_edit", status="proposed", decided_at="2000-01-02 00:00:00+00"),
    ),
    ("revision_decision", dict(_DEPLOYED, decided_at=None)),
    ("revision_decision", dict(_DEPLOYED, decided_by=None)),
    ("revision_decision", dict(_PROPOSAL, kind="proposal_edit", status="rejected", decided_by="reviewer")),
    ("revision_decision", dict(_PROPOSAL, kind="proposal_edit", status="rejected", decided_by="reviewer", note="\n")),
    (
        "revision_decision",
        dict(_PROPOSAL, kind="proposal_edit", status="rejected", decided_by="reviewer", note="\u00a0\u3000"),
    ),
    ("revision_decision", dict(_PROPOSAL, kind="proposal_edit", status="withdrawn", decided_by="author", note="no")),
    ("revision_actor", dict(_DEPLOYED, kind="unknown")),
    ("revision_actor", dict(_DEPLOYED, kind="baseline", made_from=None, version=0, decided_by="author")),
    (
        "revision_actor",
        dict(_DEPLOYED, kind="baseline", made_from=None, version=0, decided_by=_BASELINE_DECIDER, team_id="team"),
    ),
    (
        "revision_actor",
        dict(_DEPLOYED, kind="baseline", made_from=None, version=0, decided_by=_BASELINE_DECIDER, note="captured"),
    ),
    ("revision_actor", dict(_PROPOSAL, kind="proposal_edit", status="proposed", team_id=None)),
    ("revision_actor", dict(_PROPOSAL, kind="proposal_edit", status="proposed", team_generation=None)),
    ("revision_actor", dict(_PROPOSAL, kind="proposal_edit", status="deployed", version=2, decided_by="author")),
    (
        "revision_actor",
        dict(_PROPOSAL, kind="proposal_edit", status="rejected", decided_by="author", note="self-reject"),
    ),
    (
        "revision_version",
        dict(_PROPOSAL, kind="proposal_create", made_from=None, status="deployed", version=2, decided_by="reviewer"),
    ),
    (
        "revision_version",
        dict(_PROPOSAL, kind="proposal_edit", made_from=1, status="deployed", version=3, decided_by="reviewer"),
    ),
    ("revision_actor", dict(_PROPOSAL, kind="proposal_edit", status="withdrawn", decided_by="reviewer")),
    ("revision_actor", dict(_DEPLOYED, team_id="team")),
    ("revision_actor", dict(_DEPLOYED, team_generation=1)),
    ("revision_actor", dict(_DEPLOYED, decided_by="reviewer")),
    ("revision_actor", dict(_DEPLOYED, note="admin decision")),
)


def _deploy(schema: Path) -> None:
    subprocess.run(["prisma", "migrate", "deploy", "--schema", str(schema)], check=True, timeout=120)


def _insert_revision(
    connection: psycopg.Connection[tuple[object, ...]],
    revision_id: str,
    agent_id: str,
    **changes: str | int | None,
) -> None:
    fields: Final[dict[str, str | int | None]] = {
        "id": revision_id,
        "resource_id": agent_id,
        "kind": "admin_edit",
        "made_from": 1,
        "created_by": "author",
        "created_at": "2000-01-02 00:00:00+00",
        "decided_at": "2000-01-02 00:00:00+00" if changes.get("decided_by") is not None else None,
        "config": "encrypted-envelope",
        **changes,
    }
    connection.execute(
        sql.SQL('INSERT INTO "LiteLLM_AgentRevision" ({}) VALUES ({})').format(
            sql.SQL(", ").join(map(sql.Identifier, fields)),
            sql.SQL(", ").join(sql.Placeholder() for _ in fields),
        ),
        tuple(fields.values()),
    )


def _insert_agent(connection: psycopg.Connection[tuple[object, ...]], agent_id: str) -> None:
    connection.execute(
        'INSERT INTO "LiteLLM_AgentsTable" (agent_id, agent_name, agent_card_params, created_by, updated_by) '
        "VALUES (%s, %s, %s, 'author', 'author')",
        (agent_id, agent_id, '{"test":{"nested":[0,false]}}'),
    )


def _insert_team(connection: psycopg.Connection[tuple[object, ...]], team_id: str, alias: str) -> None:
    connection.execute(
        'INSERT INTO "LiteLLM_TeamTable" (team_id, team_alias) VALUES (%s, %s)',
        (team_id, alias),
    )


def _team_generation(connection: psycopg.Connection[tuple[object, ...]], team_id: str) -> int:
    row: Final = connection.execute(
        'SELECT team_generation FROM "LiteLLM_TeamTable" WHERE team_id = %s',
        (team_id,),
    ).fetchone()
    assert row is not None and isinstance(row[0], int)
    return row[0]


def test_agent_revision_migration_enforces_checks_uniqueness_and_team_generation(tmp_path: Path) -> None:
    schema: Final = tmp_path / "schema.prisma"
    migrations: Final = tmp_path / "migrations"
    shutil.copyfile(_EXTRAS / schema.name, schema)
    shutil.copytree(_EXTRAS / migrations.name, migrations, ignore=shutil.ignore_patterns(_MIGRATION))
    _deploy(schema)

    with psycopg.connect(os.environ["DATABASE_URL"], autocommit=True) as connection:
        _insert_agent(connection, "legacy")
        _insert_team(connection, "team-1", "before")

        shutil.copytree(_EXTRAS / migrations.name / _MIGRATION, migrations / _MIGRATION)
        _deploy(schema)

        _insert_agent(connection, "new")
        assert connection.execute(
            'SELECT agent_id, version, agent_card_params FROM "LiteLLM_AgentsTable" ORDER BY agent_id'
        ).fetchall() == [
            ("legacy", 0, {"test": {"nested": [0, False]}}),
            ("new", 0, {"test": {"nested": [0, False]}}),
        ]
        with pytest.raises(CheckViolation) as negative_agent_version:
            connection.execute('UPDATE "LiteLLM_AgentsTable" SET version = -1 WHERE agent_id = %s', ("legacy",))
        assert negative_agent_version.value.diag.constraint_name == "agent_version_nonnegative"

        original_gen: Final = _team_generation(connection, "team-1")
        assert original_gen >= 1
        _insert_team(connection, "team-2", "fresh")
        assert _team_generation(connection, "team-2") > original_gen

        connection.execute('UPDATE "LiteLLM_TeamTable" SET team_alias = %s WHERE team_id = %s', ("after", "team-1"))
        assert _team_generation(connection, "team-1") == original_gen
        connection.execute(
            'UPDATE "LiteLLM_TeamTable" SET team_generation = %s WHERE team_id = %s',
            (original_gen, "team-1"),
        )
        with pytest.raises(RaiseException, match="team_generation is immutable"):
            connection.execute(
                'UPDATE "LiteLLM_TeamTable" SET team_generation = %s WHERE team_id = %s',
                (original_gen + 1, "team-1"),
            )

        connection.execute('DELETE FROM "LiteLLM_TeamTable" WHERE team_id = %s', ("team-1",))
        _insert_team(connection, "team-1", "recreated")
        recreated_gen: Final = _team_generation(connection, "team-1")
        assert recreated_gen > original_gen

        for index, fields in enumerate(_VALID):
            _insert_revision(connection, f"valid-{index}", f"resource-{index}", **fields)
        for index, (guard, fields) in enumerate(_INVALID):
            with pytest.raises(CheckViolation) as violation:
                _insert_revision(connection, f"invalid-{index}", f"malformed-{index}", **fields)
            assert violation.value.diag.constraint_name == guard

        validated_row: Final = connection.execute(
            "SELECT convalidated FROM pg_constraint "
            "WHERE conname = 'agent_version_nonnegative' AND conrelid = '\"LiteLLM_AgentsTable\"'::regclass"
        ).fetchone()
        assert validated_row == (True,)

        migration_sql: Final = (_EXTRAS / migrations.name / _MIGRATION / "migration.sql").read_bytes()
        for _ in range(3):
            with psycopg.connect(os.environ["DATABASE_URL"], autocommit=False) as rerun_conn:
                rerun_conn.execute(migration_sql)
                rerun_conn.commit()
        sequences: Final = connection.execute(
            "SELECT sequencename FROM pg_sequences WHERE sequencename LIKE '%team_generation%' ORDER BY sequencename"
        ).fetchall()
        assert sequences == [("LiteLLM_TeamTable_team_generation_seq",)]
        serial_seq: Final = connection.execute(
            "SELECT pg_get_serial_sequence('\"LiteLLM_TeamTable\"', 'team_generation')"
        ).fetchone()
        assert serial_seq == ('public."LiteLLM_TeamTable_team_generation_seq"',)

        _insert_revision(connection, "proposal-1", "legacy", **_PROPOSAL, kind="proposal_edit", status="proposed")
        _insert_revision(connection, "proposal-2", "legacy", **_PROPOSAL, kind="proposal_edit", status="proposed")
        _insert_revision(connection, "deployed-1", "legacy", **_DEPLOYED)
        with pytest.raises(UniqueViolation) as duplicate_version:
            _insert_revision(connection, "deployed-2", "legacy", **_DEPLOYED)
        assert (
            duplicate_version.value.diag.constraint_name
            == "LiteLLM_AgentRevision_resource_type_resource_id_version_key"
        )
        assert connection.execute(
            'SELECT id, version FROM "LiteLLM_AgentRevision" WHERE resource_id = %s ORDER BY id',
            ("legacy",),
        ).fetchall() == [("deployed-1", 2), ("proposal-1", None), ("proposal-2", None)]

        barrier: Final = threading.Barrier(2)
        generations: Final[list[int]] = []
        errors: Final[list[BaseException]] = []

        def _delete_and_recreate(alias: str) -> None:
            try:
                with psycopg.connect(os.environ["DATABASE_URL"], autocommit=False) as worker_conn:
                    barrier.wait(timeout=10)
                    worker_conn.execute("SELECT pg_advisory_xact_lock(hashtext('team-race'))")
                    worker_conn.execute('DELETE FROM "LiteLLM_TeamTable" WHERE team_id = %s', ("team-race",))
                    row = worker_conn.execute(
                        'INSERT INTO "LiteLLM_TeamTable" (team_id, team_alias) VALUES (%s, %s) '
                        "RETURNING team_generation",
                        ("team-race", alias),
                    ).fetchone()
                    worker_conn.commit()
                    assert row is not None and isinstance(row[0], int)
                    generations.append(row[0])
            except BaseException as exc:
                errors.append(exc)

        _insert_team(connection, "team-race", "initial")
        initial_race_gen: Final = _team_generation(connection, "team-race")
        threads: Final = (
            threading.Thread(target=_delete_and_recreate, args=("race-a",)),
            threading.Thread(target=_delete_and_recreate, args=("race-b",)),
        )
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=15)
        assert errors == [], f"concurrent delete/recreate raised: {errors}"
        assert len(generations) == 2
        assert len(set(generations)) == 2
        assert min(generations) > initial_race_gen
        assert _team_generation(connection, "team-race") == max(generations)
