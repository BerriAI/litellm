import os
import shutil
import subprocess
from pathlib import Path
from typing import Final

import psycopg
import pytest
from psycopg import sql
from psycopg.errors import CheckViolation, UniqueViolation

_EXTRAS: Final = Path(__file__).resolve().parents[4] / "litellm/proxy-extras/litellm_proxy_extras"
_MIGRATION: Final = "20261215130000_agent_revisions"
_DEPLOYED: Final = {"status": "deployed", "version": 2, "decided_by": "author"}
_PROPOSAL: Final = {"team_id": "team", "team_generation": "original-team"}
_VALID: Final = (
    dict(_DEPLOYED, kind="baseline", made_from=None, version=0),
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
_INVALID: Final = (
    ("revision_fields", dict(_DEPLOYED, resource_type="other")),
    ("revision_fields", dict(_DEPLOYED, id="")),
    ("revision_fields", dict(_DEPLOYED, resource_id=" ")),
    ("revision_fields", dict(_DEPLOYED, created_by="", decided_by="")),
    ("revision_fields", dict(_PROPOSAL, kind="proposal_edit", status="deployed", version=2, decided_by=" ")),
    ("revision_fields", dict(_PROPOSAL, kind="proposal_edit", status="proposed", team_id=" ")),
    ("revision_fields", dict(_PROPOSAL, kind="proposal_edit", status="proposed", team_generation="\t")),
    ("revision_fields", dict(_DEPLOYED, decided_at="2000-01-01 00:00:00+00")),
    ("revision_fields", dict(_DEPLOYED, config=None)),
    ("revision_fields", dict(_DEPLOYED, config="\t")),
    ("revision_fields", dict(_DEPLOYED, kind="delete")),
    ("revision_version", dict(_DEPLOYED, version=None)),
    ("revision_version", dict(_PROPOSAL, kind="proposal_edit", status="proposed", version=2)),
    ("revision_version", dict(_DEPLOYED, made_from=-1, version=0)),
    ("revision_version", dict(_DEPLOYED, made_from=1, version=-1)),
    ("revision_version", dict(_DEPLOYED, kind="baseline", made_from=None, version=1)),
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
    ("revision_decision", dict(_DEPLOYED, decided_at=None)),
    ("revision_decision", dict(_PROPOSAL, kind="proposal_edit", status="rejected", decided_by="reviewer")),
    ("revision_decision", dict(_PROPOSAL, kind="proposal_edit", status="rejected", decided_by="reviewer", note="\n")),
    ("revision_decision", dict(_PROPOSAL, kind="proposal_edit", status="withdrawn", decided_by="author", note="no")),
    ("revision_actor", dict(_DEPLOYED, kind="unknown")),
    ("revision_actor", dict(_PROPOSAL, kind="proposal_edit", status="proposed", team_id=None)),
    ("revision_actor", dict(_PROPOSAL, kind="proposal_edit", status="proposed", team_generation=None)),
    ("revision_actor", dict(_PROPOSAL, kind="proposal_edit", status="deployed", version=2, decided_by="author")),
    ("revision_actor", dict(_PROPOSAL, kind="proposal_edit", status="withdrawn", decided_by="reviewer")),
    ("revision_actor", dict(_DEPLOYED, team_id="team")),
    ("revision_actor", dict(_DEPLOYED, team_generation="deleted-team")),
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
    fields: Final = {
        "id": revision_id,
        "resource_id": agent_id,
        "kind": "admin_edit",
        "made_from": 1,
        "created_by": "author",
        "created_at": "2000-01-02 00:00:00+00",
        "decided_at": "2000-01-02 00:00:00+00" if changes.get("decided_by") else None,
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


def test_agent_revision_migration_preserves_agents_and_enforces_row_states(tmp_path: Path) -> None:
    schema: Final = tmp_path / "schema.prisma"
    migrations: Final = tmp_path / "migrations"
    shutil.copyfile(_EXTRAS / schema.name, schema)
    shutil.copytree(_EXTRAS / migrations.name, migrations, ignore=shutil.ignore_patterns(_MIGRATION))
    _deploy(schema)
    with psycopg.connect(os.environ["DATABASE_URL"], autocommit=True) as connection:
        _insert_agent(connection, "legacy")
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

        for index, fields in enumerate(_VALID):
            _insert_revision(connection, f"valid-{index}", f"resource-{index}", **fields)
        for index, (guard, fields) in enumerate(_INVALID):
            with pytest.raises(CheckViolation, match=guard):
                _insert_revision(connection, f"invalid-{index}", f"malformed-{index}", **fields)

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
            'SELECT id, version FROM "LiteLLM_AgentRevision" WHERE resource_id = %s ORDER BY id', ("legacy",)
        ).fetchall() == [("deployed-1", 2), ("proposal-1", None), ("proposal-2", None)]
