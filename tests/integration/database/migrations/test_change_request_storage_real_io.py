import hashlib
import os
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Final, LiteralString, cast
from uuid import UUID, uuid4

import psycopg
import pytest
from litellm_proxy_extras.prisma_toolchain import prisma_migrate_deploy_timeout, run_prisma
from psycopg.errors import CheckViolation, ForeignKeyViolation, UniqueViolation
from psycopg.rows import TupleRow
from pydantic import TypeAdapter

_ROOT: Final = Path(__file__).resolve().parents[4]
_SCHEMA: Final = _ROOT / "litellm/proxy/schema.prisma"
_STAGED: Final = Path(__file__).with_name("change_requests")
_NAME_ROWS: Final = TypeAdapter(list[tuple[str]])
_REQUEST: Final = """
    INSERT INTO "LiteLLM_ChangeRequest"
        (request_id, team_id, submitter_kind, submitter_id, idempotency_key,
         submit_fingerprint, resource_type, operation, current_revision)
    VALUES (%s, %s, %s, %s, 'retry-key', %s, 'agent', 'create', 1)
"""
_REVISION: Final = """
    INSERT INTO "LiteLLM_ChangeRequestRevision" (request_id, revision, proposal, review_snapshot)
    VALUES (%s, %s, '{"name": "assistant"}', '{"diff": []}')
"""
_SUBMIT_EVENT: Final = """
    INSERT INTO "LiteLLM_ChangeRequestOutbox" (event_id, request_id, revision, event_type, payload)
    VALUES (%s, %s, %s, 'submitted', '{"agent": "assistant"}')
"""
_LEGACY_AGENT: Final = """
    INSERT INTO "LiteLLM_AgentsTable" (agent_id, agent_name, agent_card_params, created_by, updated_by)
    VALUES (%s, %s, '{}', 'operator', 'operator')
"""


@pytest.fixture
def shipping_database() -> Iterator[psycopg.Connection[TupleRow]]:
    run_prisma(
        (sys.executable, "-I", "-m", "prisma", "db", "push", "--skip-generate", "--schema", str(_SCHEMA)),
        env=os.environ,
        timeout=prisma_migrate_deploy_timeout(),
    )
    with psycopg.connect(os.environ["DATABASE_URL"], autocommit=True) as connection:
        yield connection


def stage_change_requests(connection: psycopg.Connection[TupleRow]) -> None:
    connection.execute(cast("LiteralString", (_STAGED / "stage.sql").read_text(encoding="utf-8")), prepare=False)


def test_prisma_models_match_staged_sql(shipping_database: psycopg.Connection[TupleRow], tmp_path: Path) -> None:
    stage_change_requests(shipping_database)
    staged: Final = tmp_path / "schema.prisma"
    schema: Final = _SCHEMA.read_text(encoding="utf-8").splitlines()
    back_relations: Final = {
        "model LiteLLM_TeamTable {": "  change_requests LiteLLM_ChangeRequest[]\n  governed_agents LiteLLM_GovernedAgent[]",
        "model LiteLLM_AgentsTable {": "  governance LiteLLM_GovernedAgent?",
        "model LiteLLM_AuditLog {": "  change_request LiteLLM_ChangeRequest?",
    }
    for declaration in back_relations:
        assert schema.count(declaration) == 1, declaration
    with_relations: Final = "\n".join(
        f"{line}\n{back_relations[line]}" if line in back_relations else line for line in schema
    )
    fragment: Final = (_STAGED / "models.prisma.fragment").read_text(encoding="utf-8")
    staged.write_text(f"{with_relations}\n{fragment}", encoding="utf-8")
    run_prisma(
        (
            sys.executable,
            "-I",
            "-m",
            "prisma",
            "migrate",
            "diff",
            "--from-schema-datasource",
            str(staged),
            "--to-schema-datamodel",
            str(staged),
            "--exit-code",
        ),
        env=os.environ,
        timeout=prisma_migrate_deploy_timeout(),
    )


def _table_names(connection: psycopg.Connection[TupleRow]) -> set[str]:
    rows: Final = connection.execute("SELECT tablename FROM pg_tables WHERE schemaname = 'public'").fetchall()
    return {name for (name,) in _NAME_ROWS.validate_python(rows)}


@pytest.mark.parametrize("seeded", (False, True))
def test_staged_ddl_rolls_back_and_preserves_legacy_writes(
    shipping_database: psycopg.Connection[TupleRow], seeded: bool
) -> None:
    db: Final = shipping_database
    before: Final = _table_names(db)
    if seeded:
        db.execute(_LEGACY_AGENT, ("old-agent", "old assistant"))
    projection: Final = (
        'SELECT agent_id, agent_name, created_by, updated_by FROM "LiteLLM_AgentsTable" ORDER BY agent_id'
    )
    legacy_rows: Final = db.execute(projection).fetchall()

    with db.transaction(force_rollback=True):
        stage_change_requests(db)
    assert _table_names(db) == before
    assert db.execute(projection).fetchall() == legacy_rows

    with db.transaction():
        stage_change_requests(db)
    assert _table_names(db) - before == {
        "LiteLLM_ChangeRequest",
        "LiteLLM_ChangeRequestRevision",
        "LiteLLM_ChangeRequestOutbox",
        "LiteLLM_GovernedAgent",
    }
    assert db.execute(projection).fetchall() == legacy_rows
    db.execute(_LEGACY_AGENT, ("legacy-write", "legacy assistant"))
    db.execute('UPDATE "LiteLLM_AgentsTable" SET agent_name = %s WHERE agent_id = %s', ("edited", "legacy-write"))
    assert db.execute(projection).fetchall() == [
        ("legacy-write", "edited", "operator", "operator"),
        *legacy_rows,
    ]
    assert db.execute('DELETE FROM "LiteLLM_AgentsTable" WHERE agent_id = %s', ("legacy-write",)).rowcount == 1
    assert db.execute('SELECT agent_id FROM "LiteLLM_GovernedAgent"').fetchall() == []


def insert_pending_change_request(
    connection: psycopg.Connection[TupleRow],
    request_id: UUID,
    submitter: str,
    *,
    team: str = "team-a",
    kind: str = "user",
) -> None:
    fingerprint: Final = hashlib.sha256(b"first proposal").digest()
    connection.execute(_REQUEST, (request_id, team, kind, submitter, fingerprint))
    connection.execute(_REVISION, (request_id, 1))


def test_review_snapshot_must_be_a_json_object(shipping_database: psycopg.Connection[TupleRow]) -> None:
    db: Final = shipping_database
    stage_change_requests(db)
    db.execute('INSERT INTO "LiteLLM_TeamTable" (team_id) VALUES (%s)', ("team-a",))
    request_id: Final = uuid4()
    with db.transaction():
        insert_pending_change_request(db, request_id, "author")

    with pytest.raises(CheckViolation, match="review_snapshot_check"):
        db.execute(
            """
            INSERT INTO "LiteLLM_ChangeRequestRevision" (request_id, revision, proposal, review_snapshot)
            VALUES (%s, 2, '{}', '[]')
            """,
            (request_id,),
        )


def test_submit_key_is_unique_only_within_a_team_and_typed_principal(
    shipping_database: psycopg.Connection[TupleRow],
) -> None:
    db: Final = shipping_database
    stage_change_requests(db)
    db.execute('INSERT INTO "LiteLLM_TeamTable" (team_id) VALUES (%s), (%s)', ("team-a", "team-b"))
    with db.transaction():
        insert_pending_change_request(db, uuid4(), "author-a")
        insert_pending_change_request(db, uuid4(), "author-b")
        insert_pending_change_request(db, uuid4(), "author-a", team="team-b")
        insert_pending_change_request(db, uuid4(), "author-a", kind="key")

    with pytest.raises(UniqueViolation, match="change_request_submit_key"), db.transaction():
        insert_pending_change_request(db, uuid4(), "author-a")


def test_current_revision_and_outbox_reference_the_same_request(
    shipping_database: psycopg.Connection[TupleRow],
) -> None:
    db: Final = shipping_database
    stage_change_requests(db)
    db.execute("INSERT INTO \"LiteLLM_TeamTable\" (team_id) VALUES ('team-a')")
    first: Final = uuid4()
    second: Final = uuid4()
    with db.transaction():
        insert_pending_change_request(db, first, "author-a")
        insert_pending_change_request(db, second, "author-b")
        db.execute(_REVISION, (second, 2))

    with pytest.raises(ForeignKeyViolation, match="change_request_current_revision"), db.transaction():
        db.execute(
            'UPDATE "LiteLLM_ChangeRequest" SET current_revision = 2 WHERE request_id = %s',
            (first,),
        )
    with pytest.raises(ForeignKeyViolation, match="change_request_outbox_revision"):
        db.execute(_SUBMIT_EVENT, (uuid4(), first, 2))

    event: Final = uuid4()
    db.execute(_SUBMIT_EVENT, (event, second, 1))
    with pytest.raises(UniqueViolation, match="change_request_outbox_event"):
        db.execute(_SUBMIT_EVENT, (uuid4(), second, 1))
    assert db.execute('SELECT event_id, request_id, revision FROM "LiteLLM_ChangeRequestOutbox"').fetchall() == [
        (event, second, 1)
    ]


def test_staged_storage_rejects_invalid_request_and_governed_agent_state(
    shipping_database: psycopg.Connection[TupleRow],
) -> None:
    db: Final = shipping_database
    stage_change_requests(db)
    db.execute('INSERT INTO "LiteLLM_TeamTable" (team_id) VALUES (%s)', ("team-a",))
    with db.transaction():
        insert_pending_change_request(db, uuid4(), "author")
    db.execute(_LEGACY_AGENT, ("original-agent", "original assistant"))

    with pytest.raises(CheckViolation, match="change_request_decision"):
        db.execute('UPDATE "LiteLLM_ChangeRequest" SET status = %s', ("unknown",))
    with pytest.raises(CheckViolation, match="change_request_applied_audit"):
        db.execute(
            """
            UPDATE "LiteLLM_ChangeRequest"
            SET status = 'applied', decided_by = 'reviewer', decided_at = CURRENT_TIMESTAMP
            """
        )
    with pytest.raises(CheckViolation, match="change_request_target"):
        db.execute('UPDATE "LiteLLM_ChangeRequest" SET operation = %s', ("update",))
    governed: Final = (
        'INSERT INTO "LiteLLM_GovernedAgent" (agent_id, owner_team_id, config_version) VALUES (%s, %s, %s)'
    )
    with pytest.raises(ForeignKeyViolation, match="agent_id"):
        db.execute(governed, ("missing-agent", "team-a", 1))
    with pytest.raises(ForeignKeyViolation, match="owner_team_id"):
        db.execute(governed, ("original-agent", "missing-team", 1))
    with pytest.raises(CheckViolation, match="config_version"):
        db.execute(governed, ("original-agent", "team-a", 0))


def test_approval_artifacts_can_commit_or_roll_back_as_a_unit(
    shipping_database: psycopg.Connection[TupleRow],
) -> None:
    db: Final = shipping_database
    stage_change_requests(db)
    db.execute("INSERT INTO \"LiteLLM_TeamTable\" (team_id) VALUES ('team-a')")
    request_id: Final = uuid4()
    event_id: Final = uuid4()
    with db.transaction():
        insert_pending_change_request(db, request_id, "author")

    def decide_and_enqueue(expected_revision: int) -> TupleRow | None:
        return db.execute(
            """
            WITH approved AS (
                UPDATE "LiteLLM_ChangeRequest"
                SET status = 'applied', decided_by = 'reviewer', decided_at = CURRENT_TIMESTAMP, audit_id = 'audit-1'
                WHERE request_id = %s AND current_revision = %s AND status = 'pending'
                RETURNING request_id, current_revision
            )
            INSERT INTO "LiteLLM_ChangeRequestOutbox" (event_id, request_id, revision, event_type, payload)
            SELECT %s, request_id, current_revision, 'applied', '{"agent": "assistant"}' FROM approved
            RETURNING event_id
            """,
            (request_id, expected_revision, event_id),
        ).fetchone()

    def write_approval() -> None:
        db.execute(_LEGACY_AGENT, ("new-agent", "assistant"))
        db.execute(
            'INSERT INTO "LiteLLM_GovernedAgent" (agent_id, owner_team_id, config_version) VALUES (%s, %s, %s)',
            ("new-agent", "team-a", 1),
        )
        db.execute(
            'INSERT INTO "LiteLLM_AuditLog" (id, action, table_name, object_id) VALUES (%s, %s, %s, %s)',
            ("audit-1", "create", "LiteLLM_AgentsTable", "new-agent"),
        )
        assert decide_and_enqueue(1) == (event_id,)

    assert decide_and_enqueue(2) is None
    with db.transaction(force_rollback=True):
        write_approval()

    with psycopg.connect(os.environ["DATABASE_URL"], autocommit=True) as observer:
        assert observer.execute('SELECT status FROM "LiteLLM_ChangeRequest"').fetchall() == [("pending",)]
        assert observer.execute(
            """
            SELECT
                (SELECT count(*) FROM "LiteLLM_AgentsTable"),
                (SELECT count(*) FROM "LiteLLM_GovernedAgent"),
                (SELECT count(*) FROM "LiteLLM_AuditLog"),
                (SELECT count(*) FROM "LiteLLM_ChangeRequestOutbox")
            """
        ).fetchone() == (0, 0, 0, 0)

        with db.transaction():
            write_approval()
        assert decide_and_enqueue(1) is None
        assert observer.execute(
            """
            SELECT req.status, agent.agent_name, governed.owner_team_id, governed.config_version, audit.id, event.event_id
            FROM "LiteLLM_ChangeRequest" req
            JOIN "LiteLLM_AuditLog" audit ON req.audit_id = audit.id
            JOIN "LiteLLM_AgentsTable" agent ON audit.object_id = agent.agent_id
            JOIN "LiteLLM_GovernedAgent" governed ON agent.agent_id = governed.agent_id
            JOIN "LiteLLM_ChangeRequestOutbox" event
              ON (req.request_id, req.current_revision) = (event.request_id, event.revision)
            """
        ).fetchall() == [("applied", "assistant", "team-a", 1, "audit-1", event_id)]
