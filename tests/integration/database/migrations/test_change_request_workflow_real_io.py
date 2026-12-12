import asyncio
import os
import subprocess
import sys
from collections.abc import AsyncIterator, Iterator
from pathlib import Path
from typing import Final, Literal
from uuid import UUID

import psycopg
import pytest
import pytest_asyncio
from litellm_proxy_extras.prisma_toolchain import prisma_migrate_deploy_timeout, run_prisma
from psycopg.rows import TupleRow

from litellm.proxy.change_requests import (
    AppliedChange,
    ChangeRequestWorkflow,
    PreparedRevision,
    RequestRef,
    ReviewDecision,
    ReviewedChange,
    StaleReviewedBase,
    Submission,
    Submitter,
    WorkflowConflict,
    WorkflowResult,
    WorkflowState,
    WorkflowTransaction,
)
from tests.integration._support.database import scratch_database
from tests.integration._support.prisma_clients import connected_proxy_prisma

_OWNER: Final = Submitter(kind="user", id="owner")
_REVIEWER: Final = ReviewDecision(user_id="reviewer", note="exact revision reviewed")
_PREPARED: Final = PreparedRevision(proposal={"name": "first-name"}, review_snapshot={"redacted": True})
pytestmark = pytest.mark.asyncio(loop_scope="module")


@pytest.fixture(scope="module")
def staged_database() -> Iterator[str]:
    schema: Final = Path(__file__).resolve().parents[4] / "litellm/proxy/schema.prisma"
    stage: Final = Path(__file__).with_name("change_requests") / "stage.sql"
    with scratch_database("workflow") as url:
        run_prisma(
            (sys.executable, "-I", "-m", "prisma", "db", "push", "--skip-generate", "--schema", str(schema)),
            env={**os.environ, "DATABASE_URL": url},
            timeout=prisma_migrate_deploy_timeout(),
        )
        with psycopg.connect(url) as db:
            subprocess.run(
                ("psql", "--no-psqlrc", "--set", "ON_ERROR_STOP=1", "--single-transaction", "--file", str(stage)),
                env={
                    **os.environ,
                    "PGHOST": db.info.host,
                    "PGPORT": str(db.info.port),
                    "PGUSER": db.info.user,
                    "PGPASSWORD": db.info.password,
                    "PGDATABASE": db.info.dbname,
                },
                check=True,
                timeout=30,
            )
            db.execute('INSERT INTO "LiteLLM_TeamTable" (team_id) VALUES (%s), (%s)', ("agents-team", "another-team"))
        yield url


@pytest_asyncio.fixture(loop_scope="module")
async def workflows(
    staged_database: str, monkeypatch: pytest.MonkeyPatch
) -> AsyncIterator[tuple[ChangeRequestWorkflow, ChangeRequestWorkflow]]:
    monkeypatch.setenv("DATABASE_URL", staged_database)
    monkeypatch.delenv("DATABASE_URL_READ_REPLICA", raising=False)
    async with connected_proxy_prisma(staged_database) as first, connected_proxy_prisma(staged_database) as second:
        await asyncio.gather(first.health_check(), second.health_check())
        yield ChangeRequestWorkflow(first), ChangeRequestWorkflow(second)


def _submit(key: str, revision: PreparedRevision = _PREPARED, actor: Submitter = _OWNER) -> Submission:
    return Submission(
        team_id="agents-team",
        actor=actor,
        idempotency_key=key,
        resource_type="agent",
        operation="create",
        revision=revision,
    )


def _state(result: WorkflowResult) -> WorkflowState:
    assert isinstance(result, WorkflowState), result
    return result


def _ref(result: WorkflowResult) -> RequestRef:
    state: Final = _state(result)
    return RequestRef(team_id="agents-team", request_id=state.request_id, revision=state.current_revision)


async def _apply(tx: WorkflowTransaction, change: ReviewedChange) -> AppliedChange:
    assert tx.is_transaction()
    name: Final = change.revision.proposal.get("name")
    assert isinstance(name, str)
    await tx.execute_raw(
        """INSERT INTO "LiteLLM_AgentsTable" (agent_id, agent_name, agent_card_params, created_by, updated_by, updated_at)
           VALUES ($1, $1, '{}', 'reviewer', 'reviewer', CURRENT_TIMESTAMP)""",
        name,
    )
    audit_id: Final = "audit:" + name
    await tx.execute_raw(
        """INSERT INTO "LiteLLM_AuditLog" (id, action, table_name, object_id)
           VALUES ($1, 'create', 'LiteLLM_AgentsTable', $2)""",
        audit_id,
        name,
    )
    return AppliedChange(resource_id=name, audit_id=audit_id)


def _events(db: psycopg.Connection[TupleRow], request_id: UUID) -> list[tuple[object, ...]]:
    return db.execute(
        'SELECT revision, event_type, event_id::text, payload FROM "LiteLLM_ChangeRequestOutbox" '
        "WHERE request_id = %s ORDER BY revision, event_type DESC",
        (request_id,),
    ).fetchall()


async def test_concurrent_same_submit_uses_one_revision_and_event_and_scopes_key_by_caller(
    workflows: tuple[ChangeRequestWorkflow, ChangeRequestWorkflow],
    staged_database: str,
) -> None:
    first, second = workflows
    original, replay = await asyncio.gather(
        first.submit(_submit("retry")),
        second.submit(
            _submit("retry", PreparedRevision(proposal=_PREPARED.proposal, review_snapshot={"check": "new"}))
        ),
    )
    assert isinstance(original, WorkflowState), original
    assert original == replay
    assert await second.read("another-team", original.request_id) is None
    assert (
        await second.submit(_submit("retry", PreparedRevision(proposal={"name": "different"}, review_snapshot={})))
        is WorkflowConflict.DIFFERENT_SUBMISSION
    )
    other: Final = _state(await second.submit(_submit("retry", actor=Submitter(kind="key", id=_OWNER.id))))
    assert other.request_id != original.request_id
    with psycopg.connect(staged_database) as db:
        ((revision, event, event_id, payload),) = _events(db, original.request_id)
        assert (revision, event, payload) == (
            1,
            "submitted",
            {
                "event_id": event_id,
                "event_type": "submitted",
                "request_id": str(original.request_id),
                "revision": 1,
                "team_id": "agents-team",
            },
        )
        assert db.execute(
            'SELECT revision FROM "LiteLLM_ChangeRequestRevision" WHERE request_id = %s',
            (original.request_id,),
        ).fetchall() == [(1,)]


async def test_revise_requires_owner_and_old_review_cannot_apply(
    workflows: tuple[ChangeRequestWorkflow, ChangeRequestWorkflow],
    staged_database: str,
) -> None:
    first, second = workflows
    original: Final = _ref(await first.submit(_submit("revised")))
    revision: Final = PreparedRevision(proposal={"name": "revised-agent"}, review_snapshot={})
    assert (
        await second.revise(original, Submitter(kind="key", id=_OWNER.id), revision) is WorkflowConflict.NOT_SUBMITTER
    )
    revised: Final = _ref(await first.revise(original, _OWNER, revision))
    assert await second.approve(original, _REVIEWER, _apply) is WorkflowConflict.STATE_OR_REVISION
    assert await first.reject(revised, ReviewDecision(user_id=_OWNER.id)) is WorkflowConflict.SELF_REVIEW
    assert await first.approve(revised, ReviewDecision(user_id=_OWNER.id), _apply) is WorkflowConflict.SELF_REVIEW
    rejected: Final = _state(await second.reject(revised, _REVIEWER))
    assert (rejected.status, rejected.current_revision, rejected.decided_by, rejected.decision_note) == (
        "rejected",
        2,
        _REVIEWER.user_id,
        _REVIEWER.note,
    )
    with psycopg.connect(staged_database) as db:
        assert [(revision, kind) for revision, kind, *_ in _events(db, revised.request_id)] == [
            (1, "submitted"),
            (2, "rejected"),
        ]
        assert (
            db.execute(
                'SELECT agent_id FROM "LiteLLM_AgentsTable" WHERE agent_id IN (%s,%s)', ("first-name", "revised-agent")
            ).fetchall()
            == []
        )


@pytest.mark.parametrize("operation", ("update", "retire"))
async def test_update_and_retire_keep_the_reviewed_base_until_explicit_rebase(
    workflows: tuple[ChangeRequestWorkflow, ChangeRequestWorkflow],
    staged_database: str,
    operation: Literal["update", "retire"],
) -> None:
    first, second = workflows

    def submission(revision: PreparedRevision, resource_id: str | None = "versioned-agent") -> Submission:
        return Submission(
            team_id="agents-team",
            actor=_OWNER,
            idempotency_key="version-required-" + operation,
            resource_type="agent",
            resource_id=resource_id,
            operation=operation,
            revision=revision,
        )

    reviewed: Final = PreparedRevision(base_version=2, proposal=_PREPARED.proposal, review_snapshot={})
    new_base: Final = PreparedRevision(base_version=3, proposal=reviewed.proposal, review_snapshot={})
    assert await first.submit(submission(reviewed, resource_id=None)) is WorkflowConflict.MISSING_RESOURCE_ID
    assert await first.submit(submission(_PREPARED)) is WorkflowConflict.MISSING_BASE_VERSION
    original: Final = _ref(await first.submit(submission(reviewed)))
    assert await second.revise(original, _OWNER, _PREPARED) is WorkflowConflict.MISSING_BASE_VERSION
    assert await second.revise(original, _OWNER, new_base) is WorkflowConflict.CHANGED_BASE_VERSION
    revised: Final = _ref(await first.revise(original, _OWNER, reviewed))

    async def stale(tx: WorkflowTransaction, change: ReviewedChange) -> StaleReviewedBase:
        return StaleReviewedBase()

    assert _state(await second.approve(revised, _REVIEWER, stale)).status == "stale"
    assert await first.rebase(revised, _OWNER, _PREPARED) is WorkflowConflict.MISSING_BASE_VERSION
    final: Final = _state(await first.rebase(revised, _OWNER, new_base))
    assert (final.status, final.current_revision) == ("pending", 3)
    with psycopg.connect(staged_database) as db:
        assert db.execute(
            'SELECT revision, base_version FROM "LiteLLM_ChangeRequestRevision" '
            "WHERE request_id = %s ORDER BY revision",
            (original.request_id,),
        ).fetchall() == [(1, 2), (2, 2), (3, 3)]
        assert [kind for _, kind, *_ in _events(db, original.request_id)] == ["submitted"]


async def test_approval_rolls_back_a_write_to_a_different_resource(
    workflows: tuple[ChangeRequestWorkflow, ChangeRequestWorkflow],
    staged_database: str,
) -> None:
    first, second = workflows
    request: Final = _ref(
        await first.submit(
            Submission(
                team_id="agents-team",
                actor=_OWNER,
                idempotency_key="wrong-applied-resource",
                resource_type="agent",
                resource_id="reviewed-agent",
                operation="update",
                revision=PreparedRevision(base_version=2, proposal={"name": "wrong-agent"}, review_snapshot={}),
            )
        )
    )
    with pytest.raises(ValueError, match="did not match the reviewed target"):
        await second.approve(request, _REVIEWER, _apply)
    pending: Final = await first.read(request.team_id, request.request_id)
    assert pending is not None and pending.status == "pending"
    with psycopg.connect(staged_database) as db:
        assert [kind for _, kind, *_ in _events(db, request.request_id)] == ["submitted"]
        assert (
            db.execute('SELECT agent_id FROM "LiteLLM_AgentsTable" WHERE agent_id = %s', ("wrong-agent",)).fetchall()
            == []
        )
        assert db.execute('SELECT id FROM "LiteLLM_AuditLog" WHERE object_id = %s', ("wrong-agent",)).fetchall() == []


@pytest.mark.parametrize("contender", ("approve", "reject", "revise", "withdraw"))
async def test_approval_race_commits_one_decision_with_the_resource_and_audit(
    workflows: tuple[ChangeRequestWorkflow, ChangeRequestWorkflow],
    staged_database: str,
    contender: str,
) -> None:
    first, second = workflows
    name: Final = f"race-{contender}"
    request: Final = _ref(
        await first.submit(_submit(name, PreparedRevision(proposal={"name": name}, review_snapshot={})))
    )
    locked: Final = asyncio.Event()
    finish: Final = asyncio.Event()

    async def apply_when_released(tx: WorkflowTransaction, change: ReviewedChange) -> AppliedChange:
        locked.set()
        await finish.wait()
        return await _apply(tx, change)

    async def compete() -> WorkflowResult:
        await locked.wait()
        finish.set()
        if contender == "approve":
            return await second.approve(request, _REVIEWER, _apply)
        if contender == "reject":
            return await second.reject(request, _REVIEWER)
        if contender == "revise":
            return await second.revise(request, _OWNER, _PREPARED)
        return await second.withdraw(request, _OWNER)

    winner, loser = await asyncio.wait_for(
        asyncio.gather(first.approve(request, _REVIEWER, apply_when_released), compete(), return_exceptions=True),
        timeout=15,
    )
    assert isinstance(winner, WorkflowState) and winner.status == "applied"
    assert loser is WorkflowConflict.STATE_OR_REVISION
    assert await second.read(request.team_id, request.request_id) == winner
    with psycopg.connect(staged_database) as db:
        assert db.execute(
            "SELECT q.status, q.decided_by, q.decision_note, a.agent_id, al.object_id "
            'FROM "LiteLLM_ChangeRequest" q JOIN "LiteLLM_AgentsTable" a ON a.agent_id=q.resource_id '
            'JOIN "LiteLLM_AuditLog" al ON al.id=q.audit_id WHERE q.request_id = %s',
            (request.request_id,),
        ).fetchone() == ("applied", _REVIEWER.user_id, _REVIEWER.note, name, name)
        assert [kind for _, kind, *_ in _events(db, request.request_id)] == ["submitted", "applied"]


async def test_stale_or_failed_apply_rolls_back_resource_and_audit_before_another_transition(
    workflows: tuple[ChangeRequestWorkflow, ChangeRequestWorkflow],
    staged_database: str,
) -> None:
    first, second = workflows
    request: Final = _ref(
        await first.submit(
            _submit("rollback", PreparedRevision(proposal={"name": "must-rollback"}, review_snapshot={}))
        )
    )

    async def outage(tx: WorkflowTransaction, change: ReviewedChange) -> AppliedChange:
        await _apply(tx, change)
        raise RuntimeError("storage unavailable")

    async def stale(tx: WorkflowTransaction, change: ReviewedChange) -> StaleReviewedBase:
        await _apply(tx, change)
        return StaleReviewedBase()

    with pytest.raises(RuntimeError, match="storage unavailable"):
        await first.approve(request, _REVIEWER, outage)
    assert await second.read(request.team_id, request.request_id) == WorkflowState(
        request_id=request.request_id,
        current_revision=1,
        status="pending",
    )
    assert _state(await second.approve(request, _REVIEWER, stale)).status == "stale"
    assert await first.revise(request, _OWNER, _PREPARED) is WorkflowConflict.STATE_OR_REVISION
    rebased: Final = _ref(await first.rebase(request, _OWNER, _PREPARED))
    assert _state(await second.withdraw(rebased, _OWNER, "no longer needed")).status == "withdrawn"
    with psycopg.connect(staged_database) as db:
        assert (
            db.execute('SELECT agent_id FROM "LiteLLM_AgentsTable" WHERE agent_id = %s', ("must-rollback",)).fetchone()
            is None
        )
        assert (
            db.execute('SELECT object_id FROM "LiteLLM_AuditLog" WHERE object_id = %s', ("must-rollback",)).fetchone()
            is None
        )
        assert [kind for _, kind, *_ in _events(db, request.request_id)] == ["submitted"]


async def test_failed_outbox_write_rolls_back_applied_state_audit_and_resource(
    workflows: tuple[ChangeRequestWorkflow, ChangeRequestWorkflow], staged_database: str
) -> None:
    from prisma.errors import RawQueryError

    first, second = workflows
    name: Final = "outbox-failure"
    submitted: Final = await first.submit(
        _submit(name, PreparedRevision(proposal={"name": name}, review_snapshot={"safe": True}))
    )
    request: Final = _ref(submitted)
    with psycopg.connect(staged_database, autocommit=True) as db:
        db.execute(
            """ALTER TABLE "LiteLLM_ChangeRequestOutbox"
               ADD CONSTRAINT refuse_workflow_event CHECK (event_type = 'submitted') NOT VALID"""
        )
        try:
            with pytest.raises(RawQueryError, match="refuse_workflow_event"):
                await first.approve(request, _REVIEWER, _apply)
            assert await second.read(request.team_id, request.request_id) == submitted
            assert (
                db.execute('SELECT agent_id FROM "LiteLLM_AgentsTable" WHERE agent_id = %s', (name,)).fetchone() is None
            )
            assert db.execute('SELECT id FROM "LiteLLM_AuditLog" WHERE object_id = %s', (name,)).fetchone() is None
            assert [event for _, event, *_ in _events(db, request.request_id)] == ["submitted"]
        finally:
            db.execute('ALTER TABLE "LiteLLM_ChangeRequestOutbox" DROP CONSTRAINT refuse_workflow_event')
        applied: Final = await second.approve(request, _REVIEWER, _apply)
        assert _state(applied).status == "applied"
        assert [event for _, event, *_ in _events(db, request.request_id)] == ["submitted", "applied"]
