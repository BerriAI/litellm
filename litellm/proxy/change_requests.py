import hashlib
import json
from collections.abc import Awaitable, Callable, Mapping, Sequence
from contextlib import AbstractAsyncContextManager
from dataclasses import dataclass
from enum import Enum
from typing import Annotated, Final, Literal, Protocol, TypeAlias
from uuid import UUID, uuid4

from pydantic import BaseModel, ConfigDict, Field, JsonValue
from typing_extensions import LiteralString

_NonEmpty: TypeAlias = Annotated[str, Field(min_length=1)]
_Revision: TypeAlias = Annotated[int, Field(ge=1)]
_Operation: TypeAlias = Literal["create", "update", "retire"]
_Status: TypeAlias = Literal["pending", "stale", "applied", "rejected", "withdrawn"]
_Event: TypeAlias = Literal["submitted", "applied", "rejected"]


class WorkflowTransaction(Protocol):
    def is_transaction(self) -> bool: ...

    async def query_raw(self, query: LiteralString, *args: object) -> Sequence[Mapping[str, object]]: ...

    async def execute_raw(self, query: LiteralString, *args: object) -> int: ...


class WorkflowDatabase(Protocol):
    def tx(self) -> AbstractAsyncContextManager[WorkflowTransaction]: ...


class _WorkflowModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Submitter(_WorkflowModel):
    kind: Literal["user", "key"]
    id: _NonEmpty


class PreparedRevision(_WorkflowModel):
    base_version: _Revision | None = None
    proposal: Mapping[str, JsonValue]
    review_snapshot: Mapping[str, JsonValue]


class Submission(_WorkflowModel):
    team_id: _NonEmpty
    actor: Submitter
    idempotency_key: _NonEmpty
    resource_type: _NonEmpty
    resource_id: _NonEmpty | None = None
    operation: _Operation
    revision: PreparedRevision


class RequestRef(_WorkflowModel):
    team_id: _NonEmpty
    request_id: UUID
    revision: _Revision


class ReviewDecision(_WorkflowModel):
    user_id: _NonEmpty
    note: str | None = None


class WorkflowState(_WorkflowModel):
    request_id: UUID
    current_revision: _Revision
    status: _Status
    decided_by: str | None = None
    decision_note: str | None = None


class ReviewedChange(_WorkflowModel):
    team_id: str
    submitter_kind: Literal["user", "key"]
    submitter_id: str
    resource_type: str
    resource_id: str | None
    operation: _Operation
    revision: PreparedRevision


class AppliedChange(_WorkflowModel):
    resource_id: _NonEmpty
    audit_id: _NonEmpty


class WorkflowConflict(str, Enum):
    STATE_OR_REVISION = "state_or_revision"
    DIFFERENT_SUBMISSION = "different_submission"
    NOT_SUBMITTER = "not_submitter"
    SELF_REVIEW = "self_review"
    MISSING_RESOURCE_ID = "missing_resource_id"
    MISSING_BASE_VERSION = "missing_base_version"
    CHANGED_BASE_VERSION = "changed_base_version"


@dataclass(frozen=True, slots=True)
class StaleReviewedBase:
    """The adapter cannot apply the reviewed target. Roll back before marking stale."""


class _RollbackStaleApproval(Exception):
    """Unwind the application transaction before recording the stale decision."""


WorkflowResult: TypeAlias = WorkflowState | WorkflowConflict
_ApplyReviewed: TypeAlias = Callable[
    [WorkflowTransaction, ReviewedChange], Awaitable[AppliedChange | StaleReviewedBase]
]
_RevisionValues: TypeAlias = tuple[int | None, str, str]

_SUBMIT: Final = """
INSERT INTO "LiteLLM_ChangeRequest" (
    request_id, team_id, submitter_kind, submitter_id, idempotency_key, submit_fingerprint,
    resource_type, resource_id, operation, current_revision
)
VALUES ($1::text::uuid, $2, $3, $4, $5, decode($6, 'hex'), $7, $8, $9, 1)
ON CONFLICT ON CONSTRAINT change_request_submit_key DO NOTHING
RETURNING request_id::text, status, current_revision, decided_by, decision_note
"""

_REPLAY: Final = """
SELECT request_id::text, status, current_revision, decided_by, decision_note
FROM "LiteLLM_ChangeRequest"
WHERE team_id = $1 AND submitter_kind = $2 AND submitter_id = $3 AND idempotency_key = $4
  AND submit_fingerprint = decode($5, 'hex')
"""

_INSERT_REVISION: Final = """
INSERT INTO "LiteLLM_ChangeRequestRevision" (request_id, revision, base_version, proposal, review_snapshot)
VALUES ($1::text::uuid, $2, $3, $4::jsonb, $5::jsonb)
"""

_INSERT_EVENT: Final = """
INSERT INTO "LiteLLM_ChangeRequestOutbox" (event_id, request_id, revision, event_type, payload)
VALUES ($1::text::uuid, $2::text::uuid, $3, $4,
        jsonb_build_object('event_id', $1::text, 'request_id', $2::text, 'revision', $3::integer,
                           'event_type', $4::text, 'team_id', $5::text))
"""

_READ: Final = """
SELECT request_id::text, status, current_revision, decided_by, decision_note
FROM "LiteLLM_ChangeRequest" WHERE team_id = $1 AND request_id = $2::text::uuid
"""

_LOCK: Final = """
SELECT q.team_id, q.submitter_kind, q.submitter_id, q.resource_type, q.resource_id, q.operation,
       jsonb_build_object('base_version', r.base_version, 'proposal', r.proposal,
                          'review_snapshot', r.review_snapshot) AS revision
FROM "LiteLLM_ChangeRequest" q
JOIN "LiteLLM_ChangeRequestRevision" r ON (r.request_id, r.revision) = (q.request_id, q.current_revision)
WHERE q.team_id = $1 AND q.request_id = $2::text::uuid AND q.current_revision = $3 AND q.status = ANY($4::text[])
FOR UPDATE OF q
"""

_TRANSITION: Final = """
UPDATE "LiteLLM_ChangeRequest"
SET status = $3, current_revision = $4, decided_by = $5, decision_note = $6, audit_id = $7,
    decided_at = CASE WHEN $5::text IS NULL THEN NULL ELSE CURRENT_TIMESTAMP END,
    resource_id = COALESCE($8, resource_id)
WHERE team_id = $1 AND request_id = $2::text::uuid
RETURNING request_id::text, status, current_revision, decided_by, decision_note
"""


def _canonical_json(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def _revision_values(operation: _Operation, revision: PreparedRevision) -> _RevisionValues | WorkflowConflict:
    if operation != "create" and revision.base_version is None:
        return WorkflowConflict.MISSING_BASE_VERSION
    return revision.base_version, _canonical_json(revision.proposal), _canonical_json(revision.review_snapshot)


async def _insert_revision(tx: WorkflowTransaction, request: RequestRef, values: _RevisionValues) -> None:
    await tx.execute_raw(
        _INSERT_REVISION,
        str(request.request_id),
        request.revision,
        *values,
    )


async def _event(tx: WorkflowTransaction, request: RequestRef, event: _Event) -> None:
    await tx.execute_raw(_INSERT_EVENT, str(uuid4()), str(request.request_id), request.revision, event, request.team_id)


async def _lock(tx: WorkflowTransaction, request: RequestRef, *allowed: _Status) -> ReviewedChange | None:
    rows: Final = await tx.query_raw(_LOCK, request.team_id, str(request.request_id), request.revision, list(allowed))
    return ReviewedChange.model_validate(rows[0]) if rows else None


def _is_submitter(change: ReviewedChange, actor: Submitter) -> bool:
    return (change.submitter_kind, change.submitter_id) == (actor.kind, actor.id)


def _is_self_review(change: ReviewedChange, decision: ReviewDecision) -> bool:
    return change.submitter_kind == "user" and change.submitter_id == decision.user_id


async def _transition(
    tx: WorkflowTransaction,
    request: RequestRef,
    status: _Status,
    revision: int,
    *,
    actor_id: str | None = None,
    note: str | None = None,
    applied: AppliedChange | None = None,
) -> WorkflowState:
    rows: Final = await tx.query_raw(
        _TRANSITION,
        request.team_id,
        str(request.request_id),
        status,
        revision,
        actor_id,
        note,
        applied.audit_id if applied is not None else None,
        applied.resource_id if applied is not None else None,
    )
    return WorkflowState.model_validate(rows[0])


class ChangeRequestWorkflow:
    """Own request state and notifications on the primary. No route or worker is registered here."""

    def __init__(self, database: WorkflowDatabase) -> None:
        self._database = database

    async def submit(self, submission: Submission) -> WorkflowResult:
        """Deduplicate by caller and client intent, not server-generated review checks."""
        if submission.operation != "create" and submission.resource_id is None:
            return WorkflowConflict.MISSING_RESOURCE_ID
        request: Final = RequestRef(team_id=submission.team_id, request_id=uuid4(), revision=1)
        values: Final = _revision_values(submission.operation, submission.revision)
        if isinstance(values, WorkflowConflict):
            return values
        _, proposal_json, _ = values
        fingerprint: Final = hashlib.sha256(
            _canonical_json(
                (
                    submission.resource_type,
                    submission.resource_id,
                    submission.operation,
                    proposal_json,
                )
            ).encode()
        ).hexdigest()
        scope: Final = (request.team_id, submission.actor.kind, submission.actor.id, submission.idempotency_key)
        async with self._database.tx() as tx:
            rows: Final = await tx.query_raw(
                _SUBMIT,
                str(request.request_id),
                *scope,
                fingerprint,
                submission.resource_type,
                submission.resource_id,
                submission.operation,
            )
            if not rows:
                replay: Final = await tx.query_raw(_REPLAY, *scope, fingerprint)
                if not replay:
                    return WorkflowConflict.DIFFERENT_SUBMISSION
                return WorkflowState.model_validate(replay[0])
            await _insert_revision(tx, request, values)
            await _event(tx, request, "submitted")
            return WorkflowState.model_validate(rows[0])

    async def read(self, team_id: str, request_id: UUID) -> WorkflowState | None:
        async with self._database.tx() as tx:
            rows: Final = await tx.query_raw(_READ, team_id, str(request_id))
            return WorkflowState.model_validate(rows[0]) if rows else None

    async def revise(self, request: RequestRef, actor: Submitter, revision: PreparedRevision) -> WorkflowResult:
        return await self._new_revision(request, actor, revision, "pending")

    async def rebase(self, request: RequestRef, actor: Submitter, revision: PreparedRevision) -> WorkflowResult:
        return await self._new_revision(request, actor, revision, "stale")

    async def _new_revision(
        self,
        request: RequestRef,
        actor: Submitter,
        revision: PreparedRevision,
        status: Literal["pending", "stale"],
    ) -> WorkflowResult:
        async with self._database.tx() as tx:
            current: Final = await _lock(tx, request, status)
            if current is None:
                return WorkflowConflict.STATE_OR_REVISION
            if not _is_submitter(current, actor):
                return WorkflowConflict.NOT_SUBMITTER
            values: Final = _revision_values(current.operation, revision)
            if isinstance(values, WorkflowConflict):
                return values
            if status == "pending" and revision.base_version != current.revision.base_version:
                return WorkflowConflict.CHANGED_BASE_VERSION
            next_revision: Final = RequestRef(
                team_id=request.team_id, request_id=request.request_id, revision=request.revision + 1
            )
            await _insert_revision(tx, next_revision, values)
            return await _transition(tx, request, "pending", next_revision.revision)

    async def withdraw(self, request: RequestRef, actor: Submitter, note: str | None = None) -> WorkflowResult:
        async with self._database.tx() as tx:
            change: Final = await _lock(tx, request, "pending", "stale")
            if change is None:
                return WorkflowConflict.STATE_OR_REVISION
            if not _is_submitter(change, actor):
                return WorkflowConflict.NOT_SUBMITTER
            return await _transition(tx, request, "withdrawn", request.revision, actor_id=actor.id, note=note)

    async def reject(self, request: RequestRef, decision: ReviewDecision) -> WorkflowResult:
        async with self._database.tx() as tx:
            change: Final = await _lock(tx, request, "pending")
            if change is None:
                return WorkflowConflict.STATE_OR_REVISION
            if _is_self_review(change, decision):
                return WorkflowConflict.SELF_REVIEW
            state: Final = await _transition(
                tx,
                request,
                "rejected",
                request.revision,
                actor_id=decision.user_id,
                note=decision.note,
            )
            await _event(tx, request, "rejected")
            return state

    async def approve(self, request: RequestRef, decision: ReviewDecision, apply: _ApplyReviewed) -> WorkflowResult:
        """Apply the locked revision and commit its decision and event together.

        The adapter rechecks authority and the live target before writing through
        this transaction. Only an adapter's determinate base conflict marks it stale.
        """
        try:
            async with self._database.tx() as tx:
                change: Final = await _lock(tx, request, "pending")
                if change is None:
                    return WorkflowConflict.STATE_OR_REVISION
                if _is_self_review(change, decision):
                    return WorkflowConflict.SELF_REVIEW
                applied: Final = await apply(tx, change)
                if isinstance(applied, StaleReviewedBase):
                    raise _RollbackStaleApproval
                if change.resource_id is not None and applied.resource_id != change.resource_id:
                    raise ValueError("Applied resource did not match the reviewed target")
                state: Final = await _transition(
                    tx,
                    request,
                    "applied",
                    request.revision,
                    actor_id=decision.user_id,
                    note=decision.note,
                    applied=applied,
                )
                await _event(tx, request, "applied")
                return state
        except _RollbackStaleApproval:
            async with self._database.tx() as tx:
                if await _lock(tx, request, "pending") is None:
                    return WorkflowConflict.STATE_OR_REVISION
                return await _transition(tx, request, "stale", request.revision)
