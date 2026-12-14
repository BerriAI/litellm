import json
import math
import re
from collections.abc import Awaitable, Callable, Iterator, Mapping, Sequence
from datetime import datetime, timezone
from functools import wraps
from typing import TYPE_CHECKING, Final, Literal, ParamSpec, Protocol, TypeAlias, TypeVar
from uuid import uuid4

from pydantic import JsonValue, TypeAdapter
from typing_extensions import ReadOnly, TypedDict

from litellm.constants import REDACTED_BY_LITELM_STRING
from litellm.proxy._types import UI_TEAM_ID, LiteLLM_TeamTable, LitellmUserRoles, UserAPIKeyAuth
from litellm.proxy.change_requests.agent_config import NEW_AGENT_CONFIG, hidden_agent_changes
from litellm.proxy.change_requests.agent_grant import LOCK_PROPOSING_TEAM
from litellm.proxy.change_requests.types import (
    Proposal,
    ProposalStatus,
    ProposeRequest,
    Refusal,
    RollbackRequest,
    SnapshotConfig,
    ToDeploy,
)
from litellm.proxy.change_requests.versions import VERSION_FIELDS, DeployFailed, Version
from litellm.proxy.management.teams.authz import is_team_admin, is_team_member
from litellm.proxy.utils import PrismaClient
from litellm.repositories.table_repositories import ResourceVersionRepository
from litellm.types.proxy.auth.user_api_key_auth import user_api_key_has_admin_view

if TYPE_CHECKING:
    from prisma.models import LiteLLM_ResourceVersion as VersionRow


_VIEW_ONLY_ROLES: Final = frozenset((LitellmUserRoles.INTERNAL_USER_VIEW_ONLY, LitellmUserRoles.PROXY_ADMIN_VIEW_ONLY))


class GovernedResource(Protocol):
    async def read(self, caller: UserAPIKeyAuth, resource_id: str, /) -> Version | Refusal: ...

    async def retry_targets(
        self, caller: UserAPIKeyAuth, resource_ids: Sequence[str], /
    ) -> Mapping[str, tuple[str, int]]: ...

    async def review_versions(self, resource_ids: Sequence[str], /) -> Mapping[str, Version]: ...

    async def validate(
        self, resource_id: str, live: Version | None, change: Mapping[str, JsonValue], request_base_url: str, /
    ) -> SnapshotConfig | Refusal: ...

    async def deploy(self, by: str, change: ToDeploy, /) -> SnapshotConfig | Refusal | None:
        """Return the written snapshot, or None for a delete."""
        ...

    async def rollback(
        self, by: str, resource_id: str, config: SnapshotConfig, source_version: int, /
    ) -> "VersionRow | Refusal": ...

    def redact(
        self, resource_id: str, config: SnapshotConfig, /, *, is_admin: bool, request_base_url: str
    ) -> SnapshotConfig: ...


class _VersionGroup(TypedDict):
    resource_type: ReadOnly[str]
    resource_id: ReadOnly[str]
    _max: ReadOnly[Mapping[str, int | None]]


TeamLookup: TypeAlias = Callable[[str], Awaitable[LiteLLM_TeamTable | None]]
_VERSION_GROUPS: Final = TypeAdapter(list[_VersionGroup])
_PAGE: Final = 100
_JSON_OBJECT: Final = TypeAdapter(dict[str, JsonValue])
_T = TypeVar("_T")
_P = ParamSpec("_P")
_BUSY: Final = Refusal(status_code=503, detail="The change request database is busy")
_TOO_DEEP: Final = Refusal(status_code=400, detail="The proposed configuration is nested too deeply")
_UNKNOWN_FORMAT: Final = Refusal(status_code=409, detail="This release cannot read the snapshot format")
_INVALID_TEXT: Final = re.compile(r"[\x00\ud800-\udfff]")
_INVALID_NOTE: Final = Refusal(status_code=400, detail="A note must contain valid Unicode without NUL characters")


def _refuse_when_busy(operation: Callable[_P, Awaitable[_T]]) -> Callable[_P, Awaitable[_T | Refusal]]:
    @wraps(operation)
    async def run(*args: _P.args, **kwargs: _P.kwargs) -> _T | Refusal:  # kwargs-ok: preserves each method's ParamSpec
        from prisma.errors import DataError

        try:
            return await operation(*args, **kwargs)
        except DataError as error:
            from litellm.proxy.db.exception_handler import PrismaDBExceptionHandler

            if not PrismaDBExceptionHandler.is_lock_timeout_error(error):
                raise
            return _BUSY

    return run


async def _write(operation: Awaitable[_T]) -> _T | Refusal:
    from prisma.errors import DataError

    try:
        return await operation
    except DataError as error:
        from litellm.proxy.db.exception_handler import PrismaDBExceptionHandler

        if "Underlying error: recursion limit exceeded at line " in str(error):
            return _TOO_DEEP
        if PrismaDBExceptionHandler.postgres_sqlstate(error) != "25006":
            raise
        return Refusal(status_code=503, detail="The change request database is read-only")


class ChangeRequests:
    def __init__(
        self,
        prisma_client: PrismaClient,
        resources: Mapping[str, GovernedResource],
        team_lookup: TeamLookup,
        team_admins_approve: bool = False,
    ) -> None:
        self._versions: Final = ResourceVersionRepository(prisma_client, use_writer=True).table
        self._db: Final = prisma_client.writer_db
        self._resources: Final = resources
        self._team_lookup: Final = team_lookup
        self._team_admins_approve: Final = team_admins_approve

    @_refuse_when_busy
    async def propose(
        self, caller: UserAPIKeyAuth, request: ProposeRequest, request_base_url: str
    ) -> Proposal | Refusal:
        if caller.user_role in _VIEW_ONLY_ROLES:
            return Refusal(status_code=403, detail="A view-only user cannot propose a change")
        team_id: Final = request.team_id or caller.team_id
        if caller.user_id is None or team_id is None:
            return Refusal(status_code=403, detail="Proposing a change needs a key that belongs to a user on a team")
        can_select_team: Final = caller.team_id == UI_TEAM_ID or (
            caller.team_id is None and caller.impersonated_by is not None
        )
        if not can_select_team and caller.team_id != team_id:
            return Refusal(status_code=403, detail="A key can only propose for its own team")
        if team_id == UI_TEAM_ID or _INVALID_TEXT.search(team_id):
            return Refusal(status_code=400, detail="Pick a team to propose for")
        team: Final = await self._team_lookup(team_id)
        if team is None and not can_select_team:
            return Refusal(status_code=400, detail="Pick a team to propose for")
        if team is None or not is_team_member(caller, team):
            return Refusal(status_code=403, detail="Proposing a change needs a key whose user is on the team")
        if request.resource_id is not None and _INVALID_TEXT.search(request.resource_id):
            return Refusal(status_code=404, detail="Resource not found")
        resource: Final = self._resources[request.resource_type]
        proposer: Final = caller.model_copy(update={"team_id": team_id})
        live: Final = None if request.resource_id is None else await resource.read(proposer, request.resource_id)
        if isinstance(live, Refusal):
            return live
        invalid: Final = _validate_change(request, live)
        if invalid is not None:
            return invalid
        resource_id: Final = request.resource_id or str(uuid4())
        config: Final = (
            None
            if request.change is None
            else await resource.validate(resource_id, live, request.change, request_base_url)
        )
        if isinstance(config, Refusal):
            return config
        from prisma.models import LiteLLM_ResourceVersion

        # Prisma's JSON decoder allows 127 containers. A saved edit can retain a deeper, already readable row.
        depth: Final = _depth(config) if config is not None else 0
        if depth > 127 and (live is None or depth > _depth(live.config)):
            return _TOO_DEEP
        rows: Final = await _write(
            self._db.query_raw(
                """
                INSERT INTO "LiteLLM_ResourceVersion"
                    (id, resource_type, resource_id, made_from, from_proposal, status, team_id, review_team_id,
                     created_by, config, created_at)
                SELECT $1, $2, $3, $4::integer, TRUE, 'proposed', $5, CASE WHEN $4 IS NULL THEN $5 END, $6,
                       $7::text::jsonb, now() AT TIME ZONE 'UTC'
                WHERE $4 IS NOT NULL OR EXISTS (
                    SELECT 1 FROM "LiteLLM_TeamTable" WHERE team_id = $5
                    AND members_with_roles @> jsonb_build_array(jsonb_build_object('user_id', $6::text))
                    FOR SHARE
                )
                RETURNING """
                + VERSION_FIELDS,
                str(uuid4()),
                request.resource_type,
                resource_id,
                None if live is None else live.number,
                team_id,
                caller.user_id,
                None if config is None else json.dumps(config),
            )
        )
        if isinstance(rows, Refusal):
            return rows
        if not rows:
            return Refusal(status_code=409, detail="The proposing team or its membership changed")
        return self._proposal(caller, LiteLLM_ResourceVersion.model_validate(rows[0]), False, request_base_url)

    @_refuse_when_busy
    async def withdraw(self, caller: UserAPIKeyAuth, proposal_id: str, request_base_url: str) -> Proposal | Refusal:
        if caller.user_role in _VIEW_ONLY_ROLES:
            return Refusal(status_code=403, detail="A view-only user cannot withdraw a change")
        row: Final = await self._proposal_row(proposal_id)
        if row is None or row.created_by != caller.user_id:
            return _not_found(proposal_id)
        return await self._decide(caller, row, "withdrawn", None, request_base_url)

    @_refuse_when_busy
    async def reject(
        self, caller: UserAPIKeyAuth, proposal_id: str, note: str | None, request_base_url: str
    ) -> Proposal | Refusal:
        row: Final = await self._decidable(caller, proposal_id)
        if isinstance(row, Refusal):
            return row
        return await self._decide(caller, row, "rejected", note, request_base_url)

    @_refuse_when_busy
    async def deploy(
        self, caller: UserAPIKeyAuth, proposal_id: str, request_base_url: str, note: str | None = None
    ) -> Proposal | Refusal:
        row: Final = await self._decidable(caller, proposal_id)
        if isinstance(row, Refusal):
            return row
        if note is not None and _INVALID_TEXT.search(note):
            return _INVALID_NOTE
        if row.schema_version != 1:
            return _UNKNOWN_FORMAT
        config: Final = None if row.config is None else _JSON_OBJECT.validate_python(row.config)
        by: Final = caller.user_id or "unknown"
        team_reviewer: Final = None if caller.user_role == LitellmUserRoles.PROXY_ADMIN else by
        destination: Final = _review_url(config) if config is not None and row.resource_type == "agent" else None
        if team_reviewer is not None and destination == REDACTED_BY_LITELM_STRING:
            return Refusal(status_code=403, detail="Only a proxy admin can deploy an agent with a redacted destination")
        change: Final = ToDeploy(
            row.id,
            row.resource_id,
            config,
            row.team_id,
            row.made_from is None,
            note,
            _decision_time(),
            team_reviewer=team_reviewer,
        )
        try:
            written: Final = await _write(self._resources[row.resource_type].deploy(by, change))
        except DeployFailed as failed:
            return Refusal(status_code=failed.status_code, detail=str(failed))
        if isinstance(written, Refusal):
            return written
        # The guarded write only lands the next version. A read after commit can fail independently.
        deployed: Final = row.model_copy(
            update={
                "status": "deployed",
                "version": (row.made_from or 0) + 1,
                "config": written,
                "decided_by": by,
                "decided_at": change.decided_at,
                "note": row.note if note is None else note,
            }
        )
        return self._proposal(caller, deployed, False, request_base_url)

    @_refuse_when_busy
    async def history(
        self, caller: UserAPIKeyAuth, resource_id: str, request_base_url: str, *, before_version: int | None = None
    ) -> Sequence[Proposal] | Refusal:
        if caller.user_role != LitellmUserRoles.PROXY_ADMIN:
            return _admin_only("read a resource's history")
        rows: Final = await self._deployed_versions("agent", resource_id, before_version=before_version)
        return await self._shown(caller, rows, request_base_url)

    async def _deployed_versions(
        self, resource_type: str, resource_id: str, version: int | None = None, *, before_version: int | None = None
    ) -> Sequence["VersionRow"]:
        from prisma.models import LiteLLM_ResourceVersion

        if _INVALID_TEXT.search(resource_id):
            return ()

        rows: Final = await self._db.query_raw(
            f"""SELECT {VERSION_FIELDS}
            FROM "LiteLLM_ResourceVersion"
            WHERE resource_type = $1 AND resource_id = $2 AND status = 'deployed'
              AND ($3::integer IS NULL OR version = $3)
              AND version < COALESCE($4::bigint, 2147483648)
            ORDER BY version DESC
            LIMIT $5
            """,
            resource_type,
            resource_id,
            version,
            before_version,
            _PAGE,
        )
        return tuple(LiteLLM_ResourceVersion.model_validate(row) for row in reversed(rows))

    @_refuse_when_busy
    async def rollback(
        self, caller: UserAPIKeyAuth, request: RollbackRequest, request_base_url: str
    ) -> Proposal | Refusal:
        if caller.user_role != LitellmUserRoles.PROXY_ADMIN:
            return _admin_only("roll back a resource")
        if _INVALID_TEXT.search(request.resource_id):
            return Refusal(status_code=404, detail="Resource not found")
        missing: Final = Refusal(
            status_code=404, detail=f"Version {request.version} of {request.resource_id} not found"
        )
        if not 0 <= request.version < 2**31:
            return missing
        targets: Final = await self._deployed_versions(request.resource_type, request.resource_id, request.version)
        if not targets:
            return missing
        target: Final = targets[0]
        if target.schema_version != 1:
            return _UNKNOWN_FORMAT
        if target.config is None:
            return Refusal(status_code=400, detail=f"Version {request.version} deleted the resource")
        try:
            restored: Final = await _write(
                self._resources[request.resource_type].rollback(
                    caller.user_id or "unknown",
                    request.resource_id,
                    _JSON_OBJECT.validate_python(target.config),
                    request.version,
                )
            )
        except DeployFailed as failed:
            return Refusal(status_code=failed.status_code, detail=str(failed))
        if isinstance(restored, Refusal):
            return restored
        return self._proposal(caller, restored, False, request_base_url)

    @_refuse_when_busy
    async def get(self, caller: UserAPIKeyAuth, proposal_id: str, request_base_url: str) -> Proposal | Refusal:
        rows: Final = await self._visible_rows(caller, proposal_id=proposal_id)
        if not rows:
            return _not_found(proposal_id)
        return (await self._shown(caller, rows, request_base_url))[0]

    async def list(
        self, caller: UserAPIKeyAuth, status: ProposalStatus | None, request_base_url: str, *, mine: bool = False
    ) -> Sequence[Proposal]:
        result: Final = await self._list(caller, status, request_base_url, mine=mine)
        if isinstance(result, Refusal):
            from fastapi import HTTPException

            raise HTTPException(status_code=result.status_code, detail=result.detail)
        return result

    @_refuse_when_busy
    async def _list(
        self, caller: UserAPIKeyAuth, status: ProposalStatus | None, request_base_url: str, *, mine: bool = False
    ) -> Sequence[Proposal]:
        rows: Final = await self._visible_rows(caller, status=status, mine=mine)
        shown: Final = await self._shown(caller, rows, request_base_url, mine=mine)
        if status is None and caller.team_id == UI_TEAM_ID and caller.user_role == LitellmUserRoles.INTERNAL_USER:
            return await self._with_retry_targets(caller, shown)
        return shown

    async def _admin_review(
        self,
        caller: UserAPIKeyAuth,
        rows: Sequence["VersionRow"],
        shown: Sequence[Proposal],
        request_base_url: str,
    ) -> Sequence[Proposal]:
        # The worker serving the dashboard's agent list can still have the previous version.
        ids: Final = tuple(
            {
                item.resource_id
                for item in shown
                if item.status == "proposed" and item.resource_type == "agent" and not item.is_create
            }
        )
        resource: Final = self._resources["agent"]
        current: Final[Mapping[str, Version]] = await resource.review_versions(ids) if ids else {}
        is_admin: Final = caller.user_role == LitellmUserRoles.PROXY_ADMIN

        def review(item: Proposal, row: "VersionRow") -> Proposal:
            if item.status != "proposed" or item.resource_type != "agent" or row.schema_version != 1:
                return item
            proposed: Final = None if row.config is None else _JSON_OBJECT.validate_python(row.config)
            if item.is_create and proposed is not None:
                return item.model_copy(update={"hidden_changes": hidden_agent_changes(proposed, NEW_AGENT_CONFIG)})
            live: Final = current.get(item.resource_id)
            if live is None:
                return item
            config: Final = resource.redact(
                item.resource_id, live.config, is_admin=is_admin, request_base_url=request_base_url
            )
            return item.model_copy(
                update={
                    "live_config": config or None,
                    "hidden_changes": hidden_agent_changes(proposed, live.config) if proposed is not None else (),
                    "out_of_date": item.out_of_date or live.number != item.made_from,
                }
            )

        return tuple(review(item, row) for item, row in zip(shown, rows, strict=True))

    async def _with_retry_targets(self, caller: UserAPIKeyAuth, shown: Sequence[Proposal]) -> Sequence[Proposal]:
        candidates: Final = tuple(
            item
            for item in shown
            if item.resource_type == "agent"
            and item.created_by == caller.user_id
            and not item.is_create
            and (item.out_of_date or item.status in ("withdrawn", "rejected"))
        )
        if not candidates:
            return shown
        ids: Final = tuple({item.resource_id for item in candidates})
        live: Final = await self._resources["agent"].retry_targets(caller, ids)
        targets: Final = {item.id: live[item.resource_id] for item in candidates if item.resource_id in live}

        def with_target(item: Proposal) -> Proposal:
            if item.id not in targets:
                return item
            name, version = targets[item.id]
            return item.model_copy(
                update={
                    "live_config": {"agent_name": name},
                    "out_of_date": item.out_of_date or version != item.made_from,
                }
            )

        return tuple(with_target(item) for item in shown)

    async def _decidable(self, caller: UserAPIKeyAuth, proposal_id: str) -> "VersionRow | Refusal":
        is_proxy_admin: Final = caller.user_role == LitellmUserRoles.PROXY_ADMIN
        if caller.user_role in _VIEW_ONLY_ROLES or not (is_proxy_admin or self._team_admins_approve):
            return _admin_only("decide a change request")
        row: Final = await self._proposal_row(proposal_id)
        if row is None:
            return _not_found(proposal_id)
        if row.created_by == caller.user_id:
            return Refusal(status_code=403, detail="A change request is decided by someone other than its proposer")
        current: Final = row if is_proxy_admin else await self._team_admin_decision(caller, row)
        if isinstance(current, Refusal):
            return current
        if current.status != "proposed":
            return Refusal(status_code=409, detail=f"Change request {current.id} is already decided")
        return current

    async def _team_admin_decision(self, caller: UserAPIKeyAuth, row: "VersionRow") -> "VersionRow | Refusal":
        denied: Final = Refusal(
            status_code=403,
            detail="Only a proxy admin can decide a change to an existing resource, and a new one is decided by "
            "an admin of the proposing team",
        )
        if row.made_from is not None or not await self._administers(caller, row.team_id):
            return denied
        # A concurrent decision can land while we check team membership.
        current: Final = await self._visible_rows(caller, proposal_id=row.id)
        return current[0] if current else denied

    async def _administers(self, caller: UserAPIKeyAuth, team_id: str | None) -> bool:
        team: Final = None if team_id is None else await self._team_lookup(team_id)
        return team is not None and is_team_admin(caller, team)

    async def _proposal_row(self, proposal_id: str) -> "VersionRow | None":
        rows: Final = await self._proposal_rows(proposal_id=proposal_id)
        return rows[0] if rows else None

    async def _visible_rows(
        self,
        caller: UserAPIKeyAuth,
        *,
        proposal_id: str | None = None,
        status: ProposalStatus | None = None,
        mine: bool = False,
    ) -> Sequence["VersionRow"]:
        author: Final = None if not mine and user_api_key_has_admin_view(caller) else caller.user_id or ""
        include_team: Final = (
            self._team_admins_approve and not mine and bool(author) and caller.user_role not in _VIEW_ONLY_ROLES
        )
        return await self._proposal_rows(
            proposal_id=proposal_id, status=status, author=author, include_team=include_team
        )

    async def _proposal_rows(
        self,
        *,
        proposal_id: str | None = None,
        status: ProposalStatus | None = None,
        author: str | None = None,
        include_team: bool = False,
    ) -> Sequence["VersionRow"]:
        from prisma.models import LiteLLM_ResourceVersion

        if proposal_id is not None and _INVALID_TEXT.search(proposal_id):
            return ()
        by_id: Final = "id = $1" if proposal_id is not None else "$1::text IS NULL"
        by_status: Final = "status = $2" if status is not None else "$2::text IS NULL"
        audience: Final = _proposal_audience(author, include_team, proposal_id)
        rows: Final = await self._db.query_raw(
            f"""SELECT {VERSION_FIELDS}
            FROM "LiteLLM_ResourceVersion" v
            WHERE from_proposal AND {by_id} AND {by_status} AND {audience}
            ORDER BY created_at DESC, id DESC
            LIMIT $4
            """,
            proposal_id,
            status,
            author,
            _PAGE,
        )
        return tuple(LiteLLM_ResourceVersion.model_validate(row) for row in rows)

    async def _decide(
        self,
        caller: UserAPIKeyAuth,
        row: "VersionRow",
        status: Literal["withdrawn", "rejected"],
        note: str | None,
        request_base_url: str,
    ) -> Proposal | Refusal:
        updated: Final = {
            "status": status,
            "decided_by": caller.user_id or "unknown",
            "decided_at": _decision_time(),
            "note": note,
        }
        if note is not None and _INVALID_TEXT.search(note):
            return _INVALID_NOTE
        team_review: Final = status == "rejected" and caller.user_role != LitellmUserRoles.PROXY_ADMIN
        decision: Final = (
            self._db.execute_raw(
                """UPDATE "LiteLLM_ResourceVersion"
                   SET status = 'rejected', decided_by = $3, decided_at = $4::timestamptz AT TIME ZONE 'UTC', note = $5
                   WHERE id = $2 AND status = 'proposed' AND EXISTS ("""
                + LOCK_PROPOSING_TEAM
                + ")",
                row.team_id,
                row.id,
                caller.user_id,
                updated["decided_at"],
                note,
            )
            if team_review
            else self._versions.update_many(where={"id": row.id, "status": "proposed"}, data=updated)
        )
        decided: Final = await _write(decision)
        if decided == 0 and team_review and not await self._administers(caller, row.team_id):
            return Refusal(status_code=403, detail="The reviewer no longer administers the proposing team")
        if isinstance(decided, Refusal):
            return decided
        if decided == 0:
            return Refusal(status_code=409, detail=f"Change request {row.id} is already decided")
        return self._proposal(caller, row.model_copy(update=updated), False, request_base_url)

    async def _shown(
        self, caller: UserAPIKeyAuth, rows: Sequence["VersionRow"], request_base_url: str, *, mine: bool = False
    ) -> Sequence[Proposal]:
        pending: Final = tuple(row for row in rows if row.status == "proposed")
        live: Final = await self._live_versions(pending)
        team_view: Final = self._team_admins_approve and not user_api_key_has_admin_view(caller)

        def show(row: "VersionRow") -> Proposal:
            item: Final = self._proposal(
                caller,
                row,
                row.status == "proposed" and live.get((row.resource_type, row.resource_id), 0) > (row.made_from or 0),
                request_base_url,
            )
            if not team_view or item.created_by == caller.user_id:
                return item
            if item.status != "proposed" or item.resource_type != "agent" or not item.is_create:
                return item
            if not item.config or row.config is None:
                return item
            return _team_review(item, _JSON_OBJECT.validate_python(row.config))

        shown: Final = tuple(show(row) for row in rows)
        if pending and not mine and user_api_key_has_admin_view(caller):
            return await self._admin_review(caller, rows, shown, request_base_url)
        return shown

    def _proposal(
        self, caller: UserAPIKeyAuth, row: "VersionRow", out_of_date: bool, request_base_url: str
    ) -> Proposal:
        return Proposal(
            id=row.id,
            resource_type=row.resource_type,
            resource_id=row.resource_id,
            made_from=row.made_from or 0,
            is_create=row.made_from is None,
            out_of_date=out_of_date or (row.status == "proposed" and row.schema_version != 1),
            status=row.status,  # pyright: ignore[reportArgumentType]  # the table's CHECK and writers keep status to these four values
            version=row.version,
            restored_from=row.restored_from,
            config=self._redacted(row, caller.user_role == LitellmUserRoles.PROXY_ADMIN, request_base_url),
            team_id=row.team_id,
            created_by=row.created_by,
            decided_by=row.decided_by,
            note=row.note,
            created_at=row.created_at,
            decided_at=row.decided_at,
        )

    def _redacted(self, row: "VersionRow", is_admin: bool, request_base_url: str) -> SnapshotConfig | None:
        if row.schema_version != 1:
            return {}
        if row.config is None:
            return None
        return self._resources[row.resource_type].redact(
            row.resource_id,
            _JSON_OBJECT.validate_python(row.config),
            is_admin=is_admin,
            request_base_url=request_base_url,
        )

    async def _live_versions(self, rows: Sequence["VersionRow"]) -> Mapping[tuple[str, str], int]:
        if not rows:
            return {}
        # A deployed snapshot can exceed Prisma's JSON depth limit. Only read its version.
        deployed: Final = await self._versions.group_by(
            by=["resource_type", "resource_id"],
            # bounded-ok: at most _PAGE (100) pending rows. Deployed history contributes none.
            where={"status": "deployed", "resource_id": {"in": list({row.resource_id for row in rows})}},
            max={"version": True},
        )
        return {
            (group["resource_type"], group["resource_id"]): group["_max"]["version"] or 0
            for group in _VERSION_GROUPS.validate_python(deployed)
        }


def _validate_change(request: ProposeRequest, live: Version | None) -> Refusal | None:
    if request.expected_version is not None:
        if live is None:
            return Refusal(status_code=400, detail="A create cannot specify an expected version")
        if request.expected_version != live.number:
            return Refusal(status_code=409, detail="The agent changed. Reload its settings and revise your proposal.")
    if request.change is None and live is None:
        return Refusal(status_code=400, detail="A create needs a change")
    if request.change is not None and not _storable(request.change):
        return Refusal(
            status_code=400,
            detail="A change must contain valid Unicode without NUL characters and numbers in the supported range",
        )
    return None


def _proposal_audience(author: str | None, include_team: bool, proposal_id: str | None) -> str:
    if author is None:
        return "$3::text IS NULL"
    if not include_team:
        return "created_by = $3"
    # OFFSET 0 keeps the indexed team lookup separate in generic list plans. Detail reads start with the proposal ID.
    team_lookup: Final = "OFFSET 0" if proposal_id is None else ""
    return f"""id IN (
        SELECT id FROM "LiteLLM_ResourceVersion" WHERE created_by = $3 AND from_proposal
        UNION
        SELECT r.id FROM (
            SELECT team_id FROM "LiteLLM_TeamTable"
            WHERE members_with_roles @> jsonb_build_array(jsonb_build_object('user_id', $3::text, 'role', 'admin'))
            {team_lookup}
        ) t JOIN "LiteLLM_ResourceVersion" r
          ON t.team_id = r.review_team_id AND t.team_id = r.team_id
        WHERE r.from_proposal AND r.made_from IS NULL
    )"""


def _review_url(proposed: SnapshotConfig) -> JsonValue:
    card: Final = proposed.get("agent_card_params")
    url: Final = card.get("url") if isinstance(card, dict) else None
    if isinstance(url, str) and any(char in url for char in "@?#"):
        return REDACTED_BY_LITELM_STRING
    return url


def _team_review(item: Proposal, proposed: SnapshotConfig) -> Proposal:
    """Reveal the upstream destination while retaining the non-admin redaction of credentials and interfaces."""
    shown: Final = item.config or {}
    card: Final = shown.get("agent_card_params")
    hidden: Final = hidden_agent_changes(proposed, NEW_AGENT_CONFIG)
    if not isinstance(card, dict):
        return item.model_copy(update={"hidden_changes": hidden})
    destination: Final = {**card, "url": _review_url(proposed)}
    return item.model_copy(
        update={
            "config": {**shown, "agent_card_params": destination},
            "hidden_changes": hidden,
        }
    )


def _decision_time() -> datetime:
    # The column keeps milliseconds, so the response matches a later read.
    now: Final = datetime.now(timezone.utc)
    return now.replace(microsecond=now.microsecond // 1000 * 1000)


def _admin_only(action: str) -> Refusal:
    return Refusal(status_code=403, detail=f"Only a proxy admin can {action}")


def _not_found(proposal_id: str) -> Refusal:
    if _INVALID_TEXT.search(proposal_id):
        return Refusal(status_code=404, detail="Change request not found")
    return Refusal(status_code=404, detail=f"Change request {proposal_id} not found")


def _nodes(root: JsonValue | SnapshotConfig) -> Iterator[tuple[JsonValue | SnapshotConfig, int]]:
    """Walk deeply nested input without recursion. A local stack avoids copying the pending nodes on every visit."""
    pending: Final = [(root, 0)]
    while pending:
        value, depth = pending.pop()
        if isinstance(value, Mapping):
            pending.extend((key, depth + 1) for key in value)
            pending.extend((child, depth + 1) for child in value.values())
        elif isinstance(value, list):
            pending.extend((child, depth + 1) for child in value)
        yield value, depth


def _depth(value: JsonValue | SnapshotConfig) -> int:
    return max((depth + 1 for node, depth in _nodes(value) if isinstance(node, (Mapping, list))), default=0)


def _storable(value: JsonValue | SnapshotConfig) -> bool:
    for node, _ in _nodes(value):
        if isinstance(node, str) and _INVALID_TEXT.search(node):
            return False
        if isinstance(node, float) and not math.isfinite(node):
            return False
        if isinstance(node, int) and not -(2**63) <= node < 2**64:
            return False
    return True
