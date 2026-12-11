from collections.abc import Awaitable, Callable, Mapping, Sequence
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Final, Literal, Protocol, TypeAlias
from uuid import uuid4

from pydantic import JsonValue, TypeAdapter

from litellm.litellm_core_utils.safe_json_dumps import safe_dumps
from litellm.proxy._types import LiteLLM_TeamTable, LitellmUserRoles, UserAPIKeyAuth
from litellm.proxy.change_requests.types import (
    Proposal,
    ProposalStatus,
    ProposeRequest,
    Refusal,
    SnapshotConfig,
    ToDeploy,
)
from litellm.proxy.change_requests.versions import DeployFailed, Version
from litellm.proxy.management.teams.authz import is_team_member
from litellm.proxy.utils import PrismaClient
from litellm.repositories.table_repositories import ResourceVersionRepository
from litellm.types.proxy.auth.user_api_key_auth import user_api_key_has_admin_view

if TYPE_CHECKING:
    from prisma.models import LiteLLM_ResourceVersion as VersionRow


_VIEW_ONLY_ROLES: Final = frozenset((LitellmUserRoles.INTERNAL_USER_VIEW_ONLY, LitellmUserRoles.PROXY_ADMIN_VIEW_ONLY))


class GovernedResource(Protocol):
    async def read(self, caller: UserAPIKeyAuth, resource_id: str, /) -> Version | Refusal: ...

    async def validate(
        self, resource_id: str, live: Version | None, change: Mapping[str, JsonValue], request_base_url: str, /
    ) -> SnapshotConfig | Refusal: ...

    async def deploy(self, by: str, change: ToDeploy, /) -> Refusal | None: ...

    def redact(
        self, resource_id: str, config: SnapshotConfig, /, *, is_admin: bool, request_base_url: str
    ) -> SnapshotConfig: ...


TeamLookup: TypeAlias = Callable[[str], Awaitable[LiteLLM_TeamTable | None]]
_PAGE: Final = 100
_JSON_OBJECT: Final = TypeAdapter(dict[str, JsonValue])


class ChangeRequests:
    def __init__(
        self, prisma_client: PrismaClient, resources: Mapping[str, GovernedResource], team_lookup: TeamLookup
    ) -> None:
        self._versions: Final = ResourceVersionRepository(prisma_client, use_writer=True).table
        self._resources: Final = resources
        self._team_lookup: Final = team_lookup

    async def propose(
        self, caller: UserAPIKeyAuth, request: ProposeRequest, request_base_url: str
    ) -> Proposal | Refusal:
        if caller.user_role in _VIEW_ONLY_ROLES:
            return Refusal(status_code=403, detail="A view-only user cannot propose a change")
        if caller.user_id is None or caller.team_id is None:
            return Refusal(status_code=403, detail="Proposing a change needs a key that belongs to a user on a team")
        team: Final = await self._team_lookup(caller.team_id)
        if team is None or not is_team_member(caller, team):
            return Refusal(status_code=403, detail="Proposing a change needs a key whose user is on the key's team")
        resource: Final = self._resources[request.resource_type]
        live: Final = None if request.resource_id is None else await resource.read(caller, request.resource_id)
        if isinstance(live, Refusal):
            return live
        if request.change is None and live is None:
            return Refusal(status_code=400, detail="A create needs a change")
        resource_id: Final = request.resource_id or str(uuid4())
        config: Final = (
            None
            if request.change is None
            else await resource.validate(resource_id, live, request.change, request_base_url)
        )
        if isinstance(config, Refusal):
            return config
        row: Final = await self._versions.create(
            data={
                "resource_type": request.resource_type,
                "resource_id": resource_id,
                "made_from": 0 if live is None else live.number,
                "status": "proposed",
                "team_id": caller.team_id,
                "created_by": caller.user_id,
                **({} if config is None else {"config": safe_dumps(config)}),
            }
        )
        return (await self._shown(caller, (row,), request_base_url))[0]

    async def withdraw(self, caller: UserAPIKeyAuth, proposal_id: str, request_base_url: str) -> Proposal | Refusal:
        if caller.user_role in _VIEW_ONLY_ROLES:
            return Refusal(status_code=403, detail="A view-only user cannot withdraw a change")
        row: Final = await self._proposal_row(proposal_id)
        if row is None or row.created_by != caller.user_id:
            return _not_found(proposal_id)
        return await self._decide(caller, row, "withdrawn", None, request_base_url)

    async def reject(
        self, caller: UserAPIKeyAuth, proposal_id: str, note: str | None, request_base_url: str
    ) -> Proposal | Refusal:
        row: Final = await self._decidable(caller, proposal_id)
        if isinstance(row, Refusal):
            return row
        return await self._decide(caller, row, "rejected", note, request_base_url)

    async def deploy(self, caller: UserAPIKeyAuth, proposal_id: str, request_base_url: str) -> Proposal | Refusal:
        row: Final = await self._decidable(caller, proposal_id)
        if isinstance(row, Refusal):
            return row
        if row.status != "proposed":
            return Refusal(status_code=409, detail=f"Change request {row.id} is already decided")
        config: Final = None if row.config is None else _JSON_OBJECT.validate_python(row.config)
        change: Final = ToDeploy(row.id, row.resource_id, config, row.team_id)
        try:
            refusal: Final = await self._resources[row.resource_type].deploy(caller.user_id or "unknown", change)
        except DeployFailed as failed:
            return failed.refusal
        if refusal is not None:
            return refusal
        return await self.get(caller, row.id, request_base_url)

    async def get(self, caller: UserAPIKeyAuth, proposal_id: str, request_base_url: str) -> Proposal | Refusal:
        row: Final = await self._proposal_row(proposal_id)
        if row is None or not (user_api_key_has_admin_view(caller) or row.created_by == caller.user_id):
            return _not_found(proposal_id)
        return (await self._shown(caller, (row,), request_base_url))[0]

    async def list(
        self, caller: UserAPIKeyAuth, status: ProposalStatus | None, request_base_url: str
    ) -> Sequence[Proposal]:
        rows: Final = await self._versions.find_many(
            where={
                "team_id": {"not": None},
                **({} if user_api_key_has_admin_view(caller) else {"created_by": caller.user_id or ""}),
                **({} if status is None else {"status": status}),
            },
            order={"created_at": "desc"},
            take=_PAGE,
        )
        return await self._shown(caller, rows, request_base_url)

    async def _decidable(self, caller: UserAPIKeyAuth, proposal_id: str) -> "VersionRow | Refusal":
        if caller.user_role != LitellmUserRoles.PROXY_ADMIN:
            return Refusal(status_code=403, detail="Only a proxy admin can decide a change request")
        row: Final = await self._proposal_row(proposal_id)
        if row is None:
            return _not_found(proposal_id)
        if row.created_by == caller.user_id:
            return Refusal(status_code=403, detail="A change request is decided by someone other than its proposer")
        return row

    async def _proposal_row(self, proposal_id: str) -> "VersionRow | None":
        row: Final = await self._versions.find_unique(where={"id": proposal_id})
        return row if row is not None and row.team_id is not None else None

    async def _decide(
        self,
        caller: UserAPIKeyAuth,
        row: "VersionRow",
        status: Literal["withdrawn", "rejected"],
        note: str | None,
        request_base_url: str,
    ) -> Proposal | Refusal:
        decided: Final = await self._versions.update_many(
            where={"id": row.id, "status": "proposed"},
            data={
                "status": status,
                "decided_by": caller.user_id or "unknown",
                "decided_at": datetime.now(timezone.utc),
                "note": note,
            },
        )
        if decided == 0:
            return Refusal(status_code=409, detail=f"Change request {row.id} is already decided")
        return await self.get(caller, row.id, request_base_url)

    async def _shown(
        self, caller: UserAPIKeyAuth, rows: Sequence["VersionRow"], request_base_url: str
    ) -> Sequence[Proposal]:
        live: Final = await self._live_versions(rows)
        is_admin: Final = caller.user_role == LitellmUserRoles.PROXY_ADMIN
        return tuple(
            Proposal(
                id=row.id,
                resource_type=row.resource_type,
                resource_id=row.resource_id,
                made_from=row.made_from,
                out_of_date=row.status == "proposed"
                and live.get((row.resource_type, row.resource_id), 0) > row.made_from,
                status=row.status,  # pyright: ignore[reportArgumentType]  # the table's CHECK and writers keep status to these four values
                version=row.version,
                config=self._redacted(row, is_admin, request_base_url),
                team_id=row.team_id,
                created_by=row.created_by,
                decided_by=row.decided_by,
                note=row.note,
                created_at=row.created_at,
                decided_at=row.decided_at,
            )
            for row in rows
        )

    def _redacted(self, row: "VersionRow", is_admin: bool, request_base_url: str) -> SnapshotConfig | None:
        if row.config is None:
            return None
        return self._resources[row.resource_type].redact(
            row.resource_id,
            _JSON_OBJECT.validate_python(row.config),
            is_admin=is_admin,
            request_base_url=request_base_url,
        )

    async def _live_versions(self, rows: Sequence["VersionRow"]) -> Mapping[tuple[str, str], int]:
        deployed: Final = await self._versions.find_many(
            # bounded-ok: _shown receives one row or a list page capped at _PAGE (100).
            where={"status": "deployed", "resource_id": {"in": list({row.resource_id for row in rows})}},
            order={"version": "desc"},
            distinct=("resource_type", "resource_id"),
        )
        return {(row.resource_type, row.resource_id): row.version or 0 for row in deployed}


def _not_found(proposal_id: str) -> Refusal:
    return Refusal(status_code=404, detail=f"Change request {proposal_id} not found")
