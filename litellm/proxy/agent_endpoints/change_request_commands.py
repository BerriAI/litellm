from __future__ import annotations

import uuid
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Annotated, Final, Literal

from pydantic import BaseModel, ConfigDict, Field, StrictBool, StrictStr, TypeAdapter

from litellm.proxy.a2a.agent_card import merge_agent_card
from litellm.proxy.agent_endpoints.agent_registry import global_agent_registry
from litellm.proxy.agent_endpoints.agent_revision import (
    ManagedAgentSnapshot,
    Refused,
    canonical_json_bytes,
    check_proposal_size,
)
from litellm.proxy.agent_endpoints.change_request_grants import team_for_agent
from litellm.proxy.agent_endpoints.change_request_reads import (
    FORBIDDEN,
    NOT_FOUND,
    Actor,
    Version,
    current,
    historical,
    read_config,
    visible,
)
from litellm.proxy.agent_endpoints.proposal_config import prepare_create, prepare_edit, retained_secrets
from litellm.proxy.agent_endpoints.revision_policy import check_destinations
from litellm.proxy.agent_endpoints.revision_review import prepare_restore
from litellm.proxy.agent_endpoints.revision_shape import PROPOSAL_KINDS, RevisionRow
from litellm.proxy.agent_endpoints.store_transaction import normalize_snapshot
from litellm.proxy.agent_endpoints.team_grant_planner import TeamGrantFacts
from litellm.proxy.agent_endpoints.versioned_agent_store import stale

if TYPE_CHECKING:
    from litellm.proxy.db.prisma_client import PrismaTransaction

ALREADY_DECIDED: Final = Refused(409, "already_decided", "This proposal has already been decided. Reload it.")
REVIEW_REQUIRED: Final = Refused(
    409, "review_required", "The reviewed configuration is no longer valid. Review it again."
)
_WRONG_ACTOR: Final = Refused(
    403, "wrong_actor", "Only the author can withdraw. A different full proxy admin must review."
)
_JSON: Final = TypeAdapter(dict[str, object])


class Submit(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)
    resource_type: Literal["agent"]
    team_id: Annotated[StrictStr, Field(min_length=1)]
    resource_id: Annotated[StrictStr, Field(min_length=1)] | None = None
    made_from: Version | None = None
    change: Mapping[str, object] = Field(repr=False)

    def validate_intent(self) -> Refused | None:
        if not self.team_id.strip():
            return Refused(400, "invalid_field", "Select a team.", "team_id")
        if "resource_id" in self.model_fields_set and not (self.resource_id and self.resource_id.strip()):
            return Refused(400, "invalid_field", "Select an agent.", "resource_id")
        if self.resource_id is None and "made_from" in self.model_fields_set:
            return Refused(400, "invalid_field", "Creates have no base version.", "made_from")
        if self.resource_id is not None and self.made_from is None:
            return Refused(400, "invalid_field", "Specify the version you reviewed.", "made_from")
        return None


class Decision(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)
    deploy: StrictBool
    note: Annotated[StrictStr, Field(max_length=2000)] | None = None

    def validate_note(self) -> Refused | None:
        explicit_null: Final = "note" in self.model_fields_set and self.note is None
        if explicit_null or (not self.deploy and not (self.note or "").strip()):
            return Refused(400, "invalid_note", "Enter a reason for rejection.", "note")
        return None


class Restore(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)
    version: Version
    expected_version: Version


@dataclass(frozen=True, slots=True)
class Prepared:
    resource_id: str
    expected_version: int | None
    base: ManagedAgentSnapshot | None = field(repr=False)
    candidate: ManagedAgentSnapshot = field(repr=False)
    team: TeamGrantFacts | None = field(repr=False, default=None)


@dataclass(frozen=True, slots=True)
class Proposal:
    request: Submit
    proxy_base: str
    reserved_id: str = field(default_factory=lambda: str(uuid.uuid4()))

    def _create(self) -> ManagedAgentSnapshot | Refused:
        new: Final = prepare_create(self.request.change)
        if isinstance(new, Refused):
            return new
        card: Final = _JSON.validate_json(canonical_json_bytes(new))["agent_card_params"]
        fronted: Final = (
            merge_agent_card(
                _JSON.validate_python(card),
                proxy_url=f"{self.proxy_base}/a2a/{self.reserved_id}",
                proxy_base_url=self.proxy_base,
                name=new.agent_name if not new.agent_card_params or not new.agent_card_params.get("name") else None,
            )
            if card
            else {}
        )
        snapshot: Final = ManagedAgentSnapshot.from_mapping(
            {
                "agent_name": new.agent_name,
                "agent_card_params": fronted,
                "litellm_params": new.litellm_params or {},
                "static_headers": new.static_headers,
                "extra_headers": new.extra_headers,
            }
        )
        return normalize_snapshot(snapshot)

    async def prepare(self, tx: PrismaTransaction, actor: Actor, *, lock: bool) -> Prepared | Refused:
        target: Final = self.request.resource_id or self.reserved_id
        team: Final = await team_for_agent(
            tx, self.request.team_id, None, actor.user_id, target, create=self.request.resource_id is None
        )
        if isinstance(team, Refused):
            return team
        live: Final = await current(tx, target, lock=lock) if self.request.resource_id else None
        if self.request.resource_id and not live:
            configured: Final = global_agent_registry.get_agent_by_id(target)
            if configured is not None and configured.agent_name not in global_agent_registry.db_agent_names:
                return Refused(400, "read_only_agent", "Edit this agent in the proxy configuration.", "resource_id")
            return NOT_FOUND
        if live and live.version != self.request.made_from:
            return stale(live.version)
        snapshot: Final = prepare_edit(live.snapshot, self.request.change) if live else self._create()
        if isinstance(snapshot, Refused):
            return snapshot
        candidate: Final = normalize_snapshot(snapshot)
        return check_proposal_size(candidate) or Prepared(
            target, self.request.made_from, live.snapshot if live else None, candidate, team
        )


@dataclass(frozen=True, slots=True)
class Resolve:
    revision_id: str
    decision: Decision | None

    async def pending(self, tx: PrismaTransaction, actor: Actor, *, lock: bool) -> RevisionRow | Refused:
        row: Final = await visible(tx, actor, self.revision_id, lock=lock)
        if isinstance(row, Refused) or row.kind not in PROPOSAL_KINDS:
            return NOT_FOUND
        owner: Final = actor.user_id == row.created_by
        permitted: Final = owner if self.decision is None else actor.admin and not owner
        if not permitted:
            return _WRONG_ACTOR
        return row if row.status == "proposed" else ALREADY_DECIDED

    async def prepare(self, tx: PrismaTransaction, actor: Actor, *, lock: bool) -> Prepared | Refused:
        row: Final = await self.pending(tx, actor, lock=lock)
        if isinstance(row, Refused):
            return row
        if not self.decision or not self.decision.deploy:
            return FORBIDDEN
        if row.team_id is None or row.team_generation is None:
            return FORBIDDEN
        live: Final = await current(tx, row.resource_id)
        if row.made_from is not None and not live:
            return stale(None)
        if live is not None and row.made_from != live.version:
            return stale(live.version)
        team: Final = await team_for_agent(
            tx, row.team_id, row.team_generation, row.created_by, row.resource_id, create=live is None
        )
        if isinstance(team, Refused):
            return team
        base: Final = live.snapshot if live else None
        candidate: Final = read_config(row)
        error: Final = check_destinations(base, candidate, carries_secrets=retained_secrets(base, candidate))
        if error is not None:
            return replace(REVIEW_REQUIRED, field=error.field)
        return Prepared(row.resource_id, row.made_from, base, candidate, team)


@dataclass(frozen=True, slots=True)
class Rollback:
    agent_id: str
    request: Restore

    async def prepare(self, tx: PrismaTransaction, actor: Actor, *, lock: bool) -> Prepared | Refused:
        if not actor.admin:
            return NOT_FOUND
        live: Final = await current(tx, self.agent_id, lock=lock)
        if live is None:
            return stale(None) if lock else NOT_FOUND
        if live.version != self.request.expected_version:
            return stale(live.version)
        invalid: Final = Refused(409, "invalid_source", "Select an earlier deployed configuration.", "version")
        if self.request.version >= live.version:
            return invalid
        source: Final = await historical(tx, self.agent_id, self.request.version)
        if isinstance(source, Refused):
            return source
        if source.kind == "delete":
            return invalid
        restored: Final = prepare_restore(live.snapshot, read_config(source))
        if isinstance(restored, Refused):
            return restored
        return Prepared(self.agent_id, self.request.expected_version, live.snapshot, normalize_snapshot(restored))
