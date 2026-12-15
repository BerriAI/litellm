import asyncio
import json
from collections.abc import Iterator, Mapping, Sequence
from typing import TYPE_CHECKING, Final, TypeAlias, cast  # noqa: TID251  # AgentCard drops merged keys

from fastapi import HTTPException
from pydantic import BaseModel, ConfigDict, JsonValue, TypeAdapter, ValidationError
from pydantic_core import to_jsonable_python

from litellm.litellm_core_utils.core_helpers import as_str_mapping
from litellm.proxy._types import UserAPIKeyAuth
from litellm.proxy.agent_endpoints.agent_registry import (
    AGENT_INCLUDE,
    AgentDeploy,
    AgentRecord,
    AgentRollback,
    agent_version,
    agents_table,
    check_create_name,
    global_agent_registry,
    parse_agent_litellm_params,
    restore_redacted_litellm_params,
)
from litellm.proxy.agent_endpoints.auth.agent_permission_handler import AgentRequestHandler, accessible_agents
from litellm.proxy.agent_endpoints.endpoints import merged_agent_card, redact_sensitive_agent_fields
from litellm.proxy.change_requests.agent_config import (
    ADMIN_ONLY_FIELDS,
    NEW_AGENT_CONFIG,
    OBJECT_PERMISSION,
    PROPOSABLE_FIELDS,
    JsonPath,
    agent_config,
    apply_change,
    json_leaves,
    same_json,
    unrestored_fields,
    validate_changed_destinations,
)
from litellm.proxy.change_requests.types import Refusal, SnapshotConfig, ToDeploy
from litellm.proxy.change_requests.versions import DeployFailed, Version
from litellm.proxy.common_utils.json_merge_patch import apply_json_merge_patch
from litellm.proxy.utils import PrismaClient, get_custom_url
from litellm.repositories.table_repositories import ResourceVersionRepository
from litellm.types.agents import AgentCard, AgentConfig, AgentResponse, PatchAgentRequest
from litellm.types.proxy.agent_identity import AGENT_IDENTITY_CONFIG

if TYPE_CHECKING:
    from prisma.models import LiteLLM_ResourceVersion as VersionRow

_Leaf: TypeAlias = tuple[JsonPath, str]
_CALL_FIELDS: Final = ("litellm_params", "static_headers", "extra_headers")
_MOVED_WITH_HIDDEN_VALUES: Final = (
    "A change to litellm_params, static_headers, extra_headers, or the card url must send the agent's credentials "
    "and headers again"
)
_AGENT_CARD: Final = TypeAdapter(AgentCard)
_JSON_OBJECT: Final = TypeAdapter(dict[str, JsonValue])


class _ParamPatch(BaseModel):
    """Settings edits only. A null removes the corresponding stored parameter."""

    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False, frozen=True)
    model: str | None = None
    cost_per_query: float | None = None
    input_cost_per_token: float | None = None
    output_cost_per_token: float | None = None


class AgentResource:
    def __init__(self, prisma_client: PrismaClient) -> None:
        self._prisma_client: Final = prisma_client

    async def read(self, caller: UserAPIKeyAuth, agent_id: str) -> Version | Refusal:
        try:
            allowed: Final = await AgentRequestHandler.is_agent_allowed(
                agent_id=agent_id, user_api_key_auth=caller, dashboard_team_id=caller.team_id
            )
        except HTTPException as exc:
            return Refusal(status_code=exc.status_code, detail=str(exc.detail))
        if not allowed:
            return Refusal(
                status_code=403,
                detail=f"Agent '{agent_id}' is not allowed for your key/team. Contact proxy admin for access.",
            )
        row: Final = await agents_table(self._prisma_client, use_writer=True).find_unique(
            where={"agent_id": agent_id}, include=AGENT_INCLUDE
        )
        if row is None and global_agent_registry.is_config_agent(agent_id):
            return Refusal(status_code=400, detail=f"Agent {agent_id} is defined in config.yaml; change it there")
        live: Final = None if row is None else agent_version(row)
        return live or Refusal(status_code=404, detail=f"Agent with ID {agent_id} not found")

    async def retry_targets(self, caller: UserAPIKeyAuth, agent_ids: Sequence[str]) -> Mapping[str, tuple[str, int]]:
        rows: Final = await agents_table(self._prisma_client, use_writer=True).find_many(
            # bounded-ok: one page of the author's proposals, at most 100 distinct targets.
            where={"agent_id": {"in": agent_ids}},
            include=AGENT_INCLUDE,
        )

        def as_agent(row: AgentRecord) -> AgentResponse | None:
            try:
                return AgentResponse.model_validate(row.model_dump())
            except ValidationError:
                return None

        agents: Final = tuple(agent for row in rows if (agent := as_agent(row)) is not None)
        try:
            visible: Final = await accessible_agents(caller, agents)
        except HTTPException:
            return {}
        ids: Final = frozenset(agent.agent_id for agent in visible)
        return {row.agent_id: (row.agent_name, row.version) for row in rows if row.agent_id in ids}

    async def review_versions(self, agent_ids: Sequence[str]) -> Mapping[str, Version]:
        rows: Final = await agents_table(self._prisma_client, use_writer=True).find_many(
            # bounded-ok: the review queue contains at most one page of 100 proposals.
            where={"agent_id": {"in": agent_ids}},
            include=AGENT_INCLUDE,
        )
        return {row.agent_id: live for row in rows if (live := agent_version(row)) is not None}

    async def validate(
        self, agent_id: str, live: Version | None, change: Mapping[str, JsonValue], request_base_url: str
    ) -> SnapshotConfig | Refusal:
        live_config: Final = live.config if live is not None else NEW_AGENT_CONFIG
        shown: Final[SnapshotConfig] = (
            {}
            if live is None
            else self.redact(agent_id, live.config, is_admin=False, request_base_url=request_base_url)
        )
        params_patch: Final = _merged_param_patch(change, live_config)
        if isinstance(params_patch, Refusal):
            return params_patch
        proposed: Final = _proposed_fields(change, live_config, shown)
        if isinstance(proposed, Refusal):
            return proposed
        card: Final = _merged_card(proposed, agent_id, live_config, request_base_url)
        if isinstance(card, Refusal):
            return card
        params: Final = proposed.get("litellm_params")
        restored: Final = (
            {}
            if not isinstance(params, dict)
            else {
                "litellm_params": _JSON_OBJECT.validate_python(
                    to_jsonable_python(
                        restore_redacted_litellm_params(
                            params, parse_agent_litellm_params(live_config.get("litellm_params"))
                        )
                    )
                )
            }
        )
        edits: Final = {**proposed, **card, **restored, **params_patch}
        config: Final = await asyncio.to_thread(apply_change, live_config, edits)
        if isinstance(config, Refusal) or live is None:
            return config
        # Only the original input counts as resubmitting credentials, never the merged parameters.
        sent: Final = _exact(_call_leaves(proposed))
        kept: Final = (self._hidden(agent_id, live_config, request_base_url) & _exact(_call_leaves(config))) - sent
        if kept and _call_changed(live_config, config):
            return Refusal(status_code=400, detail=_MOVED_WITH_HIDDEN_VALUES)
        return config

    async def deploy(self, by: str, change: ToDeploy) -> SnapshotConfig | Refusal | None:
        row: Final = await self._row(change.resource_id)
        if row is None:
            if not change.is_create or change.config is None or await self._was_deleted(change.resource_id):
                return Refusal(status_code=409, detail=f"Agent {change.resource_id} was deleted after it was proposed")
            if refused := await asyncio.to_thread(validate_changed_destinations, NEW_AGENT_CONFIG, change.config):
                return refused
            return await self._create(by, change, change.config)
        if change.is_create:
            return Refusal(status_code=409, detail=f"Agent {change.resource_id} already exists")
        deploy: Final = AgentDeploy(change.proposal_id, note=change.note, decided_at=change.decided_at)
        if change.config is not None:
            live: Final = agent_version(row)
            if live is None:
                return Refusal(status_code=409, detail=f"This release cannot read agent {row.agent_id}")
            if edit_refusal := await asyncio.to_thread(validate_changed_destinations, live.config, change.config):
                return edit_refusal
            changes: Final = _changes(change.config, live.config, PROPOSABLE_FIELDS)
            result: Final = await self._patch(by, row, changes, deploy)
            return (
                result
                if isinstance(result, Refusal)
                else agent_config(result[0], agent_access_groups=row.agent_access_groups)
            )
        try:
            await global_agent_registry.delete_agent_from_db(change.resource_id, self._prisma_client, by, deploy)
        except HTTPException as e:
            return Refusal(status_code=e.status_code, detail=str(e.detail))
        await global_agent_registry.apply_deploy(row.agent_id, self._prisma_client)
        return None

    async def rollback(
        self, by: str, agent_id: str, config: SnapshotConfig, source_version: int
    ) -> "VersionRow | Refusal":
        row: Final = await self._row(agent_id)
        if row is None:
            return Refusal(status_code=400, detail=f"Agent {agent_id} was deleted, so it cannot be rolled back")
        live: Final = agent_version(row)
        if live is None:
            return Refusal(status_code=409, detail="This release cannot read the current agent")
        if _snapshot_agent(agent_id, config) is None:
            return Refusal(status_code=409, detail="This release cannot read the stored agent version")
        changes: Final = _changes(
            config, live.config, (PROPOSABLE_FIELDS | ADMIN_ONLY_FIELDS) - {"agent_access_groups"}
        )
        rollback: Final = AgentRollback(live.number + 1, config, source_version)
        result: Final = await self._patch(by, row, changes, rollback)
        if isinstance(result, Refusal):
            return result
        return result[1] or Refusal(status_code=409, detail="The restored version is unavailable")

    async def _row(self, agent_id: str) -> AgentRecord | None:
        return await agents_table(self._prisma_client, use_writer=True).find_unique(
            where={"agent_id": agent_id}, include=AGENT_INCLUDE
        )

    async def _patch(
        self,
        by: str,
        row: AgentRecord,
        changes: SnapshotConfig,
        deploy: AgentDeploy | AgentRollback,
    ) -> tuple[AgentResponse, "VersionRow | None"] | Refusal:
        name: Final = changes.get("agent_name")
        if isinstance(name, str) and global_agent_registry.has_config_agent_name(name):
            return Refusal(status_code=400, detail=f"Agent with name {name} already exists")
        try:
            patched: Final = await global_agent_registry.write_agent_patch(
                row.agent_id, _patch_request(changes), self._prisma_client, by, deploy
            )
        except HTTPException as e:
            return Refusal(status_code=e.status_code, detail=str(e.detail))
        await global_agent_registry.apply_deploy(row.agent_id, self._prisma_client)
        return patched

    async def _create(self, by: str, change: ToDeploy, config: SnapshotConfig) -> SnapshotConfig | Refusal:
        if global_agent_registry.get_agent_by_id(change.resource_id) is not None:
            return Refusal(status_code=409, detail=f"Change request {change.proposal_id} is already deployed")
        try:
            request: Final = _create_request(_changes(config, NEW_AGENT_CONFIG, PROPOSABLE_FIELDS))
            await check_create_name(global_agent_registry, self._prisma_client, request["agent_name"])
            created: Final = await global_agent_registry.add_agent_to_db(
                request,
                self._prisma_client,
                by,
                agent_id=change.resource_id,
                deploy=AgentDeploy(
                    change.proposal_id,
                    note=change.note,
                    decided_at=change.decided_at,
                    grant_team_id=change.team_id,
                    team_reviewer=change.team_reviewer,
                ),
            )
        except HTTPException as e:
            return Refusal(status_code=e.status_code, detail=str(e.detail))
        await global_agent_registry.apply_deploy(created.agent_id, self._prisma_client)
        return agent_config(created)

    async def _was_deleted(self, agent_id: str) -> bool:
        history: Final = await ResourceVersionRepository(self._prisma_client, use_writer=True).table.count(
            where={"resource_type": "agent", "resource_id": agent_id, "status": "deployed"}, take=1
        )
        return bool(history)

    def _hidden(self, agent_id: str, config: SnapshotConfig, request_base_url: str) -> frozenset[_Leaf]:
        shown: Final = self.redact(agent_id, config, is_admin=False, request_base_url=request_base_url)
        return _exact(_call_leaves(config)) - _exact(_call_leaves(shown))

    def redact(self, agent_id: str, config: SnapshotConfig, *, is_admin: bool, request_base_url: str) -> SnapshotConfig:
        agent: Final = _snapshot_agent(agent_id, config)
        if agent is None:
            return {}
        shown: Final = redact_sensitive_agent_fields((agent,), is_admin=is_admin, request_base_url=request_base_url)[0]
        redacted: Final = shown.model_dump(mode="json", include=config.keys() & (PROPOSABLE_FIELDS | ADMIN_ONLY_FIELDS))
        card: Final = redacted.get("agent_card_params")
        # An empty destination identifies a custom agent. A proxy URL would prompt the author to replace it.
        return {
            **redacted,
            **(
                {"agent_card_params": {**card, "url": ""}} if isinstance(card, dict) and _card_url(config) == "" else {}
            ),
            "static_headers": None,
            "identity": config.get("identity") if is_admin else None,
            **(
                {"agent_access_groups": config["agent_access_groups"]}
                if is_admin and "agent_access_groups" in config
                else {}
            ),
        }


def _snapshot_agent(agent_id: str, config: SnapshotConfig) -> AgentResponse | None:
    """Snapshots store identity configuration, while AgentResponse expects a live binding."""
    identity: Final = config.get("identity")
    permission: Final = config.get("object_permission")
    try:
        if identity is not None:
            AGENT_IDENTITY_CONFIG.validate_python(identity)
        if permission is not None:
            OBJECT_PERMISSION.validate_python(permission)
        return AgentResponse.model_validate({**config, "agent_id": agent_id, "identity": None})
    except ValidationError:
        return None


def _changes(config: SnapshotConfig, base: SnapshotConfig, fields: frozenset[str]) -> Mapping[str, JsonValue]:
    try:
        permission: Final = config.get("object_permission")
        if "object_permission" not in fields and permission is not None:
            # Validate the stored proposal without parsing live permissions a proposal cannot change.
            OBJECT_PERMISSION.validate_python(permission)
        changed: Final = unrestored_fields(config, base, fields)
    except ValidationError:
        raise DeployFailed(409, "This release cannot compare the stored agent permissions") from None
    return {field: config[field] for field in changed if field in config}


def _create_request(changes: Mapping[str, JsonValue]) -> AgentConfig:
    return cast("AgentConfig", changes)  # cast-ok: validated when proposed; AgentCard would drop card keys


def _patch_request(changes: Mapping[str, JsonValue]) -> PatchAgentRequest:
    permission: Final = changes.get("object_permission")
    trimmed: Final = (
        changes
        if permission is None
        else {**changes, "object_permission": OBJECT_PERMISSION.validate_python(permission)}
    )
    return cast("PatchAgentRequest", trimmed)  # cast-ok: validated when proposed; AgentCard would drop card keys


def _proposed_fields(
    change: Mapping[str, JsonValue], live: SnapshotConfig, shown: SnapshotConfig
) -> SnapshotConfig | Refusal:
    # Older proxies replace the entire card on agent_card_params and reject agent_card_patch.
    if "agent_card_patch" in change:
        if live is NEW_AGENT_CONFIG or "agent_card_params" in change:
            return Refusal(status_code=400, detail="agent_card_patch requires an edit without agent_card_params")
        if not live.get("agent_card_params"):
            return Refusal(status_code=400, detail="agent_card_patch requires an existing agent card")
        patch: Final = change["agent_card_patch"]
        if not isinstance(patch, dict) or not patch:
            return Refusal(status_code=400, detail="Invalid agent_card_patch")
    return {
        ("agent_card_params" if field == "agent_card_patch" else field): value
        for field, value in change.items()
        if field != "litellm_params_patch" and not _echoed_field(field, value, live, shown)
    }


def _echoed_field(field: str, value: JsonValue, live: SnapshotConfig, shown: SnapshotConfig) -> bool:
    if field not in shown:
        return False
    visible: Final = shown[field]
    if field == "agent_card_params" and value == {}:
        # Merging an echoed empty card would advertise A2A support on a cardless agent.
        return visible == {}
    if field == "litellm_params" and isinstance(value, dict) and isinstance(value.get("is_public"), bool):
        # The agent list adds this flag from public_agent_groups, independently of the stored params.
        params: Final = visible if isinstance(visible, dict) else {}
        return same_json(value, {**params, "is_public": value["is_public"]})
    return same_json(value, visible) and not same_json(visible, live.get(field))


def _merged_param_patch(change: SnapshotConfig, live: SnapshotConfig) -> SnapshotConfig | Refusal:
    if "litellm_params_patch" not in change:
        return {}
    if live is NEW_AGENT_CONFIG or "litellm_params" in change:
        return Refusal(status_code=400, detail="litellm_params_patch requires an edit without litellm_params")
    patch: Final = change["litellm_params_patch"]
    try:
        _ParamPatch.model_validate(patch)
    except ValidationError:
        return Refusal(status_code=400, detail="Invalid litellm_params_patch")
    merged: Final = apply_json_merge_patch(live.get("litellm_params"), patch)
    return {"litellm_params": _JSON_OBJECT.validate_python(merged)}


def _patch_card(live: JsonValue, edits: JsonValue, gateway_url: str) -> JsonValue:
    if not isinstance(live, dict) or not isinstance(edits, dict):
        return edits
    # The restricted view can show a gateway URL even on a card with no upstream URL.
    patch: Final = {
        key: value for key, value in edits.items() if key != "url" or (value is not None and value != gateway_url)
    }
    capabilities: Final = live.get("capabilities")
    toggles: Final = patch.get("capabilities")
    if isinstance(capabilities, dict) and isinstance(toggles, dict):
        return {**live, **patch, "capabilities": {**capabilities, **toggles}}
    return {**live, **patch}


def _merged_card(
    change: Mapping[str, JsonValue],
    agent_id: str,
    live: SnapshotConfig,
    request_base_url: str,
) -> Mapping[str, JsonValue] | Refusal:
    if "agent_card_params" not in change:
        return {}
    submitted: Final = change["agent_card_params"]
    upstream: Final = (
        submitted
        if live is NEW_AGENT_CONFIG
        else _patch_card(
            live.get("agent_card_params"), submitted, get_custom_url(request_base_url, route=f"a2a/{agent_id}")
        )
    )
    try:
        merged: Final = merged_agent_card(
            _AGENT_CARD.validate_python(upstream),
            agent_id=agent_id,
            request_base_url=request_base_url,
            agent_name=_name(change, live),
        )
    except ValidationError as e:
        return Refusal(status_code=400, detail=f"agent_card_params: {e.errors()[0]['msg']}")
    except HTTPException as e:
        return Refusal(status_code=e.status_code, detail=str(e.detail))
    return {"agent_card_params": _JSON_OBJECT.validate_python(_stored_card(live.get("agent_card_params"), merged))}


def _stored_card(live: JsonValue, merged: Mapping[str, object]) -> Mapping[str, object]:
    previous: Final = live.get("capabilities") if isinstance(live, dict) else None
    supported: Final = as_str_mapping(merged.get("capabilities"))
    if not isinstance(previous, dict) or supported is None:
        return merged
    # Carry legacy capabilities forward from the writer only. The proxy controls Streaming.
    legacy: Final = {
        key: value
        for key, value in previous.items()
        if key in {"pushNotifications", "stateTransitionHistory", "extensions"}
    }
    return {**merged, "capabilities": {**legacy, **supported}}


def _card_url(config: Mapping[str, JsonValue]) -> str | None:
    card: Final = config.get("agent_card_params")
    url: Final = card.get("url") if isinstance(card, dict) else None
    return url if isinstance(url, str) else None


def _call_changed(live: SnapshotConfig, config: SnapshotConfig) -> bool:
    def call_field(snapshot: SnapshotConfig, field: str) -> JsonValue:
        value: Final = snapshot.get(field)
        if field != "litellm_params" or not isinstance(value, dict):
            return value
        # Billing overrides do not affect which upstream receives the stored credentials.
        prices: Final = {"cost_per_query", "input_cost_per_token", "output_cost_per_token"}
        return {key: item for key, item in value.items() if key not in prices} or None

    return _card_url(live) != _card_url(config) or any(
        not same_json(call_field(live, field), call_field(config, field)) for field in _CALL_FIELDS
    )


def _call_leaves(config: Mapping[str, JsonValue]) -> Iterator[tuple[JsonPath, JsonValue]]:
    return json_leaves({field: config.get(field) for field in _CALL_FIELDS})


def _exact(leaves: Iterator[tuple[JsonPath, JsonValue]]) -> frozenset[_Leaf]:
    return frozenset((path, json.dumps(value)) for path, value in leaves)


def _name(change: Mapping[str, JsonValue], live: SnapshotConfig) -> str | None:
    name: Final = change.get("agent_name", live.get("agent_name"))
    return name if isinstance(name, str) else None
