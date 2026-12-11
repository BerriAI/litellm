from collections.abc import Awaitable, Callable, Generator, Iterable, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from enum import Enum
from itertools import chain
from typing import Final, Protocol

from fastapi import HTTPException
from httpx import RequestError
from pydantic import BaseModel, PositiveInt, TypeAdapter, ValidationError

from litellm.litellm_core_utils.core_helpers import as_str_mapping
from litellm.llms.a2a.chat.transformation import A2ARegistryAdmission, a2a_registry_policy
from litellm.proxy.db.prisma_client import PrismaWrapper
from litellm.proxy.db.routing_prisma_wrapper import RoutingPrismaWrapper, writer_wrapper
from litellm.router_config import hide_router_debug_in_errors
from litellm.types.agents import AgentResponse
from litellm.types.proxy.auth.user_api_key_auth import UserAPIKeyAuth
from litellm.types.router import Deployment

_GOVERNED_SNAPSHOT: Final = """
    WITH eligible_key AS (
        SELECT key.team_id, team.object_permission_id AS team_permission_id,
               key.object_permission_id AS key_permission_id, key.access_group_ids, key.key_id, key.token
        FROM "LiteLLM_VerificationToken" AS key
        JOIN "LiteLLM_TeamTable" AS team ON team.team_id = key.team_id
        WHERE key.token = $1::text AND key.team_id = $2::text
          AND key.agent_id IS NULL AND key.project_id IS NULL
          AND NOT COALESCE(key.blocked, false) AND NOT team.blocked
          AND (key.expires IS NULL OR key.expires > statement_timestamp() AT TIME ZONE 'UTC')
          AND (key.user_id IS NULL OR team.members_with_roles @>
               jsonb_build_array(jsonb_build_object('user_id', key.user_id)))
    ),
    -- Choose the lookup plan independently of the EXISTS short circuit.
    assigned_group AS MATERIALIZED (
        SELECT 1 FROM eligible_key AS scoped
        JOIN "LiteLLM_AccessGroupTable" AS access_group
          ON access_group.assigned_key_ids && ARRAY[scoped.key_id, scoped.token]
    )
    SELECT agent.agent_id, agent.agent_name, governed.config_version,
           CASE WHEN scoped.team_id IS NOT NULL AND governed.retired_at IS NULL
                 AND agent.enabled AND NOT agent.identity_managed
                 AND agent.agent_id = ANY(team_permission.agents)
                 AND (agent.agent_id = ANY(key_permission.agents)
                      OR (scoped.key_permission_id IS NULL OR key_permission.object_permission_id IS NOT NULL)
                     AND COALESCE(cardinality(key_permission.agents), 0) = 0
                     AND COALESCE(cardinality(key_permission.agent_access_groups), 0) = 0
                     AND cardinality(scoped.access_group_ids) = 0
                     AND NOT EXISTS (SELECT 1 FROM assigned_group))
                THEN to_jsonb(agent) END AS agent
    FROM "LiteLLM_GovernedAgent" AS governed
    JOIN "LiteLLM_AgentsTable" AS agent USING (agent_id)
    LEFT JOIN eligible_key AS scoped ON scoped.team_id = governed.owner_team_id
    LEFT JOIN "LiteLLM_ObjectPermissionTable" AS team_permission
      ON team_permission.object_permission_id = scoped.team_permission_id
    LEFT JOIN "LiteLLM_ObjectPermissionTable" AS key_permission
      ON key_permission.object_permission_id = scoped.key_permission_id
"""
_RESOLVE: Final = _GOVERNED_SNAPSHOT + "WHERE agent.agent_id = $3::text OR agent.agent_name = $4::text"
_LIST: Final = _GOVERNED_SNAPSHOT + "ORDER BY agent.agent_name, agent.agent_id"
_GOVERNED_IDENTITIES: Final = """
    SELECT agent.agent_id, agent.agent_name
    FROM "LiteLLM_GovernedAgent" AS governed
    JOIN "LiteLLM_AgentsTable" AS agent USING (agent_id)
    WHERE agent.agent_id = ANY($1::text[]) OR agent.agent_name = ANY($2::text[])
"""


class _PrimaryReader(Protocol):
    async def query_raw(self, query: str, *args: object) -> Sequence[Mapping[str, object]]: ...


class AgentLookup(Enum):
    ID = "id"
    NAME = "name"
    ID_OR_NAME = "id_or_name"


class UngovernedAgent(Enum):
    LOOKUP_LEGACY = "lookup_legacy"


class GovernedAgentAccessError(HTTPException):
    """Public error that must not include deployment metadata."""


@dataclass(frozen=True)
class GovernedAgent:
    config_version: int
    agent: AgentResponse


class _Identity(BaseModel, frozen=True):
    agent_id: str
    agent_name: str


class _Snapshot(_Identity, frozen=True):
    config_version: PositiveInt
    agent: AgentResponse | None

    def admitted(self) -> GovernedAgent | None:
        return GovernedAgent(self.config_version, self.agent) if self.agent is not None else None


_IDENTITIES: Final = TypeAdapter(list[_Identity])
_SNAPSHOTS: Final = TypeAdapter(list[_Snapshot])


def _verified_team_key(caller: UserAPIKeyAuth | None) -> tuple[str | None, str | None]:
    if caller is None or not caller.via_virtual_key:
        return None, None
    if any((caller.is_session_token, caller.via_oauth2_introspection, caller.authenticated_by_custom_auth)):
        return None, None
    if any(
        principal is not None
        for principal in (caller.impersonated_by, caller.agent_id, caller.agent_caller, caller.managed_agent_context)
    ):
        return None, None
    if not caller.team_id or not caller.token:
        return None, None
    return caller.token, caller.team_id


class GovernedAgentAccess:
    """Read governed configuration and access from one primary snapshot. Never falls back to a cache."""

    def __init__(self, primary: _PrimaryReader) -> None:
        self._primary: Final = primary

    @classmethod
    def from_prisma(cls, db: PrismaWrapper | RoutingPrismaWrapper) -> "GovernedAgentAccess":
        return cls(writer_wrapper(db))

    async def resolve(
        self, lookup: AgentLookup, identifier: str, caller: UserAPIKeyAuth | None
    ) -> GovernedAgent | UngovernedAgent | None:
        """Return the admitted snapshot, a governed denial, or permission to check the legacy path."""
        token, team_id = _verified_team_key(caller)
        agent_id: Final = None if lookup is AgentLookup.NAME else identifier
        agent_name: Final = None if lookup is AgentLookup.ID else identifier
        rows: Final = await self._primary.query_raw(_RESOLVE, token, team_id, agent_id, agent_name)
        snapshots: Final = _SNAPSHOTS.validate_python(rows)
        if not snapshots:
            return UngovernedAgent.LOOKUP_LEGACY
        return snapshots[0].admitted() if len(snapshots) == 1 else None

    async def list_for_key(self, caller: UserAPIKeyAuth) -> tuple[GovernedAgent, ...]:
        """List only governed agents admitted for this key, using the same rule as invocation."""
        token, team_id = _verified_team_key(caller)
        if token is None:
            return ()
        rows: Final = await self._primary.query_raw(_LIST, token, team_id)
        return tuple(admitted for row in _SNAPSHOTS.validate_python(rows) if (admitted := row.admitted()) is not None)

    async def discover(
        self, legacy: Iterable[AgentResponse], caller: UserAPIKeyAuth | None
    ) -> tuple[AgentResponse, ...]:
        if caller is None:
            return await self.without_governed(legacy)
        token, team_id = _verified_team_key(caller)
        rows: Final = await self._primary.query_raw(_LIST, token, team_id)
        governed: Final = _SNAPSHOTS.validate_python(rows)
        return _legacy_only(legacy, governed) + tuple(row.agent for row in governed if row.agent is not None)

    async def without_governed(self, agents: Iterable[AgentResponse]) -> tuple[AgentResponse, ...]:
        """Remove governed identities from legacy results before public or mixed discovery."""
        candidates: Final = tuple(agents)
        if not candidates:
            return ()
        identities: Final = await self._identities(
            [agent.agent_id for agent in candidates],
            [agent.agent_name for agent in candidates],
        )
        return _legacy_only(candidates, identities)

    async def governed_model_targets(self, targets: Sequence[str]) -> frozenset[str]:
        if not targets:
            return frozenset()
        identities: Final = await self._identities(targets, targets)
        return frozenset(chain.from_iterable((identity.agent_id, identity.agent_name) for identity in identities))

    async def legacy_agent_for_dispatch(self, name: str) -> AgentResponse | None:
        """Allow only a legacy snapshot, including after a router selects a fallback."""
        from litellm.proxy.agent_endpoints.agent_registry import global_agent_registry

        agent: Final = global_agent_registry.get_agent_by_name(name)
        with _agent_access_errors():
            governed: Final = await self._identities((name,) if agent is None else (name, agent.agent_id), (name,))
        if governed:
            raise GovernedAgentAccessError(status_code=404, detail="Agent not found")
        return agent

    async def _identities(self, agent_ids: Sequence[str], agent_names: Sequence[str]) -> Sequence[_Identity]:
        rows: Final = await self._primary.query_raw(_GOVERNED_IDENTITIES, list(agent_ids), list(agent_names))
        return _IDENTITIES.validate_python(rows)


def _legacy_only(agents: Iterable[AgentResponse], governed: Sequence[_Identity]) -> tuple[AgentResponse, ...]:
    ids: Final = frozenset(agent.agent_id for agent in governed)
    names: Final = frozenset(agent.agent_name for agent in governed)
    return tuple(agent for agent in agents if agent.agent_id not in ids and agent.agent_name not in names)


governed_agent_access: Final = ContextVar[GovernedAgentAccess | None]("governed_agent_access", default=None)


@contextmanager
def enforce_governed_agent_access(access: GovernedAgentAccess) -> Generator[None]:
    reset: Final = governed_agent_access.set(access)
    try:
        with hide_router_debug_in_errors(), a2a_registry_policy(A2ARegistryAdmission(access.legacy_agent_for_dispatch)):
            yield
    finally:
        governed_agent_access.reset(reset)


@contextmanager
def _agent_access_errors() -> Generator[None]:
    from prisma.errors import PrismaError

    try:
        yield
    except (PrismaError, RequestError, TimeoutError, ValidationError):
        raise GovernedAgentAccessError(status_code=503, detail="Agent access unavailable") from None


async def resolve_agent_for_use(
    lookup: AgentLookup,
    identifier: str,
    caller: UserAPIKeyAuth | None,
    legacy: Callable[[str], Awaitable[AgentResponse | None]],
) -> GovernedAgent | AgentResponse | None:
    access: Final = governed_agent_access.get()
    if access is None:
        return await legacy(identifier)
    with _agent_access_errors():
        resolved: Final = await access.resolve(lookup, identifier, caller)
    if resolved is not UngovernedAgent.LOOKUP_LEGACY:
        return resolved
    cached: Final = await legacy(identifier)
    if cached is None:
        return None
    with _agent_access_errors():
        safe: Final = await access.without_governed((cached,))
    return safe[0] if safe else None


async def agents_for_discovery(
    legacy: Iterable[AgentResponse],
    caller: UserAPIKeyAuth | None,
) -> tuple[AgentResponse, ...]:
    access: Final = governed_agent_access.get()
    if access is None:
        return tuple(legacy)
    with _agent_access_errors():
        return await access.discover(legacy, caller)


def _deployment_agent_alias(value: object) -> tuple[str, str] | None:
    if isinstance(value, Deployment):
        config: Final = value.litellm_params
        agent: Final = _a2a_target(config.model, config.custom_llm_provider)
        return (value.model_name, agent) if agent is not None else None
    deployment: Final = as_str_mapping(value)
    if deployment is None:
        return None
    label: Final = deployment.get("model_name")
    params: Final = as_str_mapping(deployment.get("litellm_params"))
    if isinstance(label, str) and params is not None:
        target: Final = _a2a_target(params.get("model"), params.get("custom_llm_provider"))
        if target is not None:
            return label, target
    return None


def _a2a_target(model: object, provider: object) -> str | None:
    if isinstance(model, str) and (provider == "a2a" or model.startswith("a2a/")):
        return model.removeprefix("a2a/")
    return None


async def hidden_governed_model_aliases(
    deployments: Iterable[object], *, published_names: Iterable[str] = ()
) -> frozenset[str]:
    """Hide configured aliases and explicitly published A2A names backed by governed agents."""
    access: Final = governed_agent_access.get()
    if access is None:
        return frozenset()
    aliases: Final = (
        *(alias for deployment in deployments if (alias := _deployment_agent_alias(deployment))),
        *((name, name[4:]) for name in published_names if name.startswith("a2a/")),
    )
    with _agent_access_errors():
        governed: Final = await access.governed_model_targets(tuple(target for _, target in aliases))
    return frozenset(label for label, target in aliases if target in governed)


async def governed_agent_for_management(agent_id: str, caller: UserAPIKeyAuth) -> AgentResponse | None:
    access: Final = governed_agent_access.get()
    if access is None:
        return None
    with _agent_access_errors():
        resolved: Final = await access.resolve(AgentLookup.ID, agent_id, caller)
    if resolved is None:
        raise HTTPException(status_code=404, detail="Agent not found")
    return resolved.agent if isinstance(resolved, GovernedAgent) else None


async def governed_agent_for_model(model: str, caller: UserAPIKeyAuth | None) -> GovernedAgent | None:
    access: Final = governed_agent_access.get()
    if access is None:
        return None
    names: Final = tuple(part.strip() for part in model.split(","))
    for name in names:
        if not name.startswith("a2a/"):
            continue
        with _agent_access_errors():
            match await access.resolve(AgentLookup.ID_OR_NAME, name[4:], caller):
                case GovernedAgent() as admitted:
                    break
                case None:
                    admitted = None
                    break
                case UngovernedAgent.LOOKUP_LEGACY:
                    continue
    else:
        return None
    if admitted is None:
        raise GovernedAgentAccessError(status_code=404, detail="Model not found")
    if len(names) != 1:
        raise HTTPException(status_code=400, detail="A governed agent requires a single model")
    return admitted
