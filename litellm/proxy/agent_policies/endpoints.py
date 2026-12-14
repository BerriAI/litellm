"""Admin CRUD and effective-policy inspection endpoints for layered coding-agent policies."""

from collections.abc import Mapping
from types import MappingProxyType
from typing import TYPE_CHECKING, Annotated, Final, Literal

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, ConfigDict, Field, JsonValue, TypeAdapter

from litellm.proxy._types import UserAPIKeyAuth
from litellm.proxy.agent_policies import service
from litellm.proxy.agent_policies.engine import (
    KeyProvenance,
    ScopeType,
    extract_claude_code_settings,
)
from litellm.proxy.auth.user_api_key_auth import user_api_key_auth

if TYPE_CHECKING:
    from litellm.proxy.utils import PrismaClient

router: Final = APIRouter(prefix="/agent_policies", tags=["Agent Policies"])
_ADMIN_AUTH: Final = [Depends(user_api_key_auth)]
_NO_SETTINGS: Final[Mapping[str, object]] = MappingProxyType({})
_SETTINGS_ADAPTER: Final[TypeAdapter[Mapping[str, object]]] = TypeAdapter(Mapping[str, object])


class AgentPolicyUpsertRequest(BaseModel):
    model_config = ConfigDict(frozen=True)

    scope_type: ScopeType
    scope_id: str = ""
    config: Mapping[str, JsonValue] = Field(default_factory=dict)
    locked_keys: tuple[str, ...] = ()


class AgentPolicyListResponse(BaseModel):
    model_config = ConfigDict(frozen=True)

    policies: tuple[service.StoredAgentPolicy, ...]


class AgentPolicyDeleteResponse(BaseModel):
    model_config = ConfigDict(frozen=True)

    deleted: bool
    scope_type: ScopeType
    scope_id: str


class EffectiveAgentPolicyResponse(BaseModel):
    model_config = ConfigDict(frozen=True)

    layers_applied: tuple[str, ...]
    effective_config: Mapping[str, JsonValue]
    provenance: Mapping[str, KeyProvenance]
    locked_keys: tuple[str, ...]
    harness_output: Mapping[str, JsonValue] | None = None


def _require_db() -> "PrismaClient":
    from litellm.proxy import proxy_server

    prisma_client: Final = proxy_server.prisma_client
    if prisma_client is None:
        raise HTTPException(status_code=503, detail="Database not connected")
    return prisma_client


def _general_settings() -> Mapping[str, object]:
    from litellm.proxy import proxy_server

    raw: Final[object] = getattr(proxy_server, "general_settings", None)
    if isinstance(raw, Mapping):
        return _SETTINGS_ADAPTER.validate_python(raw)
    return _NO_SETTINGS


def _validate_scope(scope_type: ScopeType, scope_id: str) -> str:
    cleaned: Final = scope_id.strip()
    if scope_type == "global":
        return ""
    if not cleaned:
        raise HTTPException(status_code=400, detail=f"scope_id is required for scope_type '{scope_type}'")
    return cleaned


@router.get("", dependencies=_ADMIN_AUTH, response_model=AgentPolicyListResponse)
async def list_agent_policies(
    scope_type: Annotated[ScopeType | None, Query()] = None,
) -> AgentPolicyListResponse:
    prisma_client: Final = _require_db()
    policies: Final = await service.list_policies(prisma_client, scope_type=scope_type)
    return AgentPolicyListResponse(policies=policies)


@router.put("", response_model=service.StoredAgentPolicy)
async def upsert_agent_policy(
    body: AgentPolicyUpsertRequest,
    user_api_key_dict: Annotated[UserAPIKeyAuth, Depends(user_api_key_auth)],
) -> service.StoredAgentPolicy:
    prisma_client: Final = _require_db()
    normalized_id: Final = _validate_scope(body.scope_type, body.scope_id)
    actor: Final = user_api_key_dict.user_id or user_api_key_dict.user_email
    return await service.upsert_policy(
        prisma_client,
        scope_type=body.scope_type,
        scope_id=normalized_id,
        config=body.config,
        locked_keys=body.locked_keys,
        actor=actor,
    )


@router.delete("", dependencies=_ADMIN_AUTH, response_model=AgentPolicyDeleteResponse)
async def delete_agent_policy(
    scope_type: Annotated[ScopeType, Query()],
    scope_id: Annotated[str, Query()] = "",
) -> AgentPolicyDeleteResponse:
    prisma_client: Final = _require_db()
    normalized_id: Final = _validate_scope(scope_type, scope_id)
    deleted: Final = await service.delete_policy(prisma_client, scope_type=scope_type, scope_id=normalized_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Agent policy not found")
    return AgentPolicyDeleteResponse(deleted=True, scope_type=scope_type, scope_id=normalized_id)


@router.get("/effective", dependencies=_ADMIN_AUTH, response_model=EffectiveAgentPolicyResponse)
async def get_effective_agent_policy(
    org_id: Annotated[str | None, Query()] = None,
    team_id: Annotated[str | None, Query()] = None,
    user_id: Annotated[str | None, Query()] = None,
    harness: Annotated[Literal["claude_code"] | None, Query()] = None,
) -> EffectiveAgentPolicyResponse:
    from litellm.proxy import proxy_server

    merged: Final = await service.resolve_effective_policy(
        prisma_client=proxy_server.prisma_client,
        general_settings=_general_settings(),
        org_id=org_id,
        team_id=team_id,
        user_id=user_id,
    )
    if merged is None:
        return EffectiveAgentPolicyResponse(
            layers_applied=(),
            effective_config={},
            provenance={},
            locked_keys=(),
            harness_output=None,
        )
    harness_output: Final = extract_claude_code_settings(merged) if harness == "claude_code" else None
    return EffectiveAgentPolicyResponse(
        layers_applied=merged.layers_applied,
        effective_config=merged.config,
        provenance=merged.provenance,
        locked_keys=merged.locked_keys,
        harness_output=harness_output,
    )
