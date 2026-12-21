"""Admin CRUD and effective-policy inspection endpoints for layered coding-agent policies."""

import asyncio
import json
import uuid
from collections.abc import Mapping
from datetime import datetime, timezone
from types import MappingProxyType
from typing import TYPE_CHECKING, Annotated, Final, Literal

from fastapi import APIRouter, Depends, Header, HTTPException, Query
from pydantic import BaseModel, ConfigDict, Field, JsonValue, TypeAdapter

from litellm._logging import verbose_proxy_logger
from litellm.proxy._types import (
    AUDIT_ACTIONS,
    LiteLLM_AuditLogs,
    LitellmTableNames,
    LitellmUserRoles,
    UserAPIKeyAuth,
)
from litellm.proxy.agent_policies import fleet, service
from litellm.proxy.agent_policies.engine import (
    KeyProvenance,
    ScopeType,
    extract_claude_code_settings,
)
from litellm.proxy.auth.user_api_key_auth import user_api_key_auth

if TYPE_CHECKING:
    from litellm.proxy.utils import PrismaClient

router: Final = APIRouter(prefix="/agent_policies", tags=["Agent Policies"])
_NO_SETTINGS: Final[Mapping[str, object]] = MappingProxyType({})
_SETTINGS_ADAPTER: Final[TypeAdapter[Mapping[str, object]]] = TypeAdapter(Mapping[str, object])
_AUDIT_REDACTED: Final = "***REDACTED***"
_SENSITIVE_KEY_MARKERS: Final = ("key", "token", "secret", "password", "credential", "auth")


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


_ADMIN_READ_ROLES: Final = (
    LitellmUserRoles.PROXY_ADMIN,
    LitellmUserRoles.PROXY_ADMIN.value,
    LitellmUserRoles.PROXY_ADMIN_VIEW_ONLY,
    LitellmUserRoles.PROXY_ADMIN_VIEW_ONLY.value,
)


def _require_proxy_admin(user_api_key_dict: UserAPIKeyAuth) -> None:
    if user_api_key_dict.user_role not in (LitellmUserRoles.PROXY_ADMIN, LitellmUserRoles.PROXY_ADMIN.value):
        raise HTTPException(
            status_code=403,
            detail="Only proxy admins can create, update, or delete agent policies.",
        )


def _require_proxy_admin_read(user_api_key_dict: UserAPIKeyAuth) -> None:
    if user_api_key_dict.user_role not in _ADMIN_READ_ROLES:
        raise HTTPException(
            status_code=403,
            detail="Only proxy admins can inspect agent policies.",
        )


def _is_sensitive_key(key: str) -> bool:
    lowered: Final = key.lower()
    return any(marker in lowered for marker in _SENSITIVE_KEY_MARKERS)


def _redact_mapping(mapping: Mapping[str, JsonValue]) -> Mapping[str, JsonValue]:
    def _redact_pairs(node: Mapping[str, JsonValue]) -> Mapping[str, JsonValue]:
        return {
            key: (_AUDIT_REDACTED if isinstance(value, str) and value and _is_sensitive_key(key) else value)
            for key, value in node.items()
        }

    # Iterative traversal across nested mappings and lists without recursion.
    top: Final[dict[str, JsonValue]] = dict(_redact_pairs(mapping))  # mutable-ok: iterative BFS redaction
    queue: Final[list[dict[str, JsonValue] | list[JsonValue]]] = [top]  # mutable-ok: iterative traversal stack
    while queue:
        container = queue.pop()
        if isinstance(container, dict):
            for key, value in container.items():
                if isinstance(value, Mapping):
                    cloned_map = dict(_redact_pairs(value))
                    container[key] = cloned_map
                    queue.append(cloned_map)
                elif isinstance(value, list):
                    cloned_list = list(value)
                    container[key] = cloned_list
                    queue.append(cloned_list)
        else:
            for idx, item in enumerate(container):
                if isinstance(item, Mapping):
                    cloned_map = dict(_redact_pairs(item))
                    container[idx] = cloned_map
                    queue.append(cloned_map)
                elif isinstance(item, list):
                    cloned_list = list(item)
                    container[idx] = cloned_list
                    queue.append(cloned_list)
    return MappingProxyType(top)


def _policy_audit_snapshot(policy: service.StoredAgentPolicy | None) -> str | None:
    if policy is None:
        return None
    payload: Final[Mapping[str, object]] = {
        "scope_type": policy.scope_type,
        "scope_id": policy.scope_id,
        "locked_keys": list(policy.locked_keys),
        "config": dict(_redact_mapping(policy.config)),
    }
    return json.dumps(payload, default=str)


def _log_audit_task_exception(task: asyncio.Task[None]) -> None:
    if task.cancelled():
        return
    exc: Final = task.exception()
    if exc is not None:
        verbose_proxy_logger.warning("Failed to write agent policy audit log: %s", exc)


async def _emit_agent_policy_audit_log(
    *,
    scope_type: ScopeType,
    scope_id: str,
    action: AUDIT_ACTIONS,
    before_policy: service.StoredAgentPolicy | None,
    after_policy: service.StoredAgentPolicy | None,
    user_api_key_dict: UserAPIKeyAuth,
    litellm_changed_by: str | None,
) -> None:
    from litellm.proxy.management_helpers.audit_logs import (
        create_audit_log_for_update,
        get_audit_log_changed_by,
        is_audit_logging_enabled,
        with_audit_actor,
    )
    from litellm.proxy.proxy_server import litellm_proxy_admin_name

    if not is_audit_logging_enabled():
        return

    object_id: Final = f"{scope_type}:{scope_id}" if scope_id else scope_type
    task: Final = asyncio.create_task(
        create_audit_log_for_update(
            request_data=with_audit_actor(
                LiteLLM_AuditLogs(
                    id=str(uuid.uuid4()),
                    updated_at=datetime.now(timezone.utc),
                    changed_by=get_audit_log_changed_by(
                        litellm_changed_by=litellm_changed_by,
                        user_api_key_dict=user_api_key_dict,
                        litellm_proxy_admin_name=litellm_proxy_admin_name,
                    ),
                    changed_by_api_key=user_api_key_dict.api_key,
                    table_name=LitellmTableNames.AGENT_POLICY_TABLE_NAME,
                    object_id=object_id,
                    action=action,
                    updated_values=_policy_audit_snapshot(after_policy),
                    before_value=_policy_audit_snapshot(before_policy),
                ),
                user_api_key_dict,
            )
        )
    )
    task.add_done_callback(_log_audit_task_exception)


@router.get("", response_model=AgentPolicyListResponse)
async def list_agent_policies(
    user_api_key_dict: Annotated[UserAPIKeyAuth, Depends(user_api_key_auth)],
    scope_type: Annotated[ScopeType | None, Query()] = None,
) -> AgentPolicyListResponse:
    _require_proxy_admin_read(user_api_key_dict)
    prisma_client: Final = _require_db()
    policies: Final = await service.list_policies(prisma_client, scope_type=scope_type)
    return AgentPolicyListResponse(policies=policies)


@router.put("", response_model=service.StoredAgentPolicy)
async def upsert_agent_policy(
    body: AgentPolicyUpsertRequest,
    user_api_key_dict: Annotated[UserAPIKeyAuth, Depends(user_api_key_auth)],
    litellm_changed_by: Annotated[str | None, Header(alias="litellm-changed-by")] = None,
) -> service.StoredAgentPolicy:
    from litellm.proxy.management_helpers.audit_logs import get_audit_log_changed_by

    _require_proxy_admin(user_api_key_dict)
    prisma_client: Final = _require_db()
    normalized_id: Final = _validate_scope(body.scope_type, body.scope_id)
    actor: Final = (
        get_audit_log_changed_by(
            litellm_changed_by=litellm_changed_by,
            user_api_key_dict=user_api_key_dict,
            litellm_proxy_admin_name=None,
        )
        or user_api_key_dict.user_email
    )
    before_policy: Final = await service.get_policy(
        prisma_client,
        scope_type=body.scope_type,
        scope_id=normalized_id,
        use_writer=True,
    )
    saved: Final = await service.upsert_policy(
        prisma_client,
        scope_type=body.scope_type,
        scope_id=normalized_id,
        config=body.config,
        locked_keys=body.locked_keys,
        actor=actor,
    )
    await _emit_agent_policy_audit_log(
        scope_type=body.scope_type,
        scope_id=normalized_id,
        action="updated" if before_policy is not None else "created",
        before_policy=before_policy,
        after_policy=saved,
        user_api_key_dict=user_api_key_dict,
        litellm_changed_by=litellm_changed_by,
    )
    return saved


@router.delete("", response_model=AgentPolicyDeleteResponse)
async def delete_agent_policy(
    user_api_key_dict: Annotated[UserAPIKeyAuth, Depends(user_api_key_auth)],
    scope_type: Annotated[ScopeType, Query()],
    scope_id: Annotated[str, Query()] = "",
    litellm_changed_by: Annotated[str | None, Header(alias="litellm-changed-by")] = None,
) -> AgentPolicyDeleteResponse:
    _require_proxy_admin(user_api_key_dict)
    prisma_client: Final = _require_db()
    normalized_id: Final = _validate_scope(scope_type, scope_id)
    before_policy: Final = await service.get_policy(
        prisma_client,
        scope_type=scope_type,
        scope_id=normalized_id,
        use_writer=True,
    )
    deleted: Final = await service.delete_policy(prisma_client, scope_type=scope_type, scope_id=normalized_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Agent policy not found")
    await _emit_agent_policy_audit_log(
        scope_type=scope_type,
        scope_id=normalized_id,
        action="deleted",
        before_policy=before_policy,
        after_policy=None,
        user_api_key_dict=user_api_key_dict,
        litellm_changed_by=litellm_changed_by,
    )
    return AgentPolicyDeleteResponse(deleted=True, scope_type=scope_type, scope_id=normalized_id)


@router.get("/effective", response_model=EffectiveAgentPolicyResponse)
async def get_effective_agent_policy(
    user_api_key_dict: Annotated[UserAPIKeyAuth, Depends(user_api_key_auth)],
    org_id: Annotated[str | None, Query()] = None,
    team_id: Annotated[str | None, Query()] = None,
    user_id: Annotated[str | None, Query()] = None,
    harness: Annotated[Literal["claude_code"] | None, Query()] = None,
) -> EffectiveAgentPolicyResponse:
    from litellm.proxy import proxy_server

    _require_proxy_admin_read(user_api_key_dict)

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


@router.get("/fleet", response_model=fleet.FleetStatusResponse)
async def get_agent_policy_fleet_status(
    user_api_key_dict: Annotated[UserAPIKeyAuth, Depends(user_api_key_auth)],
    scope_type: Annotated[ScopeType, Query()] = "global",
    scope_id: Annotated[str, Query()] = "",
    harness: Annotated[Literal["claude_code"], Query()] = "claude_code",
    limit: Annotated[int, Query(ge=1, le=500)] = 200,
) -> fleet.FleetStatusResponse:
    _require_proxy_admin_read(user_api_key_dict)
    prisma_client: Final = _require_db()
    normalized_id: Final = _validate_scope(scope_type, scope_id)
    return await fleet.get_fleet_status(
        prisma_client,
        general_settings=_general_settings(),
        scope_type=scope_type,
        scope_id=normalized_id,
        harness=harness,
        limit=limit,
    )
