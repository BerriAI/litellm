"""
CRUD ENDPOINTS FOR GUARDRAILS
"""

import asyncio
import copy
import inspect
import json
import os
import re
from collections.abc import Awaitable, Callable, Iterable, Mapping, Sequence
from datetime import datetime, timezone
from functools import partial
from types import MappingProxyType, UnionType
from typing import (
    TYPE_CHECKING,
    Annotated,
    Any,
    Final,
    Literal,
    Protocol,
    TypeAlias,
    TypeVar,
    Union,
    cast,
    get_args,
    get_origin,
)
from urllib.parse import ParseResult, ParseResultBytes, urlparse

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, TypeAdapter, ValidationError

from litellm._logging import verbose_proxy_logger
from litellm.constants import DEFAULT_MAX_RECURSE_DEPTH
from litellm.exceptions import ModifyResponseException
from litellm.integrations.custom_guardrail import (
    CustomGuardrail,
    GuardrailSetupError,
    _append_slg_to_litellm_params,  # pyright: ignore[reportPrivateUsage, reportUnknownVariableType]  # share the guardrail logging bridge, which takes a bare list
    _sync_guardrail_info_to_logging_obj,  # pyright: ignore[reportPrivateUsage, reportUnknownVariableType]  # share the guardrail logging bridge, which takes a bare dict
)
from litellm.litellm_core_utils.core_helpers import as_object_list, as_str_mapping
from litellm.litellm_core_utils.litellm_logging import get_masked_values, is_masked_value
from litellm.litellm_core_utils.safe_json_dumps import safe_dumps
from litellm.litellm_core_utils.untyped import as_fields
from litellm.litellm_core_utils.url_utils import SSRFError, async_validate_outbound_url
from litellm.proxy._types import AUDIT_ACTIONS, LitellmTableNames, LitellmUserRoles, UserAPIKeyAuth
from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
from litellm.proxy.common_utils.callback_utils import CALLBACK_VAR_ENCRYPTED_PREFIX
from litellm.proxy.common_utils.openai_error_payload import status_typed_proxy_exception
from litellm.proxy.common_utils.path_utils import is_within, safe_join
from litellm.proxy.guardrails.content_filter_data import CATEGORIES_DIR, DATA_ROOTS, category_dirs, find_category_file
from litellm.proxy.guardrails.endpoint_image_scan import ignores_messages, scan_images
from litellm.proxy.guardrails.guardrail_hooks.custom_code.bounded_execution import (
    ExecutionTimeoutError,
    await_with_timeout,
    call_off_loop_with_timeout,
)
from litellm.proxy.guardrails.guardrail_hooks.custom_code.custom_code_guardrail import CustomCodeCompilationError
from litellm.proxy.guardrails.guardrail_hooks.custom_code.sandbox import (
    build_sandbox_globals,
    compile_sandboxed,
)
from litellm.proxy.guardrails.guardrail_registry import (
    GuardrailChangedMeanwhileError,
    GuardrailNotFoundError,
    GuardrailRegistry,
    MountedGuardrailError,
    configured_event_hooks,
    contains_encrypted_marker,
    decrypt_guardrail_litellm_params,
    encrypt_guardrail_litellm_params,
    guardrail_from_db_row,
    mounted_guardrail_class,
    parse_tolerant_litellm_params,
    team_guardrails_apply_to_all_teams,
)
from litellm.proxy.guardrails.response_handlers import (
    GUARDRAIL_RESPONSE_HANDLERS,
    GuardrailEndpointResponse,
    StandardGuardrailResponseHandler,
)
from litellm.proxy.guardrails.role_rules import (
    changed_info,
    changed_params,
    create_needs,
    decide_needs,
    guardrail_for_role,
    patch_needs,
)
from litellm.proxy.guardrails.usage_endpoints import router as guardrails_usage_router
from litellm.proxy.management.roles.authorize import may, opened_by_role, require, role_route
from litellm.proxy.management.roles.permissions import Permission
from litellm.proxy.management_endpoints.common_utils import (  # noqa: F401  # legacy module exports
    _user_has_admin_view,  # pyright: ignore[reportPrivateUsage,reportUnusedImport]  # backwards-compatible package export
    user_api_key_has_admin_view,
)
from litellm.proxy.management_helpers.audit_logs import create_object_audit_log, is_audit_logging_enabled, role_author
from litellm.proxy.route_metadata import RouteCategory, route_category
from litellm.repositories.prisma_protocols import TableActions
from litellm.repositories.table_repositories import GuardrailsRepository
from litellm.types.guardrails import (
    PII_ENTITY_CATEGORIES_MAP,
    ApplyGuardrailRequest,
    BaseLitellmParams,
    BedrockGuardrailConfigModel,
    BedrockGuardrailStreamingParams,
    Guardrail,
    GuardrailEventHooks,
    GuardrailInfoResponse,
    GuardrailUIAddGuardrailSettings,
    LakeraV2GuardrailConfigModel,
    ListGuardrailsResponse,
    LitellmParams,
    PatchGuardrailRequest,
    PiiAction,
    PiiEntityCategoryMap,
    PiiEntityType,
    PresidioPresidioConfigModelUserInterface,
    SupportedGuardrailIntegrations,
    ToolPermissionGuardrailConfigModel,
    with_tolerated_stream_scope,
)
from litellm.types.llms.base import LiteLLMBaseModel
from litellm.types.llms.openai import (
    ChatCompletionImageObject,
    ChatCompletionTextObject,
    ChatCompletionUserMessage,
)
from litellm.types.proxy.auth.auth_checks import UserNotFoundError
from litellm.types.proxy.guardrails.guardrail_hooks.hide_secrets import (
    HideSecretsGuardrailConfigModel,
)
from litellm.types.utils import GenericGuardrailAPIInputs

if TYPE_CHECKING:
    from types import CodeType

    from prisma.models import LiteLLM_GuardrailsTable
    from pydantic.fields import FieldInfo

    from litellm.proxy.utils import PrismaClient

#### GUARDRAILS ENDPOINTS ####

router: Final = APIRouter()
GUARDRAIL_REGISTRY: Final = GuardrailRegistry()
_DECODED_JSON: Final = TypeAdapter(object)
_DECODED_YAML: Final = TypeAdapter(object)


def _as_str_object_mapping(mapping: Mapping[str, object]) -> Mapping[str, object]:
    return mapping


_HEADER_PARAMS: Final = frozenset({"headers", "custom_headers"})
_NON_SECRET_PARAMS: Final = frozenset({"keyword_redaction_tag"})


def _masked_headers(value: object) -> object:
    headers: Final = as_str_mapping(value)
    return value if headers is None else get_masked_values(headers, unmasked_length=4, number_of_asterisks=4)


def _masked_guardrail_params(params: Mapping[str, object]) -> Mapping[str, object]:
    masked: Final = get_masked_values(params, unmasked_length=4, number_of_asterisks=4)
    return {
        key: params[key] if key in _NON_SECRET_PARAMS else _masked_headers(value) if key in _HEADER_PARAMS else value
        for key, value in masked.items()
    }


def _stored_unless_changed(requested: object, stored: object, shown: object, depth: int = 0) -> object:
    if shown != stored and is_masked_value(requested):
        return stored
    if depth >= DEFAULT_MAX_RECURSE_DEPTH:
        return requested
    requested_fields: Final = as_str_mapping(requested)
    stored_fields: Final = as_str_mapping(stored)
    shown_fields: Final = as_str_mapping(shown)
    if requested_fields is None or stored_fields is None or shown_fields is None:
        return requested
    return {
        key: _stored_unless_changed(value, stored_fields.get(key), shown_fields.get(key), depth + 1)
        for key, value in requested_fields.items()
    }


def _with_stored_masked_values(requested: Mapping[str, object], stored: Mapping[str, object]) -> Mapping[str, object]:
    shown: Final = _masked_guardrail_params(stored)
    return {key: _stored_unless_changed(value, stored.get(key), shown.get(key)) for key, value in requested.items()}


def _reject_encrypted_litellm_params(litellm_params: object) -> None:
    """Raise 400 if a client-supplied litellm_params value carries the encrypted-value prefix."""
    params: Final = litellm_params.model_dump() if isinstance(litellm_params, BaseModel) else litellm_params
    if contains_encrypted_marker(params):
        raise HTTPException(
            status_code=400,
            detail=f"litellm_params values must not start with {CALLBACK_VAR_ENCRYPTED_PREFIX!r}",
        )


_AUDIT_JSON_OBJECT: Final = TypeAdapter(dict[str, object])
_AUDITED_GUARDRAIL_FIELDS: Final = ("guardrail_id", "guardrail_name", "guardrail_info", "status", "team_id")
_AUDITED_LITELLM_PARAMS: Final = ("guardrail", "mode", "default_on")
_SIGNER_SWITCH_PARAMS: Final = frozenset({"default_on"})
_NEW_GUARDRAIL_STATUS: Final = "active"


def _as_audit_mapping(value: object) -> Mapping[str, object]:
    """Rows can hold JSON columns as strings, and an audit snapshot must never fail a change that is already saved."""
    candidate: Final = (
        value.model_dump(exclude_none=True)
        if isinstance(value, BaseModel)
        else _parse_json_field(value)
        if isinstance(value, str)
        else value
    )
    try:
        return _AUDIT_JSON_OBJECT.validate_python(candidate or {})
    except ValidationError:
        return {}


def _litellm_params_of(guardrail: object) -> Mapping[str, object]:
    return _as_audit_mapping(_as_audit_mapping(guardrail).get("litellm_params"))


def _guardrail_audit_snapshot(guardrail: object) -> Mapping[str, object]:
    """A guardrail as written to the audit log. Provider settings can hold credentials under any name, so only the
    provider, mode and default_on values are kept."""
    fields: Final = _as_audit_mapping(guardrail)
    params: Final = _litellm_params_of(guardrail)
    return {
        **{key: fields[key] for key in _AUDITED_GUARDRAIL_FIELDS if fields.get(key) is not None},
        "litellm_params": {key: params[key] for key in _AUDITED_LITELLM_PARAMS if key in params},
    }


def _changed_litellm_param_names(before: object, after: object) -> tuple[str, ...]:
    """Names, never values, of the provider settings an update changed beyond the ones the snapshot shows."""
    old: Final = _litellm_params_of(before)
    new: Final = _litellm_params_of(after)
    return tuple(
        sorted(
            key
            for key in old.keys() | new.keys()
            if key not in _AUDITED_LITELLM_PARAMS and old.get(key) != new.get(key)
        )
    )


async def _audit_guardrail_change(
    *,
    guardrail_id: str,
    action: AUDIT_ACTIONS,
    user_api_key_dict: UserAPIKeyAuth,
    before: object = None,
    after: object = None,
) -> None:
    from litellm.proxy.proxy_server import litellm_proxy_admin_name

    if not is_audit_logging_enabled():
        return
    changed: Final = _changed_litellm_param_names(before, after) if before is not None and after is not None else ()
    await create_object_audit_log(
        object_id=guardrail_id,
        action=action,
        litellm_changed_by=None,
        user_api_key_dict=user_api_key_dict,
        litellm_proxy_admin_name=role_author(user_api_key_dict) or litellm_proxy_admin_name,
        table_name=LitellmTableNames.GUARDRAILS_TABLE_NAME,
        before_value=None if before is None else safe_dumps(_guardrail_audit_snapshot(before)),
        after_value=None
        if after is None
        else safe_dumps(
            {**_guardrail_audit_snapshot(after), **({"changed_litellm_params": list(changed)} if changed else {})}
        ),
    )


def _guardrails_table(
    prisma_client: "PrismaClient", *, use_writer: bool = False
) -> "TableActions[LiteLLM_GuardrailsTable]":
    return GuardrailsRepository(prisma_client, use_writer=use_writer).table


def _reason(error: object, caller: UserAPIKeyAuth) -> str:
    """``error``'s own words for a proxy admin. Its text can quote stored settings, so anyone else is told who can
    see it, and it goes to the log."""
    if caller.user_role == LitellmUserRoles.PROXY_ADMIN:
        return f"{error}"
    logged: Final = (
        error.errors(include_input=False, include_url=False) if isinstance(error, ValidationError) else error
    )
    verbose_proxy_logger.warning("A guardrail change made with a role failed: %s", logged)
    return "a proxy admin can see why"


def _written_guardrail(guardrail: Mapping[str, object], caller: UserAPIKeyAuth) -> Mapping[str, object]:
    """The saved guardrail as a write route answers it: whole for a proxy admin, without settings for a role."""
    if caller.user_role == LitellmUserRoles.PROXY_ADMIN:
        return guardrail
    return guardrail_for_role(guardrail)


async def _decide_submission(
    prisma_client: "PrismaClient",
    row: "LiteLLM_GuardrailsTable",
    decision: Literal["active", "rejected"],
    caller: UserAPIKeyAuth,
    expected_updated_at: str | None,
) -> "LiteLLM_GuardrailsTable | None":
    """A role decides another team's submission, and only the one it saw."""
    now: Final = datetime.now(timezone.utc)
    data: Final = {"status": decision, "reviewed_at": now, "updated_at": now}
    if caller.user_role == LitellmUserRoles.PROXY_ADMIN:
        return await _guardrails_table(prisma_client).update(where={"guardrail_id": row.guardrail_id}, data=data)
    if row.team_id is None:
        raise HTTPException(status_code=403, detail="Only team submissions can be reviewed by a role.")
    require(
        caller,
        decide_needs(
            decrypt_guardrail_litellm_params(_parse_json_field(row.litellm_params) or {}),
            (_parse_json_field(row.guardrail_info) or {}).get("submitted_by_user_id"),
            caller.user_id,
            # A submission comes in on a team key, whose user need not be whoever held the key.
            in_team=row.team_id in (caller.team_id, *await _get_user_team_ids(caller, fresh=True)),
            approving=decision == "active",
            every_team=team_guardrails_apply_to_all_teams(),
        ),
    )
    changed: Final = HTTPException(
        status_code=409, detail="This submission was changed or decided already. Reload it and try again."
    )
    if _as_time(expected_updated_at) != row.updated_at:
        raise changed
    decided: Final = await _guardrails_table(prisma_client, use_writer=True).update(
        where={"guardrail_id": row.guardrail_id, "status": "pending_review", "updated_at": row.updated_at}, data=data
    )
    if decided is None:
        raise changed
    return decided


def _as_time(value: str | None) -> datetime | None:
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00")) if value else None
    except ValueError:
        return None


async def _create_guardrail_row(prisma_client: "PrismaClient", data: Mapping[str, object]) -> "LiteLLM_GuardrailsTable":
    row: Final = await _guardrails_table(prisma_client).create(data=data)
    return row


async def _delete_guardrail_row(prisma_client: "PrismaClient", where: Mapping[str, object]) -> None:
    await _guardrails_table(prisma_client).delete(where=where)


async def _is_still_saved_at(prisma_client: "PrismaClient", guardrail_id: str, saved_at: object) -> bool:
    row: Final = await _guardrails_table(prisma_client, use_writer=True).find_unique(
        where={"guardrail_id": guardrail_id}
    )
    return row is not None and row.updated_at == saved_at


async def _find_team_guardrail_rows(
    prisma_client: "PrismaClient", where: Mapping[str, object]
) -> "Sequence[LiteLLM_GuardrailsTable]":
    rows: Final = await _guardrails_table(prisma_client).find_many(
        where=where,
        order={"created_at": "desc"},
    )
    return rows


def _get_guardrails_list_response(
    guardrails_config: list[dict],
) -> ListGuardrailsResponse:
    """
    Helper function to get the guardrails list response
    """
    guardrail_configs: Final[list[GuardrailInfoResponse]] = []
    for guardrail in guardrails_config:
        litellm_params = guardrail.get("litellm_params") or {}
        masked_params = _masked_guardrail_params(litellm_params)
        guardrail_info_response = GuardrailInfoResponse(
            guardrail_id=guardrail.get("guardrail_id"),
            guardrail_name=guardrail.get("guardrail_name"),
            guardrail_info=guardrail.get("guardrail_info"),
        )
        guardrail_info_response.litellm_params = parse_tolerant_litellm_params(
            with_tolerated_stream_scope(masked_params),
            guardrail_info_response.guardrail_name,
            params_model=BaseLitellmParams,
        )
        guardrail_configs.append(guardrail_info_response)
    return ListGuardrailsResponse(guardrails=guardrail_configs)


@router.get(
    "/guardrails/list",
    tags=["Guardrails"],
    dependencies=[Depends(user_api_key_auth)],
    response_model=ListGuardrailsResponse,
)
async def list_guardrails():
    """
    List the guardrails that are available on the proxy server

    👉 [Guardrail docs](https://docs.litellm.ai/docs/proxy/guardrails/quick_start)

    Example Request:
    ```bash
    curl -X GET "http://localhost:4000/guardrails/list" -H "Authorization: Bearer <your_api_key>"
    ```

    Example Response:
    ```json
    {
        "guardrails": [
            {
            "guardrail_name": "bedrock-pre-guard",
            "guardrail_info": {
                "params": [
                {
                    "name": "toxicity_score",
                    "type": "float",
                    "description": "Score between 0-1 indicating content toxicity level"
                },
                {
                    "name": "pii_detection",
                    "type": "boolean"
                }
                ]
            }
            }
        ]
    }
    ```
    """
    from litellm.proxy.proxy_server import proxy_config

    config: Final = proxy_config.config

    _guardrails_config: Final = cast(list[dict] | None, config.get("guardrails"))

    if _guardrails_config is None:
        return _get_guardrails_list_response([])

    return _get_guardrails_list_response(_guardrails_config)


async def _let_in_by_role(request: Request) -> bool:
    return opened_by_role(request)


# A role alone shows no guardrail's settings, not even of the caller's own teams. Resolved after the caller.
_LetInByRole: TypeAlias = Annotated[bool, Depends(_let_in_by_role)]


def _listed_for_role(guardrail: Guardrail, location: Literal["db", "config"]) -> GuardrailInfoResponse:
    seen: Final = guardrail_for_role(_as_str_object_mapping(guardrail))
    return GuardrailInfoResponse(**seen, guardrail_definition_location=location)


@router.get(
    "/v2/guardrails/list",
    tags=["Guardrails"],
    response_model=ListGuardrailsResponse,
)
@role_route(Permission.GUARDRAIL_READ)
async def list_guardrails_v2(
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
    let_in_by_role: _LetInByRole = False,
    usable_only: Annotated[
        bool, Query(description="List only the guardrails that run for you, leaving out those you can only read")
    ] = False,
):
    """
    List the guardrails that are available in the database using GuardrailRegistry

    👉 [Guardrail docs](https://docs.litellm.ai/docs/proxy/guardrails/quick_start)

    Example Request:
    ```bash
    curl -X GET "http://localhost:4000/v2/guardrails/list" -H "Authorization: Bearer <your_api_key>"
    ```

    Example Response:
    ```json
    {
        "guardrails": [
            {
                "guardrail_id": "123e4567-e89b-12d3-a456-426614174000",
                "guardrail_name": "my-bedrock-guard",
                "litellm_params": {
                    "guardrail": "bedrock",
                    "mode": "pre_call",
                    "guardrailIdentifier": "ff6ujrregl1q",
                    "guardrailVersion": "DRAFT",
                    "default_on": true
                },
                "guardrail_info": {
                    "description": "Bedrock content moderation guardrail"
                }
            }
        ]
    }
    ```
    """
    from litellm.proxy.guardrails.guardrail_registry import IN_MEMORY_GUARDRAIL_HANDLER
    from litellm.proxy.proxy_server import prisma_client

    is_admin: Final = user_api_key_has_admin_view(user_api_key_dict)
    # A picker asks for "true": what a role adds can be read, but does not run for the caller.
    reads_all: Final = not is_admin and may(user_api_key_dict, Permission.GUARDRAIL_READ) and not usable_only

    try:
        other_teams: Final[list[GuardrailInfoResponse]] = []  # mutable-ok: filled beside main's two lists
        guardrails = (
            await GUARDRAIL_REGISTRY.get_all_guardrails_from_db(prisma_client=prisma_client)
            if prisma_client is not None
            else []
        )

        excluded_guardrail_ids: Final[set[str | None]] = set()
        if not is_admin:
            caller_team_ids: Final = await _get_user_team_ids(user_api_key_dict)
            allowed: Final[list[Guardrail]] = []
            for g in guardrails:
                g_team_id = g.get("team_id")
                if not let_in_by_role and (g_team_id is None or g_team_id in caller_team_ids):
                    allowed.append(g)
                else:
                    gid = g.get("guardrail_id")
                    if gid:
                        excluded_guardrail_ids.add(gid)
                    if reads_all:
                        other_teams.append(_listed_for_role(g, "db"))
            guardrails = allowed

        guardrail_configs: Final[list[GuardrailInfoResponse]] = []
        seen_guardrail_ids: Final[set[str | None]] = excluded_guardrail_ids.copy()
        for guardrail in guardrails:
            litellm_params: LitellmParams | dict | None = guardrail.get("litellm_params")
            litellm_params_dict = (
                litellm_params.model_dump(exclude_none=True)
                if isinstance(litellm_params, LitellmParams)
                else litellm_params
            ) or {}
            masked_litellm_params_dict = _masked_guardrail_params(litellm_params_dict)
            masked_litellm_params = (
                parse_tolerant_litellm_params(
                    with_tolerated_stream_scope(masked_litellm_params_dict),
                    guardrail.get("guardrail_name") or "Unknown",
                    params_model=BaseLitellmParams,
                )
                if masked_litellm_params_dict
                else None
            )
            guardrail_configs.append(
                GuardrailInfoResponse(
                    guardrail_id=guardrail.get("guardrail_id"),
                    guardrail_name=guardrail.get("guardrail_name"),
                    litellm_params=masked_litellm_params,
                    guardrail_info=guardrail.get("guardrail_info"),
                    created_at=guardrail.get("created_at"),
                    updated_at=guardrail.get("updated_at"),
                    guardrail_definition_location="db",
                )
            )
            seen_guardrail_ids.add(guardrail.get("guardrail_id"))

        # get guardrails initialized on litellm config.yaml
        in_memory_guardrails: Final = IN_MEMORY_GUARDRAIL_HANDLER.list_in_memory_guardrails()
        for guardrail in in_memory_guardrails:
            gid = guardrail.get("guardrail_id")
            if gid in seen_guardrail_ids:
                continue
            # Skip stale DB-backed entries — the DB row was deleted (likely by
            # another pod) and reconciliation hasn't fired yet on this pod.
            if gid is not None and IN_MEMORY_GUARDRAIL_HANDLER.get_source(gid) == "db":
                continue
            if not is_admin:
                g_team_id = guardrail.get("team_id")
                if let_in_by_role or (g_team_id is not None and g_team_id not in caller_team_ids):
                    if reads_all:
                        other_teams.append(_listed_for_role(guardrail, "config"))
                    continue
            in_memory_litellm_params_raw = guardrail.get("litellm_params")
            in_memory_litellm_params_dict = (
                in_memory_litellm_params_raw.model_dump(exclude_none=True)
                if isinstance(in_memory_litellm_params_raw, LitellmParams)
                else in_memory_litellm_params_raw
            ) or {}
            masked_in_memory_litellm_params = _masked_guardrail_params(in_memory_litellm_params_dict)
            masked_in_memory_litellm_params_typed = (
                parse_tolerant_litellm_params(
                    with_tolerated_stream_scope(masked_in_memory_litellm_params),
                    guardrail.get("guardrail_name") or "Unknown",
                    params_model=BaseLitellmParams,
                )
                if masked_in_memory_litellm_params
                else None
            )
            guardrail_configs.append(
                GuardrailInfoResponse(
                    guardrail_id=guardrail.get("guardrail_id"),
                    guardrail_name=guardrail.get("guardrail_name"),
                    litellm_params=masked_in_memory_litellm_params_typed,
                    guardrail_info=dict(guardrail.get("guardrail_info") or {}),
                    guardrail_definition_location="config",
                )
            )
            seen_guardrail_ids.add(gid)

        if other_teams:
            # The typed answer would fill in settings a role is not shown, which would then come back as changes.
            return JSONResponse(
                content={
                    "guardrails": [
                        *(each.model_dump(mode="json") for each in guardrail_configs),
                        *(each.model_dump(mode="json", exclude_unset=True) for each in other_teams),
                    ]
                }
            )
        return ListGuardrailsResponse(guardrails=[*guardrail_configs, *other_teams])
    except Exception as e:
        verbose_proxy_logger.exception("Error getting guardrails from db: %s", e)
        raise HTTPException(status_code=500, detail=str(e))


def _signer_options_error(guardrail: Guardrail) -> str | None:
    from litellm.proxy.guardrails.guardrail_hooks.mcp_jwt_signer import invalid_options_reason

    litellm_params: Final = guardrail["litellm_params"]
    if litellm_params.guardrail != SupportedGuardrailIntegrations.MCP_JWT_SIGNER.value:
        return None
    return invalid_options_reason(litellm_params, guardrail)


def _same_json(sent: object, stored: object) -> bool:
    return json.dumps(sent, sort_keys=True, default=str) == json.dumps(stored, sort_keys=True, default=str)


def _reject_invalid_signer_update(
    guardrail: Guardrail, caller: UserAPIKeyAuth, *, changed_params: Iterable[str] | None = None
) -> None:
    changed: Final = None if changed_params is None else frozenset(changed_params)
    switches_off: Final = changed == _SIGNER_SWITCH_PARAMS and not guardrail["litellm_params"].default_on
    if changed is not None and (not changed or switches_off):
        return
    options_error: Final = _signer_options_error(guardrail)
    if options_error is not None:
        raise HTTPException(
            status_code=422,
            detail=f"Invalid guardrail configuration, update rejected: {_reason(options_error, caller)}",
        )


async def _save_admin_guardrail(
    guardrail: Guardrail,
    prisma_client: "PrismaClient",
    *,
    guardrail_id: str | None = None,
    preserve_activation: bool = False,
    expected_updated_at: object = None,
) -> Guardrail:
    from litellm.proxy.guardrails.guardrail_registry import IN_MEMORY_GUARDRAIL_HANDLER

    mounted: Final = mounted_guardrail_class(guardrail)
    prepared: Final = (
        IN_MEMORY_GUARDRAIL_HANDLER.prepare_mounted_guardrail(guardrail, guardrail_id=guardrail_id)
        if mounted is not None and not preserve_activation
        else None
    )
    activation: Final = prepared.class_name if prepared is not None else None
    update: Final = (
        GUARDRAIL_REGISTRY.update_guardrail_in_db
        if expected_updated_at is None
        else partial(GUARDRAIL_REGISTRY.update_guardrail_in_db, expected_updated_at=expected_updated_at)
    )
    saved: Final = (
        await GUARDRAIL_REGISTRY.add_guardrail_to_db(
            guardrail=guardrail, prisma_client=prisma_client, activated_mounted_class=activation
        )
        if guardrail_id is None
        else await update(
            guardrail_id=guardrail_id,
            guardrail=guardrail,
            prisma_client=prisma_client,
            activated_mounted_class=activation,
            preserve_activation=mounted is not None and preserve_activation,
        )
    )
    saved_id: Final = _as_str_object_mapping(saved).get("guardrail_id")
    if prepared is not None and isinstance(saved_id, str):
        IN_MEMORY_GUARDRAIL_HANDLER.install_mounted_guardrail(saved_id, guardrail, prepared)
    return saved


class CreateGuardrailRequest(LiteLLMBaseModel):
    guardrail: Guardrail


@router.post(
    "/guardrails",
    tags=["Guardrails"],
)
@role_route(Permission.GUARDRAIL_CREATE)
async def create_guardrail(
    request: CreateGuardrailRequest,
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
):
    """
    Create a new guardrail

    👉 [Guardrail docs](https://docs.litellm.ai/docs/proxy/guardrails/quick_start)

    Example Request:
    ```bash
    curl -X POST "http://localhost:4000/guardrails" \\
        -H "Authorization: Bearer <your_api_key>" \\
        -H "Content-Type: application/json" \\
        -d '{
            "guardrail": {
                "guardrail_name": "my-bedrock-guard",
                "litellm_params": {
                    "guardrail": "bedrock",
                    "mode": "pre_call",
                    "guardrailIdentifier": "ff6ujrregl1q",
                    "guardrailVersion": "DRAFT",
                    "default_on": true
                },
                "guardrail_info": {
                    "description": "Bedrock content moderation guardrail"
                }
            }
        }'
    ```

    Example Response:
    ```json
    {
        "guardrail_id": "123e4567-e89b-12d3-a456-426614174000",
        "guardrail_name": "my-bedrock-guard",
        "litellm_params": {
            "guardrail": "bedrock",
            "mode": "pre_call",
            "guardrailIdentifier": "ff6ujrregl1q",
            "guardrailVersion": "DRAFT",
            "default_on": true
        },
        "guardrail_info": {
            "description": "Bedrock content moderation guardrail"
        },
        "created_at": "2023-11-09T12:34:56.789Z",
        "updated_at": "2023-11-09T12:34:56.789Z"
    }
    ```
    """
    from litellm.proxy.guardrails.guardrail_registry import IN_MEMORY_GUARDRAIL_HANDLER
    from litellm.proxy.proxy_server import prisma_client

    if not may(user_api_key_dict, Permission.GUARDRAIL_CREATE):
        raise HTTPException(
            status_code=403,
            detail="Admin access required to manage guardrails",
        )

    if prisma_client is None:
        raise HTTPException(status_code=500, detail="Prisma client not initialized")

    guardrail: Final = cast(  # cast-ok: request.guardrail minus team_id keeps the Guardrail shape
        Guardrail, {key: value for key, value in request.guardrail.items() if key != "team_id"}
    )
    _reject_encrypted_litellm_params(guardrail.get("litellm_params"))
    if user_api_key_dict.user_role != LitellmUserRoles.PROXY_ADMIN:
        require(user_api_key_dict, create_needs(_as_str_object_mapping(guardrail)))
    options_error: Final = _signer_options_error(guardrail)
    if options_error is not None:
        raise HTTPException(
            status_code=400, detail=f"Guardrail configuration error: {_reason(options_error, user_api_key_dict)}"
        )

    try:
        result = await _save_admin_guardrail(guardrail=guardrail, prisma_client=prisma_client)

        guardrail_name: Final = result.get("guardrail_name", "Unknown")
        guardrail_id: Final = result.get("guardrail_id", "Unknown")

        try:
            IN_MEMORY_GUARDRAIL_HANDLER.initialize_guardrail(
                guardrail=result,
                source="db",
                reject_invalid_logging_only_scope=True,
            )
            verbose_proxy_logger.info(
                "Immediate sync: Successfully initialized guardrail '%s' (ID: %s)", guardrail_name, guardrail_id
            )
        except (ValueError, TypeError, re.error, CustomCodeCompilationError, GuardrailSetupError) as init_error:
            # Configuration error — roll back the DB write so the guardrail isn't orphaned
            if prisma_client is not None:
                try:
                    await _delete_guardrail_row(prisma_client, where={"guardrail_id": guardrail_id})
                except Exception as rollback_err:
                    verbose_proxy_logger.warning("Rollback failed for guardrail '%s': %s", guardrail_id, rollback_err)
            raise HTTPException(
                status_code=400,
                detail=f"Guardrail configuration error: {_reason(init_error, user_api_key_dict)}",
            )
        except Exception as init_error:
            verbose_proxy_logger.warning(
                "Immediate sync: Failed to initialize guardrail '%s' (ID: %s) in memory: %s",
                guardrail_name,
                guardrail_id,
                init_error,
            )

        await _audit_guardrail_change(
            guardrail_id=str(guardrail_id),
            action="created",
            user_api_key_dict=user_api_key_dict,
            after={**result, "status": _NEW_GUARDRAIL_STATUS},
        )
        return _written_guardrail(result, user_api_key_dict)
    except MountedGuardrailError as exc:
        raise HTTPException(
            status_code=400, detail=f"Guardrail configuration error: {_reason(exc, user_api_key_dict)}"
        ) from exc
    except HTTPException:
        raise
    except Exception as e:
        verbose_proxy_logger.exception("Error adding guardrail to db: %s", e)
        raise HTTPException(status_code=500, detail=_reason(e, user_api_key_dict))


class UpdateGuardrailRequest(LiteLLMBaseModel):
    guardrail: Guardrail


@router.put(
    "/guardrails/{guardrail_id}",
    tags=["Guardrails"],
)
async def update_guardrail(
    guardrail_id: str,
    request: UpdateGuardrailRequest,
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
):
    """
    Update an existing guardrail

    👉 [Guardrail docs](https://docs.litellm.ai/docs/proxy/guardrails/quick_start)

    Example Request:
    ```bash
    curl -X PUT "http://localhost:4000/guardrails/123e4567-e89b-12d3-a456-426614174000" \\
        -H "Authorization: Bearer <your_api_key>" \\
        -H "Content-Type: application/json" \\
        -d '{
            "guardrail": {
                "guardrail_name": "updated-bedrock-guard",
                "litellm_params": {
                    "guardrail": "bedrock",
                    "mode": "pre_call",
                    "guardrailIdentifier": "ff6ujrregl1q",
                    "guardrailVersion": "1.0",
                    "default_on": true
                },
                "guardrail_info": {
                    "description": "Updated Bedrock content moderation guardrail"
                }
            }
        }'
    ```

    Example Response:
    ```json
    {
        "guardrail_id": "123e4567-e89b-12d3-a456-426614174000",
        "guardrail_name": "updated-bedrock-guard",
        "litellm_params": {
            "guardrail": "bedrock",
            "mode": "pre_call",
            "guardrailIdentifier": "ff6ujrregl1q",
            "guardrailVersion": "1.0",
            "default_on": true
        },
        "guardrail_info": {
            "description": "Updated Bedrock content moderation guardrail"
        },
        "created_at": "2023-11-09T12:34:56.789Z",
        "updated_at": "2023-11-09T13:45:12.345Z"
    }
    ```
    """
    from litellm.proxy.guardrails.guardrail_registry import IN_MEMORY_GUARDRAIL_HANDLER
    from litellm.proxy.proxy_server import prisma_client

    if user_api_key_dict.user_role != LitellmUserRoles.PROXY_ADMIN:
        raise HTTPException(
            status_code=403,
            detail="Admin access required to manage guardrails",
        )

    if prisma_client is None:
        raise HTTPException(status_code=500, detail="Prisma client not initialized")

    _reject_encrypted_litellm_params(request.guardrail.get("litellm_params"))

    try:
        # Check if guardrail exists
        existing_guardrail: Final = await GUARDRAIL_REGISTRY.get_guardrail_by_id_from_db(
            guardrail_id=guardrail_id, prisma_client=prisma_client
        )

        if existing_guardrail is None:
            raise HTTPException(status_code=404, detail=f"Guardrail with ID {guardrail_id} not found")
        _reject_invalid_signer_update(request.guardrail, user_api_key_dict)

        requested_guardrail: Final[Guardrail] = {
            **request.guardrail,
            "litellm_params": LitellmParams(
                **_with_stored_masked_values(
                    request.guardrail["litellm_params"].model_dump(exclude_unset=True),
                    as_str_mapping(_as_str_object_mapping(existing_guardrail).get("litellm_params")) or {},
                )
            ),
        }
        result: Final = _as_str_object_mapping(
            await _save_admin_guardrail(
                guardrail_id=guardrail_id,
                guardrail=requested_guardrail,
                prisma_client=prisma_client,
            )
        )

        guardrail_name: Final = result.get("guardrail_name", "Unknown")
        saved_guardrail: Final = copy.deepcopy(dict(result))

        try:
            IN_MEMORY_GUARDRAIL_HANDLER.sync_guardrail_from_db(
                guardrail=cast(Guardrail, result),
                reject_invalid_logging_only_scope=True,
            )
            verbose_proxy_logger.info(
                "Immediate sync: Successfully updated guardrail '%s' (ID: %s)", guardrail_name, guardrail_id
            )
        except (ValueError, TypeError) as update_error:
            # The new config is invalid (a raising guardrail __init__):
            # reinitialize_guardrail already restored the previous live instance, but
            # update_guardrail_in_db above already persisted the rejected config to
            # the DB. Roll that back too, so the DB and the live guardrail never
            # disagree about what's actually enforcing, and surface the rejection to
            # the caller instead of a misleading 200.
            await GUARDRAIL_REGISTRY.update_guardrail_in_db(
                guardrail_id=guardrail_id,
                guardrail=existing_guardrail,
                prisma_client=prisma_client,
            )
            raise HTTPException(
                status_code=422,
                detail=f"Invalid guardrail configuration, update rejected: {update_error}",
            ) from update_error
        except Exception as update_error:
            verbose_proxy_logger.warning(
                "Immediate sync: Failed to update '%s' (ID: %s) in memory: %s",
                guardrail_name,
                guardrail_id,
                update_error,
            )

        await _audit_guardrail_change(
            guardrail_id=guardrail_id,
            action="updated",
            user_api_key_dict=user_api_key_dict,
            before=existing_guardrail,
            after=saved_guardrail,
        )
        return result
    except MountedGuardrailError as exc:
        raise HTTPException(status_code=422, detail=f"Invalid guardrail configuration, update rejected: {exc}") from exc
    except HTTPException as e:
        raise e
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.delete(
    "/guardrails/{guardrail_id}",
    tags=["Guardrails"],
)
@role_route(Permission.GUARDRAIL_DELETE)
async def delete_guardrail(
    guardrail_id: str,
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
):
    """
    Delete a guardrail

    👉 [Guardrail docs](https://docs.litellm.ai/docs/proxy/guardrails/quick_start)

    Example Request:
    ```bash
    curl -X DELETE "http://localhost:4000/guardrails/123e4567-e89b-12d3-a456-426614174000" \\
        -H "Authorization: Bearer <your_api_key>"
    ```

    Example Response:
    ```json
    {
        "message": "Guardrail 123e4567-e89b-12d3-a456-426614174000 deleted successfully"
    }
    ```
    """
    from litellm.proxy.guardrails.guardrail_registry import IN_MEMORY_GUARDRAIL_HANDLER
    from litellm.proxy.proxy_server import prisma_client

    if not may(user_api_key_dict, Permission.GUARDRAIL_DELETE):
        raise HTTPException(
            status_code=403,
            detail="Admin access required to manage guardrails",
        )

    if prisma_client is None:
        raise HTTPException(status_code=500, detail="Prisma client not initialized")

    try:
        # Check if guardrail exists
        existing_guardrail: Final = await GUARDRAIL_REGISTRY.get_guardrail_by_id_from_db(
            guardrail_id=guardrail_id, prisma_client=prisma_client
        )

        if existing_guardrail is None:
            raise HTTPException(status_code=404, detail=f"Guardrail with ID {guardrail_id} not found")

        result: Final = await GUARDRAIL_REGISTRY.delete_guardrail_from_db(
            guardrail_id=guardrail_id, prisma_client=prisma_client
        )

        guardrail_name: Final = result.get("guardrail_name", "Unknown")

        try:
            IN_MEMORY_GUARDRAIL_HANDLER.delete_in_memory_guardrail(
                guardrail_id=guardrail_id,
            )
            verbose_proxy_logger.info(
                "Immediate sync: Successfully removed guardrail '%s' (ID: %s) from memory", guardrail_name, guardrail_id
            )
        except Exception as delete_error:
            verbose_proxy_logger.warning(
                "Immediate sync: Failed to remove guardrail '%s' (ID: %s) from memory: %s",
                guardrail_name,
                guardrail_id,
                delete_error,
            )

        await _audit_guardrail_change(
            guardrail_id=guardrail_id,
            action="deleted",
            user_api_key_dict=user_api_key_dict,
            before=existing_guardrail,
        )
        return result
    except HTTPException as e:
        raise e
    except Exception as e:
        raise HTTPException(status_code=500, detail=_reason(e, user_api_key_dict))


# --- Team guardrail registration (Generic Guardrail API spec) ---

GENERIC_GUARDRAIL_API: Final = "generic_guardrail_api"


class RegisterGuardrailRequest(LiteLLMBaseModel):
    """Request body for POST /guardrails/register. Follows Generic Guardrail API config."""

    guardrail_name: str
    litellm_params: dict[str, object]  # guardrail, mode, api_base required; api_key, headers, etc. optional
    guardrail_info: dict[str, object] | None = None
    team_id: str | None = None

    def get_litellm_params_dict(self) -> Mapping[str, object]:
        return dict(self.litellm_params)


def _parsed_api_base(api_base: object) -> ParseResult | ParseResultBytes:
    return urlparse(  # pyright: ignore[reportCallIssue, reportUnknownVariableType]  # urlparse raises its own error
        api_base  # pyright: ignore[reportArgumentType]  # urlparse raises its own error
    )


class RegisterGuardrailResponse(LiteLLMBaseModel):
    guardrail_id: str
    guardrail_name: str
    status: str
    submitted_at: datetime | None = None


class GuardrailSubmissionSummary(LiteLLMBaseModel):
    total: int
    pending_review: int
    active: int
    rejected: int


class GuardrailSubmissionItem(LiteLLMBaseModel):
    guardrail_id: str
    guardrail_name: str
    status: str  # pending_review | active | rejected
    team_id: str | None = None
    team_guardrail: bool = (
        False  # True when submitted via team (team_id set); use to distinguish team vs regular guardrails
    )
    litellm_params: dict[str, object] | None = None
    guardrail_info: dict[str, object] | None = None
    submitted_by_user_id: str | None = None
    submitted_by_email: str | None = None
    submitted_at: datetime | None = None
    reviewed_at: datetime | None = None
    created_at: datetime | None = None
    updated_at: datetime | None = None


class ListGuardrailSubmissionsResponse(LiteLLMBaseModel):
    submissions: list[GuardrailSubmissionItem]
    summary: GuardrailSubmissionSummary


@router.post(
    "/guardrails/register",
    tags=["Guardrails"],
    response_model=RegisterGuardrailResponse,
)
async def register_guardrail(
    request: RegisterGuardrailRequest,
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
):
    """
    Register a guardrail for onboarding (team submission).

    Accepts a guardrail config in the
    [Generic Guardrail API](https://docs.litellm.ai/docs/adding_provider/generic_guardrail_api) format.
    The submission is stored with status `pending_review` until an admin approves it.
    """
    from litellm.proxy.proxy_server import prisma_client

    if prisma_client is None:
        raise HTTPException(status_code=500, detail="Prisma client not initialized")

    # Resolve team_id: prefer request body, fall back to API key's team
    team_id: Final = request.team_id or user_api_key_dict.team_id
    if not team_id:
        raise HTTPException(
            status_code=400,
            detail="team_id is required. Provide it in the request body or use a team-scoped API key.",
        )

    # Validate team membership for non-admin users when team differs from key
    is_admin: Final = user_api_key_dict.user_role == LitellmUserRoles.PROXY_ADMIN
    if not is_admin and team_id != user_api_key_dict.team_id:
        user_team_ids: Final = await _get_user_team_ids(user_api_key_dict)
        if team_id not in user_team_ids:
            raise HTTPException(
                status_code=403,
                detail=f"You are not a member of team {team_id!r}",
            )

    params: Final = request.get_litellm_params_dict()
    _reject_encrypted_litellm_params(params)
    if params.get("guardrail") != GENERIC_GUARDRAIL_API:
        raise HTTPException(
            status_code=400,
            detail=f"Only guardrails with litellm_params.guardrail={GENERIC_GUARDRAIL_API!r} are accepted for registration",
        )
    api_base: Final = params.get("api_base")
    if not isinstance(api_base, str) or not api_base:
        raise HTTPException(
            status_code=400,
            detail="litellm_params.api_base is required for generic_guardrail_api",
        )
    parsed: Final = _parsed_api_base(api_base)
    if parsed.scheme not in ("http", "https"):
        raise HTTPException(
            status_code=400,
            detail="litellm_params.api_base must use http or https scheme",
        )
    if not parsed.hostname:
        raise HTTPException(
            status_code=400,
            detail="litellm_params.api_base must contain a valid hostname",
        )
    try:
        await async_validate_outbound_url(api_base)
    except SSRFError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    mode: Final = params.get("mode")
    if mode is None:
        raise HTTPException(
            status_code=400,
            detail="litellm_params.mode is required (e.g. pre_call, post_call)",
        )

    try:
        existing = await _guardrails_table(prisma_client).find_unique(where={"guardrail_name": request.guardrail_name})
        if existing is not None:
            raise HTTPException(
                status_code=400,
                detail=f"Guardrail with name {request.guardrail_name!r} already exists",
            )
    except HTTPException:
        raise
    except Exception as e:
        verbose_proxy_logger.exception("Error checking guardrail name uniqueness: %s", e)
        raise HTTPException(status_code=500, detail=str(e))

    now: Final = datetime.now(timezone.utc)
    litellm_params_str: Final = safe_dumps(encrypt_guardrail_litellm_params(params))
    guardrail_info: Final = dict(request.guardrail_info or {})
    guardrail_info["submitted_by_user_id"] = user_api_key_dict.user_id
    guardrail_info["submitted_by_email"] = user_api_key_dict.user_email
    guardrail_info["team_guardrail"] = True  # Mark as team submission for filtering/display
    guardrail_info_str: Final = safe_dumps(guardrail_info)

    try:
        created: Final = await _create_guardrail_row(
            prisma_client,
            data={
                "guardrail_name": request.guardrail_name,
                "litellm_params": litellm_params_str,
                "guardrail_info": guardrail_info_str,
                "status": "pending_review",
                "team_id": team_id,
                "submitted_at": now,
                "created_at": now,
                "updated_at": now,
            },
        )
        await _audit_guardrail_change(
            guardrail_id=created.guardrail_id,
            action="created",
            user_api_key_dict=user_api_key_dict,
            after=created,
        )
        return RegisterGuardrailResponse(
            guardrail_id=created.guardrail_id,
            guardrail_name=created.guardrail_name,
            status=created.status,
            submitted_at=created.submitted_at,
        )
    except Exception as e:
        verbose_proxy_logger.exception("Error registering guardrail: %s", e)
        raise HTTPException(status_code=500, detail=str(e))


def _parse_json_field(value: object) -> dict[str, Any] | None:
    if value is None:
        return None
    if isinstance(value, dict):
        return value
    if isinstance(value, str):
        try:
            return json.loads(value)
        except Exception:
            return None
    return None


async def _get_user_team_ids(user_api_key_dict: UserAPIKeyAuth, *, fresh: bool = False) -> list[str]:
    """Return the list of team_ids the caller belongs to (empty list if none)."""
    from litellm.proxy.auth.auth_checks import get_user_object
    from litellm.proxy.proxy_server import (
        prisma_client,
        proxy_logging_obj,
        user_api_key_cache,
    )

    if not user_api_key_dict.user_id or prisma_client is None:
        return []
    try:
        user_obj: Final = await get_user_object(
            user_id=user_api_key_dict.user_id,
            prisma_client=prisma_client,
            user_api_key_cache=user_api_key_cache,
            user_id_upsert=False,
            parent_otel_span=user_api_key_dict.parent_otel_span,
            proxy_logging_obj=proxy_logging_obj,
            check_db_only=fresh or None,
        )
    except UserNotFoundError:
        return []
    if user_obj is None or not user_obj.teams:
        return []
    return [t for t in user_obj.teams if t]


def _row_to_submission_item(row: "LiteLLM_GuardrailsTable") -> GuardrailSubmissionItem:
    guardrail_info: Final = _parse_json_field(row.guardrail_info) or {}
    team_guardrail: Final = row.team_id is not None
    raw_params: Final = decrypt_guardrail_litellm_params(_parse_json_field(row.litellm_params) or {})
    masked_params: Final = _masked_guardrail_params(raw_params)
    return GuardrailSubmissionItem(
        guardrail_id=row.guardrail_id,
        guardrail_name=row.guardrail_name,
        status=row.status or "active",
        team_id=row.team_id,
        team_guardrail=team_guardrail,
        litellm_params=dict(masked_params),
        guardrail_info=guardrail_info,
        submitted_by_user_id=guardrail_info.get("submitted_by_user_id"),
        submitted_by_email=guardrail_info.get("submitted_by_email"),
        submitted_at=getattr(row, "submitted_at", None),
        reviewed_at=getattr(row, "reviewed_at", None),
        created_at=row.created_at,
        updated_at=row.updated_at,
    )


def _submission_for_role(row: "LiteLLM_GuardrailsTable") -> GuardrailSubmissionItem:
    """Another team's submission. Who sent it and its address are shown only until it is decided."""
    item: Final = _row_to_submission_item(row)
    reviewing: Final = row.status == "pending_review"
    seen: Final = guardrail_for_role(item.model_dump(), reviewing=reviewing)
    return item.model_copy(
        update={
            "litellm_params": seen["litellm_params"],
            "guardrail_info": seen["guardrail_info"],
            "submitted_by_user_id": item.submitted_by_user_id if reviewing else None,
            "submitted_by_email": None,
        }
    )


@router.get(
    "/guardrails/submissions",
    tags=["Guardrails"],
    response_model=ListGuardrailSubmissionsResponse,
)
@role_route(Permission.GUARDRAIL_SUBMISSION_READ)
async def list_guardrail_submissions(
    status: str | None = None,
    team_id: str | None = None,
    search: str | None = None,
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
):
    """
    List team guardrail submissions. Returns only guardrails with a team_id.

    Admins see all submissions. Non-admin users see submissions for teams they are
    a member of.

    Status values: pending_review (team-registered, awaiting approval), active (approved), rejected.

    Optional filters:
    - status: pending_review | active | rejected
    - team_id: filter by specific team (non-admins must be a member of that team)
    - search: name/description
    """
    from litellm.proxy.proxy_server import prisma_client

    if prisma_client is None:
        raise HTTPException(status_code=500, detail="Prisma client not initialized")

    # Admin Viewer follows the read-parity rule: see all submissions like a
    # Proxy Admin would (no writes — registration / approval still gated
    # elsewhere by their own per-action checks).
    is_admin: Final = user_api_key_has_admin_view(user_api_key_dict)
    reads_all: Final = not is_admin and may(user_api_key_dict, Permission.GUARDRAIL_SUBMISSION_READ)
    own_team_ids: Final = None if is_admin else await _get_user_team_ids(user_api_key_dict)
    visible_team_ids: Final = None if reads_all else own_team_ids
    if visible_team_ids is not None and team_id is not None and team_id not in visible_team_ids:
        raise HTTPException(
            status_code=403,
            detail=f"You are not a member of team {team_id!r}",
        )

    try:
        where_clause: Final[dict[str, object]] = {"team_id": {"not": None}}
        if visible_team_ids is not None:
            if not visible_team_ids:
                # Non-admin with no team memberships: nothing visible.
                return ListGuardrailSubmissionsResponse(
                    submissions=[],
                    summary=GuardrailSubmissionSummary(total=0, pending_review=0, active=0, rejected=0),
                )
            where_clause["team_id"] = {"in": visible_team_ids}

        # Single query: fetch team guardrails visible to the caller
        all_team_rows: Final = await _find_team_guardrail_rows(prisma_client, where_clause)

        # Derive summary counts from the full result set
        total: Final = len(all_team_rows)
        pending_review: Final = sum(1 for r in all_team_rows if (r.status or "active") == "pending_review")
        active_count: Final = sum(1 for r in all_team_rows if (r.status or "active") == "active")
        rejected: Final = sum(1 for r in all_team_rows if (r.status or "active") == "rejected")

        # Apply filters to get the submissions list
        def is_own(row: "LiteLLM_GuardrailsTable") -> bool:
            return own_team_ids is None or row.team_id in own_team_ids

        def searchable_text(row: "LiteLLM_GuardrailsTable", stored: str) -> str:
            """All of an unparsed ``guardrail_info`` for a row the caller sees whole, else only its description."""
            return stored if is_own(row) else str(as_fields(_parse_json_field(stored)).get("description", ""))

        rows = all_team_rows
        if status:
            rows = [r for r in rows if r.status == status]
        if team_id:
            rows = [r for r in rows if r.team_id == team_id]
        if search:
            search_lower: Final = search.lower()
            rows = [
                r
                for r in rows
                if search_lower in (r.guardrail_name or "").lower()
                or (
                    isinstance(r.guardrail_info, dict)
                    and search_lower in str((r.guardrail_info or {}).get("description", "")).lower()
                )
                or (isinstance(r.guardrail_info, str) and search_lower in searchable_text(r, r.guardrail_info).lower())
            ]

        items: Final = [_row_to_submission_item(r) if is_own(r) else _submission_for_role(r) for r in rows]
        return ListGuardrailSubmissionsResponse(
            submissions=items,
            summary=GuardrailSubmissionSummary(
                total=total,
                pending_review=pending_review,
                active=active_count,
                rejected=rejected,
            ),
        )
    except Exception as e:
        verbose_proxy_logger.exception("Error listing guardrail submissions: %s", e)
        raise HTTPException(status_code=500, detail=str(e))


@router.get(
    "/guardrails/submissions/{guardrail_id}",
    tags=["Guardrails"],
    response_model=GuardrailSubmissionItem,
)
@role_route(Permission.GUARDRAIL_SUBMISSION_READ)
async def get_guardrail_submission(
    guardrail_id: str,
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
):
    """Get a single guardrail submission by id. Non-admins may only access submissions for teams they belong to."""
    from litellm.proxy.proxy_server import prisma_client

    if prisma_client is None:
        raise HTTPException(status_code=500, detail="Prisma client not initialized")

    is_admin: Final = user_api_key_has_admin_view(user_api_key_dict)

    try:
        row: Final = await _guardrails_table(prisma_client).find_unique(where={"guardrail_id": guardrail_id})
        if row is None:
            raise HTTPException(status_code=404, detail="Guardrail submission not found")
        if not is_admin:
            visible_team_ids: Final = await _get_user_team_ids(user_api_key_dict)
            if row.team_id is None or row.team_id not in visible_team_ids:
                if row.team_id is not None and may(user_api_key_dict, Permission.GUARDRAIL_SUBMISSION_READ):
                    return _submission_for_role(row)
                raise HTTPException(
                    status_code=403,
                    detail="You are not a member of the team that owns this submission",
                )
        return _row_to_submission_item(row)
    except HTTPException:
        raise
    except Exception as e:
        verbose_proxy_logger.exception("Error getting guardrail submission: %s", e)
        raise HTTPException(status_code=500, detail=str(e))


@router.post(
    "/guardrails/submissions/{guardrail_id}/approve",
    tags=["Guardrails"],
)
@role_route(Permission.GUARDRAIL_SUBMISSION_APPROVE)
async def approve_guardrail_submission(
    guardrail_id: str,
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
    expected_updated_at: str | None = Query(
        default=None,
        description="The submission's `updated_at` as you reviewed it. Required unless you are a proxy admin, "
        "and then the call answers 409 if the submission has changed since. Ignored for proxy admins.",
    ),
):
    """Approve a pending guardrail submission: set status to active and initialize in memory.

    For proxy admins, and users holding a role with ``guardrail.submission.approve`` (roles are in beta and need
    ``enable_custom_roles``).
    """
    from litellm.proxy.guardrails.guardrail_registry import IN_MEMORY_GUARDRAIL_HANDLER
    from litellm.proxy.proxy_server import prisma_client

    if not may(user_api_key_dict, Permission.GUARDRAIL_SUBMISSION_APPROVE):
        raise HTTPException(status_code=403, detail="Admin access required")

    if prisma_client is None:
        raise HTTPException(status_code=500, detail="Prisma client not initialized")

    try:
        row: Final = await _guardrails_table(prisma_client).find_unique(where={"guardrail_id": guardrail_id})
        if row is None:
            raise HTTPException(status_code=404, detail="Guardrail submission not found")
        if row.status != "pending_review":
            raise HTTPException(
                status_code=400,
                detail=f"Guardrail is not pending review (status={row.status})",
            )

        litellm_params: Final = _parse_json_field(row.litellm_params)
        decrypted_params: Final = decrypt_guardrail_litellm_params(litellm_params or {})
        if contains_encrypted_marker(decrypted_params):
            raise HTTPException(
                status_code=409,
                detail="Guardrail litellm_params do not decrypt with the current key. "
                "Restart the proxy if the master key was rotated, then approve again.",
            )

        approved: Final = await _decide_submission(prisma_client, row, "active", user_api_key_dict, expected_updated_at)
        await _audit_guardrail_change(
            guardrail_id=guardrail_id,
            action="updated",
            user_api_key_dict=user_api_key_dict,
            before=row,
            after=approved,
        )

        guardrail_info: Final = _parse_json_field(row.guardrail_info)
        if not litellm_params:
            raise HTTPException(
                status_code=500,
                detail="Guardrail litellm_params is missing or invalid",
            )
        guardrail_fields: Final = {
            "guardrail_id": row.guardrail_id,
            "guardrail_name": row.guardrail_name,
            "litellm_params": litellm_params,
            "guardrail_info": guardrail_info or {},
            "team_id": row.team_id,
        }
        guardrail: Final = guardrail_from_db_row(guardrail_fields.items())
        try:
            if decrypted_params.get("guardrail") == GENERIC_GUARDRAIL_API:
                IN_MEMORY_GUARDRAIL_HANDLER.initialize_guardrail(guardrail=guardrail, source="db")
            else:
                IN_MEMORY_GUARDRAIL_HANDLER.sync_guardrail_from_db(guardrail=guardrail)
            verbose_proxy_logger.info(
                "Approved guardrail %s (ID: %s) and initialized in memory",
                row.guardrail_name,
                guardrail_id,
            )
        except Exception as init_err:
            verbose_proxy_logger.warning(
                "Failed to initialize approved guardrail %s in memory: %s",
                guardrail_id,
                init_err,
            )
            return {
                "guardrail_id": guardrail_id,
                "status": "active",
                "message": "Guardrail approved",
                "warning": "Guardrail was marked active but failed to initialize in memory: "
                f"{_reason(init_err, user_api_key_dict)}. "
                "It will be picked up on the next sync cycle.",
            }

        return {
            "guardrail_id": guardrail_id,
            "status": "active",
            "message": "Guardrail approved",
        }
    except HTTPException:
        raise
    except Exception as e:
        verbose_proxy_logger.exception("Error approving guardrail submission: %s", e)
        raise HTTPException(status_code=500, detail=_reason(e, user_api_key_dict))


@router.post(
    "/guardrails/submissions/{guardrail_id}/reject",
    tags=["Guardrails"],
)
@role_route(Permission.GUARDRAIL_SUBMISSION_APPROVE)
async def reject_guardrail_submission(
    guardrail_id: str,
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
    expected_updated_at: str | None = Query(
        default=None,
        description="The submission's `updated_at` as you reviewed it. Required unless you are a proxy admin, "
        "and then the call answers 409 if the submission has changed since. Ignored for proxy admins.",
    ),
):
    """Reject a guardrail submission.

    For proxy admins, and users holding a role with ``guardrail.submission.approve`` (roles are in beta and need
    ``enable_custom_roles``).
    """
    from litellm.proxy.proxy_server import prisma_client

    if not may(user_api_key_dict, Permission.GUARDRAIL_SUBMISSION_APPROVE):
        raise HTTPException(status_code=403, detail="Admin access required")

    if prisma_client is None:
        raise HTTPException(status_code=500, detail="Prisma client not initialized")

    try:
        row: Final = await _guardrails_table(prisma_client).find_unique(where={"guardrail_id": guardrail_id})
        if row is None:
            raise HTTPException(status_code=404, detail="Guardrail submission not found")
        if row.status != "pending_review":
            raise HTTPException(
                status_code=400,
                detail=f"Guardrail is not pending review (status={row.status})",
            )

        rejected: Final = await _decide_submission(
            prisma_client, row, "rejected", user_api_key_dict, expected_updated_at
        )
        await _audit_guardrail_change(
            guardrail_id=guardrail_id,
            action="updated",
            user_api_key_dict=user_api_key_dict,
            before=row,
            after=rejected,
        )
        return {
            "guardrail_id": guardrail_id,
            "status": "rejected",
            "message": "Guardrail rejected",
        }
    except HTTPException:
        raise
    except Exception as e:
        verbose_proxy_logger.exception("Error rejecting guardrail submission: %s", e)
        raise HTTPException(status_code=500, detail=_reason(e, user_api_key_dict))


def _refused_conditional_save(
    refusal: GuardrailChangedMeanwhileError | GuardrailNotFoundError, guardrail_id: str
) -> HTTPException:
    if isinstance(refusal, GuardrailNotFoundError):
        return HTTPException(status_code=404, detail=f"Guardrail with ID {guardrail_id} not found")
    return HTTPException(
        status_code=409, detail="This guardrail changed while you were editing it. Reload it and try again."
    )


@router.patch(
    "/guardrails/{guardrail_id}",
    tags=["Guardrails"],
)
@role_route(Permission.GUARDRAIL_UPDATE)
async def patch_guardrail(
    guardrail_id: str,
    request: PatchGuardrailRequest,
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
):
    """
    Partially update an existing guardrail

    👉 [Guardrail docs](https://docs.litellm.ai/docs/proxy/guardrails/quick_start)

    This endpoint allows updating specific fields of a guardrail without sending the entire object.
    Only the following fields can be updated:
    - guardrail_name: The name of the guardrail
    - default_on: Whether the guardrail is enabled by default
    - guardrail_info: Additional information about the guardrail

    Example Request:
    ```bash
    curl -X PATCH "http://localhost:4000/guardrails/123e4567-e89b-12d3-a456-426614174000" \\
        -H "Authorization: Bearer <your_api_key>" \\
        -H "Content-Type: application/json" \\
        -d '{
            "guardrail_name": "updated-name",
            "default_on": true,
            "guardrail_info": {
                "description": "Updated description"
            }
        }'
    ```

    Example Response:
    ```json
    {
        "guardrail_id": "123e4567-e89b-12d3-a456-426614174000",
        "guardrail_name": "updated-name",
        "litellm_params": {
            "guardrail": "bedrock",
            "mode": "pre_call",
            "guardrailIdentifier": "ff6ujrregl1q",
            "guardrailVersion": "DRAFT",
            "default_on": true
        },
        "guardrail_info": {
            "description": "Updated description"
        },
        "created_at": "2023-11-09T12:34:56.789Z",
        "updated_at": "2023-11-09T14:22:33.456Z"
    }
    ```
    """
    from litellm.proxy.guardrails.guardrail_registry import IN_MEMORY_GUARDRAIL_HANDLER
    from litellm.proxy.proxy_server import prisma_client

    if not may(user_api_key_dict, Permission.GUARDRAIL_UPDATE):
        raise HTTPException(
            status_code=403,
            detail="Admin access required to manage guardrails",
        )

    if prisma_client is None:
        raise HTTPException(status_code=500, detail="Prisma client not initialized")

    _reject_encrypted_litellm_params(request.litellm_params)
    # A role's change is judged on the stored row, so that row is read from the primary and saved only if unchanged.
    by_role: Final = user_api_key_dict.user_role != LitellmUserRoles.PROXY_ADMIN

    try:
        # Check if guardrail exists and get current data
        existing_guardrail: Final = await GUARDRAIL_REGISTRY.get_guardrail_by_id_from_db(
            guardrail_id=guardrail_id, prisma_client=prisma_client, use_writer=by_role
        )

        if existing_guardrail is None:
            raise HTTPException(status_code=404, detail=f"Guardrail with ID {guardrail_id} not found")

        stored: Final = _as_str_object_mapping(existing_guardrail)
        all_sent: Final = as_fields(request.litellm_params)
        stored_params: Final = as_fields(stored.get("litellm_params"))
        # What a role sends back as it read it is no change, so it asks for nothing and is not written.
        sent_params: Final = changed_params(all_sent, stored_params) if by_role else all_sent
        read_at: Final = stored.get("updated_at") if by_role else None
        changed: Final = HTTPException(
            status_code=409, detail="This guardrail changed while you were editing it. Reload it and try again."
        )
        if by_role:
            if read_at is None:
                raise changed
            require(
                user_api_key_dict,
                patch_needs(
                    sent_params,
                    changed_info(as_fields(request.guardrail_info), as_fields(stored.get("guardrail_info"))),
                    stored_params,
                    stored.get("status"),
                    renames=request.guardrail_name not in (None, stored.get("guardrail_name")),
                ),
            )

        # Create updated guardrail object
        guardrail_name = (
            request.guardrail_name if request.guardrail_name is not None else existing_guardrail.get("guardrail_name")
        )

        # Update litellm_params if default_on is provided or pii_entities_config is provided
        existing_litellm_params: Final = _as_str_object_mapping(dict(existing_guardrail.get("litellm_params", {})))
        current_litellm_params: Final = parse_tolerant_litellm_params(
            with_tolerated_stream_scope(existing_litellm_params),
            existing_guardrail.get("guardrail_name") or "Unknown",
        )
        requested_litellm_params: Final[Mapping[str, object]] = (
            MappingProxyType(_with_stored_masked_values(sent_params, existing_litellm_params))
            if request.litellm_params is not None
            else MappingProxyType({})
        )
        merged_litellm_params: Final = _as_str_object_mapping(
            MappingProxyType({**current_litellm_params.model_dump(exclude_unset=True), **requested_litellm_params})
        )
        try:
            parsed_litellm_params: Final = LitellmParams(**with_tolerated_stream_scope(merged_litellm_params))
        except ValidationError as validation_error:
            raise HTTPException(
                status_code=422,
                detail=f"Invalid guardrail configuration, update rejected: {_reason(validation_error, user_api_key_dict)}",
            ) from validation_error
        mode_lacks_logging_only: Final = GuardrailEventHooks.logging_only.value not in configured_event_hooks(
            parsed_litellm_params.mode
        )
        merged_overrides: Final = MappingProxyType(
            {
                **(
                    {"logging_only_scope": None}
                    if "logging_only_scope" not in requested_litellm_params
                    and parsed_litellm_params.logging_only_scope is not None
                    and mode_lacks_logging_only
                    else {}
                ),
                **(
                    {"logging_only_continue_on_input_failure": None}
                    if "logging_only_continue_on_input_failure" not in requested_litellm_params
                    and parsed_litellm_params.logging_only_continue_on_input_failure
                    and mode_lacks_logging_only
                    else {}
                ),
            }
        )
        litellm_params: Final = (
            LitellmParams(**MappingProxyType({**merged_litellm_params, **merged_overrides}))
            if merged_overrides
            else parsed_litellm_params
        )

        # Update guardrail_info if provided
        sent_info: Final = request.guardrail_info
        guardrail_info: Final = (
            # A role never sees every key, so the ones it did not send are kept.
            {**as_fields(stored.get("guardrail_info")), **(sent_info or {})}
            if by_role
            else sent_info
            if sent_info is not None
            else existing_guardrail.get("guardrail_info", {})
        )

        # Create the guardrail object
        guardrail: Final = Guardrail(
            guardrail_id=guardrail_id,
            guardrail_name=guardrail_name or "",
            litellm_params=litellm_params,
            guardrail_info=guardrail_info,
            team_id=_as_str_object_mapping(existing_guardrail).get("team_id"),
        )
        _reject_invalid_signer_update(
            guardrail,
            user_api_key_dict,
            changed_params=(
                key
                for key, value in requested_litellm_params.items()
                if not _same_json(value, existing_litellm_params.get(key))
            ),
        )
        result: Final = _as_str_object_mapping(
            await _save_admin_guardrail(
                guardrail_id=guardrail_id,
                guardrail=guardrail,
                prisma_client=prisma_client,
                preserve_activation=not requested_litellm_params,
                expected_updated_at=read_at,
            )
        )

        guardrail_name = result.get("guardrail_name", "Unknown")
        changes_logging_only_settings: Final = bool(
            {"logging_only_scope", "logging_only_continue_on_input_failure"} & set(requested_litellm_params)
        )
        changes_tool_description_scan_mode: Final = (
            bool({"mode", "scan_tool_descriptions_as_text"} & set(requested_litellm_params))
            and litellm_params.scan_tool_descriptions_as_text is True
        )

        saved_at: Final = result.get("updated_at") if by_role else None
        try:
            # Someone who saved after this request loads their own row, which this one must not replace.
            if not by_role or await _is_still_saved_at(prisma_client, guardrail_id, saved_at):
                IN_MEMORY_GUARDRAIL_HANDLER.sync_guardrail_from_db(
                    guardrail=cast(Guardrail, result) if mounted_guardrail_class(guardrail) else guardrail,
                    reject_invalid_logging_only_scope=changes_logging_only_settings
                    or changes_tool_description_scan_mode,
                )
                verbose_proxy_logger.info(
                    "Immediate sync: Successfully updated guardrail '%s' (ID: %s)", guardrail_name, guardrail_id
                )
        except (ValueError, TypeError) as update_error:
            # The new config is invalid (e.g. an unsupported on_flagged combination):
            # reinitialize_guardrail already restored the previous live instance, but
            # update_guardrail_in_db above already persisted the rejected config to
            # the DB. Roll that back too, so the DB and the live guardrail never
            # disagree about what's actually enforcing, and surface the rejection to
            # the caller instead of a misleading 200.
            try:
                await GUARDRAIL_REGISTRY.update_guardrail_in_db(
                    guardrail_id=guardrail_id,
                    guardrail=existing_guardrail,
                    prisma_client=prisma_client,
                    expected_updated_at=saved_at,
                )
            except (GuardrailChangedMeanwhileError, GuardrailNotFoundError):
                verbose_proxy_logger.warning(
                    "Guardrail %s was saved again or deleted, so it is left as it is", guardrail_id
                )
            raise HTTPException(
                status_code=422,
                detail=f"Invalid guardrail configuration, update rejected: {_reason(update_error, user_api_key_dict)}",
            ) from update_error
        except Exception as update_error:
            verbose_proxy_logger.warning(
                "Immediate sync: Failed to update '%s' (ID: %s) in memory: %s",
                guardrail_name,
                guardrail_id,
                update_error,
            )

        await _audit_guardrail_change(
            guardrail_id=guardrail_id,
            action="updated",
            user_api_key_dict=user_api_key_dict,
            before=existing_guardrail,
            after=result,
        )
        return _written_guardrail(result, user_api_key_dict)
    except (GuardrailChangedMeanwhileError, GuardrailNotFoundError) as exc:
        raise _refused_conditional_save(exc, guardrail_id)
    except MountedGuardrailError as exc:
        raise HTTPException(
            status_code=422,
            detail=f"Invalid guardrail configuration, update rejected: {_reason(exc, user_api_key_dict)}",
        ) from exc
    except HTTPException as e:
        raise e
    except Exception as e:
        verbose_proxy_logger.exception("Error updating guardrail: %s", e)
        raise HTTPException(status_code=500, detail=_reason(e, user_api_key_dict))


@router.get(
    "/guardrails/{guardrail_id}",
    tags=["Guardrails"],
    dependencies=[Depends(user_api_key_auth)],
)
@router.get(
    "/guardrails/{guardrail_id}/info",
    tags=["Guardrails"],
    dependencies=[Depends(user_api_key_auth)],
)
@role_route(Permission.GUARDRAIL_READ)
async def get_guardrail_info(guardrail_id: str, request: Request):
    """
    Get detailed information about a specific guardrail by ID

    👉 [Guardrail docs](https://docs.litellm.ai/docs/proxy/guardrails/quick_start)

    Example Request:
    ```bash
    curl -X GET "http://localhost:4000/guardrails/123e4567-e89b-12d3-a456-426614174000/info" \\
        -H "Authorization: Bearer <your_api_key>"
    ```

    Example Response:
    ```json
    {
        "guardrail_id": "123e4567-e89b-12d3-a456-426614174000",
        "guardrail_name": "my-bedrock-guard",
        "litellm_params": {
            "guardrail": "bedrock",
            "mode": "pre_call",
            "guardrailIdentifier": "ff6ujrregl1q",
            "guardrailVersion": "DRAFT",
            "default_on": true
        },
        "guardrail_info": {
            "description": "Bedrock content moderation guardrail"
        },
        "created_at": "2023-11-09T12:34:56.789Z",
        "updated_at": "2023-11-09T12:34:56.789Z"
    }
    ```
    """

    from litellm.proxy.guardrails.guardrail_registry import IN_MEMORY_GUARDRAIL_HANDLER
    from litellm.proxy.proxy_server import prisma_client
    from litellm.types.guardrails import GUARDRAIL_DEFINITION_LOCATION

    try:
        guardrail_definition_location: GUARDRAIL_DEFINITION_LOCATION = GUARDRAIL_DEFINITION_LOCATION.DB
        result = (
            await GUARDRAIL_REGISTRY.get_guardrail_by_id_from_db(guardrail_id=guardrail_id, prisma_client=prisma_client)
            if prisma_client is not None
            else None
        )
        if result is None:
            in_memory: Final = IN_MEMORY_GUARDRAIL_HANDLER.get_guardrail_by_id(guardrail_id=guardrail_id)
            # Only return config-loaded entries here. A DB-backed entry that's
            # missing from the DB is stale (deleted on another pod, awaiting
            # reconciliation on this one) and must surface as 404.
            if in_memory is not None and IN_MEMORY_GUARDRAIL_HANDLER.get_source(guardrail_id) == "config":
                result = in_memory
                guardrail_definition_location = GUARDRAIL_DEFINITION_LOCATION.CONFIG

        if result is None:
            raise HTTPException(status_code=404, detail=f"Guardrail with ID {guardrail_id} not found")

        if opened_by_role(request):
            fields: Final = _as_str_object_mapping(result)
            # An undecided or rejected submission is read through the submission routes, with their own permission.
            if fields.get("status") not in (None, "active"):
                raise HTTPException(status_code=404, detail=f"Guardrail with ID {guardrail_id} not found")
            return {
                **guardrail_for_role(fields),
                "guardrail_definition_location": guardrail_definition_location,
            }

        litellm_params: Final[LitellmParams | dict | None] = result.get("litellm_params")
        result_litellm_params_dict: Final = (
            litellm_params.model_dump(exclude_none=True)
            if isinstance(litellm_params, LitellmParams)
            else litellm_params
        ) or {}
        masked_litellm_params_dict: Final = _masked_guardrail_params(result_litellm_params_dict)
        masked_litellm_params = (
            parse_tolerant_litellm_params(
                with_tolerated_stream_scope(masked_litellm_params_dict),
                result.get("guardrail_name") or "Unknown",
                params_model=BaseLitellmParams,
            )
            if masked_litellm_params_dict
            else None
        )

        return GuardrailInfoResponse(
            guardrail_id=result.get("guardrail_id"),
            guardrail_name=result.get("guardrail_name"),
            litellm_params=masked_litellm_params,
            guardrail_info=dict(result.get("guardrail_info") or {}),
            created_at=result.get("created_at"),
            updated_at=result.get("updated_at"),
            guardrail_definition_location=guardrail_definition_location,
        )
    except HTTPException as e:
        raise e
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


def _undeclared_logging_only(
    guardrail_class: type[CustomGuardrail], hooks: Sequence[GuardrailEventHooks]
) -> tuple[GuardrailEventHooks, ...]:
    """logging_only when the class accepts it at save time without declaring it in its hooks."""
    return (
        (GuardrailEventHooks.logging_only,)
        if guardrail_class.accepts_logging_only_mode() and GuardrailEventHooks.logging_only not in hooks
        else ()
    )


@router.get(
    "/guardrails/ui/add_guardrail_settings",
    tags=["Guardrails"],
    dependencies=[Depends(user_api_key_auth)],
)
async def get_guardrail_ui_settings() -> GuardrailUIAddGuardrailSettings:
    """
    Get the UI settings for the guardrails

    Returns:
    - Supported entities for guardrails
    - Supported modes for guardrails
    - PII entity categories for UI organization
    - Content filter settings (patterns and categories)
    """
    from litellm.decisions.call import supported_decisions_providers
    from litellm.proxy.guardrails.guardrail_hooks.litellm_content_filter.patterns import (
        PATTERN_CATEGORIES,
        get_available_content_categories,
        get_pattern_metadata,
    )
    from litellm.proxy.guardrails.guardrail_registry import guardrail_class_registry

    category_maps: Final[list[PiiEntityCategoryMap]] = [
        {
            "category": category.value,
            "entities": [entity.value for entity in entities],
        }
        for category, entities in PII_ENTITY_CATEGORIES_MAP.items()
    ]

    supported_modes_by_provider: Final = {
        provider: [hook.value for hook in (*hooks, *_undeclared_logging_only(guardrail_class, hooks))]
        for provider, guardrail_class in guardrail_class_registry.items()
        if (hooks := guardrail_class.get_supported_event_hooks()) is not None
    } | MappingProxyType(
        # hide-secrets lives in the enterprise package, not in the registry
        # above; it only runs on pre_call.
        {SupportedGuardrailIntegrations.HIDE_SECRETS.value: [GuardrailEventHooks.pre_call.value]}
    )
    providers_without_directional_logging_only_scope: Final = tuple(
        provider
        for provider, guardrail_class in guardrail_class_registry.items()
        if not guardrail_class.supports_logging_only_scope()
    )

    return GuardrailUIAddGuardrailSettings(
        supported_entities=[entity.value for entity in PiiEntityType],
        supported_actions=[action.value for action in PiiAction],
        supported_modes=[mode.value for mode in GuardrailEventHooks],
        supported_modes_by_provider=supported_modes_by_provider,
        providers_without_directional_logging_only_scope=providers_without_directional_logging_only_scope,
        pii_entity_categories=category_maps,
        decision_model_providers=supported_decisions_providers(),
        content_filter_settings={
            "prebuilt_patterns": get_pattern_metadata(),
            "pattern_categories": list(PATTERN_CATEGORIES.keys()),
            "supported_actions": ["BLOCK", "MASK"],
            "content_categories": get_available_content_categories(),
        },
    )


def content_filter_data_roots() -> tuple[str, ...]:
    return DATA_ROOTS


@router.get(
    "/guardrails/ui/category_yaml/{category_name}",
    tags=["Guardrails"],
    dependencies=[Depends(user_api_key_auth)],
)
async def get_category_yaml(category_name: str, roots: tuple[str, ...] = Depends(content_filter_data_roots)):
    """
    Get the YAML or JSON content for a specific content filter category.

    Args:
        category_name: The name of the category (e.g., "bias_gender", "harmful_self_harm")

    Returns:
        The raw YAML or JSON content of the category file with file type indicator
    """
    try:
        safe_join(CATEGORIES_DIR, f"{category_name}.yaml")
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid category name")

    category_file_path: Final = find_category_file(category_name, roots)
    if category_file_path is None:
        raise HTTPException(
            status_code=404,
            detail=f"Category file not found: {category_name} (tried .yaml and .json)",
        )
    if not any(is_within(category_file_path, category_dir) for category_dir in category_dirs(roots)):
        raise HTTPException(status_code=400, detail="Invalid category name")
    file_type: Final = "yaml" if category_file_path.endswith(".yaml") else "json"

    try:
        # Read and return the raw content
        with open(category_file_path, "r") as f:
            content: Final = f.read()

        return {
            "category_name": category_name,
            "yaml_content": content,  # Keep key name for backwards compatibility
            "file_type": file_type,
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error reading category file: {e}")


@router.get(
    "/guardrails/ui/major_airlines",
    tags=["Guardrails"],
    dependencies=[Depends(user_api_key_auth)],
)
async def get_major_airlines():
    """
    Get the major airlines list from IATA (competitor intent, airline type).
    Returns airline id, match variants (pipe-separated), and tags.
    """
    airlines_path: Final = os.path.join(
        os.path.dirname(__file__),
        "guardrail_hooks",
        "litellm_content_filter",
        "competitor_intent",
        "major_airlines.json",
    )
    if not os.path.exists(airlines_path):
        raise HTTPException(
            status_code=404,
            detail="major_airlines.json not found",
        )
    try:
        with open(airlines_path, "r", encoding="utf-8") as f:
            import json

            airlines: Final = _DECODED_JSON.validate_python(json.load(f))
        return {"airlines": airlines}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error reading major_airlines.json: {e}") from e


@router.post(
    "/guardrails/validate_blocked_words_file",
    tags=["Guardrails"],
    dependencies=[Depends(user_api_key_auth)],
)
async def validate_blocked_words_file(request: dict[str, str]):
    """
    Validate a blocked_words YAML file content.

    Args:
        request: Dictionary with 'file_content' key containing the YAML string

    Returns:
        Dictionary with 'valid' boolean and either 'message'/'errors' depending on result

    Example Request:
    ```json
    {
        "file_content": "blocked_words:\\n  - keyword: \\"test\\"\\n    action: \\"BLOCK\\""
    }
    ```

    Example Success Response:
    ```json
    {
        "valid": true,
        "message": "Valid YAML file with 2 blocked words"
    }
    ```

    Example Error Response:
    ```json
    {
        "valid": false,
        "errors": ["Entry 0: missing 'action' field"]
    }
    ```
    """
    import yaml

    try:
        file_content: Final = request.get("file_content", "")
        if not file_content:
            return {"valid": False, "error": "No file content provided"}

        data: Final = _DECODED_YAML.validate_python(yaml.safe_load(file_content))

        if not isinstance(data, dict) or "blocked_words" not in data:
            return {
                "valid": False,
                "error": "Invalid format: file must contain 'blocked_words' key with a list",
            }

        blocked_words_list: Final = data["blocked_words"]
        if not isinstance(blocked_words_list, list):
            return {"valid": False, "error": "'blocked_words' must be a list"}

        # Validate each entry
        errors: Final[list[str]] = []
        for idx, word_data in enumerate(blocked_words_list):
            if not isinstance(word_data, dict):
                errors.append(f"Entry {idx}: must be an object")
                continue

            if "keyword" not in word_data:
                errors.append(f"Entry {idx}: missing 'keyword' field")
            elif not isinstance(word_data["keyword"], str):
                errors.append(f"Entry {idx}: 'keyword' must be a string")

            if "action" not in word_data:
                errors.append(f"Entry {idx}: missing 'action' field")
            elif word_data["action"] not in ["BLOCK", "MASK"]:
                errors.append(f"Entry {idx}: action must be 'BLOCK' or 'MASK', got '{word_data['action']}'")

            if "description" in word_data and not isinstance(word_data["description"], str):
                errors.append(f"Entry {idx}: 'description' must be a string")

        if errors:
            return {"valid": False, "errors": errors}

        return {
            "valid": True,
            "message": f"Valid YAML file with {len(blocked_words_list)} blocked word(s)",
        }
    except yaml.YAMLError as e:
        return {"valid": False, "error": f"Invalid YAML syntax: {e}"}
    except Exception as e:
        verbose_proxy_logger.exception("Error validating blocked words file")
        return {"valid": False, "error": f"Validation error: {e}"}


def _dunder_origin(annotation: object) -> object:
    origin: Final[object] = getattr(annotation, "__origin__", None)
    return origin


def _dunder_name(annotation: object) -> object:
    name: Final[object] = getattr(annotation, "__name__", None)
    return name


def _dunder_args(annotation: object) -> tuple[object, ...]:
    args: Final[tuple[object, ...]] = getattr(annotation, "__args__", ())
    return args


def _get_field_type_from_annotation(field_annotation: object) -> str:
    """
    Convert a Python type annotation to a UI-friendly type string
    """
    # Handle Union types (like Optional[T])
    if get_origin(field_annotation) is Union or get_origin(field_annotation) is UnionType:
        # For Optional[T], get the non-None type
        args: Final[tuple[object, ...]] = get_args(field_annotation)
        non_none_args: Final = [arg for arg in args if arg is not type(None)]
        if non_none_args:
            field_annotation = non_none_args[0]

    # Handle List types
    if hasattr(field_annotation, "__origin__") and _dunder_origin(field_annotation) is list:
        return "array"

    # Handle Dict types
    if hasattr(field_annotation, "__origin__") and _dunder_origin(field_annotation) is dict:
        return "dict"

    # Handle Literal types
    if hasattr(field_annotation, "__origin__") and hasattr(field_annotation, "__args__"):
        # Check for Literal types (Python 3.8+)
        origin: Final = _dunder_origin(field_annotation)
        if hasattr(origin, "__name__") and _dunder_name(origin) == "Literal":
            return "select"  # For dropdown/select inputs

    # Handle basic types
    if field_annotation is str:
        return "string"
    elif field_annotation is int or field_annotation is float:
        return "number"
    elif field_annotation is bool:
        return "boolean"
    elif field_annotation is dict:
        return "object"
    elif field_annotation is list:
        return "array"

    # Default to string for unknown types
    return "string"


def _extract_literal_values(annotation: object) -> Sequence[object]:
    """
    Extract literal values from a Literal type annotation
    """
    if hasattr(annotation, "__origin__") and hasattr(annotation, "__args__"):
        origin: Final = _dunder_origin(annotation)
        if hasattr(origin, "__name__") and _dunder_name(origin) == "Literal":
            return list(_dunder_args(annotation))
    return []


def _get_dict_key_options(field_annotation: object) -> Sequence[object] | None:
    """
    Extract key options from Dict[Literal[...], T] types
    """
    if (
        hasattr(field_annotation, "__origin__")
        and _dunder_origin(field_annotation) is dict
        and hasattr(field_annotation, "__args__")
    ):
        args: Final = _dunder_args(field_annotation)
        if len(args) >= 2:
            key_type: Final = args[0]
            return _extract_literal_values(key_type)
    return None


def _get_dict_value_type(field_annotation: object) -> str:
    """
    Get the value type from Dict[K, V] types
    """
    if (
        hasattr(field_annotation, "__origin__")
        and _dunder_origin(field_annotation) is dict
        and hasattr(field_annotation, "__args__")
    ):
        args: Final = _dunder_args(field_annotation)
        if len(args) >= 2:
            value_type: Final = args[1]
            return _get_field_type_from_annotation(value_type)
    return "string"


def _get_list_element_options(field_annotation: object) -> Sequence[object] | None:
    """
    Extract element options from List[Literal[...]] types
    """
    if (
        hasattr(field_annotation, "__origin__")
        and _dunder_origin(field_annotation) is list
        and hasattr(field_annotation, "__args__")
    ):
        args: Final = _dunder_args(field_annotation)
        if len(args) >= 1:
            element_type: Final = args[0]
            return _extract_literal_values(element_type)
    return None


def _should_skip_optional_params(field_name: str, field_annotation: object) -> bool:
    """Check if optional_params field should be skipped (not meaningfully overridden)."""
    if field_name != "optional_params":
        return False

    if field_annotation is None:
        return True

    # Check if the annotation is still a generic TypeVar (not specialized)
    if isinstance(field_annotation, TypeVar) or (
        hasattr(field_annotation, "__origin__") and _dunder_origin(field_annotation) is TypeVar
    ):
        return True

    # Also skip if it's a generic type that wasn't specialized
    if hasattr(field_annotation, "__name__") and _dunder_name(field_annotation) in (
        "T",
        "TypeVar",
    ):
        return True

    # Handle Optional[T] where T is still a TypeVar
    if hasattr(field_annotation, "__args__"):
        non_none_args: Final = [arg for arg in _dunder_args(field_annotation) if arg is not type(None)]
        if non_none_args and isinstance(non_none_args[0], TypeVar):
            return True

    return False


def _unwrap_optional_type(field_annotation: object) -> object:
    """Unwrap Optional types to get the actual type."""
    if get_origin(field_annotation) is Union or get_origin(field_annotation) is UnionType:
        # For Optional[BaseModel], get the non-None type
        args: Final[tuple[object, ...]] = get_args(field_annotation)
        non_none_args: Final = [arg for arg in args if arg is not type(None)]
        if non_none_args:
            return non_none_args[0]
    return field_annotation


def _build_field_dict(
    field: "FieldInfo",
    field_annotation: object,
    description: str,
    required: bool,
) -> dict[str, object]:
    """Build field dictionary for non-nested fields."""
    # Determine the field type from annotation
    field_type = _get_field_type_from_annotation(field_annotation)

    # Check for custom UI type override
    field_json_schema_extra: Final[Mapping[str, object]] = getattr(field, "json_schema_extra", {})
    if field_json_schema_extra and "ui_type" in field_json_schema_extra:
        ui_type: Final = field_json_schema_extra["ui_type"]
        field_type = getattr(ui_type, "value", ui_type)
    elif field_json_schema_extra and "type" in field_json_schema_extra:
        field_type = field_json_schema_extra["type"]

    # Add the field to the dictionary
    field_dict: Final = {
        "description": description,
        "required": required,
        "type": field_type,
    }

    # Extract options from type annotations
    if field_type == "dict":
        # For Dict[Literal[...], T] types, extract key options
        dict_key_options: Final = _get_dict_key_options(field_annotation)
        if dict_key_options:
            field_dict["dict_key_options"] = dict_key_options

        # Extract value type for the dict values
        dict_value_type: Final = _get_dict_value_type(field_annotation)
        field_dict["dict_value_type"] = dict_value_type

    elif field_type == "array":
        # For List[Literal[...]] types, extract element options
        list_element_options: Final = _get_list_element_options(field_annotation)
        if list_element_options:
            field_dict["options"] = list_element_options
            field_dict["type"] = "multiselect"

    # Add options if they exist in json_schema_extra (this takes precedence)
    if field_json_schema_extra and "options" in field_json_schema_extra:
        field_dict["options"] = field_json_schema_extra["options"]
    elif field_type == "select":
        # For Literal types, populate options so the UI can render a dropdown
        literal_options: Final = _extract_literal_values(field_annotation)
        if literal_options:
            field_dict["options"] = literal_options

    # Add default value if it exists
    field_default: Final[object] = getattr(field, "default", None)
    if field_default is not None and field_default is not ...:
        field_dict["default_value"] = field_default

    # Copy min, max, step from json_schema_extra for number/percentage inputs
    if field_json_schema_extra:
        for key in ("min", "max", "step", "default_value"):
            if key in field_json_schema_extra:
                field_dict[key] = field_json_schema_extra[key]

    return field_dict


def _extract_fields_recursive(
    model: type[BaseModel],
    depth: int = 0,
) -> dict[str, object]:
    # Check if we've exceeded the maximum recursion depth
    if depth > DEFAULT_MAX_RECURSE_DEPTH:
        raise HTTPException(
            status_code=400,
            detail=f"Max depth of {DEFAULT_MAX_RECURSE_DEPTH} exceeded while processing model fields. Please check the model structure for excessive nesting.",
        )

    fields: Final[dict[str, object]] = {}

    for field_name, field in model.model_fields.items():
        field_annotation = field.annotation

        # Skip optional_params if it's not meaningfully overridden
        if _should_skip_optional_params(field_name=field_name, field_annotation=field_annotation):
            continue

        # Handle Optional types and get the actual type
        if field_annotation is None:
            continue

        field_annotation = _unwrap_optional_type(field_annotation=field_annotation)

        # Get field metadata
        description = field.description or field_name
        required = field.is_required()

        # Check if this is a BaseModel subclass
        is_basemodel_subclass = (
            inspect.isclass(field_annotation)
            and issubclass(field_annotation, BaseModel)
            and field_annotation is not BaseModel
        )

        if is_basemodel_subclass:
            # Recursively get fields from the nested model
            nested_fields = _extract_fields_recursive(cast(type[BaseModel], field_annotation), depth + 1)
            fields[field_name] = {
                "description": description,
                "required": required,
                "type": "nested",
                "fields": nested_fields,
            }
        else:
            fields[field_name] = _build_field_dict(
                field=field,
                field_annotation=field_annotation,
                description=description,
                required=required,
            )

    return fields


def _get_fields_from_model(model_class: type[BaseModel]) -> dict[str, object]:
    """
    Get the fields from a Pydantic model as a nested dictionary structure
    """

    return _extract_fields_recursive(model_class, depth=0)


@router.get(
    "/guardrails/ui/provider_specific_params",
    tags=["Guardrails"],
    dependencies=[Depends(user_api_key_auth)],
)
async def get_provider_specific_params():
    """
    Get provider-specific parameters for different guardrail types.

    Returns a dictionary mapping guardrail providers to their specific parameters,
    including parameter names, descriptions, and whether they are required.

    Example Response:
    ```json
    {
        "bedrock": {
            "guardrailIdentifier": {
                "description": "The ID of your guardrail on Bedrock",
                "required": true,
                "type": null
            },
            "guardrailVersion": {
                "description": "The version of your Bedrock guardrail (e.g., DRAFT or version number)",
                "required": true,
                "type": null
            }
        },
        "azure_content_safety_text_moderation": {
            "api_key": {
                "description": "API key for the Azure Content Safety Text Moderation guardrail",
                "required": false,
                "type": null
            },
            "optional_params": {
                "description": "Optional parameters for the Azure Content Safety Text Moderation guardrail",
                "required": true,
                "type": "nested",
                "fields": {
                    "severity_threshold": {
                        "description": "Severity threshold for the Azure Content Safety Text Moderation guardrail across all categories",
                        "required": false,
                        "type": null
                    },
                    "categories": {
                        "description": "Categories to scan for the Azure Content Safety Text Moderation guardrail",
                        "required": false,
                        "type": "multiselect",
                        "options": ["Hate", "SelfHarm", "Sexual", "Violence"],
                        "default_value": None
                    }
                }
            }
        }
    }
    ```
    """
    # Get fields from the models
    bedrock_fields: Final = {
        **_get_fields_from_model(BedrockGuardrailConfigModel),
        **_get_fields_from_model(BedrockGuardrailStreamingParams),
    }
    presidio_fields: Final = _get_fields_from_model(PresidioPresidioConfigModelUserInterface)
    lakera_v2_fields: Final = _get_fields_from_model(LakeraV2GuardrailConfigModel)
    tool_permission_fields: Final = _get_fields_from_model(ToolPermissionGuardrailConfigModel)

    tool_permission_fields["ui_friendly_name"] = ToolPermissionGuardrailConfigModel.ui_friendly_name()

    # hide-secrets lives in the enterprise package, not in the registry loop below.
    hide_secrets_fields: Final = _get_fields_from_model(HideSecretsGuardrailConfigModel)

    hide_secrets_fields["ui_friendly_name"] = HideSecretsGuardrailConfigModel.ui_friendly_name()

    # Return the provider-specific parameters
    provider_params: Final = {
        SupportedGuardrailIntegrations.BEDROCK.value: bedrock_fields,
        SupportedGuardrailIntegrations.PRESIDIO.value: presidio_fields,
        SupportedGuardrailIntegrations.LAKERA_V2.value: lakera_v2_fields,
        SupportedGuardrailIntegrations.TOOL_PERMISSION.value: tool_permission_fields,
        SupportedGuardrailIntegrations.HIDE_SECRETS.value: hide_secrets_fields,
    }

    ### get the config model for the guardrail - go through the registry and get the config model for the guardrail
    from litellm.proxy.guardrails.guardrail_registry import guardrail_class_registry

    for guardrail_name, guardrail_class in guardrail_class_registry.items():
        guardrail_config_model = guardrail_class.get_config_model()

        if guardrail_config_model:
            fields = _get_fields_from_model(guardrail_config_model)
            ui_friendly_name = guardrail_config_model.ui_friendly_name()
            fields["ui_friendly_name"] = ui_friendly_name
            provider_params[guardrail_name] = fields

    return provider_params


class TestCustomCodeGuardrailRequest(LiteLLMBaseModel):
    """Request model for testing custom code guardrails."""

    custom_code: str
    """The Python-like code containing the apply_guardrail function."""

    test_input: dict[str, object]
    """The test input to pass to the guardrail. Should contain 'texts', optionally 'images', 'tools', etc."""

    input_type: str = "request"
    """Whether this is a 'request' or 'response' input type."""

    request_data: dict[str, object] | None = None
    """Optional mock request_data (model, user_id, team_id, metadata, etc.)."""


class TestCustomCodeGuardrailResponse(LiteLLMBaseModel):
    """Response model for testing custom code guardrails."""

    success: bool
    """Whether the test executed successfully (no errors)."""

    result: dict[str, object] | None = None
    """The guardrail result: action (allow/block/modify), reason, modified_texts, etc."""

    error: str | None = None
    """Error message if execution failed."""

    error_type: str | None = None
    """Type of error: 'compilation' or 'execution'."""


@router.post(
    "/guardrails/test_custom_code",
    openapi_extra=route_category(RouteCategory.RUNS_CALLER_INPUT),
    tags=["Guardrails"],
    response_model=TestCustomCodeGuardrailResponse,
)
async def test_custom_code_guardrail(
    request: TestCustomCodeGuardrailRequest,
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
):
    """
    Test custom code guardrail logic without creating a guardrail.

    This endpoint allows admins to experiment with custom code guardrails by:
    1. Compiling the provided code in a sandbox
    2. Executing the apply_guardrail function with test input
    3. Returning the result (allow/block/modify)

    👉 [Custom Code Guardrail docs](https://docs.litellm.ai/docs/proxy/guardrails/custom_code_guardrail)

    Example Request:
    ```bash
    curl -X POST "http://localhost:4000/guardrails/test_custom_code" \\
        -H "Authorization: Bearer <your_api_key>" \\
        -H "Content-Type: application/json" \\
        -d '{
            "custom_code": "def apply_guardrail(inputs, request_data, input_type):\\n    for text in inputs[\\"texts\\"]:\\n        if regex_match(text, r\\"\\\\d{3}-\\\\d{2}-\\\\d{4}\\"):\\n            return block(\\"SSN detected\\")\\n    return allow()",
            "test_input": {
                "texts": ["My SSN is 123-45-6789"]
            },
            "input_type": "request"
        }'
    ```

    Example Success Response (blocked):
    ```json
    {
        "success": true,
        "result": {
            "action": "block",
            "reason": "SSN detected"
        },
        "error": null,
        "error_type": null
    }
    ```

    Example Success Response (allowed):
    ```json
    {
        "success": true,
        "result": {
            "action": "allow"
        },
        "error": null,
        "error_type": null
    }
    ```

    Example Success Response (modified):
    ```json
    {
        "success": true,
        "result": {
            "action": "modify",
            "texts": ["My SSN is [REDACTED]"]
        },
        "error": null,
        "error_type": null
    }
    ```

    Example Error Response (compilation error):
    ```json
    {
        "success": false,
        "result": null,
        "error": "Syntax error in custom code: invalid syntax (<guardrail>, line 1)",
        "error_type": "compilation"
    }
    ```
    """

    if user_api_key_dict.user_role != LitellmUserRoles.PROXY_ADMIN:
        raise HTTPException(
            status_code=403,
            detail="Admin access required to test custom code guardrails",
        )

    EXECUTION_TIMEOUT_SECONDS: Final = 5

    try:
        exec_globals: Final = build_sandbox_globals()

        def load_module() -> None:
            compiled: Final[CodeType] = compile_sandboxed(request.custom_code)
            exec(compiled, exec_globals)  # noqa: S102

        try:
            await call_off_loop_with_timeout(load_module, EXECUTION_TIMEOUT_SECONDS, label="test:load")
        except SyntaxError as e:
            return TestCustomCodeGuardrailResponse(
                success=False,
                error=f"Syntax error in custom code: {e}",
                error_type="compilation",
            )
        except ExecutionTimeoutError:
            return _execution_timeout_response(EXECUTION_TIMEOUT_SECONDS)
        except Exception as e:
            return TestCustomCodeGuardrailResponse(
                success=False,
                error=f"Failed to compile custom code: {e}",
                error_type="compilation",
            )

        # Step 2: Verify apply_guardrail function exists
        if "apply_guardrail" not in exec_globals:
            return TestCustomCodeGuardrailResponse(
                success=False,
                error="Custom code must define an 'apply_guardrail' function. "
                "Expected signature: apply_guardrail(inputs, request_data, input_type)",
                error_type="compilation",
            )

        apply_fn: Final[object] = exec_globals["apply_guardrail"]
        if not callable(apply_fn):
            return TestCustomCodeGuardrailResponse(
                success=False,
                error="'apply_guardrail' must be a callable function",
                error_type="compilation",
            )

        # Step 3: Prepare test inputs
        test_inputs: Final = request.test_input
        if "texts" not in test_inputs:
            test_inputs["texts"] = []

        # Prepare mock request_data
        mock_request_data: Final = request.request_data or {}
        safe_request_data: Final = {
            "model": mock_request_data.get("model", "test-model"),
            "user_id": mock_request_data.get("user_id"),
            "team_id": mock_request_data.get("team_id"),
            "end_user_id": mock_request_data.get("end_user_id"),
            "metadata": mock_request_data.get("metadata", {}),
        }

        # Step 4: Execute the function with timeout protection

        def execute_guardrail() -> object:
            return apply_fn(test_inputs, safe_request_data, request.input_type)

        try:
            result: Final = await _run_test_guardrail(execute_guardrail, EXECUTION_TIMEOUT_SECONDS)
        except ExecutionTimeoutError:
            return _execution_timeout_response(EXECUTION_TIMEOUT_SECONDS)
        except Exception as e:
            return TestCustomCodeGuardrailResponse(
                success=False,
                error=f"Execution error: {e}",
                error_type="execution",
            )

        # Step 5: Validate and return result
        if not isinstance(result, dict):
            return TestCustomCodeGuardrailResponse(
                success=True,
                result={
                    "action": "allow",
                    "warning": f"Expected dict result, got {type(result).__name__}. Treating as allow.",
                },
            )

        return TestCustomCodeGuardrailResponse(
            success=True,
            result=result,
        )

    except Exception as e:
        verbose_proxy_logger.exception("Error testing custom code guardrail: %s", e)
        return TestCustomCodeGuardrailResponse(
            success=False,
            error=f"Unexpected error: {e}",
            error_type="execution",
        )


_GUARDRAIL_METADATA_ADAPTER: Final = TypeAdapter(Mapping[str, object])


def _metadata_fields(value: object) -> Mapping[str, object]:
    try:
        return _GUARDRAIL_METADATA_ADAPTER.validate_python(value)
    except ValidationError:
        return {}


_WITHHELD_FIELDS: Final[frozenset[str]] = frozenset(
    {
        "user_api_key_request_route",
        "agent_id",
        "user_api_key_auth",
        "user_api_key",
        "user_api_key_hash",
        "headers",
    }
)

_PROXY_RESOLVED_IDENTITY_FIELDS: Final[frozenset[str]] = frozenset(
    {
        "requester_ip_address",
        "user_agent",
        "headers",
        "agent_id",
        "actor_agent_id",
        "target_agent_id",
        "billing_agent_id",
        "agent_execution_mode",
        "verified_human_user_id",
        "user_api_end_user_max_budget",
    }
)


def _is_json_safe(value: object) -> bool:
    try:
        json.dumps(value)
    except (TypeError, ValueError):
        return False
    return True


def _is_proxy_identity_field(key: str) -> bool:
    """Whether a metadata field attributes the authenticated caller rather than the request.

    Pre-call processing owns the whole ``user_api_key_`` namespace, the end user included, and
    fills the agent, connection and header fields from the key and the connection right after,
    so a caller value never reaches an LLM route. The same fields are reserved here.
    """
    return key in _PROXY_RESOLVED_IDENTITY_FIELDS or key == "user_api_key" or key.startswith("user_api_key_")


def _guardrail_request_metadata(
    caller: object, proxy: object, agent_id: str | None = None
) -> dict[str, object]:  # mutable-ok: guardrails annotate the metadata they are handed
    """Caller metadata with the identity fields taken from the authenticated key.

    The result is handed to the guardrail as ``request_data["metadata"]``, which providers
    write their own detection details into, so it cannot be a read-only mapping.

    The caller's bucket goes through the sanitizer the LLM routes use, so this endpoint drops
    the same fields they do, and what that leaves is then overlaid with the identity the proxy
    resolved.

    The request route is withheld from both sides. The tool policy guardrail reads the request
    itself when a route is present, instead of the tools replayed to it, so a route here turns
    its checks off: the caller must not be able to set one, and this endpoint's own route
    describes the evaluation rather than the call being evaluated.

    The agent is taken from ``agent_id``, the one the key authenticated with, and omitted when the
    key is bound to none. Pre-call processing keeps the request's own agent when the key has none,
    so the processed metadata is not a trustworthy source for it either.
    """
    from litellm.proxy.litellm_pre_call_utils import strip_caller_supplied_identity

    sanitized: Final = dict(_metadata_fields(caller))
    strip_caller_supplied_identity(sanitized)
    caller_fields: Final = tuple((key, value) for key, value in sanitized.items() if not _is_proxy_identity_field(key))
    key_identity: Final = tuple(
        (key, value)
        for key, value in _metadata_fields(proxy).items()
        if _is_proxy_identity_field(key) and key not in _WITHHELD_FIELDS and _is_json_safe(value)
    )
    bound_agent: Final = (("agent_id", agent_id),) if agent_id is not None else ()
    return dict((*caller_fields, *key_identity, *bound_agent))


def _execution_timeout_response(timeout: float) -> TestCustomCodeGuardrailResponse:
    return TestCustomCodeGuardrailResponse(
        success=False,
        error=f"Execution timeout: code took longer than {timeout:g} seconds",
        error_type="execution",
    )


async def _run_test_guardrail(execute_guardrail: Callable[[], object], timeout: float) -> object:
    deadline: Final = asyncio.get_running_loop().time() + timeout
    raw_result: Final = await call_off_loop_with_timeout(execute_guardrail, timeout, label="test")
    if not inspect.iscoroutine(raw_result):
        return raw_result
    remaining: Final = max(deadline - asyncio.get_running_loop().time(), 0.0)
    return await await_with_timeout(raw_result, remaining, label="test")


_RESPONSE: Final[TypeAdapter[GuardrailEndpointResponse]] = TypeAdapter(GuardrailEndpointResponse)


class _GuardrailLoggingObj(Protocol):
    call_type: str
    model_call_details: dict[str, object]

    @property
    def update_messages(self) -> "Callable[..., object]": ...

    @property
    def async_success_handler(self) -> "Callable[..., Awaitable[object]]": ...


class _GuardrailProxyLogging(Protocol):
    @property
    def post_call_success_hook(self) -> "Callable[..., Awaitable[object]]": ...


def _patch_logging_obj_for_guardrail(litellm_logging_obj: _GuardrailLoggingObj, request: ApplyGuardrailRequest) -> None:
    """Configure the logging object so Langfuse/OTEL extract input and output correctly."""
    litellm_logging_obj.call_type = "pass_through_endpoint"
    litellm_logging_obj.model_call_details["call_type"] = "pass_through_endpoint"
    litellm_logging_obj.update_messages(request.messages if request.messages else [_logged_user_message(request)])


def _logged_user_message(request: ApplyGuardrailRequest) -> ChatCompletionUserMessage:
    if not request.images:
        return {"role": "user", "content": request.text}
    text_parts: Final[tuple[ChatCompletionTextObject, ...]] = (
        ({"type": "text", "text": request.text},) if request.text else ()
    )
    image_parts: Final[tuple[ChatCompletionImageObject, ...]] = tuple(
        {"type": "image_url", "image_url": {"url": image}} for image in request.images
    )
    return {"role": "user", "content": [*text_parts, *image_parts]}


async def _guardrail_response_after_success_hook(
    response_handler: StandardGuardrailResponseHandler,
    proxy_logging_obj: _GuardrailProxyLogging,
    data: Mapping[str, object],
    user_api_key_dict: UserAPIKeyAuth,
    response: GuardrailEndpointResponse,
) -> GuardrailEndpointResponse:
    try:
        modified: Final = await proxy_logging_obj.post_call_success_hook(
            data=data,
            user_api_key_dict=user_api_key_dict,
            response=response,
        )
        return response_handler.accept_hook_result(response, modified)
    except Exception:
        verbose_proxy_logger.exception("apply_guardrail: post_call_success_hook failed")
    return response


async def _run_guardrail(
    active_guardrail: CustomGuardrail,
    request: ApplyGuardrailRequest,
    request_data: dict[str, object],  # mutable-ok: the guardrail records its verdict on the request dict
    input_type: Literal["request", "response"],
) -> GenericGuardrailAPIInputs:
    if request.images:
        if request.messages and not request.text and ignores_messages(active_guardrail):
            raise HTTPException(
                status_code=422,
                detail=(
                    f"Guardrail '{request.guardrail_name}' scans 'text' and ignores 'messages', "
                    "so put the text to scan in 'text'."
                ),
            )
        await scan_images(active_guardrail, request.images, request_data, input_type)
        if not request.text and not request.messages:
            return {"texts": []}
    return await active_guardrail.apply_guardrail(
        inputs={"texts": [request.text]},
        request_data=request_data,
        input_type=input_type,
    )


async def _run_guardrail_answering_blocks(
    active_guardrail: CustomGuardrail,
    request: ApplyGuardrailRequest,
    request_data: dict[str, object],  # mutable-ok: the guardrail records its verdict on the request dict
    input_type: Literal["request", "response"],
) -> GenericGuardrailAPIInputs:
    try:
        return await _run_guardrail(active_guardrail, request, request_data, input_type)
    except ModifyResponseException as block:
        if getattr(active_guardrail, "disable_exception_on_block", False) is not True:
            raise
        return {"texts": [block.message]}


def _record_verdict_for_logging(
    request_data: dict[str, object],  # mutable-ok: the logging bridge takes the request dict itself
    data: dict[str, object],  # mutable-ok: the logged request receives the guardrail's verdict
    litellm_logging_obj: object,
) -> None:
    metadata: Final = as_str_mapping(request_data.get("metadata")) or {}
    records: Final = as_object_list(metadata.get("standard_logging_guardrail_information"))
    if not records:
        return
    _append_slg_to_litellm_params(data, list(records))
    _sync_guardrail_info_to_logging_obj(request_data, litellm_logging_obj)


async def _emit_guardrail_success_logs(
    response_handler: StandardGuardrailResponseHandler,
    proxy_logging_obj: _GuardrailProxyLogging,
    litellm_logging_obj: _GuardrailLoggingObj | None,
    data: Mapping[str, object],
    user_api_key_dict: UserAPIKeyAuth,
    response: GuardrailEndpointResponse,
    start_time: datetime,
) -> GuardrailEndpointResponse:
    """Apply the success hook and log the response returned to the caller."""
    updated_response: Final = await _guardrail_response_after_success_hook(
        response_handler, proxy_logging_obj, data, user_api_key_dict, response
    )

    # Build the logging payload after post_call_success_hook so that logged
    # data matches what the caller actually receives if the hook modified
    # the response.
    response_for_logging: Final = {"response": _RESPONSE.dump_python(updated_response, mode="json")}

    if litellm_logging_obj is not None:
        end_time: Final = datetime.now(timezone.utc)
        try:
            await litellm_logging_obj.async_success_handler(
                result=response_for_logging,
                start_time=start_time,
                end_time=end_time,
                cache_hit=False,
            )
        except Exception:
            verbose_proxy_logger.exception("apply_guardrail: async_success_handler failed")

    return updated_response


@router.post(
    "/guardrails/apply_guardrail",
    openapi_extra=route_category(RouteCategory.RUNS_CALLER_INPUT),
    response_model=GuardrailEndpointResponse,
)
@router.post(
    "/apply_guardrail",
    openapi_extra=route_category(RouteCategory.RUNS_CALLER_INPUT),
    response_model=GuardrailEndpointResponse,
)
@role_route(Permission.GUARDRAIL_TEST)
async def apply_guardrail(
    fastapi_request: Request,
    request: ApplyGuardrailRequest,
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
):
    """
    Apply a guardrail to text input and return the processed result.

    This endpoint allows testing guardrails by applying them to custom text inputs.
    """
    import traceback

    from litellm.litellm_core_utils.thread_pool_executor import (
        executor as thread_pool_executor,
    )
    from litellm.proxy.common_request_processing import ProxyBaseLLMRequestProcessing
    from litellm.proxy.proxy_server import (
        general_settings,
        proxy_config,
        proxy_logging_obj,
        version,
    )
    from litellm.proxy.utils import (
        GUARDRAIL_ENDPOINT_FAILURE,
        GUARDRAIL_ENDPOINT_FAILURE_KEY,
        handle_exception_on_proxy,
    )

    data: dict[str, object] = {
        "guardrail_name": request.guardrail_name,
        "input": [request.text],
        "messages": request.messages or [],
        **({"images": list(request.images)} if request.images else {}),
        "metadata": {"route": "/apply_guardrail"},
    }
    litellm_logging_obj = None
    start_time: Final = datetime.now(timezone.utc)

    from litellm.proxy.common_utils.registry_read_through import (
        get_initialized_guardrail_with_read_through,
    )

    try:
        active_guardrail: Final[CustomGuardrail | None] = await get_initialized_guardrail_with_read_through(
            guardrail_name=request.guardrail_name
        )
        caller_team: Final = {"metadata": {"user_api_key_team_id": user_api_key_dict.team_id}}
        if active_guardrail is None or not (
            may(user_api_key_dict, Permission.GUARDRAIL_TEST) or active_guardrail.team_scope_allows(caller_team)
        ):
            raise HTTPException(
                status_code=404,
                detail=f"Guardrail '{request.guardrail_name}' not found. Please ensure the guardrail is configured in your LiteLLM proxy.",
            )

        request_processor: Final = ProxyBaseLLMRequestProcessing(data=data)
        (
            data,
            litellm_logging_obj,
        ) = await request_processor.common_processing_pre_call_logic(
            request=fastapi_request,
            general_settings=general_settings,
            user_api_key_dict=user_api_key_dict,
            version=version,
            proxy_logging_obj=proxy_logging_obj,
            proxy_config=proxy_config,
            route_type="apply_guardrail",
        )

        if litellm_logging_obj is not None:
            _patch_logging_obj_for_guardrail(litellm_logging_obj, request)

        response_handler: Final = GUARDRAIL_RESPONSE_HANDLERS[request.response_format]
        request_data: Final = dict(response_handler.prepare_request_data(request))
        caller_metadata: Final = request_data.get("metadata")
        metadata: Final = _guardrail_request_metadata(
            caller_metadata,
            _GUARDRAIL_METADATA_ADAPTER.validate_python(data).get("metadata"),
            agent_id=user_api_key_dict.invoked_agent_id or user_api_key_dict.agent_id,
        )
        request_data["metadata"] = metadata
        input_type: Final = response_handler.resolve_input_type(request, active_guardrail)
        try:
            guardrailed_inputs: Final = await _run_guardrail_answering_blocks(
                active_guardrail, request, request_data, input_type
            )
        finally:
            _record_verdict_for_logging(request_data, data, litellm_logging_obj)
        response: Final = response_handler.build_response(request, guardrailed_inputs, request_data)
    except Exception as e:
        if litellm_logging_obj is not None:
            data[GUARDRAIL_ENDPOINT_FAILURE_KEY] = GUARDRAIL_ENDPOINT_FAILURE
            try:
                await litellm_logging_obj.async_failure_handler(
                    exception=e,
                    traceback_exception=traceback.format_exc(),
                )
            except Exception:
                verbose_proxy_logger.exception("apply_guardrail: async_failure_handler failed")
            try:
                thread_pool_executor.submit(
                    litellm_logging_obj.failure_handler,
                    e,
                    traceback.format_exc(),
                )
            except Exception:
                verbose_proxy_logger.exception("apply_guardrail: failure_handler submit failed")
        try:
            transformed_exception: Final = await proxy_logging_obj.post_call_failure_hook(
                user_api_key_dict=user_api_key_dict,
                original_exception=e,
                request_data=data,
            )
            if isinstance(transformed_exception, Exception):
                e = transformed_exception
        except Exception:
            verbose_proxy_logger.exception("apply_guardrail: post_call_failure_hook failed")
        raise handle_exception_on_proxy(status_typed_proxy_exception(e) if isinstance(e, HTTPException) else e)

    # Success logging outside except so a hook error never triggers failure handlers.
    logged_response: Final = await _emit_guardrail_success_logs(
        response_handler=response_handler,
        proxy_logging_obj=proxy_logging_obj,
        litellm_logging_obj=litellm_logging_obj,
        data=data,
        user_api_key_dict=user_api_key_dict,
        response=response,
        start_time=start_time,
    )
    return logged_response


# Usage (dashboard) endpoints: overview, detail, logs
router.include_router(guardrails_usage_router)
