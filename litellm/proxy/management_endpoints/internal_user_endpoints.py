"""
Internal User Management Endpoints


These are members of a Team on LiteLLM

/user/new
/user/update
/user/bulk_update
/user/delete
/user/info
/user/list
"""

import asyncio
import contextlib
import json
import traceback
from collections.abc import Awaitable, Mapping, Sequence
from datetime import datetime, timezone
from types import MappingProxyType
from typing import Final, Literal, Protocol, TypeAlias, TypeVar, cast, overload

import fastapi
from fastapi import APIRouter, Depends, Header, HTTPException, Request, status
from pydantic import ConfigDict, JsonValue, TypeAdapter, ValidationError, with_config
from typing_extensions import ReadOnly, TypedDict

import litellm
from litellm._internal_context import with_service_target
from litellm._logging import verbose_proxy_logger
from litellm._uuid import uuid
from litellm.litellm_core_utils.core_helpers import as_str_mapping, attribute_or_none, require_get
from litellm.litellm_core_utils.safe_json_dumps import safe_dumps
from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler
from litellm.models.team import BudgetLimitEntry
from litellm.proxy._types import *
from litellm.proxy.auth.auth_checks import (
    escape_ilike,
    evict_budget_windows_absent_marker,
    forget_missing_user,
    get_team_object,
    get_user_object,
)
from litellm.proxy.auth.auth_utils import (
    enforce_batch_limits_are_admin_only,
    enforce_budget_throttle_metadata_is_admin_only,
    enforce_vector_store_index_grants_are_admin_only,
)
from litellm.proxy.auth.litellm_license import LicenseCheck
from litellm.proxy.auth.password_policy import (
    validate_password_not_breached,
    validate_password_policy,
    validate_passwords_bulk,
)
from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
from litellm.proxy.common_utils.ai_tool_identity import BLOCKED_AI_TOOLS_METADATA_KEY, blocked_ai_tools
from litellm.proxy.common_utils.cache_invalidation_pubsub import evict_and_broadcast
from litellm.proxy.common_utils.callback_utils import strip_callback_config
from litellm.proxy.common_utils.openai_error_payload import openai_shaped_proxy_exception, proxy_exception_for
from litellm.proxy.common_utils.timezone_utils import get_budget_reset_time, keeps_budget_reset
from litellm.proxy.common_utils.user_api_key_cache import AUTH_OBJECTS_TARGET
from litellm.proxy.db.exception_handler import PrismaDBExceptionHandler
from litellm.proxy.guardrails.guardrail_helpers import validate_guardrail_names
from litellm.proxy.hooks.model_max_budget_limiter import build_model_max_budget_usage
from litellm.proxy.hooks.user_management_event_hooks import UserManagementEventHooks
from litellm.proxy.management.teams.authz import is_team_admin
from litellm.proxy.management_endpoints.common_daily_activity import (
    DailySpendRecord,
    ScopeDenied,
    get_daily_activity,
    raise_public,
)
from litellm.proxy.management_endpoints.common_utils import (  # noqa: F401  # legacy module exports
    ROLLOVER_BUDGET_FIELDS,
    SET_METADATA_KEEPING_STORED_TOOL_BLOCK_SQL,
    BlockedAiToolsWrite,
    InvalidBlockedAiTools,
    _user_has_admin_view,  # pyright: ignore[reportPrivateUsage,reportUnusedImport]  # backwards-compatible package export
    blocked_ai_tools_or_default,
    check_opted_out_global_guardrails_caller_permission,
    configured_default_internal_user_params,
    fields_besides_metadata,
    invalid_blocked_ai_tools,
    metadata_keeping_stored_tool_block_args,
    metadata_numbers_fit_a_row,
    metadata_sends_blocked_ai_tools,
    new_blocked_ai_tools_admin_only,
    raise_blocked_ai_tools_failure,
    refuse_blocked_ai_tools_failure,
    require_caller_user_id_for_non_admin,
    semantic_cache_metadata_changed,
    user_api_key_has_admin_view,
    validate_budget_duration,
    validate_finite_spend,
    validate_rollover_budget_patch,
    validate_semantic_cache_metadata,
    with_blocked_ai_tools,
)
from litellm.proxy.management_endpoints.key_management_endpoints import (  # noqa: F401  # legacy module exports
    _check_permissions_caller_permission,  # pyright: ignore[reportPrivateUsage,reportUnusedImport]  # backwards-compatible package export
    check_permissions_caller_permission,
    customer_key_actor,
    generate_key_helper_fn,
    prepare_metadata_fields,
    raise_on_key_config_model_list_change,
    raise_on_lens_switch_change,
    raise_on_logging_credential_change,
    require_model_max_budget_license,
    resolve_key_allowed_ips,
    validated_customer_key_metadata,
)
from litellm.proxy.management_helpers.audit_logs import with_audit_actor
from litellm.proxy.management_helpers.budget_limits_usage import build_budget_limits_usage
from litellm.proxy.management_helpers.bulk_user_deletion import delete_scope_error, delete_users_from_current_teams
from litellm.proxy.management_helpers.object_permission_utils import (  # noqa: F401  # legacy module exports
    _set_object_permission,  # pyright: ignore[reportPrivateUsage,reportUnusedImport]  # backwards-compatible package export
    handle_update_object_permission_common,
    reject_clearing_app_grants,
    set_object_permission,
)
from litellm.proxy.management_helpers.team_roster_sync import user_tx_db
from litellm.proxy.management_helpers.utils import (
    BUDGET_WINDOWS_ADAPTER,
    budget_windows_json,
    management_endpoint_wrapper,
)
from litellm.proxy.utils import handle_exception_on_proxy, hash_password, query_raw_rows, run_off_loop_if_fips
from litellm.redis.stores.auth_cache import AuthObject
from litellm.redis.stores.spend_counters import (
    user_counter,
    user_window_counter,
)
from litellm.repositories.budget_limits_repository import (
    BudgetLimitsTransaction,
    rebase_budget_limits_update,
)
from litellm.repositories.chunked_in import find_many_in, update_many_in
from litellm.repositories.prisma_protocols import TableActions
from litellm.repositories.table_repositories import (
    OrganizationMembershipRepository,
)
from litellm.repositories.team_repository import TeamRepository
from litellm.repositories.user_repository import UserRepository
from litellm.repositories.verification_token_repository import (
    VerificationTokenRepository,
)
from litellm.types.proxy.management_endpoints.common_daily_activity import (
    SpendAnalyticsPaginatedResponse,
)
from litellm.types.proxy.management_endpoints.internal_user_endpoints import (
    BulkUpdateUserRequest,
    BulkUpdateUserResponse,
    UserListResponse,
    UserSearchWhere,
    UserUpdateResult,
)
from litellm.types.proxy.management_endpoints.key_requests import GenerateKeyRequest
from litellm.types.proxy.management_endpoints.scim_v2 import (
    SCIM_DIRECTORY_METADATA_KEYS,
)
from litellm.types.utils import BudgetConfig

if TYPE_CHECKING:
    from prisma import models as prisma_models
    from prisma import types as prisma_types

    from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache
    from litellm.proxy.proxy_server import PrismaClient
    from litellm.proxy.utils import ProxyLogging

_KeyRow: TypeAlias = "LiteLLM_VerificationToken | prisma_models.LiteLLM_VerificationToken"
_TeamRow: TypeAlias = "LiteLLM_TeamTable | prisma_models.LiteLLM_TeamTable"
_UserInfoTeamRow: TypeAlias = "TeamListResponseObject | prisma_models.LiteLLM_TeamTable"

router: Final = APIRouter()
_USER_MODEL_BUDGET_ADAPTER: Final = TypeAdapter(dict[str, float | BudgetConfig])
_USER_CACHE_INVALIDATION_BATCH_SIZE: Final = 50
_JSON_VALUE_ADAPTER: Final[TypeAdapter[JsonValue]] = TypeAdapter(JsonValue)


_LOCK_ALL_USERS_SQL: Final = (
    'SELECT 1 AS locked FROM "LiteLLM_UserTable" WHERE TRUE ORDER BY user_id COLLATE "C" FOR UPDATE'
)
_WRITE_ALL_USERS_METADATA_KEEPING_TOOL_BLOCKS_SQL: Final = (
    f'UPDATE "LiteLLM_UserTable" AS stored SET {SET_METADATA_KEEPING_STORED_TOOL_BLOCK_SQL}'
)
_LOCK_USER_ROLLOVER_SQL: Final = 'SELECT max_budget, rollover_max_budget, budget_duration FROM "LiteLLM_UserTable" WHERE user_id = $1::text FOR UPDATE'
_WRITE_USER_METADATA_KEEPING_TOOL_BLOCK_SQL: Final = (
    f'UPDATE "LiteLLM_UserTable" AS stored SET {SET_METADATA_KEEPING_STORED_TOOL_BLOCK_SQL}'
    " WHERE stored.user_id = $3::text"
)
_WRITE_UNCAPPED_USER_METADATA_KEEPING_TOOL_BLOCK_SQL: Final = (
    f"{_WRITE_USER_METADATA_KEEPING_TOOL_BLOCK_SQL} AND stored.rollover_max_budget IS NULL"
)


@with_config(ConfigDict(extra="allow", strict=True))
class _AdminTeamAndKeyRows(TypedDict):
    keys: ReadOnly[Sequence[object] | None]
    teams: ReadOnly[Sequence[object] | None]


_ADMIN_TEAM_AND_KEY_ROWS_ADAPTER: Final = TypeAdapter(
    list[_AdminTeamAndKeyRows], config=ConfigDict(hide_input_in_errors=True)
)
_TEAM_METADATA_ADAPTER: Final = TypeAdapter(dict[str, object], config=ConfigDict(hide_input_in_errors=True))
_ADMIN_KEY_ROW_ADAPTER: Final = TypeAdapter(
    dict[str, object], config=ConfigDict(strict=True, hide_input_in_errors=True)
)
_ADMIN_USER_ROW_ADAPTER: Final = TypeAdapter(dict[str, object], config=ConfigDict(hide_input_in_errors=True))
_ADMIN_BUDGET_LIMITS_ADAPTER: Final[TypeAdapter[Sequence[BudgetLimitEntry] | str | None]] = TypeAdapter(
    Sequence[BudgetLimitEntry] | str | None
)


def _user_table(
    prisma_client: "PrismaClient | None",
) -> "TableActions[prisma_models.LiteLLM_UserTable]":
    user_table: Final[TableActions[prisma_models.LiteLLM_UserTable]] = UserRepository(prisma_client).table
    return user_table


def _team_table(
    prisma_client: "PrismaClient | None",
) -> "TableActions[prisma_models.LiteLLM_TeamTable]":
    team_table: Final[TableActions[prisma_models.LiteLLM_TeamTable]] = TeamRepository(prisma_client).table
    return team_table


def _verification_token_table(
    prisma_client: "PrismaClient | None",
) -> "TableActions[prisma_models.LiteLLM_VerificationToken]":
    token_table: Final[TableActions[prisma_models.LiteLLM_VerificationToken]] = VerificationTokenRepository(
        prisma_client
    ).table
    return token_table


def _organization_membership_table(
    prisma_client: "PrismaClient | None",
) -> "TableActions[prisma_models.LiteLLM_OrganizationMembership]":
    membership_table: Final[TableActions[prisma_models.LiteLLM_OrganizationMembership]] = (
        OrganizationMembershipRepository(prisma_client).table
    )
    return membership_table


async def _hash_password_in_dict(
    data: dict,
    general_settings: Mapping[str, object],
    password_prevalidated: bool = False,
    hibp_client: AsyncHTTPHandler | None = None,
) -> None:
    """Validate and hash password field in-place if present.

    ``password_prevalidated`` skips the policy checks for callers that already
    validated the password (the bulk path screens its whole batch upfront).

    An admin-set password is known to whoever set it, so the user is also
    flagged for a forced password change at next login."""
    if "password" in data and data["password"] is not None:
        if not password_prevalidated:
            validate_password_policy(data["password"], general_settings)
            await validate_password_not_breached(data["password"], general_settings, hibp_client)
        data["password"] = await run_off_loop_if_fips(hash_password, data["password"])
        data["password_reset_required"] = True
        data["last_breach_check_at"] = None


def _strip_password_from_response(response: object) -> None:
    """Strip password from API response (handles dicts, nested dicts, and Prisma models)."""
    if isinstance(response, dict):
        response.pop("password", None)
        if isinstance(response.get("data"), dict):
            response["data"].pop("password", None)
        elif hasattr(response.get("data"), "__dict__"):
            response["data"].__dict__.pop("password", None)


def _user_update_response(response: Mapping[str, object]) -> Mapping[str, object]:
    nested: Final = response.get("data")
    if isinstance(nested, BaseModel) and getattr(nested, "rollover_max_budget", None) is None:
        return {
            **response,
            "data": nested.model_dump(
                mode="json", by_alias=True, exclude={"password", "rollover_max_budget", "rollover_credit"}
            ),
        }
    row: Final = as_str_mapping(nested)
    if row is not None and row.get("rollover_max_budget") is None:
        return {**response, "data": _without_rollover_fields(row)}
    if nested is None and response.get("rollover_max_budget") is None:
        return _without_rollover_fields(response)
    return response


def _without_rollover_fields(row: Mapping[str, object]) -> Mapping[str, object]:
    return {key: value for key, value in row.items() if key not in {"rollover_max_budget", "rollover_credit"}}


def _update_internal_new_user_params(data_json: dict, data: NewUserRequest) -> dict[str, object]:
    if "user_id" in data_json and data_json["user_id"] is None:
        data_json["user_id"] = str(uuid.uuid4())

    auto_create_key: Final = data_json.pop("auto_create_key", True)

    if auto_create_key is False:
        data_json["table_name"] = "user"  # only create a user, don't create key if 'auto_create_key' set to False

    default_params: Final = configured_default_internal_user_params()
    applies_defaults: Final = bool(default_params) and (
        data.user_role != LitellmUserRoles.PROXY_ADMIN.value and data.user_role != LitellmUserRoles.PROXY_ADMIN
    )
    if applies_defaults:
        for key, value in default_params.items():
            if key in ("available_teams", "blocked_ai_tools"):
                continue
            elif (
                key not in data_json
                or data_json[key] is None
                or key == "models"
                and isinstance(data_json[key], list)
                and len(data_json[key]) == 0
            ):
                data_json[key] = value

    ## INTERNAL USER ROLE ONLY DEFAULT PARAMS ##
    if data.user_role is not None and data.user_role == LitellmUserRoles.INTERNAL_USER.value:
        if litellm.max_internal_user_budget is not None and data_json.get("max_budget") is None:
            data_json["max_budget"] = litellm.max_internal_user_budget

        if litellm.internal_user_budget_duration is not None and data_json.get("budget_duration") is None:
            data_json["budget_duration"] = litellm.internal_user_budget_duration

    data_json.pop("teams", None)  # handled separately
    if not applies_defaults:
        return data_json
    block: Final = blocked_ai_tools_or_default(
        data.blocked_ai_tools, attribute_or_none(data, "metadata"), default_params
    )
    if isinstance(block, InvalidBlockedAiTools):
        raise_blocked_ai_tools_failure(block)
    return {**data_json, "blocked_ai_tools": list(block)}


async def _check_duplicate_user_field(
    field_name: str,
    field_value: str | None,
    prisma_client: "PrismaClient | None",
    *,
    case_insensitive: bool = False,
    label: str | None = None,
) -> None:
    """
    Helper function to check if a field already exists in the user table.

    Args:
        field_name (str): Database field name to check.
        field_value (Optional[str]): Value to check for duplicates.
        prisma_client (Any): Database client instance.
        case_insensitive (bool): Whether to use case-insensitive comparison.
        label (Optional[str]): Human readable label for error messages.

    Raises:
        Exception: If database is not connected.
        HTTPException: If a user with the given field value already exists.
    """
    if field_value:
        if prisma_client is None:
            raise Exception("Database not connected")

        value: Final = field_value.strip()
        condition: Final = (
            {"equals": escape_ilike(value), "mode": "insensitive"} if case_insensitive else {"equals": value}
        )
        where_clause: Final = {field_name: condition}

        existing_user: Final[object] = await UserRepository(prisma_client).table.find_first(where=where_clause)

        if existing_user is not None:
            existing_value: Final = getattr(existing_user, field_name, value)
            error_label: Final = label or field_name
            raise HTTPException(
                status_code=409,
                detail={"error": f"User with {error_label} {existing_value} already exists"},
            )


async def _check_duplicate_user_email(user_email: str | None, prisma_client: "PrismaClient | None") -> None:
    """
    Helper function to check if a user email already exists in the database.
    """
    await _check_duplicate_user_field(
        field_name="user_email",
        field_value=user_email,
        prisma_client=prisma_client,
        case_insensitive=True,
        label="email",
    )


async def _check_duplicate_user_id(user_id: str | None, prisma_client: "PrismaClient | None") -> None:
    """
    Helper function to check if a user id already exists in the database.
    """
    await _check_duplicate_user_field(
        field_name="user_id",
        field_value=user_id,
        prisma_client=prisma_client,
        label="id",
    )


async def _add_user_to_organizations(
    user_id: str,
    organizations: list[str],
    prisma_client: "PrismaClient",
    user_api_key_dict: UserAPIKeyAuth,
):
    """
    Add a user to organizations
    """
    from litellm.proxy.management_endpoints.organization_endpoints import (
        organization_member_add,
    )

    tasks: Final[list[Awaitable[object]]] = []
    for organization_id in organizations:
        tasks.append(
            organization_member_add(
                data=OrganizationMemberAddRequest(
                    organization_id=organization_id,
                    member=[
                        OrgMember(
                            user_id=user_id,
                            role=LitellmUserRoles.INTERNAL_USER,
                        )
                    ],
                ),
                http_request=Request(
                    scope={"type": "http", "path": "/user/new"},
                ),
                user_api_key_dict=user_api_key_dict,
            )
        )
    await asyncio.gather(*tasks, return_exceptions=True)


async def _add_user_to_team(
    user_id: str,
    team_id: str,
    user_api_key_dict: UserAPIKeyAuth,
    user_email: str | None = None,
    max_budget_in_team: float | None = None,
    user_role: Literal["user", "admin"] = "user",
):
    from litellm.proxy.management_endpoints.team_endpoints import team_member_add

    try:
        await team_member_add(
            data=TeamMemberAddRequest(
                team_id=team_id,
                member=Member(
                    user_id=user_id,
                    role=user_role,
                    user_email=user_email,
                ),
                max_budget_in_team=max_budget_in_team,
            ),
            user_api_key_dict=user_api_key_dict,
        )
    except HTTPException as e:
        if e.status_code == 400 and ("already exists" in str(e) or "doesn't exist" in str(e)):
            verbose_proxy_logger.debug(
                "litellm.proxy.management_endpoints.internal_user_endpoints.new_user(): User already exists in team - %s",
                e,
            )
        else:
            verbose_proxy_logger.error(
                "litellm.proxy.management_endpoints.internal_user_endpoints._add_user_to_team(): "
                "failed to add user %s to team %s - %s",
                user_id,
                team_id,
                str(e),
            )
    except Exception as e:
        if (
            "already exists" in str(e)
            or "doesn't exist" in str(e)
            or isinstance(e, ProxyException)
            and ProxyErrorTypes.team_member_already_in_team in e.type
        ):
            verbose_proxy_logger.debug(
                "litellm.proxy.management_endpoints.internal_user_endpoints.new_user(): User already exists in team - %s",
                e,
            )
        else:
            verbose_proxy_logger.error(
                "litellm.proxy.management_endpoints.internal_user_endpoints._add_user_to_team(): "
                "failed to add user %s to team %s - %s",
                user_id,
                team_id,
                str(e),
            )
            raise e


def check_if_default_team_set() -> list[str] | list[NewUserRequestTeam] | None:
    if litellm.default_internal_user_params is None:
        return None
    teams: Final = litellm.default_internal_user_params.get("teams")
    if teams is not None:
        if all(isinstance(team, str) for team in teams):
            return teams
        elif all(isinstance(team, dict) for team in teams):
            return [
                NewUserRequestTeam(
                    team_id=team.get("team_id"),
                    max_budget_in_team=team.get("max_budget_in_team"),
                    user_role=team.get("user_role", "user"),
                )
                for team in teams
            ]
        else:
            verbose_proxy_logger.error(
                "Invalid team type in default internal user params: %s",
                teams,
            )
    return None


async def add_new_user_to_default_team(
    user_id: str,
    user_email: str | None,
    user_api_key_dict: UserAPIKeyAuth,
    teams: Sequence[str | NewUserRequestTeam],
    prisma_client: "PrismaClient",
    teams_are_defaults: bool = True,
):
    requested: Final = tuple(_default_team_membership(team) for team in teams)
    memberships: Final = (
        await _memberships_on_team_member_budget(requested, prisma_client) if teams_are_defaults else requested
    )
    for membership in memberships:
        with contextlib.suppress(Exception):
            await _add_user_to_team(
                user_id=user_id,
                team_id=membership.team_id,
                user_email=user_email,
                user_api_key_dict=user_api_key_dict,
                max_budget_in_team=membership.max_budget_in_team,
                user_role=membership.user_role,
            )


async def _memberships_on_team_member_budget(
    memberships: tuple[NewUserRequestTeam, ...], prisma_client: "PrismaClient"
) -> tuple[NewUserRequestTeam, ...]:
    """A default team's max_budget_in_team is already the team's member budget, which also carries the reset."""
    capped_team_ids: Final = [m.team_id for m in memberships if m.max_budget_in_team is not None]
    if not capped_team_ids:
        return memberships
    team_rows: Final = await find_many_in(_team_table(prisma_client), "team_id", capped_team_ids)
    budgeted_team_ids: Final = frozenset(
        row.team_id
        for row in team_rows
        if isinstance(row.metadata, dict)
        and _TEAM_METADATA_ADAPTER.validate_python(row.metadata).get("team_member_budget_id") is not None
    )
    return tuple(
        m.model_copy(update={"max_budget_in_team": None}) if m.team_id in budgeted_team_ids else m for m in memberships
    )


def _default_team_membership(team: str | NewUserRequestTeam) -> NewUserRequestTeam:
    if isinstance(team, str):
        return NewUserRequestTeam(team_id=team)
    if isinstance(team, NewUserRequestTeam):
        return team
    raise ValueError(f"Invalid team type: {type(team)}")


async def _fetch_user_team_ids(user_id: str, prisma_client: "PrismaClient") -> tuple[str, ...]:
    user_row: Final = await _user_table(prisma_client).find_unique(where={"user_id": user_id})
    return tuple(user_row.teams) if user_row is not None else ()


def enforce_user_semantic_cache_admin(caller: UserAPIKeyAuth, requested: object, stored: object) -> None:
    if not semantic_cache_metadata_changed(requested, stored):
        return
    if caller.user_role != LitellmUserRoles.PROXY_ADMIN:
        raise HTTPException(
            status_code=403,
            detail={"error": "Only proxy admins can change metadata.cache_params on a user."},
        )
    validate_semantic_cache_metadata(requested, stored)


async def _license_blocks_new_user(license_check: LicenseCheck, prisma_client: "PrismaClient") -> bool:
    if license_check.user_seat_limit() is None:
        return False
    billable_users: Final = await UserRepository(prisma_client).count_billable_users()
    return billable_users > 0 and license_check.is_over_limit(total_users=billable_users)


@router.post(
    "/user/new",
    tags=["Internal User management"],
    dependencies=[Depends(user_api_key_auth)],
    response_model=NewUserResponse,
)
@management_endpoint_wrapper
async def new_user(
    data: NewUserRequest,
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
):
    """
    Use this to create a new INTERNAL user with a budget.
    Internal Users can access LiteLLM Admin UI to make keys, request access to models.
    This creates a new user and generates a new api key for the new user. The new api key is returned.

    Returns user id, budget + new key.

    Parameters:
    - user_id: Optional[str] - Specify a user id. If not set, a unique id will be generated.
    - user_alias: Optional[str] - A descriptive name for you to know who this user id refers to.
    - teams: Optional[list] - specify a list of team id's a user belongs to.
    - user_email: Optional[str] - Specify a user email.
    - send_invite_email: Optional[bool] - Specify if an invite email should be sent.
    - user_role: Optional[str] - Specify a user role - "proxy_admin", "proxy_admin_viewer", "internal_user", "internal_user_viewer", "team", "customer". Info about each role here: `https://github.com/BerriAI/litellm/litellm/proxy/_types.py#L20`
    - max_budget: Optional[float] - Specify max budget for a given user.
    - rollover_max_budget: Optional[float] - Cap in USD for the base budget plus unused allowance carried forward. Requires a reset period and must exceed the base budget.
    - budget_duration: Optional[str] - Budget is reset at the end of specified duration. If not set, budget is never reset. You can set duration as seconds ("30s"), minutes ("30m"), hours ("30h"), days ("30d"), months ("1mo").
    - models: Optional[list] - Model_name's a user is allowed to call. (if empty, key is allowed to call all models). Set to ['no-default-models'] to block all model access. Restricting user to only team-based model access.
    - tpm_limit: Optional[int] - Specify tpm limit for a given user (Tokens per minute)
    - rpm_limit: Optional[int] - Specify rpm limit for a given user (Requests per minute)
    - auto_create_key: bool - Default=True. Flag used for returning a key as part of the /user/new response
    - aliases: Optional[dict] - Model aliases for the user - [Docs](https://litellm.vercel.app/docs/proxy/virtual_keys#model-aliases)
    - config: Optional[dict] - [DEPRECATED PARAM] User-specific config.
    - allowed_cache_controls: Optional[list] - List of allowed cache control values. Example - ["no-cache", "no-store"]. See all values - https://docs.litellm.ai/docs/proxy/caching#turn-on--off-caching-per-request-
    - blocked: Optional[bool] - [Not Implemented Yet] Whether the user is blocked.
    - guardrails: Optional[List[str]] - [Not Implemented Yet] List of active guardrails for the user
    - policies: Optional[List[str]] - List of policy names to apply to the user. Policies define guardrails, conditions, and inheritance rules.
    - permissions: Optional[dict] - [Not Implemented Yet] User-specific permissions, eg. turning off pii masking.
    - metadata: Optional[dict] - Metadata for user, store information for user. Example metadata = {"team": "core-infra", "app": "app2", "email": "bob@example.com" }
    - max_parallel_requests: Optional[int] - Rate limit a user based on the number of parallel requests. Raises 429 error, if user's parallel requests > x.
    - model_max_budget: Optional[dict] - Model-specific max budget for user, keyed by model name, `*` pattern, or model access group. [Docs](https://docs.litellm.ai/docs/proxy/users#add-model-specific-budgets-to-keys)
    - budget_fallbacks: Optional[Dict[str, List[str]]] - Per-model fallback chain tried in order when that model's own `model_max_budget` is exceeded, e.g. {"gpt-4o": ["gpt-4o-mini"]}.
    - model_rpm_limit: Optional[float] - Model-specific rpm limit for user. [Docs](https://docs.litellm.ai/docs/proxy/users#add-model-specific-limits-to-keys)
    - mcp_rpm_limit: Optional[dict] - Per-MCP-server rpm limit, keyed by MCP server name {"github": 100, "slack": 200}. Enforced for keys and teams only; values set on a user are stored but not enforced per user.
    - tag_rpm_limit: Optional[dict] - Per-request-tag rpm limit, keyed by request tag {"cell-1": 1000, "cell-2": 500}. Enforced for keys only; values set on a user are stored but not enforced per user.
    - model_tpm_limit: Optional[float] - Model-specific tpm limit for user. [Docs](https://docs.litellm.ai/docs/proxy/users#add-model-specific-limits-to-keys)
    - spend: Optional[float] - Amount spent by user. Default is 0. Will be updated by proxy whenever user is used. You can set duration as seconds ("30s"), minutes ("30m"), hours ("30h"), days ("30d"), months ("1mo").
    - agent_id: Optional[str] - The agent id associated with the user.
    - team_id: Optional[str] - [DEPRECATED PARAM] The team id of the user. Default is None.
    - duration: Optional[str] - Duration for the key auto-created on `/user/new`. Default is None.
    - key_alias: Optional[str] - Alias for the key auto-created on `/user/new`. Default is None.
    - sso_user_id: Optional[str] - The id of the user in the SSO provider.
    - object_permission: Optional[LiteLLM_ObjectPermissionBase] - internal user-specific object permission. Example - {"vector_stores": ["vector_store_1"], "mcp_servers": ["github"], "mcp_tool_permissions": {"github": ["list_issues"]}}. The MCP grants act as a ceiling on every key this user holds, or only add access when `mcp_user_permissions_mode` is `additive`. IF null or {} then no object permission.
    - prompts: Optional[List[str]] - List of allowed prompts for the user. If specified, the user will only be able to use these specific prompts.
    - blocked_ai_tools: Optional[List[str]] - AI tool ids this user's requests may not come from, read from the User-Agent, like ["copilot", "user-agent:curl"]. A blocked tool gets a 403.
    - organizations: List[str] - List of organization id's the user is a member of
    - budget_limits: Optional[list] - Budget windows the user carries at the same time. Each window has a budget_duration and a max_budget, and whichever window runs out first blocks the user. Example - [{"budget_duration": "1h", "max_budget": 1.0}, {"budget_duration": "1mo", "max_budget": 100.0}].
    - password: Optional[str] - Not supported; any value is rejected with a 422. Users set their own password through an invitation link (POST /invitation/new).
    Returns:
    - key: (str) The generated api key for the user
    - expires: (datetime) Datetime object for when key expires.
    - user_id: (str) Unique user id - used for tracking spend across multiple keys for same user id.
    - max_budget: (float|None) Max budget for given user.

    Usage Example 

    ```shell
     curl -X POST "http://localhost:4000/user/new" \
     -H "Content-Type: application/json" \
     -H "Authorization: Bearer $LITELLM_MASTER_KEY" \
     -d '{
         "username": "new_user",
         "email": "new_user@example.com"
     }'
    ```
    """
    actor: Final = customer_key_actor(user_api_key_dict)
    if data.auto_create_key and actor is not None:
        validated_customer_key_metadata(data.metadata, None, actor)
    try:
        enforce_user_semantic_cache_admin(user_api_key_dict, attribute_or_none(data, "metadata"), None)
        refuse_blocked_ai_tools_failure(
            new_blocked_ai_tools_admin_only(
                user_api_key_dict, "user", data.blocked_ai_tools, attribute_or_none(data, "metadata")
            )
            or invalid_blocked_ai_tools(data.blocked_ai_tools, attribute_or_none(data, "metadata"))
        )
        from litellm.proxy.proxy_server import _license_check, prisma_client

        if prisma_client is None:
            raise HTTPException(status_code=400, detail=CommonProxyErrors.db_not_connected_error.value)

        validate_budget_duration(data.budget_duration)

        # Check for duplicate user_id or email
        await _check_duplicate_user_id(data.user_id, prisma_client)
        await _check_duplicate_user_email(data.user_email, prisma_client)

        # Check if license is over limit
        if await _license_blocks_new_user(_license_check, prisma_client):
            raise HTTPException(
                status_code=403,
                detail="License is over limit. Please contact support@berri.ai to upgrade your license.",
            )

        # Only proxy admins can create administrative users
        # Check if user_api_key_dict is actually a UserAPIKeyAuth instance (not a Depends object)
        # This can happen when the function is called directly in tests
        if (
            data.user_role in [LitellmUserRoles.PROXY_ADMIN, LitellmUserRoles.PROXY_ADMIN_VIEW_ONLY]
            and isinstance(user_api_key_dict, UserAPIKeyAuth)
            and user_api_key_dict.user_role != LitellmUserRoles.PROXY_ADMIN
        ):
            raise HTTPException(
                status_code=403,
                detail=f"Only proxy admins can create administrative users (proxy_admin, proxy_admin_viewer). Attempted to create user with role: {data.user_role}. Your role: {user_api_key_dict.user_role}",
            )

        if data.auto_create_key and isinstance(user_api_key_dict, UserAPIKeyAuth):
            enforce_batch_limits_are_admin_only(data, None, user_api_key_dict, "key")
            check_opted_out_global_guardrails_caller_permission(
                data.metadata,  # pyright: ignore[reportUnknownMemberType, reportUnknownArgumentType]  # request models declare `metadata` as bare dict
                user_api_key_dict,
            )
            enforce_budget_throttle_metadata_is_admin_only(data, None, user_api_key_dict)
            enforce_vector_store_index_grants_are_admin_only(data, None, None, user_api_key_dict, "key")
            raise_on_key_config_model_list_change(data.config, None, user_api_key_dict)
            raise_on_logging_credential_change(data.metadata, None, user_api_key_dict)
            raise_on_lens_switch_change(data.metadata, None, user_api_key_dict)
            await validate_guardrail_names(
                data.guardrails,
                data.metadata,  # pyright: ignore[reportUnknownMemberType, reportUnknownArgumentType]  # request models declare `metadata` as bare dict
                None,
                prisma_client,
                license_first=False,
            )

        check_permissions_caller_permission(
            data=data,
            user_api_key_dict=user_api_key_dict,
        )

        data_json = data.json()
        data_json = _update_internal_new_user_params(data_json, data)
        _validate_new_user_rollover(data_json, data.rollover_max_budget)
        allowed_ips: Final = GenerateKeyRequest.validate_allowed_ips(data_json.get("allowed_ips"))
        effective_allowed_ips: Final = (
            None if data_json.get("table_name") == "user" else resolve_key_allowed_ips(allowed_ips, actor)
        )
        # Persist the requested grants as their own row and link it, mirroring key/team creation.
        # generate_key_helper_fn only forwards object_permission_id, so without this the entitlement
        # the caller sent would be dropped on the floor.
        data_json = await set_object_permission(  # rebind-ok: pre-existing rebinding on a rename-only line
            data_json=data_json,
            prisma_client=prisma_client,
            can_grant_apps=user_api_key_dict.user_role == LitellmUserRoles.PROXY_ADMIN,
        )
        data_json.pop("password", None)
        teams = data.teams
        if teams is None:
            teams = check_if_default_team_set()
        organization_ids: Final = cast(list[str] | None, data_json.pop("organizations", None))

        key_params: Final = {
            name: value for name, value in data_json.items() if name not in ("allowed_ips", "blocked_ai_tools")
        }
        response: Final = await generate_key_helper_fn(
            request_type="user",
            **key_params,
            allowed_ips=effective_allowed_ips,
            llm_router=None,
            actor=actor,
            key_writer=None,
            blocked_ai_tools=data_json.get("blocked_ai_tools") or (),
        )
        created_user_id: Final = cast(str | None, response.get("user_id", None))
        if created_user_id is not None:
            forget_missing_user(created_user_id)
        # Admin UI Logic
        # Add User to Team and Organization
        # if team_id passed add this user to the team
        _team_id: Final = data_json.get("team_id", None)
        if _team_id is not None:
            await _add_user_to_team(
                user_id=cast(str, response.get("user_id")),
                team_id=_team_id,
                user_api_key_dict=user_api_key_dict,
                user_email=data.user_email,
                max_budget_in_team=None,
                user_role="user",
            )
        elif teams is not None:
            await add_new_user_to_default_team(
                user_id=cast(str, response.get("user_id")),
                user_email=data.user_email,
                user_api_key_dict=user_api_key_dict,
                teams=teams,
                prisma_client=prisma_client,
                teams_are_defaults=data.teams is None,
            )

        user_id: Final = cast(str | None, response.get("user_id", None))
        attached_team_ids: Final = (
            await _fetch_user_team_ids(user_id=user_id, prisma_client=prisma_client)
            if user_id is not None and (_team_id is not None or teams is not None)
            else None
        )

        if organization_ids is not None and user_id is not None:
            await _add_user_to_organizations(
                user_id=user_id,
                organizations=organization_ids,
                prisma_client=prisma_client,
                user_api_key_dict=user_api_key_dict,
            )

        special_keys: Final = ["token", "token_id"]
        response_dict: Final = {}
        for key, value in response.items():
            if key in NewUserResponse.model_fields and key not in special_keys:
                response_dict[key] = value

        response_dict["key"] = response.get("token", "")
        if attached_team_ids is not None:
            response_dict["teams"] = list(attached_team_ids)

        new_user_response: Final = NewUserResponse.model_validate(response_dict)

        #########################################################
        ########## USER CREATED HOOK ################
        #########################################################
        asyncio.create_task(
            UserManagementEventHooks.async_user_created_hook(
                data=data,
                response=new_user_response,
                user_api_key_dict=user_api_key_dict,
            )
        )
        #########################################################
        ########## END USER CREATED HOOK ################
        #########################################################

        return new_user_response
    except Exception as e:
        verbose_proxy_logger.exception("/user/new: Exception occured - %s", e)
        raise handle_exception_on_proxy(e)


@router.get(
    "/user/available_roles",
    tags=["Internal User management"],
    include_in_schema=False,
    dependencies=[Depends(user_api_key_auth)],
)
async def ui_get_available_role(
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
):
    """
    Endpoint used by Admin UI to show all available roles to assign a user
    return {
        "proxy_admin": {
            "description": "Proxy Admin role",
            "ui_label": "Admin"
        }
    }
    """

    _data_to_return: Final = {}
    for role in LitellmUserRoles:
        # We only show a subset of roles on UI
        if role in [
            LitellmUserRoles.PROXY_ADMIN,
            LitellmUserRoles.PROXY_ADMIN_VIEW_ONLY,
            LitellmUserRoles.INTERNAL_USER,
            LitellmUserRoles.INTERNAL_USER_VIEW_ONLY,
        ]:
            _data_to_return[role.value] = {
                "description": role.description,
                "ui_label": role.ui_label,
            }
    return _data_to_return


def get_team_from_list(
    team_list: Sequence[_TeamRow] | None,
    team_id: str,
) -> "_TeamRow | LiteLLM_TeamMembership | None":
    if team_list is None:
        return None

    for team in team_list:
        if team.team_id == team_id:
            return team
    return None


def _is_valid_user_id(user_id: str) -> bool:
    """Validate that a decoded user_id is safe to use downstream."""
    MAX_USER_ID_LENGTH: Final = 512
    if len(user_id) > MAX_USER_ID_LENGTH:
        return False
    # Reject ASCII control characters (U+0000–U+001F)
    for ch in user_id:
        if ord(ch) < 0x20:
            return False
    return True


def get_user_id_from_request(request: Request) -> str | None:
    """
    Get the user id from the request
    """
    # Get the raw query string and parse it properly to handle + characters
    user_id: str | None = None
    query_string: Final = str(request.url.query)
    if "user_id=" in query_string:
        # Extract the user_id value from the raw query string
        import re
        from urllib.parse import unquote

        match: Final = re.search(r"user_id=([^&]*)", query_string)
        if match:
            # Use unquote instead of unquote_plus to preserve + characters
            raw_user_id: Final = unquote(match.group(1))
            if _is_valid_user_id(raw_user_id):
                user_id = raw_user_id
    return user_id


def _normalize_user_info_user_id(request: Request, user_id: str | None) -> str | None:
    """Normalize URL-decoded user_id while preserving '+' characters."""
    if user_id is not None and " " in user_id:
        return get_user_id_from_request(request=request)
    return user_id


def _resolve_user_info_user_id_candidates(request: Request, user_id: str | None) -> tuple[str | None, str | None]:
    normalized_user_id: Final = _normalize_user_info_user_id(request=request, user_id=user_id)
    if normalized_user_id is not None and user_id is not None and normalized_user_id != user_id:
        return normalized_user_id, user_id
    return normalized_user_id, None


def _can_access_user_info_target(target_user_id: str | None, user_api_key_dict: UserAPIKeyAuth) -> bool:
    return user_api_key_has_admin_view(user_api_key_dict) or target_user_id == user_api_key_dict.user_id


def _resolve_user_info_v1_candidates(
    request: Request,
    user_id: str | None,
    user_api_key_dict: UserAPIKeyAuth,
) -> tuple[str | None, str | None]:
    candidates: Final = _resolve_user_info_user_id_candidates(request=request, user_id=user_id)
    primary_user_id: Final = candidates[0]
    fallback_user_id: Final = candidates[1]
    if fallback_user_id is None:
        _enforce_user_info_access(user_id=primary_user_id, user_api_key_dict=user_api_key_dict)
        return primary_user_id, None
    if _can_access_user_info_target(target_user_id=primary_user_id, user_api_key_dict=user_api_key_dict):
        return primary_user_id, fallback_user_id
    _enforce_user_info_access(user_id=fallback_user_id, user_api_key_dict=user_api_key_dict)
    return fallback_user_id, None


async def _lookup_user_info_v2_row(
    primary_user_id: str,
    fallback_user_id: str | None,
    user_api_key_dict: UserAPIKeyAuth,
) -> tuple[str, "prisma_models.LiteLLM_UserTable | None"]:
    primary_row: Final = await _check_user_info_v2_access(
        user_api_key_dict=user_api_key_dict,
        target_user_id=primary_user_id,
    )
    if primary_row is not None or fallback_user_id is None:
        return primary_user_id, primary_row
    fallback_row: Final = await _check_user_info_v2_access(
        user_api_key_dict=user_api_key_dict,
        target_user_id=fallback_user_id,
    )
    if fallback_row is not None:
        return fallback_user_id, fallback_row
    return primary_user_id, None


def _enforce_user_info_access(user_id: str | None, user_api_key_dict: UserAPIKeyAuth) -> None:
    """Re-validate that the caller may read the resolved ``user_id`` after
    URL-decoding has been finalized.

    The route-level check in ``RouteChecks.non_proxy_admin_allowed_routes_check``
    runs against ``request.query_params``, which decodes a literal ``+`` to a
    space. ``_normalize_user_info_user_id`` then re-parses the raw query with
    ``unquote`` so the endpoint can return rows for user_ids that contain ``+``
    (e.g. plus-addressed emails). That asymmetry let an attacker who registered
    a username with a literal space pass the route check and then read another
    user's row by sending the encoded ``+`` form. Re-checking ownership here
    closes the gap without changing the supported user_id grammar.
    """
    if user_id is None:
        return
    # Admin-view roles (PROXY_ADMIN and PROXY_ADMIN_VIEW_ONLY) bypass
    # ownership, mirroring the `/user/info` carve-out that
    # `RouteChecks.non_proxy_admin_allowed_routes_check` applies upstream.
    if user_api_key_has_admin_view(user_api_key_dict):
        return
    if user_id == user_api_key_dict.user_id:
        return
    raise HTTPException(
        status_code=status.HTTP_403_FORBIDDEN,
        detail=(
            f"key not allowed to access this user's info. user_id={user_id}, key's user_id={user_api_key_dict.user_id}"
        ),
    )


class _UserInfoDataClient(Protocol):
    @overload
    async def get_data(self, *, user_id: str) -> "prisma_models.LiteLLM_UserTable | None": ...

    @overload
    async def get_data(
        self,
        *,
        user_id: str | None,
        table_name: Literal["key"],
        query_type: Literal["find_all"],
    ) -> "Sequence[_KeyRow] | None": ...

    @overload
    async def get_data(
        self,
        *,
        team_id_list: list[str],
        table_name: Literal["team"],
        query_type: Literal["find_all"],
    ) -> "Sequence[prisma_models.LiteLLM_TeamTable] | None": ...


async def _get_user_info_row(
    prisma_client: "_UserInfoDataClient",
    user_id: str,
) -> "prisma_models.LiteLLM_UserTable | None":
    return await prisma_client.get_data(user_id=user_id)


async def _lookup_user_info_v1_row(
    prisma_client: _UserInfoDataClient,
    primary_user_id: str | None,
    fallback_user_id: str | None,
    user_api_key_dict: UserAPIKeyAuth,
) -> tuple[str | None, "prisma_models.LiteLLM_UserTable | None"]:
    primary_info: Final = None if primary_user_id is None else await _get_user_info_row(prisma_client, primary_user_id)
    if primary_info is not None or fallback_user_id is None:
        return primary_user_id, primary_info
    if not _can_access_user_info_target(target_user_id=fallback_user_id, user_api_key_dict=user_api_key_dict):
        return primary_user_id, None
    fallback_info: Final = await _get_user_info_row(prisma_client, fallback_user_id)
    if fallback_info is not None:
        return fallback_user_id, fallback_info
    return primary_user_id, None


async def _get_user_info_keys(
    prisma_client: "_UserInfoDataClient",
    user_id: str | None,
) -> "Sequence[_KeyRow] | None":
    return await prisma_client.get_data(
        user_id=user_id,
        table_name="key",
        query_type="find_all",
    )


async def _get_user_info_teams(
    prisma_client: "_UserInfoDataClient",
    user_id: str | None,
    user_info: "prisma_models.LiteLLM_UserTable",
    user_api_key_dict: UserAPIKeyAuth,
) -> tuple[list[_UserInfoTeamRow], Sequence[_UserInfoTeamRow] | None]:
    """Fetch and merge teams from membership + user.teams field."""
    from litellm.proxy.management_endpoints.team_endpoints import list_team

    teams_1: Final = await list_team(
        http_request=Request(
            scope={"type": "http", "path": "/user/info"},
        ),
        user_id=user_id,
        user_api_key_dict=user_api_key_dict,
    )
    listed_teams: Final = teams_1 if teams_1 is not None and isinstance(teams_1, list) else None
    team_list: Final[list[_UserInfoTeamRow]] = list(listed_teams) if listed_teams is not None else []
    team_id_list: Final = [team.team_id for team in team_list]

    teams_2: Sequence[prisma_models.LiteLLM_TeamTable] | None = None
    target_team_ids: Final = getattr(user_info, "teams", None)

    if target_team_ids and isinstance(target_team_ids, list):
        teams_2 = await prisma_client.get_data(
            team_id_list=target_team_ids,
            table_name="team",
            query_type="find_all",
        )
    elif user_api_key_dict.user_id is not None and user_id is None:
        caller_user_info: Final = await prisma_client.get_data(user_id=user_api_key_dict.user_id)
        caller_team_ids: Final = caller_user_info.teams if caller_user_info is not None else None
        if caller_team_ids:
            teams_2 = await prisma_client.get_data(
                team_id_list=caller_team_ids,
                table_name="team",
                query_type="find_all",
            )

    if teams_2 is not None and isinstance(teams_2, list):
        for team in teams_2:
            if team.team_id not in team_id_list:
                team_list.append(team)
                team_id_list.append(team.team_id)

    return team_list, (team_list if listed_teams is not None else teams_1)


_SCIM_DIRECTORY_METADATA_KEYS: Final = SCIM_DIRECTORY_METADATA_KEYS


def _redact_scim_enterprise_metadata(metadata: object) -> object:
    """SCIM enterprise attributes, entitlements, and roles are persisted in user
    metadata so reporting can group on them, but they are directory-only fields
    that generic user-info endpoints must not surface; SCIM clients read them
    through the SCIM endpoints."""
    mapping: Final = as_str_mapping(metadata)
    if not isinstance(mapping, dict) or not _SCIM_DIRECTORY_METADATA_KEYS.intersection(mapping):
        return metadata
    return {k: v for k, v in mapping.items() if k not in _SCIM_DIRECTORY_METADATA_KEYS}


async def _user_budget_limits_usage(
    user_id: str | None, budget_limits: Sequence[object] | str | None
) -> Mapping[str, Mapping[str, object]] | None:
    if user_id is None:
        return None
    return await build_budget_limits_usage(
        budget_limits=budget_limits,
        counter_key=lambda duration: user_window_counter(user_id, duration),
        entity_type="User",
        entity_id=user_id,
    )


_TeamRowT = TypeVar("_TeamRowT", bound=BaseModel)


def _sanitize_user_info_team(team: _TeamRowT) -> _TeamRowT:
    metadata: Final = as_str_mapping(attribute_or_none(team, "metadata"))
    if not isinstance(metadata, dict):
        return team
    return team.model_copy(update={"metadata": strip_callback_config(metadata)})


def _build_user_info_response(
    user_id: str | None,
    user_info: object,
    keys: Sequence[_KeyRow] | None,
    team_list: list[_UserInfoTeamRow],
    teams_1: Sequence[_UserInfoTeamRow] | None,
    model_max_budget_usage: dict[str, dict[str, object]] | None = None,
    budget_limits_usage: Mapping[str, Mapping[str, object]] | None = None,
) -> UserInfoResponse:
    """Create UserInfoResponse while filtering sensitive fields."""
    if user_info is None and keys is not None:
        spend: Final = sum(getattr(k, "spend", 0) for k in keys)
        user_info = {"spend": spend}

    returned_keys: Final = _process_keys_for_user_info(keys=keys, all_teams=teams_1)
    sanitized_team_list: Final = sorted(
        (_sanitize_user_info_team(team) for team in team_list),
        key=lambda x: getattr(x, "team_alias", "") or "",
    )

    _user_info: Final = user_info.model_dump() if isinstance(user_info, BaseModel) else user_info
    info_fields: Final = as_str_mapping(_user_info)
    if isinstance(info_fields, dict):
        info_fields.pop("password", None)
        if info_fields.get("rollover_max_budget") is not None:
            rollover_user: Final = LiteLLM_UserTable.model_validate(info_fields)
            info_fields["rollover_credit"] = rollover_user.active_rollover_credit()
            info_fields["effective_max_budget"] = rollover_user.effective_max_budget()
        else:
            info_fields.pop("rollover_max_budget", None)
            info_fields.pop("rollover_credit", None)
        info_fields["metadata"] = _redact_scim_enterprise_metadata(info_fields.get("metadata"))
        if model_max_budget_usage is not None:
            info_fields["model_max_budget_usage"] = model_max_budget_usage
        if budget_limits_usage is not None:
            info_fields["budget_limits_usage"] = budget_limits_usage

    return UserInfoResponse.model_validate(
        {"user_id": user_id, "user_info": _user_info, "keys": returned_keys, "teams": sanitized_team_list}
    )


@router.get(
    "/user/info",
    tags=["Internal User management"],
    dependencies=[Depends(user_api_key_auth)],
    response_model=UserInfoResponse,
)
@management_endpoint_wrapper
async def user_info(
    request: Request,
    user_id: str | None = fastapi.Query(default=None, description="User ID in the request parameters"),
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
    admin_mcp: bool = fastapi.Query(
        default=False,
        description="Include the caller's current admin MCP route permissions. An admin caller with no user_id gets empty keys and teams",
    ),
    mcp_tool: str | None = fastapi.Query(default=None, description="Admin MCP tool to authorize for this caller"),
    mcp_path: str | None = fastapi.Query(
        default=None,
        description="URL-encoded concrete management path used by the MCP tool, before query-string encoding",
    ),
):
    """
    [10/07/2024]
    Note: To get all users (+pagination), use `/user/list` endpoint.


    Use this to get user information. (user row + all user key info)

    Example request
    ```
    curl -X GET 'http://localhost:4000/user/info?user_id=alice%40example.com' \
    --header "Authorization: Bearer $LITELLM_MASTER_KEY"
    ```
    """
    from litellm.proxy.proxy_server import model_max_budget_limiter, prisma_client

    try:
        candidates: Final = _resolve_user_info_v1_candidates(
            request=request,
            user_id=user_id,
            user_api_key_dict=user_api_key_dict,
        )
        primary_user_id: Final = candidates[0]
        fallback_user_id: Final = candidates[1]

        from litellm.proxy.admin_mcp import get_admin_mcp_permissions

        mcp_permissions: Final = (
            await get_admin_mcp_permissions(user_api_key_dict, request, mcp_tool, mcp_path)
            if admin_mcp is True
            else None
        )

        if prisma_client is None:
            raise Exception(
                "Database not connected. Connect a database to your proxy - https://docs.litellm.ai/docs/simple_proxy#managing-auth---virtual-keys"
            )
        if primary_user_id is None and user_api_key_has_admin_view(user_api_key_dict):
            if mcp_permissions is not None:
                return UserInfoResponse(
                    user_id=user_api_key_dict.user_id,
                    user_info=await _get_admin_user_row(prisma_client, user_api_key_dict.user_id),
                    keys=[],
                    teams=[],
                    admin_mcp_permissions=mcp_permissions,
                )
            return await _get_user_info_for_proxy_admin(user_api_key_dict=user_api_key_dict)

        effective_user_id: Final = user_api_key_dict.user_id if primary_user_id is None else primary_user_id
        ## GET USER ROW ##

        lookup_result: Final = await _lookup_user_info_v1_row(
            prisma_client=prisma_client,
            primary_user_id=effective_user_id,
            fallback_user_id=fallback_user_id,
            user_api_key_dict=user_api_key_dict,
        )
        resolved_user_id: Final = lookup_result[0]
        user_info: Final = lookup_result[1]

        if user_info is None:
            raise HTTPException(
                status_code=404,
                detail=f"User {resolved_user_id} not found",
            )

        team_list, teams_1 = await _get_user_info_teams(
            prisma_client=prisma_client,
            user_id=resolved_user_id,
            user_info=user_info,
            user_api_key_dict=user_api_key_dict,
        )

        ## GET ALL KEYS ##
        keys: Final = await _get_user_info_keys(prisma_client, resolved_user_id)

        response_data: Final = _build_user_info_response(
            user_id=resolved_user_id,
            user_info=user_info,
            keys=keys,
            team_list=team_list,
            teams_1=teams_1,
            model_max_budget_usage=await build_model_max_budget_usage(
                entity_type=Litellm_EntityType.USER,
                entity_id=resolved_user_id,
                model_max_budget=getattr(user_info, "model_max_budget", None),
                cache=model_max_budget_limiter.dual_cache,
            ),
            budget_limits_usage=await _user_budget_limits_usage(
                resolved_user_id, getattr(user_info, "budget_limits", None)
            ),
        )

        return (
            response_data.model_copy(update={"admin_mcp_permissions": mcp_permissions})
            if mcp_permissions is not None
            else response_data
        )
    except Exception as e:
        verbose_proxy_logger.exception("litellm.proxy.proxy_server.user_info(): Exception occured - %s", e)
        raise handle_exception_on_proxy(e)


async def _check_user_info_v2_access(
    user_api_key_dict: UserAPIKeyAuth,
    target_user_id: str,
) -> "prisma_models.LiteLLM_UserTable | None":
    """
    Check if the caller is allowed to access the target user's info.

    Returns the target user's DB row if access is allowed, None otherwise.
    Returning the row avoids a redundant DB fetch in the caller.

    Access rules:
    1. Proxy admins / proxy admin viewers can access any user
    2. User can access their own info
    3. Team admins can access info of users in their teams, listing only the teams the caller also belongs to
    4. Org admins can access info of users in their organizations

    Raises on unexpected DB errors so they surface as 500s, not silent 404s.
    """
    from litellm.proxy.proxy_server import prisma_client

    if prisma_client is None:
        return None

    # Helper: fetch the target user row (reused across branches). object_permission is included so
    # callers can read the user's MCP/vector-store entitlements without a second round trip.
    async def _fetch_target_user():
        return await _user_table(prisma_client).find_unique(
            where={"user_id": target_user_id}, include={"object_permission": True}
        )

    # Rule 1: Proxy admins — fetch and return the target row directly
    if user_api_key_has_admin_view(user_api_key_dict):
        return await _fetch_target_user()

    # Rule 2: Self-lookup
    if user_api_key_dict.user_id == target_user_id:
        return await _fetch_target_user()

    # Rule 3: Team admins can look up users in their teams
    if user_api_key_dict.user_id is not None:
        # Get caller's teams
        caller_user: Final = await _user_table(prisma_client).find_unique(where={"user_id": user_api_key_dict.user_id})
        if caller_user is not None and caller_user.teams:
            # Fetch the target user ONCE, before the loop
            target_user: Final = await _fetch_target_user()
            if target_user is None:
                return None

            # Get all teams the caller belongs to
            teams: Final = await _team_table(prisma_client).find_many(where={"team_id": {"in": caller_user.teams}})
            for team in teams:
                team_obj = LiteLLM_TeamTable.model_validate(team.model_dump())
                if is_team_admin(user_api_key_dict=user_api_key_dict, team_obj=team_obj):
                    # Check if target user is in this team
                    if team.team_id in (target_user.teams or []):
                        if await _target_in_caller_admin_org(
                            prisma_client=prisma_client,
                            caller_user_id=user_api_key_dict.user_id,
                            target_user_id=target_user_id,
                        ):
                            return target_user
                        return target_user.model_copy(
                            update={"teams": [team_id for team_id in target_user.teams if team_id in caller_user.teams]}
                        )

    if user_api_key_dict.user_id is not None and await _target_in_caller_admin_org(
        prisma_client=prisma_client,
        caller_user_id=user_api_key_dict.user_id,
        target_user_id=target_user_id,
    ):
        return await _fetch_target_user()

    return None


async def _target_in_caller_admin_org(
    prisma_client: "PrismaClient",
    caller_user_id: str,
    target_user_id: str,
) -> bool:
    admin_memberships: Final = await _organization_membership_table(prisma_client).find_many(
        where={"user_id": caller_user_id, "user_role": LitellmUserRoles.ORG_ADMIN.value}
    )
    if not admin_memberships:
        return False
    admin_org_ids: Final = {membership.organization_id for membership in admin_memberships}
    target_memberships: Final = await _organization_membership_table(prisma_client).find_many(
        where={"user_id": target_user_id}
    )
    return any(membership.organization_id in admin_org_ids for membership in target_memberships)


@router.get(
    "/v2/user/info",
    tags=["Internal User management"],
    dependencies=[Depends(user_api_key_auth)],
    response_model=UserInfoV2Response,
)
@management_endpoint_wrapper
async def user_info_v2(
    request: Request,
    user_id: str | None = fastapi.Query(default=None, description="User ID in the request parameters"),
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
):
    """
    Lightweight endpoint to get user info. Returns only the user object — no keys, no teams objects.

    This is the v2 replacement for /user/info, designed to avoid the "god endpoint" problem
    where the old endpoint loaded all keys and teams into memory.

    Note on `spend`: this is the user's running budget counter, which the budget reset job
    resets whenever `budget_reset_at` elapses (see `budget_duration`): to zero by default,
    or to the overage above `max_budget` when `budget_rollover` is enabled. It is NOT
    lifetime or per-period historical spend. For historical spend over a date range, use
    `/user/daily/activity` or `/user/daily/activity/aggregated`, which read daily spend
    records that only ever accumulate and are never reset. The two values are expected to
    diverge once a budget reset has occurred within the queried period.

    Access control:
    - Proxy admins can query any user
    - Team admins can query users within their teams
    - Internal users can only query themselves (omit user_id or pass own)
    - Returns 404 for non-existent users or unauthorized access

    Example request:
    ```
    curl -X GET 'http://localhost:4000/v2/user/info?user_id=user123' \\
    --header "Authorization: Bearer $LITELLM_MASTER_KEY"
    ```
    """
    from litellm.proxy.proxy_server import model_max_budget_limiter, prisma_client

    try:
        if prisma_client is None:
            raise HTTPException(
                status_code=500,
                detail=CommonProxyErrors.db_not_connected_error.value,
            )

        candidates: Final = _resolve_user_info_user_id_candidates(request=request, user_id=user_id)
        primary_user_id: Final = candidates[0]
        fallback_user_id: Final = candidates[1]
        target_user_id: Final = user_api_key_dict.user_id if primary_user_id is None else primary_user_id

        if target_user_id is None:
            raise HTTPException(
                status_code=400,
                detail="user_id is required. Either pass it as a query parameter or authenticate with a user-bound key.",
            )

        lookup_result: Final = await _lookup_user_info_v2_row(
            primary_user_id=target_user_id,
            fallback_user_id=fallback_user_id,
            user_api_key_dict=user_api_key_dict,
        )
        resolved_user_id: Final = lookup_result[0]
        user_row: Final = lookup_result[1]

        if user_row is None:
            raise HTTPException(
                status_code=404,
                detail=f"User not found: {resolved_user_id}",
            )

        user_dump: Final = user_row.model_dump()
        user_data: Final = require_get(user_dump)
        row_user_id: Final = user_data.get("user_id", resolved_user_id)
        row_user_key: Final = None if row_user_id is None else f"{row_user_id}"
        rollover_user: Final = (
            LiteLLM_UserTable.model_validate(user_dump) if user_data.get("rollover_max_budget") is not None else None
        )
        rollover_credit: Final = rollover_user.active_rollover_credit() if rollover_user is not None else None

        return UserInfoV2Response.model_validate(
            {
                "user_id": row_user_id,
                "user_email": user_data.get("user_email"),
                "user_alias": user_data.get("user_alias"),
                "user_role": user_data.get("user_role"),
                "spend": user_data.get("spend", 0.0),
                "max_budget": user_data.get("max_budget"),
                "rollover_max_budget": rollover_user.rollover_max_budget if rollover_user is not None else None,
                "rollover_credit": rollover_credit,
                "effective_max_budget": rollover_user.effective_max_budget()
                if rollover_user is not None and rollover_credit is not None
                else None,
                "tpm_limit": user_data.get("tpm_limit"),
                "rpm_limit": user_data.get("rpm_limit"),
                "max_parallel_requests": user_data.get("max_parallel_requests"),
                "models": user_data.get("models") or [],
                "budget_duration": user_data.get("budget_duration"),
                "budget_limits": user_data.get("budget_limits"),
                "budget_reset_at": user_data.get("budget_reset_at"),
                "metadata": _redact_scim_enterprise_metadata(user_data.get("metadata")),
                "created_at": user_data.get("created_at"),
                "updated_at": user_data.get("updated_at"),
                "sso_user_id": user_data.get("sso_user_id"),
                "teams": user_data.get("teams") or [],
                "object_permission": user_data.get("object_permission"),
                "model_max_budget": user_data.get("model_max_budget"),
                "model_max_budget_usage": await build_model_max_budget_usage(
                    entity_type=Litellm_EntityType.USER,
                    entity_id=row_user_key,
                    model_max_budget=user_dump.get("model_max_budget"),
                    cache=model_max_budget_limiter.dual_cache,
                ),
                "budget_limits_usage": await _user_budget_limits_usage(row_user_key, user_dump.get("budget_limits")),
            }
        )
    except Exception as e:
        if isinstance(e, HTTPException) and e.status_code < 500:
            raise openai_shaped_proxy_exception(e, str(e.detail), e.status_code)
        verbose_proxy_logger.exception("litellm.proxy.proxy_server.user_info_v2(): Exception occured - %s", e)
        raise handle_exception_on_proxy(e)


async def _fetch_admin_teams_and_keys_rows(
    prisma_client: "PrismaClient", sql_query: str
) -> Sequence[_AdminTeamAndKeyRows]:
    return _ADMIN_TEAM_AND_KEY_ROWS_ADAPTER.validate_python(await query_raw_rows(prisma_client.db, sql_query))


async def _get_admin_user_row(
    prisma_client: "PrismaClient", admin_user_id: str | None
) -> dict[str, object] | None:  # mutable-ok: UserInfoResponse.user_info is typed as dict
    if admin_user_id is None:
        return None
    row: Final = await prisma_client.get_data(user_id=admin_user_id)
    if row is None:
        return None
    fields: Final = _ADMIN_USER_ROW_ADAPTER.validate_python(row.model_dump())
    budget_limits: Final = _ADMIN_BUDGET_LIMITS_ADAPTER.validate_python(fields.get("budget_limits"))
    usage: Final = await _user_budget_limits_usage(admin_user_id, budget_limits)
    return {
        **{name: value for name, value in fields.items() if name != "password"},
        **({"budget_limits_usage": usage} if usage is not None else {}),
    }


async def _get_user_info_for_proxy_admin(user_api_key_dict: UserAPIKeyAuth):
    """
    Admin UI Endpoint - Returns All Teams and Keys when Proxy Admin is querying

    - get all teams in LiteLLM_TeamTable
    - get all keys in LiteLLM_VerificationToken table

    Why separate helper for proxy admin ?
        - To get Faster UI load times, get all teams and virtual keys in 1 query
    """

    from litellm.proxy.proxy_server import prisma_client

    sql_query: Final = """
        SELECT 
            (SELECT json_agg(t.*) FROM "LiteLLM_TeamTable" t) as teams,
            (SELECT json_agg(k.*) FROM "LiteLLM_VerificationToken" k WHERE k.team_id != 'litellm-dashboard' OR k.team_id IS NULL) as keys
    """
    if prisma_client is None:
        raise Exception(
            "Database not connected. Connect a database to your proxy - https://docs.litellm.ai/docs/simple_proxy#managing-auth---virtual-keys"
        )

    results: Final = await _fetch_admin_teams_and_keys_rows(prisma_client, sql_query)

    verbose_proxy_logger.debug("results_keys: %s", results)

    _keys_in_db: Final[Sequence[object]] = results[0]["keys"] or []
    # cast all keys to LiteLLM_VerificationToken
    keys_in_db: Final = []
    for key in _keys_in_db:
        key_payload = _ADMIN_KEY_ROW_ADAPTER.validate_python(key)
        if key_payload.get("models") is None:
            key_payload["models"] = []
        keys_in_db.append(LiteLLM_VerificationToken.model_validate(key_payload))

    # cast all teams to LiteLLM_TeamTable
    _teams_rows: Final[Sequence[object]] = results[0]["teams"] or []
    _teams_in_db: Final = sorted(
        (LiteLLM_TeamTable.model_validate(team) for team in _teams_rows),
        key=lambda x: getattr(x, "team_alias", "") or "",
    )
    returned_keys: Final = _process_keys_for_user_info(keys=keys_in_db, all_teams=_teams_in_db)

    return UserInfoResponse(
        user_id=user_api_key_dict.user_id,
        user_info=await _get_admin_user_row(prisma_client, user_api_key_dict.user_id),
        keys=returned_keys,
        teams=[_sanitize_user_info_team(team) for team in _teams_in_db],
    )


def _process_keys_for_user_info(
    keys: Sequence[_KeyRow] | None,
    all_teams: Sequence[_TeamRow] | None,
):
    from litellm.constants import UI_SESSION_TOKEN_TEAM_ID
    from litellm.proxy.proxy_server import general_settings, litellm_master_key_hash

    returned_keys: Final = []
    if keys is None:
        pass
    else:
        for key in keys:
            if (
                key.token == litellm_master_key_hash
                and general_settings.get("disable_master_key_return", False)
                is True  ## [IMPORTANT] used by hosted proxy-ui to prevent sharing master key on ui
            ):
                continue

            try:
                _key: dict = key.model_dump()
            except Exception:
                # if using pydantic v1
                _key = key.dict()

            # Filter out UI session tokens (team_id="litellm-dashboard")
            if _key.get("team_id") == UI_SESSION_TOKEN_TEAM_ID:
                continue

            if "team_id" in _key and _key["team_id"] is not None and _key["team_id"] != "litellm-dashboard":
                team_info = get_team_from_list(team_list=all_teams, team_id=_key["team_id"])
                if team_info is not None:
                    team_alias = getattr(team_info, "team_alias", None)
                    _key["team_alias"] = team_alias
                else:
                    _key["team_alias"] = None
            else:
                _key["team_alias"] = "None"
            returned_keys.append(_key)
    return returned_keys


def _windows_by_user(
    users: Sequence["prisma_models.LiteLLM_UserTable"], requested: Sequence[BudgetLimitEntry] | None
) -> MappingProxyType[str, str]:
    return MappingProxyType(
        {
            user.user_id: budget_windows_json(
                requested,
                stored=None
                if user.budget_limits is None
                else BUDGET_WINDOWS_ADAPTER.validate_python(user.budget_limits),
            )
            for user in users
        }
    )


def _tool_blocks_by_user(users: Sequence["prisma_models.LiteLLM_UserTable"]) -> MappingProxyType[str, tuple[str, ...]]:
    blocks: Final = ((user.user_id, blocked_ai_tools(user.metadata)) for user in users)
    return MappingProxyType({user_id: block for user_id, block in blocks if block})


def _validate_new_user_rollover(data_json: object, cap: float | None) -> None:
    if cap is not None:
        validate_rollover_budget_patch({**(as_str_mapping(data_json) or {}), "rollover_max_budget": cap})


def _update_internal_user_params(
    data_json: dict[str, object], data: UpdateUserRequest | UpdateUserRequestNoUserIDorEmail
) -> dict[str, object]:
    non_default_values: Final = {}
    fields_set: Final = data.fields_set() if hasattr(data, "fields_set") else set()

    for k, v in data_json.items():
        if k in (
            "max_budget",
            "budget_duration",
            "tpm_limit",
            "rpm_limit",
            "max_parallel_requests",
            "budget_limits",
            "rollover_max_budget",
        ):
            if k in fields_set:
                non_default_values[k] = v
        elif k == "model_max_budget":
            if k in fields_set:
                try:
                    _USER_MODEL_BUDGET_ADAPTER.validate_python({} if v is None else v)
                except ValidationError as exc:
                    raise HTTPException(status_code=400, detail=str(exc)) from exc
                require_model_max_budget_license(v)
                non_default_values[k] = {} if v is None else v
        elif (
            v is not None
            and v
            not in (
                [],
                {},
            )
            and k not in LiteLLM_ManagementEndpoint_MetadataFields
        ):  # models default to [], spend defaults to 0, we should not reset these values
            non_default_values[k] = v

    if "budget_limits" in non_default_values:
        non_default_values["budget_limits"] = budget_windows_json(data.budget_limits, stored=None)

    if "rollover_max_budget" in data.model_fields_set and data.rollover_max_budget is None:
        non_default_values["rollover_credit"] = None

    if "budget_duration" in non_default_values:
        validate_budget_duration(non_default_values["budget_duration"])
        non_default_values["budget_reset_at"] = (
            get_budget_reset_time(budget_duration=non_default_values["budget_duration"])
            if non_default_values["budget_duration"] is not None
            else None
        )

    return non_default_values


def _internal_user_role_defaults(
    data: UpdateUserRequest | UpdateUserRequestNoUserIDorEmail,
    requested: Mapping[str, object],
    stored_role: object,
) -> Mapping[str, object]:
    if data.user_role != LitellmUserRoles.INTERNAL_USER or stored_role == LitellmUserRoles.INTERNAL_USER.value:
        return MappingProxyType({})
    budget_duration: Final = litellm.internal_user_budget_duration
    return MappingProxyType(
        {
            **(
                {"max_budget": litellm.max_internal_user_budget}
                if "max_budget" not in requested and litellm.max_internal_user_budget is not None
                else {}
            ),
            **(
                {
                    "budget_duration": budget_duration,
                    "budget_reset_at": get_budget_reset_time(budget_duration=budget_duration),
                }
                if "budget_duration" not in requested and budget_duration is not None
                else {}
            ),
        }
    )


async def _schedule_user_update_audit_log(
    response: Mapping[str, object],
    existing_user_row: BaseModel | None,
    litellm_changed_by: str | None,
    user_api_key_dict: UserAPIKeyAuth,
    litellm_proxy_admin_name: str | None,
) -> None:
    from litellm.proxy.proxy_server import prisma_client

    if prisma_client is None:
        return
    try:
        updated_user_row: Final = await _user_table(prisma_client).find_first(where={"user_id": response["user_id"]})
        if updated_user_row:
            user_row_typed: Final = LiteLLM_UserTable.model_validate(updated_user_row.model_dump(exclude_none=True))
            asyncio.create_task(
                UserManagementEventHooks.create_internal_user_audit_log(
                    user_id=user_row_typed.user_id,
                    action="updated",
                    litellm_changed_by=litellm_changed_by or user_api_key_dict.user_id,
                    user_api_key_dict=user_api_key_dict,
                    litellm_proxy_admin_name=litellm_proxy_admin_name,
                    before_value=(existing_user_row.model_dump_json(exclude_none=True) if existing_user_row else None),
                    after_value=user_row_typed.model_dump_json(exclude_none=True),
                )
            )
    except Exception as audit_error:
        verbose_proxy_logger.warning("Failed to create audit log for user %s: %s", response.get("user_id"), audit_error)


def _check_user_update_authz(
    user_request: UpdateUserRequest,
    user_api_key_dict: UserAPIKeyAuth,
    existing_user_row: BaseModel | None,
) -> None:
    """Authorization checks for /user/update — raises HTTPException on failure."""
    if user_request.user_role is not None and user_api_key_dict.user_role != LitellmUserRoles.PROXY_ADMIN.value:
        raise HTTPException(status_code=403, detail="Only proxy admins can modify user roles.")

    if existing_user_row is not None:
        typed_row: Final = LiteLLM_UserTable.model_validate(existing_user_row.model_dump(exclude_none=True))
        if not can_user_call_user_update(user_api_key_dict=user_api_key_dict, user_info=typed_row):
            raise HTTPException(
                status_code=403,
                detail={
                    "error": "User does not have permission to update this user. Only PROXY_ADMIN can update other users."
                },
            )
    elif user_api_key_dict.user_role != LitellmUserRoles.PROXY_ADMIN.value:
        # Silent-create guard: only PROXY_ADMIN may create via /user/update.
        raise HTTPException(
            status_code=404,
            detail={
                "error": "User not found. Only PROXY_ADMIN can create users via /user/update; use /user/new instead."
            },
        )


async def _invalidate_user_spend_counter_if_changed(
    non_default_values: Mapping[str, object],
) -> None:
    """Invalidate the cross-pod spend counter after a direct ``spend`` change.

    A direct ``spend`` change must also invalidate the cross-pod spend counter
    enforcement reads; the DB write alone leaves a warm counter at the stale
    value. ``non_default_values["user_id"]`` is populated in every branch of the
    caller (incl. the email-new-user insert path, whose response is a bare model
    and not safely subscriptable).
    """
    if non_default_values.get("spend") is not None:
        from litellm.proxy.proxy_server import invalidate_spend_counter
        from litellm.proxy.spend_tracking.committed_spend import committed_spend_key

        counter_key: Final = user_counter(str(non_default_values["user_id"]))
        await invalidate_spend_counter(counter_key=counter_key)
        await invalidate_spend_counter(counter_key=committed_spend_key(counter_key))


def _clears_object_permission(user_request: UpdateUserRequest) -> bool:
    """Whether the caller explicitly asked to remove this user's object_permission.

    Distinguishes "sent nothing" from "sent an empty grant set". Only the latter clears; an omitted
    field must leave an existing entitlement alone.
    """
    if "object_permission" not in (user_request.fields_set() if hasattr(user_request, "fields_set") else set()):
        return False
    sent: Final = user_request.object_permission
    return sent is None or not sent.model_dump(exclude_unset=True, exclude_none=True)


@with_service_target(AUTH_OBJECTS_TARGET)
async def _invalidate_cached_user_entitlement(user_id: str | None, object_permission_ids: tuple[str, ...]) -> None:
    """Drop the cache entries an entitlement change makes stale.

    All three kinds are needed: a permission row is cached under its own id (so re-reading the same
    link still yields the OLD grants), the ``user_id -> object_permission_id`` link is cached
    separately (so a user who previously had NO entitlement keeps its "none" sentinel), and the user
    row itself is cached whole. Leaving any behind means an admin revoking a tool keeps serving it
    until the management-object TTL expires.

    Both the outgoing and incoming permission ids are passed, because a clear leaves no incoming id
    at all and an upsert may mint a new row; invalidating only one of the two leaves the other's
    grants live.

    Each deletion is isolated: one that fails must not skip the others, or a single unreachable key
    would silently leave the rest of a revocation in place. Best-effort overall, exactly as the caches
    are everywhere else, since one we cannot clear still expires on its own.
    """
    from litellm.proxy.proxy_server import user_api_key_cache

    keys: Final = (
        *(AuthObject.object_permission(permission_id).key for permission_id in dict.fromkeys(object_permission_ids)),
        *((AuthObject.user_object_permission(user_id).key, user_id) if user_id is not None else ()),
    )
    await evict_and_broadcast(cache_keys=keys, user_api_key_cache=user_api_key_cache)


async def _batch_user_update_keeping_stored_block(
    prisma_client: "PrismaClient", user_id: str, data: Mapping[str, object]
) -> Mapping[str, object]:
    fields: Final = prisma_client.jsonify_object(data)
    async with prisma_client.db.batch_() as batch:
        batch.litellm_usertable.upsert(
            where={"user_id": user_id}, data={"create": fields, "update": fields_besides_metadata(fields)}
        )
        batch.execute_raw(
            _WRITE_USER_METADATA_KEEPING_TOOL_BLOCK_SQL,
            *metadata_keeping_stored_tool_block_args(data["metadata"]),
            user_id,
        )
    return {
        "user_id": user_id,
        "data": await UserRepository(prisma_client, use_writer=True).table.find_unique(where={"user_id": user_id}),
    }


async def write_user_keeping_stored_tool_block(
    prisma_client: "PrismaClient", user_id: str, data: Mapping[str, object]
) -> None:
    other_fields: Final = fields_besides_metadata(data)
    async with prisma_client.db.batch_() as batch:
        if other_fields:
            batch.litellm_usertable.update(where={"user_id": user_id}, data=other_fields)
        batch.execute_raw(
            _WRITE_USER_METADATA_KEEPING_TOOL_BLOCK_SQL,
            *metadata_keeping_stored_tool_block_args(data["metadata"]),
            user_id,
        )


async def _batch_uncapped_user_update_keeping_stored_block(
    prisma_client: "PrismaClient", user_id: str, data: Mapping[str, object], read_uncapped: bool
) -> "prisma_models.LiteLLM_UserTable | None":
    async with prisma_client.db.batch_() as batch:
        batch.litellm_usertable.update_many(
            where={"user_id": user_id, "rollover_max_budget": None},
            data=fields_besides_metadata(prisma_client.jsonify_object(data)),
        )
        batch.execute_raw(
            _WRITE_UNCAPPED_USER_METADATA_KEEPING_TOOL_BLOCK_SQL,
            *metadata_keeping_stored_tool_block_args(data["metadata"]),
            user_id,
        )
    row: Final = await UserRepository(prisma_client, use_writer=True).table.find_unique(where={"user_id": user_id})
    return row if read_uncapped and row is not None and row.rollover_max_budget is None else None


async def _write_user_update(
    prisma_client: "PrismaClient",
    user_id: str,
    data: Mapping[str, object],
    original: LiteLLM_UserTable | None,
    block_write: BlockedAiToolsWrite | None = None,
) -> Mapping[str, object] | None:
    changes_rollover: Final = bool(data.keys() & ROLLOVER_BUDGET_FIELDS)
    keeps_stored_block: Final = block_write is not None and block_write.keeps_stored_block and "metadata" in data
    if "budget_limits" not in data and not changes_rollover:
        if keeps_stored_block:
            return await _batch_user_update_keeping_stored_block(prisma_client, user_id, data)
        return cast(  # cast-ok: the user branch returns a user_id/data dictionary
            "Mapping[str, object] | None",
            await prisma_client.update_data(user_id=user_id, data=data, table_name="user"),
        )
    read_uncapped: Final = original is None or original.rollover_max_budget is None
    if data.keys() & ROLLOVER_BUDGET_FIELDS == {"max_budget"} and "budget_limits" not in data:
        uncapped: Final = (
            await _batch_uncapped_user_update_keeping_stored_block(prisma_client, user_id, data, read_uncapped)
            if keeps_stored_block
            else await _user_table(prisma_client).update(
                where={"user_id": user_id, "rollover_max_budget": None}, data=prisma_client.jsonify_object(data)
            )
        )
        if uncapped is not None:
            return {"user_id": user_id, "data": uncapped}
    async with prisma_client.tx() as transaction:
        lock_tx: Final = cast("BudgetLimitsTransaction", transaction)  # cast-ok: Prisma implements raw queries
        if changes_rollover:
            rows: Final = await lock_tx.query_raw(_LOCK_USER_ROLLOVER_SQL, user_id)
            validate_rollover_budget_patch(data, rows[0] if rows else {})
        rebased: Final = await rebase_budget_limits_update(
            lock_tx,
            "LiteLLM_UserTable",
            user_id,
            original.budget_limits if original is not None else None,
            prisma_client.jsonify_object(data),
        )
        if keeps_stored_block:
            _ = await lock_tx.execute_raw(
                _WRITE_USER_METADATA_KEEPING_TOOL_BLOCK_SQL,
                *metadata_keeping_stored_tool_block_args(data["metadata"]),
                user_id,
            )
        row: Final = await user_tx_db(transaction).upsert(
            where={"user_id": user_id},
            data={"create": rebased, "update": fields_besides_metadata(rebased) if keeps_stored_block else rebased},
        )
    return {"user_id": user_id, "data": row}


async def _update_single_user_helper(
    user_request: UpdateUserRequest,
    user_api_key_dict: UserAPIKeyAuth,
    litellm_changed_by: str | None = None,
    password_prevalidated: bool = False,
    hibp_client: AsyncHTTPHandler | None = None,
) -> Mapping[str, object]:
    """
    Helper function to update a single user.
    Used by both user_update and bulk_user_update endpoints.

    Returns the updated user data or raises an exception on failure.
    """
    from litellm.proxy.proxy_server import general_settings, litellm_proxy_admin_name, prisma_client, user_api_key_cache

    if prisma_client is None:
        raise Exception("Not connected to DB!")

    if not user_request.user_id and not user_request.user_email:
        raise ValueError("Either user_id or user_email must be provided")

    check_permissions_caller_permission(
        data=user_request,
        user_api_key_dict=user_api_key_dict,
    )
    data_json: Final[dict[str, object]] = user_request.model_dump(exclude_unset=True, exclude={"blocked_ai_tools"})
    requested_values: Final = _update_internal_user_params(data_json=data_json, data=user_request)
    await _hash_password_in_dict(
        requested_values,
        general_settings,
        password_prevalidated=password_prevalidated,
        hibp_client=hibp_client,
    )

    existing_user_row: BaseModel | None = None
    if user_request.user_id:
        existing_user_row = await _user_table(prisma_client).find_first(where={"user_id": user_request.user_id})
    elif user_request.user_email:
        existing_user_row = await _user_table(prisma_client).find_first(where={"user_email": user_request.user_email})
    refuse_blocked_ai_tools_failure(
        invalid_blocked_ai_tools(
            user_request.blocked_ai_tools,
            attribute_or_none(user_request, "metadata"),
            attribute_or_none(existing_user_row, "metadata"),
        )
    )

    non_default_values = {
        **requested_values,
        **_internal_user_role_defaults(
            user_request, requested_values, attribute_or_none(existing_user_row, "user_role")
        ),
    }

    _check_user_update_authz(user_request, user_api_key_dict, existing_user_row)

    if existing_user_row is not None:
        existing_user_row = LiteLLM_UserTable.model_validate(existing_user_row.model_dump(exclude_none=True))
        if (
            "budget_reset_at" in non_default_values
            and isinstance(non_default_values["budget_duration"], str)
            and keeps_budget_reset(
                non_default_values["budget_duration"],
                existing_user_row.budget_duration,
                existing_user_row.budget_reset_at,
            )
        ):
            del non_default_values["budget_reset_at"]
        if "budget_limits" in non_default_values:
            non_default_values["budget_limits"] = budget_windows_json(
                user_request.budget_limits, stored=existing_user_row.budget_limits
            )

    # Prevent budget self-escalation (GHSA-wvg4-6222-3q4r): non-admin callers
    # must not be able to raise their own budget/spend fields.
    # can_user_call_user_update() already restricts non-admins to self-updates,
    # so this guard only fires for self-escalation attempts.
    _target_user_id: Final = user_request.user_id or (
        getattr(existing_user_row, "user_id", None) if existing_user_row is not None else None
    )
    _is_self_update: Final = _target_user_id is not None and user_api_key_dict.user_id == _target_user_id
    if _is_self_update and user_api_key_dict.user_role != LitellmUserRoles.PROXY_ADMIN.value:
        # object_permission is a CEILING on what this human may reach, so a self-write is an
        # escalation path: sending an empty grant list means "no restriction" and would lift a
        # restriction an admin placed on them. Checked against the fields the caller actually SENT,
        # because `_update_internal_user_params` drops empty values, and `object_permission: {}` is
        # precisely the clear-my-own-ceiling case this must refuse.
        _sent_fields: Final = user_request.fields_set() if hasattr(user_request, "fields_set") else set()
        _protected_fields: Final = (
            "max_budget",
            "rollover_max_budget",
            "budget_limits",
            "model_max_budget",
            "soft_budget",
            "spend",
            "object_permission",
            *(
                ("budget_duration",)
                if isinstance(existing_user_row, LiteLLM_UserTable)
                and existing_user_row.rollover_max_budget is not None
                else ()
            ),
        )
        for _field in _protected_fields:
            if _field in non_default_values or _field in _sent_fields:
                raise HTTPException(
                    status_code=403,
                    detail={
                        "error": f"Non-admin users cannot modify '{_field}' on their own record. Contact your proxy admin."
                    },
                )

    existing_metadata: Final = (
        cast(dict, getattr(existing_user_row, "metadata", {}) or {}) if existing_user_row is not None else {}
    )

    if "metadata" in non_default_values:
        enforce_user_semantic_cache_admin(
            user_api_key_dict,
            attribute_or_none(user_request, "metadata"),
            attribute_or_none(existing_user_row, "metadata"),
        )

    non_default_values = prepare_metadata_fields(
        data=user_request,
        non_default_values=non_default_values,
        existing_metadata=existing_metadata or {},
    )
    block_write: Final = BlockedAiToolsWrite(
        user_api_key_dict,
        "user",
        user_request.blocked_ai_tools,
        metadata_sends_blocked_ai_tools(attribute_or_none(user_request, "metadata")),
    )
    non_default_values["metadata"] = block_write.metadata_over(
        _ADMIN_USER_ROW_ADAPTER.validate_python(non_default_values).get("metadata"),
        attribute_or_none(existing_user_row, "metadata"),
    )

    # Reject NaN/±inf spend before it can reach the DB / spend counter.
    validate_finite_spend(non_default_values.get("spend"))

    # Upsert the grants into their own row and link it, mirroring /key/update and /team/update.
    # This also removes object_permission from the payload, which is not a column on the user table.
    if "object_permission" in non_default_values:
        object_permission_id: Final = await handle_update_object_permission_common(
            data_json=non_default_values,
            existing_object_permission_id=getattr(existing_user_row, "object_permission_id", None),
            prisma_client=prisma_client,
            can_grant_apps=user_api_key_dict.user_role == LitellmUserRoles.PROXY_ADMIN,
        )
        if object_permission_id is not None:
            non_default_values["object_permission_id"] = object_permission_id
    elif _clears_object_permission(user_request):
        await reject_clearing_app_grants(
            existing_object_permission_id=getattr(existing_user_row, "object_permission_id", None),
            can_grant_apps=user_api_key_dict.user_role == LitellmUserRoles.PROXY_ADMIN,
            prisma_client=prisma_client,
        )
        # An explicit `{}` or null means "no object permission", which the merge-based upsert cannot
        # express: merging an empty grant set over the existing row leaves every grant in place. So
        # the link is dropped instead, which is what makes the documented clear actually clear.
        non_default_values["object_permission_id"] = None

    # Perform the update
    response: Mapping[str, object] | None = None

    if user_request.user_id and len(user_request.user_id) > 0:
        non_default_values["user_id"] = user_request.user_id
        response = await _write_user_update(
            prisma_client,
            user_request.user_id,
            _ADMIN_USER_ROW_ADAPTER.validate_python(non_default_values),
            existing_user_row,
            block_write,
        )
    elif user_request.user_email:
        # Handle email-based updates
        existing_user_rows: Final = await prisma_client.get_data(
            key_val={"user_email": user_request.user_email},
            table_name="user",
            query_type="find_all",
        )

        if existing_user_rows and isinstance(existing_user_rows, list) and len(existing_user_rows) > 0:
            for existing_user in existing_user_rows:
                non_default_values["user_id"] = existing_user.user_id
                response = await _write_user_update(
                    prisma_client,
                    TypeAdapter(str).validate_python(existing_user.user_id),
                    _ADMIN_USER_ROW_ADAPTER.validate_python(non_default_values),
                    existing_user_row,
                    block_write,
                )
                break  # Update first matching user
        else:
            # Create new user if not found
            _validate_new_user_rollover(non_default_values, user_request.rollover_max_budget)
            non_default_values["user_id"] = str(uuid.uuid4())
            non_default_values["user_email"] = user_request.user_email
            inserted_user_row: Final = await prisma_client.insert_data(data=non_default_values, table_name="user")
            response = inserted_user_row  # pyright: ignore[reportAssignmentType]  # insert_data returns a prisma row

    if response is not None:
        if "password" in non_default_values:
            # An admin set this user's password, which implies the old one may be
            # compromised; kill every existing UI session for the target. Revoke-all
            # (no keep) — the caller is the admin, not the target, so the caller's
            # own session is not among these.
            from litellm.proxy.management_endpoints.session_endpoints import (
                revoke_ui_session_keys,
            )

            target_user_id: Final = non_default_values.get("user_id")
            if isinstance(target_user_id, str):
                await revoke_ui_session_keys(
                    user_id=target_user_id,
                    user_api_key_dict=user_api_key_dict,
                    litellm_changed_by=litellm_changed_by,
                )

        await _schedule_user_update_audit_log(
            response=response,
            existing_user_row=existing_user_row,
            litellm_changed_by=litellm_changed_by,
            user_api_key_dict=user_api_key_dict,
            litellm_proxy_admin_name=litellm_proxy_admin_name,
        )

        await _invalidate_user_spend_counter_if_changed(non_default_values)

        if "budget_limits" in non_default_values:
            await evict_budget_windows_absent_marker(
                entity_type=Litellm_EntityType.USER,
                entity_id=TypeAdapter(str).validate_python(non_default_values["user_id"]),
            )

        await evict_and_broadcast(
            cache_keys=(non_default_values["user_id"],),
            user_api_key_cache=user_api_key_cache,
        )

        if "object_permission_id" in non_default_values:
            await _invalidate_cached_user_entitlement(
                user_id=non_default_values.get("user_id"),
                object_permission_ids=tuple(
                    permission_id
                    for permission_id in (
                        getattr(existing_user_row, "object_permission_id", None),
                        non_default_values.get("object_permission_id"),
                    )
                    if isinstance(permission_id, str)
                ),
            )

    if response is None:
        raise HTTPException(
            status_code=400,
            detail={"error": "Failed to update user"},
        )
    _strip_password_from_response(response)
    return _user_update_response(dict(response))


def can_user_call_user_update(
    user_api_key_dict: UserAPIKeyAuth,
    user_info: LiteLLM_UserTable,
) -> bool:
    """
    Helper to check if the user has access to the key's info
    """
    if (
        user_api_key_dict.user_role == LitellmUserRoles.PROXY_ADMIN.value
        or user_api_key_dict.user_id == user_info.user_id
    ):
        return True
    return False


@router.post(
    "/user/update",
    tags=["Internal User management"],
    dependencies=[Depends(user_api_key_auth)],
)
@management_endpoint_wrapper
async def user_update(
    data: UpdateUserRequest,
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
):
    """
    Example curl 

    ```
    curl --location 'http://0.0.0.0:4000/user/update' \
    --header "Authorization: Bearer $LITELLM_MASTER_KEY" \
    --header 'Content-Type: application/json' \
    --data '{
        "user_id": "test-litellm-user-4",
        "user_role": "proxy_admin_viewer"
    }'
    ```
    
    Parameters:
        - user_id: Optional[str] - Specify a user id. If not set, a unique id will be generated.
        - user_email: Optional[str] - Specify a user email.
        - password: Optional[str] - Set the user's password (admin only). Must satisfy the configured password policy. The user is required to change it at their next login. Users change their own password with POST /user/password/change.
        - user_alias: Optional[str] - A descriptive name for you to know who this user id refers to.
        - teams: Optional[list] - specify a list of team id's a user belongs to.
        - send_invite_email: Optional[bool] - Specify if an invite email should be sent.
        - user_role: Optional[str] - Specify a user role - "proxy_admin", "proxy_admin_viewer", "internal_user", "internal_user_viewer", "team", "customer". Info about each role here: `https://github.com/BerriAI/litellm/litellm/proxy/_types.py#L20`
        - max_budget: Optional[float] - Specify max budget for a given user.
        - rollover_max_budget: Optional[float] - Cap in USD for the base budget plus carried allowance. Requires a reset period and must exceed the base budget. Set to null to disable rollover.
        - budget_duration: Optional[str] - Budget is reset at the end of specified duration. If not set, budget is never reset. You can set duration as seconds ("30s"), minutes ("30m"), hours ("30h"), days ("30d"), months ("1mo").
        - models: Optional[list] - Model_name's a user is allowed to call. (if empty, key is allowed to call all models)
        - tpm_limit: Optional[int] - Specify tpm limit for a given user (Tokens per minute)
        - rpm_limit: Optional[int] - Specify rpm limit for a given user (Requests per minute)
        - auto_create_key: bool - Default=True. Flag used for returning a key as part of the /user/new response
        - aliases: Optional[dict] - Model aliases for the user - [Docs](https://litellm.vercel.app/docs/proxy/virtual_keys#model-aliases)
        - config: Optional[dict] - [DEPRECATED PARAM] User-specific config.
        - allowed_cache_controls: Optional[list] - List of allowed cache control values. Example - ["no-cache", "no-store"]. See all values - https://docs.litellm.ai/docs/proxy/caching#turn-on--off-caching-per-request-
        - blocked: Optional[bool] - [Not Implemented Yet] Whether the user is blocked.
        - guardrails: Optional[List[str]] - [Not Implemented Yet] List of active guardrails for the user
        - policies: Optional[List[str]] - List of policy names to apply to the user. Policies define guardrails, conditions, and inheritance rules.
        - permissions: Optional[dict] - [Not Implemented Yet] User-specific permissions, eg. turning off pii masking.
        - metadata: Optional[dict] - Metadata for user, store information for user. Example metadata = {"team": "core-infra", "app": "app2", "email": "bob@example.com" }
        - max_parallel_requests: Optional[int] - Rate limit a user based on the number of parallel requests. Raises 429 error, if user's parallel requests > x.
        - model_max_budget: Optional[dict] - Model-specific max budget for user, keyed by model name, `*` pattern, or model access group. [Docs](https://docs.litellm.ai/docs/proxy/users#add-model-specific-budgets-to-keys)
        - budget_fallbacks: Optional[Dict[str, List[str]]] - Per-model fallback chain tried in order when that model's own `model_max_budget` is exceeded, e.g. {"gpt-4o": ["gpt-4o-mini"]}.
        - model_rpm_limit: Optional[float] - Model-specific rpm limit for user. [Docs](https://docs.litellm.ai/docs/proxy/users#add-model-specific-limits-to-keys)
        - mcp_rpm_limit: Optional[dict] - Per-MCP-server rpm limit, keyed by MCP server name {"github": 100, "slack": 200}. Enforced for keys and teams only; values set on a user are stored but not enforced per user.
        - tag_rpm_limit: Optional[dict] - Per-request-tag rpm limit, keyed by request tag {"cell-1": 1000, "cell-2": 500}. Enforced for keys only; values set on a user are stored but not enforced per user.
        - model_tpm_limit: Optional[float] - Model-specific tpm limit for user. [Docs](https://docs.litellm.ai/docs/proxy/users#add-model-specific-limits-to-keys)
        - spend: Optional[float] - Amount spent by user. Default is 0. Will be updated by proxy whenever user is used. You can set duration as seconds ("30s"), minutes ("30m"), hours ("30h"), days ("30d"), months ("1mo").
        - agent_id: Optional[str] - The agent id associated with the user.
        - team_id: Optional[str] - [DEPRECATED PARAM] The team id of the user. Default is None.
        - duration: Optional[str] - [NOT IMPLEMENTED].
        - key_alias: Optional[str] - [NOT IMPLEMENTED].
        - object_permission: Optional[LiteLLM_ObjectPermissionBase] - internal user-specific object permission. Example - {"vector_stores": ["vector_store_1"], "mcp_servers": ["github"], "mcp_tool_permissions": {"github": ["list_issues"]}}. The MCP grants act as a ceiling on every key this user holds, or only add access when `mcp_user_permissions_mode` is `additive`. IF null or {} then no object permission.
        - prompts: Optional[List[str]] - List of allowed prompts for the user. If specified, the user will only be able to use these specific prompts.
        - blocked_ai_tools: Optional[List[str]] - AI tool ids this user's requests may not come from, read from the User-Agent, like ["copilot", "user-agent:curl"]. A blocked tool gets a 403. [] clears the block. Only proxy admins can change it.
        - budget_limits: Optional[list] - Budget windows the user carries at the same time. Each window has a budget_duration and a max_budget, and whichever window runs out first blocks the user. Example - [{"budget_duration": "1h", "max_budget": 1.0}, {"budget_duration": "1mo", "max_budget": 100.0}].

    """
    try:
        verbose_proxy_logger.debug("/user/update: Received data = %s", data)

        response: Final = await _update_single_user_helper(
            user_request=data,
            user_api_key_dict=user_api_key_dict,
        )
        return response
    except Exception as e:
        verbose_proxy_logger.exception("litellm.proxy.proxy_server.user_update(): Exception occured - %s", e)
        verbose_proxy_logger.debug(traceback.format_exc())
        if isinstance(e, ProxyException):
            raise
        raise proxy_exception_for(e, default_status_code=status.HTTP_400_BAD_REQUEST) from e


async def bulk_update_processed_users(
    users_to_update: list[UpdateUserRequest],
    user_api_key_dict: UserAPIKeyAuth,
    litellm_changed_by: str | None = None,
    hibp_client: AsyncHTTPHandler | None = None,
) -> BulkUpdateUserResponse:
    from litellm.proxy.proxy_server import general_settings

    results: Final[list[UserUpdateResult]] = []
    successful_updates = 0
    failed_updates = 0

    # Screen the batch's passwords upfront and concurrently: done per-user
    # inside the loop below, each HIBP lookup would be awaited serially and a
    # degraded-slow HIBP could stretch a full batch to minutes, timing out the
    # request after some updates already persisted.
    password_verdicts: Final = await validate_passwords_bulk(
        tuple(u.password for u in users_to_update if u.password is not None),
        general_settings,
        client=hibp_client,
    )

    # Process each user update independently
    try:
        for user_request in users_to_update:
            try:
                if (
                    user_request.password is not None
                    and (password_error := password_verdicts.get(user_request.password)) is not None
                ):
                    raise password_error
                response = await _update_single_user_helper(
                    user_request=user_request,
                    user_api_key_dict=user_api_key_dict,
                    litellm_changed_by=litellm_changed_by,
                    password_prevalidated=True,
                )
                # Record success
                results.append(
                    UserUpdateResult.model_validate(
                        {
                            "user_id": (response.get("user_id") if response else user_request.user_id),
                            "user_email": user_request.user_email,
                            "success": True,
                            "updated_user": response,
                        }
                    )
                )
                successful_updates += 1
            except Exception as e:
                verbose_proxy_logger.exception(
                    "Failed to update user %s: %s", user_request.user_id or user_request.user_email, e
                )
                # Record failure
                error_message = str(e)
                verbose_proxy_logger.error(
                    "Failed to update user %s: %s", user_request.user_id or user_request.user_email, error_message
                )

                results.append(
                    UserUpdateResult(
                        user_id=user_request.user_id,
                        user_email=user_request.user_email,
                        success=False,
                        error=error_message,
                    )
                )
                failed_updates += 1

        return BulkUpdateUserResponse(
            results=results,
            total_requested=len(users_to_update),
            successful_updates=successful_updates,
            failed_updates=failed_updates,
        )
    except Exception as e:
        verbose_proxy_logger.exception("Failed to update users: %s", e)
        raise HTTPException(status_code=500, detail={"error": str(e)})


_BULK_ALL_USERS_SCALAR_COLUMNS: Final[frozenset[str]] = frozenset(
    {
        "user_alias",
        "team_id",
        "user_role",
        "max_budget",
        "spend",
        "max_parallel_requests",
        "tpm_limit",
        "rpm_limit",
        "budget_duration",
        "budget_reset_at",
        "rollover_max_budget",
        "rollover_credit",
    }
)
_BULK_ALL_USERS_STRING_ARRAY_COLUMNS: Final[frozenset[str]] = frozenset(
    {"models", "allowed_cache_controls", "policies"}
)
_BULK_ALL_USERS_JSON_COLUMNS: Final[frozenset[str]] = frozenset({"model_max_budget", "metadata"})
_BULK_ALL_USERS_ALLOWED_COLUMNS: Final[frozenset[str]] = (
    _BULK_ALL_USERS_SCALAR_COLUMNS | _BULK_ALL_USERS_STRING_ARRAY_COLUMNS | _BULK_ALL_USERS_JSON_COLUMNS
)


def _is_string_list(value: object) -> bool:
    if not isinstance(value, list):
        return False
    items: Final = cast(Sequence[object], value)  # cast-ok: narrowed from object by isinstance(list)
    return all(isinstance(item, str) for item in items)


def _prepare_bulk_all_users_update_data(
    non_default_values: Mapping[str, object],
) -> Mapping[str, object]:
    unsupported_fields: Final = sorted(
        field for field in non_default_values if field not in _BULK_ALL_USERS_ALLOWED_COLUMNS
    )
    if unsupported_fields:
        unsupported_error: Final[HTTPExceptionErrorDetail] = {
            "error": (
                f"Fields {', '.join(unsupported_fields)} are not supported with all_users=True. "
                "Use per-user updates via the 'users' list instead."
            )
        }
        raise HTTPException(status_code=400, detail=unsupported_error)

    invalid_string_array_fields: Final = sorted(
        field
        for field in _BULK_ALL_USERS_STRING_ARRAY_COLUMNS
        if field in non_default_values and not _is_string_list(non_default_values[field])
    )
    if invalid_string_array_fields:
        invalid_list_error: Final[HTTPExceptionErrorDetail] = {
            "error": f"Field '{invalid_string_array_fields[0]}' must be a list of strings."
        }
        raise HTTPException(status_code=400, detail=invalid_list_error)

    return {
        field: (safe_dumps(value) if field in _BULK_ALL_USERS_JSON_COLUMNS and value is not None else value)
        for field, value in non_default_values.items()
    }


@router.post(
    "/user/bulk_update",
    tags=["Internal User management"],
    dependencies=[Depends(user_api_key_auth)],
    response_model=BulkUpdateUserResponse,
)
@management_endpoint_wrapper
async def bulk_user_update(
    data: BulkUpdateUserRequest,
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
    litellm_changed_by: str | None = Header(
        None,
        description="The litellm-changed-by header enables tracking of actions performed by authorized users on behalf of other users, providing an audit trail for accountability",
    ),
):
    """
    Bulk update multiple users at once.
    
    This endpoint allows updating multiple users in a single request. Each user update
    is processed independently - if some updates fail, others will still succeed.
    
    Parameters:
    - users: Optional[List[UpdateUserRequest]] - List of specific user update requests
    - all_users: Optional[bool] - Set to true to update all users in the system
    - user_updates: Optional[UpdateUserRequest] - Updates to apply when all_users=True
    
    Returns:
    - results: List of individual update results
    - total_requested: Total number of users requested for update
    - successful_updates: Number of successful updates
    - failed_updates: Number of failed updates
    
    Example request for specific users:
    ```bash
    curl --location 'http://0.0.0.0:4000/user/bulk_update' \
    --header "Authorization: Bearer $LITELLM_MASTER_KEY" \
    --header 'Content-Type: application/json' \
    --data '{
        "users": [
            {
                "user_id": "user1",
                "user_role": "internal_user",
                "max_budget": 100.0
            },
            {
                "user_email": "user2@example.com", 
                "user_role": "internal_user_viewer",
                "max_budget": 50.0
            }
        ]
    }'
    ```
    
    Example request for all users:
    ```bash
    curl --location 'http://0.0.0.0:4000/user/bulk_update' \
    --header "Authorization: Bearer $LITELLM_MASTER_KEY" \
    --header 'Content-Type: application/json' \
    --data '{
        "all_users": true,
        "user_updates": {
            "user_role": "internal_user",
            "max_budget": 50.0
        }
    }'
    ```
    """
    from litellm.proxy.proxy_server import litellm_proxy_admin_name, prisma_client, user_api_key_cache

    if prisma_client is None:
        raise HTTPException(
            status_code=500,
            detail={"error": "Database not connected"},
        )

    # Only proxy admins can modify user_role in bulk updates
    _bulk_role = getattr(data.user_updates, "user_role", None) if data.user_updates else None
    if _bulk_role is None and data.users:
        _bulk_role = next((u.user_role for u in data.users if u.user_role is not None), None)
    if _bulk_role is not None and user_api_key_dict.user_role != LitellmUserRoles.PROXY_ADMIN.value:
        raise HTTPException(
            status_code=403,
            detail="Only proxy admins can modify user roles.",
        )

    # Determine the list of users to update
    users_to_update: list[UpdateUserRequest] | list[UpdateUserRequestNoUserIDorEmail] = []

    if data.all_users and data.user_updates:
        # Only proxy admins can update all users at once
        if user_api_key_dict.user_role != LitellmUserRoles.PROXY_ADMIN.value:
            raise HTTPException(
                status_code=403,
                detail="Only proxy admins can update all users at once.",
            )
        if data.user_updates.blocked_ai_tools is not None or metadata_sends_blocked_ai_tools(
            data.user_updates.metadata
        ):
            raise HTTPException(
                status_code=400,
                detail={"error": "blocked_ai_tools cannot be set for all users at once. Use the 'users' list instead."},
            )
        if data.user_updates.password is not None:
            bulk_password_error: Final[HTTPExceptionErrorDetail] = {
                "error": (
                    "Setting one password for all users is not supported. "
                    "Use per-user updates via the 'users' list instead."
                )
            }
            raise HTTPException(status_code=400, detail=bulk_password_error)
        # Optimized path for updating all users directly in database
        all_users_in_db: Final = await _user_table(prisma_client).find_many(order={"created_at": "desc"})

        if not all_users_in_db:
            raise HTTPException(
                status_code=400,
                detail={"error": "No users found to update"},
            )

        # Limit batch size to prevent overwhelming the system
        MAX_BATCH_SIZE = 500  # Increased limit for all-users operations
        if len(all_users_in_db) > MAX_BATCH_SIZE:
            raise HTTPException(
                status_code=400,
                detail={
                    "error": f"Maximum {MAX_BATCH_SIZE} users can be updated at once. Found {len(all_users_in_db)} users."
                },
            )

        # Apply update transformations (reuse existing logic)
        data_json: Final[dict[str, object]] = data.user_updates.model_dump(exclude_unset=True)
        non_default_values: Final[dict[str, object]] = _update_internal_user_params(
            data_json=data_json, data=data.user_updates
        )

        # Remove user identification fields since we're updating by user_id
        non_default_values.pop("user_id", None)
        non_default_values.pop("user_email", None)
        shared_values: Final = MappingProxyType({k: v for k, v in non_default_values.items() if k != "budget_limits"})
        bulk_update_data: Final = _prepare_bulk_all_users_update_data(shared_values)
        if not metadata_numbers_fit_a_row(bulk_update_data.get("metadata")):
            raise HTTPException(
                status_code=400,
                detail={"error": "metadata holds a number outside the range a user row can store"},
            )
        role_defaults: Final = _internal_user_role_defaults(data.user_updates, non_default_values, stored_role=None)

        successful_updates = 0
        failed_updates: Final = 0
        results: Final[list[UserUpdateResult]] = []

        try:
            # Perform bulk database update
            async with prisma_client.tx() as transaction:
                _ = await transaction.query_raw(_LOCK_ALL_USERS_SQL)
                locked_users: Final = await user_tx_db(transaction).find_many(order={"created_at": "desc"})
                joins_internal_role: Final = frozenset(
                    user.user_id for user in locked_users if user.user_role != LitellmUserRoles.INTERNAL_USER.value
                )
                if (shared_values.keys() | role_defaults.keys()) & ROLLOVER_BUDGET_FIELDS:
                    for stored_user in locked_users:
                        validate_rollover_budget_patch(
                            {**shared_values, **role_defaults}
                            if stored_user.user_id in joins_internal_role
                            else shared_values,
                            {
                                "max_budget": stored_user.max_budget,
                                "rollover_max_budget": stored_user.rollover_max_budget,
                                "budget_duration": stored_user.budget_duration,
                            },
                        )
                windows_by_user: Final[Mapping[str, str]] = (
                    _windows_by_user(locked_users, data.user_updates.budget_limits)
                    if "budget_limits" in non_default_values
                    else MappingProxyType({})
                )
                tool_blocks_by_user: Final[Mapping[str, tuple[str, ...]]] = (
                    _tool_blocks_by_user(locked_users) if "metadata" in shared_values else MappingProxyType({})
                )
                if shared_values.keys() - {"metadata"}:
                    _ = await user_tx_db(transaction).update_many(
                        where={},
                        data={key: bulk_update_data[key] for key in shared_values if key != "metadata"},
                    )
                if "metadata" in shared_values:
                    _ = await transaction.execute_raw(
                        _WRITE_ALL_USERS_METADATA_KEEPING_TOOL_BLOCKS_SQL,
                        bulk_update_data["metadata"],
                        BLOCKED_AI_TOOLS_METADATA_KEY,
                    )
                if role_defaults:
                    _ = await update_many_in(
                        user_tx_db(transaction),
                        "user_id",
                        joins_internal_role,
                        data=role_defaults,
                        atomicity="caller_transaction",
                    )
                for windows_json in frozenset(windows_by_user.values()):
                    _ = await update_many_in(
                        user_tx_db(transaction),
                        "user_id",
                        (uid for uid, user_windows in windows_by_user.items() if user_windows == windows_json),
                        data={"budget_limits": windows_json},
                        atomicity="caller_transaction",
                    )

            for start in range(0, len(locked_users), _USER_CACHE_INVALIDATION_BATCH_SIZE):
                await asyncio.gather(
                    *(
                        evict_and_broadcast(cache_keys=(user.user_id,), user_api_key_cache=user_api_key_cache)
                        for user in locked_users[start : start + _USER_CACHE_INVALIDATION_BATCH_SIZE]
                    ),
                    *(
                        evict_budget_windows_absent_marker(
                            entity_type=Litellm_EntityType.USER,
                            entity_id=user.user_id,
                        )
                        for user in locked_users[start : start + _USER_CACHE_INVALIDATION_BATCH_SIZE]
                        if user.user_id in windows_by_user
                    ),
                    *(
                        _invalidate_user_spend_counter_if_changed({**non_default_values, "user_id": user.user_id})
                        for user in locked_users[start : start + _USER_CACHE_INVALIDATION_BATCH_SIZE]
                    ),
                )

            # Create individual success results
            for user in locked_users:
                results.append(
                    UserUpdateResult(
                        user_id=user.user_id,
                        user_email=user.user_email,
                        success=True,
                        updated_user={
                            "user_id": user.user_id,
                            **non_default_values,
                            **(role_defaults if user.user_id in joins_internal_role else {}),
                            **(
                                {"budget_limits": _JSON_VALUE_ADAPTER.validate_json(windows_by_user[user.user_id])}
                                if user.user_id in windows_by_user
                                else {}
                            ),
                            **(
                                {
                                    "metadata": with_blocked_ai_tools(
                                        shared_values["metadata"], tool_blocks_by_user[user.user_id]
                                    )
                                }
                                if user.user_id in tool_blocks_by_user
                                else {}
                            ),
                        },
                    )
                )
                successful_updates += 1

            # Create single audit log entry for bulk operation
            try:
                asyncio.create_task(
                    UserManagementEventHooks.create_internal_user_audit_log(
                        user_id=user_api_key_dict.user_id or "",
                        action="updated",
                        litellm_changed_by=litellm_changed_by or user_api_key_dict.user_id,
                        user_api_key_dict=user_api_key_dict,
                        litellm_proxy_admin_name=litellm_proxy_admin_name,
                        before_value=f"Updated {len(results)} users",
                        after_value=json.dumps(
                            {
                                **non_default_values,
                                **(
                                    {
                                        "internal_user_role_defaults": {
                                            **role_defaults,
                                            "user_ids": sorted(joins_internal_role),
                                        }
                                    }
                                    if role_defaults and joins_internal_role
                                    else {}
                                ),
                            },
                            default=str,
                        ),
                    )
                )
            except Exception as audit_error:
                verbose_proxy_logger.warning("Failed to create bulk audit log: %s", audit_error)

        except HTTPException:
            raise
        except Exception as e:
            verbose_proxy_logger.exception("Failed to perform bulk update: %s", e)
            raise HTTPException(status_code=500, detail={"error": str(e)}) from e

        if successful_updates > 0:
            return BulkUpdateUserResponse(
                results=results,
                total_requested=len(results),
                successful_updates=successful_updates,
                failed_updates=failed_updates,
            )

    elif data.users:
        users_to_update = data.users
    else:
        raise HTTPException(
            status_code=400,
            detail={
                "error": "Must specify either 'users' for individual updates or 'all_users=True' with 'user_updates' for bulk updates"
            },
        )

    if not users_to_update:
        raise HTTPException(
            status_code=400,
            detail={"error": "No users found to update"},
        )

    # Limit batch size to prevent overwhelming the system
    MAX_BATCH_SIZE = 500  # Increased limit for all-users operations
    if len(users_to_update) > MAX_BATCH_SIZE:
        raise HTTPException(
            status_code=400,
            detail={
                "error": f"Maximum {MAX_BATCH_SIZE} users can be updated at once. Found {len(users_to_update)} users."
            },
        )

    return await bulk_update_processed_users(
        users_to_update=cast(list[UpdateUserRequest], users_to_update),
        user_api_key_dict=user_api_key_dict,
        litellm_changed_by=litellm_changed_by,
    )


async def get_user_key_counts(
    prisma_client: "PrismaClient | None",
    user_ids: list[str] | None = None,
) -> Mapping[str, int]:
    """
    Helper function to get the count of keys for each user in one grouped query.

    Args:
        prisma_client: The Prisma client instance
        user_ids: List of user IDs to get key counts for

    Returns:
        Dictionary mapping user_id to key count
    """
    from litellm.constants import UI_SESSION_TOKEN_TEAM_ID

    if not user_ids or len(user_ids) == 0:
        return {}

    grouped: Final = cast(  # cast-ok: prisma group_by returns one row per `by` key with `count=` nested under "_count"
        "Sequence[Mapping[str, Mapping[str, int]]]",
        await _verification_token_table(prisma_client).group_by(
            by=["user_id"],
            where={
                # bounded-ok: the only caller passes one /user/list page, capped at 100 by the route
                "user_id": {"in": user_ids},
                "OR": [
                    {"team_id": None},
                    {"team_id": {"not": UI_SESSION_TOKEN_TEAM_ID}},
                ],
            },
            count={"user_id": True},
        ),
    )
    counted: Final = {str(row["user_id"]): row.get("_count", {}).get("user_id", 0) for row in grouped}
    return {user_id: counted.get(user_id, 0) for user_id in user_ids}


def _validate_sort_params(
    sort_by: str | None, sort_order: str
) -> Mapping[str, object] | Sequence[Mapping[str, object]] | None:
    if sort_by is None:
        return None
    # Validate sort_by is a valid column
    valid_columns: Final = [
        "user_id",
        "user_email",
        "created_at",
        "spend",
        "user_alias",
        "user_role",
        "max_budget",
        "updated_at",
        "sso_user_id",
        "status",
        "key_count",
    ]
    if sort_by not in valid_columns:
        raise HTTPException(
            status_code=400,
            detail={"error": f"Invalid sort column. Must be one of: {', '.join(valid_columns)}"},
        )

    # Validate sort_order
    if sort_order.lower() not in ["asc", "desc"]:
        raise HTTPException(
            status_code=400,
            detail={"error": "Invalid sort order. Must be 'asc' or 'desc'"},
        )

    if sort_by in {"status", "key_count"}:
        return None
    if sort_by in {"max_budget", "updated_at", "sso_user_id"}:
        nulls: Final = "first" if sort_by == "max_budget" and sort_order.lower() == "desc" else "last"
        return ({sort_by: {"sort": sort_order.lower(), "nulls": nulls}}, {"user_id": "asc"})
    if sort_by == "user_id":
        return {"user_id": sort_order.lower()}
    return ({sort_by: sort_order.lower()}, {"user_id": "asc"})


async def _authorize_user_list_request(
    user_api_key_dict: UserAPIKeyAuth,
    organization_ids: str | None,
    prisma_client: "PrismaClient | None",
    user_api_key_cache: "UserApiKeyCache",
    proxy_logging_obj: "ProxyLogging | None",
) -> str | None:
    """
    Authorize the /user/list request and return the (possibly scoped) organization_ids string.

    - Proxy admins: returns organization_ids unchanged (may be None).
    - Org admins: returns comma-separated org IDs scoped to their allowed orgs.
    - Others: raises 403.
    """
    if user_api_key_has_admin_view(user_api_key_dict):
        return organization_ids

    if user_api_key_dict.user_id is None:
        raise HTTPException(
            status_code=403,
            detail={"error": "Only proxy admins and organization admins can list users."},
        )
    try:
        caller_user: Final = await get_user_object(
            user_id=user_api_key_dict.user_id,
            prisma_client=prisma_client,
            user_api_key_cache=user_api_key_cache,
            user_id_upsert=False,
            proxy_logging_obj=proxy_logging_obj,
        )
    except ValueError:
        raise HTTPException(
            status_code=403,
            detail={"error": "Only proxy admins and organization admins can list users."},
        )
    if caller_user is None:
        raise HTTPException(
            status_code=403,
            detail={"error": "Only proxy admins and organization admins can list users."},
        )

    allowed_org_ids = [
        m.organization_id
        for m in (caller_user.organization_memberships or [])
        if m.user_role == LitellmUserRoles.ORG_ADMIN.value
    ]
    if not allowed_org_ids:
        raise HTTPException(
            status_code=403,
            detail={"error": "Only proxy admins and organization admins can list users."},
        )

    # If client also sent organization_ids, intersect with allowed orgs
    if organization_ids:
        requested: Final = set(oid.strip() for oid in organization_ids.split(",") if oid.strip())
        intersection: Final = list(requested & set(allowed_org_ids))
        if not intersection:
            raise HTTPException(
                status_code=403,
                detail={"error": "You do not have org_admin access to the requested organization(s)."},
            )
        allowed_org_ids = intersection

    return ",".join(allowed_org_ids)


_NO_SEARCH_WHERE: Final[Mapping[str, object]] = MappingProxyType({})


def _user_search_where(search: str | None, *, include_alias: bool = False) -> Mapping[str, object]:
    if not search:
        return _NO_SEARCH_WHERE
    search_where: Final[UserSearchWhere] = {
        "OR": (
            {"user_id": {"contains": search, "mode": "insensitive"}},
            {"user_email": {"contains": search, "mode": "insensitive"}},
            *(({"user_alias": {"contains": search, "mode": "insensitive"}},) if include_alias else ()),
        )
    }
    return search_where


@router.get(
    "/user/list",
    tags=["Internal User management"],
    dependencies=[Depends(user_api_key_auth)],
    response_model=UserListResponse,
)
async def get_users(
    role: str | None = fastapi.Query(default=None, description="Filter users by role"),
    user_ids: str | None = fastapi.Query(default=None, description="Get list of users by user_ids"),
    sso_user_ids: str | None = fastapi.Query(default=None, description="Get list of users by sso_user_id"),
    user_email: str | None = fastapi.Query(default=None, description="Filter users by partial email match"),
    search: str | None = fastapi.Query(
        default=None,
        description="Combined search: matches users whose 'user_id', 'user_email', or 'user_alias' contains the value (case-insensitive).",
    ),
    team: str | None = fastapi.Query(default=None, description="Filter users by team id"),
    page: int = fastapi.Query(default=1, ge=1, description="Page number"),
    page_size: int = fastapi.Query(default=25, ge=1, le=100, description="Number of items per page"),
    sort_by: str | None = fastapi.Query(
        default=None,
        description="Column to sort by (e.g. 'user_id', 'user_email', 'created_at', 'spend')",
    ),
    sort_order: str = fastapi.Query(default="asc", description="Sort order ('asc' or 'desc')"),
    organization_ids: str | None = fastapi.Query(
        default=None,
        description="Filter users by organization membership. Comma-separated list of org IDs.",
    ),
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
):
    """
    Get a paginated list of users with filtering and sorting options.

    Parameters:
        role: Optional[str]
            Filter users by role. Can be one of:
            - proxy_admin
            - proxy_admin_viewer
            - internal_user
            - internal_user_viewer
        user_ids: Optional[str]
            Get list of users by user_ids. Comma separated list of user_ids.
        sso_ids: Optional[str]
            Get list of users by sso_ids. Comma separated list of sso_ids.
        user_email: Optional[str]
            Filter users by partial email match
        search: Optional[str]
            Combined search: matches users whose user_id, user_email, or user_alias contains the value (case-insensitive)
        team: Optional[str]
            Filter users by team id. Will match if user has this team in their teams array.
        page: int
            The page number to return
        page_size: int
            The number of items per page
        sort_by: Optional[str]
            Column to sort by (e.g. 'user_id', 'user_email', 'created_at', 'spend')
        sort_order: Optional[str]
            Sort order ('asc' or 'desc')
    """
    from litellm.proxy.proxy_server import (
        prisma_client,
        proxy_logging_obj,
        user_api_key_cache,
    )

    if prisma_client is None:
        raise HTTPException(
            status_code=500,
            detail={"error": f"No db connected. prisma client={prisma_client}"},
        )

    # Server-side authorization: proxy admins see all, org admins see only their org(s)
    organization_ids = await _authorize_user_list_request(
        user_api_key_dict=user_api_key_dict,
        organization_ids=organization_ids,
        prisma_client=prisma_client,
        user_api_key_cache=user_api_key_cache,
        proxy_logging_obj=proxy_logging_obj,
    )

    # Calculate skip and take for pagination
    skip: Final = (page - 1) * page_size

    # Build where conditions based on provided parameters
    where_conditions: dict[str, object] = {}

    if role:
        where_conditions["user_role"] = role

    if user_ids and isinstance(user_ids, str):
        user_id_list: Final = [uid.strip() for uid in user_ids.split(",") if uid.strip()]
        if len(user_id_list) == 1:
            where_conditions["user_id"] = {
                "contains": user_id_list[0],
                "mode": "insensitive",
            }
        else:
            where_conditions["user_id"] = {
                "in": user_id_list,
            }

    if user_email is not None and isinstance(user_email, str):
        where_conditions["user_email"] = {
            "contains": user_email,
            "mode": "insensitive",  # Case-insensitive search
        }

    if team is not None and isinstance(team, str):
        where_conditions["teams"] = {
            "has": team  # Array contains for string arrays in Prisma
        }

    if sso_user_ids is not None and isinstance(sso_user_ids, str):
        sso_id_list: Final = [sid.strip() for sid in sso_user_ids.split(",") if sid.strip()]
        where_conditions["sso_user_id"] = {
            "in": sso_id_list,
        }

    if organization_ids:
        org_id_list: Final = [oid.strip() for oid in organization_ids.split(",") if oid.strip()]
        if org_id_list:
            where_conditions["organization_memberships"] = {"some": {"organization_id": {"in": org_id_list}}}

    ## Filter any none fastapi.Query params - e.g. where_conditions: {'user_email': {'contains': Query(None), 'mode': 'insensitive'}, 'teams': {'has': Query(None)}}
    where: Final[Mapping[str, object]] = {
        key: value
        for key, value in (*where_conditions.items(), *_user_search_where(search, include_alias=True).items())
        if value is not None
    }

    # Build order_by conditions

    order_by: Final = (
        _validate_sort_params(sort_by, sort_order) if sort_by is not None and isinstance(sort_by, str) else None
    )

    from litellm.proxy.management_helpers.user_list_sorting import sorted_user_ids

    computed_sort: Final = sort_by in ("status", "key_count")
    sorted_ids: Final = (
        await sorted_user_ids(
            prisma_client,
            sort_by="status" if sort_by == "status" else "key_count",
            descending=sort_order.lower() == "desc",
            skip=skip,
            take=page_size,
            role=role,
            user_ids=user_ids,
            user_email=user_email,
            team=team,
            sso_user_ids=sso_user_ids,
            organization_ids=organization_ids,
            search=search,
        )
        if computed_sort
        else ()
    )
    page_users: Final = await UserRepository(prisma_client).table.find_many(
        # bounded-ok: sorted_ids comes from LIMIT page_size, capped at 100 by the route
        where={"AND": (where, {"user_id": {"in": sorted_ids}})} if computed_sort else where,
        skip=0 if computed_sort else skip,
        take=page_size,
        order=order_by if order_by else ({"created_at": "desc"}, {"user_id": "asc"}),
    )
    positions: Final = {user_id: index for index, user_id in enumerate(sorted_ids)}
    users: Final = sorted(page_users, key=lambda user: positions[user.user_id]) if computed_sort else page_users

    # Get total count of user rows
    total_count: Final[int] = await UserRepository(prisma_client).table.count(where=where)

    # Get key count for each user
    user_key_counts: Final = await get_user_key_counts(prisma_client, [user.user_id for user in users])

    verbose_proxy_logger.debug("Total count of users: %s", total_count)

    # Calculate total pages
    total_pages: Final = -(-total_count // page_size)  # Ceiling division

    # Prepare response
    user_list: list[LiteLLM_UserTableWithKeyCount] = []
    for user in users:
        user_dump = user.model_dump()
        user_dump["metadata"] = _redact_scim_enterprise_metadata(user_dump.get("metadata"))
        user_list.append(
            LiteLLM_UserTableWithKeyCount.model_validate(
                {**user_dump, "key_count": user_key_counts.get(user.user_id, 0)}
            )
        )

    return {
        "users": user_list,
        "total": total_count,
        "page": page,
        "page_size": page_size,
        "total_pages": total_pages,
    }


@router.post(
    "/user/delete",
    tags=["Internal User management"],
    dependencies=[Depends(user_api_key_auth)],
)
@management_endpoint_wrapper
async def delete_user(
    data: DeleteUserRequest,
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
    litellm_changed_by: str | None = Header(
        None,
        description="The litellm-changed-by header enables tracking of actions performed by authorized users on behalf of other users, providing an audit trail for accountability",
    ),
):
    """
    delete user and associated user keys

    ```
    curl --location 'http://0.0.0.0:4000/user/delete' \

    --header "Authorization: Bearer $LITELLM_MASTER_KEY" \

    --header 'Content-Type: application/json' \

    --data-raw '{
        "user_ids": ["45e3e396-ee08-4a61-a88e-16b3ce7e0849"]
    }'
    ```

    Parameters:
    - user_ids: List[str] - The list of user id's to be deleted.
    """
    from litellm.proxy.management_helpers.audit_logs import (
        get_audit_log_changed_by,
        is_audit_logging_enabled,
    )
    from litellm.proxy.proxy_server import (
        create_audit_log_for_update,
        litellm_proxy_admin_name,
        prisma_client,
        proxy_logging_obj,
        user_api_key_cache,
    )

    if prisma_client is None:
        raise HTTPException(status_code=500, detail={"error": "No db connected"})

    if data.user_ids is None:
        raise HTTPException(status_code=400, detail={"error": "No user id passed in"})

    # Per-target authorization: the route-level gate accepts this call when
    # the caller is PROXY_ADMIN or an ORG_ADMIN of *any* org named in
    # request_data["organization_id"]/["organizations"]. That gate does NOT
    # cross-check data.user_ids against the caller's scope, so without this
    # loop an org-admin of org-A could delete users in org-B by supplying
    # {"user_ids": [victim_in_org_B], "organization_id": "org-A"}.
    caller_is_proxy_admin: Final = user_api_key_dict.user_role == LitellmUserRoles.PROXY_ADMIN.value
    caller_admin_org_ids: set[str] = set()
    if not caller_is_proxy_admin:
        caller_memberships: Final[Sequence[prisma_models.LiteLLM_OrganizationMembership]] = (
            await _organization_membership_table(prisma_client).find_many(
                where={
                    "user_id": user_api_key_dict.user_id,
                    "user_role": LitellmUserRoles.ORG_ADMIN.value,
                }
            )
            if user_api_key_dict.user_id
            else []
        )
        caller_admin_org_ids = {m.organization_id for m in caller_memberships if m.organization_id}
        if not caller_admin_org_ids:
            raise HTTPException(
                status_code=403,
                detail={"error": "Only PROXY_ADMIN or ORG_ADMIN users may delete users."},
            )

    # Batch-fetch target memberships once before the per-user loop. Avoids
    # an N+1 DB call when delete_user is called with a large user_ids list.
    target_org_ids_by_user: Final[dict[str, set[str]]] = {}
    if not caller_is_proxy_admin:
        all_target_memberships: Final = await _organization_membership_table(prisma_client).find_many(
            where={"user_id": {"in": data.user_ids}}
        )
        for m in all_target_memberships:
            if not m.organization_id:
                continue
            target_org_ids_by_user.setdefault(m.user_id, set()).add(m.organization_id)

    user_rows: Final[list[prisma_models.LiteLLM_UserTable]] = []  # mutable-ok: filled while validating each target
    for user_id in data.user_ids:
        user_row = await UserRepository(prisma_client).table.find_unique(where={"user_id": user_id})

        if user_row is None:
            raise HTTPException(
                status_code=404,
                detail={"error": f"User not found, passed user_id={user_id}"},
            )

        if not caller_is_proxy_admin:
            scope_error = delete_scope_error(
                user_id, user_row.user_role, target_org_ids_by_user.get(user_id, set()), caller_admin_org_ids
            )
            if scope_error:
                raise HTTPException(status_code=403, detail={"error": scope_error})
        user_rows.append(user_row)

    deleted_users: Final = await delete_users_from_current_teams(
        prisma_client=prisma_client,
        user_ids=data.user_ids,
        user_api_key_dict=user_api_key_dict,
        user_api_key_cache=user_api_key_cache,
        proxy_logging_obj=proxy_logging_obj,
        litellm_changed_by=litellm_changed_by,
        user_keys="delete",
    )
    if isinstance(deleted_users, str):
        raise HTTPException(status_code=500, detail={"error": deleted_users})

    if is_audit_logging_enabled():
        for user_row in user_rows:
            asyncio.create_task(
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
                            table_name=LitellmTableNames.USER_TABLE_NAME,
                            object_id=user_row.user_id,
                            action="deleted",
                            updated_values="{}",
                            before_value=user_row.model_dump_json(exclude_none=True),
                        ),
                        user_api_key_dict,
                    )
                )
            )
    return deleted_users


async def _resolve_org_filter_for_user_search(
    user_api_key_dict: UserAPIKeyAuth,
    team_id: str | None,
    prisma_client: "PrismaClient | None",
    user_api_key_cache: "UserApiKeyCache",
    proxy_logging_obj: "ProxyLogging | None",
) -> list[str] | None:
    """
    Return a list of org IDs to filter by, or ``None`` for no filter.

    Reads the ``scope_user_search_to_org`` UI-setting flag and applies
    role-based access rules when the flag is ON.
    """
    from litellm.proxy.ui_crud_endpoints.proxy_setting_endpoints import (
        get_ui_settings_cached,
    )

    ui_settings: Final = await get_ui_settings_cached()
    if not ui_settings.get("scope_user_search_to_org", False):
        return None  # flag OFF — no filtering

    if user_api_key_has_admin_view(user_api_key_dict):
        return None  # proxy admin — see everything

    # Try to resolve org admin memberships
    caller_user = None
    if user_api_key_dict.user_id is not None:
        try:
            caller_user = await get_user_object(
                user_id=user_api_key_dict.user_id,
                prisma_client=prisma_client,
                user_api_key_cache=user_api_key_cache,
                user_id_upsert=False,
                proxy_logging_obj=proxy_logging_obj,
            )
        except ValueError:
            caller_user = None

    # Collect org IDs from ALL org memberships (any role, not just ORG_ADMIN).
    # This allows team admins who are org members to search users in their org.
    member_org_ids: list[str] = []
    if caller_user is not None:
        member_org_ids = [m.organization_id for m in (caller_user.organization_memberships or [])]

    if member_org_ids:
        return member_org_ids

    # Fall back to resolving via team_id (query param or from the caller's API key)
    resolved_team_id: Final = team_id or user_api_key_dict.team_id
    if resolved_team_id is not None:
        return await _resolve_team_org_filter(
            user_api_key_dict,
            resolved_team_id,
            prisma_client,
            user_api_key_cache,
            proxy_logging_obj,
        )

    raise HTTPException(
        status_code=403,
        detail={
            "error": "scope_user_search_to_org is enabled. Only proxy admins, organization admins, or team admins can search users."
        },
    )


async def _resolve_team_org_filter(
    user_api_key_dict: UserAPIKeyAuth,
    team_id: str,
    prisma_client: "PrismaClient | None",
    user_api_key_cache: "UserApiKeyCache",
    proxy_logging_obj: "ProxyLogging | None",
) -> list[str]:
    """Look up the team and return its org as a filter list, or raise 403."""
    try:
        team_obj: Final = await get_team_object(
            team_id=team_id,
            prisma_client=prisma_client,
            user_api_key_cache=user_api_key_cache,
            proxy_logging_obj=proxy_logging_obj,
        )
    except HTTPException:
        raise HTTPException(
            status_code=403,
            detail={"error": f"scope_user_search_to_org is enabled but team '{team_id}' was not found."},
        )

    if not is_team_admin(user_api_key_dict, team_obj):
        raise HTTPException(
            status_code=403,
            detail={"error": "scope_user_search_to_org is enabled. You must be an admin of this team to search users."},
        )

    if team_obj.organization_id:
        return [team_obj.organization_id]

    raise HTTPException(
        status_code=403,
        detail={
            "error": "scope_user_search_to_org is enabled and this team is not part of an organization. Contact your proxy admin to adjust this setting."
        },
    )


@router.get(
    "/user/filter/ui",
    tags=["Internal User management"],
    dependencies=[Depends(user_api_key_auth)],
    include_in_schema=False,
    responses={
        200: {"model": list[LiteLLM_UserTableFiltered]},
    },
)
async def ui_view_users(
    user_id: str | None = fastapi.Query(default=None, description="User ID in the request parameters"),
    user_email: str | None = fastapi.Query(default=None, description="User email in the request parameters"),
    search: str | None = fastapi.Query(
        default=None,
        description="Case-insensitive search by ID or email, or by alias for proxy admins and admin viewers.",
    ),
    team_id: str | None = fastapi.Query(
        default=None,
        description="Team ID — used when a team admin searches for users to add to their team",
    ),
    page: int = fastapi.Query(default=1, description="Page number for pagination", ge=1),
    page_size: int = fastapi.Query(default=50, description="Number of items per page", ge=1, le=100),
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
):
    """
    Filter users based on partial match of user_id or email, or combined ``search``, with pagination.
    Proxy admins and admin viewers can also search by alias and receive the alias in results.

    Behaviour depends on the ``scope_user_search_to_org`` UI-setting flag
    (stored in the ``litellm_uisettings`` table):

    * **Flag OFF (default):** any authenticated user can search all users.
    * **Flag ON:**
      - Proxy admins see all users.
      - Org admins see only users in their org(s).
      - Team admins for an org-bound team see users in that org.
      - Others receive a 403.
    """
    from litellm.proxy.proxy_server import (
        prisma_client,
        proxy_logging_obj,
        user_api_key_cache,
    )

    if prisma_client is None:
        raise HTTPException(status_code=500, detail={"error": "No db connected"})

    try:
        org_filter_ids: Final = await _resolve_org_filter_for_user_search(
            user_api_key_dict=user_api_key_dict,
            team_id=team_id,
            prisma_client=prisma_client,
            user_api_key_cache=user_api_key_cache,
            proxy_logging_obj=proxy_logging_obj,
        )

        # Calculate offset for pagination
        skip: Final = (page - 1) * page_size

        # Build where conditions based on provided parameters
        where_conditions: Final[prisma_types.LiteLLM_UserTableWhereInput] = {}

        if user_id:
            where_conditions["user_id"] = {
                "contains": user_id,
                "mode": "insensitive",  # Case-insensitive search
            }

        if user_email:
            where_conditions["user_email"] = {
                "contains": user_email,
                "mode": "insensitive",  # Case-insensitive search
            }

        # Apply org filter when scope_user_search_to_org is ON and caller is not proxy admin
        if org_filter_ids is not None:
            where_conditions["organization_memberships"] = {"some": {"organization_id": {"in": org_filter_ids}}}

        include_alias: Final = user_api_key_has_admin_view(user_api_key_dict)
        where: Final[Mapping[str, object]] = {
            key: value
            for key, value in (
                *where_conditions.items(),
                *_user_search_where(search, include_alias=include_alias).items(),
            )
            if value is not None
        }

        # Query users with pagination and filters
        users: Final = await _user_table(prisma_client).find_many(
            where=where,
            skip=skip,
            take=page_size,
            order=({"created_at": "desc"}, {"user_id": "asc"}),
        )

        if not users:
            return []

        return [
            LiteLLM_UserTableFiltered(
                user_id=user.user_id, user_email=user.user_email, user_alias=user.user_alias if include_alias else None
            )
            for user in users
        ]

    except HTTPException:
        raise
    except Exception as e:
        if PrismaDBExceptionHandler.is_database_service_unavailable_error_in_chain(e):
            verbose_proxy_logger.warning("Database unavailable during user search: %s", type(e).__name__)
            raise PrismaDBExceptionHandler.service_unavailable_proxy_exception(e) from e
        verbose_proxy_logger.exception("Error searching users: %s", e)
        raise HTTPException(status_code=500, detail=f"Error searching users: {e}")


# Using shared metric helper implementations from common_daily_activity


def resolve_user_daily_activity_entity_ids(
    *, user_id: str | None, user_api_key_dict: UserAPIKeyAuth
) -> tuple[str, ...] | None | ScopeDenied:
    if user_api_key_has_admin_view(user_api_key_dict):
        return (user_id,) if user_id is not None else None

    caller_user_id: Final = require_caller_user_id_for_non_admin(user_api_key_dict)
    if user_id is not None and user_id != caller_user_id:
        return ScopeDenied(403, "Non-admin users can only view their own spend data.")
    return (caller_user_id,)


async def _resolve_user_email_metadata(
    prisma_client: "PrismaClient", records: Sequence[DailySpendRecord]
) -> dict[str, dict[str, object]]:
    """Map each user_id on the page to its email/alias so the Usage dashboard can
    label the 'Spend Per User' chart with the email instead of the raw UUID."""
    user_ids: Final = {
        user_id for record in records if isinstance(user_id := getattr(record, "user_id", None), str) and user_id
    }
    if not user_ids:
        return {}
    users: Final = await _user_table(prisma_client).find_many(where={"user_id": {"in": list(user_ids)}})
    return {user.user_id: {"user_email": user.user_email, "user_alias": user.user_alias} for user in users}


@router.get(
    "/user/daily/activity",
    tags=["Budget & Spend Tracking", "Internal User management"],
    dependencies=[Depends(user_api_key_auth)],
    response_model=SpendAnalyticsPaginatedResponse,
)
@management_endpoint_wrapper
async def get_user_daily_activity(
    start_date: str | None = fastapi.Query(
        default=None,
        description="Start date in YYYY-MM-DD format",
    ),
    end_date: str | None = fastapi.Query(
        default=None,
        description="End date in YYYY-MM-DD format",
    ),
    model: str | None = fastapi.Query(
        default=None,
        description="Filter by specific model",
    ),
    api_key: str | None = fastapi.Query(
        default=None,
        description="Filter by reporting API key ID. Missing keys are reported as unattributed. "
        "For a literal key unattributed or a key starting with raw:, add an extra raw: prefix",
    ),
    user_id: str | None = fastapi.Query(
        default=None,
        description="Filter by specific user ID. Admins can filter by any user or omit for global view. Non-admins must provide their own user_id.",
    ),
    page: int = fastapi.Query(default=1, description="Page number for pagination", ge=1),
    page_size: int = fastapi.Query(default=50, description="Items per page", ge=1, le=1000),
    timezone: int | None = fastapi.Query(
        default=None,
        description="Timezone offset in minutes from UTC (e.g., 480 for PST). "
        "Matches JavaScript's Date.getTimezoneOffset() convention.",
    ),
    include_current_utc_day: bool = fastapi.Query(
        default=False,
        description="When the range ends on the caller's current local day, extend it to "
        "today's UTC bucket so spend written after the caller's local midnight (in UTC "
        "terms) is included. Requires the timezone parameter. Historical ranges are "
        "never extended.",
    ),
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
) -> SpendAnalyticsPaginatedResponse:
    """
    [BETA] This is a beta endpoint. It will change.

    Meant to optimize querying spend data for analytics for a user.

    Reads daily spend records that only ever accumulate and are never affected by budget
    resets. Their total can legitimately exceed the `spend` field returned by
    `/v2/user/info`, which is a running budget counter that every budget reset sets back
    to zero (or to the overage above `max_budget` when `budget_rollover` is enabled).

    Returns:
    (by date)
    - spend
    - prompt_tokens
    - completion_tokens
    - cache_read_input_tokens
    - cache_creation_input_tokens
    - total_tokens
    - api_requests
    - breakdown by model, api_key, provider
    """
    from litellm.proxy.proxy_server import prisma_client

    if prisma_client is None:
        raise HTTPException(
            status_code=500,
            detail={"error": CommonProxyErrors.db_not_connected_error.value},
        )

    if start_date is None or end_date is None:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={"error": "Please provide start_date and end_date"},
        )

    try:
        resolved_entity_ids: Final = resolve_user_daily_activity_entity_ids(
            user_id=user_id,
            user_api_key_dict=user_api_key_dict,
        )
        if isinstance(resolved_entity_ids, ScopeDenied):
            raise_public(resolved_entity_ids)
        entity_id: Final[str | None] = resolved_entity_ids[0] if resolved_entity_ids is not None else None

        return await get_daily_activity(
            prisma_client=prisma_client,
            table_name="litellm_dailyuserspend",
            entity_id_field="user_id",
            entity_id=entity_id,
            entity_metadata_field=None,
            start_date=start_date,
            end_date=end_date,
            model=model,
            api_key=api_key,
            page=page,
            page_size=page_size,
            timezone_offset_minutes=timezone,
            include_current_utc_day=include_current_utc_day,
            resolve_entity_metadata=lambda records: _resolve_user_email_metadata(prisma_client, records),
        )

    except HTTPException:
        raise
    except Exception as e:
        verbose_proxy_logger.exception("/spend/daily/analytics: Exception occured - %s", e)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail={"error": f"Failed to fetch analytics: {e}"},
        )
