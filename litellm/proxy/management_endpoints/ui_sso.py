"""
Has all /sso/* routes

/sso/key/generate - handles user signing in with SSO and redirects to /sso/callback
/sso/callback - returns JWT Redirect Response that redirects to LiteLLM UI

/sso/debug/login - handles user signing in with SSO and redirects to /sso/debug/callback
/sso/debug/callback - returns the OpenID object returned by the SSO provider
"""

import base64
import hashlib
import inspect
import json
import os
import re
import secrets
from collections import Counter
from collections.abc import Awaitable, Callable, Mapping, Sequence
from copy import deepcopy
from html import escape
from types import MappingProxyType, TracebackType
from typing import (
    TYPE_CHECKING,
    Final,
    Literal,
    NoReturn,
    Optional,
    Protocol,
    TypeAlias,
    cast,
    overload,
    runtime_checkable,
)
from urllib.parse import parse_qs, urlencode, urlparse

if TYPE_CHECKING:
    import httpx

    from litellm.caching.redis_cache import RedisCache
    from litellm.proxy.proxy_server import MappedUserId

import jwt
from fastapi import APIRouter, Depends, Header, HTTPException, Request, Response, status
from fastapi.responses import HTMLResponse, RedirectResponse
from pydantic import AliasPath, BaseModel, ConfigDict, Field, TypeAdapter, ValidationError, field_validator

import litellm
from litellm._internal_context import with_service_target
from litellm._logging import verbose_proxy_logger
from litellm._uuid import uuid
from litellm.caching.dual_cache import DualCache
from litellm.caching.redis_cache import RedisCircuitBreakerOpenError
from litellm.constants import (
    CLI_SSO_CLAIM_MAP,
    CLI_SSO_CLAIM_MAX_SCALAR_LENGTH,
    CLI_SSO_SESSION_CACHE_KEY_PREFIX,
    CLI_SSO_SESSION_TTL_SECONDS,
    CP_RETURN_TO_COOKIE_PREFIX,
    LITELLM_CLI_SESSION_TOKEN_PREFIX,
    LITELLM_CLI_SOURCE_IDENTIFIER,
    LITELLM_UI_SESSION_DURATION,
    MAX_SPENDLOG_ROWS_TO_QUERY,
    MICROSOFT_USER_DISPLAY_NAME_ATTRIBUTE,
    MICROSOFT_USER_EMAIL_ATTRIBUTE,
    MICROSOFT_USER_FIRST_NAME_ATTRIBUTE,
    MICROSOFT_USER_ID_ATTRIBUTE,
    MICROSOFT_USER_LAST_NAME_ATTRIBUTE,
)
from litellm.litellm_core_utils.core_helpers import as_str_mapping, decoded_json_object, require_attributes
from litellm.litellm_core_utils.dot_notation_indexing import get_nested_value
from litellm.llms.custom_httpx.http_handler import (
    AsyncHTTPHandler,
    get_async_httpx_client,
    httpxSpecialProvider,
)
from litellm.proxy._types import (
    CLI_SSO_AUTO_ENROLL,
    CLI_SSO_DEFAULT_TEAM_ID,
    DB_CONNECTION_ERROR_TYPES,
    CommonProxyErrors,
    LiteLLM_UserTable,
    LitellmUserRoles,
    Member,
    NewTeamRequest,
    NewUserRequestTeam,
    NewUserResponse,
    ProxyErrorTypes,
    ProxyException,
    SSOUserDefinedValues,
    TeamMemberAddRequest,
    UserAPIKeyAuth,
)
from litellm.proxy.auth.auth_checks import (
    ExperimentalUIJWTToken,
    effective_user_role,
    email_belongs_to_another_user,
    find_sso_user_read_only,
    get_team_object,
    get_user_object,
    read_email_verified,
)
from litellm.proxy.auth.auth_utils import (  # noqa: F401  # legacy module exports
    _get_request_ip_address,  # pyright: ignore[reportPrivateUsage,reportUnusedImport]  # backwards-compatible package export
    get_request_ip_address,
    has_user_setup_sso,
)
from litellm.proxy.auth.ip_address_utils import IPAddressUtils
from litellm.proxy.auth.jwt import ClaimReading
from litellm.proxy.auth.route_checks import RouteChecks
from litellm.proxy.auth.team_grants import TeamModelAliasTable
from litellm.proxy.auth.user_api_key_auth import has_iap_jwt, user_api_key_auth, user_api_key_auth_builder
from litellm.proxy.common_utils.admin_ui_utils import (
    admin_ui_disabled,
    is_admin_ui_disabled,
    show_missing_vars_in_env,
)
from litellm.proxy.common_utils.cache_invalidation_pubsub import evict_and_broadcast
from litellm.proxy.common_utils.html_forms.jwt_display_template import (
    jwt_display_template,
)
from litellm.proxy.common_utils.html_forms.native_client_consent import team_select_field
from litellm.proxy.common_utils.state_cache import StateCache
from litellm.proxy.common_utils.user_api_key_cache import AUTH_OBJECTS_TARGET, UserApiKeyCache
from litellm.proxy.db.exception_handler import PrismaDBExceptionHandler
from litellm.proxy.discovery_endpoints.ui_discovery_endpoints import SSO_FALLBACK_COOKIE
from litellm.proxy.management_endpoints.internal_user_endpoints import (
    add_new_user_to_default_team,
    check_if_default_team_set,
    new_user,
)
from litellm.proxy.management_endpoints.sso import CustomMicrosoftSSO, LiteLLMGoogleSSO, create_generic_sso_provider
from litellm.proxy.management_endpoints.sso.id_jag_assertion_capture import (
    id_jag_assertion_capture_gap,
)
from litellm.proxy.management_endpoints.sso.saml_sso import SAML_DEBUG_RELAY_STATE, SAMLAuthHandler, SAMLDebugIdentity
from litellm.proxy.management_endpoints.sso_helper_utils import (
    CLI_SSO_SESSIONS_TARGET,
    SSO_SESSIONS_TARGET,
    check_is_admin_only_access,
    has_admin_ui_access,
)
from litellm.proxy.management_endpoints.team_endpoints import new_team, team_member_add
from litellm.proxy.management_endpoints.types import (
    LITELLM_USER_ROLE_HIERARCHY,
    CustomOpenID,
    GenericOpenID,
    get_litellm_user_role,
    is_valid_litellm_user_role,
)
from litellm.proxy.mcp_server.bridge_token_flow import user_scim_deactivated
from litellm.proxy.mcp_server.outbound_credentials.login_assertion_exchange import (
    exchange_login_assertion_if_configured,
)
from litellm.proxy.mcp_server.outbound_credentials.sso_assertion_store import (
    GOOGLE_REFRESH_TOKEN_PARAMS,
    MICROSOFT_REFRESH_TOKEN_SCOPE,
    SSOIdentityAssertion,
    assertion_from_sso_login,
    ema_assertion_retention_enabled,
    retain_sso_identity_assertion_for_ema,
)
from litellm.proxy.utils import (
    PrismaClient,
    ProxyLogging,
    get_browser_redirect_url,
    get_custom_url,
    get_server_root_path,
)
from litellm.redis.stores.auth_cache import AuthObject
from litellm.repositories.base_repository import is_unique_violation
from litellm.repositories.chunked_in import find_many_in
from litellm.repositories.prisma_protocols import TableActions
from litellm.repositories.table_repositories import SSOConfigRepository
from litellm.repositories.team_repository import TeamRepository
from litellm.repositories.user_repository import UserRepository, free_sso_user_creation
from litellm.secret_managers.main import async_get_secret_str_with_env_fallback, get_secret_bool, get_secret_str
from litellm.types.llms.base import LiteLLMBaseModel
from litellm.types.proxy.management_endpoints.ui_sso import *  # noqa: F403
from litellm.types.proxy.management_endpoints.ui_sso import (
    DefaultTeamSSOParams,
    MicrosoftGraphAPIUserGroupDirectoryObject,
    MicrosoftGraphAPIUserGroupResponse,
    MicrosoftServicePrincipalTeam,
    RoleMappings,
    SSONewUserRequest,
    TeamMappings,
)
from litellm.types.proxy.ui_sso import ParsedOpenIDResult, ReturnedUITokenObject

if TYPE_CHECKING:
    from fastapi_sso.sso.base import OpenID
else:
    from typing import Any as OpenID

router: Final = APIRouter()

# OAuth bearer credential fields that must not appear in SSO debug responses
# (received_response is included in restricted-group error messages).
# Metadata fields (token_type, expires_in, scope) are intentionally kept so
# response convertors see the same fields in the PKCE path as in the non-PKCE path.
_OAUTH_TOKEN_FIELDS: Final = frozenset({"access_token", "id_token", "refresh_token"})
_CLI_SSO_FLOW_CACHE_KEY_PREFIX: Final = f"{CLI_SSO_SESSION_CACHE_KEY_PREFIX}:flow"
_CLI_SSO_START_RATE_LIMIT_CACHE_KEY_PREFIX: Final = f"{_CLI_SSO_FLOW_CACHE_KEY_PREFIX}:start_rate_limit"
_CLI_SSO_START_RATE_LIMIT_WINDOW_SECONDS: Final = 60
_CLI_SSO_START_RATE_LIMIT_MAX_ATTEMPTS: Final = 30
_CLI_SSO_USER_CODE_ALPHABET: Final = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"
_CLI_SSO_LOGIN_ID_RE: Final = re.compile(r"^cli-[A-Za-z0-9_-]{12,124}$")
CLI_SSO_BROWSER_TEAM_CHOICE: Final = "browser_team_choice"
CLI_SSO_CHOSEN_TEAM_ID: Final = "chosen_team_id"
_CLI_SSO_USER_CODE_RE = re.compile(rf"^[{_CLI_SSO_USER_CODE_ALPHABET}]{{4}}-[{_CLI_SSO_USER_CODE_ALPHABET}]{{4}}$")
_CLI_SSO_SCALAR_TYPES: Final = (str, int, float, bool)
_CLI_SSO_DEST_KEY_RE: Final = re.compile(r"^[A-Za-z0-9_.-]+$")
_CLI_SSO_SECRET_KEY_FRAGMENTS: Final = frozenset(
    {
        "access_token",
        "api_key",
        "client_secret",
        "id_token",
        "password",
        "private_key",
        "refresh_token",
        "secret",
    }
)


class _UserMetadataRow(Protocol):
    @property
    def metadata(self) -> Mapping[str, object] | None: ...


class _GenericSSOProvider(Protocol):
    def __enter__(self) -> object: ...

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None: ...

    async def get_login_redirect(self, *, state: str | None = None) -> RedirectResponse: ...


@runtime_checkable
class _CustomUISSOSignInHandler(Protocol):
    async def handle_custom_ui_sso_sign_in(self, request: Request) -> object: ...


def _user_meta_db(repo: UserRepository) -> "TableActions[_UserMetadataRow]":
    return cast(  # cast-ok: prisma types Json columns as str; the client hands back the deserialized value
        "TableActions[_UserMetadataRow]", repo.table
    )


class _SsoConfigRow(Protocol):
    @property
    def sso_settings(self) -> Mapping[str, object] | None: ...


def _sso_config_db(repo: SSOConfigRepository) -> "TableActions[_SsoConfigRow]":
    return cast(  # cast-ok: prisma types Json columns as str; the client hands back the deserialized value
        "TableActions[_SsoConfigRow]", repo.table
    )


class _TeamDetailRow(Protocol):
    def model_dump(self) -> Mapping[str, object]: ...


def _team_detail_db(repo: TeamRepository) -> "TableActions[_TeamDetailRow]":
    return repo.table


_SSO_TOKEN_CLAIMS_ADAPTER: Final = TypeAdapter(Mapping[str, object])
_DECODED_JSON: Final = TypeAdapter(object)
_CLI_SSO_USER_MODELS_ADAPTER: Final[TypeAdapter[list[str] | None]] = TypeAdapter(list[str] | None)


class _TeamRowGrants(LiteLLMBaseModel):
    team_id: str
    team_alias: str | None = None
    models: tuple[str, ...] = ()
    litellm_model_table: TeamModelAliasTable | None = None


class CliSsoTeamDetail(LiteLLMBaseModel):
    """The per-team snapshot cached in the CLI SSO flow and echoed to the CLI on poll."""

    team_id: str | None = None
    team_alias: str | None = None
    team_models: tuple[str, ...]
    team_model_aliases: Mapping[str, str] | None = None


_CLI_SSO_TEAM_DETAILS_ADAPTER: Final = TypeAdapter(tuple[CliSsoTeamDetail, ...])
_CLI_SSO_FLOW_JSON_ADAPTER: Final[TypeAdapter[dict[str, object]]] = TypeAdapter(
    dict[str, object], config=ConfigDict(strict=True, hide_input_in_errors=True)
)
_SSO_USERINFO_RESPONSE_ADAPTER: Final[TypeAdapter[dict[str, object] | None]] = TypeAdapter(
    dict[str, object] | None, config=ConfigDict(strict=True, hide_input_in_errors=True)
)
_TEAMLESS_CLI_SSO_TEAM_DETAIL: Final = CliSsoTeamDetail(team_models=())


class _CustomSsoCall(Protocol):
    async def __call__(self, sso_response: object) -> SSOUserDefinedValues | None: ...


def _configured_custom_sso() -> _CustomSsoCall | None:
    from litellm.proxy.proxy_server import user_custom_sso

    return user_custom_sso


class _ServicePrincipalAssignment(Protocol):
    def get(self, key: str) -> str: ...


class _ServicePrincipalPage(Protocol):
    @overload
    def get(
        self,
        key: Literal["value"],
        default: Sequence["_ServicePrincipalAssignment"],
    ) -> Sequence["_ServicePrincipalAssignment"]: ...

    @overload
    def get(self, key: Literal["@odata.nextLink"]) -> str | None: ...


class _GraphDirectoryObject(Protocol):
    def get(self, key: str) -> str | None: ...


class _GraphGroupsPage(Protocol):
    @overload
    def get(
        self,
        key: Literal["value"],
        default: Sequence["_GraphDirectoryObject"],
    ) -> Sequence["_GraphDirectoryObject"]: ...

    @overload
    def get(self, key: Literal["@odata.context", "@odata.nextLink"]) -> str | None: ...


def _hash_cli_sso_secret(secret: str) -> str:
    return hashlib.sha256(secret.encode("utf-8")).hexdigest()


def _normalize_cli_sso_user_code(user_code: str) -> str:
    return "".join(ch for ch in user_code.upper() if ch.isalnum())


def _generate_cli_sso_user_code() -> str:
    user_code: Final = "".join(secrets.choice(_CLI_SSO_USER_CODE_ALPHABET) for _ in range(8))
    return f"{user_code[:4]}-{user_code[4:]}"


def _get_cli_sso_flow_cache_key(login_id: str) -> str:
    return f"{_CLI_SSO_FLOW_CACHE_KEY_PREFIX}:{login_id}"


def _is_valid_cli_sso_login_id(login_id: str | None) -> bool:
    return isinstance(login_id, str) and bool(_CLI_SSO_LOGIN_ID_RE.fullmatch(login_id))


def _is_valid_cli_sso_user_code(user_code: str | None) -> bool:
    return isinstance(user_code, str) and bool(_CLI_SSO_USER_CODE_RE.fullmatch(user_code))


def _cli_sso_verification_uri_complete_enabled() -> bool:
    from litellm.proxy.proxy_server import general_settings

    return bool(general_settings.get("allow_cli_sso_verification_uri_complete", False))


def _dashboard_saml_relay_state(return_to: str | None) -> str | None:
    if return_to in (None, SAML_DEBUG_RELAY_STATE) or return_to.startswith(f"{LITELLM_CLI_SESSION_TOKEN_PREFIX}:"):
        return None
    return return_to


def _cli_sso_start_response_body(
    *,
    login_id: str,
    poll_secret: str,
    user_code: str,
    verification_uri_complete: str | None,
) -> dict[str, str | int]:
    if verification_uri_complete is None:
        return {
            "login_id": login_id,
            "poll_secret": poll_secret,
            "user_code": user_code,
            "expires_in": CLI_SSO_SESSION_TTL_SECONDS,
        }
    return {
        "login_id": login_id,
        "poll_secret": poll_secret,
        "user_code": user_code,
        "verification_uri_complete": verification_uri_complete,
        "expires_in": CLI_SSO_SESSION_TTL_SECONDS,
    }


def _get_cli_sso_start_rate_limit_cache_key(request: Request, use_x_forwarded_for: bool | None = False) -> str:
    client_ip: Final = get_request_ip_address(request=request, use_x_forwarded_for=use_x_forwarded_for) or "unknown"
    client_ip_hash: Final = _hash_cli_sso_secret(client_ip)
    return f"{_CLI_SSO_START_RATE_LIMIT_CACHE_KEY_PREFIX}:{client_ip_hash}"


@with_service_target(CLI_SSO_SESSIONS_TARGET)
def _check_cli_sso_start_rate_limit(
    request: Request,
    cache: DualCache,
    use_x_forwarded_for: bool | None = False,
) -> None:
    rate_limit_cache_key: Final = _get_cli_sso_start_rate_limit_cache_key(
        request=request, use_x_forwarded_for=use_x_forwarded_for
    )
    current_attempts: Final = cache.increment_cache(
        key=rate_limit_cache_key,
        value=1,
        ttl=_CLI_SSO_START_RATE_LIMIT_WINDOW_SECONDS,
    )
    if current_attempts > _CLI_SSO_START_RATE_LIMIT_MAX_ATTEMPTS:
        raise HTTPException(
            status_code=429,
            detail="Too many CLI login attempts. Try again later.",
        )


@with_service_target(CLI_SSO_SESSIONS_TARGET)
def _read_cli_sso_flow(cache: DualCache, cache_key: str) -> object:
    redis_cache: Final = cache.redis_cache
    if redis_cache is None:
        return cache.get_cache(key=cache_key)
    try:
        return redis_cache.get_cache(key=cache_key)
    except RedisCircuitBreakerOpenError:
        return None


def _get_cli_sso_flow_or_raise(login_id: str | None, cache: DualCache) -> dict[str, object]:
    if isinstance(login_id, str) and login_id.startswith("sk-"):
        raise HTTPException(
            status_code=400,
            detail=(
                "Your litellm CLI is out of date and uses a login flow this proxy no longer supports. "
                "Upgrade it with `pip install -U 'litellm[proxy]'` and run `lite login` again."
            ),
        )
    if not _is_valid_cli_sso_login_id(login_id):
        raise HTTPException(status_code=400, detail="Invalid CLI login session id")

    flow = _read_cli_sso_flow(cache, _get_cli_sso_flow_cache_key(cast(str, login_id)))
    if isinstance(flow, str):
        try:
            flow = _CLI_SSO_FLOW_JSON_ADAPTER.validate_python(json.loads(flow))
        except ValueError:
            flow = None
    if not isinstance(flow, dict) or "poll_secret_hash" not in flow:
        verbose_proxy_logger.warning(
            "CLI SSO login session not found in cache for login_id=%s. If the proxy runs multiple replicas, "
            "a shared Redis cache is required for CLI login to work.",
            login_id,
        )
        raise HTTPException(
            status_code=400,
            detail=(
                "CLI login session not found or expired. Run `lite login` again. "
                "If this happens immediately after starting a login, the proxy is likely running multiple "
                "replicas without a shared cache; configure a Redis cache "
                "so every replica can see the login session."
            ),
        )
    return flow


@with_service_target(CLI_SSO_SESSIONS_TARGET)
def _set_cli_sso_flow(login_id: str, cache: DualCache, flow: Mapping[str, object]) -> None:
    cache_key: Final = _get_cli_sso_flow_cache_key(login_id)
    redis_cache: Final = cache.redis_cache
    if redis_cache is not None:
        redis_cache.set_cache(key=cache_key, value=json.dumps(flow), ttl=CLI_SSO_SESSION_TTL_SECONDS)
    else:
        cache.set_cache(key=cache_key, value=flow, ttl=CLI_SSO_SESSION_TTL_SECONDS)


def _verify_cli_sso_poll_secret(flow: Mapping[str, object], poll_secret: str | None) -> bool:
    expected_poll_secret_hash: Final = flow.get("poll_secret_hash")
    if not isinstance(expected_poll_secret_hash, str) or not isinstance(poll_secret, str):
        return False
    supplied_poll_secret_hash: Final = _hash_cli_sso_secret(poll_secret)
    return secrets.compare_digest(supplied_poll_secret_hash, expected_poll_secret_hash)


def _parse_cli_sso_claim_map() -> list[tuple[str, str]]:
    """
    Parse CLI_SSO_CLAIM_MAP / LITELLM_CLI_SSO_CLAIM_MAP.

    Format: comma-separated ``source_claim->metadata_key`` pairs, e.g.
    ``employment_type->acme_employment_type,org_info.department->department``.
    Destination keys may use an optional ``metadata.`` prefix; values are stored
    on the LiteLLM user's ``metadata`` JSON column.
    """
    claim_map_raw: Final = CLI_SSO_CLAIM_MAP.strip()
    if not claim_map_raw:
        return []

    parsed: Final[list[tuple[str, str]]] = []
    for entry in claim_map_raw.split(","):
        entry = entry.strip()
        if not entry or "->" not in entry:
            continue
        source_claim, dest_key = entry.split("->", 1)
        source_claim = source_claim.strip()
        dest_key = dest_key.strip()
        dest_key = dest_key.removeprefix("metadata.")
        if source_claim and dest_key:
            parsed.append((source_claim, dest_key))
    return parsed


def _is_safe_cli_sso_metadata_dest_key(dest_key: str) -> bool:
    if not dest_key or not _CLI_SSO_DEST_KEY_RE.fullmatch(dest_key):
        return False
    lowered: Final = dest_key.lower()
    return not any(fragment in lowered for fragment in _CLI_SSO_SECRET_KEY_FRAGMENTS)


def _is_safe_cli_sso_scalar_claim_value(value: object) -> bool:
    if not isinstance(value, _CLI_SSO_SCALAR_TYPES):
        return False
    if isinstance(value, str):
        if len(value) > CLI_SSO_CLAIM_MAX_SCALAR_LENGTH:
            return False
        if value.startswith("eyJ") and value.count(".") >= 2:
            return False
    return True


def _sso_result_to_dict(result: CustomOpenID | OpenID | dict[str, object]) -> dict[str, object]:
    if isinstance(result, dict):
        return result
    if hasattr(result, "model_dump"):
        dumped: Final = result.model_dump()
        if isinstance(dumped, dict):
            return dumped
    return {}


def _get_nested_claim_value(data: Mapping[str, object], claim_path: str) -> object:
    """Resolve a dot-notation claim path against an SSO result dict.

    Unlike ``get_nested_value``, this does not strip a leading ``metadata.``
    prefix, since OIDC claims may legitimately use ``metadata`` as a top-level
    key.
    """
    if not claim_path:
        return None
    if claim_path in data:
        return data[claim_path]
    placeholder: Final = "\x00"
    parts = claim_path.replace("\\.", placeholder).split(".")
    parts = [p.replace(placeholder, ".") for p in parts]
    current: object = data
    for part in parts:
        if isinstance(current, dict) and part in current:
            current = current[part]
        else:
            return None
    return current


def _extract_sso_claim_value(result: CustomOpenID | OpenID | dict[str, object], claim_path: str) -> object:
    extra_fields: Final = getattr(result, "extra_fields", None)
    if isinstance(extra_fields, dict):
        if claim_path in extra_fields:
            return extra_fields[claim_path]
        nested: Final = _get_nested_claim_value(extra_fields, claim_path)
        if nested is not None:
            return nested

    if isinstance(result, dict):
        return _get_nested_claim_value(result, claim_path)

    result_dict: Final = _sso_result_to_dict(result)
    return _get_nested_claim_value(result_dict, claim_path)


def _set_nested_metadata_value(metadata: dict[str, object], key_path: str, value: object) -> None:
    placeholder: Final = "\x00"
    parts = key_path.replace("\\.", placeholder).split(".")
    parts = [p.replace(placeholder, ".") for p in parts]
    current: dict[str, object] = metadata
    for part in parts[:-1]:
        existing = current.get(part)
        if not isinstance(existing, dict):
            existing = {}
            current[part] = existing
        current = existing
    current[parts[-1]] = value


def _flatten_cli_sso_metadata_for_poll(
    metadata: Mapping[str, object],
) -> dict[str, str | int | float | bool]:
    """Expose scalar attribution metadata as a flat dict for CLI poll responses."""
    flattened: Final[dict[str, str | int | float | bool]] = {}
    stack: Final[list[tuple[str, object]]] = [("", metadata)]
    while stack:
        prefix, value = stack.pop()
        if isinstance(value, dict):
            nested_items: Mapping[str, object] = value
            for key, nested in nested_items.items():
                nested_prefix = f"{prefix}.{key}" if prefix else key
                stack.append((nested_prefix, nested))
        elif isinstance(value, (str, int, float, bool)) and _is_safe_cli_sso_scalar_claim_value(value):
            flattened[prefix] = value
    return flattened


def build_cli_sso_attribution_metadata(
    result: CustomOpenID | OpenID | dict[str, object],
) -> dict[str, object]:
    """
    Build allowlisted, non-secret scalar attribution metadata from an SSO result.

    Sources are configured via CLI_SSO_CLAIM_MAP / LITELLM_CLI_SSO_CLAIM_MAP and
    may include claims captured by GENERIC_USER_EXTRA_ATTRIBUTES on CustomOpenID.
    """
    claim_map: Final = _parse_cli_sso_claim_map()
    if not claim_map:
        return {}

    metadata: Final[dict[str, object]] = {}
    for source_claim, dest_key in claim_map:
        if not _is_safe_cli_sso_metadata_dest_key(dest_key):
            verbose_proxy_logger.debug("Skipping unsafe CLI SSO metadata destination key: %s", dest_key)
            continue

        raw_value = _extract_sso_claim_value(result=result, claim_path=source_claim)
        if not _is_safe_cli_sso_scalar_claim_value(raw_value):
            continue

        value = raw_value.replace("\x00", "") if isinstance(raw_value, str) else raw_value
        _set_nested_metadata_value(metadata=metadata, key_path=dest_key, value=value)

    return metadata


def _merge_cli_sso_attribution_metadata(
    existing_metadata: dict[str, object], attribution_metadata: dict[str, object]
) -> dict[str, object]:
    """Merge attribution metadata into existing user metadata in-place.

    Preserves original value types (in particular, string claim values that
    happen to look numeric are NOT coerced to ``int``/``float``). Nested dicts
    are merged iteratively so attribution claims do not clobber unrelated keys
    under the same parent.
    """
    pending: Final[list[tuple[dict[str, object], dict[str, object]]]] = [(existing_metadata, attribution_metadata)]
    while pending:
        target, source = pending.pop()
        for key, value in source.items():
            if value is None:
                continue
            existing_value = target.get(key)
            if isinstance(value, dict) and isinstance(existing_value, dict):
                pending.append((existing_value, value))
            else:
                target[key] = value
    return existing_metadata


async def _persist_cli_sso_user_metadata(
    prisma_client: PrismaClient,
    user_id: str,
    attribution_metadata: dict[str, object],
) -> None:
    if not attribution_metadata:
        return

    try:
        user_row: Final = await _user_meta_db(UserRepository(prisma_client)).find_unique(where={"user_id": user_id})
        existing_metadata: dict[str, object] = {}
        if user_row is not None:
            row_metadata: Final = user_row.metadata
            if isinstance(row_metadata, dict):
                existing_metadata = deepcopy(row_metadata)

        merged_metadata: Final = _merge_cli_sso_attribution_metadata(
            existing_metadata=existing_metadata,
            attribution_metadata=attribution_metadata,
        )
        await _user_meta_db(UserRepository(prisma_client)).update_many(
            where={"user_id": user_id},
            data={"metadata": json.dumps(merged_metadata)},
        )
        verbose_proxy_logger.info(
            "Persisted CLI SSO attribution metadata for user %s: %s",
            user_id,
            list(_flatten_cli_sso_metadata_for_poll(attribution_metadata).keys()),
        )
    except Exception as e:
        verbose_proxy_logger.error("Failed to persist CLI SSO attribution metadata for user %s: %s", user_id, e)


def _cli_poll_attribution_metadata_from_session(
    session_data: Mapping[str, object],
) -> dict[str, str | int | float | bool]:
    stored: Final = session_data.get("attribution_metadata")
    if isinstance(stored, dict):
        return _flatten_cli_sso_metadata_for_poll(stored)
    return {}


def _render_cli_sso_verification_page(
    verify_url: str,
    browser_complete_token: str,
    account: str,
    prefill_user_code: str | None = None,
    team_choices: Sequence[tuple[str, str]] = (),
) -> str:
    escaped_verify_url: Final = escape(verify_url, quote=True)
    escaped_browser_complete_token: Final = escape(browser_complete_token, quote=True)
    user_code_value_attr: Final = f' value="{escape(prefill_user_code, quote=True)}"' if prefill_user_code else ""
    instructions: Final = (
        "Confirm the verification code below to finish this login."
        if prefill_user_code
        else "Enter the verification code shown in your terminal to finish this login."
    )
    return f"""
    <!doctype html>
    <html>
      <head>
        <title>LiteLLM CLI Login</title>
        <style>
          body {{
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
            margin: 0;
            min-height: 100vh;
            display: flex;
            align-items: center;
            justify-content: center;
            background: #f8fafc;
            color: #0f172a;
          }}
          main {{
            width: min(420px, calc(100vw - 32px));
            background: #ffffff;
            border: 1px solid #e2e8f0;
            border-radius: 8px;
            padding: 28px;
            box-shadow: 0 12px 32px rgba(15, 23, 42, 0.08);
          }}
          h1 {{ font-size: 22px; margin: 0 0 12px; }}
          p {{ line-height: 1.5; margin: 0 0 18px; color: #334155; }}
          label {{ display: block; font-weight: 600; margin-bottom: 8px; }}
          input {{
            box-sizing: border-box;
            width: 100%;
            padding: 12px;
            border: 1px solid #cbd5e1;
            border-radius: 6px;
            font-size: 20px;
            letter-spacing: 0.08em;
            text-transform: uppercase;
          }}
          select {{
            box-sizing: border-box;
            width: 100%;
            padding: 12px;
            margin-bottom: 18px;
            border: 1px solid #cbd5e1;
            border-radius: 6px;
            font-size: 16px;
          }}
          button {{
            margin-top: 16px;
            width: 100%;
            padding: 12px;
            border: 0;
            border-radius: 6px;
            background: #0f172a;
            color: #ffffff;
            font-weight: 600;
            cursor: pointer;
          }}
        </style>
      </head>
      <body>
        <main>
          <h1>Complete CLI Login</h1>
          <p>Signing in as <strong>{escape(account, quote=True)}</strong></p>
          <p>{instructions}</p>
          <form method="post" action="{escaped_verify_url}">
            <input type="hidden" name="browser_complete_token" value="{escaped_browser_complete_token}" />
            {team_select_field(team_choices, require_choice=True)}
            <label for="user_code">Verification code</label>
            <input id="user_code" name="user_code" autocomplete="one-time-code"{user_code_value_attr} required autofocus />
            <button type="submit">Continue</button>
          </form>
        </main>
      </body>
    </html>
    """


@router.post("/sso/cli/start", tags=["experimental"], include_in_schema=False)
async def cli_sso_start(request: Request):
    from litellm.proxy.proxy_server import cli_sso_session_cache, general_settings

    _check_cli_sso_start_rate_limit(
        request=request,
        cache=cli_sso_session_cache,
        use_x_forwarded_for=bool((general_settings or {}).get("use_x_forwarded_for", False)),
    )

    login_id: Final = f"cli-{secrets.token_urlsafe(24)}"
    poll_secret: Final = secrets.token_urlsafe(32)
    user_code: Final = _generate_cli_sso_user_code()

    flow: Final = {
        "poll_secret_hash": _hash_cli_sso_secret(poll_secret),
        "user_code_hash": _hash_cli_sso_secret(_normalize_cli_sso_user_code(user_code)),
        "sso_complete": False,
        "user_code_verified": False,
        "session_data": None,
    }
    _set_cli_sso_flow(login_id=login_id, cache=cli_sso_session_cache, flow=flow)

    verification_uri_complete: Final[str | None] = (
        (
            get_custom_url(request_base_url=str(request.base_url), route="sso/key/generate")
            + "?"
            + urlencode(
                {
                    "source": LITELLM_CLI_SOURCE_IDENTIFIER,
                    "key": login_id,
                    "user_code": user_code,
                }
            )
        )
        if _cli_sso_verification_uri_complete_enabled()
        else None
    )
    return _cli_sso_start_response_body(
        login_id=login_id,
        poll_secret=poll_secret,
        user_code=user_code,
        verification_uri_complete=verification_uri_complete,
    )


@router.post("/sso/cli/complete/{login_id}", tags=["experimental"], include_in_schema=False)
async def cli_sso_complete(request: Request, login_id: str):
    from fastapi.responses import HTMLResponse

    from litellm.proxy.common_utils.html_forms.cli_sso_success import (
        render_cli_sso_success_page,
    )
    from litellm.proxy.proxy_server import cli_sso_session_cache

    flow: Final = _get_cli_sso_flow_or_raise(login_id=login_id, cache=cli_sso_session_cache)
    if not flow.get("sso_complete") or not flow.get("session_data"):
        raise HTTPException(status_code=400, detail="CLI login is not ready")

    body: Final = (await request.body()).decode("utf-8")
    form_values: Final = parse_qs(body)
    supplied_user_code: Final = (form_values.get("user_code") or [""])[0]
    supplied_browser_complete_token: Final = (form_values.get("browser_complete_token") or [""])[0]
    supplied_user_code_hash: Final = _hash_cli_sso_secret(_normalize_cli_sso_user_code(supplied_user_code))
    supplied_browser_complete_token_hash: Final = _hash_cli_sso_secret(supplied_browser_complete_token)

    expected_user_code_hash: Final = flow.get("user_code_hash")
    if not isinstance(expected_user_code_hash, str) or not secrets.compare_digest(
        supplied_user_code_hash, expected_user_code_hash
    ):
        raise HTTPException(status_code=400, detail="Invalid verification code")

    expected_browser_complete_token_hash: Final = flow.get("browser_complete_token_hash")
    if not isinstance(expected_browser_complete_token_hash, str) or not secrets.compare_digest(
        supplied_browser_complete_token_hash, expected_browser_complete_token_hash
    ):
        raise HTTPException(status_code=400, detail="Invalid verification code")

    team_choice_flow: Final = _CliSsoTeamChoiceFlow.model_validate(flow)
    default_team_id: Final = team_choice_flow.default_team_id
    if default_team_id is not None and default_team_id not in team_choice_flow.teams:
        raise HTTPException(status_code=403, detail=cli_sso_default_team_access_message(default_team_id))

    chosen_team_id: Final = _browser_chosen_team_id(team_choice_flow, form_values)
    if chosen_team_id is not None and chosen_team_id not in team_choice_flow.teams:
        raise HTTPException(status_code=400, detail="Choose one of the teams you belong to")

    _set_cli_sso_flow(
        login_id=login_id,
        cache=cli_sso_session_cache,
        flow={
            **flow,
            "user_code_verified": True,
            CLI_SSO_CHOSEN_TEAM_ID: chosen_team_id,
            "session_data": (
                flow["session_data"]
                if chosen_team_id is None
                else {
                    **_CLI_SSO_FLOW_JSON_ADAPTER.validate_python(flow["session_data"]),
                    "teams": [chosen_team_id, *(team for team in team_choice_flow.teams if team != chosen_team_id)],
                }
            ),
        },
    )

    html_content: Final = render_cli_sso_success_page()
    return HTMLResponse(content=html_content, status_code=200)


def cli_sso_default_team_access_message(team_id: str) -> str:
    return f"Ask your administrator for access to team {team_id} to sign in with the Claude gateway."


class _CliSsoTeamChoiceFlow(BaseModel):
    model_config = ConfigDict(frozen=True)

    browser_team_choice: bool = Field(default=False, validation_alias=CLI_SSO_BROWSER_TEAM_CHOICE)
    default_team_id: str | None = Field(default=None, validation_alias=CLI_SSO_DEFAULT_TEAM_ID)
    auto_enroll: bool = Field(default=False, strict=True, validation_alias=CLI_SSO_AUTO_ENROLL)
    teams: tuple[str, ...] = Field(default=(), validation_alias=AliasPath("session_data", "teams"))


def _browser_chosen_team_id(flow: _CliSsoTeamChoiceFlow, form_values: Mapping[str, Sequence[str]]) -> str | None:
    if flow.default_team_id is not None:
        return flow.default_team_id
    if not flow.browser_team_choice:
        return None
    return (form_values.get("team_id") or [""])[0] or None


def normalize_email(email: str | None) -> str | None:
    """
    Normalize email address to lowercase for consistent storage and comparison.

    Email addresses should be treated as case-insensitive for SSO purposes,
    even though RFC 5321 technically allows case-sensitive local parts.
    This prevents issues where SSO providers return emails with different casing
    than what's stored in the database.

    Args:
        email: Email address to normalize, can be None

    Returns:
        Lowercased email address, or None if input is None
    """
    if email is None:
        return None
    return email.lower() if isinstance(email, str) else email


def _check_dashboard_email_domain(user_email: str | None, *, require_email: bool = False) -> None:
    configured: Final = os.getenv("ALLOWED_EMAIL_DOMAINS")
    if configured is None or (user_email is None and not require_email):
        return

    email_domain: Final = (user_email or "").partition("@")[2]
    allowed_domains: Final = configured.split(",")
    if not email_domain or email_domain not in allowed_domains:
        raise HTTPException(
            status_code=401,
            detail={
                "message": f"The email domain={email_domain}, is not an allowed email domain={allowed_domains}. Contact your admin to change this."
            },
        )


def determine_role_from_groups(
    user_groups: list[str],
    role_mappings: "RoleMappings",
) -> LitellmUserRoles | None:
    """
    Determine the highest privilege role for a user based on their groups.

    Role hierarchy (highest to lowest):
    - proxy_admin
    - proxy_admin_viewer
    - internal_user
    - internal_user_viewer

    Args:
        user_groups: List of group names from the SSO token
        role_mappings: RoleMappings configuration object

    Returns:
        The highest privilege role found, or default_role if no matches, or None
    """
    if not role_mappings.roles:
        # No role mappings configured, return default_role
        return role_mappings.default_role

    # Convert user_groups to a set for efficient lookup
    user_groups_set: Final = set(user_groups) if isinstance(user_groups, list) else set()

    # Find the highest privilege role the user belongs to
    for role in LITELLM_USER_ROLE_HIERARCHY:
        if role in role_mappings.roles:
            role_groups = role_mappings.roles[role]
            if isinstance(role_groups, list) and user_groups_set.intersection(set(role_groups)):
                verbose_proxy_logger.debug(
                    "User groups %s matched role '%s' via groups: %s", user_groups, role.value, role_groups
                )
                return role

    # No matching groups found, return default_role
    verbose_proxy_logger.debug(
        "User groups %s did not match any role mappings, using default_role: %s",
        user_groups,
        role_mappings.default_role,
    )
    return role_mappings.default_role


def process_sso_jwt_access_token(
    access_token_str: str | None,
    sso_jwt_handler: ClaimReading | None,
    result: OpenID | dict | None,
    role_mappings: Optional["RoleMappings"] = None,
) -> dict[str, object] | None:
    """
    Process SSO JWT access token and extract team IDs and user role if available.

    This function decodes the JWT access token and extracts team IDs and user
    role, then sets them on the result object. Role extraction from the access
    token is needed because some SSO providers (e.g., Keycloak) do not include
    role claims in the UserInfo endpoint response.

    Args:
        access_token_str: The JWT access token string
        sso_jwt_handler: SSO-specific JWT handler for team ID extraction
        result: The SSO result object to update with team IDs and role
        role_mappings: Optional role mappings configuration for group-based role determination

    Returns:
        The decoded access token payload dict, or None if decoding failed or
        inputs were missing. Callers can pass this to _sync_user_role_from_jwt_role_map
        so it has access to custom role claims (e.g. custom_roles) that are
        encoded inside the JWT but stripped from received_response.
    """
    if access_token_str and result:
        import jwt

        try:
            access_token_payload: Final = jwt.decode(access_token_str, options={"verify_signature": False})
        except jwt.exceptions.DecodeError:
            verbose_proxy_logger.debug(
                "Access token is not a valid JWT (possibly an opaque token), skipping JWT-based extraction"
            )
            return None

        # Extract team IDs from access token if sso_jwt_handler is available
        if sso_jwt_handler:
            if isinstance(result, dict):
                result_team_ids: list[str] | None = result.get("team_ids", [])
                if not result_team_ids:
                    team_ids = sso_jwt_handler.get_team_ids_from_jwt(access_token_payload)
                    result["team_ids"] = team_ids
            else:
                result_team_ids = getattr(result, "team_ids", []) if result else []
                if not result_team_ids:
                    team_ids = sso_jwt_handler.get_team_ids_from_jwt(access_token_payload)
                    setattr(result, "team_ids", team_ids)

        # Extract user role from access token if not already set from UserInfo
        existing_role = result.get("user_role") if isinstance(result, dict) else getattr(result, "user_role", None)
        if existing_role is None:
            user_role: LitellmUserRoles | None = None

            # Try role_mappings first (group-based role determination)
            if role_mappings is not None and role_mappings.roles:
                group_claim: Final = role_mappings.group_claim
                user_groups_raw: Final[object] = get_nested_value(access_token_payload, group_claim)

                user_groups: list[str] = []
                if isinstance(user_groups_raw, list):
                    raw_groups: Final[Sequence[object]] = user_groups_raw
                    user_groups = [str(g) for g in raw_groups]
                elif isinstance(user_groups_raw, str):
                    user_groups = [g.strip() for g in user_groups_raw.split(",") if g.strip()]
                elif user_groups_raw is not None:
                    user_groups = [str(user_groups_raw)]

                if user_groups:
                    user_role = determine_role_from_groups(user_groups, role_mappings)
                    verbose_proxy_logger.debug(
                        "Determined role '%s' from access token groups '%s' using role_mappings", user_role, user_groups
                    )
                elif role_mappings.default_role:
                    user_role = role_mappings.default_role

            # Fallback: try GENERIC_USER_ROLE_ATTRIBUTE on the access token payload
            if user_role is None:
                generic_user_role_attribute_name: Final = os.getenv("GENERIC_USER_ROLE_ATTRIBUTE", "role")
                user_role_from_token: Final = get_nested_value(access_token_payload, generic_user_role_attribute_name)
                if user_role_from_token is not None:
                    user_role = get_litellm_user_role(user_role_from_token)
                    verbose_proxy_logger.debug(
                        "Extracted role '%s' from access token field '%s'", user_role, generic_user_role_attribute_name
                    )

            if user_role is not None:
                if isinstance(result, dict):
                    result["user_role"] = user_role
                else:
                    setattr(result, "user_role", user_role)
                verbose_proxy_logger.debug("Set user_role='%s' from JWT access token", user_role)

        return access_token_payload

    return None


def _decode_sso_token_claims(token: str | None) -> Mapping[str, object]:
    if not token:
        return MappingProxyType({})
    try:
        return MappingProxyType(
            _SSO_TOKEN_CLAIMS_ADAPTER.validate_python(jwt.decode(token, options={"verify_signature": False}))
        )
    except (jwt.exceptions.InvalidTokenError, ValidationError):
        verbose_proxy_logger.debug("SSO token is not a decodable JWT, skipping token claims")
        return MappingProxyType({})


def _merge_sso_token_claims(
    userinfo: Mapping[str, object],
    id_token: str | None,
    access_token: str | None,
) -> Mapping[str, object]:
    sources: Final = (userinfo, _decode_sso_token_claims(id_token), _decode_sso_token_claims(access_token))
    claim_names: Final = frozenset(key for source in sources for key in source)
    return MappingProxyType(
        {key: next((source[key] for source in sources if source.get(key) is not None), None) for key in claim_names}
    )


def _id_token_claims_for_unreadable_userinfo(
    id_token: str | None, userinfo_endpoint: str | None, error: json.JSONDecodeError
) -> Mapping[str, object]:
    claims: Final = _decode_sso_token_claims(id_token)
    if not claims:
        raise ProxyException(
            message=(
                f"SSO user info unavailable: userinfo endpoint {userinfo_endpoint} returned a non-JSON "
                "response and the token response had no decodable id_token"
            ),
            type=ProxyErrorTypes.auth_error,
            param="userinfo",
            code=status.HTTP_401_UNAUTHORIZED,
        )
    verbose_proxy_logger.warning(
        "Userinfo endpoint %s returned a non-JSON response (%s), falling back to id_token claims",
        userinfo_endpoint,
        error,
    )
    return claims


class _UserinfoFallbackCapableSSO(Protocol):
    @property
    def access_token(self) -> str | None: ...

    @property
    def id_token(self) -> str | None: ...

    async def verify_and_process(
        self,
        request: Request,
        *,
        params: dict[str, object] | None = None,  # mutable-ok: fastapi-sso verify_and_process requires dict params
        headers: dict[str, str] | None = None,  # mutable-ok: fastapi-sso verify_and_process requires dict headers
    ) -> CustomOpenID | None: ...


class _GenericSSOClient(_UserinfoFallbackCapableSSO, Protocol):
    @property
    def refresh_token(self) -> str | None: ...


async def _verify_generic_sso_or_fall_back_to_id_token(
    generic_sso: _UserinfoFallbackCapableSSO,
    request: Request,
    token_exchange_params: dict[str, object],  # mutable-ok: fastapi-sso verify_and_process requires dict params
    additional_headers: dict[str, str],  # mutable-ok: fastapi-sso verify_and_process requires dict headers
    userinfo_endpoint: str | None,
    response_convertor: Callable[[Mapping[str, object], object], CustomOpenID],
) -> CustomOpenID | None:
    try:
        return await generic_sso.verify_and_process(
            request,
            params=token_exchange_params,
            headers=additional_headers,
        )
    except json.JSONDecodeError as userinfo_error:
        if generic_sso.access_token is None:
            raise
        return response_convertor(
            _id_token_claims_for_unreadable_userinfo(generic_sso.id_token, userinfo_endpoint, userinfo_error),
            generic_sso,
        )


def _verified_generic_sso_tokens(generic_sso: _GenericSSOClient) -> tuple[str | None, SSOIdentityAssertion | None]:
    return generic_sso.access_token, assertion_from_sso_login(generic_sso.id_token, generic_sso.refresh_token)


class _SSOUserAdmissionError(ProxyException):
    pass


async def _iap_dashboard_login(request: Request, return_to: str | None) -> RedirectResponse:
    from litellm.proxy.auth.login_utils import encode_ui_session_jwt
    from litellm.proxy.proxy_server import (
        general_settings_view,
        master_key,
        premium_user,
        redis_usage_cache,
        sso_flow_cache,
    )

    identity: Final = await user_api_key_auth_builder(
        request=request,
        api_key="",
        azure_api_key_header=None,
        anthropic_api_key_header=None,
        google_ai_studio_api_key_header=None,
        azure_apim_header=None,
        request_data={},
        custom_litellm_key_header=None,
    )
    if not identity.jwt_claims or not identity.user_id or identity.user_role is None:
        raise HTTPException(status_code=403, detail="IAP sign-in requires a mapped LiteLLM user")
    _check_dashboard_email_domain(normalize_email(identity.user_email), require_email=True)
    settings: Final = general_settings_view()
    auth_header: Final = settings.get("litellm_key_header_name")
    if not isinstance(auth_header, str) or master_key is None:
        raise HTTPException(status_code=403, detail="IAP sign-in requires a configured assertion header")
    ui_mode: Final = settings.get("ui_access_mode")
    role: Final = identity.user_role.value
    admin_only: Final = isinstance(ui_mode, str) and check_is_admin_only_access(ui_mode)
    restricted_group: Final = (as_str_mapping(ui_mode) or {}).get("type") == "restricted_sso_group"
    if restricted_group or (admin_only and not has_admin_ui_access(role)):
        raise HTTPException(status_code=403, detail="IAP sign-in is not permitted by the dashboard access mode")
    RouteChecks.should_call_route("/sso/key/generate", identity, request)
    session: Final = ReturnedUITokenObject(
        user_id=identity.user_id,
        key=uuid.uuid4().hex,
        user_email=identity.user_email,
        user_role=role,
        login_method="iap",
        premium_user=premium_user,
        auth_header_name=auth_header,
        disabled_non_admin_personal_key_creation=get_disabled_non_admin_personal_key_creation(role),
        server_root_path=get_server_root_path(),
        password_reset_required=False,
    )
    jwt_token: Final = encode_ui_session_jwt(session, master_key)
    resumed: Final = await sso_return_to_redirect(
        return_to=return_to if return_to is not None else read_return_to_cookie(request),
        jwt_token=jwt_token,
        redis_usage_cache=redis_usage_cache,
        sso_flow_cache=sso_flow_cache,
        request=request,
    )
    response: Final = resumed or _dashboard_redirect_response(
        request, jwt_token, f"{get_browser_redirect_url(str(request.base_url)).rstrip('/')}/ui?login=success"
    )
    response.headers["Cache-Control"] = "no-store"
    return response


@router.get("/sso/key/generate", tags=["experimental"], include_in_schema=False)
async def google_login(
    request: Request,
    source: str | None = None,
    key: str | None = None,
    existing_key: str | None = None,
    return_to: str | None = None,
    user_code: str | None = None,
):
    """
    Create Proxy API Keys using Google Workspace SSO. Requires setting PROXY_BASE_URL in .env
    PROXY_BASE_URL should be the your deployed proxy endpoint, e.g. PROXY_BASE_URL="https://litellm-production-7002.up.railway.app/"
    Example:
    """
    from litellm.proxy.proxy_server import (
        cli_sso_session_cache,
        general_settings_view,
        prisma_client,
        saml_sso_cache,
        user_custom_ui_sso_sign_in_handler,
    )

    microsoft_client_id: Final = os.getenv("MICROSOFT_CLIENT_ID", None)
    google_client_id: Final = os.getenv("GOOGLE_CLIENT_ID", None)
    generic_client_id: Final = os.getenv("GENERIC_CLIENT_ID", None)

    ####### Check if UI is disabled #######
    admin_ui_is_disabled: Final = is_admin_ui_disabled()
    is_cli_sso_login: Final = source == LITELLM_CLI_SOURCE_IDENTIFIER
    if admin_ui_is_disabled and not is_cli_sso_login:
        return admin_ui_disabled()

    ####### Detect DB + MASTER KEY in .env #######
    missing_env_vars: Final = show_missing_vars_in_env()
    if missing_env_vars is not None:
        return missing_env_vars

    allow_iap_login: Final = not is_cli_sso_login and user_custom_ui_sso_sign_in_handler is None
    if (
        allow_iap_login
        and request.cookies.get(SSO_FALLBACK_COOKIE) != "1"
        and has_iap_jwt(request, general_settings_view())
    ):
        return await _iap_dashboard_login(request, return_to)

    # get url from request - always use regular callback, but set state for CLI
    redirect_url: Final = SSOAuthenticationHandler.get_redirect_url_for_sso(
        request=request,
        sso_callback_route="sso/callback",
    )

    cli_flow: Final[Mapping[str, object] | None] = (
        _get_cli_sso_flow_or_raise(login_id=key, cache=cli_sso_session_cache) if is_cli_sso_login else None
    )
    prefill_user_code: Final = (
        user_code if _cli_sso_verification_uri_complete_enabled() and _is_valid_cli_sso_user_code(user_code) else None
    )

    # Store CLI login handle in state for OAuth flow
    cli_state: Final[str | None] = SSOAuthenticationHandler.get_cli_state(
        source=source,
        key=key,
        user_code=prefill_user_code,
    )

    # check if user defined a custom auth sso sign in handler, if yes, use it
    if user_custom_ui_sso_sign_in_handler is not None:
        if is_cli_sso_login:
            return await cli_sso_callback(
                request=request,
                key=key,
                result=await _custom_ui_sso_openid(request, user_custom_ui_sso_sign_in_handler),
                prefill_user_code=prefill_user_code,
            )
        try:
            from litellm_enterprise.proxy.auth.custom_sso_handler import (
                EnterpriseCustomSSOHandler,
            )

            return await EnterpriseCustomSSOHandler.handle_custom_ui_sso_sign_in(
                request=request,
            )
        except ImportError:
            raise ValueError(
                "Enterprise features are not available. Custom UI SSO sign-in requires LiteLLM Enterprise."
            )

    from litellm.proxy.mcp_server.byok_oauth_endpoints import live_browser_session_key

    base_url: Final = get_browser_redirect_url(str(request.base_url)).rstrip("/")
    resumable: Final = return_to is not None and not is_cli_sso_login
    resumable_session: Final = await live_browser_session_key(request) if resumable else None
    if resumable_session is not None and resumable_session[0] == resumable_session[1].user_id:
        resume_response: Final = _login_form_redirect(f"{base_url}/login/resume", clear_session=False)
        _persist_return_to_cookie(resume_response, return_to, request)
        return resume_response

    if (
        microsoft_client_id is None
        and google_client_id is None
        and generic_client_id is None
        and SAMLAuthHandler.is_saml_configured()
    ):
        verbose_proxy_logger.info("Redirecting to SAML SSO login")
        return await SAMLAuthHandler.build_login_redirect(
            request=request,
            cache=saml_sso_cache,
            relay_state=cli_state or _dashboard_saml_relay_state(return_to),
        )

    # Check if we should use SSO handler
    if (
        SSOAuthenticationHandler.should_use_sso_handler(
            microsoft_client_id=microsoft_client_id,
            google_client_id=google_client_id,
            generic_client_id=generic_client_id,
        )
        is True
    ):
        verbose_proxy_logger.info("Redirecting to SSO login for %s", redirect_url)
        sso_redirect: Final = await SSOAuthenticationHandler.get_sso_login_redirect(
            redirect_url=redirect_url,
            microsoft_client_id=microsoft_client_id,
            google_client_id=google_client_id,
            generic_client_id=generic_client_id,
            state=cli_state,
            request=request,
        )
        if sso_redirect is not None:
            _persist_return_to_cookie(sso_redirect, return_to, request)
        return sso_redirect

    if admin_ui_is_disabled:
        return admin_ui_disabled()

    session: Final = resumable_session if resumable else await live_browser_session_key(request)
    cli_login: Final = (key, cli_flow) if key is not None and cli_flow is not None else None
    if cli_login is not None and session is not None and prisma_client is not None:
        return await _complete_cli_sso_from_browser_session(
            request=request,
            key=cli_login[0],
            flow=cli_login[1],
            session_key=session[1],
            prefill_user_code=prefill_user_code,
            prisma_client=prisma_client,
            cli_sso_session_cache=cli_sso_session_cache,
        )
    if cli_login is not None:
        cli_return_path: Final = _cli_sso_sign_in_return_path(
            request=request, key=cli_login[0], prefill_user_code=prefill_user_code
        )
        return _login_form_redirect(
            f"{base_url}/ui/login?{urlencode({'redirect_to': cli_return_path})}", clear_session=session is None
        )
    login_response: Final = _login_form_redirect(
        f"{base_url}/ui/login", clear_session=return_to is not None and session is None
    )
    _persist_return_to_cookie(login_response, return_to, request)
    return login_response


def _login_form_redirect(url: str, *, clear_session: bool) -> RedirectResponse:
    response: Final = RedirectResponse(url=url, status_code=303)
    if clear_session:
        response.delete_cookie("token")
        response.delete_cookie("token", path=f"{get_server_root_path().rstrip('/')}/ui")
    return response


def _cli_sso_sign_in_return_path(*, request: Request, key: str, prefill_user_code: str | None) -> str:
    sign_in_url: Final = get_custom_url(request_base_url=str(request.base_url), route="sso/key/generate")
    query: Final = {"source": LITELLM_CLI_SOURCE_IDENTIFIER, "key": key}
    user_code_query: Final = {} if prefill_user_code is None else {"user_code": prefill_user_code}
    return f"{urlparse(sign_in_url).path}?{urlencode({**query, **user_code_query})}"


async def _custom_ui_sso_openid(request: Request, handler: object) -> object:
    from litellm.proxy.auth.trusted_proxy_utils import require_trusted_proxy_request
    from litellm.proxy.proxy_server import premium_user

    if premium_user is not True:
        raise HTTPException(status_code=403, detail=CommonProxyErrors.not_premium_user.value)
    if not isinstance(handler, _CustomUISSOSignInHandler):
        raise HTTPException(
            status_code=500,
            detail="custom_ui_sso_sign_in_handler must define handle_custom_ui_sso_sign_in(request)",
        )
    require_trusted_proxy_request(request=request, feature_name="Custom UI SSO")
    return await handler.handle_custom_ui_sso_sign_in(request=request)


def generic_response_convertor(
    response: Mapping[str, object],
    jwt_handler: ClaimReading,
    sso_jwt_handler: ClaimReading | None = None,
    role_mappings: Optional["RoleMappings"] = None,
    team_mappings: Optional["TeamMappings"] = None,
    jwt_auth_enabled: bool = False,
) -> CustomOpenID:
    generic_user_id_attribute_name: Final = os.getenv("GENERIC_USER_ID_ATTRIBUTE", "preferred_username")
    generic_user_display_name_attribute_name: Final = os.getenv("GENERIC_USER_DISPLAY_NAME_ATTRIBUTE", "sub")
    generic_user_email_attribute_name: Final = os.getenv("GENERIC_USER_EMAIL_ATTRIBUTE", "email")

    generic_user_first_name_attribute_name: Final = os.getenv("GENERIC_USER_FIRST_NAME_ATTRIBUTE", "first_name")
    generic_user_last_name_attribute_name: Final = os.getenv("GENERIC_USER_LAST_NAME_ATTRIBUTE", "last_name")

    generic_provider_attribute_name: Final = os.getenv("GENERIC_USER_PROVIDER_ATTRIBUTE", "provider")

    generic_user_role_attribute_name: Final = os.getenv("GENERIC_USER_ROLE_ATTRIBUTE", "role")

    generic_user_extra_attributes: Final = os.getenv("GENERIC_USER_EXTRA_ATTRIBUTES", None)

    verbose_proxy_logger.debug(
        " generic_user_id_attribute_name: %s\n generic_user_email_attribute_name: %s",
        generic_user_id_attribute_name,
        generic_user_email_attribute_name,
    )

    token: Final = cast(dict[str, object], response)  # cast-ok: the IdP userinfo JSON object fastapi-sso hands back
    all_teams: Final = list[str]()
    if sso_jwt_handler is not None:
        team_ids = sso_jwt_handler.get_all_jwt_team_ids(token)
        all_teams.extend(team_ids)

    if team_mappings is not None and team_mappings.team_ids_jwt_field is not None:
        team_ids_from_db_mapping: Final[list[str] | None] = get_nested_value(
            data=token,
            key_path=team_mappings.team_ids_jwt_field,
            default=[],
        )
        if team_ids_from_db_mapping:
            all_teams.extend(team_ids_from_db_mapping)
            verbose_proxy_logger.debug(
                "Loaded team_ids from DB team_mappings.team_ids_jwt_field='%s': %s",
                team_mappings.team_ids_jwt_field,
                team_ids_from_db_mapping,
            )
    else:
        team_ids = jwt_handler.get_all_jwt_team_ids(token)
        all_teams.extend(team_ids)
    team_id_jwt_field: Final = jwt_handler.litellm_jwtauth.team_id_jwt_field
    upsert_candidate: Final[object] = (
        get_nested_value(data=token, key_path=team_id_jwt_field)
        if jwt_auth_enabled and jwt_handler.litellm_jwtauth.team_id_upsert and team_id_jwt_field is not None
        else None
    )
    team_id_to_upsert: Final = (
        upsert_candidate if isinstance(upsert_candidate, str) and upsert_candidate.strip() else None
    )

    # Determine user role based on role_mappings if available
    # Only apply role_mappings for GENERIC SSO provider
    user_role: LitellmUserRoles | None = None

    if role_mappings is not None and role_mappings.provider.lower() in [
        "generic",
        "okta",
    ]:
        # Use role_mappings to determine role from groups
        group_claim: Final = role_mappings.group_claim
        user_groups_raw: Final[object] = get_nested_value(response, group_claim)

        # Handle different formats: could be a list, string (comma-separated), or single value
        user_groups: list[str] = []
        if isinstance(user_groups_raw, list):
            raw_groups: Final[Sequence[object]] = user_groups_raw
            user_groups = [str(g) for g in raw_groups]
        elif isinstance(user_groups_raw, str):
            # Handle comma-separated string
            user_groups = [g.strip() for g in user_groups_raw.split(",") if g.strip()]
        elif user_groups_raw is not None:
            # Single value
            user_groups = [str(user_groups_raw)]

        if user_groups:
            user_role = determine_role_from_groups(user_groups, role_mappings)
            verbose_proxy_logger.debug(
                "Determined role '%s' from groups '%s' using role_mappings",
                user_role.value if user_role else None,
                user_groups,
            )
        else:
            # No groups found, use default_role
            user_role = role_mappings.default_role
            verbose_proxy_logger.debug(
                "No groups found in '%s', using default_role: %s", group_claim, role_mappings.default_role
            )

    # Fallback to existing logic if role_mappings not used
    if user_role is None:
        user_role_from_sso: Final = get_nested_value(response, generic_user_role_attribute_name)
        if user_role_from_sso is not None:
            role: Final = get_litellm_user_role(user_role_from_sso)
            if role is not None:
                user_role = role
                verbose_proxy_logger.debug(
                    "Found valid LitellmUserRoles '%s' from SSO attribute '%s'",
                    role.value,
                    generic_user_role_attribute_name,
                )

    # Build extra_fields dict from GENERIC_USER_EXTRA_ATTRIBUTES if specified
    extra_fields: dict[str, object] | None = None
    if generic_user_extra_attributes:
        extra_fields = {}
        for attr_name in generic_user_extra_attributes.split(","):
            attr_name = attr_name.strip()
            extra_fields[attr_name] = get_nested_value(response, attr_name)

    return GenericOpenID(
        id=get_nested_value(response, generic_user_id_attribute_name),
        display_name=get_nested_value(response, generic_user_display_name_attribute_name),
        email=normalize_email(get_nested_value(response, generic_user_email_attribute_name)),
        first_name=get_nested_value(response, generic_user_first_name_attribute_name),
        last_name=get_nested_value(response, generic_user_last_name_attribute_name),
        provider=get_nested_value(response, generic_provider_attribute_name),
        team_ids=all_teams,
        team_id_to_upsert=team_id_to_upsert,
        user_role=user_role,
        extra_fields=extra_fields,
        email_verified=read_email_verified(token.get("email_verified")),
    )


def _setup_generic_sso_env_vars(
    generic_client_id: str, redirect_url: str
) -> tuple[str, list[str], str, str, str, bool]:
    """Setup and validate Generic SSO environment variables."""
    generic_client_secret: Final = os.getenv("GENERIC_CLIENT_SECRET", None)
    generic_scope: Final = os.getenv("GENERIC_SCOPE", "openid email profile").split(" ")
    generic_authorization_endpoint: Final = os.getenv("GENERIC_AUTHORIZATION_ENDPOINT", None)
    generic_token_endpoint: Final = os.getenv("GENERIC_TOKEN_ENDPOINT", None)
    generic_userinfo_endpoint: Final = os.getenv("GENERIC_USERINFO_ENDPOINT", None)
    generic_include_client_id: Final = os.getenv("GENERIC_INCLUDE_CLIENT_ID", "false").lower() == "true"

    # Validate required environment variables
    if generic_client_secret is None:
        raise ProxyException(
            message="GENERIC_CLIENT_SECRET not set. Set it in .env file",
            type=ProxyErrorTypes.auth_error,
            param="GENERIC_CLIENT_SECRET",
            code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        )
    if generic_authorization_endpoint is None:
        raise ProxyException(
            message="GENERIC_AUTHORIZATION_ENDPOINT not set. Set it in .env file",
            type=ProxyErrorTypes.auth_error,
            param="GENERIC_AUTHORIZATION_ENDPOINT",
            code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        )
    if generic_token_endpoint is None:
        raise ProxyException(
            message="GENERIC_TOKEN_ENDPOINT not set. Set it in .env file",
            type=ProxyErrorTypes.auth_error,
            param="GENERIC_TOKEN_ENDPOINT",
            code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        )
    if generic_userinfo_endpoint is None:
        raise ProxyException(
            message="GENERIC_USERINFO_ENDPOINT not set. Set it in .env file",
            type=ProxyErrorTypes.auth_error,
            param="GENERIC_USERINFO_ENDPOINT",
            code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        )

    verbose_proxy_logger.debug(
        "authorization_endpoint: %s\ntoken_endpoint: %s\nuserinfo_endpoint: %s",
        generic_authorization_endpoint,
        generic_token_endpoint,
        generic_userinfo_endpoint,
    )
    verbose_proxy_logger.debug("GENERIC_REDIRECT_URI: %s\nGENERIC_CLIENT_ID: %s\n", redirect_url, generic_client_id)

    return (
        generic_client_secret,
        generic_scope,
        generic_authorization_endpoint,
        generic_token_endpoint,
        generic_userinfo_endpoint,
        generic_include_client_id,
    )


async def _setup_team_mappings() -> Optional["TeamMappings"]:
    """Setup team mappings from SSO database settings."""
    from litellm.types.proxy.management_endpoints.ui_sso import TeamMappings

    team_mappings: TeamMappings | None = None
    try:
        from litellm.proxy.utils import get_prisma_client_or_throw

        prisma_client: Final = get_prisma_client_or_throw("Prisma client is None, connect a database to your proxy")

        sso_db_record: Final = await _sso_config_db(SSOConfigRepository(prisma_client)).find_unique(
            where={"id": "sso_config"}
        )

        if sso_db_record and sso_db_record.sso_settings:
            sso_settings_dict: Final = dict(sso_db_record.sso_settings)
            team_mappings_data: Final = sso_settings_dict.get("team_mappings")

            if team_mappings_data:
                if isinstance(team_mappings_data, dict):
                    team_mappings = TeamMappings(**team_mappings_data)
                elif isinstance(team_mappings_data, TeamMappings):
                    team_mappings = team_mappings_data

                if team_mappings and team_mappings.team_ids_jwt_field:
                    verbose_proxy_logger.debug(
                        "Loaded team_mappings with team_ids_jwt_field: '%s'", team_mappings.team_ids_jwt_field
                    )
    except Exception as e:
        verbose_proxy_logger.debug(
            "Could not load team_mappings from database: %s. Continuing with config-based team mapping.", e
        )

    return team_mappings


async def _setup_role_mappings() -> Optional["RoleMappings"]:
    """Setup role mappings from SSO database settings."""
    role_mappings: RoleMappings | None = None
    try:
        from litellm.proxy.utils import get_prisma_client_or_throw

        prisma_client: Final = get_prisma_client_or_throw("Prisma client is None, connect a database to your proxy")

        sso_db_record: Final = await _sso_config_db(SSOConfigRepository(prisma_client)).find_unique(
            where={"id": "sso_config"}
        )

        if sso_db_record and sso_db_record.sso_settings:
            sso_settings_dict: Final = dict(sso_db_record.sso_settings)
            role_mappings_data = sso_settings_dict.get("role_mappings")

            if role_mappings_data:
                if isinstance(role_mappings_data, dict):
                    role_mappings = RoleMappings(**role_mappings_data)
                elif isinstance(role_mappings_data, RoleMappings):
                    role_mappings = role_mappings_data

                if role_mappings:
                    verbose_proxy_logger.debug("Loaded role_mappings for provider '%s'", role_mappings.provider)
    except Exception as e:
        verbose_proxy_logger.debug(
            "Could not load role_mappings from database: %s. Continuing with existing role logic.", e
        )

    generic_role_mappings: Final = os.getenv("GENERIC_ROLE_MAPPINGS_ROLES", None)
    generic_role_mappings_group_claim: Final = os.getenv("GENERIC_ROLE_MAPPINGS_GROUP_CLAIM", None)
    generic_role_mappings_default_role: Final = os.getenv("GENERIC_ROLE_MAPPINGS_DEFAULT_ROLE", None)
    if generic_role_mappings is not None:
        verbose_proxy_logger.debug("Found role_mappings for generic provider in environment variables")
        import ast

        try:
            generic_user_role_mappings_data: Final = as_str_mapping(
                _DECODED_JSON.validate_python(ast.literal_eval(generic_role_mappings))
            )
            if generic_user_role_mappings_data is not None:
                role_mappings_data = {
                    "provider": "generic",
                    "group_claim": generic_role_mappings_group_claim,
                    "default_role": generic_role_mappings_default_role,
                    "roles": generic_user_role_mappings_data,
                }

                role_mappings = RoleMappings(**role_mappings_data)
                verbose_proxy_logger.debug(
                    "Loaded role_mappings from environments for provider '%s'.", role_mappings.provider
                )
                return role_mappings
        except TypeError as e:
            verbose_proxy_logger.warning(
                "Error decoding role mappings from environment variables: %s. Continuing with existing role logic.", e
            )
    return role_mappings


def _parse_generic_sso_headers() -> dict[str, str]:
    """Parse comma-separated GENERIC_SSO_HEADERS env var into a dict."""
    raw: Final = os.getenv("GENERIC_SSO_HEADERS", None)
    if raw is None:
        return {}
    result: Final[dict[str, str]] = {}
    for header in raw.split(","):
        header = header.strip()
        if header:
            key, value = header.split("=")
            result[key] = value
    return result


def _handle_generic_sso_error(
    e: Exception,
    generic_authorization_endpoint: str | None,
    generic_token_endpoint: str | None,
    additional_headers: object,
) -> NoReturn:
    """Handle errors from generic SSO verify_and_process. Always re-raises."""
    error_message: Final = str(e)

    # Surface a helpful PKCE misconfiguration hint only when:
    # 1. The error mentions PKCE/code verifier, AND
    # 2. PKCE is not currently configured (GENERIC_CLIENT_USE_PKCE != true)
    pkce_configured: Final = os.getenv("GENERIC_CLIENT_USE_PKCE", "false").lower() == "true"
    if not pkce_configured and ("PKCE" in error_message or "code verifier" in error_message.lower()):
        is_okta: Final = (generic_authorization_endpoint and "okta" in generic_authorization_endpoint.lower()) or (
            generic_token_endpoint and "okta" in generic_token_endpoint.lower()
        )
        provider_name: Final = "Okta" if is_okta else "Your OAuth provider"

        detailed_message = (
            f"SSO authentication failed: {provider_name} requires PKCE (Proof Key for Code Exchange) "
            f"but it's not enabled in your LiteLLM configuration.\n\n"
            f"SOLUTION: Add this environment variable and restart your proxy:\n"
            f"  GENERIC_CLIENT_USE_PKCE=true\n\n"
        )
        if is_okta:
            detailed_message += (
                "For AWS ECS: Add the environment variable to your task definition.\n"
                "For Docker: Add -e GENERIC_CLIENT_USE_PKCE=true to your docker run command.\n"
                "For .env file: Add GENERIC_CLIENT_USE_PKCE=true to your .env file.\n\n"
            )
        detailed_message += f"Original error: {error_message}"

        raise ProxyException(
            message=detailed_message,
            type=ProxyErrorTypes.auth_error,
            param="GENERIC_CLIENT_USE_PKCE",
            code=status.HTTP_401_UNAUTHORIZED,
        )

    if isinstance(e, ProxyException):
        verbose_proxy_logger.error(
            "SSO authentication failed: %s. Passed in headers: %s",
            e,
            additional_headers,
        )
    else:
        verbose_proxy_logger.exception(
            "Error verifying and processing generic SSO: %s. Passed in headers: %s",
            e,
            additional_headers,
        )
    raise e


async def get_generic_sso_response(
    request: Request,
    jwt_handler: ClaimReading,
    sso_jwt_handler: ClaimReading | None,  # sso specific jwt handler - used for restricted sso group access control
    generic_client_id: str,
    redirect_url: str,
) -> tuple[
    OpenID | dict, dict[str, object] | None, dict[str, object] | None, SSOIdentityAssertion | None
]:  # (result, received_response, access_token_payload, sso_assertion)
    # make generic sso provider
    from fastapi_sso.sso.base import DiscoveryDocument

    from litellm.proxy import proxy_server

    received_response: dict[str, object] | None = None
    sso_assertion: SSOIdentityAssertion | None = None

    # Setup environment variables
    (
        generic_client_secret,
        generic_scope,
        generic_authorization_endpoint,
        generic_token_endpoint,
        generic_userinfo_endpoint,
        generic_include_client_id,
    ) = _setup_generic_sso_env_vars(generic_client_id, redirect_url)

    discovery: Final = DiscoveryDocument(
        authorization_endpoint=generic_authorization_endpoint,
        token_endpoint=generic_token_endpoint,
        userinfo_endpoint=generic_userinfo_endpoint,
    )

    role_mappings: Final = await _setup_role_mappings()
    team_mappings: Final = await _setup_team_mappings()
    generic_include_token_claims: Final = os.getenv("GENERIC_INCLUDE_TOKEN_CLAIMS", "false").lower() == "true"

    def response_convertor(response: Mapping[str, object], httpx_session: object) -> CustomOpenID:
        nonlocal received_response  # return for user debugging
        response_id_token: Final = response.get("id_token")
        response_access_token: Final = response.get("access_token")
        id_token: Final = (
            response_id_token if isinstance(response_id_token, str) and response_id_token else generic_sso.id_token
        )
        access_token: Final = (
            response_access_token
            if isinstance(response_access_token, str) and response_access_token
            else generic_sso.access_token
        )
        claims: Final = (
            _merge_sso_token_claims(
                userinfo=response,
                id_token=id_token,
                access_token=access_token,
            )
            if generic_include_token_claims
            else response
        )
        received_response = {key: value for key, value in claims.items() if key not in _OAUTH_TOKEN_FIELDS}
        return generic_response_convertor(
            response=claims,
            jwt_handler=jwt_handler,
            sso_jwt_handler=sso_jwt_handler,
            role_mappings=role_mappings,
            team_mappings=team_mappings,
            jwt_auth_enabled=proxy_server.general_settings.get("enable_jwt_auth", False) is True,
        )

    SSOProvider: Final = create_generic_sso_provider(
        name="oidc",
        discovery_document=discovery,
        response_convertor=response_convertor,
    )
    generic_sso: Final[_GenericSSOClient] = SSOProvider(
        client_id=generic_client_id,
        client_secret=generic_client_secret,
        redirect_uri=redirect_url,
        allow_insecure_http=True,
        scope=generic_scope,
    )
    verbose_proxy_logger.debug("calling generic_sso.verify_and_process")
    additional_generic_sso_headers_dict: Final = _parse_generic_sso_headers()

    code_verifier: str | None = None  # assigned inside try; initialized for type tracking
    access_token_payload: dict[str, object] | None = None  # decoded JWT access token claims

    try:
        token_exchange_params: Final = await SSOAuthenticationHandler.prepare_token_exchange_parameters(
            request=request,
            generic_include_client_id=generic_include_client_id,
        )

        # Extract code_verifier (and the cache key for deferred deletion) before calling fastapi-sso
        code_verifier = token_exchange_params.pop("code_verifier", None)
        pkce_cache_key: Final = token_exchange_params.pop("_pkce_cache_key", None)

        # Get authorization code from query params (only used in the PKCE path below;
        # the non-PKCE path delegates to verify_and_process which handles OAuth error
        # callbacks — user-denied, CSRF mismatch — internally).
        authorization_code: Final = request.query_params.get("code")

        if code_verifier:
            # State-to-session-cookie binding.  The non-PKCE branch below
            # delegates to fastapi-sso's ``verify_and_process``, which
            # performs its own session-cookie check.  The PKCE branch
            # bypasses that helper, so we validate the URL ``state``
            # against the ``litellm_oauth_state`` cookie set on the
            # redirect response — without this an attacker can pre-mint
            # a state + cached PKCE verifier and hijack a victim's auth
            # code (Login-CSRF / token theft).
            url_state: Final = request.query_params.get("state")
            cookie_state: Final = request.cookies.get("litellm_oauth_state")
            if not url_state or not cookie_state or not secrets.compare_digest(url_state, cookie_state):
                raise ProxyException(
                    message=("Invalid OAuth state parameter — does not match the browser-bound state cookie."),
                    type=ProxyErrorTypes.auth_error,
                    param="state",
                    code=status.HTTP_400_BAD_REQUEST,
                )
            if not authorization_code:
                raise ProxyException(
                    message="Missing authorization code in callback",
                    type=ProxyErrorTypes.auth_error,
                    param="code",
                    code=status.HTTP_400_BAD_REQUEST,
                )
            if not generic_client_id:
                raise ProxyException(
                    message="GENERIC_CLIENT_ID must be set when PKCE is enabled",
                    type=ProxyErrorTypes.auth_error,
                    param="GENERIC_CLIENT_ID",
                    code=status.HTTP_401_UNAUTHORIZED,
                )
            if not generic_token_endpoint:
                raise ProxyException(
                    message="GENERIC_TOKEN_ENDPOINT must be set when PKCE is enabled",
                    type=ProxyErrorTypes.auth_error,
                    param="GENERIC_TOKEN_ENDPOINT",
                    code=status.HTTP_401_UNAUTHORIZED,
                )
            # All guards above raise, so authorization_code is a non-empty str here.
            # Use an explicit type guard rather than assert (assert is a no-op with -O).
            if not isinstance(authorization_code, str):
                raise ProxyException(
                    message="Missing authorization code in callback",
                    type=ProxyErrorTypes.auth_error,
                    param="code",
                    code=status.HTTP_400_BAD_REQUEST,
                )
            combined_response: Final = await SSOAuthenticationHandler.pkce_token_exchange(
                authorization_code=authorization_code,
                code_verifier=code_verifier,
                client_id=generic_client_id,
                client_secret=generic_client_secret,
                token_endpoint=generic_token_endpoint,
                userinfo_endpoint=generic_userinfo_endpoint,
                include_client_id=generic_include_client_id,
                redirect_url=redirect_url,
                additional_headers=additional_generic_sso_headers_dict,
            )
            # Pass the full response so custom response_convertor implementations
            # can access all fields (including id_token for claim extraction).
            result = response_convertor(combined_response, generic_sso)
            sso_assertion = assertion_from_sso_login(
                combined_response.get("id_token"), combined_response.get("refresh_token")
            )
            # In the PKCE path verify_and_process is skipped, so generic_sso.access_token
            # is never set. Read the token directly from the exchange response instead so
            # process_sso_jwt_access_token can extract JWT-embedded roles/teams.
            access_token_str: str | None = combined_response.get("access_token")
        else:
            result = await _verify_generic_sso_or_fall_back_to_id_token(
                generic_sso=generic_sso,
                request=request,
                token_exchange_params=token_exchange_params,
                additional_headers=additional_generic_sso_headers_dict,
                userinfo_endpoint=generic_userinfo_endpoint,
                response_convertor=response_convertor,
            )
            access_token_str, sso_assertion = _verified_generic_sso_tokens(generic_sso)

        access_token_payload = process_sso_jwt_access_token(
            access_token_str, sso_jwt_handler, result, role_mappings=role_mappings
        )
        # Delete the single-use PKCE verifier only after all downstream processing
        # (response_convertor and process_sso_jwt_access_token) has completed
        # successfully.  Deleting earlier would consume the verifier on a transient
        # failure, forcing the user to restart the entire OAuth flow from scratch.
        if pkce_cache_key:
            await SSOAuthenticationHandler.delete_pkce_verifier(pkce_cache_key)

    except Exception as e:
        _handle_generic_sso_error(
            e,
            generic_authorization_endpoint,
            generic_token_endpoint,
            additional_generic_sso_headers_dict,
        )
    verbose_proxy_logger.debug("generic result: %s", result)
    return result or {}, received_response, access_token_payload, sso_assertion


RetentionCheck: TypeAlias = Callable[[], Awaitable[bool]]


async def warn_if_id_jag_assertion_uncaptured(
    assertion: SSOIdentityAssertion | None, *, retention_enabled: RetentionCheck | None = None
) -> None:
    """Say, at the one moment it is knowable, that this login gave an ``oauth2_id_jag`` server
    nothing to spend. Without it the operator only ever sees the per-request failure, which cannot
    tell a user who has never signed in from a provider that will never capture. Kept strictly
    diagnostic: a store outage is swallowed, since a login must not fail over a log line."""
    if assertion is not None:
        return
    try:
        check: Final = retention_enabled if retention_enabled is not None else ema_assertion_retention_enabled
        if not await check():
            return
    except Exception as exc:  # noqa: BLE001  # diagnostics must never break the login
        verbose_proxy_logger.debug("Could not check for oauth2_id_jag MCP servers after SSO login: %s", exc)
        return
    gap: Final = id_jag_assertion_capture_gap()
    verbose_proxy_logger.warning(
        "SSO login captured no IdP identity assertion while an oauth2_id_jag MCP server is registered: %s",
        gap if gap is not None else "the identity provider's token response carried no usable id_token",
    )


async def login_asks_for_refresh_token(retention_enabled: RetentionCheck | None = None) -> bool:
    """A refresh token is only issued when the authorization request asks for one, and asking costs the
    user an offline-access consent, so the Google and Microsoft logins ask only while an ``oauth2_id_jag``
    server exists whose assertion the refresher would renew. A store outage answers no: a login must not
    fail over a renewal that is only an optimisation on top of signing in again."""
    try:
        check: Final = retention_enabled if retention_enabled is not None else ema_assertion_retention_enabled
        return await check()
    except Exception as exc:  # noqa: BLE001  # the login must not fail over the renewal gate
        verbose_proxy_logger.debug("Could not check for oauth2_id_jag MCP servers before SSO login: %s", exc)
        return False


async def warn_if_id_jag_capture_gap(*, retention_enabled: RetentionCheck | None = None) -> None:
    gap: Final = id_jag_assertion_capture_gap()
    if gap is None:
        return
    try:
        check: Final = retention_enabled if retention_enabled is not None else ema_assertion_retention_enabled
        if not await check():
            return
    except Exception as exc:  # noqa: BLE001  # diagnostics must never break the page they annotate
        verbose_proxy_logger.debug("Could not check for oauth2_id_jag MCP servers: %s", exc)
        return
    verbose_proxy_logger.warning("SSO debug callback ran with an oauth2_id_jag capture gap: %s", gap)


async def create_team_member_add_task(team_id: str, user_info: NewUserResponse | LiteLLM_UserTable):
    """Create a task for adding a member to a team."""
    try:
        member: Final = Member(user_id=user_info.user_id, role="user")
        team_member_add_request: Final = TeamMemberAddRequest(
            member=member,
            team_id=team_id,
        )
        return await team_member_add(
            data=team_member_add_request,
            user_api_key_dict=UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN),
        )
    except Exception as e:
        verbose_proxy_logger.debug("[Non-Blocking] Error trying to add sso user to db: %s", e)


async def find_existing_team_ids(team_ids: Sequence[str]) -> frozenset[str] | None:
    from litellm.proxy.proxy_server import prisma_client

    if prisma_client is None:
        return None
    try:
        rows: Final = await find_many_in(TeamRepository(prisma_client, use_writer=True).table, "team_id", team_ids)
    except Exception as e:
        verbose_proxy_logger.debug("[Non-Blocking] Error looking up SSO teams: %s", e)
        return None
    return frozenset(row.team_id for row in rows)


async def create_sso_team(team_id: str) -> None:
    """Create the ``team_id_jwt_field`` team on UI SSO login the way the API JWT path does under ``team_id_upsert``."""
    from litellm.proxy.proxy_server import prisma_client, user_api_key_cache

    if prisma_client is None:
        return
    await get_team_object(
        team_id=team_id,
        prisma_client=prisma_client,
        user_api_key_cache=user_api_key_cache,
        check_db_only=True,
        team_id_upsert=True,
    )


async def _create_sso_team_or_warn(team_id: str, create_team: Callable[[str], Awaitable[object]]) -> None:
    """A concurrent login may create the team first, so a failed create is not fatal: the join still runs."""
    try:
        await create_team(team_id)
    except Exception as e:  # noqa: BLE001  # fail-safe: a failed team create must not fail the login or skip the join
        verbose_proxy_logger.warning("SSO login could not create team %s, trying to join it anyway: %s", team_id, e)


async def add_missing_team_member(
    user_info: NewUserResponse | LiteLLM_UserTable,
    sso_teams: Sequence[str],
    *,
    add_team_member: Callable[
        [str, NewUserResponse | LiteLLM_UserTable], Awaitable[object]
    ] = create_team_member_add_task,
    existing_team_ids: Callable[[Sequence[str]], Awaitable[frozenset[str] | None]] = find_existing_team_ids,
    team_id_to_upsert: str | None = None,
    create_team: Callable[[str], Awaitable[object]] = create_sso_team,
) -> None:
    """
    - Get missing teams (diff b/w user_info.team_ids and sso_teams)
    - Drop the IdP groups that are not teams with one lookup, since group claims often carry many of them
    - Join the ``team_id_to_upsert`` team too, creating it when it is missing (``team_id_upsert``), the way the API JWT path does;
      it stays out of ``result.team_ids`` so restricted_sso_group and the access-token group fallback see only the claimed groups
    - Add missing user to missing teams, one at a time in sso_teams order, so user.teams keeps the claim's order
    """
    held_teams: Final = frozenset(user_info.teams or ())
    claimed_teams: Final = sso_teams if team_id_to_upsert is None else (*sso_teams, team_id_to_upsert)
    missing_teams: Final = tuple(team_id for team_id in dict.fromkeys(claimed_teams) if team_id not in held_teams)
    if not missing_teams:
        return
    existing: Final = await existing_team_ids(missing_teams)
    skipped_teams: Final = (
        ()
        if existing is None
        else tuple(team_id for team_id in missing_teams if team_id not in existing and team_id != team_id_to_upsert)
    )
    if skipped_teams:
        verbose_proxy_logger.warning(
            "SSO login for user %s skipped IdP groups with no matching LiteLLM team: %s",
            user_info.user_id,
            skipped_teams,
        )
    teams_to_add: Final = (
        missing_teams
        if existing is None
        else tuple(team_id for team_id in missing_teams if team_id in existing or team_id == team_id_to_upsert)
    )
    for team_id in teams_to_add:
        if team_id == team_id_to_upsert and (existing is None or team_id not in existing):
            await _create_sso_team_or_warn(team_id, create_team)
        await add_team_member(team_id, user_info)


def get_disabled_non_admin_personal_key_creation(user_role: str | None) -> bool:
    key_generation_settings: Final = litellm.key_generation_settings
    if key_generation_settings is None:
        return False
    personal_key_generation: Final = key_generation_settings.get("personal_key_generation") or {}
    allowed_user_roles: Final = personal_key_generation.get("allowed_user_roles") or []
    if "proxy_admin" not in allowed_user_roles:
        return False
    return user_role is None or user_role not in allowed_user_roles


async def _role_enforced_on_key_creation(
    prisma_client: PrismaClient, user_id: str | None, session_user_role: str, experimental_token_role: str | None
) -> str:
    if experimental_token_role is not None:
        return experimental_token_role
    stored_user: Final = await UserRepository(prisma_client, use_writer=True).find_by_id(user_id) if user_id else None
    return session_user_role if stored_user is None else effective_user_role(stored_user.user_role).value


async def get_existing_user_info_from_db(
    user_id: str | None,
    user_email: str | None,
    prisma_client: PrismaClient,
    user_api_key_cache: UserApiKeyCache,
    proxy_logging_obj: ProxyLogging,
    raise_database_outage: bool = False,
    email_verified: bool | None = None,
    original_user_id: str | None = None,
) -> LiteLLM_UserTable | None:
    try:
        user_info = await get_user_object(
            user_id=user_id,
            user_email=user_email,
            email_verified=email_verified,
            prisma_client=prisma_client,
            user_api_key_cache=user_api_key_cache,
            user_id_upsert=False,
            parent_otel_span=None,
            proxy_logging_obj=proxy_logging_obj,
            sso_user_id=user_id,
            original_user_id=original_user_id,
        )
    except Exception as e:
        if raise_database_outage and PrismaDBExceptionHandler.is_database_service_unavailable_error_in_chain(e):
            raise
        verbose_proxy_logger.debug("Error getting user object: %s", e)
        user_info = None

    return user_info


def _strip_rule_user_id(user_id: str) -> "MappedUserId":
    from litellm.proxy.proxy_server import proxy_config  # noqa: PLC0415  # proxy_server imports this module

    return proxy_config.mapped_user_id(user_id)


def _with_strip_rule_user_id(values: SSOUserDefinedValues | None) -> SSOUserDefinedValues | None:
    user_id: Final = None if values is None else values.get("user_id")
    if values is None or not isinstance(user_id, str):
        return values
    mapped: Final = _strip_rule_user_id(user_id)
    return values if mapped.original_user_id is None else {**values, "user_id": mapped.user_id}


def _strip_rule_sent_user_id(values: SSOUserDefinedValues | None) -> str | None:
    user_id: Final = None if values is None else values.get("user_id")
    return _strip_rule_user_id(user_id).original_user_id if isinstance(user_id, str) else None


async def _refuse_deactivated_sent_user_id(sent_user_id: str | None) -> None:
    if sent_user_id is not None and await user_scim_deactivated(sent_user_id, source="database"):
        raise ProxyException(
            message=f"User={sent_user_id} has been deactivated via SCIM",
            type=ProxyErrorTypes.auth_error,
            param="user_id",
            code=status.HTTP_401_UNAUTHORIZED,
        )


def _session_sent_user_id(sent_user_id: str | None, resolved_user_id: str) -> str | None:
    if sent_user_id is None or _strip_rule_user_id(sent_user_id).user_id != resolved_user_id:
        return None
    return sent_user_id


def sso_lookup_user_ids(
    alternate_user_id: str | None, provider_id: str | None, mapped_user_id: str | None = None
) -> tuple[str, ...]:
    """The nonblank ids an SSO sign-in can match an existing account by, the alternate id first and the id a
    custom SSO handler mapped it to last"""
    return tuple(
        dict.fromkeys(
            user_id
            for user_id in (alternate_user_id, provider_id, mapped_user_id)
            if user_id is not None and not _is_blank_sso_user_id(user_id)
        )
    )


async def _sso_email_taken(
    prisma_client: PrismaClient, user_email: str | None, owner_id: str | None, stored_email: str | None
) -> bool:
    if user_email is None or owner_id is None or (stored_email or "").casefold() == user_email.casefold():
        return False
    try:
        return await email_belongs_to_another_user(prisma_client, user_email, owner_id)
    except Exception as error:  # noqa: BLE001  # the email is optional, so a failed check leaves it out
        verbose_proxy_logger.warning("SSO sign-in: could not check whether the email is in use: %s", error)
        return True


async def get_user_info_from_db(
    result: CustomOpenID | OpenID | dict,
    prisma_client: PrismaClient,
    user_api_key_cache: UserApiKeyCache,
    proxy_logging_obj: ProxyLogging,
    user_email: str | None,
    user_defined_values: SSOUserDefinedValues | None,
    alternate_user_id: str | None = None,
) -> LiteLLM_UserTable | NewUserResponse | None:
    sent_user_id: Final = None if user_defined_values is None else user_defined_values.get("user_id")
    sign_in_values: Final = _with_strip_rule_user_id(user_defined_values)
    mapped_user_id: Final = None if sign_in_values is None else sign_in_values.get("user_id")
    resolved_by_database_only: Final = sign_in_values is not None and (
        not isinstance(mapped_user_id, str) or _is_blank_sso_user_id(mapped_user_id)
    )
    try:
        sent_provider_id: Final = result.get("id", None) if isinstance(result, dict) else getattr(result, "id", None)
        provider_id: Final = (
            _strip_rule_user_id(sent_provider_id).user_id if isinstance(sent_provider_id, str) else None
        )
        sign_in_alternate_id: Final = (
            None if alternate_user_id is None else _strip_rule_user_id(alternate_user_id).user_id
        )
        potential_user_ids: Final = tuple(
            _strip_rule_user_id(user_id)
            for user_id in sso_lookup_user_ids(
                alternate_user_id,
                sent_provider_id if isinstance(sent_provider_id, str) else None,
                sent_user_id if isinstance(sent_user_id, str) else None,
            )
        )

        user_email = normalize_email(
            getattr(result, "email", None) if not isinstance(result, dict) else result.get("email", None)
        )

        user_info: LiteLLM_UserTable | NewUserResponse | None = None
        email_verified: Final = read_email_verified(
            _sso_result_to_dict(result).get("email_verified")  # pyright: ignore[reportUnknownArgumentType]  # untyped IdP dict
        )

        matched_lookup_id: str | None = None  # rebind-ok: set to the lookup id that finds the account
        for lookup in potential_user_ids:
            user_info = await get_existing_user_info_from_db(
                user_id=lookup.user_id,
                user_email=user_email,
                prisma_client=prisma_client,
                user_api_key_cache=user_api_key_cache,
                proxy_logging_obj=proxy_logging_obj,
                raise_database_outage=resolved_by_database_only,
                email_verified=email_verified,
                original_user_id=lookup.original_user_id,
            )
            if user_info is not None:
                matched_lookup_id = lookup.user_id
                break
        handler_role: Final = None if sign_in_values is None else sign_in_values.get("user_role")
        found_by_mapped_id_only: Final = (
            user_info is not None
            and user_info.user_id == mapped_user_id
            and mapped_user_id not in (sign_in_alternate_id, provider_id)
            and (
                matched_lookup_id == mapped_user_id
                or _should_use_role_from_sso_response(
                    handler_role.value if isinstance(handler_role, LitellmUserRoles) else handler_role
                )
            )
        )

        verbose_proxy_logger.debug(
            "user_info: %s; litellm.default_internal_user_params: %s", user_info, litellm.default_internal_user_params
        )

        owner_id: Final = mapped_user_id if user_info is None else user_info.user_id
        stored_email: Final = None if user_info is None else user_info.user_email
        email_taken: Final = await _sso_email_taken(prisma_client, user_email, owner_id, stored_email)
        new_user_values: Final[SSOUserDefinedValues | None] = (
            {**sign_in_values, "user_email": None} if email_taken and sign_in_values is not None else sign_in_values
        )

        # Upsert SSO User to LiteLLM DB
        user_info = await SSOAuthenticationHandler.upsert_sso_user(
            result=result,
            user_info=user_info,
            user_email=stored_email if email_taken else user_email,
            user_defined_values=new_user_values,
            prisma_client=prisma_client,
            raise_database_outage=resolved_by_database_only,
            role_from_handler=found_by_mapped_id_only,
        )
        if user_info is not None and user_info.user_id is not None:
            # auth serves the cached user, so a role this sign-in just changed must not outlive the update
            await evict_and_broadcast(cache_keys=(user_info.user_id,), user_api_key_cache=user_api_key_cache)

        await SSOAuthenticationHandler.add_user_to_teams_from_sso_response(
            result=result,
            user_info=user_info,
        )

        return user_info
    except _SSOUserAdmissionError:
        raise
    except Exception as e:
        if resolved_by_database_only and PrismaDBExceptionHandler.is_database_service_unavailable_error_in_chain(e):
            verbose_proxy_logger.exception("SSO login failed: the database could not resolve the account: %s", e)
            raise HTTPException(status_code=500, detail="Failed to retrieve user information from SSO") from e
        verbose_proxy_logger.exception("[Non-Blocking] Error trying to add sso user to db: %s", e)

    return None


def _should_use_role_from_sso_response(sso_role: str | None) -> bool:
    """returns true if SSO upsert should use the 'role' defined on the SSO response"""
    if sso_role is None:
        return False

    if not is_valid_litellm_user_role(sso_role):
        verbose_proxy_logger.debug(
            "SSO role '%s' is not a valid LiteLLM user role. Ignoring role from SSO response. See LitellmUserRoles enum for valid roles.",
            sso_role,
        )
        return False
    return True


class _SsoUserNames(Protocol):
    id: str | None
    display_name: str | None
    first_name: str | None
    last_name: str | None


def _get_sso_user_alias(result: _SsoUserNames | Mapping[str, object] | None) -> str | None:
    """Display name the IdP sent for the user, falling back to the joined first/last name."""
    if result is None:
        return None
    if isinstance(result, Mapping):
        raw_names: tuple[object, ...] = tuple(
            result.get(key) for key in ("id", "display_name", "first_name", "last_name")
        )
    else:
        raw_names = (result.id, result.display_name, result.first_name, result.last_name)
    user_id, display_name, first_name, last_name = (
        name.strip() or None if isinstance(name, str) else None for name in raw_names
    )
    if display_name and display_name != user_id:
        return display_name
    return " ".join(part for part in (first_name, last_name) if part) or None


def _build_sso_user_update_data(
    result: CustomOpenID | _SsoUserNames | Mapping[str, object] | None,
    user_email: str | None,
    user_id: str | None,
    existing_user_alias: str | None = None,
) -> dict[str, object]:
    """
    Build the update data dictionary for SSO user upsert.

    Args:
        result: The SSO response containing user information
        user_email: The user's email from SSO
        user_id: The user's ID for logging purposes
        existing_user_alias: The user's current alias in the DB; only an empty alias is filled from SSO

    Returns:
        dict: Update data containing user_email, user_alias when newly available, and user_role if valid
    """
    sso_user_alias: Final = None if existing_user_alias else _get_sso_user_alias(result)
    update_data: Final[dict[str, object]] = {
        "user_email": normalize_email(user_email),
        **({"user_alias": sso_user_alias} if sso_user_alias is not None else {}),
    }

    # Get SSO role from result and include if valid
    sso_role: Final = result.user_role if isinstance(result, CustomOpenID) else None
    if sso_role is not None:
        # Convert enum to string if needed
        sso_role_str: Final = sso_role.value if isinstance(sso_role, LitellmUserRoles) else sso_role

        # Only include if it's a valid LiteLLM role
        if _should_use_role_from_sso_response(sso_role_str):
            update_data["user_role"] = sso_role_str
            verbose_proxy_logger.info("Updating user %s role from SSO: %s", user_id, sso_role_str)

    return update_data


def _with_handler_role(update_data: Mapping[str, object], handler_role: str | None) -> Mapping[str, object]:
    """The update for an account a custom SSO handler mapped: its role is the handler's, never the provider's"""
    role: Final = handler_role.value if isinstance(handler_role, LitellmUserRoles) else handler_role
    return {
        **{field: value for field, value in update_data.items() if field != "user_role"},
        **({"user_role": role} if _should_use_role_from_sso_response(role) else {}),
    }


async def _sync_admitted_cli_sso_user(
    prisma_client: PrismaClient,
    result: CustomOpenID | _SsoUserNames | Mapping[str, object],
    user_info: LiteLLM_UserTable,
    sso_user_id: str,
    user_email: str | None,
    team_id: str,
) -> LiteLLM_UserTable:
    user_id: Final = _require_sso_user_id(user_info.user_id)
    stored_email: Final = user_info.user_email
    email_taken: Final = await _sso_email_taken(prisma_client, user_email, user_id, stored_email)
    update_data: Final = _build_sso_user_update_data(
        result=result,
        user_email=stored_email if email_taken else user_email,
        user_id=user_id,
        existing_user_alias=user_info.user_alias,
    )
    repository: Final = UserRepository(prisma_client, use_writer=True)
    stored_sso_id: Final = user_info.sso_user_id
    try:
        changed: Final = await repository.table.update_many(
            where={"user_id": user_id, "sso_user_id": stored_sso_id},
            data={**update_data, "sso_user_id": sso_user_id} if stored_sso_id is None else update_data,
        )
        current: Final = await repository.find_by_id(user_id) if changed == 0 and stored_sso_id is None else None
        retried: Final = (
            await repository.table.update_many(
                where={"user_id": user_id, "sso_user_id": sso_user_id},
                data=update_data,
            )
            if current is not None and current.sso_user_id == sso_user_id
            else 0
        )
        updated_user: Final = await repository.find_by_id(user_id) if changed or retried else None
    except Exception as error:
        if is_unique_violation(error):
            raise HTTPException(status_code=403, detail=cli_sso_default_team_access_message(team_id)) from error
        if PrismaDBExceptionHandler.is_database_service_unavailable_error_in_chain(error):
            raise HTTPException(status_code=503, detail="User information is temporarily unavailable") from error
        raise
    if updated_user is None:
        raise HTTPException(status_code=403, detail=cli_sso_default_team_access_message(team_id))
    return updated_user


async def _find_cli_sso_user_for_admission(
    prisma_client: PrismaClient,
    result: object,
    alternate_user_id: str | None,
) -> tuple[LiteLLM_UserTable, str] | None:
    claims: Final[Mapping[str, object]] = (
        cast(Mapping[str, object], result)  # cast-ok: read known keys from the IdP result
        if isinstance(result, dict)
        else {
            "id": getattr(result, "id", None),
            "email": getattr(result, "email", None),
            "email_verified": getattr(result, "email_verified", None),
        }
    )
    provider_id: Final = claims.get("id")
    email: Final = claims.get("email")
    email_verified: Final = read_email_verified(claims.get("email_verified"))
    lookups: Final = tuple(
        _strip_rule_user_id(sso_id)
        for sso_id in sso_lookup_user_ids(alternate_user_id, provider_id if isinstance(provider_id, str) else None)
    )
    for lookup in lookups:
        try:
            user: LiteLLM_UserTable | None = await find_sso_user_read_only(
                prisma_client,
                lookup.user_id,
                normalize_email(email) if isinstance(email, str) else None,
                email_verified,
                lookup.original_user_id,
            )
        except Exception as error:
            raise HTTPException(status_code=503, detail="User membership is temporarily unavailable") from error
        if user is not None:
            return user, lookup.user_id
    return None


async def _admit_cli_sso_user(
    prisma_client: PrismaClient,
    result: CustomOpenID | Mapping[str, object],
    alternate_user_id: str | None,
    user_email: str | None,
    team_id: str,
) -> tuple[LiteLLM_UserTable, CliSsoTeamDetail]:
    matched: Final = await _find_cli_sso_user_for_admission(prisma_client, result, alternate_user_id)
    if matched is None:
        raise HTTPException(status_code=403, detail=cli_sso_default_team_access_message(team_id))
    matched_user: Final = matched[0]
    team: Final = await _require_claude_sso_team(prisma_client, _require_sso_user_id(matched_user.user_id), team_id)
    user: Final = await _sync_admitted_cli_sso_user(
        prisma_client, result, matched_user, matched[1], user_email, team_id
    )
    return user, team


@with_service_target(AUTH_OBJECTS_TARGET)
async def _sync_user_role_from_jwt_role_map(
    jwt_handler: ClaimReading | None,
    received_response: dict[str, object] | None,
    user_info: LiteLLM_UserTable | NewUserResponse | None,
    prisma_client: PrismaClient,
    user_api_key_cache: UserApiKeyCache,
    user_defined_values: SSOUserDefinedValues | None,
) -> None:
    """
    Apply jwt_litellm_role_map during SSO login.

    When jwt_litellm_role_map is configured with sync_user_role_and_teams=True,
    this ensures SSO users get the same role mapping as API/JWT users. Without
    this, the SSO path falls back to INTERNAL_USER_VIEW_ONLY for roles that
    don't directly match LitellmUserRoles enum values.
    """
    if jwt_handler is None or received_response is None:
        return
    if not jwt_handler.litellm_jwtauth.sync_user_role_and_teams:
        return
    if not jwt_handler.litellm_jwtauth.jwt_litellm_role_map:
        return

    mapped_role: Final = jwt_handler.map_jwt_role_to_litellm_role(received_response)
    if mapped_role is None:
        return

    verbose_proxy_logger.info("SSO jwt_litellm_role_map matched role: %s", mapped_role.value)

    # Update user_defined_values so downstream code uses the mapped role
    if user_defined_values is not None:
        user_defined_values["user_role"] = mapped_role.value

    # Update existing DB record if role differs
    if user_info is not None and user_info.user_role != mapped_role.value:
        await _user_meta_db(UserRepository(prisma_client)).update(
            where={"user_id": user_info.user_id},
            data={"user_role": mapped_role.value},
        )
        user_info.user_role = mapped_role.value
        if user_info.user_id is not None:
            await user_api_key_cache.async_set_cache(
                key=AuthObject.user(user_info.user_id),
                value=user_info,
                model_type=LiteLLM_UserTable,
            )


def apply_user_info_values_to_sso_user_defined_values(
    user_info: LiteLLM_UserTable | NewUserResponse | None,
    user_defined_values: SSOUserDefinedValues | None,
) -> SSOUserDefinedValues | None:
    if user_defined_values is None:
        return None
    if user_info is not None and user_info.user_id is not None:
        user_defined_values["user_id"] = user_info.user_id

    # SSO role takes precedence - only use DB role if SSO didn't provide one
    # This ensures SSO is the authoritative source for user roles
    sso_role: Final = user_defined_values.get("user_role")
    db_role: Final = user_info.user_role if user_info else None

    if _should_use_role_from_sso_response(sso_role):
        # SSO provided a valid role, keep it and log that we're using it
        verbose_proxy_logger.info("Using SSO role: %s (DB role was: %s)", sso_role, db_role)
    else:
        # SSO didn't provide a valid role, fall back to DB role or default
        if user_info is None or user_info.user_role is None:
            user_defined_values["user_role"] = LitellmUserRoles.INTERNAL_USER_VIEW_ONLY.value
            verbose_proxy_logger.debug("No SSO or DB role found, using default: INTERNAL_USER_VIEW_ONLY")
        else:
            user_defined_values["user_role"] = user_info.user_role
            verbose_proxy_logger.debug("Using DB role: %s", user_info.user_role)

    # Preserve the user's existing models from the database
    if user_info is not None and hasattr(user_info, "models") and user_info.models:
        user_defined_values["models"] = user_info.models

    return user_defined_values


async def check_and_update_if_proxy_admin_id(user_role: str, user_id: str, prisma_client: PrismaClient | None):
    """
    - Check if user role in DB is admin
    - If not, update user role in DB to admin role
    """
    proxy_admin_id: Final = os.getenv("PROXY_ADMIN_ID")
    if proxy_admin_id is not None and proxy_admin_id == user_id:
        if user_role and user_role == LitellmUserRoles.PROXY_ADMIN.value:
            return user_role

        if prisma_client:
            await _user_meta_db(UserRepository(prisma_client)).update(
                where={"user_id": user_id},
                data={"user_role": LitellmUserRoles.PROXY_ADMIN.value},
            )

        user_role = LitellmUserRoles.PROXY_ADMIN.value

    return user_role


async def _sso_provider_callback(
    request: Request,
    redirect_url: str,
    *,
    google_client_id: str | None,
    microsoft_client_id: str | None,
    generic_client_id: str | None,
    jwt_handler: ClaimReading,
    sso_jwt_handler: ClaimReading | None,
    return_raw_sso_response: bool = False,
) -> tuple[
    OpenID | dict[str, object] | None, dict[str, object] | None, dict[str, object] | None, SSOIdentityAssertion | None
]:
    """Dispatch the callback to the configured provider in the order the login redirect used (Google,
    Microsoft, generic) and hand back what every branch has to agree on: the parsed identity, the raw
    userinfo and access-token claims only the generic branch exposes, and the IdP identity assertion
    an ``oauth2_id_jag`` MCP server spends. ``None`` identity means no provider is configured."""
    if google_client_id is not None:
        google_result, google_assertion = await GoogleSSOHandler.get_google_callback_response(
            request=request,
            google_client_id=google_client_id,
            redirect_url=redirect_url,
            return_raw_sso_response=return_raw_sso_response,
        )
        return google_result, None, None, google_assertion
    if microsoft_client_id is not None:
        microsoft_result, microsoft_assertion = await MicrosoftSSOHandler.get_microsoft_callback_response(
            request=request,
            microsoft_client_id=microsoft_client_id,
            redirect_url=redirect_url,
            return_raw_sso_response=return_raw_sso_response,
        )
        return microsoft_result, None, None, microsoft_assertion
    if generic_client_id is not None:
        return await get_generic_sso_response(
            request=request,
            jwt_handler=jwt_handler,
            generic_client_id=generic_client_id,
            redirect_url=redirect_url,
            sso_jwt_handler=sso_jwt_handler,
        )
    return None, None, None, None


@router.get("/sso/callback", tags=["experimental"], include_in_schema=False)
async def auth_callback(request: Request, state: str | None = None):
    """Verify login"""
    verbose_proxy_logger.info("Starting SSO callback with state: %s", state)

    oauth_error: Final = request.query_params.get("error")
    if oauth_error:
        oauth_error_description: Final = request.query_params.get("error_description")
        verbose_proxy_logger.warning(
            "SSO callback received OAuth error: %s, description: %s", oauth_error, oauth_error_description
        )
        raise HTTPException(
            status_code=401,
            detail=f"OAuth error: {oauth_error}"
            + (f", error_description: {oauth_error_description}" if oauth_error_description else ""),
        )

    # Check if this is a CLI login (state starts with our CLI prefix)
    from litellm.constants import LITELLM_CLI_SESSION_TOKEN_PREFIX
    from litellm.proxy._types import LiteLLM_JWTAuth
    from litellm.proxy.proxy_server import (
        general_settings,
        litellm_jwtauth,
        master_key,
        prisma_client,
    )

    jwt_handler: Final = ClaimReading(litellm_jwtauth)

    if prisma_client is None:
        raise HTTPException(status_code=500, detail=CommonProxyErrors.db_not_connected_error.value)

    sso_jwt_handler: ClaimReading | None = None
    ui_access_mode: Final = general_settings.get("ui_access_mode", None)
    if ui_access_mode is not None and isinstance(ui_access_mode, dict):
        sso_jwt_handler = ClaimReading(
            LiteLLM_JWTAuth(
                team_ids_jwt_field=general_settings.get("ui_access_mode", {}).get("sso_group_jwt_field", None),
            )
        )

    microsoft_client_id: Final = os.getenv("MICROSOFT_CLIENT_ID", None)
    google_client_id: Final = os.getenv("GOOGLE_CLIENT_ID", None)
    generic_client_id: Final = os.getenv("GENERIC_CLIENT_ID", None)
    # get url from request
    if master_key is None:
        raise ProxyException(
            message="Master Key not set for Proxy. Please set Master Key to use Admin UI. Set `LITELLM_MASTER_KEY` in .env or set general_settings:master_key in config.yaml.  https://docs.litellm.ai/docs/proxy/virtual_keys. If set, use `--detailed_debug` to debug issue.",
            type=ProxyErrorTypes.auth_error,
            param="master_key",
            code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        )
    redirect_url = SSOAuthenticationHandler.get_redirect_url_for_sso(request=request, sso_callback_route="sso/callback")

    verbose_proxy_logger.info("Redirecting to %s", redirect_url)
    result, received_response, access_token_payload, sso_assertion = await _sso_provider_callback(
        request,
        redirect_url,
        google_client_id=google_client_id,
        microsoft_client_id=microsoft_client_id,
        generic_client_id=generic_client_id,
        jwt_handler=jwt_handler,
        sso_jwt_handler=sso_jwt_handler,
    )

    if result is None:
        raise HTTPException(
            status_code=401,
            detail="Result not returned by SSO provider.",
        )

    if state and state.startswith(f"{LITELLM_CLI_SESSION_TOKEN_PREFIX}:"):
        # State format: {PREFIX}:{login_id}[:{user_code}]
        state_parts: Final = state.split(":", 2)
        key_id: Final = state_parts[1] if len(state_parts) > 1 else None
        prefill_user_code: Final = state_parts[2] if len(state_parts) > 2 else None

        verbose_proxy_logger.info("CLI SSO callback detected")
        return await cli_sso_callback(
            request=request,
            key=key_id,
            prefill_user_code=prefill_user_code,
            result=result,
            received_response=received_response,
            sso_assertion=sso_assertion,
        )

    cp_return_to: Final[str | None] = read_return_to_cookie(request)

    return await SSOAuthenticationHandler.get_redirect_response_from_openid(
        result=result,
        request=request,
        received_response=received_response,
        generic_client_id=generic_client_id,
        ui_access_mode=ui_access_mode,
        access_token_payload=access_token_payload,
        jwt_handler=jwt_handler,
        return_to=cp_return_to,
        sso_assertion=sso_assertion,
    )


@router.get("/sso/saml/login", tags=["experimental"], include_in_schema=False)
async def saml_login(request: Request, return_to: str | None = None):
    """SP-initiated SAML login. Redirects the user to the configured IdP."""
    from litellm.proxy.proxy_server import saml_sso_cache

    if is_admin_ui_disabled():
        return admin_ui_disabled()

    return await SAMLAuthHandler.build_login_redirect(
        request=request, cache=saml_sso_cache, relay_state=_dashboard_saml_relay_state(return_to)
    )


@router.get("/sso/saml/metadata", tags=["experimental"], include_in_schema=False)
async def saml_metadata(request: Request):
    """Service Provider metadata XML, for registering this proxy at the IdP."""
    from litellm.proxy.proxy_server import saml_sso_cache

    metadata: Final = await SAMLAuthHandler.build_sp_metadata(request=request, cache=saml_sso_cache)
    return Response(content=metadata, media_type="application/xml")


@router.post("/sso/saml/callback", tags=["experimental"], include_in_schema=False)
async def saml_callback(request: Request):
    """Assertion Consumer Service. Validates the IdP assertion and issues a UI session."""
    from litellm.proxy.proxy_server import (
        general_settings,
        litellm_jwtauth,
        master_key,
        prisma_client,
        saml_sso_cache,
    )

    jwt_handler: Final = ClaimReading(litellm_jwtauth)

    post_data: Final = await SAMLAuthHandler.read_acs_post_data(request)
    cli_relay_state: Final = post_data.get("RelayState")
    is_debug: Final = cli_relay_state == SAML_DEBUG_RELAY_STATE
    if is_debug:
        _raise_if_sso_debug_disabled()
    is_cli_login: Final = isinstance(cli_relay_state, str) and cli_relay_state.startswith(
        f"{LITELLM_CLI_SESSION_TOKEN_PREFIX}:"
    )
    if is_admin_ui_disabled() and not is_cli_login:
        return admin_ui_disabled()

    if not is_debug and prisma_client is None:
        raise HTTPException(status_code=500, detail=CommonProxyErrors.db_not_connected_error.value)
    if not is_debug and master_key is None:
        raise ProxyException(
            message="Master Key not set for Proxy. Set `LITELLM_MASTER_KEY` in .env or general_settings:master_key in config.yaml.",
            type=ProxyErrorTypes.auth_error,
            param="master_key",
            code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        )

    if "SAMLResponse" not in post_data:
        raise HTTPException(status_code=400, detail="Missing SAMLResponse in callback request.")

    identity: Final = await SAMLAuthHandler.handle_acs(
        request=request, cache=saml_sso_cache, post_data=post_data, require_sp_initiated=is_cli_login
    )

    if isinstance(identity, SAMLDebugIdentity):
        return _render_sso_debug(identity.parsed, identity.attributes, None, saml=True)

    user, retained = identity
    if is_cli_login and isinstance(cli_relay_state, str):
        cli_state_parts: Final = cli_relay_state.split(":", 2)
        return await cli_sso_callback(
            request=request,
            key=cli_state_parts[1],
            prefill_user_code=(
                cli_state_parts[2]
                if len(cli_state_parts) > 2 and _cli_sso_verification_uri_complete_enabled()
                else None
            ),
            result=user,
            received_response=None,
            sso_assertion=retained,
        )

    ui_access_mode: Final = general_settings.get("ui_access_mode", None)
    relay_state: Final = post_data.get("RelayState")
    cp_return_to: Final[str | None] = (
        relay_state
        if isinstance(relay_state, str) and SSOAuthenticationHandler.validate_return_to(relay_state)
        else None
    )

    return await SSOAuthenticationHandler.get_redirect_response_from_openid(
        result=user,
        request=request,
        received_response=None,
        generic_client_id=None,
        ui_access_mode=ui_access_mode,
        access_token_payload=None,
        jwt_handler=jwt_handler,
        return_to=cp_return_to,
        sso_assertion=retained,
    )


async def _build_cli_sso_user_defined_values(
    result: OpenID | dict[str, object],
    parsed_openid_result: ParsedOpenIDResult,
) -> SSOUserDefinedValues | None:
    custom_sso_handler: Final = _configured_custom_sso()
    user_id: Final = parsed_openid_result.get("user_id")
    if custom_sso_handler is not None:
        if inspect.iscoroutinefunction(custom_sso_handler):
            return await custom_sso_handler(result)
        raise ValueError("user_custom_sso must be a coroutine function")
    if user_id is None:
        return None
    return SSOUserDefinedValues(
        models=[],
        user_id=user_id,
        user_email=parsed_openid_result.get("user_email"),
        max_budget=litellm.max_internal_user_budget,
        user_role=parsed_openid_result.get("user_role"),
        budget_duration=litellm.internal_user_budget_duration,
    )


def _cli_sso_team_detail(team_row: Mapping[str, object]) -> CliSsoTeamDetail:
    team: Final = _TeamRowGrants.model_validate(team_row)
    alias_table: Final = team.litellm_model_table
    return CliSsoTeamDetail(
        team_id=team.team_id,
        team_alias=team.team_alias,
        team_models=team.models,
        team_model_aliases=alias_table.model_aliases if alias_table is not None else None,
    )


async def fetch_cli_sso_team_details(
    prisma_client: PrismaClient,
    teams: Sequence[str],
    *,
    use_writer: bool = False,
) -> tuple[CliSsoTeamDetail, ...] | None:
    """``None`` means the lookup itself failed, which is not the same as the user having no teams."""
    if not teams:
        return ()
    try:
        prisma_teams: Final = await _team_detail_db(TeamRepository(prisma_client, use_writer=use_writer)).find_many(
            where={"team_id": {"in": teams}},
            include={"litellm_model_table": True},
        )
    except Exception as e:
        verbose_proxy_logger.error("Error fetching team details for CLI SSO session: %s", e)
        return None
    fetched_details: Final = tuple(_cli_sso_team_detail(team_row.model_dump()) for team_row in prisma_teams)
    details_by_team_id: Final = MappingProxyType({detail.team_id: detail for detail in fetched_details})
    return tuple(details_by_team_id[team_id] for team_id in dict.fromkeys(teams) if team_id in details_by_team_id)


def _cli_sso_session_teams(team_details: Sequence[CliSsoTeamDetail]) -> list[str]:
    """The teams a login may bind to: only those whose row still exists.

    A team deleted out from under a membership, which is what deleting an organization
    leaves behind, can never resolve its grants, so offering it would refuse every
    future login for that user with nothing they could do to recover.
    """
    return [detail.team_id for detail in team_details if detail.team_id is not None]


def _browser_team_choices(
    flow: _CliSsoTeamChoiceFlow, team_details: Sequence[CliSsoTeamDetail]
) -> tuple[tuple[str, str], ...]:
    if not flow.browser_team_choice:
        return ()
    labeled: Final = tuple(
        (detail.team_id, detail.team_alias or detail.team_id) for detail in team_details if detail.team_id is not None
    )
    label_counts: Final = Counter(label for _, label in labeled)
    return tuple((team_id, label if label_counts[label] == 1 else f"{label} ({team_id})") for team_id, label in labeled)


def selected_cli_sso_team_detail(team_details: object, team_id: str | None) -> CliSsoTeamDetail | None:
    """``None`` means the team's grants are unknown. An empty grant is a real value meaning unrestricted,
    so an unknown one must not be minted as empty."""
    if team_id is None:
        return _TEAMLESS_CLI_SSO_TEAM_DETAIL
    try:
        details: Final = _CLI_SSO_TEAM_DETAILS_ADAPTER.validate_python(team_details)
    except ValidationError:
        return None
    return next((detail for detail in details if detail.team_id == team_id), None)


async def resolve_claude_sso_team(
    *, prisma_client: PrismaClient, user_id: str, team_id: str
) -> CliSsoTeamDetail | None:
    from prisma.errors import PrismaError

    try:
        user: Final = await UserRepository(prisma_client, use_writer=True).table.find_unique(where={"user_id": user_id})
    except (OSError, PrismaError, *DB_CONNECTION_ERROR_TYPES) as exc:
        raise HTTPException(status_code=503, detail="User membership is temporarily unavailable") from exc
    if user is None or team_id not in user.teams:
        return None
    details: Final = await _cli_sso_team_details_or_raise(
        prisma_client=prisma_client, teams=(team_id,), use_writer=True
    )
    return next(iter(details), None)


async def _complete_cli_sso_callback_session(
    *,
    request: Request,
    key: str,
    flow: Mapping[str, object],
    result: OpenID | dict[str, object],
    parsed_openid_result: ParsedOpenIDResult,
    user_defined_values: SSOUserDefinedValues | None,
    prisma_client: PrismaClient,
    user_api_key_cache: UserApiKeyCache,
    cli_sso_session_cache: DualCache,
    proxy_logging_obj: ProxyLogging,
    prefill_user_code: str | None = None,
    sso_assertion: SSOIdentityAssertion | None = None,
):
    user_id: Final = parsed_openid_result.get("user_id")
    if _configured_custom_sso() is None:
        _require_sso_user_id(user_id)
    team_choice_flow: Final = _CliSsoTeamChoiceFlow.model_validate(flow)
    default_team_id: Final = team_choice_flow.default_team_id
    require_existing_membership: Final = default_team_id is not None and not team_choice_flow.auto_enroll
    if default_team_id is not None and not await _cli_sso_team_details_or_raise(
        prisma_client=prisma_client, teams=(default_team_id,), use_writer=True
    ):
        detail: Final = (
            cli_sso_default_team_access_message(default_team_id)
            if require_existing_membership
            else f"Ask your administrator to configure an existing team: {default_team_id}"
        )
        raise HTTPException(status_code=403, detail=detail)
    user_email: Final = parsed_openid_result.get("user_email")
    typed_result: Final = cast(CustomOpenID | Mapping[str, object], result)  # cast-ok: OpenID is untyped in lint
    admission: Final = (
        await _admit_cli_sso_user(prisma_client, typed_result, user_id, user_email, default_team_id)
        if default_team_id is not None and require_existing_membership
        else None
    )
    existing_team: Final = None if admission is None else admission[1]
    user_info: Final = (
        admission[0]
        if admission is not None
        else await get_user_info_from_db(
            result=result,
            prisma_client=prisma_client,
            user_api_key_cache=user_api_key_cache,
            proxy_logging_obj=proxy_logging_obj,
            user_email=user_email,
            user_defined_values=user_defined_values,
            alternate_user_id=user_id,
        )
    )
    if user_info is None:
        if user_defined_values is not None:
            _require_sso_user_id(user_defined_values["user_id"])
        raise HTTPException(status_code=500, detail="Failed to retrieve user information from SSO")
    resolved_user_id: Final = _require_sso_user_id(user_info.user_id)

    retained_assertion: Final = await exchange_login_assertion_if_configured(sso_assertion)
    await retain_sso_identity_assertion_for_ema(user_id=resolved_user_id, assertion=retained_assertion)
    await warn_if_id_jag_assertion_uncaptured(sso_assertion)

    teams: list[str] = []
    if hasattr(user_info, "teams") and user_info.teams:
        teams = user_info.teams if isinstance(user_info.teams, list) else []

    team_details: Final = (
        (existing_team,)
        if existing_team is not None
        else await _cli_sso_team_details_or_raise(prisma_client=prisma_client, teams=teams)
        if default_team_id is None
        else await _enroll_claude_sso_team(
            prisma_client, user_api_key_cache, proxy_logging_obj, resolved_user_id, default_team_id
        )
    )
    from litellm.proxy.management_endpoints.sso.agent_subject_enrollment import enroll_microsoft_subject

    await enroll_microsoft_subject(
        request.scope.get("litellm_microsoft_interactive_subject"), resolved_user_id, prisma_client
    )
    attribution_metadata: Final = build_cli_sso_attribution_metadata(result=result)
    if attribution_metadata:
        await _persist_cli_sso_user_metadata(
            prisma_client=prisma_client,
            user_id=resolved_user_id,
            attribution_metadata=attribution_metadata,
        )

    return _store_cli_sso_session(
        request=request,
        key=key,
        flow=flow,
        user_id=resolved_user_id,
        original_user_id=None if user_id is None else _strip_rule_user_id(user_id).original_user_id,
        user_role=user_info.user_role,
        models=_CLI_SSO_USER_MODELS_ADAPTER.validate_python(user_info.models),
        user_email=user_email,
        team_details=team_details,
        attribution_metadata=attribution_metadata,
        cli_sso_session_cache=cli_sso_session_cache,
        prefill_user_code=prefill_user_code,
    )


async def _cli_sso_team_details_or_raise(
    *, prisma_client: PrismaClient, teams: Sequence[str], use_writer: bool = False
) -> tuple[CliSsoTeamDetail, ...]:
    team_details: Final = await fetch_cli_sso_team_details(
        prisma_client=prisma_client, teams=teams, use_writer=use_writer
    )
    if team_details is None:
        raise HTTPException(
            status_code=503 if use_writer else 500,
            detail="Could not resolve team model grants for this login. Please try again",
        )
    return team_details


async def _enroll_claude_sso_team(
    prisma_client: PrismaClient,
    user_api_key_cache: UserApiKeyCache,
    proxy_logging_obj: ProxyLogging,
    user_id: str,
    team_id: str,
) -> tuple[CliSsoTeamDetail, ...]:
    from litellm.proxy.management_helpers.team_membership_add import add_team_member
    from litellm.proxy.proxy_server import litellm_proxy_admin_name

    await add_team_member(
        prisma_client, user_api_key_cache, proxy_logging_obj, litellm_proxy_admin_name, user_id, team_id
    )
    return (await _require_claude_sso_team(prisma_client, user_id, team_id),)


async def _require_claude_sso_team(prisma_client: PrismaClient, user_id: str, team_id: str) -> CliSsoTeamDetail:
    detail: Final = await resolve_claude_sso_team(prisma_client=prisma_client, user_id=user_id, team_id=team_id)
    if detail is None:
        raise HTTPException(status_code=403, detail=cli_sso_default_team_access_message(team_id))
    return detail


async def _complete_cli_sso_from_browser_session(
    *,
    request: Request,
    key: str,
    flow: Mapping[str, object],
    session_key: UserAPIKeyAuth,
    prefill_user_code: str | None,
    prisma_client: PrismaClient,
    cli_sso_session_cache: DualCache,
) -> HTMLResponse | RedirectResponse:
    if RouteChecks.password_reset_required(session_key):
        cli_return_path: Final = _cli_sso_sign_in_return_path(
            request=request, key=key, prefill_user_code=prefill_user_code
        )
        return RedirectResponse(
            url=f"{get_browser_redirect_url(str(request.base_url)).rstrip('/')}/ui/change-password/?"
            f"{urlencode({'redirect_to': cli_return_path})}",
            status_code=303,
        )
    user_row: Final = await UserRepository(prisma_client).table.find_unique(
        where={"user_id": _require_sso_user_id(session_key.user_id)}
    )
    if user_row is None:
        raise HTTPException(status_code=401, detail="CLI login failed: the signed-in user no longer exists")
    team_details: Final = await _cli_sso_team_details_or_raise(prisma_client=prisma_client, teams=user_row.teams)
    return _store_cli_sso_session(
        request=request,
        key=key,
        flow=flow,
        user_id=user_row.user_id,
        user_role=user_row.user_role,
        models=user_row.models,
        user_email=user_row.user_email,
        team_details=team_details,
        attribution_metadata={},
        cli_sso_session_cache=cli_sso_session_cache,
        prefill_user_code=prefill_user_code,
    )


def _store_cli_sso_session(
    *,
    request: Request,
    key: str,
    flow: Mapping[str, object],
    user_id: str,
    user_role: str | None,
    models: Sequence[str] | None,
    user_email: str | None,
    team_details: tuple[CliSsoTeamDetail, ...],
    attribution_metadata: Mapping[str, object],
    cli_sso_session_cache: DualCache,
    prefill_user_code: str | None,
    original_user_id: str | None = None,
) -> HTMLResponse:
    team_choice_flow: Final = _CliSsoTeamChoiceFlow.model_validate(flow)
    default_team_id: Final = team_choice_flow.default_team_id
    eligible_details: Final = (
        team_details if default_team_id is None else tuple(t for t in team_details if t.team_id == default_team_id)
    )
    if default_team_id is not None and not eligible_details:
        raise HTTPException(status_code=403, detail=cli_sso_default_team_access_message(default_team_id))

    resolved_teams: Final = _cli_sso_session_teams(eligible_details)
    team_choices: Final = _browser_team_choices(team_choice_flow, eligible_details)
    browser_complete_token: Final = secrets.token_urlsafe(32)
    _set_cli_sso_flow(
        login_id=key,
        cache=cli_sso_session_cache,
        flow={
            **flow,
            "session_data": {
                "user_id": user_id,
                "original_user_id": original_user_id,
                "user_role": user_role or LitellmUserRoles.INTERNAL_USER_VIEW_ONLY.value,
                "models": models,
                "user_email": user_email,
                "teams": resolved_teams,
                "team_details": [detail.model_dump() for detail in eligible_details],
                "attribution_metadata": attribution_metadata,
            },
            "sso_complete": True,
            "user_code_verified": False,
            "browser_complete_token_hash": _hash_cli_sso_secret(browser_complete_token),
        },
    )

    verbose_proxy_logger.info(
        "Stored CLI SSO session for user: %s, teams: %s, num_teams: %s",
        user_id,
        resolved_teams,
        len(resolved_teams),
    )
    verify_url: Final = get_custom_url(
        request_base_url=str(request.base_url),
        route=f"sso/cli/complete/{key}",
    )
    return HTMLResponse(
        content=_render_cli_sso_verification_page(
            verify_url=verify_url,
            browser_complete_token=browser_complete_token,
            account=user_email or user_id,
            prefill_user_code=prefill_user_code,
            team_choices=team_choices,
        ),
        status_code=200,
    )


async def cli_sso_callback(
    request: Request,
    key: str | None = None,
    result: OpenID | dict | None = None,
    received_response: Mapping[str, object] | None = None,
    prefill_user_code: str | None = None,
    sso_assertion: SSOIdentityAssertion | None = None,
):
    """CLI SSO callback - stores session info for JWT generation on polling"""
    verbose_proxy_logger.info("CLI SSO callback")

    from litellm.proxy.proxy_server import (
        cli_sso_session_cache,
        general_settings,
        prisma_client,
        proxy_logging_obj,
        user_api_key_cache,
    )

    flow: Final = _get_cli_sso_flow_or_raise(login_id=key, cache=cli_sso_session_cache)

    if prisma_client is None:
        raise HTTPException(status_code=500, detail=CommonProxyErrors.db_not_connected_error.value)

    if result is None:
        raise HTTPException(
            status_code=500,
            detail="SSO authentication failed - no result returned from provider",
        )

    # After None check, cast to non-None type for type checker
    result_non_none: Final[OpenID | dict] = cast(OpenID | dict, result)

    try:
        parsed_openid_result: Final = SSOAuthenticationHandler.get_user_email_and_id_from_result(
            result=result_non_none,
            generic_client_id=os.getenv("GENERIC_CLIENT_ID", None),
        )
        verbose_proxy_logger.debug("parsed_openid_result: %s", parsed_openid_result)
        user_defined_values: Final = await _build_cli_sso_user_defined_values(
            result=result_non_none,
            parsed_openid_result=parsed_openid_result,
        )

        SSOAuthenticationHandler.verify_user_in_restricted_sso_group(
            general_settings=general_settings,
            result=result_non_none,
            received_response=received_response,
        )

        return await _complete_cli_sso_callback_session(
            request=request,
            key=cast(str, key),
            flow=flow,
            result=result_non_none,
            parsed_openid_result=parsed_openid_result,
            user_defined_values=user_defined_values,
            prisma_client=prisma_client,
            user_api_key_cache=user_api_key_cache,
            cli_sso_session_cache=cli_sso_session_cache,
            proxy_logging_obj=proxy_logging_obj,
            prefill_user_code=prefill_user_code,
            sso_assertion=sso_assertion,
        )
    except ProxyException:
        raise
    except HTTPException:
        raise
    except Exception as e:
        verbose_proxy_logger.error("Error with CLI SSO callback: %s", e)
        raise HTTPException(status_code=500, detail=f"Failed to process CLI SSO: {e}")


@router.get("/sso/cli/poll/{key_id}", tags=["experimental"], include_in_schema=False)
@with_service_target(CLI_SSO_SESSIONS_TARGET)
async def cli_poll_key(
    key_id: str,
    team_id: str | None = None,
    x_litellm_cli_poll_secret: str | None = Header(default=None),
):
    """
    CLI polling endpoint - retrieves session from cache and generates JWT.

    Flow:
    1. First poll (no team_id): Returns teams list without generating JWT
    2. Second poll (with team_id): Generates JWT with selected team and deletes session

    Args:
        key_id: The CLI login session ID
        team_id: Optional team ID to assign to the JWT. If provided, must be one of user's teams.
    """
    from litellm.proxy.auth.auth_checks import ExperimentalUIJWTToken
    from litellm.proxy.proxy_server import cli_sso_session_cache

    try:
        flow: Final = _get_cli_sso_flow_or_raise(login_id=key_id, cache=cli_sso_session_cache)
        if not _verify_cli_sso_poll_secret(flow=flow, poll_secret=x_litellm_cli_poll_secret):
            raise HTTPException(status_code=403, detail="Invalid CLI polling secret")
        if flow.get(CLI_SSO_DEFAULT_TEAM_ID) is not None:
            raise HTTPException(status_code=400, detail="Complete this login through the Claude gateway token endpoint")

        if not flow.get("sso_complete") or not flow.get("user_code_verified"):
            return {"status": "pending"}

        session_data: Final = flow.get("session_data")

        if isinstance(session_data, dict):
            user_teams: Final = session_data.get("teams", [])
            user_team_details: Final = session_data.get("team_details")
            user_id: Final = session_data["user_id"]

            verbose_proxy_logger.info(
                "CLI poll: user=%s, team_id=%s, user_teams=%s, num_teams=%s",
                user_id,
                team_id,
                user_teams,
                len(user_teams),
            )

            # If no team_id provided and user has teams, return teams list for selection
            # Don't generate JWT yet - let CLI select a team first. For newer
            # clients we return rich team details (id + alias); older clients
            # can continue to rely on the simple "teams" list.
            if team_id is None and len(user_teams) > 1:
                verbose_proxy_logger.info("Returning teams list for user %s to select from: %s", user_id, user_teams)
                # Best-effort construction of team_details if it wasn't
                # already cached for some reason.
                team_details_response: list[dict[str, object]] | None = None
                if isinstance(user_team_details, list) and user_team_details:
                    team_details_response = user_team_details
                elif user_teams:
                    team_details_response = [{"team_id": t, "team_alias": None} for t in user_teams]
                poll_response: dict[str, object] = {
                    "status": "ready",
                    "user_id": user_id,
                    "teams": user_teams,
                    "team_details": team_details_response,
                    "requires_team_selection": True,
                }
                attribution_metadata = _cli_poll_attribution_metadata_from_session(session_data)
                if attribution_metadata:
                    poll_response["attribution_metadata"] = attribution_metadata
                return poll_response

            # Validate team_id if provided
            if team_id is not None:
                if team_id not in user_teams:
                    raise HTTPException(
                        status_code=403,
                        detail=f"User does not belong to team: {team_id}. Available teams: {user_teams}",
                    )
            else:
                # If no team_id provided and user has 0 or 1 team, use first team (or None)
                team_id = user_teams[0] if len(user_teams) > 0 else None

            selected_team: Final = selected_cli_sso_team_detail(
                team_details=user_team_details,
                team_id=team_id,
            )
            if selected_team is None:
                raise HTTPException(
                    status_code=500,
                    detail=f"Could not resolve the model grants for team: {team_id}. Please run `lite login` again",
                )

            user_info: Final = LiteLLM_UserTable(
                user_id=user_id,
                user_role=session_data["user_role"],
                models=session_data.get("models", []),
            )

            sent_as: Final = _CLI_SSO_FLOW_JSON_ADAPTER.validate_python(flow["session_data"]).get("original_user_id")
            jwt_token: Final = ExperimentalUIJWTToken.get_cli_jwt_auth_token(
                user_info=user_info,
                team_id=team_id,
                team_alias=selected_team.team_alias,
                team_models=selected_team.team_models,
                team_model_aliases=selected_team.team_model_aliases,
                max_budget=None,
                original_user_id=sent_as if isinstance(sent_as, str) else None,
            )

            # Delete cache entry (single-use)
            cli_sso_session_cache.delete_cache(key=_get_cli_sso_flow_cache_key(key_id))

            verbose_proxy_logger.info("CLI JWT generated for user: %s, team: %s", user_id, team_id)
            poll_response = {
                "status": "ready",
                "key": jwt_token,
                "user_id": user_id,
                "team_id": team_id,
                "teams": user_teams,
                # Echo back any team details we have so clients can
                # present nicer information if needed.
                "team_details": user_team_details,
            }
            attribution_metadata = _cli_poll_attribution_metadata_from_session(session_data)
            if attribution_metadata:
                poll_response["attribution_metadata"] = attribution_metadata
            return poll_response
        else:
            return {"status": "pending"}

    except HTTPException:
        raise
    except Exception as e:
        verbose_proxy_logger.error("Error polling for CLI JWT: %s", e)
        raise HTTPException(status_code=500, detail=f"Error checking session status: {e}")


async def insert_sso_user(
    result_openid: OpenID | Mapping[str, object] | None,
    user_defined_values: SSOUserDefinedValues | None = None,
) -> NewUserResponse:
    """
    Helper function to create a New User in LiteLLM DB after a successful SSO login

    Args:
        result_openid (OpenID): User information in OpenID format if the login was successful.
        user_defined_values (Optional[SSOUserDefinedValues], optional): LiteLLM SSOValues / fields that were read

    Returns:
        Tuple[str, str]: User ID and User Role
    """
    verbose_proxy_logger.debug("Inserting SSO user into DB. User values: %s", user_defined_values)
    if result_openid is None:
        raise ValueError("result_openid is None")
    if isinstance(result_openid, dict):
        result_openid = OpenID(**result_openid)

    if user_defined_values is None:
        raise ValueError("user_defined_values is None")
    if _is_blank_sso_user_id(user_defined_values.get("user_id")):
        raise ValueError("SSO user id is blank")

    # Apply default_internal_user_params
    if litellm.default_internal_user_params:
        # Preserve the SSO-extracted role if it's a valid LiteLLM role,
        # regardless of how it was determined (role_mappings, Microsoft app_roles,
        # GENERIC_USER_ROLE_ATTRIBUTE, custom SSO handler, etc.)
        sso_role: Final = user_defined_values.get("user_role")
        if _should_use_role_from_sso_response(sso_role):
            # Preserve the SSO-extracted role, but apply other defaults
            preserved_role: Final = sso_role
            user_defined_values.update(litellm.default_internal_user_params)
            user_defined_values["user_role"] = preserved_role  # Restore preserved role
            verbose_proxy_logger.debug("Preserved SSO-extracted role '%s'", preserved_role)
        else:
            # SSO didn't provide a valid role, apply all defaults including role
            user_defined_values.update(litellm.default_internal_user_params)

    # Set budget for internal users
    if user_defined_values.get("user_role") == LitellmUserRoles.INTERNAL_USER.value:
        if user_defined_values.get("max_budget") is None:
            user_defined_values["max_budget"] = litellm.max_internal_user_budget
        if user_defined_values.get("budget_duration") is None:
            user_defined_values["budget_duration"] = litellm.internal_user_budget_duration

    if user_defined_values["user_role"] is None:
        user_defined_values["user_role"] = LitellmUserRoles.INTERNAL_USER_VIEW_ONLY

    new_user_request: Final = SSONewUserRequest(
        user_id=user_defined_values["user_id"],
        user_email=normalize_email(user_defined_values["user_email"]),
        user_alias=_get_sso_user_alias(result_openid),
        user_role=user_defined_values["user_role"],
        max_budget=user_defined_values["max_budget"],
        budget_duration=user_defined_values["budget_duration"],
        sso_user_id=user_defined_values["user_id"],
        auto_create_key=False,
        metadata={"auth_provider": getattr(result_openid, "provider")} if hasattr(result_openid, "provider") else {},
    )

    from litellm.proxy.proxy_server import premium_user

    with free_sso_user_creation(new_user_request.user_id, enabled=premium_user is not True):
        try:
            return await new_user(
                data=new_user_request,
                user_api_key_dict=UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN),
            )
        except ProxyException as error:
            if premium_user is True:
                raise
            raise _SSOUserAdmissionError(
                message=error.message, type=error.type, param=error.param, code=error.code
            ) from error


DefaultTeamJoin: TypeAlias = Callable[
    [LiteLLM_UserTable, Sequence[str | NewUserRequestTeam], PrismaClient], Awaitable[None]
]


async def _join_default_teams_as_admin(
    user: LiteLLM_UserTable, teams: Sequence[str | NewUserRequestTeam], prisma_client: PrismaClient
) -> None:
    await add_new_user_to_default_team(
        user_id=user.user_id,
        user_email=user.user_email,
        user_api_key_dict=UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN),
        teams=teams,
        prisma_client=prisma_client,
    )


def _default_teams_not_joined(user: LiteLLM_UserTable) -> tuple[str | NewUserRequestTeam, ...]:
    joined: Final = frozenset(user.teams)
    return tuple(
        team
        for team in check_if_default_team_set() or ()
        if (team if isinstance(team, str) else team.team_id) not in joined
    )


async def _insert_sso_user_or_find_concurrent_insert(
    insert: Awaitable[NewUserResponse],
    user_id: str | None,
    prisma_client: PrismaClient,
    join_default_teams: DefaultTeamJoin = _join_default_teams_as_admin,
) -> NewUserResponse | LiteLLM_UserTable:
    try:
        return await insert
    except Exception:
        users: Final = UserRepository(prisma_client, use_writer=True)
        concurrent_insert: Final = None if user_id is None else await users.find_by_id(user_id)
        if concurrent_insert is None:
            raise
        unjoined: Final = _default_teams_not_joined(concurrent_insert)
        if not unjoined:
            return concurrent_insert
        await join_default_teams(concurrent_insert, unjoined, prisma_client)
        return await users.find_by_id(concurrent_insert.user_id) or concurrent_insert


@router.get(
    "/sso/get/ui_settings",
    tags=["experimental"],
    include_in_schema=False,
    dependencies=[Depends(user_api_key_auth)],
)
async def get_ui_settings(request: Request):
    from litellm.proxy.proxy_server import general_settings, proxy_state

    _proxy_base_url: Final = os.getenv("PROXY_BASE_URL", None)
    _logout_url: Final = os.getenv("PROXY_LOGOUT_URL", None)
    _api_doc_base_url: Final = os.getenv("LITELLM_UI_API_DOC_BASE_URL", None)
    _is_sso_enabled: Final = has_user_setup_sso()
    disable_expensive_db_queries: Final = (
        proxy_state.get_proxy_state_variable("spend_logs_row_count") > MAX_SPENDLOG_ROWS_TO_QUERY
    )
    default_team_disabled = general_settings.get("default_team_disabled", False)
    if "PROXY_DEFAULT_TEAM_DISABLED" in os.environ:
        if os.environ["PROXY_DEFAULT_TEAM_DISABLED"].lower() == "true":
            default_team_disabled = True

    return {
        "PROXY_BASE_URL": _proxy_base_url,
        "PROXY_LOGOUT_URL": _logout_url,
        "LITELLM_UI_API_DOC_BASE_URL": _api_doc_base_url,
        "DEFAULT_TEAM_DISABLED": default_team_disabled,
        "SSO_ENABLED": _is_sso_enabled,
        "NUM_SPEND_LOGS_ROWS": proxy_state.get_proxy_state_variable("spend_logs_row_count"),
        "DISABLE_EXPENSIVE_DB_QUERIES": disable_expensive_db_queries,
    }


@router.get(
    "/sso/readiness",
    tags=["experimental"],
    dependencies=[Depends(user_api_key_auth)],
)
async def sso_readiness():
    """
    Health endpoint for checking SSO readiness.
    Checks if the configured SSO provider has all required environment variables set in memory.
    """
    microsoft_client_id: Final = os.getenv("MICROSOFT_CLIENT_ID", None)
    google_client_id: Final = os.getenv("GOOGLE_CLIENT_ID", None)
    generic_client_id: Final = os.getenv("GENERIC_CLIENT_ID", None)

    # Determine which SSO provider is configured
    configured_provider = None
    if google_client_id is not None:
        configured_provider = "google"
    elif microsoft_client_id is not None:
        configured_provider = "microsoft"
    elif generic_client_id is not None:
        configured_provider = "generic"

    # If no SSO is configured, return healthy (SSO is optional)
    if configured_provider is None:
        return {
            "status": "healthy",
            "sso_configured": False,
            "message": "No SSO provider configured",
        }

    # Check required environment variables for the configured provider
    missing_vars: Final = []

    if configured_provider == "google":
        google_client_secret: Final = os.getenv("GOOGLE_CLIENT_SECRET", None)
        if google_client_secret is None:
            missing_vars.append("GOOGLE_CLIENT_SECRET")

    elif configured_provider == "microsoft":
        microsoft_client_secret: Final = await async_get_secret_str_with_env_fallback("MICROSOFT_CLIENT_SECRET")
        microsoft_tenant: Final = os.getenv("MICROSOFT_TENANT", None)
        if not microsoft_client_secret:
            missing_vars.append("MICROSOFT_CLIENT_SECRET")
        if microsoft_tenant is None:
            missing_vars.append("MICROSOFT_TENANT")

    elif configured_provider == "generic":
        generic_client_secret: Final = os.getenv("GENERIC_CLIENT_SECRET", None)
        generic_authorization_endpoint: Final = os.getenv("GENERIC_AUTHORIZATION_ENDPOINT", None)
        generic_token_endpoint: Final = os.getenv("GENERIC_TOKEN_ENDPOINT", None)
        generic_userinfo_endpoint: Final = os.getenv("GENERIC_USERINFO_ENDPOINT", None)
        if generic_client_secret is None:
            missing_vars.append("GENERIC_CLIENT_SECRET")
        if generic_authorization_endpoint is None:
            missing_vars.append("GENERIC_AUTHORIZATION_ENDPOINT")
        if generic_token_endpoint is None:
            missing_vars.append("GENERIC_TOKEN_ENDPOINT")
        if generic_userinfo_endpoint is None:
            missing_vars.append("GENERIC_USERINFO_ENDPOINT")

    # If all required variables are present, return healthy
    if len(missing_vars) == 0:
        return {
            "status": "healthy",
            "sso_configured": True,
            "provider": configured_provider,
            "message": f"{configured_provider.capitalize()} SSO is properly configured",
        }

    # If some variables are missing, return unhealthy
    raise HTTPException(
        status_code=503,
        detail={
            "status": "unhealthy",
            "sso_configured": True,
            "provider": configured_provider,
            "missing_environment_variables": missing_vars,
            "message": f"{configured_provider.capitalize()} SSO is configured but missing required environment variables: {', '.join(missing_vars)}",
        },
    )


def _is_same_origin_return_path(return_to: str) -> bool:
    """True for a strictly relative return path that stays on the gateway's own origin by
    construction, and is therefore safe to honor without a configured ``control_plane_url``.
    Used by the MCP gateway DCR authorize round-trip so a browser sent through login lands
    back on the authorize request.

    Requires a single leading ``/`` (not protocol-relative ``//``), no backslash (browsers
    fold ``\\`` to ``/``, so ``/\\evil.com`` would escape the origin), and no control or
    whitespace characters. Rejecting control chars keeps a ``\\r\\n``/tab-bearing value out
    of the redirect ``Location`` and the ``litellm_cp_return_to`` cookie entirely, rather
    than relying on downstream header encoding to neutralize it."""
    if not return_to.startswith("/") or return_to.startswith("//") or "\\" in return_to:
        return False
    return not any(ord(ch) < 0x20 or ch in (" ", "\x7f") for ch in return_to)


@with_service_target(SSO_SESSIONS_TARGET)
async def sso_return_to_redirect(
    return_to: str | None,
    jwt_token: str,
    redis_usage_cache: "RedisCache | None",
    sso_flow_cache: StateCache,
    request: Request,
) -> RedirectResponse | None:
    """Resolve the post-SSO redirect for a ``return_to``, or None to fall through to the dashboard.

    Two arms, both clearing the one-shot ``litellm_cp_return_to`` cookie:
    - **Same-origin relative path** (the MCP gateway DCR authorize round-trip): set the session cookie
      exactly like the dashboard path, then send the browser back where it came from.
    - **Control-plane cross-origin** (``control_plane_url``): stash the JWT behind a single-use opaque
      code (60s TTL) so the token never lands in browser history/logs; the control plane redeems it via
      ``POST /v3/login/exchange``.

    Extracted from ``get_redirect_response_from_openid`` to keep that method inside the complexity
    budget; behavior is identical to the inline arms it replaces (including letting
    ``_validate_return_to`` raise for a mismatched absolute return_to, as before)."""
    if return_to is None:
        return None

    if _is_same_origin_return_path(return_to):
        redirect_response = RedirectResponse(url=return_to, status_code=303)
        set_session_token_cookie(redirect_response, request, jwt_token)
        redirect_response.delete_cookie("litellm_cp_return_to")
        return redirect_response

    if SSOAuthenticationHandler.validate_return_to(return_to):
        code: Final = secrets.token_urlsafe(32)
        cache_key: Final = f"login_code:{code}"
        cache_value: Final = {"token": jwt_token, "redirect_url": return_to}
        if redis_usage_cache is not None:
            await redis_usage_cache.async_set_cache(key=cache_key, value=cache_value, ttl=60)
        else:
            await sso_flow_cache.async_set_cache(key=cache_key, value=cache_value, ttl=60)

        separator: Final = "&" if "?" in return_to else "?"
        redirect_url: Final = return_to + separator + urlencode({"login": "success", "code": code})
        verbose_proxy_logger.info("Cross-origin SSO: redirecting to control plane with login code")
        redirect_response = RedirectResponse(url=redirect_url, status_code=303)
        redirect_response.delete_cookie("litellm_cp_return_to")
        return redirect_response

    return None


_sso_return_to_redirect: Final = sso_return_to_redirect


def set_session_token_cookie(response: Response, request: Request, jwt_token: str) -> None:
    """Set the ``token`` session cookie shared by every sign-in path.

    Not HttpOnly: the dashboard reads this cookie via ``document.cookie`` to
    populate its own Authorization headers (see
    ``litellm/ui/litellm-dashboard/src/utils/cookieUtils.ts``), so marking it
    HttpOnly would break login. Secure is still required whenever the public
    origin is HTTPS, resolved the same trust-aware way as every other
    litellm cookie."""
    response.set_cookie(
        key="token",
        value=jwt_token,
        secure=IPAddressUtils.is_request_https(request),
        httponly=False,
        samesite="lax",
    )


def _persist_return_to_cookie(response: Response, return_to: str | None, request: Request) -> None:
    """Best-effort: persist a SAFE ``return_to`` on ``response`` as the one-shot ``litellm_cp_return_to``
    cookie so ANY sign-in path — SSO / Okta / generic OR the username/password form — can resume there
    afterwards. THIS is the single source of truth, called by every sign-in branch so they cannot
    diverge (a per-branch reimplementation is exactly how the two drifted before). Honors a strictly
    relative same-origin path, and (when ``control_plane_url`` is configured) a return_to matching that
    origin. It NEVER raises: a mismatched or invalid ``return_to`` is simply not stored, so it can never
    block sign-in — the login entrypoint must always render."""
    if return_to is None:
        return
    try:
        safe: Final = _is_same_origin_return_path(return_to) or SSOAuthenticationHandler.validate_return_to(return_to)
    except HTTPException:
        return  # a non-matching absolute return_to is ignored, never blocks sign-in
    sealed: Final = _seal_return_to(return_to) if safe else None
    if sealed is not None:
        response.set_cookie(
            key="litellm_cp_return_to",
            value=sealed,
            max_age=600,
            httponly=True,
            samesite="lax",
            secure=IPAddressUtils.is_request_https(request),
        )


def _seal_return_to(return_to: str) -> str | None:
    """``return_to`` sealed under the salt key as an opaque cookie value. The plaintext URL carries the
    client's loopback ``redirect_uri`` (``http://127.0.0.1:<port>/...`` for Codex or Claude Code), which
    edge firewalls read as an SSRF probe and block before the proxy sees the request. None when there
    is no salt or master key yet, so the login entrypoint still renders."""
    from litellm.proxy.common_utils.encrypt_decrypt_utils import encrypt_bearer_token

    try:
        return encrypt_bearer_token(return_to, prefix=CP_RETURN_TO_COOKIE_PREFIX)
    except ValueError:
        return None


def _clear_rejected_return_to_cookie(response: Response, request: Request) -> None:
    """Expire a ``litellm_cp_return_to`` that ``read_return_to_cookie`` rejected (plaintext, stale, or sealed
    under another key) so the browser stops replaying it until it expires on its own."""
    if "litellm_cp_return_to" in request.cookies:
        response.delete_cookie("litellm_cp_return_to")


def _dashboard_redirect_response(request: Request, jwt_token: str, litellm_dashboard_ui: str) -> RedirectResponse:
    """The post-SSO dashboard landing, used when there is no honored ``return_to``. Sets the session
    cookie and expires a ``litellm_cp_return_to`` the reader rejected."""
    verbose_proxy_logger.info("Redirecting to %s", litellm_dashboard_ui)
    redirect_response: Final = RedirectResponse(url=litellm_dashboard_ui, status_code=303)
    set_session_token_cookie(redirect_response, request, jwt_token)
    _clear_rejected_return_to_cookie(redirect_response, request)
    return redirect_response


def read_return_to_cookie(request: Request) -> str | None:
    """The ``return_to`` this proxy sealed into ``litellm_cp_return_to``, or None when the cookie is
    missing, was not sealed here, or was tampered with."""
    from litellm.proxy.common_utils.encrypt_decrypt_utils import decrypt_bearer_token

    sealed: Final = request.cookies.get("litellm_cp_return_to")
    return None if sealed is None else decrypt_bearer_token(sealed, prefix=CP_RETURN_TO_COOKIE_PREFIX)


def _is_blank_sso_user_id(user_id: object) -> bool:
    return isinstance(user_id, str) and not user_id.strip()


def _require_sso_user_id(user_id: object) -> str:
    """Return a nonblank SSO user id or reject the login with a 401"""
    if not isinstance(user_id, str) or _is_blank_sso_user_id(user_id):
        verbose_proxy_logger.warning("SSO login rejected: the sign-in did not resolve to a user id")
        raise HTTPException(status_code=401, detail="SSO login failed: this sign-in did not resolve to a user id")
    return user_id


class SSOAuthenticationHandler:
    """
    Handler for SSO Authentication across all SSO providers
    """

    @staticmethod
    def validate_return_to(return_to: str) -> bool:
        """
        Validate that return_to matches the configured control_plane_url origin.

        Returns True if return_to is valid and should be used.
        Returns False if control_plane_url is not configured (return_to is ignored).
        Raises HTTPException(400) if return_to origin does not match control_plane_url origin.
        """
        from litellm.proxy.proxy_server import general_settings

        control_plane_url: Final = general_settings.get("control_plane_url")
        if control_plane_url is None:
            return False

        def _origin(url: str) -> tuple[str, str, int]:
            parsed: Final = urlparse(url)
            scheme: Final = (parsed.scheme or "").lower()
            hostname: Final = (parsed.hostname or "").lower()
            default_port: Final = 443 if scheme == "https" else 80
            port: Final = parsed.port if parsed.port is not None else default_port
            return (scheme, hostname, port)

        if _origin(return_to) != _origin(control_plane_url):
            raise HTTPException(
                status_code=400,
                detail="return_to does not match the configured control_plane_url",
            )

        return True

    _validate_return_to = validate_return_to

    @staticmethod
    async def get_sso_login_redirect(
        redirect_url: str,
        google_client_id: str | None = None,
        microsoft_client_id: str | None = None,
        generic_client_id: str | None = None,
        state: str | None = None,
        request: Request | None = None,
        retention_enabled: RetentionCheck | None = None,
    ) -> RedirectResponse | None:
        """
        Step 1. Call Get Login Redirect for the SSO provider. Send the redirect response to `redirect_url`

        Args:
            redirect_url (str): The URL to redirect the user to after login
            google_client_id (Optional[str], optional): The Google Client ID. Defaults to None.
            microsoft_client_id (Optional[str], optional): The Microsoft Client ID. Defaults to None.
            generic_client_id (Optional[str], optional): The Generic Client ID. Defaults to None.
            request: Optional FastAPI request, used to drive the ``Secure``
                attribute on the ``litellm_oauth_state`` CSRF cookie.
            retention_enabled: Whether an ``oauth2_id_jag`` server exists, deciding if the Google and
                Microsoft logins ask the IdP for a refresh token. Defaults to the store's own check.

        Returns:
            RedirectResponse: The redirect response from the SSO provider.
        """
        # Google SSO Auth
        if google_client_id is not None:
            google_client_secret: Final = os.getenv("GOOGLE_CLIENT_SECRET", None)
            if google_client_secret is None:
                raise ProxyException(
                    message="GOOGLE_CLIENT_SECRET not set. Set it in .env file",
                    type=ProxyErrorTypes.auth_error,
                    param="GOOGLE_CLIENT_SECRET",
                    code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                )
            google_sso: Final = LiteLLMGoogleSSO(
                client_id=google_client_id,
                client_secret=google_client_secret,
                redirect_uri=redirect_url,
            )
            verbose_proxy_logger.info(
                "In /google-login/key/generate, \nGOOGLE_REDIRECT_URI: %s\nGOOGLE_CLIENT_ID: %s",
                redirect_url,
                google_client_id,
            )
            google_params: Final = (
                dict(GOOGLE_REFRESH_TOKEN_PARAMS) if await login_asks_for_refresh_token(retention_enabled) else None
            )
            with google_sso:
                return await google_sso.get_login_redirect(state=state, params=google_params)
        # Microsoft SSO Auth
        elif microsoft_client_id is not None:
            microsoft_client_secret: Final = await async_get_secret_str_with_env_fallback("MICROSOFT_CLIENT_SECRET")
            microsoft_tenant: Final = os.getenv("MICROSOFT_TENANT", None)
            if not microsoft_client_secret:
                raise ProxyException(
                    message="MICROSOFT_CLIENT_SECRET not set. Set it in .env file or configured secret manager",
                    type=ProxyErrorTypes.auth_error,
                    param="MICROSOFT_CLIENT_SECRET",
                    code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                )
            microsoft_sso: Final = CustomMicrosoftSSO(
                client_id=microsoft_client_id,
                client_secret=microsoft_client_secret,
                tenant=microsoft_tenant,
                redirect_uri=redirect_url,
                allow_insecure_http=True,
                scope=(
                    [*CustomMicrosoftSSO.scope, MICROSOFT_REFRESH_TOKEN_SCOPE]
                    if await login_asks_for_refresh_token(retention_enabled)
                    else None
                ),
            )
            with microsoft_sso:
                return await microsoft_sso.get_login_redirect(state=state)
        elif generic_client_id is not None:
            from fastapi_sso.sso.base import DiscoveryDocument
            from fastapi_sso.sso.generic import create_provider

            generic_client_secret: Final = os.getenv("GENERIC_CLIENT_SECRET", None)
            generic_scope: Final = os.getenv("GENERIC_SCOPE", "openid email profile").split(" ")
            generic_authorization_endpoint: Final = os.getenv("GENERIC_AUTHORIZATION_ENDPOINT", None)
            generic_token_endpoint: Final = os.getenv("GENERIC_TOKEN_ENDPOINT", None)
            generic_userinfo_endpoint: Final = os.getenv("GENERIC_USERINFO_ENDPOINT", None)
            if generic_client_secret is None:
                raise ProxyException(
                    message="GENERIC_CLIENT_SECRET not set. Set it in .env file",
                    type=ProxyErrorTypes.auth_error,
                    param="GENERIC_CLIENT_SECRET",
                    code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                )
            if generic_authorization_endpoint is None:
                raise ProxyException(
                    message="GENERIC_AUTHORIZATION_ENDPOINT not set. Set it in .env file",
                    type=ProxyErrorTypes.auth_error,
                    param="GENERIC_AUTHORIZATION_ENDPOINT",
                    code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                )
            if generic_token_endpoint is None:
                raise ProxyException(
                    message="GENERIC_TOKEN_ENDPOINT not set. Set it in .env file",
                    type=ProxyErrorTypes.auth_error,
                    param="GENERIC_TOKEN_ENDPOINT",
                    code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                )
            if generic_userinfo_endpoint is None:
                raise ProxyException(
                    message="GENERIC_USERINFO_ENDPOINT not set. Set it in .env file",
                    type=ProxyErrorTypes.auth_error,
                    param="GENERIC_USERINFO_ENDPOINT",
                    code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                )
            verbose_proxy_logger.debug(
                "authorization_endpoint: %s\ntoken_endpoint: %s\nuserinfo_endpoint: %s",
                generic_authorization_endpoint,
                generic_token_endpoint,
                generic_userinfo_endpoint,
            )
            verbose_proxy_logger.debug(
                "GENERIC_REDIRECT_URI: %s\nGENERIC_CLIENT_ID: %s\n", redirect_url, generic_client_id
            )
            discovery: Final = DiscoveryDocument(
                authorization_endpoint=generic_authorization_endpoint,
                token_endpoint=generic_token_endpoint,
                userinfo_endpoint=generic_userinfo_endpoint,
            )
            SSOProvider: Final = create_provider(name="oidc", discovery_document=discovery)
            generic_sso: Final = SSOProvider(
                client_id=generic_client_id,
                client_secret=generic_client_secret,
                redirect_uri=redirect_url,
                allow_insecure_http=True,
                scope=generic_scope,
            )
            return await SSOAuthenticationHandler.get_generic_sso_redirect_response(
                generic_sso=generic_sso,
                state=state,
                generic_authorization_endpoint=generic_authorization_endpoint,
                request=request,
            )
        raise ValueError(
            "Unknown SSO provider. Please setup SSO with client IDs https://docs.litellm.ai/docs/proxy/admin_ui_sso"
        )

    @staticmethod
    @with_service_target(SSO_SESSIONS_TARGET)
    async def get_generic_sso_redirect_response(
        generic_sso: _GenericSSOProvider,
        state: str | None = None,
        generic_authorization_endpoint: str | None = None,
        request: Request | None = None,
    ) -> RedirectResponse | None:
        """
        Get the redirect response for Generic SSO
        """
        from urllib.parse import parse_qs, urlencode, urlparse, urlunparse

        from litellm.proxy.proxy_server import redis_usage_cache, sso_flow_cache

        with generic_sso:
            # State is bound to the caller's browser via a ``litellm_oauth_state``
            # HttpOnly cookie set on the redirect response below; the SSO
            # callback validates the URL ``state`` against that cookie before
            # completing the PKCE token exchange.  Without this binding, an
            # attacker who pre-mints a state + a cached PKCE verifier can hand
            # the link to a victim and capture the resulting access token
            # (Login CSRF / token theft).
            (
                redirect_params,
                code_verifier,
            ) = SSOAuthenticationHandler._get_generic_sso_redirect_params(
                state=state,
                generic_authorization_endpoint=generic_authorization_endpoint,
            )

            # Separate PKCE params from state params (fastapi-sso doesn't accept code_challenge)
            pkce_keys: Final = ("code_challenge", "code_challenge_method")
            pkce_params: Final = {key: value for key, value in redirect_params.items() if key in pkce_keys}
            state_only_params: Final = {key: value for key, value in redirect_params.items() if key not in pkce_keys}

            # Get the redirect response from fastapi-sso with only state param
            redirect_response: Final = await generic_sso.get_login_redirect(**state_only_params)

            # If PKCE is enabled, add PKCE parameters to the redirect URL
            if code_verifier and "state" in redirect_params:
                # Store code_verifier in cache (10 min TTL). Wrap in dict for proper
                # JSON serialization in Redis. Use Redis when available so callbacks
                # landing on another pod can retrieve it (multi-pod SSO).
                cache_key: Final = f"pkce_verifier:{redirect_params['state']}"
                if redis_usage_cache is not None:
                    await redis_usage_cache.async_set_cache(
                        key=cache_key,
                        value={"code_verifier": code_verifier},
                        ttl=600,
                    )
                else:
                    await sso_flow_cache.async_set_cache(
                        key=cache_key,
                        value={"code_verifier": code_verifier},
                        ttl=600,
                    )
                verbose_proxy_logger.debug("PKCE code_verifier stored in cache (TTL: 600s)")

                # Add PKCE parameters to the authorization URL
                if pkce_params:
                    parsed_url: Final = urlparse(str(redirect_response.headers["location"]))
                    query_params: Final = parse_qs(parsed_url.query)

                    # Add PKCE parameters
                    for key, value in pkce_params.items():
                        query_params[key] = [value]

                    # Reconstruct the URL with PKCE parameters
                    new_query: Final = urlencode(query_params, doseq=True)
                    new_url: Final = urlunparse(
                        (
                            parsed_url.scheme,
                            parsed_url.netloc,
                            parsed_url.path,
                            parsed_url.params,
                            new_query,
                            parsed_url.fragment,
                        )
                    )

                    # Update the redirect response
                    redirect_response.headers["location"] = new_url

                # Bind state to the user's browser session.  The /callback
                # handler validates the URL ``state`` against this cookie via
                # ``secrets.compare_digest`` before exchanging the PKCE
                # code_verifier.  Only set the cookie when PKCE is in use
                # (i.e. inside this ``code_verifier`` branch) so two
                # concurrent SSO sessions — one PKCE, one plain — cannot
                # overwrite each other's state cookie.
                state_value: Final = redirect_params.get("state")
                if state_value:
                    # Production-safe default: require HTTPS for the
                    # CSRF-protection cookie unless we can prove the
                    # incoming request is HTTP (local dev).  Without
                    # ``Secure`` the cookie is sent over plain HTTP,
                    # letting a network observer read and replay the
                    # state value and bypass this protection. Trust-aware:
                    # honors PROXY_BASE_URL / a trusted reverse proxy's
                    # X-Forwarded-Proto instead of only the literal scheme
                    # litellm sees on the wire.
                    secure_flag: Final = request is None or IPAddressUtils.is_request_https(request)
                    redirect_response.set_cookie(
                        key="litellm_oauth_state",
                        value=state_value,
                        max_age=600,
                        httponly=True,
                        samesite="lax",
                        secure=secure_flag,
                    )
            return redirect_response

    @staticmethod
    def _get_generic_sso_redirect_params(
        state: str | None = None,
        generic_authorization_endpoint: str | None = None,
    ) -> tuple[dict[str, str], str | None]:
        """
        Get redirect parameters for Generic SSO with proper state priority handling.
        Optionally generates PKCE parameters if GENERIC_CLIENT_USE_PKCE is enabled.

        Priority order:
        1. CLI state (if provided)
        2. GENERIC_CLIENT_STATE environment variable
        3. Generated UUID (required by Okta and most OAuth providers)


        Args:
            state: Optional state parameter (e.g., CLI state)
            generic_authorization_endpoint: Authorization endpoint URL

        Returns:
            Tuple[dict, Optional[str]]:
                - Redirect parameters for SSO login (may include PKCE params)
                - code_verifier (if PKCE is enabled, None otherwise)
        """
        redirect_params: Final = {}
        code_verifier: str | None = None

        if state:
            # CLI state takes priority
            # the litellm proxy cli sends the "state" parameter to the proxy server for auth. We should maintain the state parameter for the cli if it is provided
            redirect_params["state"] = state
        else:
            generic_client_state: Final = os.getenv("GENERIC_CLIENT_STATE", None)
            if generic_client_state:
                redirect_params["state"] = generic_client_state
            else:
                redirect_params["state"] = uuid.uuid4().hex

        # Handle PKCE (Proof Key for Code Exchange) if enabled
        # Set GENERIC_CLIENT_USE_PKCE=true to enable PKCE for enhanced OAuth security
        use_pkce: Final = os.getenv("GENERIC_CLIENT_USE_PKCE", "false").lower() == "true"

        if use_pkce:
            (
                code_verifier,
                code_challenge,
            ) = SSOAuthenticationHandler.generate_pkce_params()
            redirect_params["code_challenge"] = code_challenge
            redirect_params["code_challenge_method"] = "S256"
            verbose_proxy_logger.debug("PKCE enabled for authorization request")

        return redirect_params, code_verifier

    @staticmethod
    def should_use_sso_handler(
        google_client_id: str | None = None,
        microsoft_client_id: str | None = None,
        generic_client_id: str | None = None,
    ) -> bool:
        if google_client_id is not None or microsoft_client_id is not None or generic_client_id is not None:
            return True
        return False

    @staticmethod
    def get_redirect_url_for_sso(
        request: Request,
        sso_callback_route: str,
        existing_key: str | None = None,
    ) -> str:
        """
        Get the redirect URL for SSO

        Note: existing_key is not added to the URL to avoid changing the callback URL.
        It should be passed via the state parameter instead.
        """
        from litellm.proxy.utils import get_custom_url

        redirect_url = get_custom_url(request_base_url=str(request.base_url))
        if redirect_url.endswith("/"):
            redirect_url += sso_callback_route
        else:
            redirect_url += "/" + sso_callback_route

        return redirect_url

    @staticmethod
    async def upsert_sso_user(
        result: CustomOpenID | OpenID | Mapping[str, object] | None,
        user_info: NewUserResponse | LiteLLM_UserTable | None,
        user_email: str | None,
        user_defined_values: SSOUserDefinedValues | None,
        prisma_client: PrismaClient,
        raise_database_outage: bool = False,
        role_from_handler: bool = False,
    ):
        """
        Connects the SSO Users to the User Table in LiteLLM DB

        - If user on LiteLLM DB, update the user_email and user_role (if SSO provides valid role) with the SSO values
        - If user not on LiteLLM DB, insert the user into LiteLLM DB
        """
        try:
            if user_info is not None:
                user_id: Final = user_info.user_id
                sso_update_data: Final = _build_sso_user_update_data(
                    result=result,
                    user_email=user_email,
                    user_id=user_id,
                    existing_user_alias=user_info.user_alias if isinstance(user_info, LiteLLM_UserTable) else None,
                )
                update_data: Final = (
                    _with_handler_role(sso_update_data, user_defined_values.get("user_role"))
                    if role_from_handler and user_defined_values is not None
                    else sso_update_data
                )

                await _user_meta_db(UserRepository(prisma_client)).update_many(
                    where={"user_id": user_id}, data=update_data
                )
            else:
                verbose_proxy_logger.info("user not in DB, inserting user into LiteLLM DB")
                # user not in DB, insert User into LiteLLM DB
                user_info = await _insert_sso_user_or_find_concurrent_insert(
                    insert=insert_sso_user(result_openid=result, user_defined_values=user_defined_values),
                    user_id=None if user_defined_values is None else user_defined_values.get("user_id"),
                    prisma_client=prisma_client,
                )
            return user_info
        except _SSOUserAdmissionError:
            raise
        except Exception as e:
            if (
                user_info is None
                and raise_database_outage
                and PrismaDBExceptionHandler.is_database_service_unavailable_error_in_chain(e)
            ):
                raise
            verbose_proxy_logger.exception("Error upserting SSO user into LiteLLM DB: %s", e)
            return user_info

    @staticmethod
    async def add_user_to_teams_from_sso_response(
        result: CustomOpenID | OpenID | Mapping[str, object] | None,
        user_info: NewUserResponse | LiteLLM_UserTable | None,
    ):
        """
        Adds the user as a team member to the teams specified in the SSO responses `team_ids` field


        The `team_ids` field is populated by litellm after processing the SSO response
        """
        if user_info is None:
            verbose_proxy_logger.debug("User not found in LiteLLM DB, skipping team member addition")
            return
        sso_teams: Final = result.team_ids if isinstance(result, CustomOpenID) else []
        await add_missing_team_member(
            user_info=user_info,
            sso_teams=sso_teams,
            team_id_to_upsert=result.team_id_to_upsert if isinstance(result, CustomOpenID) else None,
        )

    @staticmethod
    def verify_user_in_restricted_sso_group(
        general_settings: Mapping[str, object],
        result: CustomOpenID | OpenID | Mapping[str, object] | None,
        received_response: Mapping[str, object] | None,
    ) -> Literal[True]:
        """
        when ui_access_mode.type == "restricted_sso_group":

        - result.team_ids should contain the restricted_sso_group
        - if not, raise a ProxyException
        - if so, return True
        - if result.team_ids is None, return False
        - if result.team_ids is an empty list, return False
        - if result.team_ids is a list, return True if the restricted_sso_group is in the list, otherwise return False
        """

        ui_access_mode: Final = cast(dict | str | None, general_settings.get("ui_access_mode"))

        if ui_access_mode is None:
            return True
        if isinstance(ui_access_mode, str):
            return True
        team_ids: Final = getattr(result, "team_ids", [])

        if ui_access_mode.get("type") == "restricted_sso_group":
            restricted_sso_group: Final = ui_access_mode.get("restricted_sso_group")
            if restricted_sso_group not in team_ids:
                raise ProxyException(
                    message=f"User is not in the restricted SSO group: {restricted_sso_group}. User groups: {team_ids}. Received SSO response: {received_response}",
                    type=ProxyErrorTypes.auth_error,
                    param="restricted_sso_group",
                    code=status.HTTP_403_FORBIDDEN,
                )
        return True

    @staticmethod
    async def create_litellm_team_from_sso_group(
        litellm_team_id: str,
        litellm_team_name: str | None = None,
    ):
        """
        Creates a Litellm Team from a SSO Group ID

        Your SSO provider might have groups that should be created on LiteLLM

        Use this helper to create a Litellm Team from a SSO Group ID

        Args:
            litellm_team_id (str): The ID of the Litellm Team
            litellm_team_name (Optional[str]): The name of the Litellm Team
        """
        from litellm.proxy.proxy_server import prisma_client

        if prisma_client is None:
            raise ProxyException(
                message="Prisma client not found. Set it in the proxy_server.py file",
                type=ProxyErrorTypes.auth_error,
                param="prisma_client",
                code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            )
        try:
            team_obj: Final = await _team_detail_db(TeamRepository(prisma_client)).find_first(
                where={"team_id": litellm_team_id}
            )
            verbose_proxy_logger.debug("Team object: %s", team_obj)

            # only create a new team if it doesn't exist
            if team_obj:
                verbose_proxy_logger.debug("Team already exists: %s - %s", litellm_team_id, litellm_team_name)
                return

            team_request: NewTeamRequest = NewTeamRequest(
                team_id=litellm_team_id,
                team_alias=litellm_team_name,
            )
            if litellm.default_team_params:
                team_request = SSOAuthenticationHandler._cast_and_deepcopy_litellm_default_team_params(
                    default_team_params=litellm.default_team_params,
                    litellm_team_id=litellm_team_id,
                    litellm_team_name=litellm_team_name,
                    team_request=team_request,
                )

            await new_team(
                data=team_request,
                # params used for Audit Logging
                http_request=Request(scope={"type": "http", "method": "POST"}),
                user_api_key_dict=UserAPIKeyAuth(
                    token="",
                    key_alias=f"litellm.{MicrosoftSSOHandler.__name__}",
                ),
            )
        except Exception as e:
            verbose_proxy_logger.exception("Error creating Litellm Team: %s", e)

    @staticmethod
    def _cast_and_deepcopy_litellm_default_team_params(
        default_team_params: DefaultTeamSSOParams | Mapping[str, object],
        team_request: NewTeamRequest,
        litellm_team_id: str,
        litellm_team_name: str | None = None,
    ) -> NewTeamRequest:
        """
        Casts and deepcopies the litellm.default_team_params to a NewTeamRequest object

        - Ensures we create a new DefaultTeamSSOParams object
        - Handle the case where litellm.default_team_params is a dict or a DefaultTeamSSOParams object
        - Adds the litellm_team_id and litellm_team_name to the DefaultTeamSSOParams object
        """
        if isinstance(default_team_params, dict):
            _team_request: Final = deepcopy(default_team_params)
            _team_request["team_id"] = litellm_team_id
            _team_request["team_alias"] = litellm_team_name
            team_request = NewTeamRequest.model_validate(_team_request)
        elif isinstance(litellm.default_team_params, DefaultTeamSSOParams):
            _default_team_params: Final = deepcopy(litellm.default_team_params)
            _new_team_request: Final = team_request.model_dump()
            _new_team_request.update(_default_team_params)
            team_request = NewTeamRequest.model_validate(_new_team_request)
        return team_request

    @staticmethod
    def get_cli_state(
        source: str | None,
        key: str | None,
        existing_key: str | None = None,
        user_code: str | None = None,
    ) -> str | None:
        """
        Checks the request 'source' if a cli state token was passed in

        This is used to authenticate through the CLI login flow.

        The state parameter format is: {PREFIX}:{login_id}[:{user_code}]
        - The state parameter is used to pass data through the OAuth flow without changing the callback URL
        - user_code is appended only for the opt-in verification_uri_complete flow so the verify page can pre-fill it
        """
        from litellm.constants import (
            LITELLM_CLI_SESSION_TOKEN_PREFIX,
        )

        if source == LITELLM_CLI_SOURCE_IDENTIFIER and key:
            if _is_valid_cli_sso_user_code(user_code):
                return f"{LITELLM_CLI_SESSION_TOKEN_PREFIX}:{key}:{user_code}"
            return f"{LITELLM_CLI_SESSION_TOKEN_PREFIX}:{key}"
        else:
            return None

    _get_cli_state = get_cli_state

    @staticmethod
    def get_user_email_and_id_from_result(
        result: OpenID | Mapping[str, object] | None,
        generic_client_id: str | None = None,
    ) -> ParsedOpenIDResult:
        """
        Gets the user email and id from the OpenID result after validating the email domain
        """
        user_email: str | None = normalize_email(getattr(result, "email", None))
        user_id: str | None = getattr(result, "id", None) if result is not None else None
        user_role: str | None = None

        _check_dashboard_email_domain(user_email)

        # Extract user_role from result (works for all SSO providers)
        if result is not None:
            _user_role: Final = getattr(result, "user_role", None)
            if _user_role is not None:
                # Convert enum to string if needed
                user_role = _user_role.value if isinstance(_user_role, LitellmUserRoles) else _user_role
                verbose_proxy_logger.debug("Extracted user_role from SSO result: %s", user_role)

        # generic client id - override with custom attribute name if specified
        if generic_client_id is not None and result is not None:
            generic_user_role_attribute_name: Final = os.getenv("GENERIC_USER_ROLE_ATTRIBUTE", "role")
            user_id = getattr(result, "id", None)
            user_email = normalize_email(getattr(result, "email", None))
            if user_role is None:
                _role_from_attr: Final = getattr(result, generic_user_role_attribute_name, None)
                if _role_from_attr is not None:
                    # Convert enum to string if needed
                    user_role = (
                        _role_from_attr.value if isinstance(_role_from_attr, LitellmUserRoles) else _role_from_attr
                    )

        if user_id is None and result is not None:
            _first_name: Final = getattr(result, "first_name", "") or ""
            _last_name: Final = getattr(result, "last_name", "") or ""
            user_id = _first_name + _last_name

        if user_email is not None and (user_id is None or not user_id.strip()):
            user_id = user_email

        return ParsedOpenIDResult(
            user_email=user_email,
            user_id=user_id,
            user_role=user_role,
        )

    _get_user_email_and_id_from_result = get_user_email_and_id_from_result

    @staticmethod
    async def get_redirect_response_from_openid(
        result: OpenID | Mapping[str, object] | CustomOpenID,
        request: Request,
        received_response: dict[str, object] | None = None,
        generic_client_id: str | None = None,
        ui_access_mode: Mapping[str, object] | None = None,
        access_token_payload: dict[str, object] | None = None,
        jwt_handler: ClaimReading | None = None,
        return_to: str | None = None,
        sso_assertion: SSOIdentityAssertion | None = None,
    ) -> RedirectResponse:

        from litellm.proxy.proxy_server import (
            general_settings,
            generate_key_helper_fn,
            master_key,
            premium_user,
            proxy_logging_obj,
            redis_usage_cache,
            sso_flow_cache,
            user_api_key_cache,
        )
        from litellm.proxy.utils import get_prisma_client_or_throw
        from litellm.types.proxy.ui_sso import ReturnedUITokenObject

        prisma_client: Final = get_prisma_client_or_throw("Prisma client is None, connect a database to your proxy")

        # User is Authe'd in - generate key for the UI to access Proxy
        parsed_openid_result: Final = SSOAuthenticationHandler.get_user_email_and_id_from_result(
            result=result, generic_client_id=generic_client_id
        )
        user_email: Final = parsed_openid_result.get("user_email")
        user_id = parsed_openid_result.get("user_id")
        user_role = parsed_openid_result.get("user_role")
        verbose_proxy_logger.info("SSO callback result: %s", result)

        user_info = None
        user_id_models: Final[list[str]] = []
        max_internal_user_budget: Final = litellm.max_internal_user_budget
        internal_user_budget_duration: Final = litellm.internal_user_budget_duration

        # User might not be already created on first generation of key
        # But if it is, we want their models preferences
        user_defined_values: SSOUserDefinedValues | None = None

        custom_sso_handler: Final = _configured_custom_sso()
        if custom_sso_handler is not None:
            if inspect.iscoroutinefunction(custom_sso_handler):
                user_defined_values = await custom_sso_handler(result)
            else:
                raise ValueError("user_custom_sso must be a coroutine function")
        elif user_id is not None:
            user_defined_values = SSOUserDefinedValues(
                models=user_id_models,
                user_id=user_id,
                user_email=user_email,
                max_budget=max_internal_user_budget,
                user_role=user_role,
                budget_duration=internal_user_budget_duration,
            )

        # (IF SET) Verify user is in restricted SSO group
        SSOAuthenticationHandler.verify_user_in_restricted_sso_group(
            general_settings=general_settings,
            result=result,
            received_response=received_response,
        )

        if custom_sso_handler is None:
            _require_sso_user_id(user_id)

        sent_user_id: Final = _strip_rule_sent_user_id(user_defined_values)
        await _refuse_deactivated_sent_user_id(sent_user_id)

        user_info = await get_user_info_from_db(
            result=result,
            prisma_client=prisma_client,
            user_api_key_cache=user_api_key_cache,
            proxy_logging_obj=proxy_logging_obj,
            user_email=user_email,
            user_defined_values=user_defined_values,
            alternate_user_id=user_id,
        )

        # Sync user role from JWT claims via jwt_litellm_role_map (if configured).
        # This ensures SSO users get the same role mapping as API/JWT users.
        # Use the decoded access_token_payload (not received_response) because
        # custom role claims (e.g. custom_roles) are encoded inside the JWT
        # access token, which is stripped from received_response.
        await _sync_user_role_from_jwt_role_map(
            jwt_handler=jwt_handler,
            received_response=access_token_payload or received_response,
            user_info=user_info,
            prisma_client=prisma_client,
            user_api_key_cache=user_api_key_cache,
            user_defined_values=user_defined_values,
        )

        user_defined_values = apply_user_info_values_to_sso_user_defined_values(
            user_info=user_info, user_defined_values=user_defined_values
        )

        if user_defined_values is None:
            raise Exception(
                "Unable to map user identity to known values. 'user_defined_values' is None. File an issue - https://github.com/BerriAI/litellm/issues"
            )

        verbose_proxy_logger.info("user_defined_values for creating ui key: %s", user_defined_values)

        resolved_user_id: Final = _require_sso_user_id(user_defined_values["user_id"])
        session_sent_user_id: Final = _session_sent_user_id(sent_user_id, resolved_user_id)
        response: Final = await generate_key_helper_fn(
            llm_router=None,
            request_type="key",
            duration=LITELLM_UI_SESSION_DURATION,
            key_max_budget=litellm.max_ui_session_budget,
            aliases={},
            config={},
            spend=0,
            team_id="litellm-dashboard",
            models=user_defined_values["models"],
            user_id=resolved_user_id if session_sent_user_id is None else session_sent_user_id,
            user_email=user_defined_values["user_email"],
            user_role=user_defined_values["user_role"],
            max_budget=user_defined_values["max_budget"],
            budget_duration=user_defined_values["budget_duration"],
            table_name="key",
            actor=(
                UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN)
                if user_info is not None and user_info.user_id == user_defined_values["user_id"]
                else None
            ),
        )

        key = response["token"]

        user_role = user_defined_values["user_role"] or LitellmUserRoles.INTERNAL_USER_VIEW_ONLY.value
        user_role = await check_and_update_if_proxy_admin_id(
            user_role=user_role, user_id=resolved_user_id, prisma_client=prisma_client
        )

        verbose_proxy_logger.debug("user_role: %s; ui_access_mode: %s", user_role, ui_access_mode)
        ## CHECK IF ROLE ALLOWED TO USE PROXY ##
        is_admin_only_access: Final = check_is_admin_only_access(ui_access_mode or {})
        if is_admin_only_access:
            has_access: Final = has_admin_ui_access(user_role or "")
            if not has_access:
                raise HTTPException(
                    status_code=401,
                    detail={
                        "error": f"User not allowed to access proxy. User role={user_role}, proxy mode={ui_access_mode}"
                    },
                )

        from litellm.proxy.management_endpoints.sso.agent_subject_enrollment import enroll_microsoft_subject

        await enroll_microsoft_subject(
            request.scope.get("litellm_microsoft_interactive_subject"), resolved_user_id, prisma_client
        )

        retained_assertion: Final = await exchange_login_assertion_if_configured(sso_assertion)
        await retain_sso_identity_assertion_for_ema(user_id=resolved_user_id, assertion=retained_assertion)
        await warn_if_id_jag_assertion_uncaptured(sso_assertion)

        session_user_role: Final = user_role or LitellmUserRoles.INTERNAL_USER_VIEW_ONLY.value
        disabled_non_admin_personal_key_creation: Final = get_disabled_non_admin_personal_key_creation(
            await _role_enforced_on_key_creation(
                prisma_client,
                resolved_user_id,
                session_user_role,
                (user_defined_values["user_role"] or session_user_role)
                if get_secret_bool("EXPERIMENTAL_UI_LOGIN")
                else None,
            )
        )
        litellm_dashboard_ui = get_browser_redirect_url(request_base_url=str(request.base_url), route="ui/")

        if get_secret_bool("EXPERIMENTAL_UI_LOGIN"):
            _user_info: LiteLLM_UserTable | None = None
            if user_defined_values is not None and user_defined_values["user_id"] is not None:
                _user_info = LiteLLM_UserTable(
                    user_id=user_defined_values["user_id"],
                    user_role=user_defined_values["user_role"] or user_role,
                    models=[],
                    max_budget=litellm.max_ui_session_budget,
                )
            if _user_info is None:
                raise HTTPException(
                    status_code=401,
                    detail={"error": "User Information is required for experimental UI login"},
                )

            key = ExperimentalUIJWTToken.get_experimental_ui_login_jwt_auth_token(
                _user_info, original_user_id=session_sent_user_id
            )

        returned_ui_token_object: Final = ReturnedUITokenObject(
            user_id=resolved_user_id,
            key=key,
            user_email=user_email,
            user_role=session_user_role,
            login_method="sso",
            premium_user=premium_user,
            auth_header_name=general_settings.get("litellm_key_header_name", "Authorization"),
            disabled_non_admin_personal_key_creation=disabled_non_admin_personal_key_creation,
            server_root_path=get_server_root_path(),
            password_reset_required=False,
        )

        from litellm.proxy.auth.login_utils import encode_ui_session_jwt

        jwt_token: Final = encode_ui_session_jwt(returned_ui_token_object, master_key or "")

        # Post-SSO return_to handling (the same-origin DCR round-trip and the control-plane
        # cross-origin code exchange) lives in one shared helper so this method stays inside the
        # complexity budget. None falls through to the dashboard redirect below.
        return_to_redirect: Final = await sso_return_to_redirect(
            return_to=return_to,
            jwt_token=jwt_token,
            redis_usage_cache=redis_usage_cache,
            sso_flow_cache=sso_flow_cache,
            request=request,
        )
        if return_to_redirect is not None:
            return return_to_redirect

        litellm_dashboard_ui += "?login=success"
        return _dashboard_redirect_response(request, jwt_token, litellm_dashboard_ui)

    @staticmethod
    @with_service_target(SSO_SESSIONS_TARGET)
    async def prepare_token_exchange_parameters(
        request: Request,
        generic_include_client_id: bool,
    ) -> dict:
        """
        Prepare token exchange parameters for Generic SSO.

        Args:
            request: Request object
            generic_include_client_id: Generic OAuth Client ID

        Returns:
            dict: Token exchange parameters
        """
        # Prepare token exchange parameters (may add code_verifier: str later)
        token_params: Final[dict[str, object]] = {"include_client_id": generic_include_client_id}

        # Retrieve PKCE code_verifier if PKCE was used in authorization.
        # Gate on GENERIC_CLIENT_USE_PKCE to avoid an unnecessary Redis round-trip
        # on every non-PKCE SSO callback.
        query_params: Final = dict(request.query_params)
        state: Final = query_params.get("state")

        use_pkce: Final = os.getenv("GENERIC_CLIENT_USE_PKCE", "false").lower() == "true"

        if use_pkce and not state:
            verbose_proxy_logger.warning(
                "PKCE is enabled (GENERIC_CLIENT_USE_PKCE=true) but no 'state' parameter "
                "was found in the callback. The PKCE verifier cannot be retrieved without "
                "a state value — the token exchange will proceed without code_verifier, "
                "which the provider may reject. Ensure your OAuth provider returns 'state' "
                "in the callback redirect."
            )

        if state and use_pkce:
            from litellm.proxy.proxy_server import redis_usage_cache, sso_flow_cache

            cache_key: Final = f"pkce_verifier:{state}"
            if redis_usage_cache is not None:
                cached_data = _DECODED_JSON.validate_python(await redis_usage_cache.async_get_cache(key=cache_key))
            else:
                cached_data = _DECODED_JSON.validate_python(await sso_flow_cache.async_get_cache(key=cache_key))

            code_verifier = None
            # Track why code_verifier is absent for accurate strict-mode diagnostics.
            _empty_value_in_dict = False  # dict format correct but value is empty/null

            if cached_data:
                cached_mapping: Final = as_str_mapping(cached_data)
                # Extract code_verifier from dict (stored as dict for JSON serialization)
                if isinstance(cached_mapping, dict) and "code_verifier" in cached_mapping:
                    code_verifier = cached_mapping["code_verifier"]
                    if not code_verifier:
                        # Dict format is correct but value is empty or null.  This is
                        # a distinct case from an unrecognized format — the entry exists
                        # but was stored with an empty/null verifier (data integrity issue).
                        _empty_value_in_dict = True
                        verbose_proxy_logger.warning(
                            "PKCE verifier dict for state '%s' has an empty/null code_verifier "
                            "value — may indicate a storage bug. Treating as a cache miss.",
                            state,
                        )
                    else:
                        verbose_proxy_logger.debug("PKCE code_verifier retrieved from cache")
                elif isinstance(cached_data, str):
                    # Handle legacy format (plain string) for backward compatibility
                    code_verifier = cached_data
                    verbose_proxy_logger.warning(
                        "Retrieved code_verifier in legacy plain-string format. Future storage will use dict format."
                    )
                else:
                    # Defer the detailed ERROR log to the strict-mode branch below
                    # (which includes state and a diagnostic message).  Log at DEBUG
                    # here to avoid duplicate ERROR entries in the same request.
                    verbose_proxy_logger.debug(
                        "Unexpected PKCE verifier cache format (type=%s); skipping.",
                        type(cached_data).__name__,
                    )

            if code_verifier:
                # Add code_verifier to token exchange parameters.
                token_params["code_verifier"] = code_verifier
                # Return the cache key so the caller can delete it *after* a
                # successful token exchange (avoids losing the verifier on retry
                # if the exchange fails partway through).
                token_params["_pkce_cache_key"] = cache_key
            else:
                await SSOAuthenticationHandler._handle_missing_pkce_verifier(
                    state=state,
                    cache_key=cache_key,
                    cached_data=cached_data,
                    empty_value_in_dict=_empty_value_in_dict,
                    redis_usage_cache=redis_usage_cache,
                    sso_flow_cache=sso_flow_cache,
                )
        return token_params

    @staticmethod
    async def _handle_missing_pkce_verifier(
        state: str | None,
        cache_key: str,
        cached_data: object,
        empty_value_in_dict: bool,
        redis_usage_cache: object,
        sso_flow_cache: object,
    ) -> None:
        """Handle the case where PKCE verifier could not be extracted from cache.

        In strict mode (PKCE_STRICT_CACHE_MISS=true) raises ProxyException.
        Otherwise logs a warning and returns (token exchange proceeds without verifier).
        """
        active_cache: Final = redis_usage_cache if redis_usage_cache is not None else sso_flow_cache
        strict_cache_miss: Final = os.getenv("PKCE_STRICT_CACHE_MISS", "false").lower() == "true"
        if strict_cache_miss:
            if empty_value_in_dict:
                await SSOAuthenticationHandler.delete_pkce_verifier(cache_key)
                raise ProxyException(
                    message=(
                        f"PKCE verifier for state '{state}' was found in cache but "
                        f"has an empty or null code_verifier value — possible storage bug."
                    ),
                    type=ProxyErrorTypes.auth_error,
                    param="PKCE_CACHE_MISS",
                    code=status.HTTP_401_UNAUTHORIZED,
                )
            elif cached_data is not None:
                await SSOAuthenticationHandler.delete_pkce_verifier(cache_key)
                verbose_proxy_logger.error(
                    "PKCE verifier for state '%s' has an unrecognized format (type=%s); "
                    "treating as a cache miss. Investigate the cached value — it may be "
                    "a corrupt or stale entry.",
                    state,
                    type(cached_data).__name__,
                )
                raise ProxyException(
                    message=(
                        f"PKCE verifier for state '{state}' has an unrecognized format "
                        f"(type={type(cached_data).__name__}). The cached entry may be corrupt."
                    ),
                    type=ProxyErrorTypes.auth_error,
                    param="PKCE_CACHE_MISS",
                    code=status.HTTP_401_UNAUTHORIZED,
                )
            else:
                if redis_usage_cache is not None:
                    cause = (
                        "The authorization and callback were likely handled by different "
                        "instances — the verifier was stored on one pod but not found on another."
                    )
                else:
                    cause = (
                        "The verifier may have expired (TTL), been lost on a pod restart, "
                        "or the PKCE authorization step was never completed. "
                        "Configure Redis so all proxy instances share the PKCE verifier."
                    )
                verbose_proxy_logger.error(
                    "PKCE is enabled but no verifier found in cache for state '%s'. %s Cache type: %s.",
                    state,
                    cause,
                    type(active_cache).__name__,
                )
                raise ProxyException(
                    message=f"PKCE verifier not found in cache for state '{state}'. {cause}",
                    type=ProxyErrorTypes.auth_error,
                    param="PKCE_CACHE_MISS",
                    code=status.HTTP_401_UNAUTHORIZED,
                )
        else:
            if cached_data is not None:
                await SSOAuthenticationHandler.delete_pkce_verifier(cache_key)
            verbose_proxy_logger.warning(
                "PKCE is enabled but verifier not found in cache for state '%s' "
                "(cache type: %s, raw data present: %s). "
                "Continuing without code_verifier — set PKCE_STRICT_CACHE_MISS=true to fail fast instead.",
                state,
                type(active_cache).__name__,
                cached_data is not None,
            )

    @staticmethod
    @with_service_target(SSO_SESSIONS_TARGET)
    async def delete_pkce_verifier(cache_key: str) -> None:
        """Delete a single-use PKCE verifier from cache after a successful exchange.

        Failure is non-fatal: a leftover verifier is a minor security concern
        (unused key in cache) but not worth aborting an otherwise-successful login.
        """
        from litellm.proxy.proxy_server import redis_usage_cache, sso_flow_cache

        try:
            if redis_usage_cache is not None:
                await redis_usage_cache.async_delete_cache(key=cache_key)
            else:
                await sso_flow_cache.async_delete_cache(key=cache_key)
        except Exception as exc:
            verbose_proxy_logger.warning(
                "PKCE: failed to delete verifier cache key '%s' (best-effort cleanup): %s",
                cache_key,
                exc,
            )

    _delete_pkce_verifier = delete_pkce_verifier

    @staticmethod
    def generate_pkce_params() -> tuple[str, str]:
        """
        Generate PKCE (Proof Key for Code Exchange) parameters for OAuth 2.0.

        Returns:
            Tuple[str, str]: (code_verifier, code_challenge)
            - code_verifier: Random 43-128 character string (we use 43 for efficiency)
            - code_challenge: Base64-URL-encoded SHA256 hash of the code_verifier

        Reference: https://datatracker.ietf.org/doc/html/rfc7636
        """
        # Generate a cryptographically random code_verifier (43 characters)
        # Using 32 random bytes which becomes 43 characters when base64-url-encoded
        code_verifier: Final = base64.urlsafe_b64encode(secrets.token_bytes(32)).decode("utf-8").rstrip("=")

        # Generate code_challenge using S256 method (SHA256)
        code_challenge_bytes: Final = hashlib.sha256(code_verifier.encode("utf-8")).digest()
        code_challenge: Final = base64.urlsafe_b64encode(code_challenge_bytes).decode("utf-8").rstrip("=")

        return code_verifier, code_challenge

    @staticmethod
    def _validate_token_response(response: "httpx.Response") -> dict:
        """
        Parse and validate the token endpoint response.

        Ensures the response is valid JSON, a dict, and contains a non-null
        access_token string. Raises ProxyException on any validation failure.
        """
        try:
            token_response_raw: Final = _DECODED_JSON.validate_python(response.json())
        except Exception as json_err:
            verbose_proxy_logger.error(
                "Failed to parse token response as JSON: %s. Body: %s",
                json_err,
                response.text[:500],
            )
            raise ProxyException(
                message=f"Token endpoint returned invalid JSON: {json_err}",
                type=ProxyErrorTypes.auth_error,
                param="token_exchange",
                code=status.HTTP_401_UNAUTHORIZED,
            )

        if not isinstance(token_response_raw, dict):
            verbose_proxy_logger.error(
                "Token endpoint returned non-dict JSON (type=%s). Body: %s",
                type(token_response_raw).__name__,
                response.text[:500],
            )
            raise ProxyException(
                message=(
                    f"Token endpoint returned unexpected response format "
                    f"(expected JSON object, got {type(token_response_raw).__name__})"
                ),
                type=ProxyErrorTypes.auth_error,
                param="token_exchange",
                code=status.HTTP_401_UNAUTHORIZED,
            )
        token_response: Final[dict] = token_response_raw

        access_token_val: Final = token_response.get("access_token")
        if not isinstance(access_token_val, str) or not access_token_val:
            error: Final = token_response.get("error")
            error_desc: Final = token_response.get("error_description", "")
            if error:
                detail = f"{error} - {error_desc}" if error_desc else error
            else:
                detail = (
                    "token endpoint returned HTTP 200 but no access_token "
                    f"(response keys: {sorted(token_response.keys())})"
                )
            verbose_proxy_logger.error("Token response missing or null access_token. detail=%s", detail)
            raise ProxyException(
                message=f"Token exchange failed: {detail}",
                type=ProxyErrorTypes.auth_error,
                param="token_exchange",
                code=status.HTTP_401_UNAUTHORIZED,
            )

        return token_response

    @staticmethod
    async def pkce_token_exchange(
        authorization_code: str,
        code_verifier: str,
        client_id: str,
        client_secret: str | None,
        token_endpoint: str,
        userinfo_endpoint: str | None,
        include_client_id: bool,
        redirect_url: str | None,
        additional_headers: dict[str, str],
    ) -> dict:
        """
        Performs a direct OAuth token exchange including the PKCE code_verifier.

        fastapi-sso does not forward code_verifier, so when PKCE is enabled we
        bypass it and call the token endpoint ourselves, then fetch user info.

        Returns a combined dict of the token response and user info, suitable
        for passing to a response_convertor.
        """
        verbose_proxy_logger.debug(
            "PKCE: performing direct token exchange (code_verifier length=%d)",
            len(code_verifier),
        )

        token_data: Final[dict[str, str]] = {
            "grant_type": "authorization_code",
            "code": authorization_code,
            "code_verifier": code_verifier,
        }
        # Only include redirect_uri when set — omitting it avoids sending the
        # literal string "None" to the provider if the env var is missing.
        if redirect_url:
            token_data["redirect_uri"] = redirect_url

        request_headers: Final = {
            **additional_headers,
            "Content-Type": "application/x-www-form-urlencoded",  # must not be overridden
            "Accept": "application/json",
        }

        if not include_client_id:
            # Use Basic Auth only when a secret is available; public PKCE clients omit it.
            if client_secret:
                credentials: Final = base64.b64encode(f"{client_id}:{client_secret}".encode()).decode()
                request_headers["Authorization"] = f"Basic {credentials}"
            else:
                token_data["client_id"] = client_id
        else:
            token_data["client_id"] = client_id
            if client_secret:
                token_data["client_secret"] = client_secret

        http_client: Final = get_async_httpx_client(llm_provider=httpxSpecialProvider.SSO_HANDLER)
        try:
            response: Final = await http_client.post(
                url=token_endpoint,
                data=token_data,
                headers=request_headers,
                timeout=30.0,
            )
        except Exception as exc:
            # Catch network-level errors (SSL, DNS, TCP, timeout, etc.) and
            # wrap them as a clean ProxyException rather than leaking raw
            # httpx or OS exceptions to callers.
            verbose_proxy_logger.error("PKCE token endpoint unreachable: %s", exc)
            raise ProxyException(
                message=f"Token endpoint request failed: {exc}",
                type=ProxyErrorTypes.auth_error,
                param="token_exchange",
                code=status.HTTP_401_UNAUTHORIZED,
            ) from exc
        if response.status_code != 200:
            verbose_proxy_logger.error(
                "PKCE token exchange failed. status=%s body=%s",
                response.status_code,
                response.text[:500],
            )
            raise ProxyException(
                message=f"Token exchange failed: {response.status_code} - {response.text[:500]}",
                type=ProxyErrorTypes.auth_error,
                param="token_exchange",
                code=status.HTTP_401_UNAUTHORIZED,
            )

        token_response: Final = SSOAuthenticationHandler._validate_token_response(response)

        verbose_proxy_logger.debug(
            "PKCE token exchange successful. id_token_present=%s",
            bool(token_response.get("id_token")),
        )
        # Bearer credentials (access_token, id_token, refresh_token) are always sourced
        # from token_response — not from userinfo — in the merge step below.
        userinfo: Final = await SSOAuthenticationHandler._get_pkce_userinfo(
            access_token=token_response["access_token"],
            id_token=token_response.get("id_token"),
            userinfo_endpoint=userinfo_endpoint,
            additional_headers=additional_headers,
        )

        # Merge: userinfo takes precedence for identity claims (sub, email, name, …) per
        # the OpenID Connect spec (userinfo is the authoritative source for identity).
        # Bearer credentials (access_token, id_token, refresh_token) from the token endpoint
        # take precedence over same-named fields in userinfo — non-standard providers sometimes
        # include token fields in userinfo, which must not shadow the real bearer token.
        # If a bearer field is absent from the token response, any userinfo-provided value
        # is preserved as a fallback (useful for non-standard providers that omit id_token
        # from the token response but include it in userinfo).
        #
        # Three-way merge semantics for each bearer-credential field:
        #   1. token_response has a non-null value → use it (token endpoint is authoritative)
        #   2. token_response explicitly sent null  → remove the key so callers get a clean
        #      absence signal; the null from the token endpoint overrides userinfo too
        #   3. field absent from token_response     → leave whatever userinfo provided as-is
        #      (e.g. userinfo-provided id_token from a non-standard provider)
        merged: Final = {**token_response, **userinfo}
        for field in _OAUTH_TOKEN_FIELDS:
            if token_response.get(field) is not None:
                # Case 1: non-null in token_response — restore authoritative value.
                merged[field] = token_response[field]
            elif field in token_response:
                # Case 2: key exists but value is explicitly null — remove from merged.
                merged.pop(field, None)
            # Case 3: field absent from token_response — leave userinfo value as-is.
        return merged

    _pkce_token_exchange = pkce_token_exchange

    @staticmethod
    async def _get_pkce_userinfo(
        access_token: str,
        id_token: str | None,
        userinfo_endpoint: str | None,
        additional_headers: dict[str, str],
    ) -> dict:
        """
        Fetches user info from the userinfo endpoint.
        Falls back to decoding the id_token if the endpoint is unavailable.
        """
        # None = request not yet attempted, failed, or returned empty/null (treated as failure
        # so the id_token fallback can be attempted instead of returning a session with no claims).
        userinfo: dict | None = None

        if userinfo_endpoint:
            try:
                client: Final = get_async_httpx_client(llm_provider=httpxSpecialProvider.SSO_HANDLER)
                resp: Final = await client.get(
                    url=userinfo_endpoint,
                    headers={
                        **additional_headers,
                        "Authorization": f"Bearer {access_token}",  # must not be overridden
                    },
                )
                if resp.status_code == 200:
                    try:
                        userinfo_raw: Final = _SSO_USERINFO_RESPONSE_ADAPTER.validate_python(resp.json())
                        if not userinfo_raw:
                            # JSON null (None) or empty dict ({}) — no identity claims.
                            # Treat as failure so id_token fallback can be attempted.
                            verbose_proxy_logger.warning(
                                "Userinfo endpoint returned an empty or null response "
                                "(type=%s); treating as failure and attempting id_token fallback. "
                                "Check your provider's userinfo endpoint configuration.",
                                type(userinfo_raw).__name__,
                            )
                            userinfo = None
                        else:
                            userinfo = userinfo_raw
                    except Exception as json_err:
                        verbose_proxy_logger.warning(
                            "Userinfo endpoint returned non-JSON response (status 200): %s",
                            json_err,
                        )
                else:
                    verbose_proxy_logger.warning(
                        "Userinfo endpoint returned %s (body: %s), falling back to id_token",
                        resp.status_code,
                        resp.text[:500],
                    )
            except Exception as e:
                verbose_proxy_logger.warning("Userinfo endpoint error: %s, falling back to id_token", e)

        # Only fall back to id_token when the userinfo request failed (None).
        # Empty dict ({}) and JSON null are both treated as failure (set to None above) since
        # they contain no identity claims — id_token fallback is attempted in that case too.
        # Explicitly check for a non-empty string to avoid attempting JWT decode on
        # a blank or non-string id_token field from a misbehaving provider.
        if userinfo is None and isinstance(id_token, str) and id_token:
            try:
                userinfo = jwt.decode(id_token, options={"verify_signature": False})
                if not userinfo:
                    # jwt.decode returned an empty dict (payload-free JWT or provider bug).
                    # Treat this the same as a missing userinfo — the session would have no
                    # identity claims, which is equivalent to a broken session.
                    verbose_proxy_logger.warning("id_token decoded to an empty payload — treating as failure.")
                    userinfo = None
            except Exception as decode_err:
                verbose_proxy_logger.error("Failed to decode id_token: %s", decode_err)
                raise ProxyException(
                    message=f"Failed to decode id_token JWT: {decode_err}",
                    type=ProxyErrorTypes.auth_error,
                    param="userinfo",
                    code=status.HTTP_401_UNAUTHORIZED,
                )

        if userinfo is None:
            id_token_attempted: Final = isinstance(id_token, str) and bool(id_token)
            if userinfo_endpoint:
                if id_token_attempted:
                    detail = (
                        "userinfo endpoint failed and id_token was present but "
                        "decoded to an empty payload — no identity claims available"
                    )
                else:
                    detail = "userinfo endpoint failed and no id_token was present in the token response"
            else:
                if id_token_attempted:
                    detail = (
                        "no userinfo endpoint is configured (GENERIC_USERINFO_ENDPOINT) "
                        "and id_token decoded to an empty payload — no identity claims available"
                    )
                else:
                    detail = (
                        "no userinfo endpoint is configured (GENERIC_USERINFO_ENDPOINT) and no id_token was present"
                    )
            raise ProxyException(
                message=f"SSO user info unavailable: {detail}.",
                type=ProxyErrorTypes.auth_error,
                param="userinfo",
                code=status.HTTP_401_UNAUTHORIZED,
            )

        return userinfo


class _SSOTokenResponse(BaseModel):
    """The id_token and refresh token fastapi-sso keeps on the SSO instance after the code exchange,
    read through a validated view because the package ships no type information."""

    model_config = ConfigDict(frozen=True, from_attributes=True)

    id_token: str | None = None
    refresh_token: str | None = None

    @field_validator("id_token", "refresh_token", mode="before")
    @classmethod
    def _strings_only(cls, value: object) -> str | None:
        return value if isinstance(value, str) else None


class MicrosoftSSOHandler:
    """
    Handles Microsoft SSO callback response and returns a CustomOpenID object
    """

    DEFAULT_GRAPH_API_BASE_URL = "https://graph.microsoft.com/v1.0"

    """
    Constants
    """
    MAX_GRAPH_API_PAGES = 200

    # used for debugging to show the user groups litellm found from Graph API
    GRAPH_API_RESPONSE_KEY = "graph_api_user_groups"

    @staticmethod
    def get_graph_api_base_url() -> str:
        """
        Returns the Microsoft Graph API base URL, configurable via the
        `MICROSOFT_GRAPH_ENDPOINT` env var so non-default clouds such as Azure
        Government (GCC High) can point at `https://graph.microsoft.us/v1.0`
        """
        return get_secret_str("MICROSOFT_GRAPH_ENDPOINT") or MicrosoftSSOHandler.DEFAULT_GRAPH_API_BASE_URL

    @staticmethod
    def get_graph_api_user_groups_endpoint() -> str:
        return f"{MicrosoftSSOHandler.get_graph_api_base_url()}/me/memberOf"

    @staticmethod
    async def get_microsoft_callback_response(
        request: Request,
        microsoft_client_id: str,
        redirect_url: str,
        return_raw_sso_response: bool = False,
    ) -> tuple[CustomOpenID | OpenID | dict[str, object], SSOIdentityAssertion | None]:
        """
        Get the Microsoft SSO callback response, with the IdP identity assertion the token
        response carried (the id_token and refresh token an ``oauth2_id_jag`` server spends)

        Args:
            return_raw_sso_response: If True, return the raw SSO response
        """
        microsoft_client_secret: Final = await async_get_secret_str_with_env_fallback("MICROSOFT_CLIENT_SECRET")
        microsoft_tenant: Final = os.getenv("MICROSOFT_TENANT", None)
        if not microsoft_client_secret:
            raise ProxyException(
                message="MICROSOFT_CLIENT_SECRET not set. Set it in .env file or configured secret manager",
                type=ProxyErrorTypes.auth_error,
                param="MICROSOFT_CLIENT_SECRET",
                code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            )
        if microsoft_tenant is None:
            raise ProxyException(
                message="MICROSOFT_TENANT not set. Set it in .env file",
                type=ProxyErrorTypes.auth_error,
                param="MICROSOFT_TENANT",
                code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            )
        microsoft_sso: Final = CustomMicrosoftSSO(
            client_id=microsoft_client_id,
            client_secret=microsoft_client_secret,
            tenant=microsoft_tenant,
            redirect_uri=redirect_url,
            allow_insecure_http=True,
        )
        original_msft_result: Final = (
            await microsoft_sso.verify_and_process(
                request=request,
                convert_response=False,
            )
            or {}
        )
        microsoft_tokens: Final = _SSOTokenResponse.model_validate(microsoft_sso)
        sso_assertion: Final = assertion_from_sso_login(microsoft_tokens.id_token, microsoft_tokens.refresh_token)
        if not return_raw_sso_response and "error" in original_msft_result and original_msft_result["error"]:
            verbose_proxy_logger.warning("Microsoft SSO login failed: Graph /me returned an error instead of a profile")
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="SSO login failed: Microsoft Graph returned an error instead of the user profile",
            )

        user_team_ids: Final = await MicrosoftSSOHandler.get_user_groups_from_graph_api(
            access_token=microsoft_sso.access_token
        )

        # Extract app roles from the id_token JWT
        app_roles: Final = MicrosoftSSOHandler.get_app_roles_from_id_token(id_token=microsoft_sso.id_token)
        verbose_proxy_logger.debug("Extracted app roles from id_token: %s", app_roles)

        # Combine groups and app roles
        user_role: Final = MicrosoftSSOHandler.get_user_role_from_app_roles(app_roles)

        verbose_proxy_logger.debug("Combined team_ids (groups + app roles): %s", user_team_ids)

        # if user is trying to get the raw sso response for debugging, return the raw sso response
        if return_raw_sso_response:
            original_msft_result[MicrosoftSSOHandler.GRAPH_API_RESPONSE_KEY] = user_team_ids
            original_msft_result["app_roles"] = app_roles
            return original_msft_result or {}, sso_assertion

        from litellm.proxy.management_endpoints.sso.agent_subject_enrollment import microsoft_interactive_subject

        request.scope["litellm_microsoft_interactive_subject"] = microsoft_interactive_subject(
            microsoft_tenant,
            original_msft_result,
            MappingProxyType(
                {
                    name: os.getenv(name)
                    for name in (
                        "MICROSOFT_AUTHORIZATION_ENDPOINT",
                        "MICROSOFT_TOKEN_ENDPOINT",
                        "MICROSOFT_USERINFO_ENDPOINT",
                    )
                }
            ),
        )
        result: Final = MicrosoftSSOHandler.openid_from_response(
            response=original_msft_result,
            team_ids=user_team_ids,
            user_role=user_role,
        )
        return result, sso_assertion

    @staticmethod
    def openid_from_response(
        response: dict | None,
        team_ids: list[str],
        user_role: LitellmUserRoles | None,
    ) -> CustomOpenID:
        response = response or {}
        verbose_proxy_logger.debug("Microsoft SSO Callback Response: %s", response)
        openid_response: Final = CustomOpenID(
            email=normalize_email(response.get(MICROSOFT_USER_EMAIL_ATTRIBUTE) or response.get("mail")),
            display_name=response.get(MICROSOFT_USER_DISPLAY_NAME_ATTRIBUTE),
            provider="microsoft",
            id=response.get(MICROSOFT_USER_ID_ATTRIBUTE),
            first_name=response.get(MICROSOFT_USER_FIRST_NAME_ATTRIBUTE),
            last_name=response.get(MICROSOFT_USER_LAST_NAME_ATTRIBUTE),
            team_ids=team_ids,
            user_role=user_role,
        )
        verbose_proxy_logger.debug("Microsoft SSO OpenID Response: %s", openid_response)
        return openid_response

    @staticmethod
    def get_user_role_from_app_roles(
        app_roles: Sequence[str] | None,
    ) -> LitellmUserRoles | None:
        """
        Resolve the one role LiteLLM stores for a user from their Entra app roles.

        Entra does not guarantee `roles` claim ordering, so a user holding several app
        roles resolves to the highest privilege one rather than whichever the claim
        listed first. Roles the hierarchy does not rank (org_admin, team, customer)
        resolve by name to stay deterministic
        """
        return get_litellm_user_role(tuple(app_roles or ()))

    @staticmethod
    def get_app_roles_from_id_token(id_token: str | None) -> list[str]:
        """
        Extract app roles from the Microsoft Entra ID (Azure AD) id_token JWT.

        App roles are assigned in the Azure AD Enterprise Application and appear
        in the 'app_roles' claim of the id_token.

        Args:
            id_token (Optional[str]): The JWT id_token from Microsoft SSO

        Returns:
            List[str]: List of app role names assigned to the user
        """
        if not id_token:
            verbose_proxy_logger.debug("No id_token provided for app role extraction")
            return []

        try:
            import jwt

            # Decode the JWT without signature verification
            # (signature is already verified by fastapi_sso)
            decoded_token: Final = decoded_json_object(jwt.decode(id_token, options={"verify_signature": False}))

            # Extract app_roles claim from the token
            ## check for both 'roles' and 'app_roles' claims
            roles: Final = decoded_token.get("app_roles", []) or decoded_token.get("roles", [])

            if roles and isinstance(roles, list):
                verbose_proxy_logger.debug("Found %s app role(s) in id_token: %s", len(roles), roles)
                return roles
            else:
                verbose_proxy_logger.debug("No app roles found in id_token or roles claim is not a list")
                return []

        except Exception as e:
            verbose_proxy_logger.error("Error extracting app roles from id_token: %s", e)
            return []

    @staticmethod
    async def get_user_groups_from_graph_api(
        access_token: str | None = None,
    ) -> list[str]:
        """
        Returns a list of `team_ids` the user belongs to from the Microsoft Graph API

        Args:
            access_token (Optional[str]): Microsoft Graph API access token

        Returns:
            List[str]: List of group IDs the user belongs to
        """
        try:
            async_client: Final = get_async_httpx_client(llm_provider=httpxSpecialProvider.SSO_HANDLER)

            # Handle MSFT Enterprise Application Groups
            service_principal_id: Final = os.getenv("MICROSOFT_SERVICE_PRINCIPAL_ID", None)
            service_principal_group_ids: list[str] | None = []
            service_principal_teams: list[MicrosoftServicePrincipalTeam] | None = []
            if service_principal_id:
                (
                    service_principal_group_ids,
                    service_principal_teams,
                ) = await MicrosoftSSOHandler.get_group_ids_from_service_principal(
                    service_principal_id=service_principal_id,
                    async_client=async_client,
                    access_token=access_token,
                )
                verbose_proxy_logger.debug("Service principal group IDs: %s", service_principal_group_ids)
                if len(service_principal_group_ids) > 0:
                    await MicrosoftSSOHandler.create_litellm_teams_from_service_principal_team_ids(
                        service_principal_teams=service_principal_teams,
                    )

            # Fetch user membership from Microsoft Graph API
            all_group_ids = []
            next_link: str | None = MicrosoftSSOHandler.get_graph_api_user_groups_endpoint()
            auth_headers: Final = {"Authorization": f"Bearer {access_token}"}
            page_count = 0

            while next_link is not None and page_count < MicrosoftSSOHandler.MAX_GRAPH_API_PAGES:
                group_ids, next_link = await MicrosoftSSOHandler.fetch_and_parse_groups(
                    url=next_link, headers=auth_headers, async_client=async_client
                )
                all_group_ids.extend(group_ids)
                page_count += 1

            if next_link is not None and page_count >= MicrosoftSSOHandler.MAX_GRAPH_API_PAGES:
                verbose_proxy_logger.warning(
                    "Reached maximum page limit of %s. Some groups may not be included.",
                    MicrosoftSSOHandler.MAX_GRAPH_API_PAGES,
                )

            # If service_principal_group_ids is not empty, only return group_ids that are in both all_group_ids and service_principal_group_ids
            if service_principal_group_ids and len(service_principal_group_ids) > 0:
                all_group_ids = [group_id for group_id in all_group_ids if group_id in service_principal_group_ids]

            return all_group_ids

        except Exception as e:
            verbose_proxy_logger.error("Error getting user groups from Microsoft Graph API: %s", e)
            return []

    @staticmethod
    async def fetch_and_parse_groups(
        url: str, headers: dict[str, str], async_client: AsyncHTTPHandler
    ) -> tuple[list[str], str | None]:
        """Helper function to fetch and parse group data from a URL"""
        response: Final = await async_client.get(url, headers=headers)
        response_json: Final = require_attributes(
            _DECODED_JSON.validate_python(response.json()), _GraphGroupsPage, "get"
        )
        response_typed: Final = await MicrosoftSSOHandler._cast_graph_api_response_dict(response=response_json)
        group_ids: Final = MicrosoftSSOHandler._get_group_ids_from_graph_api_response(response=response_typed)
        return group_ids, response_typed.get("odata_nextLink")

    @staticmethod
    def _get_group_ids_from_graph_api_response(
        response: MicrosoftGraphAPIUserGroupResponse,
    ) -> list[str]:
        group_ids: Final = []
        for _object in response.get("value", []) or []:
            _group_id = _object.get("id")
            if _group_id is not None:
                group_ids.append(_group_id)
        return group_ids

    @staticmethod
    async def _cast_graph_api_response_dict(
        response: _GraphGroupsPage,
    ) -> MicrosoftGraphAPIUserGroupResponse:
        directory_objects: Final[list[MicrosoftGraphAPIUserGroupDirectoryObject]] = []
        for _object in response.get("value", []):
            directory_objects.append(
                MicrosoftGraphAPIUserGroupDirectoryObject(
                    odata_type=_object.get("@odata.type"),
                    id=_object.get("id"),
                    deletedDateTime=_object.get("deletedDateTime"),
                    description=_object.get("description"),
                    displayName=_object.get("displayName"),
                    roleTemplateId=_object.get("roleTemplateId"),
                )
            )
        return MicrosoftGraphAPIUserGroupResponse(
            odata_context=response.get("@odata.context"),
            odata_nextLink=response.get("@odata.nextLink"),
            value=directory_objects,
        )

    @staticmethod
    async def get_group_ids_from_service_principal(
        service_principal_id: str,
        async_client: AsyncHTTPHandler,
        access_token: str | None = None,
    ) -> tuple[list[str], list[MicrosoftServicePrincipalTeam]]:
        """
        Gets the groups belonging to the Service Principal Application

        Service Principal Id is an `Enterprise Application` in Azure AD

        Users use Enterprise Applications to manage Groups and Users on Microsoft Entra ID
        """
        base_url: Final = MicrosoftSSOHandler.get_graph_api_base_url()
        # Endpoint to get app role assignments for the given service principal
        endpoint: Final = f"/servicePrincipals/{service_principal_id}/appRoleAssignedTo"
        next_link: str | None = base_url + endpoint

        headers: Final = {
            "Authorization": f"Bearer {access_token}",
            "Content-Type": "application/json",
        }

        group_ids: Final[list[str]] = []
        service_principal_teams: Final[list[MicrosoftServicePrincipalTeam]] = []
        page_count = 0

        while next_link is not None and page_count < MicrosoftSSOHandler.MAX_GRAPH_API_PAGES:
            response = await async_client.get(next_link, headers=headers)
            response_payload = _DECODED_JSON.validate_python(response.json())
            verbose_proxy_logger.debug("Response from service principal app role assigned to: %s", response_payload)
            response_json = require_attributes(response_payload, _ServicePrincipalPage, "get")

            for _object in response_json.get("value", []):
                if _object.get("principalType") == "Group":
                    # Append the group ID to the list
                    group_ids.append(_object.get("principalId"))
                    # Append the service principal team to the list
                    service_principal_teams.append(
                        MicrosoftServicePrincipalTeam(
                            principalDisplayName=_object.get("principalDisplayName"),
                            principalId=_object.get("principalId"),
                        )
                    )

            next_link = response_json.get("@odata.nextLink")
            page_count += 1

        if next_link is not None and page_count >= MicrosoftSSOHandler.MAX_GRAPH_API_PAGES:
            verbose_proxy_logger.warning(
                "Reached maximum page limit of %s. Some service principal group assignments may not be included.",
                MicrosoftSSOHandler.MAX_GRAPH_API_PAGES,
            )

        return group_ids, service_principal_teams

    @staticmethod
    async def create_litellm_teams_from_service_principal_team_ids(
        service_principal_teams: list[MicrosoftServicePrincipalTeam],
    ):
        """
        Creates Litellm Teams from the Service Principal Group IDs

        When a user sets a `SERVICE_PRINCIPAL_ID` in the env, litellm will fetch groups under that service principal and create Litellm Teams from them
        """
        verbose_proxy_logger.debug("Creating Litellm Teams from Service Principal Teams: %s", service_principal_teams)
        for service_principal_team in service_principal_teams:
            litellm_team_id: str | None = service_principal_team.get("principalId")
            litellm_team_name: str | None = service_principal_team.get("principalDisplayName")
            if not litellm_team_id:
                verbose_proxy_logger.debug(
                    "Skipping team creation for %s because it has no principalId", litellm_team_name
                )
                continue

            await SSOAuthenticationHandler.create_litellm_team_from_sso_group(
                litellm_team_id=litellm_team_id,
                litellm_team_name=litellm_team_name,
            )


class GoogleSSOHandler:
    """
    Handles Google SSO callback response and returns a CustomOpenID object
    """

    @staticmethod
    async def get_google_callback_response(
        request: Request,
        google_client_id: str,
        redirect_url: str,
        return_raw_sso_response: bool = False,
    ) -> tuple[OpenID | dict[str, object], SSOIdentityAssertion | None]:
        """
        Get the Google SSO callback response, with the IdP identity assertion the token
        response carried (the id_token and refresh token an ``oauth2_id_jag`` server spends)

        Args:
            return_raw_sso_response: If True, return the raw SSO response
        """

        google_client_secret: Final = os.getenv("GOOGLE_CLIENT_SECRET", None)
        if google_client_secret is None:
            raise ProxyException(
                message="GOOGLE_CLIENT_SECRET not set. Set it in .env file",
                type=ProxyErrorTypes.auth_error,
                param="GOOGLE_CLIENT_SECRET",
                code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            )
        google_sso: Final = LiteLLMGoogleSSO(
            client_id=google_client_id,
            redirect_uri=redirect_url,
            client_secret=google_client_secret,
        )

        # if user is trying to get the raw sso response for debugging, return the raw sso response
        result: Final = (
            await google_sso.verify_and_process(request=request, convert_response=False)
            if return_raw_sso_response
            else await google_sso.verify_and_process(request)
        )
        google_tokens: Final = _SSOTokenResponse.model_validate(google_sso)
        return result or {}, assertion_from_sso_login(google_tokens.id_token, google_tokens.refresh_token)


def _raise_if_sso_debug_disabled() -> None:
    """The debug routes run the browser-redirect SSO flow, so they cannot carry a
    bearer credential; an explicit opt-in flag is the only way to gate them."""
    if get_secret_bool("ENABLE_SSO_DEBUG") is not True:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Not Found")


@router.get("/sso/debug/login", tags=["experimental"], include_in_schema=False)
async def debug_sso_login(request: Request):
    """
    Create Proxy API Keys using Google Workspace SSO. Requires setting PROXY_BASE_URL in .env
    PROXY_BASE_URL should be the your deployed proxy endpoint, e.g. PROXY_BASE_URL="https://litellm-production-7002.up.railway.app/"
    Example:
    """
    _raise_if_sso_debug_disabled()

    from litellm.proxy.proxy_server import premium_user, saml_sso_cache

    microsoft_client_id: Final = os.getenv("MICROSOFT_CLIENT_ID", None)
    google_client_id: Final = os.getenv("GOOGLE_CLIENT_ID", None)
    generic_client_id: Final = os.getenv("GENERIC_CLIENT_ID", None)

    ####### Check if user is a Enterprise / Premium User #######
    if microsoft_client_id is not None or google_client_id is not None or generic_client_id is not None:
        if premium_user is not True:
            raise ProxyException(
                message="You must be a LiteLLM Enterprise user to use SSO. If you have a license please set `LITELLM_LICENSE` in your env. If you want to obtain a license meet with us here: https://enterprise.litellm.ai/demo You are seeing this error message because You set one of `MICROSOFT_CLIENT_ID`, `GOOGLE_CLIENT_ID`, or `GENERIC_CLIENT_ID` in your env. Please unset this",
                type=ProxyErrorTypes.auth_error,
                param="premium_user",
                code=status.HTTP_403_FORBIDDEN,
            )

    # get url from request
    redirect_url: Final = SSOAuthenticationHandler.get_redirect_url_for_sso(
        request=request,
        sso_callback_route="sso/debug/callback",
    )

    # Check if we should use SSO handler
    if (
        SSOAuthenticationHandler.should_use_sso_handler(
            microsoft_client_id=microsoft_client_id,
            google_client_id=google_client_id,
            generic_client_id=generic_client_id,
        )
        is True
    ):
        return await SSOAuthenticationHandler.get_sso_login_redirect(
            redirect_url=redirect_url,
            microsoft_client_id=microsoft_client_id,
            google_client_id=google_client_id,
            generic_client_id=generic_client_id,
            request=request,
        )

    if SAMLAuthHandler.is_saml_configured():
        if is_admin_ui_disabled():
            return admin_ui_disabled()
        return await SAMLAuthHandler.build_login_redirect(request, saml_sso_cache, relay_state=SAML_DEBUG_RELAY_STATE)


@router.get("/sso/debug/callback", tags=["experimental"], include_in_schema=False)
async def debug_sso_callback(request: Request):
    """
    Returns the OpenID object returned by the SSO provider
    """
    _raise_if_sso_debug_disabled()

    from litellm.proxy._types import LiteLLM_JWTAuth
    from litellm.proxy.proxy_server import (
        general_settings,
        litellm_jwtauth,
    )

    jwt_handler: Final = ClaimReading(litellm_jwtauth)

    sso_jwt_handler: ClaimReading | None = None
    ui_access_mode: Final = general_settings.get("ui_access_mode", None)
    if ui_access_mode is not None and isinstance(ui_access_mode, dict):
        sso_jwt_handler = ClaimReading(
            LiteLLM_JWTAuth(
                team_ids_jwt_field=general_settings.get("ui_access_mode", {}).get("sso_group_jwt_field", None),
            )
        )

    microsoft_client_id: Final = os.getenv("MICROSOFT_CLIENT_ID", None)
    google_client_id: Final = os.getenv("GOOGLE_CLIENT_ID", None)
    generic_client_id: Final = os.getenv("GENERIC_CLIENT_ID", None)

    redirect_url = os.getenv("PROXY_BASE_URL", str(request.base_url))
    if redirect_url.endswith("/"):
        redirect_url += "sso/debug/callback"
    else:
        redirect_url += "/sso/debug/callback"

    result, received_response, access_token_payload, _sso_assertion = await _sso_provider_callback(
        request,
        redirect_url,
        google_client_id=google_client_id,
        microsoft_client_id=microsoft_client_id,
        generic_client_id=generic_client_id,
        jwt_handler=jwt_handler,
        sso_jwt_handler=sso_jwt_handler,
        return_raw_sso_response=True,
    )

    # If result is None, return a basic error message
    if result is None:
        return HTMLResponse(
            content="<h1>SSO Authentication Failed</h1><p>No data was returned from the SSO provider.</p>",
            status_code=400,
        )

    result_dict: Final = as_str_mapping(vars(result) if hasattr(result, "__dict__") else result) or {}

    # Filter out any None values and convert to JSON serializable format
    filtered_result: Final = {}
    for key, value in result_dict.items():
        if value is not None and not key.startswith("_"):
            if isinstance(value, (str, int, float, bool)) or value is None:
                filtered_result[key] = value
            else:
                try:
                    # Try to convert to string or another JSON serializable format
                    filtered_result[key] = str(value)
                except Exception as e:
                    filtered_result[key] = f"Complex value (not displayable): {e}"

    await warn_if_id_jag_capture_gap()
    return _render_sso_debug(filtered_result, received_response, access_token_payload)


def _render_sso_debug(
    filtered_result: Mapping[str, object],
    received_response: Mapping[str, object] | None,
    access_token_payload: Mapping[str, object] | None,
    *,
    saml: bool = False,
) -> HTMLResponse:
    # Defense-in-depth: ensure no bearer tokens leak into the rendered HTML even if
    # a non-conforming IdP places them in its userinfo response.
    safe_raw_claims: Final = {k: v for k, v in (received_response or {}).items() if k not in _OAUTH_TOKEN_FIELDS}
    safe_access_token_claims = {k: v for k, v in (access_token_payload or {}).items() if k not in _OAUTH_TOKEN_FIELDS}

    sso_payload: Final = {
        "parsed_by_proxy": filtered_result,
        "raw_claims": safe_raw_claims,
        **({} if saml else {"access_token_claims": safe_access_token_claims}),
    }

    # Replace the placeholder in the template with the actual data
    sso_payload_json: Final = json.dumps(sso_payload, indent=2, default=str).replace("</", "<\\/")
    html_content: Final = jwt_display_template.replace(
        "const ssoData = SSO_DATA;",
        f"const ssoData = {sso_payload_json};",
    )

    return HTMLResponse(content=html_content)
