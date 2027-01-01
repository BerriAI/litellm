"""
Login utilities for handling user authentication in the proxy server.

This module contains the core login logic that can be reused across different
login endpoints (e.g., /login and /v2/login).
"""

import asyncio
import os
import secrets
from collections.abc import Mapping
from datetime import datetime, timedelta, timezone
from types import MappingProxyType
from typing import TYPE_CHECKING, Final, Literal, TypeAlias, cast
from urllib.parse import urlparse

import jwt
from fastapi import HTTPException, Request, status
from pydantic import TypeAdapter

import litellm
from litellm._logging import verbose_proxy_logger
from litellm.constants import LITELLM_PROXY_ADMIN_NAME, LITELLM_UI_SESSION_DURATION
from litellm.litellm_core_utils.duration_parser import duration_in_seconds
from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler
from litellm.proxy._types import (
    LiteLLM_UserTable,
    LitellmUserRoles,
    ProxyErrorTypes,
    ProxyException,
    UpdateUserRequest,
    UserAPIKeyAuth,
)
from litellm.proxy.auth.auth_utils import async_is_sso_provider_fully_configured, is_sso_provider_fully_configured
from litellm.proxy.auth.ip_address_utils import IPAddressUtils
from litellm.proxy.auth.login_throttle import LoginAttempt, LoginThrottle
from litellm.proxy.auth.network import ip_in_networks, parse_trusted_proxy_ranges
from litellm.proxy.auth.password_policy import is_breach_check_enabled, is_password_breached
from litellm.proxy.auth.trusted_proxy_utils import TRUSTED_PROXY_RANGES_KEY
from litellm.proxy.common_utils.fips import fips_mode_active
from litellm.proxy.management_endpoints.internal_user_endpoints import user_update
from litellm.proxy.management_endpoints.key_management_endpoints import (
    generate_key_helper_fn,
)
from litellm.proxy.management_endpoints.ui_sso import (
    get_disabled_non_admin_personal_key_creation,
)
from litellm.proxy.utils import (
    PrismaClient,
    get_proxy_base_url,
    get_server_root_path,
    hash_password,
    run_off_loop_if_fips,
    verify_password,
)
from litellm.repositories.user_repository import UserRepository
from litellm.secret_managers.main import get_secret_bool
from litellm.types.proxy.ui_sso import ReturnedUITokenObject

INVALID_UI_CREDENTIALS_MESSAGE: Final = (
    "Invalid credentials used to access UI. Check 'UI_USERNAME' and 'UI_PASSWORD', or the password set for your user"
)
INVALID_USER_PASSWORD_MESSAGE: Final = "Invalid credentials used to access UI. Check the password set for your user"

if TYPE_CHECKING:
    from prisma import types as prisma_types

BREACH_RECHECK_INTERVAL: Final = timedelta(hours=24)
PASSWORD_RESET_ALLOWED_ROUTES: Final = ("/user/password/change", "/session/logout", "/management/v1/users/me")
_JSON_MEDIA_TYPE: Final = "application/json"
PASSWORD_SESSION_METADATA: Final = MappingProxyType({"login_method": "username_password"})

_Origin: TypeAlias = tuple[str, str, int]
_OBJECT_TUPLE: Final = TypeAdapter[tuple[object, ...]](tuple[object, ...])


def _media_type(content_type: str | None) -> str:
    return (content_type or "").partition(";")[0].strip().lower()


def _normalize_origin(url: str, *, strict_origin: bool = False) -> _Origin | None:
    candidate: Final = url.strip()
    if not candidate:
        return None
    try:
        parsed: Final = urlparse(candidate)
        port: Final = parsed.port
    except ValueError:
        return None
    scheme: Final = parsed.scheme.lower()
    hostname: Final = (parsed.hostname or "").lower()
    if scheme not in {"http", "https"} or not hostname:
        return None
    if parsed.username is not None or parsed.password is not None:
        return None
    if strict_origin and any((parsed.path, parsed.params, parsed.query, parsed.fragment)):
        return None
    resolved_port: Final = port if port is not None else (443 if scheme == "https" else 80)
    return (scheme, hostname, resolved_port)


def _has_explicit_port(host: str) -> bool:
    if host.startswith("["):
        return "]:" in host
    return ":" in host


def _is_trusted_proxy_peer(request: Request, general_settings: Mapping[str, object]) -> bool:
    direct_ip: Final = request.client.host if request.client else None
    if direct_ip is None:
        return False
    trusted_networks: Final = parse_trusted_proxy_ranges(
        general_settings.get(TRUSTED_PROXY_RANGES_KEY),
        setting_name=TRUSTED_PROXY_RANGES_KEY,
    )
    if ip_in_networks(direct_ip, trusted_networks):
        return True
    return IPAddressUtils.is_request_from_trusted_proxy(request, general_settings=general_settings)


def _trusted_proxy_origin(request: Request, general_settings: Mapping[str, object]) -> _Origin | None:
    if not _is_trusted_proxy_peer(request, general_settings):
        return None
    headers: Final = request.headers
    forwarded_proto: Final = headers.get("x-forwarded-proto", "").partition(",")[0].strip().lower()
    scheme: Final = forwarded_proto if forwarded_proto in {"http", "https"} else request.url.scheme.lower()
    forwarded_host: Final = headers.get("x-forwarded-host", "").partition(",")[0].strip()
    host: Final = forwarded_host or headers.get("host", "").strip() or request.url.netloc
    forwarded_port: Final = headers.get("x-forwarded-port", "").partition(",")[0].strip()
    netloc: Final = f"{host}:{forwarded_port}" if forwarded_port and not _has_explicit_port(host) else host
    return _normalize_origin(f"{scheme}://{netloc}", strict_origin=True)


def _public_proxy_origin(request: Request, general_settings: Mapping[str, object]) -> _Origin | None:
    configured_base_url: Final = get_proxy_base_url()
    if configured_base_url:
        configured_origin: Final = _normalize_origin(configured_base_url)
        if configured_origin is not None:
            return configured_origin
    forwarded_origin: Final = _trusted_proxy_origin(request, general_settings)
    if forwarded_origin is not None:
        return forwarded_origin
    return _normalize_origin(str(request.base_url))


def _allowed_login_origins(request: Request, general_settings: Mapping[str, object]) -> frozenset[_Origin]:
    control_plane_url: Final = general_settings.get("control_plane_url")
    configured_origins: Final = general_settings.get("ui_login_allowed_origins")
    configured_entries: Final[tuple[object, ...]] = (
        _OBJECT_TUPLE.validate_python(configured_origins) if isinstance(configured_origins, (list, tuple, set)) else ()
    )
    extra_entries: Final[tuple[object, ...]] = (
        *((control_plane_url,) if isinstance(control_plane_url, str) else ()),
        *configured_entries,
    )
    proxy_origin: Final = _public_proxy_origin(request, general_settings)
    return frozenset(
        origin
        for origin in (
            proxy_origin,
            *(_normalize_origin(entry) for entry in extra_entries if isinstance(entry, str)),
        )
        if origin is not None
    )


def _is_disallowed_sign_in_origin(request: Request, general_settings: Mapping[str, object]) -> bool:
    headers: Final = request.headers
    origin_header: Final = headers.get("origin")
    if origin_header is not None:
        parsed_origin: Final = _normalize_origin(origin_header, strict_origin=True)
        if parsed_origin is None:
            return True
        return parsed_origin not in _allowed_login_origins(request, general_settings)
    fetch_site_raw: Final = headers.get("sec-fetch-site")
    has_fetch_metadata: Final = (
        fetch_site_raw is not None
        or headers.get("sec-fetch-mode") is not None
        or headers.get("sec-fetch-dest") is not None
    )
    if not has_fetch_metadata:
        return False
    return (fetch_site_raw or "").strip().lower() != "same-origin"


def reject_cross_site_sign_in(
    request: Request,
    *,
    json_body: bool,
    general_settings: Mapping[str, object],
) -> None:
    if _is_disallowed_sign_in_origin(request, general_settings):
        raise ProxyException(
            message="Sign-in was submitted from an untrusted origin. Open this proxy's login page and sign in there.",
            type=ProxyErrorTypes.auth_error,
            param="origin",
            code=status.HTTP_403_FORBIDDEN,
        )
    if json_body and _media_type(request.headers.get("content-type")) != _JSON_MEDIA_TYPE:
        raise ProxyException(
            message="Sign-in requests to this endpoint require Content-Type: application/json.",
            type=ProxyErrorTypes.auth_error,
            param="content-type",
            code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
        )


def _breach_recheck_due(last_breach_check_at: datetime | None) -> bool:
    if last_breach_check_at is None:
        return True
    last_checked_utc: Final = (
        last_breach_check_at
        if last_breach_check_at.tzinfo is not None
        else last_breach_check_at.replace(tzinfo=timezone.utc)
    )
    return datetime.now(timezone.utc) - last_checked_utc >= BREACH_RECHECK_INTERVAL


async def screen_login_password_for_breach(
    user_id: str,
    password: str,
    last_breach_check_at: datetime | None,
    general_settings: Mapping[str, object],
    prisma_client: PrismaClient,
    client: AsyncHTTPHandler | None = None,
) -> bool:
    """Screens a successfully verified login password against HIBP, stamps
    ``password_reset_required`` when breached, and returns whether a breach was
    found so the login it runs in can restrict the session it is about to mint.
    Fails open (HIBP or DB trouble never fails the login) and rechecks a given
    user at most once per ``BREACH_RECHECK_INTERVAL``."""
    if not is_breach_check_enabled(general_settings):
        return False
    if not _breach_recheck_due(last_breach_check_at):
        return False
    breached: Final = await is_password_breached(password, general_settings, client)
    checked_at: Final = datetime.now(timezone.utc)
    breached_update: Final[prisma_types.LiteLLM_UserTableUpdateInput] = {
        "last_breach_check_at": checked_at,
        "password_reset_required": True,
    }
    recheck_update: Final[prisma_types.LiteLLM_UserTableUpdateInput] = {"last_breach_check_at": checked_at}
    update_data: Final = breached_update if breached else recheck_update
    find_user: Final[prisma_types.LiteLLM_UserTableWhereInput] = {"user_id": user_id}
    try:
        await UserRepository(prisma_client).table.update(where=find_user, data=update_data)
    except Exception as e:  # noqa: BLE001  # a failed stamp must never surface into the login
        verbose_proxy_logger.warning("Login-time breach screening could not update user %s: %s", user_id, e)
    return breached


_ONE_FIPS_LOGIN_AT_A_TIME: Final = asyncio.Lock()


async def _password_matches(password: str, stored: str, attempt: LoginAttempt) -> bool:
    """Checks inline, or in FIPS mode one login at a time, refusing a login whose user got blocked while it waited."""
    if not fips_mode_active():
        return verify_password(password, stored)
    async with _ONE_FIPS_LOGIN_AT_A_TIME:
        await attempt.refuse_if_blocked_while_waiting()
        return await run_off_loop_if_fips(verify_password, password, stored)


async def _rehash_password_if_needed(user_id: str, password: str, stored: str) -> None:
    """Rehash legacy password (SHA256) to scrypt on successful login."""
    if stored.startswith(("scrypt:", "pbkdf2:")):
        return
    from litellm.proxy.proxy_server import prisma_client

    if prisma_client is not None:
        await UserRepository(prisma_client).table.update(
            where={"user_id": user_id},
            data={"password": hash_password(password)},
        )


def get_ui_credentials(master_key: str | None) -> tuple[str, str]:
    """
    Get UI username and password from environment variables or master key.

    Args:
        master_key: Master key for the proxy (used as fallback for password)

    Returns:
        tuple[str, str]: A tuple containing (ui_username, ui_password)

    Raises:
        ProxyException: If neither UI_PASSWORD nor master_key is available
    """
    ui_username: Final = os.getenv("UI_USERNAME", "admin")
    ui_password = os.getenv("UI_PASSWORD", None)
    if ui_password is None:
        ui_password = str(master_key) if master_key is not None else None
    if ui_password is None:
        raise ProxyException(
            message="set Proxy master key to use UI. https://docs.litellm.ai/docs/proxy/virtual_keys. If set, use `--detailed_debug` to debug issue.",
            type=ProxyErrorTypes.auth_error,
            param="UI_PASSWORD",
            code=500,
        )
    return ui_username, ui_password


def _matches_env_credentials(username: str, password: str, master_key: str | None) -> bool:
    ui_username, ui_password = get_ui_credentials(master_key)
    return secrets.compare_digest(username.encode("utf-8"), ui_username.encode("utf-8")) and secrets.compare_digest(
        password.encode("utf-8"), ui_password.encode("utf-8")
    )


def _admin_credentials_match(
    username: str, password: str, master_key: str, general_settings: Mapping[str, object]
) -> bool:
    return general_settings.get("disable_env_credential_login") is not True and _matches_env_credentials(
        username, password, master_key
    )


def _invalid_credentials_message(general_settings: Mapping[str, object]) -> str:
    """Use the same message for unknown users and wrong passwords after the SSO gate."""
    if general_settings.get("disable_env_credential_login") is True:
        return INVALID_USER_PASSWORD_MESSAGE
    return INVALID_UI_CREDENTIALS_MESSAGE


def is_env_credential_login_enabled(
    general_settings: Mapping[str, object], *, allow_secret_manager: bool = True
) -> bool:
    """Whether a login with UI_USERNAME/UI_PASSWORD (or the master-key fallback) can succeed.

    Two settings can turn it off: `disable_env_credential_login` unconditionally, and
    `disable_password_login_when_sso_enabled` as a side effect, since its gate rejects
    every username/password login before the env comparison runs. Feeds both the
    `authenticate_user` gate and the Admin UI warning banner, so the banner never nags
    about a login path that is already unreachable.
    """
    if general_settings.get("disable_env_credential_login") is True:
        return False
    if general_settings.get("disable_password_login_when_sso_enabled") is True and is_sso_provider_fully_configured(
        allow_secret_manager=allow_secret_manager
    ):
        return False
    return True


async def async_is_env_credential_login_enabled(general_settings: Mapping[str, object]) -> bool:
    if general_settings.get("disable_env_credential_login") is True:
        return False
    return not (
        general_settings.get("disable_password_login_when_sso_enabled") is True
        and await async_is_sso_provider_fully_configured()
    )


class LoginResult:
    """Result object containing authentication data from login."""

    user_id: str
    key: str
    user_email: str | None
    user_role: str
    login_method: Literal["sso", "username_password"]
    password_reset_required: bool

    def __init__(
        self,
        user_id: str,
        key: str,
        user_email: str | None,
        user_role: str,
        login_method: Literal["sso", "username_password"] = "username_password",
        password_reset_required: bool = False,
    ):
        self.user_id = user_id
        self.key = key
        self.user_email = user_email
        self.user_role = user_role
        self.login_method = login_method
        self.password_reset_required = password_reset_required


async def authenticate_user(
    username: str,
    password: str,
    master_key: str | None,
    prisma_client: PrismaClient | None,
    throttle: LoginThrottle,
    general_settings: Mapping[str, object] = MappingProxyType({}),
) -> LoginResult:
    """
    Authenticate a user and generate an API key for UI access.

    This function handles two login scenarios:
    1. Admin login using UI_USERNAME and UI_PASSWORD
    2. User login using email and password from database

    Args:
        username: Username or email from the login form
        password: Password from the login form
        master_key: Master key for the proxy (required)
        prisma_client: Prisma database client (optional)
        throttle: Failed sign-in accounting for this request's source address
        general_settings: Proxy general_settings, checked for
            `disable_password_login_when_sso_enabled` and
            `disable_env_credential_login`

    Returns:
        LoginResult: Object containing authentication data

    Raises:
        ProxyException: If authentication fails or required configuration is missing,
            or if username/password login is disabled while SSO is configured

    Recovery: an admin locked out of the UI by
    `disable_password_login_when_sso_enabled`, or by the failed sign-in block in
    `throttle`, can still administer the proxy over the API with the master key
    (Authorization: Bearer <master_key>), which never goes through this function.
    No credential, the env admin credentials and the master key included, is
    exempt from the block. To restore UI username/password login, unset the
    setting in config.yaml (or the DB-persisted general_settings) and restart the
    proxy; this is a deliberate, auditable config change rather than a hidden
    bypass.

    The gate below requires the SSO provider to be FULLY configured (every
    companion secret/endpoint an actual sign-in needs), not merely that a
    client id is present, so an incomplete SSO setup can never disable the
    only working login path.
    """
    if master_key is None:
        raise ProxyException(
            message="Master Key not set for Proxy. Please set Master Key to use Admin UI. Set `LITELLM_MASTER_KEY` in .env or set general_settings:master_key in config.yaml.  https://docs.litellm.ai/docs/proxy/virtual_keys. If set, use `--detailed_debug` to debug issue.",
            type=ProxyErrorTypes.auth_error,
            param="master_key",
            code=500,
        )

    attempt: Final = await throttle.attempt(username)
    # Readiness may need the remote secret manager. Count SSO rejections so a
    # blocked login is refused before it can make that request again.
    if (
        general_settings.get("disable_password_login_when_sso_enabled") is True
        and await async_is_sso_provider_fully_configured()
    ):
        await attempt.failed()
        raise ProxyException(
            message=(
                "Username/password login is disabled because SSO is configured "
                "and 'disable_password_login_when_sso_enabled' is set. Sign in via SSO."
            ),
            type=ProxyErrorTypes.auth_error,
            param="disable_password_login_when_sso_enabled",
            code=403,
        )

    return await _sign_in(username, password, master_key, prisma_client, attempt, general_settings)


async def _sign_in(
    username: str,
    password: str,
    master_key: str,
    prisma_client: PrismaClient | None,
    attempt: LoginAttempt,
    general_settings: Mapping[str, object],
) -> LoginResult:
    admin_credentials_match: Final = _admin_credentials_match(username, password, master_key, general_settings)
    # Check if we can find the `username` in the db. On the UI, users can enter username=their email
    _user_row: LiteLLM_UserTable | None = None
    user_role: (
        Literal[
            LitellmUserRoles.PROXY_ADMIN,
            LitellmUserRoles.PROXY_ADMIN_VIEW_ONLY,
            LitellmUserRoles.INTERNAL_USER,
            LitellmUserRoles.INTERNAL_USER_VIEW_ONLY,
        ]
        | None
    ) = None

    if prisma_client is not None:
        _user_row = cast(
            LiteLLM_UserTable | None,
            await UserRepository(prisma_client).table.find_first(
                where={"user_email": {"equals": username, "mode": "insensitive"}}
            ),
        )

    """
    To login to Admin UI, we support the following
    - Login with UI_USERNAME and UI_PASSWORD
    - Login with Invite Link `user_email` and `password` combination
    """
    if admin_credentials_match:
        # Non SSO -> If user is using UI_USERNAME and UI_PASSWORD they are Proxy admin
        user_role = LitellmUserRoles.PROXY_ADMIN
        user_id = LITELLM_PROXY_ADMIN_NAME

        # we want the key created to have PROXY_ADMIN_PERMISSIONS
        key_user_id: Final = os.getenv("PROXY_ADMIN_ID", LITELLM_PROXY_ADMIN_NAME)

        # Admin is Authe'd in - generate key for the UI to access Proxy

        # ensure this user is set as the proxy admin, in this route there is no sso, we can assume this user is only the admin
        await user_update(
            data=UpdateUserRequest(
                user_id=key_user_id,
                user_role=user_role,
            ),
            user_api_key_dict=UserAPIKeyAuth(
                user_role=LitellmUserRoles.PROXY_ADMIN,
            ),
        )

        if os.getenv("DATABASE_URL") is not None:
            response = await generate_key_helper_fn(
                llm_router=None,
                request_type="key",
                actor=None,
                key_writer=None,
                user_role=LitellmUserRoles.PROXY_ADMIN,
                duration=LITELLM_UI_SESSION_DURATION,
                key_max_budget=litellm.max_ui_session_budget,
                models=[],
                aliases={},
                config={},
                spend=0,
                user_id=key_user_id,
                team_id="litellm-dashboard",
            )
        else:
            raise ProxyException(
                message="No Database connected. Set DATABASE_URL in .env. If set, use `--detailed_debug` to debug issue.",
                type=ProxyErrorTypes.auth_error,
                param="DATABASE_URL",
                code=500,
            )

        key = response["token"]

        if get_secret_bool("EXPERIMENTAL_UI_LOGIN"):
            from litellm.proxy.auth.auth_checks import ExperimentalUIJWTToken

            user_info: LiteLLM_UserTable | None = None
            if _user_row is not None:
                user_info = _user_row
            elif user_id is not None:  # if user_id is not None, we are using the UI_USERNAME and UI_PASSWORD
                user_info = LiteLLM_UserTable(
                    user_id=user_id,
                    user_role=user_role,
                    models=[],
                    max_budget=litellm.max_ui_session_budget,
                )
            if user_info is None:
                raise HTTPException(
                    status_code=401,
                    detail={"error": "User Information is required for experimental UI login"},
                )

            key = ExperimentalUIJWTToken.get_experimental_ui_login_jwt_auth_token(user_info)

        await attempt.succeeded()

        return LoginResult(
            user_id=user_id,
            key=key,
            user_email=None,
            user_role=user_role,
            login_method="username_password",
        )

    elif _user_row is not None:
        """
        When sharing invite links

        -> if the user has no role in the DB assume they are only a viewer
        """
        user_id = getattr(_user_row, "user_id", "unknown")
        user_role = getattr(_user_row, "user_role", LitellmUserRoles.INTERNAL_USER_VIEW_ONLY)
        user_email: Final = getattr(_user_row, "user_email", "unknown")
        _password: Final = getattr(_user_row, "password", "unknown")

        if _password is None:
            raise ProxyException(
                message="User has no password set. Please set a password for the user via `/user/update`.",
                type=ProxyErrorTypes.auth_error,
                param="password",
                code=401,
            )

        if await _password_matches(password, _password, attempt):
            await _rehash_password_if_needed(_user_row.user_id, password, _password)
            breached_now: Final = prisma_client is not None and await screen_login_password_for_breach(
                user_id=_user_row.user_id,
                password=password,
                last_breach_check_at=getattr(_user_row, "last_breach_check_at", None),
                general_settings=general_settings,
                prisma_client=prisma_client,
            )
            password_reset_required: Final = breached_now or getattr(_user_row, "password_reset_required", None) is True
            if os.getenv("DATABASE_URL") is not None:
                response = await generate_key_helper_fn(
                    llm_router=None,
                    request_type="key",
                    user_role=user_role,
                    duration=LITELLM_UI_SESSION_DURATION,
                    key_max_budget=litellm.max_ui_session_budget,
                    spend=0,
                    user_id=user_id,
                    team_id="litellm-dashboard",
                    allowed_routes=list(PASSWORD_RESET_ALLOWED_ROUTES) if password_reset_required else None,
                    metadata={
                        **PASSWORD_SESSION_METADATA,
                        **({"password_reset_required": True} if password_reset_required else {}),
                    },
                )
            else:
                raise ProxyException(
                    message="No Database connected. Set DATABASE_URL in .env. If set, use `--detailed_debug` to debug issue.",
                    type=ProxyErrorTypes.auth_error,
                    param="DATABASE_URL",
                    code=500,
                )

            key = response["token"]

            await attempt.succeeded()

            return LoginResult(
                user_id=user_id,
                key=key,
                user_email=user_email,
                user_role=cast(str, user_role),
                login_method="username_password",
                password_reset_required=password_reset_required,
            )
        else:
            await attempt.failed()
            raise ProxyException(
                message=_invalid_credentials_message(general_settings),
                type=ProxyErrorTypes.auth_error,
                param="invalid_credentials",
                code=401,
            )
    else:
        await attempt.failed()
        raise ProxyException(
            message=_invalid_credentials_message(general_settings),
            type=ProxyErrorTypes.auth_error,
            param="invalid_credentials",
            code=401,
        )


def _ui_session_exp_timestamp() -> int:
    """The ``exp`` claim (unix seconds) for a UI session cookie, ``LITELLM_UI_SESSION_DURATION``
    from now. The virtual key sealed inside the cookie already expires after this same
    duration; stamping the JWT itself gives the cookie the bounded lifetime the dashboard's
    client-side expiry check and the server-side session-cookie readers both assume, instead
    of a token that stays signature-valid until the master key rotates."""
    ttl_seconds: Final = duration_in_seconds(LITELLM_UI_SESSION_DURATION)
    return int((datetime.now(timezone.utc) + timedelta(seconds=ttl_seconds)).timestamp())


def encode_ui_session_jwt(returned_ui_token_object: ReturnedUITokenObject, master_key: str) -> str:
    """Encode a UI session cookie JWT with a bounded ``exp``.

    The single choke point every UI login path (SSO and username/password /login, /v2,
    /v3) uses to mint the ``token`` cookie, so the cookie's lifetime is set in exactly one
    place and cannot drift between paths. Without the ``exp`` the cookie is valid until the
    master key rotates, and the session-cookie readers that require a bounded lifetime
    (the MCP interactive sign-in) reject it.
    """
    claims: Final[dict[str, object]] = {**cast(dict, returned_ui_token_object), "exp": _ui_session_exp_timestamp()}
    return jwt.encode(claims, master_key, algorithm="HS256")


def create_ui_token_object(
    login_result: LoginResult,
    general_settings: dict,
    premium_user: bool,
) -> ReturnedUITokenObject:
    """
    Create a ReturnedUITokenObject from a LoginResult.

    Args:
        login_result: The result from authenticate_user
        general_settings: General proxy settings dictionary
        premium_user: Whether premium features are enabled

    Returns:
        ReturnedUITokenObject: Token object ready for JWT encoding
    """
    disabled_non_admin_personal_key_creation: Final = get_disabled_non_admin_personal_key_creation(
        login_result.user_role
    )

    return ReturnedUITokenObject(
        user_id=login_result.user_id,
        key=login_result.key,
        user_email=login_result.user_email,
        user_role=login_result.user_role,
        login_method=login_result.login_method,
        premium_user=premium_user,
        auth_header_name=general_settings.get("litellm_key_header_name", "Authorization"),
        disabled_non_admin_personal_key_creation=disabled_non_admin_personal_key_creation,
        server_root_path=get_server_root_path(),
        password_reset_required=login_result.password_reset_required,
    )
