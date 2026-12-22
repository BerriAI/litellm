import dataclasses
import threading
import uuid
from collections.abc import Awaitable, Callable
from datetime import datetime, timedelta, timezone
from typing import Final, cast

import pytest
from fastapi import Request
from starlette.datastructures import URL

import litellm
from litellm.caching.dual_cache import DualCache
from litellm.proxy import proxy_server
from litellm.proxy._types import (
    LiteLLM_JWTAuth,
    LiteLLM_TeamTableCachedObj,
    LitellmUserRoles,
    ProxyErrorTypes,
    ProxyException,
    UserAPIKeyAuth,
)
from litellm.proxy.auth import core, master_key_boot_check
from litellm.proxy.auth.auth_checks import LITELLM_SESSION_TOKEN_PREFIX
from litellm.proxy.auth.auth_utils import is_authentication_failure
from litellm.proxy.auth.host.facts import EndUserRow
from litellm.proxy.auth.host.python import PythonAuthHost
from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
from litellm.proxy.common_utils.encrypt_decrypt_utils import encrypt_bearer_token
from litellm.proxy.db.db_spend_update_writer import DBSpendUpdateWriter
from litellm.proxy.hooks.proxy_track_cost_callback import ProxyDBLogger
from litellm.rust_bridge._rust import RustAuth, RustAuthSettings, RustDenial, RustPlan

JWT: Final = "eyJhbGciOiJSUzI1NiIsImtpZCI6ImsifQ.eyJzdWIiOiJ1In0.c2ln"


def _accept(claims: dict[str, object]) -> bool:
    return True


@pytest.mark.parametrize(
    ("custom_validate", "expected"),
    [(None, RustPlan.Jwt), (_accept, RustPlan.JwtWithOperatorCode)],
    ids=["no_operator_code", "custom_validate_set"],
)
def test_a_jwt_is_planned_for_operator_code_only_when_custom_validate_is_set(
    custom_validate: Callable[[dict[str, object]], bool] | None, expected: RustPlan
) -> None:
    settings: Final = RustAuthSettings(
        {"enable_jwt_auth": True},
        LiteLLM_JWTAuth().model_copy(update={"custom_validate": custom_validate}),
        core.HostFacts(master_key=None, premium=True, has_db=False),
    )
    request: Final = core.AuthRequest(
        route="/chat/completions",
        method="POST",
        token=JWT,
        model=None,
        team_header=None,
        is_llm_api_route=True,
        runs_inference_checks=True,
        auth_enforced_pass_through=False,
        forwarded_routes=(),
        is_info_route=False,
        now=0.0,
    )

    assert RustAuth.plan(request, settings) == expected


@pytest.mark.parametrize(
    ("enable_jwt_auth", "expected"),
    [(True, RustPlan.Jwt), ("true", RustPlan.Key), (1, RustPlan.Key), (object(), RustPlan.Key)],
    ids=["true", "string_true", "one", "object"],
)
def test_jwt_auth_is_on_only_for_the_boolean_true(enable_jwt_auth: object, expected: RustPlan) -> None:
    settings: Final = RustAuthSettings(
        {"enable_jwt_auth": enable_jwt_auth},
        LiteLLM_JWTAuth(),
        core.HostFacts(master_key=None, premium=True, has_db=False),
    )

    assert RustAuth.plan(core.request(JWT, "/chat/completions", "POST"), settings) == expected


@pytest.mark.asyncio
async def test_a_host_failure_the_core_cannot_skip_propagates_as_a_failed_authentication(
    monkeypatch: pytest.MonkeyPatch, auth_host: Callable[..., PythonAuthHost]
) -> None:
    monkeypatch.setenv("JWT_PUBLIC_KEY_URL", "https://idp.example/jwks")
    settings: Final = RustAuthSettings(
        {"enable_jwt_auth": True},
        LiteLLM_JWTAuth(),
        core.HostFacts(master_key=None, premium=True, has_db=False),
    )

    class _Unreadable(DualCache):
        async def async_get_cache(self, *args: object, **kwargs: object) -> object:
            raise ConnectionError("cache down")

    failing: Final = dataclasses.replace(auth_host(), jwks_cache=_Unreadable())
    token: Final = "eyJhbGciOiJSUzI1NiIsImtpZCI6ImsifQ.eyJzdWIiOiJ1In0.c2ln"

    with pytest.raises(ConnectionError, match="cache down") as raised:
        await core.drive(RustAuth.verify_jwt(token, 0.0, settings), failing)
    assert is_authentication_failure(raised.value)


@pytest.mark.parametrize(
    ("public_routes", "route", "expected"),
    [
        (["/custom/route", 5, "/after/*"], "/after/x", RustPlan.Key),
        (["/custom/route", None], "/custom/route", RustPlan.Key),
        ({"/custom/route"}, "/custom/route", RustPlan.Public),
        (["/custom/route", 5], "/chat/completions", RustPlan.Key),
        (["/custom/route", 5], "/health/liveliness", RustPlan.Public),
        ("/custom/*", "/custom/route", RustPlan.Key),
        ("/custom/*", "/health/liveliness", RustPlan.Public),
        (5, "/custom/route", RustPlan.Key),
    ],
    ids=[
        "non_string_entry_voids_the_list",
        "null_entry_voids_the_list",
        "set_of_routes",
        "non_string_entry_grants_nothing",
        "built_in_route_beside_a_non_string_entry",
        "bare_string_is_not_a_route_list",
        "built_in_route_beside_a_bare_string",
        "number_is_not_a_route_list",
    ],
)
def test_a_malformed_public_routes_setting_never_fails_the_request(
    public_routes: object, route: str, expected: RustPlan
) -> None:
    settings: Final = RustAuthSettings(
        {"public_routes": public_routes}, None, core.HostFacts(master_key=None, premium=True, has_db=False)
    )

    assert RustAuth.plan(core.request(None, route, "POST"), settings) == expected


def _planned(route: str, token: str | None) -> RustPlan | RustDenial:
    return RustAuth.plan(core.request(token, route, "POST"), core.proxy_settings())


def _write_general_settings_in_place(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(proxy_server.general_settings, "enable_jwt_auth", True)


def _rebind_general_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(proxy_server, "general_settings", {"enable_jwt_auth": True})


def _switch_to_a_premium_license(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(proxy_server, "premium_user", True)


@pytest.mark.parametrize(
    ("premium", "general_settings", "route", "token", "change", "expected"),
    [
        (True, {}, "/chat/completions", JWT, _write_general_settings_in_place, RustPlan.Jwt),
        (True, {}, "/chat/completions", JWT, _rebind_general_settings, RustPlan.Jwt),
        (
            False,
            {"public_routes": ["/custom/route"]},
            "/custom/route",
            None,
            _switch_to_a_premium_license,
            RustPlan.Public,
        ),
    ],
    ids=["general_settings_written_in_place", "general_settings_rebound", "license_switched"],
)
def test_a_config_change_while_serving_decides_the_next_request(
    monkeypatch: pytest.MonkeyPatch,
    premium: bool,
    general_settings: dict[str, object],
    route: str,
    token: str | None,
    change: Callable[[pytest.MonkeyPatch], None],
    expected: RustPlan,
) -> None:
    monkeypatch.setattr(proxy_server, "general_settings", dict(general_settings))
    monkeypatch.setattr(proxy_server, "premium_user", premium)
    monkeypatch.setattr(proxy_server, "master_key", None)
    before: Final = _planned(route, token)

    change(monkeypatch)

    assert before == RustPlan.Key
    assert _planned(route, token) == expected


async def _authenticate(api_key: str, route: str = "/chat/completions") -> UserAPIKeyAuth:
    request: Final = Request(scope={"type": "http", "headers": [], "method": "POST", "path": route})
    request._url = URL(url=route)
    return await user_api_key_auth(
        request=request,
        api_key=api_key,
        azure_api_key_header="",
        anthropic_api_key_header=None,
        google_ai_studio_api_key_header=None,
        azure_apim_header=None,
        custom_litellm_key_header=None,
    )


@pytest.mark.asyncio
async def test_a_master_key_loaded_while_serving_admits_the_next_request(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(proxy_server, "general_settings", {})
    monkeypatch.setattr(proxy_server, "prisma_client", None)
    monkeypatch.setattr(proxy_server, "user_custom_auth", None)
    monkeypatch.setattr(proxy_server, "master_key", "sk-before-reload")
    with pytest.raises(ProxyException):
        _ = await _authenticate("Bearer sk-after-reload")

    monkeypatch.setattr(proxy_server, "master_key", "sk-after-reload")

    assert (await _authenticate("Bearer sk-after-reload")).user_role == LitellmUserRoles.PROXY_ADMIN


@pytest.mark.parametrize("presents_a_key", [True, False], ids=["unknown-key", "empty"])
@pytest.mark.parametrize("reloaded", [False, True], ids=["as-loaded", "after-a-reload-dropped-the-flag"])
@pytest.mark.asyncio
async def test_with_the_master_key_disabled_an_unknown_key_is_refused(
    monkeypatch: pytest.MonkeyPatch, presents_a_key: bool, reloaded: bool
) -> None:
    token: Final = f"sk-{uuid.uuid4().hex}" if presents_a_key else ""
    monkeypatch.setattr(master_key_boot_check, "_master_key_disabled_at_load", threading.Event())
    master_key_boot_check.disable_master_key_until_restart()
    monkeypatch.setattr(proxy_server, "general_settings", {} if reloaded else {"disable_master_key": True})
    monkeypatch.setattr(proxy_server, "prisma_client", None)
    monkeypatch.setattr(proxy_server, "database_url_configured", False)
    monkeypatch.setattr(proxy_server, "user_custom_auth", None)
    monkeypatch.setattr(proxy_server, "master_key", None)

    with pytest.raises(ProxyException) as denied:
        _ = await _authenticate(f"Bearer {token}")
    assert (denied.value.code, denied.value.type) == ("401", ProxyErrorTypes.auth_error), denied.value.message


def _login_token_for_an_unknown_admin() -> str:
    expires: Final = (datetime.now(timezone.utc) + timedelta(minutes=10)).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3]
    claims: Final = UserAPIKeyAuth(
        token="ui-token",
        expires=expires + "+00:00",
        user_id=f"unknown-{uuid.uuid4().hex}",
        team_id="litellm-dashboard",
        user_role=LitellmUserRoles.PROXY_ADMIN,
    )
    return encrypt_bearer_token(claims.model_dump_json(exclude_none=True), prefix=LITELLM_SESSION_TOKEN_PREFIX)


@pytest.mark.parametrize(
    ("disabled", "general_settings"),
    [(False, {}), (False, {"disable_master_key": True}), (True, {})],
    ids=["master-key-set", "flag-in-a-config-reread-before-the-restart", "master-key-disabled-after-startup"],
)
@pytest.mark.asyncio
async def test_a_login_token_authenticates_only_while_the_master_key_is_on(
    monkeypatch: pytest.MonkeyPatch, disabled: bool, general_settings: dict[str, object]
) -> None:
    monkeypatch.setenv("LITELLM_SALT_KEY", "<SALT_KEY>")
    monkeypatch.setattr(master_key_boot_check, "_master_key_disabled_at_load", threading.Event())
    if disabled:
        master_key_boot_check.disable_master_key_until_restart()
    monkeypatch.setattr(proxy_server, "general_settings", general_settings)
    monkeypatch.setattr(proxy_server, "prisma_client", None)
    monkeypatch.setattr(proxy_server, "database_url_configured", False)
    monkeypatch.setattr(proxy_server, "user_custom_auth", None)
    monkeypatch.setattr(proxy_server, "master_key", None if disabled else f"sk-{uuid.uuid4().hex}")
    monkeypatch.setattr(proxy_server, "ui_login_enabled", True)
    token: Final = _login_token_for_an_unknown_admin()

    if disabled:
        with pytest.raises(ProxyException) as denied:
            _ = await _authenticate(f"Bearer {token}", "/key/generate")
        assert (denied.value.code, denied.value.type) == ("401", ProxyErrorTypes.auth_error), denied.value.message
    else:
        assert (await _authenticate(f"Bearer {token}", "/key/generate")).user_role == LitellmUserRoles.PROXY_ADMIN


@pytest.mark.parametrize(
    ("database_url_configured", "code", "error_type"),
    [
        pytest.param(False, "401", ProxyErrorTypes.auth_error, id="no_database_configured"),
        pytest.param(True, "400", ProxyErrorTypes.no_db_connection, id="configured_database_not_connected"),
    ],
)
@pytest.mark.asyncio
async def test_a_wrong_key_without_a_database_is_an_outage_only_when_one_is_configured(
    monkeypatch: pytest.MonkeyPatch, database_url_configured: bool, code: str, error_type: ProxyErrorTypes
) -> None:
    monkeypatch.setattr(proxy_server, "general_settings", {})
    monkeypatch.setattr(proxy_server, "prisma_client", None)
    monkeypatch.setattr(proxy_server, "database_url_configured", database_url_configured)
    monkeypatch.setattr(proxy_server, "user_custom_auth", None)
    monkeypatch.setattr(proxy_server, "master_key", "sk-the-master-key")

    assert (await _authenticate("Bearer sk-the-master-key")).user_role == LitellmUserRoles.PROXY_ADMIN
    with pytest.raises(ProxyException) as denied:
        _ = await _authenticate("Bearer sk-not-the-master-key")
    assert (denied.value.code, denied.value.type) == (code, error_type), denied.value.message


@pytest.mark.parametrize(
    ("key_from_db", "expected_failed_authentication"),
    [
        pytest.param(None, True, id="db_key_lookup_before_authentication"),
        pytest.param(
            UserAPIKeyAuth(api_key="sk-team-key", team_id="team-1"),
            False,
            id="team_lookup_after_authentication",
        ),
    ],
)
@pytest.mark.asyncio
async def test_a_host_failure_marks_failed_authentication_only_before_the_key_authenticates(
    auth_host: Callable[..., PythonAuthHost],
    key_from_db: UserAPIKeyAuth | None,
    expected_failed_authentication: bool,
) -> None:
    token: Final = "sk-team-key"
    settings: Final = RustAuthSettings(
        {},
        None,
        core.HostFacts(master_key="sk-master", premium=False, has_db=True, db_configured=True),
    )

    class _FailingHost(PythonAuthHost):
        async def db_key(self, hash: str, end_user: EndUserRow) -> UserAPIKeyAuth | None:
            if key_from_db is None:
                raise ConnectionError("db down")
            return key_from_db

        async def key_team(self, team_id: str) -> LiteLLM_TeamTableCachedObj | None:
            raise ConnectionError("db down")

    base: Final = auth_host(api_key=token)
    host: Final = _FailingHost(
        route=base.route,
        parent_otel_span=base.parent_otel_span,
        http=base.http,
        prisma_client=base.prisma_client,
        user_api_key_cache=base.user_api_key_cache,
        jwks_cache=base.jwks_cache,
        proxy_logging_obj=base.proxy_logging_obj,
        llm_router=base.llm_router,
        llm_model_list=base.llm_model_list,
        model_max_budget_limiter=base.model_max_budget_limiter,
        litellm_proxy_admin_name=base.litellm_proxy_admin_name,
        litellm_jwtauth=base.litellm_jwtauth,
        agent_lookup=base.agent_lookup,
        http_handler=base.http_handler,
        shared_fetches=base.shared_fetches,
        api_key=base.api_key,
    )

    with pytest.raises(ConnectionError, match="db down") as raised:
        await core.drive(
            RustAuth.authenticate_key(core.request(token, "/chat/completions", "POST"), token, settings),
            host,
        )
    assert is_authentication_failure(raised.value) is expected_failed_authentication


class _Rows:
    def __init__(self) -> None:
        self.written: tuple[dict[str, object], ...] = ()

    async def update_database(self, **kwargs: object) -> None:
        self.written = (*self.written, kwargs)


async def _raise_from_custom_auth(request: Request, api_key: str) -> UserAPIKeyAuth:
    raise ValueError("user not allowed")


async def _expired_custom_auth_token(request: Request, api_key: str) -> UserAPIKeyAuth:
    return UserAPIKeyAuth(api_key="custom-caller", expires=datetime(2020, 1, 1, tzinfo=timezone.utc))


@pytest.mark.parametrize(
    ("api_key", "headers", "general_settings", "custom_auth", "premium", "rows"),
    [
        pytest.param("", (), {}, None, False, 0, id="no_key"),
        pytest.param("Bearer sk-not-the-master-key", (), {}, None, False, 0, id="wrong_key_without_a_database"),
        pytest.param(
            "Bearer sk-the-master-key",
            (),
            {"allowed_routes": ["/embeddings"]},
            None,
            False,
            0,
            id="route_outside_the_proxy_allowed_routes",
        ),
        pytest.param("Bearer sk-anything", (), {}, _raise_from_custom_auth, False, 0, id="custom_auth_raises"),
        pytest.param("Bearer sk-anything", (), {}, _expired_custom_auth_token, False, 0, id="custom_auth_expired"),
        pytest.param(f"Bearer {JWT}", (), {"enable_jwt_auth": True}, None, False, 0, id="jwt_without_a_license"),
        pytest.param(
            "Bearer opaque-oauth2-token",
            (),
            {"enable_oauth2_auth": True},
            None,
            True,
            0,
            id="oauth2_introspection_not_configured",
        ),
        pytest.param(
            "Bearer sk-the-master-key",
            ((b"x-litellm-impersonate-user", b"u1"), (b"x-litellm-impersonate-encoding", b"rot13")),
            {},
            None,
            False,
            1,
            id="master_key_refused_after_authenticating",
        ),
    ],
)
@pytest.mark.asyncio
async def test_a_refusal_writes_a_spend_row_only_once_the_credential_authenticated(
    monkeypatch: pytest.MonkeyPatch,
    api_key: str,
    headers: tuple[tuple[bytes, bytes], ...],
    general_settings: dict[str, object],
    custom_auth: Callable[[Request, str], Awaitable[UserAPIKeyAuth]] | None,
    premium: bool,
    rows: int,
) -> None:
    written: Final = _Rows()
    monkeypatch.delenv("OAUTH_TOKEN_INFO_ENDPOINT", raising=False)
    monkeypatch.setattr(litellm, "callbacks", [ProxyDBLogger(spend_writer=lambda: cast(DBSpendUpdateWriter, written))])
    monkeypatch.setattr(litellm, "enable_post_custom_auth_checks", True, raising=False)
    monkeypatch.setattr(proxy_server, "general_settings", general_settings)
    monkeypatch.setattr(proxy_server, "premium_user", premium)
    monkeypatch.setattr(proxy_server, "prisma_client", None)
    monkeypatch.setattr(proxy_server, "database_url_configured", False)
    monkeypatch.setattr(proxy_server, "user_custom_auth", custom_auth)
    monkeypatch.setattr(proxy_server, "master_key", "sk-the-master-key")
    request: Final = Request(
        scope={"type": "http", "headers": list(headers), "method": "POST", "path": "/chat/completions"}
    )
    request._url = URL(url="/chat/completions")

    with pytest.raises(ProxyException):
        await user_api_key_auth(
            request=request,
            api_key=api_key,
            azure_api_key_header="",
            anthropic_api_key_header=None,
            google_ai_studio_api_key_header=None,
            azure_apim_header=None,
            custom_litellm_key_header=None,
        )
    assert len(written.written) == rows
