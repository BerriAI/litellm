from collections.abc import Mapping
from types import SimpleNamespace
from typing import Final
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi import HTTPException

from litellm.proxy._types import (
    GenerateKeyRequest,
    LiteLLM_VerificationToken,
    LitellmUserRoles,
    NewUserRequest,
    ProxyException,
    RegenerateKeyRequest,
    UpdateKeyRequest,
    UserAPIKeyAuth,
)
from litellm.proxy.auth.auth_utils import key_config_model_list_denial
from litellm.proxy.management_endpoints.internal_user_endpoints import new_user
from litellm.proxy.management_endpoints.key_management_endpoints import (
    _common_key_generation_helper,
    _execute_virtual_key_regeneration,
    update_key_fn,
)
from litellm.types.proxy.management_endpoints.key_management_endpoints import BulkUpdateKeyRequest

pytestmark = pytest.mark.usefixtures("row_stores")

_UNTOUCHED: Final = object()
_KEY_CONFIG: Final = {"model_list": [{"model_name": "gpt-4o"}]}
_OTHER_KEY_CONFIG: Final = {"model_list": [{"model_name": "gpt-4o-mini"}]}
_NON_ADMIN_HOLDER: Final = UserAPIKeyAuth(
    user_role=LitellmUserRoles.INTERNAL_USER, api_key="test-internal-key", user_id="internal_user"
)
_ADMIN_VIEWER: Final = UserAPIKeyAuth(
    user_role=LitellmUserRoles.PROXY_ADMIN_VIEW_ONLY, api_key="test-viewer-key", user_id="viewer"
)
_PROXY_ADMIN: Final = UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN, api_key="test-admin-key", user_id="admin")


@pytest.mark.parametrize(
    "caller, sent, stored, allowed",
    [
        pytest.param(_NON_ADMIN_HOLDER, _KEY_CONFIG, None, False, id="model list on a key with none stored"),
        pytest.param(_NON_ADMIN_HOLDER, {**_OTHER_KEY_CONFIG, "x": 1}, _KEY_CONFIG, False, id="model list replaced"),
        pytest.param(_ADMIN_VIEWER, _KEY_CONFIG, None, False, id="admin viewer"),
        pytest.param(_NON_ADMIN_HOLDER, {"x": 1}, None, True, id="unrelated entry"),
        pytest.param(_NON_ADMIN_HOLDER, {**_KEY_CONFIG, "x": 1}, _KEY_CONFIG, True, id="unrelated entry, same list"),
        pytest.param(_NON_ADMIN_HOLDER, {"model_list": []}, _KEY_CONFIG, True, id="model list emptied"),
        pytest.param(_NON_ADMIN_HOLDER, {}, _KEY_CONFIG, True, id="cleared"),
        pytest.param(_NON_ADMIN_HOLDER, _KEY_CONFIG, _KEY_CONFIG, True, id="resent unchanged"),
        pytest.param(_NON_ADMIN_HOLDER, _UNTOUCHED, _KEY_CONFIG, True, id="left untouched"),
        pytest.param(_PROXY_ADMIN, _KEY_CONFIG, None, True, id="proxy admin"),
    ],
)
def test_only_a_proxy_admin_sets_a_key_config_model_list(
    caller: UserAPIKeyAuth,
    sent: object,
    stored: Mapping[object, object] | None,
    allowed: bool,
) -> None:
    request_body: Final = {} if sent is _UNTOUCHED else {"config": sent}
    config: Final = UpdateKeyRequest(key="test-key-1", **request_body).config

    assert key_config_model_list_denial(config, stored, caller) == (
        None if allowed else "Only proxy admins can set config.model_list on a key."
    )


def _wire_update_key_fn(monkeypatch: pytest.MonkeyPatch, existing_key: LiteLLM_VerificationToken) -> AsyncMock:
    mock_prisma_client: Final = AsyncMock()
    updated_key: Final = MagicMock()
    updated_key.token = existing_key.token
    updated_key.key_alias = "my-alias"

    mock_prisma_client.get_data = AsyncMock(return_value=existing_key)
    mock_prisma_client.update_data = AsyncMock(return_value=updated_key)
    mock_prisma_client.db.litellm_verificationtoken.find_unique = AsyncMock(return_value=existing_key)

    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", mock_prisma_client)
    monkeypatch.setattr("litellm.proxy.proxy_server.user_api_key_cache", AsyncMock())
    monkeypatch.setattr("litellm.proxy.proxy_server.proxy_logging_obj", MagicMock())
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", None)
    monkeypatch.setattr("litellm.proxy.proxy_server.premium_user", True)
    monkeypatch.setattr("litellm.store_audit_logs", False)
    monkeypatch.setattr("litellm.proxy.proxy_server.hash_token", lambda _token: existing_key.token)

    async def _noop(**_kwargs: object) -> None:
        pass

    monkeypatch.setattr(
        "litellm.proxy.management_endpoints.key_management_endpoints.delete_cache_key_object",
        _noop,
    )
    monkeypatch.setattr(
        "litellm.proxy.management_endpoints.key_management_endpoints._enforce_unique_key_alias",
        _noop,
    )
    monkeypatch.setattr(
        "litellm.proxy.management_endpoints.key_management_endpoints.KeyManagementEventHooks.async_key_updated_hook",
        _noop,
    )
    return mock_prisma_client


async def _send_key_config(
    monkeypatch: pytest.MonkeyPatch, route: str, config: Mapping[str, object]
) -> Mapping[str, object] | None:
    token: Final = "hashed-test-key-token"
    if route == "generate":
        monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", AsyncMock())
        await _common_key_generation_helper(
            data=GenerateKeyRequest(config=dict(config), models=["gpt-4o"]),
            user_api_key_dict=_NON_ADMIN_HOLDER,
            litellm_changed_by=None,
            team_table=None,
        )
    elif route == "update":
        row: Final = LiteLLM_VerificationToken(
            token=token,
            user_id="internal_user",
            created_by="internal_user",
            max_budget=10.0,
            models=[],
            metadata={},
            config=dict(_KEY_CONFIG),
        )
        prisma: Final = _wire_update_key_fn(monkeypatch, row)
        mock_request: Final = MagicMock()
        mock_request.query_params = {}
        await update_key_fn(
            request=mock_request,
            data=UpdateKeyRequest(key=token, key_alias="my-alias", config=dict(config)),
            user_api_key_dict=_NON_ADMIN_HOLDER,
            litellm_changed_by=None,
        )
        return prisma.update_data.call_args.kwargs["data"]
    else:
        await _execute_virtual_key_regeneration(
            prisma_client=AsyncMock(),
            key_in_db=LiteLLM_VerificationToken(token=token, user_id="internal_user", config={}),
            hashed_api_key=token,
            key="test-original-key",
            data=RegenerateKeyRequest(key="test-original-key", config=dict(config)),
            user_api_key_dict=_NON_ADMIN_HOLDER,
            litellm_changed_by=None,
            user_api_key_cache=MagicMock(),
            proxy_logging_obj=MagicMock(),
        )
    return None


@pytest.mark.asyncio
@pytest.mark.parametrize("route", ["generate", "update", "regenerate"])
async def test_key_routes_refuse_a_non_admins_new_config_model_list(
    monkeypatch: pytest.MonkeyPatch, route: str
) -> None:
    with pytest.raises((HTTPException, ProxyException)) as exc:
        await _send_key_config(monkeypatch, route, {**_OTHER_KEY_CONFIG, "x": 1})

    assert "403" in {str(getattr(exc.value, "status_code", "")), str(getattr(exc.value, "code", ""))}
    assert "Only proxy admins can set config.model_list on a key." in str(exc.value)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "config",
    [
        pytest.param({**_KEY_CONFIG, "x": 1}, id="unrelated entry beside the stored list"),
        pytest.param({"x": 1}, id="unrelated entry alone"),
        pytest.param({}, id="cleared"),
    ],
)
async def test_key_update_writes_a_non_admins_config_that_keeps_the_stored_model_list(
    monkeypatch: pytest.MonkeyPatch, config: Mapping[str, object]
) -> None:
    written: Final = await _send_key_config(monkeypatch, "update", config)

    assert written is not None
    assert written["key_alias"] == "my-alias"
    assert written["config"] == config


def test_bulk_update_key_request_drops_a_config_sent_on_an_item() -> None:
    request: Final = BulkUpdateKeyRequest.model_validate(
        {"keys": [{"key": "test-key-1", "tags": ["team-a"], "config": _KEY_CONFIG}]}
    )

    assert "config" not in request.keys[0].model_dump(exclude_unset=True)


class _NewUserConfigPrisma:
    """Records the rows /user/new inserts; no user exists yet and the license has room."""

    def __init__(self) -> None:
        self.inserted_tables: tuple[str, ...] = ()
        self.db: Final = SimpleNamespace(
            litellm_usertable=SimpleNamespace(find_first=AsyncMock(return_value=None), count=AsyncMock(return_value=0))
        )

    async def insert_data(
        self, data: Mapping[str, object], table_name: str, *, allow_existing_user: bool = False
    ) -> SimpleNamespace:
        del allow_existing_user
        self.inserted_tables = (*self.inserted_tables, table_name)
        return SimpleNamespace(
            models=[], token=data.get("token"), litellm_budget_table=None, created_at=None, updated_at=None
        )


@pytest.mark.asyncio
async def test_new_user_only_proxy_admin_sets_a_config_model_list_on_the_created_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    prisma: Final = _NewUserConfigPrisma()
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", prisma)
    org_admin: Final = UserAPIKeyAuth(user_id="org-admin", user_role=LitellmUserRoles.ORG_ADMIN)
    admin: Final = UserAPIKeyAuth(user_id="admin", user_role=LitellmUserRoles.PROXY_ADMIN)
    config: Final = {"model_list": [{"model_name": "gpt-4o"}]}

    def request(email: str, auto_create_key: bool) -> NewUserRequest:
        return NewUserRequest(
            user_email=email,
            user_role=LitellmUserRoles.INTERNAL_USER,
            config=config,
            auto_create_key=auto_create_key,
        )

    with pytest.raises(ProxyException) as refused:
        await new_user(data=request("a@example.com", auto_create_key=True), user_api_key_dict=org_admin)
    assert str(refused.value.code) == "403"
    assert "Only proxy admins can set config.model_list on a key." in str(refused.value.message)
    assert prisma.inserted_tables == ()

    await new_user(data=request("b@example.com", auto_create_key=False), user_api_key_dict=org_admin)
    assert prisma.inserted_tables == ("user",)

    await new_user(data=request("c@example.com", auto_create_key=True), user_api_key_dict=admin)
    assert prisma.inserted_tables == ("user", "user", "key")
