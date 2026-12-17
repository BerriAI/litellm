from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi import HTTPException

from litellm.proxy._types import LiteLLM_UserTable, LitellmUserRoles, ProxyException, UpdateUserRequest, UserAPIKeyAuth
from litellm.proxy.auth import login_utils
from litellm.proxy.auth.login_throttle import LoginAttempt
from litellm.proxy.auth.login_utils import _sign_in
from litellm.proxy.management_endpoints.internal_user_endpoints import _update_single_user_helper
from litellm.proxy.management_endpoints.ui_sso import (
    _get_sso_user_alias,
    generic_response_convertor,
)
from litellm.proxy.management_helpers.bulk_user_creation import _db_failure, _partition_rows
from litellm.proxy.management_helpers.user_alias import (
    allocate_unique_user_alias,
    check_duplicate_user_alias,
    next_available_user_alias,
    normalize_user_alias,
    sanitize_idp_user_alias,
    validate_user_alias,
)
from litellm.proxy.utils import hash_password
from litellm.types.proxy.management_endpoints.internal_user_endpoints import BulkNewUserItem


def _make_prisma_mock(user_rows: list[SimpleNamespace] | None = None) -> MagicMock:
    rows = user_rows or []
    user_table = MagicMock()
    user_table.find_first = AsyncMock(return_value=rows[0] if rows else None)
    user_table.find_many = AsyncMock(return_value=rows)
    user_table.find_unique = AsyncMock(return_value=rows[0] if rows else None)
    user_table.update = AsyncMock(return_value=rows[0] if rows else None)
    prisma_client = MagicMock()
    prisma_client.db = MagicMock()
    prisma_client.db.litellm_usertable = user_table
    return prisma_client


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (None, None),
        ("", None),
        ("   ", None),
        ("mubashir.osmani", "mubashir.osmani"),
        ("  mubashir1osmani  ", "mubashir1osmani"),
        ("Alice.99", "Alice.99"),
    ],
)
def test_validate_user_alias_accepts_valid_values(raw: str | None, expected: str | None) -> None:
    assert validate_user_alias(raw) == expected
    assert normalize_user_alias(raw) == expected


@pytest.mark.parametrize(
    "invalid",
    [
        "alice@example.com",
        "mubashir osmani",
        "mubashir-osmani",
        "mubashir_osmani",
        "alice!",
        "user/1",
    ],
)
def test_validate_user_alias_rejects_disallowed_characters(invalid: str) -> None:
    with pytest.raises(HTTPException) as exc_info:
        validate_user_alias(invalid)
    assert exc_info.value.status_code == 400


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("Mubashir Osmani", "mubashir.osmani"),
        ("  Jane_Doe!  ", "janedoe"),
        ("user@example.com", "userexample.com"),
        ("...Alice   Bob...", "alice.bob"),
        ("!!!", None),
        (None, None),
    ],
)
def test_sanitize_idp_user_alias(raw: str | None, expected: str | None) -> None:
    assert sanitize_idp_user_alias(raw) == expected


def test_next_available_user_alias_collision_suffixing() -> None:
    assert next_available_user_alias("user", []) == "user"
    assert next_available_user_alias("user", ["User"]) == "user1"
    assert next_available_user_alias("user", ["user", "user1", "USER2"]) == "user3"
    assert next_available_user_alias("user", ["user", "user2"]) == "user1"
    assert next_available_user_alias("alex", ["alexandra"]) == "alex"


@pytest.mark.asyncio
async def test_check_duplicate_user_alias_raises_409() -> None:
    existing = SimpleNamespace(user_id="u-1", user_alias="Jane.Doe")
    prisma_client = _make_prisma_mock([existing])
    with pytest.raises(HTTPException) as exc_info:
        await check_duplicate_user_alias("jane.doe", prisma_client)
    assert exc_info.value.status_code == 409


@pytest.mark.asyncio
async def test_allocate_unique_user_alias_suffixes_and_excludes_self() -> None:
    rows = [
        SimpleNamespace(user_id="u-1", user_alias="jane.doe"),
        SimpleNamespace(user_id="u-2", user_alias="jane.doe1"),
    ]
    prisma_client = _make_prisma_mock(rows)
    assert await allocate_unique_user_alias("Jane Doe", prisma_client) == "jane.doe2"
    assert await allocate_unique_user_alias("Jane Doe", prisma_client, exclude_user_id="u-1") == "jane.doe"


@pytest.mark.asyncio
async def test_sign_in_matches_user_alias_case_insensitively(monkeypatch: pytest.MonkeyPatch) -> None:
    pwd = "test-only-password"
    user_row = SimpleNamespace(
        user_id="u-alias-1",
        user_email="alice@example.com",
        user_alias="alice.smith",
        user_role=LitellmUserRoles.INTERNAL_USER.value,
        password=hash_password(pwd),
        password_reset_required=False,
        last_breach_check_at=None,
    )
    prisma_client = _make_prisma_mock([])
    prisma_client.db.litellm_usertable.find_first = AsyncMock(return_value=None)
    prisma_client.db.litellm_usertable.find_many = AsyncMock(return_value=[user_row])
    monkeypatch.setenv("DATABASE_URL", "postgresql://placeholder")
    monkeypatch.setattr(login_utils, "generate_key_helper_fn", AsyncMock(return_value={"token": "ui-session-tok"}))

    result = await _sign_in(
        username="ALICE.SMITH",
        password=pwd,
        master_key="master-placeholder",
        prisma_client=prisma_client,
        attempt=MagicMock(spec=LoginAttempt),
        general_settings={},
    )
    assert result.user_id == "u-alias-1"


@pytest.mark.asyncio
async def test_sign_in_rejects_ambiguous_duplicate_aliases() -> None:
    pwd = "test-only-password"
    hashed = hash_password(pwd)
    dup_rows = [
        SimpleNamespace(user_id="u-1", user_alias="dup.user", password=hashed, user_role="internal_user"),
        SimpleNamespace(user_id="u-2", user_alias="DUP.USER", password=hashed, user_role="internal_user"),
    ]
    prisma_client = _make_prisma_mock([])
    prisma_client.db.litellm_usertable.find_first = AsyncMock(return_value=None)
    prisma_client.db.litellm_usertable.find_many = AsyncMock(return_value=dup_rows)

    with pytest.raises(ProxyException) as exc_info:
        await _sign_in(
            username="dup.user",
            password=pwd,
            master_key="master-placeholder",
            prisma_client=prisma_client,
            attempt=MagicMock(spec=LoginAttempt),
            general_settings={},
        )
    assert str(exc_info.value.code) == "401"


@pytest.mark.asyncio
async def test_non_admin_cannot_update_own_user_alias(monkeypatch: pytest.MonkeyPatch) -> None:
    from litellm.proxy import proxy_server

    existing = LiteLLM_UserTable(user_id="u-self", user_alias="old.alias", metadata={})
    prisma_client = _make_prisma_mock([existing])
    monkeypatch.setattr(proxy_server, "prisma_client", prisma_client)
    user_api_key_dict = UserAPIKeyAuth(
        user_id="u-self",
        user_role=LitellmUserRoles.INTERNAL_USER,
    )
    data = UpdateUserRequest(user_id="u-self", user_alias="new.alias")

    with pytest.raises(HTTPException) as exc_info:
        await _update_single_user_helper(
            user_request=data,
            user_api_key_dict=user_api_key_dict,
        )
    assert exc_info.value.status_code == 403


def test_bulk_user_creation_rejects_invalid_and_duplicate_aliases() -> None:
    admin = UserAPIKeyAuth(user_id="admin", user_role=LitellmUserRoles.PROXY_ADMIN)
    items = [
        BulkNewUserItem(user_email="a@example.com", user_alias="mubashir.osmani"),
        BulkNewUserItem(user_email="b@example.com", user_alias="MUBASHIR.OSMANI"),
        BulkNewUserItem(user_email="c@example.com", user_alias="bad@alias"),
    ]
    pending, failures = _partition_rows(items, admin)
    assert len(pending) == 1
    assert len(failures) == 2
    assert "Duplicate user_alias" in failures[0].error
    assert "[A-Za-z0-9.]" in failures[1].error

    db_fail = _db_failure(
        pending[0],
        existing_ids=frozenset(),
        existing_emails=frozenset(),
        existing_aliases=frozenset({"mubashir.osmani"}),
        team_errors={},
    )
    assert db_fail is not None
    assert "User alias=" in db_fail.error


def test_sso_generic_alias_attribute_and_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    jwt_handler = MagicMock()
    jwt_handler.get_team_ids_from_jwt = MagicMock(return_value=[])
    jwt_handler.get_user_role = MagicMock(return_value=None)
    monkeypatch.setenv("GENERIC_USER_ALIAS_ATTRIBUTE", "sAMAccountName")
    converted = generic_response_convertor(
        response={
            "preferred_username": "guid-123",
            "email": "mubashir@example.com",
            "sub": "Mubashir Osmani",
            "sAMAccountName": "mubashir.osmani",
        },
        jwt_handler=jwt_handler,
    )
    assert _get_sso_user_alias(converted) == "mubashir.osmani"

    monkeypatch.delenv("GENERIC_USER_ALIAS_ATTRIBUTE", raising=False)
    fallback = generic_response_convertor(
        response={
            "preferred_username": "guid-456",
            "email": "jane@example.com",
            "sub": "Jane Doe",
        },
        jwt_handler=jwt_handler,
    )
    assert _get_sso_user_alias(fallback) == "jane.doe"
