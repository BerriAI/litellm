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


@pytest.mark.asyncio
async def test_alias_lookup_batch_allocation_and_clear_behavior() -> None:
    from litellm.proxy.management_endpoints.internal_user_endpoints import _write_user_update
    from litellm.proxy.management_helpers.user_alias import (
        allocate_and_update_user_alias,
        find_existing_aliases_in_batch,
        find_user_ids_by_alias,
        lock_user_aliases_in_tx,
        user_alias_lock_key,
    )

    stored_rows: list[dict[str, str | None]] = [
        {"user_id": "u-1", "user_alias": "Mubashir.Osmani"},
        {"user_id": "u-2", "user_alias": "legacy.dup"},
        {"user_id": "u-3", "user_alias": "legacy.dup"},
    ]

    async def _fake_query_raw(sql: str, *args: object) -> list[dict[str, object]]:
        if "pg_advisory_xact_lock" in sql:
            return [{"locked": 1}]
        if "= LOWER($1)" in sql:
            target = str(args[0]).casefold()
            limit = int(args[1]) if len(args) > 1 and isinstance(args[1], int) else len(stored_rows)
            return [r for r in stored_rows if r["user_alias"] and r["user_alias"].casefold() == target][:limit]
        if "= ANY($1::text[])" in sql:
            targets = {str(v).casefold() for v in args[0]} if isinstance(args[0], list) else set()
            return [r for r in stored_rows if r["user_alias"] and r["user_alias"].casefold() in targets]
        if "LIKE $1" in sql:
            prefix = str(args[0]).rstrip("%").casefold()
            return [r for r in stored_rows if r["user_alias"] and r["user_alias"].casefold().startswith(prefix)]
        return []

    prisma = MagicMock()
    prisma.db = MagicMock()
    prisma.db.query_raw = AsyncMock(side_effect=_fake_query_raw)
    prisma.db.litellm_usertable = MagicMock()
    captured_updates: list[dict[str, object]] = []

    async def _fake_update(*, where: dict[str, object], data: dict[str, object]) -> dict[str, object]:
        captured_updates.append({"where": where, "data": dict(data)})
        return {"user_id": where["user_id"], **data}

    prisma.db.litellm_usertable.update = AsyncMock(side_effect=_fake_update)
    prisma.jsonify_object = lambda obj: dict(obj)
    prisma.update_data = AsyncMock(return_value={"user_id": "u-2", "data": {"max_budget": 10.0}})

    assert await find_user_ids_by_alias(prisma, "mubashir.osmani", limit=2) == ("u-1",)
    assert await find_existing_aliases_in_batch(prisma, ["mubashir.osmani", "alice"]) == frozenset({"mubashir.osmani"})
    assert await allocate_unique_user_alias("Mubashir Osmani", prisma) == "mubashir.osmani1"

    assert user_alias_lock_key("mubashir.osmani") == "mubashir.osmani"
    assert user_alias_lock_key("Mubashir.Osmani12") == "mubashir.osmani"

    lock_keys: list[str] = []
    tx = MagicMock()

    async def _record_lock(_sql: str, key: str) -> list[dict[str, int]]:
        lock_keys.append(key)
        return [{"locked": 1}]

    tx.query_raw = AsyncMock(side_effect=_record_lock)
    await lock_user_aliases_in_tx(tx, ["zoe2", "alice1", "alice"])
    assert lock_keys == ["alice", "zoe"]

    # Explicit clear (e.g. SCIM PUT/PATCH clearing givenName) persists user_alias=None
    cleared_alias, _ = await allocate_and_update_user_alias(
        prisma,
        None,
        user_id="u-1",
        update_data={"user_email": "mubashir@example.com"},
        clear_when_empty=True,
    )
    assert cleared_alias is None
    assert captured_updates[-1]["data"] == {"user_email": "mubashir@example.com", "user_alias": None}

    # Unrelated edit on a user with a legacy duplicate alias succeeds when user_alias is unchanged
    original_legacy = SimpleNamespace(user_id="u-2", user_alias="legacy.dup", budget_limits=None)
    result = await _write_user_update(
        prisma,
        user_id="u-2",
        data={"user_alias": "legacy.dup", "max_budget": 10.0},
        original=original_legacy,  # type: ignore[arg-type]
    )
    assert result == {"user_id": "u-2", "data": {"user_id": "u-2", "user_alias": "legacy.dup", "max_budget": 10.0}}


def test_bulk_partition_rows_validates_default_internal_user_params_alias(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import litellm

    admin = UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN)
    monkeypatch.setattr(litellm, "default_internal_user_params", {"user_alias": "shared.alias"})
    items = [
        BulkNewUserItem(user_email="a@example.com"),
        BulkNewUserItem(user_email="b@example.com"),
    ]
    pending, failures = _partition_rows(items, admin)
    assert len(pending) == 1
    assert len(failures) == 1
    assert "Duplicate user_alias" in failures[0].error

    monkeypatch.setattr(litellm, "default_internal_user_params", {"user_alias": "bad alias!"})
    pending_bad, failures_bad = _partition_rows([BulkNewUserItem(user_email="c@example.com")], admin)
    assert len(pending_bad) == 0
    assert len(failures_bad) == 1
    assert "[A-Za-z0-9.]" in failures_bad[0].error


@pytest.mark.asyncio
async def test_email_and_alias_share_account_login_throttle(monkeypatch: pytest.MonkeyPatch) -> None:
    from litellm.caching.in_memory_cache import InMemoryCache
    from litellm.proxy._types import ProxyException
    from litellm.proxy.auth.login_throttle import LoginThrottle
    from litellm.proxy.auth.login_utils import authenticate_user
    from litellm.proxy.utils import hash_password

    user = SimpleNamespace(
        user_id="user-shared-throttle",
        user_email="shared@example.com",
        user_alias="shared.alias",
        user_role=LitellmUserRoles.INTERNAL_USER,
        password=hash_password("CorrectPass123!"),
        last_breach_check_at=None,
        password_reset_required=False,
    )
    prisma = MagicMock()
    prisma.db = MagicMock()

    async def find_first(where: dict[str, object]) -> object:
        email_filter = where.get("user_email")
        if isinstance(email_filter, dict) and str(email_filter.get("equals", "")).casefold() == "shared@example.com":
            return user
        return None

    async def find_many(where: dict[str, object], take: int = 2) -> list[object]:
        alias_filter = where.get("user_alias")
        if isinstance(alias_filter, dict) and str(alias_filter.get("equals", "")).casefold() == "shared.alias":
            return [user]
        return []

    prisma.db.litellm_usertable.find_first = AsyncMock(side_effect=find_first)
    prisma.db.litellm_usertable.find_many = AsyncMock(side_effect=find_many)

    throttle = LoginThrottle(
        client_ip="198.51.100.42",
        source_limit=100,
        user_limit=4,
        window_seconds=60,
        block_seconds=60,
        counters=InMemoryCache(),
        blocks=InMemoryCache(),
        redis_cache=None,
    )

    # Alternate failed password guesses between email and alias; they must share one account counter (user_limit=4 -> 5th triggers block, 6th gets 429).
    for index in range(5):
        identifier = "shared@example.com" if index % 2 == 0 else "shared.alias"
        with pytest.raises(ProxyException) as exc_info:
            await authenticate_user(
                username=identifier,
                password="WrongPassword!",
                master_key="sk-master",
                prisma_client=prisma,
                throttle=throttle,
                general_settings={},
            )
        assert str(exc_info.value.code) == "401"

    # Next attempt via either identifier must be blocked with 429 (without needing 5 failures per identifier).
    with pytest.raises(ProxyException) as blocked_exc:
        await authenticate_user(
            username="shared.alias",
            password="WrongPassword!",
            master_key="sk-master",
            prisma_client=prisma,
            throttle=throttle,
            general_settings={},
        )
    assert str(blocked_exc.value.code) == "429"
