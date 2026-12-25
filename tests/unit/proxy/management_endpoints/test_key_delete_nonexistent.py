"""Regression tests for `/key/delete` reporting non-existent keys/aliases as deleted (#61599)."""

import asyncio
from collections.abc import Sequence
from typing import Final

import pytest
from fastapi import HTTPException

from litellm.proxy._types import (
    KeyRequest,
    LiteLLM_VerificationToken,
    LitellmUserRoles,
    ProxyException,
)
from litellm.proxy.auth.user_api_key_auth import UserAPIKeyAuth
from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache
from litellm.proxy.management_endpoints.key_management_endpoints import (
    delete_key_aliases,
    delete_key_fn,
    delete_verification_tokens,
)
from litellm.proxy.utils import PrismaClient, hash_token
from tests.unit.proxy.rust_auth_stores import RustAuthStores, install_rust_auth_stores


@pytest.fixture(autouse=True)
def rust_auth_stores(monkeypatch: pytest.MonkeyPatch) -> RustAuthStores:
    return install_rust_auth_stores(monkeypatch)


class _FakeVerificationTokenTable:
    def __init__(self, keys: list[LiteLLM_VerificationToken]) -> None:
        self._keys: Final = keys

    async def find_many(self, **_: object) -> list[LiteLLM_VerificationToken]:
        return list(self._keys)


class _FakeDeletedVerificationTokenTable:
    def __init__(self) -> None:
        self.calls: Final[list[object]] = []

    async def create_many(self, data: object = None, **_: object) -> None:
        self.calls.append(data)


class _FakeJwtKeyMappingTable:
    async def find_many(self, **_: object) -> list[object]:
        return []


class _FakePrismaDb:
    def __init__(self, keys: list[LiteLLM_VerificationToken]) -> None:
        self.litellm_verificationtoken: Final = _FakeVerificationTokenTable(keys)
        self.litellm_deletedverificationtoken: Final = _FakeDeletedVerificationTokenTable()
        self.litellm_jwtkeymapping: Final = _FakeJwtKeyMappingTable()

    async def execute_raw(self, *_: object, **__: object) -> int:
        return 0


class _FakePrismaClient(PrismaClient):
    """Minimal typed PrismaClient double for `/key/delete` unit tests."""

    def __init__(
        self,
        keys: list[LiteLLM_VerificationToken],
        delete_result: object,
    ) -> None:
        fake_db: Final = _FakePrismaDb(keys)
        self._fake_db: Final = fake_db
        self._delete_result: Final = delete_result
        self.delete_data_calls: Final[list[Sequence[str | None] | None]] = []

    @property
    def db(self) -> object:  # pyright: ignore[reportIncompatibleVariableOverride]
        return self._fake_db

    @property
    def writer_db(self) -> object:  # pyright: ignore[reportIncompatibleMethodOverride]
        return self._fake_db

    @property
    def deleted_table_calls(self) -> list[object]:
        return self._fake_db.litellm_deletedverificationtoken.calls

    async def delete_data(  # pyright: ignore[reportIncompatibleVariableOverride]
        self,
        tokens: Sequence[str | None] | None = None,
        **_: object,
    ) -> object:
        self.delete_data_calls.append(tokens)
        return self._delete_result


def _make_token(
    token: str,
    *,
    user_id: str = "user-123",
    key_alias: str | None = None,
) -> LiteLLM_VerificationToken:
    return LiteLLM_VerificationToken(
        token=token,
        user_id=user_id,
        team_id=None,
        key_alias=key_alias,
        spend=0.0,
        max_budget=None,
        models=[],
        aliases={},
        config={},
        permissions={},
        metadata={},
        model_max_budget={},
        model_spend={},
        soft_budget_cooldown=False,
        allowed_routes=[],
    )


def _admin_user() -> UserAPIKeyAuth:
    return UserAPIKeyAuth(
        user_id="admin-user",
        api_key="sk-admin",
        user_role=LitellmUserRoles.PROXY_ADMIN,
    )


def _regular_user(user_id: str = "user-123") -> UserAPIKeyAuth:
    return UserAPIKeyAuth(
        user_id=user_id,
        api_key="sk-regular",
        user_role=LitellmUserRoles.INTERNAL_USER,
    )


def _error_status_code(exc: HTTPException | ProxyException) -> int:
    if isinstance(exc, HTTPException):
        return exc.status_code
    return int(exc.code)


def _patch_proxy_globals(
    monkeypatch: pytest.MonkeyPatch,
    prisma: _FakePrismaClient,
) -> list[list[LiteLLM_VerificationToken]]:
    hook_calls: Final[list[list[LiteLLM_VerificationToken]]] = []

    async def _record_hook(
        *,
        keys_being_deleted: list[LiteLLM_VerificationToken],
        **_: object,
    ) -> None:
        hook_calls.append(keys_being_deleted)

    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", prisma)
    monkeypatch.setattr("litellm.proxy.proxy_server.user_api_key_cache", UserApiKeyCache())
    monkeypatch.setattr(
        "litellm.proxy.management_endpoints.key_management_endpoints.KeyManagementEventHooks.async_key_deleted_hook",
        _record_hook,
    )
    return hook_calls


@pytest.mark.asyncio
async def test_delete_verification_tokens_admin_dict_response_reports_only_missing_tokens(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """PrismaClient.delete_data() returns {'deleted_keys': <int>}; only missing tokens belong in failed_tokens."""
    existing_raw: Final = "sk-existing-key"
    missing_raw: Final = "sk-missing-key"
    existing_hash: Final = hash_token(existing_raw)
    missing_hash: Final = hash_token(missing_raw)

    prisma: Final = _FakePrismaClient(
        keys=[_make_token(existing_hash)],
        delete_result={"deleted_keys": 1},
    )
    _ = _patch_proxy_globals(monkeypatch, prisma)

    result, deleted_rows = await delete_verification_tokens(
        tokens=[existing_raw, missing_raw],
        user_api_key_cache=UserApiKeyCache(),
        user_api_key_dict=_admin_user(),
    )

    assert result is not None
    assert result["deleted_keys"] == [existing_hash]
    assert result["failed_tokens"] == [missing_hash]
    assert [row.token for row in deleted_rows] == [existing_hash]


@pytest.mark.asyncio
async def test_delete_verification_tokens_admin_dict_response_all_deleted_has_empty_failed_tokens(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When an admin deletes multiple existing keys, {'deleted_keys': 2} must yield failed_tokens == []."""
    key1_hash: Final = hash_token("sk-key-one")
    key2_hash: Final = hash_token("sk-key-two")

    prisma: Final = _FakePrismaClient(
        keys=[_make_token(key1_hash), _make_token(key2_hash)],
        delete_result={"deleted_keys": 2},
    )
    _ = _patch_proxy_globals(monkeypatch, prisma)

    result, _ = await delete_verification_tokens(
        tokens=["sk-key-one", "sk-key-two"],
        user_api_key_cache=UserApiKeyCache(),
        user_api_key_dict=_admin_user(),
    )

    assert result is not None
    assert result["deleted_keys"] == [key1_hash, key2_hash]
    assert result["failed_tokens"] == []


@pytest.mark.asyncio
async def test_delete_key_fn_keys_mixed_valid_and_missing_returns_only_deleted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """POST /key/delete with mixed valid and non-existent keys must omit the missing key from deleted_keys."""
    valid_raw: Final = "sk-team-c"
    missing_raw: Final = "sk-team-dd"
    valid_hash: Final = hash_token(valid_raw)

    prisma: Final = _FakePrismaClient(
        keys=[_make_token(valid_hash, key_alias="team-c")],
        delete_result={"deleted_keys": 1},
    )
    hook_calls: Final = _patch_proxy_globals(monkeypatch, prisma)

    result: Final = await delete_key_fn(
        data=KeyRequest(keys=[valid_raw, missing_raw]),
        user_api_key_dict=_admin_user(),
    )

    assert result == {"deleted_keys": [valid_raw]}
    await asyncio.sleep(0)
    assert len(hook_calls) == 1
    assert [row.token for row in hook_calls[0]] == [valid_hash]


@pytest.mark.asyncio
async def test_delete_key_fn_key_aliases_mixed_valid_and_missing_returns_only_deleted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """POST /key/delete with key_aliases=['team-c', 'team-dd'] must return only ['team-c']."""
    team_c_hash: Final = hash_token("sk-team-c")
    team_c_row: Final = _make_token(team_c_hash, key_alias="team-c")

    prisma: Final = _FakePrismaClient(
        keys=[team_c_row],
        delete_result={"deleted_keys": 1},
    )
    hook_calls: Final = _patch_proxy_globals(monkeypatch, prisma)

    result: Final = await delete_key_fn(
        data=KeyRequest(key_aliases=["team-c", "team-dd"]),
        user_api_key_dict=_admin_user(),
    )

    assert result == {"deleted_keys": ["team-c"]}
    await asyncio.sleep(0)
    assert len(hook_calls) == 1
    assert [row.key_alias for row in hook_calls[0]] == ["team-c"]


@pytest.mark.asyncio
async def test_delete_key_aliases_records_missing_aliases_in_failed_tokens(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """delete_key_aliases must surface aliases not found in DB in response['failed_tokens']."""
    team_c_hash: Final = hash_token("sk-team-c")
    team_c_row: Final = _make_token(team_c_hash, key_alias="team-c")

    prisma: Final = _FakePrismaClient(
        keys=[team_c_row],
        delete_result={"deleted_keys": 1},
    )
    _ = _patch_proxy_globals(monkeypatch, prisma)

    response, deleted_rows = await delete_key_aliases(
        key_aliases=["team-c", "team-dd"],
        user_api_key_cache=UserApiKeyCache(),
        prisma_client=prisma,
        user_api_key_dict=_admin_user(),
    )

    assert response is not None
    assert response["deleted_keys"] == [team_c_hash]
    assert response["failed_tokens"] == ["team-dd"]
    assert [row.key_alias for row in deleted_rows] == ["team-c"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "request_data",
    [
        KeyRequest(keys=["sk-does-not-exist"]),
        KeyRequest(key_aliases=["non-existent-alias"]),
    ],
    ids=["keys", "key_aliases"],
)
async def test_delete_key_fn_all_missing_raises_404(
    monkeypatch: pytest.MonkeyPatch,
    request_data: KeyRequest,
) -> None:
    """When none of the requested keys or aliases exist, /key/delete raises 404."""
    prisma: Final = _FakePrismaClient(keys=[], delete_result={"deleted_keys": 0})
    _ = _patch_proxy_globals(monkeypatch, prisma)

    with pytest.raises((HTTPException, ProxyException)) as exc_info:
        _ = await delete_key_fn(
            data=request_data,
            user_api_key_dict=_admin_user(),
        )

    assert _error_status_code(exc_info.value) == 404


@pytest.mark.asyncio
async def test_delete_key_fn_duplicate_entries_deduplicated_in_response(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Duplicate valid/invalid entries in one request should list each deleted entry once."""
    valid_raw: Final = "sk-dup-key"
    valid_hash: Final = hash_token(valid_raw)
    row: Final = _make_token(valid_hash, key_alias="dup-alias")

    prisma: Final = _FakePrismaClient(keys=[row], delete_result={"deleted_keys": 1})
    _ = _patch_proxy_globals(monkeypatch, prisma)

    keys_result: Final = await delete_key_fn(
        data=KeyRequest(keys=[valid_raw, valid_raw, "sk-missing"]),
        user_api_key_dict=_admin_user(),
    )
    assert keys_result == {"deleted_keys": [valid_raw]}

    aliases_result: Final = await delete_key_fn(
        data=KeyRequest(key_aliases=["dup-alias", "dup-alias", "missing-alias"]),
        user_api_key_dict=_admin_user(),
    )
    assert aliases_result == {"deleted_keys": ["dup-alias"]}


@pytest.mark.asyncio
async def test_delete_key_fn_non_admin_mixed_valid_and_missing_returns_only_deleted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Non-admin deleting own key alongside a missing key gets back only the deleted key."""
    own_raw: Final = "sk-own-key"
    own_hash: Final = hash_token(own_raw)

    prisma: Final = _FakePrismaClient(
        keys=[_make_token(own_hash, user_id="user-123")],
        delete_result={"deleted_keys": 1},
    )
    _ = _patch_proxy_globals(monkeypatch, prisma)

    async def _allow_all(**_: object) -> bool:
        return True

    monkeypatch.setattr(
        "litellm.proxy.management_endpoints.key_management_endpoints.can_modify_verification_token",
        _allow_all,
    )

    result: Final = await delete_key_fn(
        data=KeyRequest(keys=[own_raw, "sk-missing"]),
        user_api_key_dict=_regular_user("user-123"),
    )

    assert result == {"deleted_keys": [own_raw]}


@pytest.mark.asyncio
async def test_delete_key_fn_non_admin_mixed_own_and_other_raises_403_without_mutating_db(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Non-admin passing an owned key and another user's key must fail 403 before persisting or deleting."""
    own_raw: Final = "sk-own-key"
    other_raw: Final = "sk-other-key"
    own_row: Final = _make_token(hash_token(own_raw), user_id="user-123")
    other_row: Final = _make_token(hash_token(other_raw), user_id="user-999")

    prisma: Final = _FakePrismaClient(
        keys=[own_row, other_row],
        delete_result={"deleted_keys": 0},
    )
    _ = _patch_proxy_globals(monkeypatch, prisma)

    async def _can_modify(*, key_info: LiteLLM_VerificationToken, **_: object) -> bool:
        return key_info.user_id == "user-123"

    monkeypatch.setattr(
        "litellm.proxy.management_endpoints.key_management_endpoints.can_modify_verification_token",
        _can_modify,
    )

    with pytest.raises((HTTPException, ProxyException)) as exc_info:
        _ = await delete_key_fn(
            data=KeyRequest(keys=[own_raw, other_raw]),
            user_api_key_dict=_regular_user("user-123"),
        )

    assert _error_status_code(exc_info.value) == 403
    assert prisma.deleted_table_calls == []
    assert prisma.delete_data_calls == []


@pytest.mark.asyncio
async def test_delete_key_fn_zero_rows_deleted_raises_404_and_skips_hook(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """If DB delete_many deletes 0 rows (e.g. concurrent delete), /key/delete must not report them as deleted."""
    valid_raw: Final = "sk-raced-key"
    valid_hash: Final = hash_token(valid_raw)

    prisma: Final = _FakePrismaClient(
        keys=[_make_token(valid_hash)],
        delete_result={"deleted_keys": 0},
    )
    hook_calls: Final = _patch_proxy_globals(monkeypatch, prisma)

    with pytest.raises((HTTPException, ProxyException)) as exc_info:
        _ = await delete_key_fn(
            data=KeyRequest(keys=[valid_raw]),
            user_api_key_dict=_admin_user(),
        )

    assert _error_status_code(exc_info.value) == 404
    await asyncio.sleep(0)
    assert hook_calls == []
