"""Pin ``PrismaClient`` write-side data operations.

Symbols pinned here:
  - ``PrismaClient.insert_data``
  - ``PrismaClient.update_data``
  - ``PrismaClient.delete_data``
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
from collections.abc import Mapping
from contextlib import AbstractAsyncContextManager
from types import SimpleNamespace
from typing import Final
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest
from fastapi import HTTPException
from prisma.errors import UniqueViolationError

from litellm._service_logger import ServiceTypes
from litellm.models.user import LiteLLM_UserTable
from litellm.proxy.db.log_db_metrics import record_db_io
from litellm.proxy.utils import PrismaClient
from litellm.repositories.user_repository import free_sso_user_creation


class _SSOAdmissionUsers:
    def __init__(self, count: int) -> None:
        self.rows: Mapping[str, LiteLLM_UserTable] = {
            f"user-{index}": LiteLLM_UserTable(user_id=f"user-{index}")
            for index in range(count)
        }

    async def find_unique(
        self, where: Mapping[str, object]
    ) -> LiteLLM_UserTable | None:
        return self.rows.get(str(where["user_id"]))

    async def count(self, where: Mapping[str, object] | None = None) -> int:
        if where is None:
            return len(self.rows)
        return sum((row.metadata or {}).get("scim_active") is False for row in self.rows.values())

    async def upsert(
        self, where: Mapping[str, object], data: Mapping[str, object]
    ) -> LiteLLM_UserTable:
        existing: Final = await self.find_unique(where)
        if existing is not None:
            return existing
        created: Final = LiteLLM_UserTable.model_validate(data["create"])
        self.rows = {**self.rows, created.user_id: created}
        return created


class _SSOAdmissionTransaction(AbstractAsyncContextManager["_SSOAdmissionTransaction"]):
    def __init__(self, users: _SSOAdmissionUsers) -> None:
        self.litellm_usertable: Final = users

    async def __aenter__(self) -> _SSOAdmissionTransaction:
        return self

    async def __aexit__(self, *exc_info: object) -> None:
        return None

    async def execute_raw(self, query: str) -> int:
        return 0

    async def query_raw(self, query: str) -> object:
        return ({"locked": 1},)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("existing_count", "scope_id", "user_id", "enabled", "child_task", "refused"),
    [
        (4, "new-user", "new-user", True, False, False),
        (5, "new-user", "new-user", True, False, True),
        (6, "user-0", "user-0", True, False, False),
        (5, "sso-user", "new-user", True, False, False),
        (5, "new-user", "new-user", True, True, False),
        (5, None, "new-user", True, False, True),
        (5, None, "new-user", False, False, False),
    ],
)
async def test_user_insert_enforces_free_sso_admission_only_for_its_owner(
    prisma_client: PrismaClient,
    monkeypatch: pytest.MonkeyPatch,
    existing_count: int,
    scope_id: str | None,
    user_id: str,
    enabled: bool,
    child_task: bool,
    refused: bool,
) -> None:
    users: Final = _SSOAdmissionUsers(existing_count)
    prisma_client.db.litellm_usertable = users
    prisma_client.db.tx.return_value = _SSOAdmissionTransaction(users)
    monkeypatch.setattr("asyncio.sleep", AsyncMock(return_value=None))
    original: Final = users.rows.get(user_id)

    async def attempt() -> None:
        if refused:
            with pytest.raises(HTTPException) as error:
                await prisma_client.insert_data(data={"user_id": user_id}, table_name="user")
            assert error.value.status_code == 403
            assert user_id not in users.rows
        elif child_task:
            result: Final = await asyncio.create_task(
                prisma_client.insert_data(data={"user_id": user_id}, table_name="user")
            )
            assert result is users.rows[user_id]
        else:
            inserted: Final = await prisma_client.insert_data(data={"user_id": user_id}, table_name="user")
            assert inserted is users.rows[user_id]

    with free_sso_user_creation(scope_id, enabled=enabled):
        for _ in range(2):
            await attempt()

    assert len(users.rows) == existing_count + int(not refused and original is None)
    if original is not None:
        assert users.rows[user_id] is original


@pytest.mark.asyncio
async def test_insert_data_hashes_token_and_upserts(prisma_client: PrismaClient) -> None:
    token = "sk-secret-1"
    response = SimpleNamespace(token=hashlib.sha256(token.encode()).hexdigest(),
                               key_alias="alias", user_id="u1")
    prisma_client.db.litellm_verificationtoken.upsert = AsyncMock(return_value=response)
    data = {
        "token": token,
        "user_id": "u1",
        "team_id": "t1",
        "metadata": {"a": 1},
    }
    result = await prisma_client.insert_data(data=data, table_name="key")
    upsert_kwargs = prisma_client.db.litellm_verificationtoken.upsert.await_args.kwargs
    actual = {
        "returned": result,
        "where": upsert_kwargs["where"],
        "include": upsert_kwargs["include"],
        "create_token": upsert_kwargs["data"]["create"]["token"],
        "create_metadata_serialized": isinstance(
            upsert_kwargs["data"]["create"]["metadata"], str
        ),
        "update_empty": upsert_kwargs["data"]["update"],
    }
    expected_hash = hashlib.sha256(token.encode()).hexdigest()
    assert actual == {
        "returned": response,
        "where": {"token": expected_hash},
        "include": {"litellm_budget_table": True},
        "create_token": expected_hash,
        "create_metadata_serialized": True,
        "update_empty": {},
    }


@pytest.mark.asyncio
async def test_insert_data_strips_null_budget_limits(prisma_client: PrismaClient) -> None:
    prisma_client.db.litellm_verificationtoken.upsert = AsyncMock(return_value=None)
    await prisma_client.insert_data(
        data={"token": "sk-1", "budget_limits": None}, table_name="key"
    )
    create_payload = prisma_client.db.litellm_verificationtoken.upsert.await_args.kwargs[
        "data"
    ]["create"]
    assert "budget_limits" not in create_payload


@pytest.mark.asyncio
async def test_insert_data_team_serializes_members(prisma_client: PrismaClient) -> None:
    prisma_client.db.litellm_teamtable.upsert = AsyncMock(
        return_value=SimpleNamespace(team_id="t1", team_alias="x", spend=0)
    )
    data = {
        "team_id": "t1",
        "team_alias": "x",
        "members_with_roles": [{"role": "admin", "user_id": "u1"}],
    }
    result = await prisma_client.insert_data(data=data, table_name="team")
    create_payload = prisma_client.db.litellm_teamtable.upsert.await_args.kwargs["data"][
        "create"
    ]
    assert result.team_id == "t1"
    assert create_payload["members_with_roles"] == json.dumps(data["members_with_roles"])
    assert create_payload["team_id"] == "t1"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("metadata", "message"),
    [
        ({"target": ["user_id"]}, "User with id requested-user already exists"),
        ({"target": ["sso_user_id"]}, "User with this sso_user_id already exists"),
        (None, "User conflicts with an existing unique value"),
        ({"target": ["unknown_field"]}, "User conflicts with an existing unique value"),
    ],
)
async def test_user_conflict_names_constraint_and_does_not_retry(
    prisma_client: PrismaClient,
    metadata: Mapping[str, object] | None,
    message: str,
) -> None:
    create: Final = AsyncMock(side_effect=UniqueViolationError({"user_facing_error": {"meta": metadata}}))
    prisma_client.db.litellm_usertable.create = create
    with pytest.raises(HTTPException) as error:
        await prisma_client.insert_data(
            data={"user_id": "requested-user", "sso_user_id": "sso-subject"},
            table_name="user", allow_existing_user=False,
        )
    assert error.value.status_code == 409
    assert error.value.detail == {"error": message}
    assert create.await_count == 1


@pytest.mark.asyncio
async def test_user_upsert_recovers_from_concurrent_creation(
    prisma_client: PrismaClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    row: Final = LiteLLM_UserTable(user_id="requested-user")
    conflict: Final = UniqueViolationError({"user_facing_error": {"meta": {"target": ["user_id"]}}})
    prisma_client.db.litellm_usertable.upsert = AsyncMock(side_effect=[conflict, row])
    monkeypatch.setattr("asyncio.sleep", AsyncMock())

    result: Final = await prisma_client.insert_data(data={"user_id": row.user_id}, table_name="user")

    assert result is row


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "failure", (httpx.ConnectError("connection unavailable"), HTTPException(408), HTTPException(429))
)
async def test_user_insert_still_retries_transient_failure(
    prisma_client: PrismaClient, monkeypatch: pytest.MonkeyPatch, failure: Exception
) -> None:
    row: Final = LiteLLM_UserTable(user_id="requested-user")
    create: Final = AsyncMock(side_effect=[failure, row])
    prisma_client.db.litellm_usertable.create = create
    monkeypatch.setattr("asyncio.sleep", AsyncMock())
    result: Final = await prisma_client.insert_data(
        data={"user_id": row.user_id}, table_name="user", allow_existing_user=False
    )
    assert result is row
    assert create.await_count == 2


@pytest.mark.asyncio
async def test_insert_data_user_organization_fk_raises_400(
    prisma_client: PrismaClient,
) -> None:
    err = RuntimeError(
        "Foreign key constraint failed on the field: `LiteLLM_UserTable_organization_id_fkey (index)`"
    )
    prisma_client.db.litellm_usertable.upsert = AsyncMock(side_effect=err)
    with pytest.raises(HTTPException) as excinfo:
        await prisma_client.insert_data(
            data={"user_id": "u1", "organization_id": "org-bad"}, table_name="user"
        )
    raised = excinfo.value
    assert "Foreign Key Constraint failed" in raised.detail["error"]
    assert raised.status_code == 400


@pytest.mark.asyncio
async def test_positional_user_insert_does_not_add_a_table_label(prisma_client: PrismaClient) -> None:
    async def create(*, data: Mapping[str, object]) -> LiteLLM_UserTable:
        record_db_io()
        return LiteLLM_UserTable.model_validate(data)

    prisma_client.db.litellm_usertable.create = create
    with patch("litellm.proxy.proxy_server.proxy_logging_obj.service_logging_obj.async_service_success_hook") as hook:
        row: Final = await prisma_client.insert_data({"user_id": "new-user"}, "user", allow_existing_user=False)
        await asyncio.sleep(0)

    assert row.user_id == "new-user"
    assert [event.kwargs["event_metadata"] for event in hook.await_args_list] == [None]


@pytest.mark.asyncio
async def test_insert_data_accepts_the_original_self_keyword(prisma_client: PrismaClient) -> None:
    upsert: Final = AsyncMock(return_value=SimpleNamespace(user_id="u1"))
    prisma_client.db.litellm_usertable.upsert = upsert

    await PrismaClient.insert_data(self=prisma_client, data={"user_id": "u1"}, table_name="user")

    upsert.assert_awaited_once()


@pytest.mark.asyncio
async def test_a_user_insert_refused_with_a_400_stops_after_two_attempts(
    prisma_client: PrismaClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    upsert: Final = AsyncMock(
        side_effect=RuntimeError(
            "Foreign key constraint failed on the field: `LiteLLM_UserTable_organization_id_fkey (index)`"
        )
    )
    monkeypatch.setattr(prisma_client.db.litellm_usertable, "upsert", upsert)
    monkeypatch.setattr("asyncio.sleep", AsyncMock())

    with pytest.raises(HTTPException) as refused:
        await prisma_client.insert_data(data={"user_id": "u1", "organization_id": "org-missing"}, table_name="user")

    assert refused.value.status_code == 400
    assert type(refused.value) is HTTPException
    assert upsert.await_count == 2
    assert prisma_client.proxy_logging_obj.failure_handler.call_count == 2


@pytest.mark.asyncio
async def test_concurrent_user_inserts_each_retry_a_refusal_once(
    prisma_client: PrismaClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    attempts: Final = {"first": 0, "second": 0}
    sleep: Final = asyncio.sleep

    async def create(*, data: Mapping[str, str]) -> LiteLLM_UserTable:
        user: Final = data["user_id"]
        attempts[user] += 1
        if attempts[user] == 1:
            raise RuntimeError(
                "Foreign key constraint failed on the field: `LiteLLM_UserTable_organization_id_fkey (index)`"
            )
        return LiteLLM_UserTable(user_id=user)

    monkeypatch.setattr(prisma_client.db.litellm_usertable, "create", create)
    monkeypatch.setattr("asyncio.sleep", lambda delay: sleep(0))
    rows: Final = await asyncio.gather(
        *(
            prisma_client.insert_data({"user_id": user, "organization_id": "org"}, "user", allow_existing_user=False)
            for user in attempts
        )
    )

    assert [row.user_id for row in rows] == ["first", "second"]
    assert attempts == {"first": 2, "second": 2}


@pytest.mark.asyncio
async def test_a_user_insert_refused_with_a_403_stops_after_two_attempts(
    prisma_client: PrismaClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    users: Final = _SSOAdmissionUsers(5)
    monkeypatch.setattr(prisma_client.db, "litellm_usertable", users)
    monkeypatch.setattr(prisma_client.db.tx, "return_value", _SSOAdmissionTransaction(users))
    monkeypatch.setattr("asyncio.sleep", AsyncMock())

    with free_sso_user_creation("new-user", enabled=True), pytest.raises(HTTPException) as refused:
        await prisma_client.insert_data(data={"user_id": "new-user"}, table_name="user")

    assert refused.value.status_code == 403
    assert type(refused.value) is HTTPException
    assert prisma_client.db.tx.call_count == 2
    assert prisma_client.proxy_logging_obj.failure_handler.call_count == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("transient_first", [False, True])
async def test_insert_succeeds_when_the_organization_appears_after_a_refusal(
    prisma_client: PrismaClient, monkeypatch: pytest.MonkeyPatch, transient_first: bool
) -> None:
    missing: Final = RuntimeError(
        "Foreign key constraint failed on the field: `LiteLLM_UserTable_organization_id_fkey (index)`"
    )
    row: Final = LiteLLM_UserTable(user_id="u1")
    failures: Final = [httpx.ConnectError("unavailable"), missing] if transient_first else [missing]
    upsert: Final = AsyncMock(side_effect=[*failures, row])
    monkeypatch.setattr(prisma_client.db.litellm_usertable, "upsert", upsert)
    monkeypatch.setattr("asyncio.sleep", AsyncMock())

    result: Final = await prisma_client.insert_data(data={"user_id": "u1", "organization_id": "org"}, table_name="user")

    assert result is row
    assert upsert.await_count == len(failures) + 1


@pytest.mark.asyncio
async def test_insert_data_debug_log_hashes_token(
    prisma_client: PrismaClient, caplog: pytest.LogCaptureFixture
) -> None:
    """Regression for LIT-4356: the raw virtual key must never reach a logger,
    even for short/nonstandard key formats that bypass the regex-based
    SecretRedactionFilter."""
    token = "sk-short-secret"
    expected_hash = hashlib.sha256(token.encode()).hexdigest()
    prisma_client.db.litellm_verificationtoken.upsert = AsyncMock(return_value=SimpleNamespace(token=expected_hash))
    with caplog.at_level(logging.DEBUG, logger="LiteLLM Proxy"):
        await prisma_client.insert_data(data={"token": token, "key_alias": "redaction-repro"}, table_name="key")
    log_text = "\n".join(record.getMessage() for record in caplog.records)
    assert token not in log_text
    assert expected_hash in log_text


@pytest.mark.asyncio
async def test_insert_data_debug_log_tolerates_none_token(
    prisma_client: PrismaClient, caplog: pytest.LogCaptureFixture
) -> None:
    """A None token must not crash the redacting debug log added for LIT-4356."""
    prisma_client.db.litellm_usertable.upsert = AsyncMock(return_value=SimpleNamespace(user_id="u1"))
    with caplog.at_level(logging.DEBUG, logger="LiteLLM Proxy"):
        result = await prisma_client.insert_data(data={"user_id": "u1", "token": None}, table_name="user")
    assert result.user_id == "u1"
    assert any("insert_data" in record.getMessage() for record in caplog.records)


@pytest.mark.asyncio
async def test_insert_data_logs_and_raises_generic_error(
    prisma_client: PrismaClient,
) -> None:
    prisma_client.db.litellm_verificationtoken.upsert = AsyncMock(
        side_effect=RuntimeError("write boom")
    )
    with pytest.raises(RuntimeError, match="write boom"):
        await prisma_client.insert_data(data={"token": "sk-1"}, table_name="key")


@pytest.mark.asyncio
async def test_update_data_token_hashes_and_updates(
    prisma_client: PrismaClient,
) -> None:
    token = "sk-update-1"
    response = SimpleNamespace(
        token=hashlib.sha256(token.encode()).hexdigest(),
        model_dump=lambda: {
            "token": hashlib.sha256(token.encode()).hexdigest(),
            "spend": 1.0,
            "user_id": "u1",
            "object_permission": {"mcp_servers": ["srv-1"]},
        },
    )
    prisma_client.db.litellm_verificationtoken.update = AsyncMock(return_value=response)
    result = await prisma_client.update_data(
        token=token,
        data={"spend": 1.0},
    )
    update_kwargs = prisma_client.db.litellm_verificationtoken.update.await_args.kwargs
    hashed = hashlib.sha256(token.encode()).hexdigest()
    actual = {
        "result": result,
        "where": update_kwargs["where"],
        "include": update_kwargs["include"],
        "data_token": update_kwargs["data"]["token"],
        "data_spend": update_kwargs["data"]["spend"],
    }
    assert actual == {
        "result": {
            "token": hashed,
            "data": {
                "token": hashed,
                "spend": 1.0,
                "user_id": "u1",
                "object_permission": {"mcp_servers": ["srv-1"]},
            },
        },
        "where": {"token": hashed},
        "include": {"object_permission": True},
        "data_token": hashed,
        "data_spend": 1.0,
    }


@pytest.mark.asyncio
async def test_update_data_user_upsert_returns_user_envelope(
    prisma_client: PrismaClient,
) -> None:
    row = SimpleNamespace(user_id="u2", spend=2.0)
    prisma_client.db.litellm_usertable.upsert = AsyncMock(return_value=row)
    result = await prisma_client.update_data(
        data={"user_id": "u2", "spend": 2.0},
        table_name="user",
    )
    assert result == {"user_id": "u2", "data": row}


@pytest.mark.asyncio
async def test_update_data_team_serializes_members_when_list(
    prisma_client: PrismaClient,
) -> None:
    row = SimpleNamespace(team_id="t9", team_alias="x")
    prisma_client.db.litellm_teamtable.upsert = AsyncMock(return_value=row)
    members = [{"role": "admin", "user_id": "u1"}]
    result = await prisma_client.update_data(
        data={"team_id": "t9", "members_with_roles": members},
        update_key_values={"members_with_roles": members},
        table_name="team",
    )
    upsert_kwargs = prisma_client.db.litellm_teamtable.upsert.await_args.kwargs
    actual = {
        "result_team_id": result["team_id"],
        "result_data": result["data"],
        "create_members": upsert_kwargs["data"]["create"]["members_with_roles"],
        "update_members": upsert_kwargs["data"]["update"]["members_with_roles"],
    }
    assert actual == {
        "result_team_id": "t9",
        "result_data": row,
        "create_members": json.dumps(members),
        "update_members": json.dumps(members),
    }


@pytest.mark.asyncio
async def test_update_data_logs_and_raises_on_error(
    prisma_client: PrismaClient,
) -> None:
    prisma_client.db.litellm_verificationtoken.update = AsyncMock(
        side_effect=RuntimeError("update fail")
    )
    with pytest.raises(RuntimeError, match="update fail"):
        await prisma_client.update_data(token="sk-x", data={"spend": 1.0})


@pytest.mark.asyncio
async def test_delete_data_hashes_sk_tokens_and_calls_delete_many(
    prisma_client: PrismaClient,
) -> None:
    deleted = SimpleNamespace(count=2)
    prisma_client.db.litellm_verificationtoken.delete_many = AsyncMock(
        return_value=deleted
    )
    tokens = ["sk-one", "sk-two", "raw-hashed-token"]
    result = await prisma_client.delete_data(tokens=tokens)
    where = prisma_client.db.litellm_verificationtoken.delete_many.await_args.kwargs[
        "where"
    ]
    expected_hashes = sorted(
        [
            hashlib.sha256(b"sk-one").hexdigest(),
            hashlib.sha256(b"sk-two").hexdigest(),
            "raw-hashed-token",
        ]
    )
    actual = {
        "deleted_keys_attr": result["deleted_keys"],
        "where_keys": list(where.keys()),
        "filter_in_sorted": sorted(where["token"]["in"]),
        "delete_call_count": prisma_client.db.litellm_verificationtoken.delete_many.await_count,
    }
    assert actual == {
        "deleted_keys_attr": deleted,
        "where_keys": ["token"],
        "filter_in_sorted": expected_hashes,
        "delete_call_count": 1,
    }


@pytest.mark.asyncio
async def test_delete_data_team_calls_team_delete_many(
    prisma_client: PrismaClient,
) -> None:
    prisma_client.db.litellm_teamtable.delete_many = AsyncMock()
    result = await prisma_client.delete_data(
        team_id_list=["t1", "t2"], table_name="team"
    )
    where = prisma_client.db.litellm_teamtable.delete_many.await_args.kwargs["where"]
    assert result == {"deleted_teams": ["t1", "t2"]}
    assert where == {"team_id": {"in": ["t1", "t2"]}}


@pytest.mark.asyncio
async def test_delete_data_logs_and_raises_on_error(
    prisma_client: PrismaClient,
) -> None:
    prisma_client.db.litellm_verificationtoken.delete_many = AsyncMock(
        side_effect=RuntimeError("delete fail")
    )
    with pytest.raises(RuntimeError, match="delete fail"):
        await prisma_client.delete_data(tokens=["sk-x"])


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("method", "table_name", "model", "prisma_method", "kwargs"),
    [
        ("insert_data", "key", "litellm_verificationtoken", "upsert", {"data": {"token": "sk-1"}}),
        ("update_data", "team", "litellm_teamtable", "upsert", {"team_id": "t1", "data": {"spend": 1.0}}),
        ("delete_data", "key", "litellm_verificationtoken", "delete_many", {"tokens": ["sk-1"]}),
    ],
)
async def test_a_write_that_reaches_the_engine_reports_the_table_to_the_service_logger(
    prisma_client: PrismaClient, method: str, table_name: str, model: str, prisma_method: str, kwargs: dict[str, object]
) -> None:
    async def _queried(*args: object, **kwds: object) -> SimpleNamespace:
        record_db_io()
        return SimpleNamespace(token="h", team_id="t1", spend=1.0)

    setattr(getattr(prisma_client.db, model), prisma_method, AsyncMock(side_effect=_queried))
    success_hook = AsyncMock()
    with patch(
        "litellm.proxy.proxy_server.proxy_logging_obj",
        MagicMock(service_logging_obj=MagicMock(async_service_success_hook=success_hook)),
    ):
        await getattr(prisma_client, method)(table_name=table_name, **kwargs)
        await asyncio.sleep(0)

    events = [c.kwargs for c in success_hook.await_args_list if c.kwargs["service"] == ServiceTypes.DB]
    assert [(e["call_type"], e["event_metadata"]) for e in events] == [(method, {"table_name": table_name})]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("code", "expected"),
    [
        ("55P03", 409),
        ("57014", 409),
        ("40001", 409),
        ("40P01", 409),
        ("P2034", 409),
        ("23503", 400),
        ("P2003", 400),
        ("P2028", 503),
        ("08P01", 503),
        ("25006", 503),
        ("53100", 503),
        ("42703", 500),
        ("42P01", 500),
        ("42501", 500),
    ],
)
async def test_grant_write_refusals_stop_after_one_attempt_and_only_alert_on_server_errors(
    prisma_client: PrismaClient, code: str, expected: int
) -> None:
    from prisma.errors import DataError

    from litellm.proxy.management_helpers.mcp_auth_profile_key_grants import grant_transaction

    failure: Final = DataError(
        {"user_facing_error": {"error_code": code if code.startswith("P") else "P2010", "meta": {"code": code}}}
    )
    writer: Final = MagicMock()
    writer.tx.side_effect = failure
    writer_client: Final = MagicMock(writer_db=writer)

    async def refused(data: Mapping[str, object]) -> None:
        async with grant_transaction(writer_client):
            pytest.fail("a refused transaction cannot run a write")

    with pytest.raises(HTTPException) as caught:
        await prisma_client.insert_data(
            data={"token": "test-grant"}, table_name="key", key_writer=AsyncMock(side_effect=refused)
        )
    assert caught.value.status_code == expected
    assert caught.value.headers == ({"Retry-After": "1"} if expected == 503 else None)
    writer.tx.assert_called_once()
    assert prisma_client.proxy_logging_obj.failure_handler.call_count == int(expected >= 500)
