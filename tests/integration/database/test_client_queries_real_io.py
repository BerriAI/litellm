import asyncio
import uuid
from collections.abc import Iterator
from datetime import datetime, timedelta, timezone
from typing import Final

import pytest
from pydantic import BaseModel

from litellm.proxy.utils import hash_token_if_needed
from litellm.repositories.transactions import QueryFailure
from tests.integration._support.agent_database import migrated_database
from tests.integration._support.database import read_rows, write_rows
from tests.integration._support.prisma_clients import connected_proxy_database


@pytest.fixture(scope="module")
def writer() -> Iterator[str]:
    with migrated_database() as url:
        yield url


@pytest.mark.asyncio
async def test_conflicting_key_inserts_keep_one_budget_and_do_not_overwrite_the_winner(writer: str) -> None:
    owner, budget, alias = (uuid.uuid4().hex for _ in range(3))
    token: Final = "-".join(("sk", uuid.uuid4().hex))
    now: Final = datetime.now(timezone.utc)
    write_rows(
        'INSERT INTO "LiteLLM_BudgetTable" (budget_id,created_by,updated_by) VALUES (%s,%s,%s)',
        (budget, owner, owner),
        database_url=writer,
    )
    async with connected_proxy_database(writer) as client:
        values: Final = {
            "token": token,
            "user_id": owner,
            "budget_id": budget,
            "budget_reset_at": now - timedelta(days=1),
            "budget_duration": "1d",
            "expires": now + timedelta(days=1),
        }
        first, second = await asyncio.gather(
            client.insert_data({**values, "key_alias": alias}, "key"),
            client.insert_data({**values, "key_alias": alias + "2"}, "key"),
        )
        assert first.key_alias == second.key_alias and first.key_alias in (alias, alias + "2")
        assert first.litellm_budget_table.budget_id == second.litellm_budget_table.budget_id == budget
        assert first.token == hash_token_if_needed(token)
        due: Final = await client.get_data(table_name="key", query_type="find_all", expires=now, reset_at=now)
        assert [key.token for key in due if key.user_id == owner] == [first.token]
        assert await client.get_data(table_name="key", query_type="find_all", token=[]) == []
        (found,) = await client.get_data(table_name="key", query_type="find_all", token=[token])
        assert found.litellm_budget_table.budget_id == budget
        updated: Final = await client.update_data(token=token, data={"spend": 2.75})
        assert updated["data"]["spend"] == 2.75
        assert updated["data"]["settings_updated_at"] is not None
        assert await client.delete_data(tokens=[token], user_id=uuid.uuid4().hex) == {"deleted_keys": 0}
        assert await client.delete_data(tokens=[token, first.token], user_id=owner) == {"deleted_keys": 1}


@pytest.mark.asyncio
async def test_user_upsert_and_spend_listing_preserve_missing_aliases_and_null_reset_dates(writer: str) -> None:
    owner, other, external = (uuid.uuid4().hex for _ in range(3))
    email: Final = owner + "@example.invalid"
    async with connected_proxy_database(writer) as client:
        user: Final = {
            "user_id": owner,
            "user_email": email,
            "sso_user_id": external,
            "spend": 13.75,
            "budget_duration": "2d",
        }
        await client.update_data(data=user, table_name="user")
        changed: Final = await client.update_data(
            data={**user, "user_email": "other@example.invalid"}, table_name="user", update_key_values={"spend": 11.0}
        )
        assert changed["data"].user_email == email and changed["data"].spend == 11
        await client.update_data(user_id=other, data={"spend": 1.5})
        now: Final = datetime.now(timezone.utc)
        due: Final = await client.get_data(table_name="user", query_type="find_all", reset_at=now)
        assert {row.user_id for row in due} & {owner, other} == {owner}
        (page,) = await client.get_data(table_name="user", query_type="find_all", limit=1, offset=0)
        assert (page["user_id"], page["key_aliases"]) == (owner, [None])
        by_external: Final = await client.get_data(table_name="user", key_val={"sso_user_id": external})
        assert by_external.user_id == owner and by_external.organization_memberships == []
        (by_email,) = await client.get_data(table_name="user", query_type="find_all", key_val={"user_email": email})
        assert by_email.user_id == owner
        (both,) = await client.get_data(
            table_name="user", query_type="find_all", key_val={"user_id": owner, "user_email": email}
        )
        assert both.user_id == owner
        assert (
            await client.get_data(
                table_name="user", query_type="find_all", key_val={"user_id": other, "user_email": email}
            )
            == []
        )
        assert (await client.get_generic_data(key="user_email", value=email, table_name="users")).user_id == owner


class _UserBatchItem(BaseModel, frozen=True):
    user_id: str
    sso_user_id: str
    spend: float


@pytest.mark.asyncio
async def test_failed_last_upsert_rolls_back_the_batch_and_duplicate_ids_keep_input_order(writer: str) -> None:
    prefix, external = (uuid.uuid4().hex for _ in range(2))
    first: Final = _UserBatchItem(user_id=prefix + "a", sso_user_id=external, spend=1.0)
    second: Final = _UserBatchItem(user_id=prefix + "b", sso_user_id=external, spend=2.0)
    async with connected_proxy_database(writer) as client:
        with pytest.raises(QueryFailure) as failure:
            await client.update_data(query_type="update_many", table_name="user", data_list=[second, first])
        assert failure.value.sqlstate == "23505"
        assert await client.get_data(user_id=first.user_id) is None
        await client.update_data(
            query_type="update_many", table_name="user", data_list=[first, first.model_copy(update={"spend": 3.75})]
        )
        assert (await client.get_data(user_id=first.user_id)).spend == 3.75


@pytest.mark.asyncio
async def test_requests_keep_the_original_payload_and_health_checks_keep_structured_details(writer: str) -> None:
    request, owner = (uuid.uuid4().hex for _ in range(2))
    now: Final = datetime.now(timezone.utc)
    async with connected_proxy_database(writer) as client:
        spend: Final = {
            "request_id": request,
            "call_type": "completion",
            "startTime": now,
            "endTime": now,
            "spend": 0.25,
            "model": request,
        }
        await client.insert_data(spend, "spend")
        again: Final = await client.insert_data({**spend, "spend": 1.0}, "spend")
        assert again.spend == 0.25
        (logged,) = await client.get_data(
            table_name="spend", query_type="find_all", key_val={"key": "model", "value": request}
        )
        assert logged.request_id == request
        note: Final = {
            "request_id": request,
            "user_id": owner,
            "models": [],
            "justification": "request",
            "status": "pending",
        }
        await client.insert_data(note, "user_notification")
        kept: Final = await client.insert_data({**note, "status": "approved"}, "user_notification")
        assert kept.status == "pending"
        saved: Final = await client.save_health_check_result(
            request, "healthy", healthy_count=2, details={"scope": [owner]}
        )
        assert saved is not None and saved.healthy_count == 2
    assert read_rows(
        'SELECT details FROM "LiteLLM_HealthCheckTable" WHERE model_name = %s', (request,), database_url=writer
    ) == [{"details": {"scope": [owner]}}]


@pytest.mark.asyncio
async def test_unsupported_client_filters_cannot_silently_return_an_unrelated_row(writer: str) -> None:
    from prisma.errors import FieldNotFoundError, MissingRequiredValueError, UnknownRelationalFieldError

    async with connected_proxy_database(writer) as client:
        with pytest.raises(FieldNotFoundError):
            await client.get_data(table_name="user", query_type="find_all", expires=datetime.now(timezone.utc))
        with pytest.raises(UnknownRelationalFieldError):
            await client.get_data(table_name="team", query_type="find_all", user_id=uuid.uuid4().hex)
        with pytest.raises(FieldNotFoundError):
            await client.get_data(table_name="user_notification", user_id=uuid.uuid4().hex)
        with pytest.raises(MissingRequiredValueError):
            await client.delete_data(tokens=[None])
