import json
import sqlite3
from collections.abc import Mapping, Sequence
from contextlib import nullcontext
from datetime import datetime, timezone
from types import SimpleNamespace
from typing import Final, cast
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import HTTPException

import litellm
from litellm._uuid import uuid
from litellm.proxy._types import (
    LiteLLM_BudgetTable,
    LiteLLM_TeamMembership,
    LiteLLM_TeamTable,
    LiteLLM_UserTable,
    LitellmUserRoles,
    ManagementEndpointLoggingPayload,
    Member,
    UserAPIKeyAuth,
)
from litellm.proxy.common_utils.timezone_utils import get_budget_reset_time
from litellm.proxy.management_helpers.utils import add_new_member, reject_budget_windows, validate_budget_windows_update
from litellm.proxy.utils import PrismaClient


class BudgetReferenceDatabase:
    def __init__(self, connection: sqlite3.Connection) -> None:
        self.connection = connection

    async def query_raw(self, query: str, *args: object) -> object:
        row: Final = self.connection.execute(query, args).fetchone()
        return [{"referenced": bool(row[0])}]


@pytest.mark.asyncio
@pytest.mark.parametrize("consumer", (
    "LiteLLM_VerificationToken", "LiteLLM_EndUserTable", "LiteLLM_OrganizationTable",
    "LiteLLM_ProjectTable", "LiteLLM_TagTable", "LiteLLM_ModelAccessGroupBudgetTable",
    "LiteLLM_TeamMembership", "LiteLLM_OrganizationMembership", "team-default", "end-user-default",
))
async def test_adding_windows_rejects_existing_scalar_consumers(consumer: str) -> None:
    with sqlite3.connect(":memory:") as connection:
        for table in (
            "LiteLLM_VerificationToken", "LiteLLM_EndUserTable", "LiteLLM_OrganizationTable",
            "LiteLLM_ProjectTable", "LiteLLM_TagTable", "LiteLLM_ModelAccessGroupBudgetTable",
            "LiteLLM_TeamMembership", "LiteLLM_OrganizationMembership", "LiteLLM_TeamTable",
        ):
            connection.execute(f'CREATE TABLE "{table}" (budget_id TEXT, metadata TEXT)')
        db: Final = BudgetReferenceDatabase(connection)
        await validate_budget_windows_update(db, "combined")
        if consumer == "team-default":
            connection.execute('INSERT INTO "LiteLLM_TeamTable" (metadata) VALUES (?)',
                               (json.dumps({"team_member_budget_id": "combined"}),))
        elif consumer == "end-user-default":
            connection.execute('INSERT INTO "LiteLLM_VerificationToken" (metadata) VALUES (?)',
                               (json.dumps({"end_user_budget_id": "combined"}),))
        else:
            connection.execute(f'INSERT INTO "{consumer}" (budget_id) VALUES (?)', ("combined",))
        with pytest.raises(HTTPException) as error:
            await validate_budget_windows_update(db, "combined")
        assert error.value.status_code == 400
        await validate_budget_windows_update(db, "unrelated")


def test_scalar_attachment_guard_preserves_empty_windows_and_rejects_zero_cap() -> None:
    reject_budget_windows({"budget_limits": None, "max_budget": 10})
    reject_budget_windows({"budget_limits": [], "max_budget": 10})
    with pytest.raises(HTTPException) as error:
        reject_budget_windows({"budget_limits": [{"budget_duration": "1mo", "max_budget": 0}]})
    assert error.value.status_code == 400


@pytest.mark.asyncio
async def test_management_otel_span_redacts_mcp_global_env_var_secrets(monkeypatch):
    """A decrypted MCP global env var secret must never reach telemetry.

    MCP create/update endpoints return the server with decrypted
    ``scope="global"`` env var values so the admin UI can pre-fill the edit
    form. ``management_endpoint_wrapper`` serializes the response into an OTEL
    span, and that span is readable by observability users, so the secret value
    must be blanked there while names/scopes stay for usefulness. The endpoint's
    own return value must keep the decrypted value for the admin.
    """
    import datetime

    from litellm.proxy._types import (
        LiteLLM_MCPServerTable,
        MCPEnvVar,
        MCPEnvVarScope,
    )
    from litellm.proxy.management_helpers import utils as mgmt_utils

    captured = {}

    class _FakeOtelLogger:
        async def async_management_endpoint_success_hook(
            self, logging_payload, parent_otel_span
        ):
            captured["response"] = logging_payload.response

    from litellm.proxy import proxy_server

    monkeypatch.setattr(proxy_server, "open_telemetry_logger", _FakeOtelLogger())
    monkeypatch.setattr(mgmt_utils, "is_otel_v2_enabled", lambda: False)

    secret = "s3cr3t-p@ss"
    result = LiteLLM_MCPServerTable(
        server_id="srv-1",
        alias="echo",
        url="http://localhost:8765/mcp",
        transport="http",
        env_vars=[
            MCPEnvVar(name="DB_PASSWORD", value=secret, scope=MCPEnvVarScope.global_),
            MCPEnvVar(
                name="CORP_USER",
                value="",
                scope=MCPEnvVarScope.user,
                description="Your DB username",
            ),
        ],
        created_at=datetime.datetime.now(),
        updated_at=datetime.datetime.now(),
    )

    await mgmt_utils._emit_management_endpoint_otel_span(
        func=lambda: None,
        kwargs={},
        parent_otel_span=object(),
        start_time=datetime.datetime.now(),
        end_time=datetime.datetime.now(),
        result=result,
    )

    serialized = captured["response"]["env_vars"]
    # The secret must not appear anywhere the span serializer would stringify.
    assert secret not in str(captured["response"])
    assert all(entry["value"] == "" for entry in serialized)
    # Names and scopes survive so the trace stays useful.
    assert {entry["name"] for entry in serialized} == {"DB_PASSWORD", "CORP_USER"}
    assert any(entry["scope"] == MCPEnvVarScope.global_ for entry in serialized)
    # The endpoint's own return value is untouched: the admin still gets the
    # decrypted value to pre-fill the edit form.
    assert result.env_vars[0].value == secret


@pytest.mark.asyncio
async def test_management_otel_span_drops_keys_nested_in_a_bulk_generate_response(monkeypatch):
    from litellm.proxy import proxy_server
    from litellm.proxy.management_helpers import utils as mgmt_utils
    from litellm.types.proxy.management_endpoints.key_management_endpoints import (
        BulkGeneratedTeamKey,
        BulkGenerateTeamKeysResponse,
    )

    captured = {}

    class _FakeOtelLogger:
        async def async_management_endpoint_success_hook(self, logging_payload, parent_otel_span):
            captured["response"] = logging_payload.response

    monkeypatch.setattr(proxy_server, "open_telemetry_logger", _FakeOtelLogger())
    monkeypatch.setattr(mgmt_utils, "is_otel_v2_enabled", lambda: False)

    moment = datetime(2026, 1, 1, tzinfo=timezone.utc)
    await mgmt_utils._emit_management_endpoint_otel_span(
        func=lambda: None,
        kwargs={},
        parent_otel_span=object(),
        start_time=moment,
        end_time=moment,
        result=BulkGenerateTeamKeysResponse(
            total_requested=1,
            created_keys=(
                BulkGeneratedTeamKey(
                    user_id="alice",
                    key="sk-nested-secret",
                    token_id="hashed-token",
                    key_alias="alice-key",
                    expires=None,
                    email_status="not_requested",
                    email_not_sent_reason=None,
                ),
            ),
            skipped_members=(),
            failed_members=(),
        ),
    )

    assert captured["response"] == {
        "total_requested": 1,
        "created_keys": [
            {
                "user_id": "alice",
                "token_id": "hashed-token",
                "key_alias": "alice-key",
                "expires": None,
                "email_status": "not_requested",
                "email_not_sent_reason": None,
            }
        ],
        "skipped_members": [],
        "failed_members": [],
        "members_remaining": 0,
    }


@pytest.mark.asyncio
async def test_management_otel_span_drops_accounts_from_servers_only(monkeypatch: pytest.MonkeyPatch) -> None:
    from litellm.proxy import proxy_server
    from litellm.proxy._types import LiteLLM_MCPServerTable
    from litellm.proxy.management_helpers import utils as mgmt_utils

    captured: Final[list[dict[str, object] | None]] = []

    class _FakeOtelLogger:
        async def async_management_endpoint_success_hook(
            self, logging_payload: ManagementEndpointLoggingPayload, parent_otel_span: object
        ) -> None:
            captured.append(logging_payload.response)

    monkeypatch.setattr(proxy_server, "open_telemetry_logger", _FakeOtelLogger())
    monkeypatch.setattr(mgmt_utils, "is_otel_v2_enabled", lambda: False)

    server: Final = LiteLLM_MCPServerTable(server_id="srv-1", transport="http")
    named: Final = {"auth_profiles": "mine"}
    moment: Final = datetime(2026, 1, 1, tzinfo=timezone.utc)
    for result in ({"metadata": named, "items": [server], **named}, server):
        await mgmt_utils._emit_management_endpoint_otel_span(
            func=lambda: None,
            kwargs={},
            parent_otel_span=object(),
            start_time=moment,
            end_time=moment,
            result=result,
        )

    own, of_server = captured
    assert own is not None and of_server is not None
    assert own["metadata"] == named
    assert {name: own[name] for name in named} == named
    assert "server_id" in of_server and not named.keys() & of_server.keys()
    assert own["items"] == [of_server]


@pytest.mark.asyncio
async def test_management_otel_span_drops_containers_nested_past_the_recursion_bound(monkeypatch):
    from litellm.proxy import proxy_server
    from litellm.proxy.management_helpers import utils as mgmt_utils

    captured = {}

    class _FakeOtelLogger:
        async def async_management_endpoint_success_hook(self, logging_payload, parent_otel_span):
            captured["response"] = logging_payload.response

    monkeypatch.setattr(proxy_server, "open_telemetry_logger", _FakeOtelLogger())
    monkeypatch.setattr(mgmt_utils, "is_otel_v2_enabled", lambda: False)
    monkeypatch.setattr(mgmt_utils, "DEFAULT_MAX_RECURSE_DEPTH", 2)

    moment = datetime(2026, 1, 1, tzinfo=timezone.utc)
    await mgmt_utils._emit_management_endpoint_otel_span(
        func=lambda: None,
        kwargs={},
        parent_otel_span=object(),
        start_time=moment,
        end_time=moment,
        result={"kept": {"inner": {"too_deep": {"key": "sk-deep-secret"}, "name": "alice"}}},
    )

    assert captured["response"] == {"kept": {"inner": {"too_deep": None, "name": "alice"}}}


@pytest.mark.asyncio
async def test_management_otel_span_redacts_nested_submission_env_var_secrets(
    monkeypatch,
):
    """Decrypted global env var secrets nested under ``items`` must also be blanked.

    ``GET /v1/mcp/server/submissions`` returns ``MCPSubmissionsSummary`` whose
    ``items[].env_vars`` carry decrypted ``scope="global"`` values for full admins.
    ``management_endpoint_wrapper`` stringifies that nested ``items`` value into the
    OTEL span, so redaction has to walk into ``items`` and not just the top level,
    while the endpoint's own return value keeps the value for the admin UI.
    """
    import datetime

    from litellm.proxy._types import (
        LiteLLM_MCPServerTable,
        MCPEnvVar,
        MCPEnvVarScope,
        MCPSubmissionsSummary,
    )
    from litellm.proxy.management_helpers import utils as mgmt_utils

    captured = {}

    class _FakeOtelLogger:
        async def async_management_endpoint_success_hook(
            self, logging_payload, parent_otel_span
        ):
            captured["response"] = logging_payload.response

    from litellm.proxy import proxy_server

    monkeypatch.setattr(proxy_server, "open_telemetry_logger", _FakeOtelLogger())
    monkeypatch.setattr(mgmt_utils, "is_otel_v2_enabled", lambda: False)

    secret = "s3cr3t-submission"
    server = LiteLLM_MCPServerTable(
        server_id="srv-sub",
        alias="echo",
        url="http://localhost:8765/mcp",
        transport="http",
        env_vars=[
            MCPEnvVar(name="DB_PASSWORD", value=secret, scope=MCPEnvVarScope.global_),
        ],
        created_at=datetime.datetime.now(),
        updated_at=datetime.datetime.now(),
    )
    result = MCPSubmissionsSummary(
        total=1, pending_review=1, active=0, rejected=0, items=[server]
    )

    await mgmt_utils._emit_management_endpoint_otel_span(
        func=lambda: None,
        kwargs={},
        parent_otel_span=object(),
        start_time=datetime.datetime.now(),
        end_time=datetime.datetime.now(),
        result=result,
    )

    # The nested secret must not appear anywhere the span serializer stringifies.
    assert secret not in str(captured["response"])

    redacted_item = captured["response"]["items"][0]
    redacted_env_vars = (
        redacted_item["env_vars"]
        if isinstance(redacted_item, dict)
        else redacted_item.env_vars
    )
    assert [entry["value"] for entry in redacted_env_vars] == [""]
    assert redacted_env_vars[0]["name"] == "DB_PASSWORD"
    # The endpoint's own return value is untouched for the admin UI.
    assert result.items[0].env_vars[0].value == secret


@pytest.mark.asyncio
async def test_add_new_member_links_default_team_budget_id():
    from litellm.proxy._types import LitellmUserRoles

    test_user_id = "test_user_123"
    test_team_id = "test_team_456"
    test_default_budget_id = "default_budget_789"
    test_admin_name = "test_admin"

    new_member = Member(user_id=test_user_id, role="user")

    user_api_key_dict = UserAPIKeyAuth(
        user_id="admin_user", user_role=LitellmUserRoles.PROXY_ADMIN
    )

    mock_prisma_client = AsyncMock()

    # Mock the user table upsert operation
    mock_user_response = MagicMock()
    mock_user_response.model_dump.return_value = {
        "user_id": test_user_id,
        "user_email": None,
        "teams": [test_team_id],
        "user_role": "internal_user",
    }
    mock_prisma_client.db.litellm_usertable.upsert = AsyncMock(return_value=mock_user_response)
    mock_prisma_client.db.litellm_usertable.find_unique = AsyncMock(
        return_value=mock_user_response
    )

    mock_default_budget_row = MagicMock()
    mock_default_budget_row.budget_id = test_default_budget_id
    mock_default_budget_row.model_dump.return_value = {"budget_id": test_default_budget_id}
    mock_prisma_client.db.litellm_budgettable.find_unique = AsyncMock(
        return_value=mock_default_budget_row
    )
    mock_prisma_client.db.litellm_budgettable.create = AsyncMock()

    # Mock the team membership creation
    mock_team_membership_response = MagicMock()
    mock_team_membership_response.model_dump.return_value = {
        "team_id": test_team_id,
        "user_id": test_user_id,
        "budget_id": test_default_budget_id,
        "litellm_budget_table": None,
    }
    mock_prisma_client.db.litellm_teammembership.upsert = AsyncMock(
        return_value=mock_team_membership_response
    )

    result_user, result_team_membership = await add_new_member(
        new_member=new_member,
        max_budget_in_team=None,
        prisma_client=mock_prisma_client,
        team_id=test_team_id,
        user_api_key_dict=user_api_key_dict,
        litellm_proxy_admin_name=test_admin_name,
        default_team_budget_id=test_default_budget_id,
    )

    assert result_user is not None
    assert result_user.user_id == test_user_id

    assert result_team_membership is not None
    assert result_team_membership.budget_id == test_default_budget_id

    mock_prisma_client.db.litellm_usertable.upsert.assert_called_once()
    mock_prisma_client.db.litellm_teammembership.upsert.assert_called_once()

    mock_prisma_client.db.litellm_budgettable.find_unique.assert_called_once_with(
        where={"budget_id": test_default_budget_id}
    )
    mock_prisma_client.db.litellm_budgettable.create.assert_not_called()

    team_membership_call_args = (
        mock_prisma_client.db.litellm_teammembership.upsert.call_args
    )
    create_data = team_membership_call_args.kwargs["data"]["create"]
    assert create_data["budget_id"] == test_default_budget_id


@pytest.mark.asyncio
async def test_handle_budget_for_entity_updates_with_existing_budget_id_in_request() -> None:
    from litellm.proxy.management_helpers.utils import handle_budget_for_entity
    from litellm.types.tag_management import TagUpdateRequest

    budget_update: Final = AsyncMock()
    db: Final = SimpleNamespace(
        tx=lambda: nullcontext(db),
        query_raw=AsyncMock(return_value=[]),
        litellm_budgettable=SimpleNamespace(update=budget_update, find_unique=AsyncMock(return_value=None)),
        litellm_customermembertable=SimpleNamespace(find_many=AsyncMock(return_value=[])),
        litellm_customerteamtable=SimpleNamespace(find_many=AsyncMock(return_value=[])),
        litellm_customerorganizationtable=SimpleNamespace(find_many=AsyncMock(return_value=[])),
    )
    prisma_client: Final = cast(PrismaClient, SimpleNamespace(db=db, writer_db=db))
    with (
        patch("litellm.proxy.proxy_server.prisma_client", prisma_client),
        patch("litellm.proxy.proxy_server.litellm_proxy_admin_name", "admin"),
    ):
        budget_id: Final = await handle_budget_for_entity(
            data=TagUpdateRequest(name="budget-tag", budget_id="budget-1", max_budget=20),
            existing_budget_id="budget-1",
            user_api_key_dict=UserAPIKeyAuth(user_id="admin"),
            prisma_client=prisma_client,
            litellm_proxy_admin_name="admin",
        )

    assert budget_id == "budget-1"
    budget_update.assert_awaited_once_with(
        where={"budget_id": "budget-1", "rollover_max_budget": None},
        data={"budget_id": "budget-1", "max_budget": 20.0, "updated_by": "admin"},
    )


@pytest.mark.parametrize(
    ("request_fields", "expects_reset_at"),
    cast(
        Sequence[tuple[Mapping[str, object], bool]],
        (
            ({"max_budget": 5, "budget_duration": "30d"}, True),
            ({"max_budget": 5}, False),
            ({"max_budget": 5, "budget_duration": "2mo"}, False),
            ({"max_budget": 5, "budget_duration": "abc"}, False),
            ({"max_budget": 5, "budget_duration": "0d"}, False),
        ),
    ),
)
@pytest.mark.asyncio
async def test_handle_budget_for_entity_sets_reset_time_on_new_budget_with_duration(
    request_fields: Mapping[str, object], expects_reset_at: bool
) -> None:
    from litellm.proxy.management_helpers.utils import handle_budget_for_entity
    from litellm.proxy.utils import jsonify_object
    from litellm.types.tag_management import TagNewRequest

    budget_create: Final = AsyncMock(return_value=SimpleNamespace(budget_id="new-budget"))
    db: Final = SimpleNamespace(litellm_budgettable=SimpleNamespace(create=budget_create))
    prisma_client: Final = cast(PrismaClient, SimpleNamespace(db=db, writer_db=db, jsonify_object=jsonify_object))
    created_after: Final = datetime.now(timezone.utc)

    budget_id: Final = await handle_budget_for_entity(
        data=TagNewRequest.model_validate({"name": "budget-tag", **request_fields}),
        existing_budget_id=None,
        user_api_key_dict=UserAPIKeyAuth(user_id="admin"),
        prisma_client=prisma_client,
        litellm_proxy_admin_name="admin",
    )

    assert budget_id == "new-budget"
    create_args: Final = budget_create.await_args
    assert create_args is not None
    budget_data: Final = cast(Mapping[str, object], create_args.kwargs["data"])
    if not expects_reset_at:
        assert "budget_reset_at" not in budget_data
        return
    reset_at: Final = budget_data["budget_reset_at"]
    assert isinstance(reset_at, datetime)
    assert reset_at > created_after


@pytest.mark.parametrize(
    ("request_fields", "cleared_budget_fields", "should_update", "expected_max_budget"),
    cast(
        Sequence[tuple[Mapping[str, object], frozenset[str], bool, float | None]],
        (
            ({"max_budget": None}, frozenset({"max_budget"}), True, None),
            ({}, frozenset(), False, None),
            ({"max_budget": 0}, frozenset(), True, 0.0),
        ),
    ),
)
@pytest.mark.asyncio
async def test_handle_budget_for_entity_updates_only_cleared_or_supplied_fields(
    request_fields: Mapping[str, object],
    cleared_budget_fields: frozenset[str],
    should_update: bool,
    expected_max_budget: float | None,
) -> None:
    from litellm.proxy.management_helpers.utils import handle_budget_for_entity
    from litellm.types.tag_management import TagUpdateRequest

    request_data: Final = {"name": "budget-tag", **request_fields}
    tag: Final = TagUpdateRequest.model_validate(request_data)
    budget_update: Final = AsyncMock()
    db: Final = SimpleNamespace(
        tx=lambda: nullcontext(db),
        query_raw=AsyncMock(return_value=[]),
        litellm_budgettable=SimpleNamespace(update=budget_update, find_unique=AsyncMock(return_value=None)),
        litellm_customermembertable=SimpleNamespace(find_many=AsyncMock(return_value=[])),
        litellm_customerteamtable=SimpleNamespace(find_many=AsyncMock(return_value=[])),
        litellm_customerorganizationtable=SimpleNamespace(find_many=AsyncMock(return_value=[])),
    )
    prisma_client: Final = cast(PrismaClient, SimpleNamespace(db=db, writer_db=db))

    with (
        patch("litellm.proxy.proxy_server.prisma_client", prisma_client),
        patch("litellm.proxy.proxy_server.litellm_proxy_admin_name", "admin"),
    ):
        await handle_budget_for_entity(
            data=tag,
            existing_budget_id="budget-1",
            user_api_key_dict=UserAPIKeyAuth(user_id="admin"),
            prisma_client=prisma_client,
            litellm_proxy_admin_name="admin",
            cleared_budget_fields=cleared_budget_fields,
        )

    if not should_update:
        budget_update.assert_not_awaited()
        return

    update_args: Final = budget_update.await_args
    assert update_args is not None
    budget_data: Final = cast(Mapping[str, object], update_args.kwargs["data"])
    assert budget_data["max_budget"] == expected_max_budget
    assert not budget_data.keys() & {
        "soft_budget",
        "max_parallel_requests",
        "tpm_limit",
        "rpm_limit",
        "model_max_budget",
        "budget_duration",
    }


@pytest.mark.asyncio
async def test_add_new_member_no_budget_when_default_budget_row_is_missing():
    from litellm.proxy._types import LitellmUserRoles

    new_member = Member(user_id="missing-default-user", role="user")
    user_api_key_dict = UserAPIKeyAuth(
        user_id="admin_user", user_role=LitellmUserRoles.PROXY_ADMIN
    )

    mock_prisma_client = AsyncMock()
    mock_user_response = MagicMock()
    mock_user_response.model_dump.return_value = {
        "user_id": "missing-default-user",
        "user_email": None,
        "teams": ["team-md"],
        "user_role": "internal_user",
    }
    mock_prisma_client.db.litellm_usertable.upsert = AsyncMock(return_value=mock_user_response)
    mock_prisma_client.db.litellm_usertable.find_unique = AsyncMock(
        return_value=mock_user_response
    )
    mock_prisma_client.db.litellm_budgettable.find_unique = AsyncMock(return_value=None)
    mock_prisma_client.db.litellm_budgettable.create = AsyncMock()
    mock_membership = MagicMock()
    mock_membership.model_dump.return_value = {
        "team_id": "team-md",
        "user_id": "missing-default-user",
        "budget_id": None,
        "litellm_budget_table": None,
    }
    mock_prisma_client.db.litellm_teammembership.upsert = AsyncMock(return_value=mock_membership)

    _, result_team_membership = await add_new_member(
        new_member=new_member,
        max_budget_in_team=None,
        prisma_client=mock_prisma_client,
        team_id="team-md",
        user_api_key_dict=user_api_key_dict,
        litellm_proxy_admin_name="test_admin",
        default_team_budget_id="deleted-default",
    )

    assert result_team_membership is not None
    assert result_team_membership.budget_id is None
    mock_prisma_client.db.litellm_budgettable.create.assert_not_called()
    upsert_kwargs = mock_prisma_client.db.litellm_teammembership.upsert.call_args.kwargs
    assert upsert_kwargs["data"]["create"] == {"user_id": "missing-default-user", "team_id": "team-md"}


@pytest.mark.asyncio
async def test_add_new_member_budget_duration_only_clones_default_max_budget():
    """When only a budget_duration is given and the team has a default member
    budget, the member must clone the default (keeping its max_budget) and just
    override the reset window. Creating a fresh duration-only row instead would
    silently drop the team default's cap, leaving the member uncapped."""
    from litellm.proxy._types import LitellmUserRoles

    new_member = Member(user_id="dur-clone-user", role="user")
    user_api_key_dict = UserAPIKeyAuth(
        user_id="admin_user", user_role=LitellmUserRoles.PROXY_ADMIN
    )

    mock_prisma_client = AsyncMock()
    mock_user_response = MagicMock()
    mock_user_response.model_dump.return_value = {
        "user_id": "dur-clone-user",
        "user_email": None,
        "teams": ["team-dc"],
        "user_role": "internal_user",
    }
    mock_prisma_client.db.litellm_usertable.upsert = AsyncMock(return_value=mock_user_response)
    mock_prisma_client.db.litellm_usertable.find_unique = AsyncMock(
        return_value=mock_user_response
    )
    mock_default_budget_row = MagicMock()
    mock_default_budget_row.model_dump.return_value = {
        "budget_id": "default-dc",
        "max_budget": 100.0,
        "soft_budget": None,
        "max_parallel_requests": None,
        "tpm_limit": 1000,
        "rpm_limit": None,
        "model_max_budget": None,
        "budget_duration": "1d",
        "allowed_models": [],
    }
    mock_prisma_client.db.litellm_budgettable.find_unique = AsyncMock(
        return_value=mock_default_budget_row
    )
    mock_cloned_budget_row = MagicMock()
    mock_cloned_budget_row.budget_id = "cloned-dc"
    mock_prisma_client.db.litellm_budgettable.create = AsyncMock(
        return_value=mock_cloned_budget_row
    )
    mock_team_membership_response = MagicMock()
    mock_team_membership_response.model_dump.return_value = {
        "team_id": "team-dc",
        "user_id": "dur-clone-user",
        "budget_id": "cloned-dc",
        "litellm_budget_table": None,
    }
    mock_prisma_client.db.litellm_teammembership.upsert = AsyncMock(
        return_value=mock_team_membership_response
    )

    await add_new_member(
        new_member=new_member,
        max_budget_in_team=None,
        prisma_client=mock_prisma_client,
        team_id="team-dc",
        user_api_key_dict=user_api_key_dict,
        litellm_proxy_admin_name="test_admin",
        default_team_budget_id="default-dc",
        budget_duration="7d",
    )

    mock_prisma_client.db.litellm_budgettable.create.assert_called_once()
    cloned_create_data = (
        mock_prisma_client.db.litellm_budgettable.create.call_args.kwargs["data"]
    )
    assert cloned_create_data["max_budget"] == 100.0  # kept from the team default
    assert cloned_create_data["budget_duration"] == "7d"  # overridden by the caller
    assert cloned_create_data["budget_reset_at"] > datetime.now(timezone.utc)


@pytest.mark.parametrize(
    ("default_budget_exists", "expected_budget"),
    [
        pytest.param(
            True,
            {"budget_duration": "1d", "allowed_models": ["gpt-4o-mini"]},
            id="team-default-budget-supplies-the-reset-and-keeps-the-cap-to-itself",
        ),
        pytest.param(False, {"allowed_models": ["gpt-4o-mini"]}, id="missing-team-default-budget-keeps-the-models"),
    ],
)
@pytest.mark.asyncio
async def test_add_new_member_with_only_allowed_models_resets_on_the_team_default_window(
    default_budget_exists: bool, expected_budget: dict[str, object]
) -> None:
    """A team's default_team_member_models reach here as allowed_models with no max_budget_in_team. The
    cap is read from the team default at auth time, so it is not copied and later /team/update changes
    still apply, but spend is only reset for a row with a reset date of its own."""
    prisma_client: Final = AsyncMock()
    user_row: Final = MagicMock()
    user_row.model_dump.return_value = {
        "user_id": "models-only-user",
        "user_email": None,
        "teams": ["team-mo"],
        "user_role": "internal_user",
    }
    prisma_client.db.litellm_usertable.upsert = AsyncMock(return_value=user_row)
    prisma_client.db.litellm_usertable.find_unique = AsyncMock(return_value=user_row)
    default_budget_row: Final = MagicMock()
    default_budget_row.model_dump.return_value = {
        "budget_id": "default-mo",
        "max_budget": 100.0,
        "soft_budget": None,
        "max_parallel_requests": None,
        "tpm_limit": 1000,
        "rpm_limit": None,
        "model_max_budget": None,
        "budget_duration": "1d",
        "allowed_models": [],
    }
    prisma_client.db.litellm_budgettable.find_unique = AsyncMock(
        return_value=default_budget_row if default_budget_exists else None
    )
    created_budget_row: Final = MagicMock()
    created_budget_row.budget_id = "member-mo"
    prisma_client.db.litellm_budgettable.create = AsyncMock(return_value=created_budget_row)
    membership_row: Final = MagicMock()
    membership_row.model_dump.return_value = {
        "team_id": "team-mo",
        "user_id": "models-only-user",
        "budget_id": "member-mo",
        "litellm_budget_table": None,
    }
    prisma_client.db.litellm_teammembership.upsert = AsyncMock(return_value=membership_row)

    await add_new_member(
        new_member=Member(user_id="models-only-user", role="user"),
        max_budget_in_team=None,
        prisma_client=prisma_client,
        team_id="team-mo",
        user_api_key_dict=UserAPIKeyAuth(user_id="admin_user", user_role=LitellmUserRoles.PROXY_ADMIN),
        litellm_proxy_admin_name="test_admin",
        default_team_budget_id="default-mo",
        allowed_models=["gpt-4o-mini"],
    )

    prisma_client.db.litellm_budgettable.create.assert_called_once()
    created: Final = dict(prisma_client.db.litellm_budgettable.create.call_args.kwargs["data"])
    reset_at: Final = created.pop("budget_reset_at", None)
    assert created == {"created_by": "admin_user", "updated_by": "admin_user", **expected_budget}
    assert (reset_at is not None) is default_budget_exists


@pytest.mark.asyncio
async def test_add_new_member_no_budget_when_no_default_and_no_max_budget():
    """
    Test that add_new_member links no budget to the team membership when
    neither max_budget_in_team nor default_team_budget_id is provided.

    When the team has no default member budget, no budget row is created, but the
    membership row still is, otherwise the member's spend has nowhere to accrue.
    """
    from litellm.proxy._types import LitellmUserRoles

    test_user_id = "test_user_no_budget"
    test_team_id = "test_team_no_budget"
    test_admin_name = "test_admin"

    new_member = Member(user_id=test_user_id, role="user")

    user_api_key_dict = UserAPIKeyAuth(
        user_id="admin_user", user_role=LitellmUserRoles.PROXY_ADMIN
    )

    mock_prisma_client = AsyncMock()

    mock_user_response = MagicMock()
    mock_user_response.model_dump.return_value = {
        "user_id": test_user_id,
        "user_email": None,
        "teams": [test_team_id],
        "user_role": "internal_user",
    }
    mock_prisma_client.db.litellm_usertable.upsert = AsyncMock(return_value=mock_user_response)
    mock_prisma_client.db.litellm_usertable.find_unique = AsyncMock(
        return_value=mock_user_response
    )

    # Even though we mock these, they must NOT be called on the no-budget path.
    mock_prisma_client.db.litellm_budgettable.find_unique = AsyncMock()
    mock_prisma_client.db.litellm_budgettable.create = AsyncMock()

    mock_team_membership_response = MagicMock()
    mock_team_membership_response.model_dump.return_value = {
        "team_id": test_team_id,
        "user_id": test_user_id,
        "budget_id": None,
        "spend": 0.0,
        "total_spend": 0.0,
        "litellm_budget_table": None,
    }
    mock_prisma_client.db.litellm_teammembership.upsert = AsyncMock(
        return_value=mock_team_membership_response
    )

    result_user, result_team_membership = await add_new_member(
        new_member=new_member,
        max_budget_in_team=None,
        prisma_client=mock_prisma_client,
        team_id=test_team_id,
        user_api_key_dict=user_api_key_dict,
        litellm_proxy_admin_name=test_admin_name,
        default_team_budget_id=None,
    )

    assert result_user is not None
    assert result_user.user_id == test_user_id

    mock_prisma_client.db.litellm_budgettable.find_unique.assert_not_called()
    mock_prisma_client.db.litellm_budgettable.create.assert_not_called()

    # Regression (LIT-5502): the membership row is what per-member spend increments land on,
    # so it has to exist even when the member has no budget. Skipping it silently dropped spend.
    assert result_team_membership is not None
    assert result_team_membership.budget_id is None
    mock_prisma_client.db.litellm_teammembership.upsert.assert_awaited_once()
    upsert_kwargs = mock_prisma_client.db.litellm_teammembership.upsert.call_args.kwargs
    assert upsert_kwargs["where"] == {
        "user_id_team_id": {"user_id": test_user_id, "team_id": test_team_id}
    }
    assert upsert_kwargs["data"]["create"] == {"user_id": test_user_id, "team_id": test_team_id}
    assert "budget_id" not in upsert_kwargs["data"]["update"]


@pytest.mark.asyncio
async def test_add_new_member_creates_new_budget_when_max_budget_provided():
    """
    Test that add_new_member creates a new budget when max_budget_in_team is provided.

    This test verifies that:
    1. When max_budget_in_team is provided
    2. A new budget is created in the litellm_budgettable
    3. The new budget_id is used for the team membership
    4. The upsert's update branch stays empty, so a bulk /team/member_add that names a member
       already on the team does not replace the budget_id (and the spend) their existing row carries
    """
    from litellm.proxy._types import LitellmUserRoles

    # Setup test data
    test_user_id = "test_user_123"
    test_team_id = "test_team_456"
    test_max_budget = 100.0
    test_new_budget_id = "new_budget_789"
    test_admin_name = "test_admin"

    # Create a Member object with user_id
    new_member = Member(user_id=test_user_id, role="user")

    # Create UserAPIKeyAuth object
    user_api_key_dict = UserAPIKeyAuth(
        user_id="admin_user", user_role=LitellmUserRoles.PROXY_ADMIN
    )

    # Mock the prisma client
    mock_prisma_client = AsyncMock()

    # Mock the user table upsert operation
    mock_user_response = MagicMock()
    mock_user_response.model_dump.return_value = {
        "user_id": test_user_id,
        "user_email": None,
        "teams": [test_team_id],
        "user_role": "internal_user",
    }
    mock_prisma_client.db.litellm_usertable.upsert = AsyncMock(return_value=mock_user_response)
    mock_prisma_client.db.litellm_usertable.find_unique = AsyncMock(
        return_value=mock_user_response
    )

    # Mock the budget table creation
    mock_budget_response = MagicMock()
    mock_budget_response.budget_id = test_new_budget_id
    mock_prisma_client.db.litellm_budgettable.create = AsyncMock(
        return_value=mock_budget_response
    )

    # Mock the team membership creation
    mock_team_membership_response = MagicMock()
    mock_team_membership_response.model_dump.return_value = {
        "team_id": test_team_id,
        "user_id": test_user_id,
        "budget_id": test_new_budget_id,
        "litellm_budget_table": None,
    }
    mock_prisma_client.db.litellm_teammembership.upsert = AsyncMock(
        return_value=mock_team_membership_response
    )

    # Call the function with max_budget_in_team provided
    result_user, result_team_membership = await add_new_member(
        new_member=new_member,
        max_budget_in_team=test_max_budget,  # This should trigger budget creation
        prisma_client=mock_prisma_client,
        team_id=test_team_id,
        user_api_key_dict=user_api_key_dict,
        litellm_proxy_admin_name=test_admin_name,
        default_team_budget_id=None,  # Should be ignored since max_budget_in_team is provided
    )

    # Verify that the budget was created
    mock_prisma_client.db.litellm_budgettable.create.assert_called_once()
    budget_call_args = mock_prisma_client.db.litellm_budgettable.create.call_args
    budget_data = budget_call_args.kwargs["data"]
    assert budget_data["max_budget"] == test_max_budget
    assert budget_data["created_by"] == user_api_key_dict.user_id
    assert budget_data["updated_by"] == user_api_key_dict.user_id

    # Verify that the team membership was created with the new budget_id
    assert result_team_membership is not None
    assert result_team_membership.budget_id == test_new_budget_id

    # Verify the team membership was created with the correct budget_id
    team_membership_call_args = (
        mock_prisma_client.db.litellm_teammembership.upsert.call_args
    )
    assert team_membership_call_args is not None
    create_data = team_membership_call_args.kwargs["data"]["create"]
    assert create_data["budget_id"] == test_new_budget_id
    assert team_membership_call_args.kwargs["data"]["update"] == {}


@pytest.mark.asyncio
async def test_add_new_member_persists_budget_duration():
    """Regression for the member_add half of the recurring-member-budget gap:
    a budget_duration passed to add_new_member must be written to the new
    member budget along with a future budget_reset_at, so the per-member budget
    recurs instead of acting as a lifetime cap."""
    from litellm.proxy._types import LitellmUserRoles

    new_member = Member(user_id="user-dur", role="user")
    user_api_key_dict = UserAPIKeyAuth(
        user_id="admin_user", user_role=LitellmUserRoles.PROXY_ADMIN
    )

    mock_prisma_client = AsyncMock()
    mock_user_response = MagicMock()
    mock_user_response.model_dump.return_value = {
        "user_id": "user-dur",
        "user_email": None,
        "teams": ["team-dur"],
        "user_role": "internal_user",
    }
    mock_prisma_client.db.litellm_usertable.upsert = AsyncMock(return_value=mock_user_response)
    mock_prisma_client.db.litellm_usertable.find_unique = AsyncMock(
        return_value=mock_user_response
    )
    mock_budget_response = MagicMock()
    mock_budget_response.budget_id = "budget-dur"
    mock_prisma_client.db.litellm_budgettable.create = AsyncMock(
        return_value=mock_budget_response
    )
    mock_team_membership_response = MagicMock()
    mock_team_membership_response.model_dump.return_value = {
        "team_id": "team-dur",
        "user_id": "user-dur",
        "budget_id": "budget-dur",
        "litellm_budget_table": None,
    }
    mock_prisma_client.db.litellm_teammembership.upsert = AsyncMock(
        return_value=mock_team_membership_response
    )

    await add_new_member(
        new_member=new_member,
        max_budget_in_team=10.0,
        prisma_client=mock_prisma_client,
        team_id="team-dur",
        user_api_key_dict=user_api_key_dict,
        litellm_proxy_admin_name="test_admin",
        default_team_budget_id=None,
        allowed_models=["gpt-4o-mini"],
        budget_duration="30d",
    )

    mock_prisma_client.db.litellm_budgettable.create.assert_called_once()
    budget_data = mock_prisma_client.db.litellm_budgettable.create.call_args.kwargs[
        "data"
    ]
    assert budget_data["max_budget"] == 10.0
    assert budget_data["allowed_models"] == ["gpt-4o-mini"]
    assert budget_data["budget_duration"] == "30d"
    reset_at = budget_data["budget_reset_at"]
    assert isinstance(reset_at, datetime)
    assert reset_at.tzinfo is not None
    assert reset_at > datetime.now(timezone.utc)


@pytest.mark.asyncio
async def test_add_new_member_persists_budget_duration_without_max_budget():
    """budget_duration alone must still create a member budget; otherwise an
    explicit recurring window passed without a cap would be silently dropped."""
    from litellm.proxy._types import LitellmUserRoles

    new_member = Member(user_id="user-dur2", role="user")
    user_api_key_dict = UserAPIKeyAuth(
        user_id="admin_user", user_role=LitellmUserRoles.PROXY_ADMIN
    )

    mock_prisma_client = AsyncMock()
    mock_user_response = MagicMock()
    mock_user_response.model_dump.return_value = {
        "user_id": "user-dur2",
        "user_email": None,
        "teams": ["team-dur2"],
        "user_role": "internal_user",
    }
    mock_prisma_client.db.litellm_usertable.upsert = AsyncMock(return_value=mock_user_response)
    mock_prisma_client.db.litellm_usertable.find_unique = AsyncMock(
        return_value=mock_user_response
    )
    mock_budget_response = MagicMock()
    mock_budget_response.budget_id = "budget-dur2"
    mock_prisma_client.db.litellm_budgettable.create = AsyncMock(
        return_value=mock_budget_response
    )
    mock_team_membership_response = MagicMock()
    mock_team_membership_response.model_dump.return_value = {
        "team_id": "team-dur2",
        "user_id": "user-dur2",
        "budget_id": "budget-dur2",
        "litellm_budget_table": None,
    }
    mock_prisma_client.db.litellm_teammembership.upsert = AsyncMock(
        return_value=mock_team_membership_response
    )

    _, result_team_membership = await add_new_member(
        new_member=new_member,
        max_budget_in_team=None,
        prisma_client=mock_prisma_client,
        team_id="team-dur2",
        user_api_key_dict=user_api_key_dict,
        litellm_proxy_admin_name="test_admin",
        default_team_budget_id=None,
        budget_duration="7d",
    )

    mock_prisma_client.db.litellm_budgettable.create.assert_called_once()
    budget_data = mock_prisma_client.db.litellm_budgettable.create.call_args.kwargs[
        "data"
    ]
    assert budget_data["budget_duration"] == "7d"
    assert budget_data["budget_reset_at"] > datetime.now(timezone.utc)
    assert result_team_membership is not None
    assert result_team_membership.budget_id == "budget-dur2"


@pytest.mark.asyncio
async def test_add_new_member_with_user_email_links_default_budget():
    from litellm.proxy._types import LitellmUserRoles

    test_user_email = "test@example.com"
    test_team_id = "test_team_456"
    test_default_budget_id = "default_budget_789"
    test_admin_name = "test_admin"

    new_member = Member(user_email=test_user_email, role="user")

    user_api_key_dict = UserAPIKeyAuth(
        user_id="admin_user", user_role=LitellmUserRoles.PROXY_ADMIN
    )

    mock_prisma_client = AsyncMock()

    mock_prisma_client.get_data = AsyncMock(return_value=[])

    mock_user_response = MagicMock()
    mock_user_response.model_dump.return_value = {
        "user_id": "generated_user_id",
        "user_email": test_user_email,
        "teams": [test_team_id],
        "user_role": "internal_user",
    }
    mock_prisma_client.insert_data = AsyncMock(return_value=mock_user_response)

    mock_default_budget_row = MagicMock()
    mock_default_budget_row.budget_id = test_default_budget_id
    mock_default_budget_row.model_dump.return_value = {"budget_id": test_default_budget_id}
    mock_prisma_client.db.litellm_budgettable.find_unique = AsyncMock(
        return_value=mock_default_budget_row
    )
    mock_prisma_client.db.litellm_budgettable.create = AsyncMock()

    mock_team_membership_response = MagicMock()
    mock_team_membership_response.model_dump.return_value = {
        "team_id": test_team_id,
        "user_id": "generated_user_id",
        "budget_id": test_default_budget_id,
        "litellm_budget_table": None,
    }
    mock_prisma_client.db.litellm_teammembership.upsert = AsyncMock(
        return_value=mock_team_membership_response
    )

    result_user, result_team_membership = await add_new_member(
        new_member=new_member,
        max_budget_in_team=None,
        prisma_client=mock_prisma_client,
        team_id=test_team_id,
        user_api_key_dict=user_api_key_dict,
        litellm_proxy_admin_name=test_admin_name,
        default_team_budget_id=test_default_budget_id,
    )

    assert result_user is not None
    assert result_user.user_email == test_user_email

    assert result_team_membership is not None
    assert result_team_membership.budget_id == test_default_budget_id

    mock_prisma_client.get_data.assert_called_once_with(
        key_val={"user_email": test_user_email},
        table_name="user",
        query_type="find_all",
    )

    mock_prisma_client.insert_data.assert_called_once()
    insert_call_args = mock_prisma_client.insert_data.call_args
    insert_data = insert_call_args.kwargs["data"]
    assert insert_data["user_email"] == test_user_email
    assert insert_data["teams"] == [test_team_id]

    mock_prisma_client.db.litellm_budgettable.find_unique.assert_called_once_with(
        where={"budget_id": test_default_budget_id}
    )
    mock_prisma_client.db.litellm_budgettable.create.assert_not_called()


def _as_stored(data: Mapping[str, object]) -> dict[str, object]:
    return {k: json.loads(v) if k == "model_max_budget" and isinstance(v, str) else v for k, v in data.items()}


class _FakeBudgetTable:
    def __init__(self) -> None:
        self.rows: dict[str, dict[str, object]] = {}

    def _record(self, budget_id: str) -> LiteLLM_BudgetTable:
        row: Final = self.rows[budget_id]
        return LiteLLM_BudgetTable(**{k: v for k, v in row.items() if k in LiteLLM_BudgetTable.model_fields})

    async def create(
        self, *, data: Mapping[str, object], include: Mapping[str, bool] | None = None
    ) -> LiteLLM_BudgetTable:
        budget_id: Final = str(data.get("budget_id") or uuid.uuid4())
        self.rows[budget_id] = {**_as_stored(data), "budget_id": budget_id}
        return self._record(budget_id)

    async def find_unique(self, *, where: Mapping[str, str]) -> LiteLLM_BudgetTable | None:
        return self._record(where["budget_id"]) if where["budget_id"] in self.rows else None

    async def update(self, *, where: Mapping[str, str], data: Mapping[str, object]) -> LiteLLM_BudgetTable:
        self.rows[where["budget_id"]] = {**self.rows[where["budget_id"]], **_as_stored(data)}
        return self._record(where["budget_id"])


class _FakeMembershipTable:
    def __init__(self, budgets: _FakeBudgetTable) -> None:
        self.budgets: Final = budgets
        self.budget_ids: dict[tuple[str, str], str | None] = {}

    def membership(self, team_id: str, user_id: str) -> LiteLLM_TeamMembership:
        budget_id: Final = self.budget_ids[(team_id, user_id)]
        return LiteLLM_TeamMembership(
            user_id=user_id,
            team_id=team_id,
            budget_id=budget_id,
            litellm_budget_table=self.budgets._record(budget_id) if budget_id is not None else None,
        )

    @staticmethod
    def _linked_budget_id(row: Mapping[str, object]) -> str | None:
        budget_id: Final = row.get("budget_id")
        if isinstance(budget_id, str):
            return budget_id
        connect: Final = row.get("litellm_budget_table")
        if isinstance(connect, dict):
            return connect["connect"]["budget_id"]
        return None

    async def upsert(
        self,
        *,
        where: Mapping[str, Mapping[str, str]],
        data: Mapping[str, Mapping[str, object]],
        include: Mapping[str, bool] | None = None,
    ) -> LiteLLM_TeamMembership:
        key: Final = where["user_id_team_id"]
        membership_key: Final = (key["team_id"], key["user_id"])
        if membership_key not in self.budget_ids:
            self.budget_ids[membership_key] = self._linked_budget_id(data["create"])
        elif "litellm_budget_table" in data["update"]:
            self.budget_ids[membership_key] = self._linked_budget_id(data["update"])
        return self.membership(*membership_key)


class _FakeUserTable:
    async def upsert(self, *, where: Mapping[str, str], data: Mapping[str, Mapping[str, object]]) -> LiteLLM_UserTable:
        return LiteLLM_UserTable(user_id=where["user_id"], teams=list(data["create"].get("teams", [])))

    async def update_many(self, *, where: Mapping[str, object], data: Mapping[str, object]) -> int:
        return 1


class _FakeDb:
    def __init__(self) -> None:
        self.litellm_budgettable: Final = _FakeBudgetTable()
        self.litellm_teammembership: Final = _FakeMembershipTable(self.litellm_budgettable)
        self.litellm_usertable: Final = _FakeUserTable()
        self.litellm_customermembertable: Final = SimpleNamespace(find_many=AsyncMock(return_value=[]))
        self.litellm_customerteamtable: Final = SimpleNamespace(find_many=AsyncMock(return_value=[]))
        self.litellm_customerorganizationtable: Final = SimpleNamespace(find_many=AsyncMock(return_value=[]))


@pytest.mark.asyncio
async def test_team_update_reaches_inherited_members_but_not_overridden_ones():
    from litellm.proxy._types import LitellmUserRoles
    from litellm.proxy.auth.auth_checks import _check_team_member_budget
    from litellm.proxy.management_endpoints.common_utils import upsert_budget_and_membership
    from litellm.proxy.management_endpoints.team_endpoints import TeamMemberBudgetHandler
    from litellm.proxy.utils import ProxyLogging

    db: Final = _FakeDb()
    prisma_client: Final = MagicMock()
    prisma_client.db = db
    prisma_client.writer_db.tx.return_value.__aenter__.return_value = SimpleNamespace(
        litellm_budgettable=db.litellm_budgettable, query_raw=AsyncMock(return_value=[])
    )
    admin: Final = UserAPIKeyAuth(user_id="admin_user", user_role=LitellmUserRoles.PROXY_ADMIN)
    team_id: Final = "team-shared-default"
    default_budget: Final = await db.litellm_budgettable.create(data={"budget_id": "team-default", "max_budget": 100.0})
    team: Final = LiteLLM_TeamTable(team_id=team_id, metadata={"team_member_budget_id": default_budget.budget_id})

    for user_id in ("inherits", "overridden"):
        await add_new_member(
            new_member=Member(user_id=user_id, role="user"),
            max_budget_in_team=None,
            prisma_client=prisma_client,
            team_id=team_id,
            user_api_key_dict=admin,
            litellm_proxy_admin_name="admin",
            default_team_budget_id=default_budget.budget_id,
        )

    await upsert_budget_and_membership(
        db,
        team_id=team_id,
        user_id="overridden",
        existing_budget_id=default_budget.budget_id,
        user_api_key_dict=admin,
        budget_patch={"max_budget": 50.0},
        team_default_budget_id=default_budget.budget_id,
    )
    assert db.litellm_teammembership.membership(team_id, "inherits").budget_id == default_budget.budget_id
    assert db.litellm_teammembership.membership(team_id, "overridden").budget_id != default_budget.budget_id
    assert db.litellm_budgettable.rows[default_budget.budget_id]["max_budget"] == 100.0

    with patch(  # test-quality-ok: update_budget reads this module global; no dependency injection seam exists
        "litellm.proxy.proxy_server.prisma_client", prisma_client
    ):
        await TeamMemberBudgetHandler.upsert_team_member_budget_table(
            team_table=team,
            user_api_key_dict=admin,
            updated_kv={},
            team_member_budget=1.0,
        )

    async def spend_from_membership(counter_key: str, fallback_spend: float, max_budget: float | None = None) -> float:
        return fallback_spend

    async def check(user_id: str, spend: float) -> None:
        membership: Final = db.litellm_teammembership.membership(team_id, user_id).model_copy(update={"spend": spend})
        with patch(  # test-quality-ok: production auth reads this module global; no dependency injection seam exists
            "litellm.proxy.proxy_server.get_current_spend", spend_from_membership
        ):
            await _check_team_member_budget(
                team_object=team,
                user_object=LiteLLM_UserTable(user_id=user_id),
                valid_token=UserAPIKeyAuth(token="tok", user_id=user_id, team_id=team_id),
                prisma_client=prisma_client,
                user_api_key_cache=MagicMock(),
                proxy_logging_obj=ProxyLogging(user_api_key_cache=None),
                team_membership=membership,
                team_membership_loaded=True,
            )

    with pytest.raises(litellm.BudgetExceededError) as exc_info:
        await check("inherits", spend=2.0)
    assert exc_info.value.max_budget == 1.0
    await check("overridden", spend=2.0)
    with pytest.raises(litellm.BudgetExceededError) as exc_info:
        await check("overridden", spend=60.0)
    assert exc_info.value.max_budget == 50.0


@pytest.mark.asyncio
async def test_attach_object_permission_to_dict_with_object_permission_id():
    """
    Test that attach_object_permission_to_dict correctly attaches object_permission
    when object_permission_id is present and found in database.
    """
    from litellm.proxy.management_helpers.object_permission_utils import (
        attach_object_permission_to_dict,
    )

    # Setup test data
    test_object_permission_id = "test_perm_123"
    test_data_dict = {
        "user_id": "test_user_456",
        "object_permission_id": test_object_permission_id,
        "other_field": "other_value",
    }

    expected_object_permission = {
        "object_permission_id": test_object_permission_id,
        "vector_stores": ["store1", "store2"],
        "assistants": ["assistant1"],
        "models": ["gpt-4", "claude-3"],
    }

    # Mock the prisma client
    mock_prisma_client = AsyncMock()

    # Mock the object permission response
    mock_object_permission = MagicMock()
    mock_object_permission.model_dump.return_value = expected_object_permission

    # Mock the database query
    mock_prisma_client.db.litellm_objectpermissiontable.find_unique = AsyncMock(
        return_value=mock_object_permission
    )

    # Call the function
    result = await attach_object_permission_to_dict(
        data_dict=test_data_dict, prisma_client=mock_prisma_client
    )

    # Verify the result
    assert result is not None
    assert result["user_id"] == "test_user_456"
    assert result["object_permission_id"] == test_object_permission_id
    assert result["other_field"] == "other_value"
    assert result["object_permission"] == expected_object_permission

    # Verify the database query was called correctly
    mock_prisma_client.db.litellm_objectpermissiontable.find_unique.assert_called_once_with(
        where={"object_permission_id": test_object_permission_id}
    )


@pytest.mark.asyncio
async def test_attach_object_permission_to_dict_without_object_permission_id():
    """
    Test that attach_object_permission_to_dict returns the original dict unchanged
    when object_permission_id is not present.
    """
    from litellm.proxy.management_helpers.object_permission_utils import (
        attach_object_permission_to_dict,
    )

    # Setup test data without object_permission_id
    test_data_dict = {"user_id": "test_user_456", "other_field": "other_value"}

    # Mock the prisma client
    mock_prisma_client = AsyncMock()

    # Call the function
    result = await attach_object_permission_to_dict(
        data_dict=test_data_dict, prisma_client=mock_prisma_client
    )

    # Verify the result is unchanged
    assert result == test_data_dict
    assert "object_permission" not in result

    # Verify no database query was made
    mock_prisma_client.db.litellm_objectpermissiontable.find_unique.assert_not_called()


@pytest.mark.asyncio
async def test_attach_object_permission_to_dict_object_permission_not_found():
    """
    Test that attach_object_permission_to_dict returns the original dict unchanged
    when object_permission_id is present but not found in database.
    """
    from litellm.proxy.management_helpers.object_permission_utils import (
        attach_object_permission_to_dict,
    )

    # Setup test data
    test_object_permission_id = "test_perm_123"
    test_data_dict = {
        "user_id": "test_user_456",
        "object_permission_id": test_object_permission_id,
        "other_field": "other_value",
    }

    # Mock the prisma client
    mock_prisma_client = AsyncMock()

    # Mock the database query to return None (not found)
    mock_prisma_client.db.litellm_objectpermissiontable.find_unique = AsyncMock(
        return_value=None
    )

    # Call the function
    result = await attach_object_permission_to_dict(
        data_dict=test_data_dict, prisma_client=mock_prisma_client
    )

    # Verify the result is unchanged
    assert result == test_data_dict
    assert "object_permission" not in result

    # Verify the database query was called
    mock_prisma_client.db.litellm_objectpermissiontable.find_unique.assert_called_once_with(
        where={"object_permission_id": test_object_permission_id}
    )


@pytest.mark.asyncio
async def test_attach_object_permission_to_dict_with_dict_method():
    """
    Test that attach_object_permission_to_dict handles object permissions that use .dict() method
    instead of .model_dump() method.
    """
    from litellm.proxy.management_helpers.object_permission_utils import (
        attach_object_permission_to_dict,
    )

    # Setup test data
    test_object_permission_id = "test_perm_123"
    test_data_dict = {
        "user_id": "test_user_456",
        "object_permission_id": test_object_permission_id,
        "other_field": "other_value",
    }

    expected_object_permission = {
        "object_permission_id": test_object_permission_id,
        "vector_stores": ["store1"],
        "assistants": [],
    }

    # Mock the prisma client
    mock_prisma_client = AsyncMock()

    # Mock the object permission response that uses .dict() method
    mock_object_permission = MagicMock()
    mock_object_permission.model_dump.side_effect = AttributeError(
        "No model_dump method"
    )
    mock_object_permission.dict.return_value = expected_object_permission

    # Mock the database query
    mock_prisma_client.db.litellm_objectpermissiontable.find_unique = AsyncMock(
        return_value=mock_object_permission
    )

    # Call the function
    result = await attach_object_permission_to_dict(
        data_dict=test_data_dict, prisma_client=mock_prisma_client
    )

    # Verify the result
    assert result is not None
    assert result["object_permission"] == expected_object_permission

    # Verify both methods were attempted
    mock_object_permission.model_dump.assert_called_once()
    mock_object_permission.dict.assert_called_once()


@pytest.mark.asyncio
async def test_attach_object_permission_to_dict_with_none_prisma_client():
    """
    Test that attach_object_permission_to_dict raises ValueError when prisma_client is None.
    """
    from litellm.proxy.management_helpers.object_permission_utils import (
        attach_object_permission_to_dict,
    )

    # Setup test data
    test_data_dict = {
        "user_id": "test_user_456",
        "object_permission_id": "test_perm_123",
    }

    # Call the function with None prisma_client
    with pytest.raises(ValueError, match="Prisma client not found"):
        await attach_object_permission_to_dict(
            data_dict=test_data_dict, prisma_client=None  # type: ignore
        )


@pytest.mark.asyncio
async def test_attach_object_permission_to_dict_with_empty_dict():
    """
    Test that attach_object_permission_to_dict handles empty dictionaries correctly.
    """
    from litellm.proxy.management_helpers.object_permission_utils import (
        attach_object_permission_to_dict,
    )

    # Setup empty test data
    test_data_dict = {}

    # Mock the prisma client
    mock_prisma_client = AsyncMock()

    # Call the function
    result = await attach_object_permission_to_dict(
        data_dict=test_data_dict, prisma_client=mock_prisma_client
    )

    # Verify the result is unchanged
    assert result == {}
    assert "object_permission" not in result

    # Verify no database query was made
    mock_prisma_client.db.litellm_objectpermissiontable.find_unique.assert_not_called()


@pytest.mark.asyncio
async def test_attach_object_permission_to_dict_with_none_object_permission_id():
    """
    Test that attach_object_permission_to_dict handles None object_permission_id correctly.
    """
    from litellm.proxy.management_helpers.object_permission_utils import (
        attach_object_permission_to_dict,
    )

    # Setup test data with None object_permission_id
    test_data_dict = {
        "user_id": "test_user_456",
        "object_permission_id": None,
        "other_field": "other_value",
    }

    # Mock the prisma client
    mock_prisma_client = AsyncMock()

    # Call the function
    result = await attach_object_permission_to_dict(
        data_dict=test_data_dict, prisma_client=mock_prisma_client
    )

    # Verify the result is unchanged
    assert result == test_data_dict
    assert "object_permission" not in result

    # Verify no database query was made
    mock_prisma_client.db.litellm_objectpermissiontable.find_unique.assert_not_called()


@pytest.mark.asyncio
async def test_add_new_member_appends_team_only_if_absent_for_existing_user():
    """Adding an existing user to a team must append the team id only if it is
    not already present.

    add_new_member is the single writer of user.teams for every team add
    (/team/member_add, /user/new, SSO, SCIM). An unconditional append let
    repeated or concurrent adds accumulate duplicate team ids in user.teams,
    which also breaks auth logic that keys off the number of teams a user
    belongs to. The append must go through a filtered update that no-ops when
    the team is already present, and it must not fall through to creating a new
    user row for a user that already exists.
    """
    from litellm.proxy._types import LitellmUserRoles

    new_member = Member(user_id="existing-user", role="user")
    user_api_key_dict = UserAPIKeyAuth(
        user_id="admin_user", user_role=LitellmUserRoles.PROXY_ADMIN
    )

    mock_prisma_client = AsyncMock()

    mock_user_after = MagicMock()
    mock_user_after.model_dump.return_value = {
        "user_id": "existing-user",
        "user_email": None,
        "teams": ["team-1"],
        "user_role": "internal_user",
    }
    mock_prisma_client.db.litellm_usertable.upsert = AsyncMock(return_value=mock_user_after)
    mock_prisma_client.db.litellm_usertable.update_many = AsyncMock()
    mock_prisma_client.db.litellm_budgettable.find_unique = AsyncMock(return_value=None)
    mock_membership = MagicMock()
    mock_membership.model_dump.return_value = {
        "team_id": "team-1",
        "user_id": "existing-user",
        "budget_id": None,
        "litellm_budget_table": None,
    }
    mock_prisma_client.db.litellm_teammembership.upsert = AsyncMock(return_value=mock_membership)

    result_user, _ = await add_new_member(
        new_member=new_member,
        max_budget_in_team=None,
        prisma_client=mock_prisma_client,
        team_id="team-1",
        user_api_key_dict=user_api_key_dict,
        litellm_proxy_admin_name="admin",
    )

    assert result_user is not None
    assert result_user.user_id == "existing-user"

    # the append must be a filtered, idempotent update keyed off the team id, so
    # a repeated or concurrent add of a team the user already has is a no-op
    mock_prisma_client.db.litellm_usertable.update_many.assert_called_once()
    where = mock_prisma_client.db.litellm_usertable.update_many.call_args.kwargs["where"]
    assert where["user_id"] == "existing-user"
    assert where["NOT"] == {"teams": {"has": "team-1"}}
    data = mock_prisma_client.db.litellm_usertable.update_many.call_args.kwargs["data"]
    assert data == {"teams": {"push": ["team-1"]}}

    # upsert (not an unconditional teams push) is what ensures the row exists, so
    # its update branch must not carry a teams push that would duplicate
    mock_prisma_client.db.litellm_usertable.upsert.assert_called_once()
    upsert_update = mock_prisma_client.db.litellm_usertable.upsert.call_args.kwargs["data"]["update"]
    assert "teams" not in upsert_update


@pytest.mark.asyncio
async def test_add_new_member_creates_missing_user_atomically_via_upsert():
    """A brand-new user added to a team must be created via an atomic upsert, not
    a separate existence check followed by create.

    Concurrent provisioning of the same new user (which SCIM group reconciles do)
    would race a check-then-create into a duplicate-key failure. The upsert seeds
    teams on create, and the filtered append is a no-op because the team is
    already present on the freshly created row.

    Calling upsert is not on its own enough to be atomic: Prisma only compiles it
    down to a single INSERT ... ON CONFLICT when the update branch is non-empty,
    and otherwise emits SELECT-then-INSERT, which loses the race. That is how
    parallel /team/new calls naming the same new member started returning 500
    "Unique constraint failed on the fields: (user_id)", so the shape of both
    branches is pinned here.
    """
    from litellm.proxy._types import LitellmUserRoles

    new_member = Member(user_id="brand-new-user", role="user")
    user_api_key_dict = UserAPIKeyAuth(
        user_id="admin_user", user_role=LitellmUserRoles.PROXY_ADMIN
    )

    mock_prisma_client = AsyncMock()

    mock_created = MagicMock()
    mock_created.model_dump.return_value = {
        "user_id": "brand-new-user",
        "user_email": None,
        "teams": ["team-1"],
        "user_role": "internal_user",
    }
    mock_prisma_client.db.litellm_usertable.upsert = AsyncMock(return_value=mock_created)
    mock_prisma_client.db.litellm_usertable.update_many = AsyncMock()
    mock_prisma_client.db.litellm_usertable.create = AsyncMock()
    mock_prisma_client.db.litellm_budgettable.find_unique = AsyncMock(return_value=None)
    mock_membership = MagicMock()
    mock_membership.model_dump.return_value = {
        "team_id": "team-1",
        "user_id": "brand-new-user",
        "budget_id": None,
        "litellm_budget_table": None,
    }
    mock_prisma_client.db.litellm_teammembership.upsert = AsyncMock(return_value=mock_membership)

    result_user, _ = await add_new_member(
        new_member=new_member,
        max_budget_in_team=None,
        prisma_client=mock_prisma_client,
        team_id="team-1",
        user_api_key_dict=user_api_key_dict,
        litellm_proxy_admin_name="admin",
    )

    assert result_user is not None
    assert result_user.user_id == "brand-new-user"

    # existence is established by an atomic upsert (create-or-update), never a
    # non-atomic standalone create that could race under concurrent provisioning
    mock_prisma_client.db.litellm_usertable.upsert.assert_called_once()
    mock_prisma_client.db.litellm_usertable.create.assert_not_called()
    upsert_data = mock_prisma_client.db.litellm_usertable.upsert.call_args.kwargs["data"]
    assert upsert_data["create"]["teams"] == ["team-1"]
    assert upsert_data["update"], "empty update branch degrades the upsert to a racy SELECT-then-INSERT"
    assert "teams" not in upsert_data["update"]


def _member_write_tx() -> MagicMock:
    tx = MagicMock()
    created_user = MagicMock()
    created_user.user_id = "pool-user"
    created_user.model_dump.return_value = {
        "user_id": "pool-user",
        "user_email": "pool@example.com",
        "teams": ["team-pool"],
        "user_role": "internal_user",
    }
    created_budget = MagicMock()
    created_budget.budget_id = "budget-pool"
    membership = MagicMock()
    membership.model_dump.return_value = {
        "team_id": "team-pool",
        "user_id": "pool-user",
        "budget_id": "budget-pool",
        "litellm_budget_table": None,
    }
    tx.litellm_usertable.upsert = AsyncMock(return_value=created_user)
    tx.litellm_usertable.create = AsyncMock(return_value=created_user)
    tx.litellm_usertable.update_many = AsyncMock()
    tx.litellm_usertable.find_many = AsyncMock(return_value=[])
    tx.litellm_budgettable.find_unique = AsyncMock(return_value=None)
    tx.litellm_budgettable.create = AsyncMock(return_value=created_budget)
    tx.litellm_teammembership.upsert = AsyncMock(return_value=membership)
    return tx


@pytest.mark.parametrize(
    "new_member",
    [
        Member(user_id="pool-user", role="user"),
        Member(user_email="pool@example.com", role="user"),
    ],
    ids=["by_user_id", "by_user_email"],
)
@pytest.mark.asyncio
async def test_add_new_member_runs_every_write_on_the_caller_transaction(new_member):
    """
    Regression pin against exhausting the connection pool with advisory-lock waiters.

    /team/member_add calls this while holding the team's advisory lock inside a transaction,
    so it already owns a pooled connection. Any query issued on the regular client here needs
    a second one, and enough concurrent adds for one team leave every connection parked on the
    lock while the holder waits for a free one, so nothing ever commits or releases the lock.
    Given a transaction, every read and write has to go through it.
    """
    from litellm.proxy._types import LitellmUserRoles

    tx = _member_write_tx()
    prisma_client = AsyncMock()

    result_user, result_membership = await add_new_member(
        new_member=new_member,
        max_budget_in_team=50.0,
        prisma_client=prisma_client,
        team_id="team-pool",
        user_api_key_dict=UserAPIKeyAuth(
            user_id="admin_user", user_role=LitellmUserRoles.PROXY_ADMIN
        ),
        litellm_proxy_admin_name="admin",
        tx=tx,
    )

    assert result_user.user_id == "pool-user"
    assert result_membership is not None
    assert result_membership.budget_id == "budget-pool"

    assert tx.litellm_budgettable.create.await_count == 1
    assert tx.litellm_teammembership.upsert.await_count == 1
    assert tx.litellm_usertable.upsert.await_count + tx.litellm_usertable.create.await_count == 1

    prisma_client.db.assert_not_called()
    prisma_client.get_data.assert_not_awaited()
    prisma_client.insert_data.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "new_member",
    (Member(user_id="windows-user", role="user"), Member(user_email="windows@example.com", role="user")),
    ids=("by_user_id", "by_email"),
)
async def test_add_new_member_gives_a_new_user_the_default_budget_windows(new_member: Member, monkeypatch):
    from litellm.proxy._types import LitellmUserRoles

    monkeypatch.setattr(
        litellm,
        "default_internal_user_params",
        {"budget_limits": [{"budget_duration": "1h", "max_budget": 5.0}, {"budget_duration": "30d", "max_budget": 100.0}]},
    )
    created_row: Final = MagicMock()
    created_row.model_dump.return_value = {"user_id": "windows-user", "user_role": "internal_user"}
    membership_row: Final = MagicMock()
    membership_row.model_dump.return_value = {"team_id": "team-w", "user_id": "windows-user", "budget_id": None}
    prisma_client: Final = AsyncMock()
    prisma_client.db.litellm_usertable.upsert = AsyncMock(return_value=created_row)
    prisma_client.db.litellm_usertable.find_unique = AsyncMock(return_value=created_row)
    prisma_client.db.litellm_teammembership.upsert = AsyncMock(return_value=membership_row)
    prisma_client.get_data = AsyncMock(return_value=[])
    prisma_client.insert_data = AsyncMock(return_value=created_row)
    resets_before_call: Final = {duration: get_budget_reset_time(duration) for duration in ("1h", "30d")}

    await add_new_member(
        new_member=new_member,
        max_budget_in_team=None,
        prisma_client=prisma_client,
        team_id="team-w",
        user_api_key_dict=UserAPIKeyAuth(user_id="admin_user", user_role=LitellmUserRoles.PROXY_ADMIN),
        litellm_proxy_admin_name="test_admin",
    )

    written_rows: Final = (
        *(call.kwargs["data"]["create"] for call in prisma_client.db.litellm_usertable.upsert.call_args_list),
        *(call.kwargs["data"] for call in prisma_client.insert_data.call_args_list),
    )
    resets_after_call: Final = {duration: get_budget_reset_time(duration) for duration in ("1h", "30d")}
    assert len(written_rows) == 1
    windows: Final = json.loads(written_rows[0]["budget_limits"])
    assert [(window["budget_duration"], window["max_budget"]) for window in windows] == [("1h", 5.0), ("30d", 100.0)]
    assert all(
        datetime.fromisoformat(window["reset_at"])
        in (resets_before_call[window["budget_duration"]], resets_after_call[window["budget_duration"]])
        for window in windows
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "model_max_budget",
    [{"openai/gpt-4o-mini": {"max_budget": 1.0, "budget_duration": "1d"}}, None],
    ids=["model-keyed-dict", "none"],
)
async def test_clone_team_default_budget_writes_model_max_budget_as_json_text(
    model_max_budget: Mapping[str, object] | None,
) -> None:
    """model_max_budget uses keys like openai/gpt-4o-mini, which aren't GraphQL names, so it goes in as JSON text."""
    from litellm.proxy.management_helpers.utils import _clone_team_default_budget_for_member

    budget_table: Final = MagicMock()
    budget_table.find_unique = AsyncMock(
        return_value=LiteLLM_BudgetTable(budget_id="default", max_budget=5.0, model_max_budget=model_max_budget)
    )
    budget_table.create = AsyncMock(return_value=SimpleNamespace(budget_id="clone"))

    budget_id: Final = await _clone_team_default_budget_for_member(
        prisma_client=MagicMock(),
        default_team_budget_id="default",
        user_api_key_dict=UserAPIKeyAuth(user_id="admin"),
        litellm_proxy_admin_name="admin",
        tx=SimpleNamespace(litellm_budgettable=budget_table),
    )

    assert budget_id == "clone"
    written: Final = budget_table.create.await_args.kwargs["data"]
    if model_max_budget is None:
        assert "model_max_budget" not in written
    else:
        assert written["model_max_budget"] == json.dumps(model_max_budget)
    assert written["max_budget"] == 5.0


async def _otel_span_request_data(monkeypatch: pytest.MonkeyPatch, body: Mapping[str, object]) -> object:
    from starlette.requests import Request

    from litellm.proxy import proxy_server
    from litellm.proxy._types import ManagementEndpointLoggingPayload
    from litellm.proxy.management_helpers import utils as mgmt_utils

    encoded: Final = json.dumps(body).encode()

    async def receive() -> dict[str, object]:
        return {"type": "http.request", "body": encoded, "more_body": False}

    http_request: Final = Request(
        {
            "type": "http",
            "method": "POST",
            "path": "/team/new",
            "query_string": b"",
            "headers": [(b"content-type", b"application/json")],
        },
        receive,
    )
    captured: Final[dict[str, object]] = {}

    class _FakeOtelLogger:
        async def async_management_endpoint_success_hook(
            self, logging_payload: ManagementEndpointLoggingPayload, parent_otel_span: object
        ) -> None:
            captured["request"] = logging_payload.request_data

    monkeypatch.setattr(proxy_server, "open_telemetry_logger", _FakeOtelLogger())
    monkeypatch.setattr(mgmt_utils, "is_otel_v2_enabled", lambda: False)

    await mgmt_utils._emit_management_endpoint_otel_span(
        func=lambda: None,
        kwargs={"http_request": http_request},
        parent_otel_span=object(),
        start_time=datetime.now(timezone.utc),
        end_time=datetime.now(timezone.utc),
        result={"team_id": "team-1"},
    )
    return captured["request"]


@pytest.mark.asyncio
async def test_management_otel_span_masks_team_secret_manager_settings_in_the_request(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.proxy.common_utils.callback_config_validation import CALLBACK_VARS_REDACTED

    sent_settings: Final = {"aws_secret_access_key": f"aws-secret-{uuid.uuid4().hex}", "aws_region_name": "us-west-2"}
    shown_settings: Final = {"aws_secret_access_key": CALLBACK_VARS_REDACTED, "aws_region_name": "us-west-2"}

    request_data: Final = await _otel_span_request_data(
        monkeypatch,
        {"team_alias": "qa-team", "metadata": {"secret_manager_settings": sent_settings}, "secret_manager_settings": sent_settings},
    )

    assert request_data == {
        "team_alias": "qa-team",
        "metadata": {"secret_manager_settings": shown_settings},
        "secret_manager_settings": shown_settings,
    }


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "leaf",
    [{"leaf": "kept"}, {"description": "rotate the secret_manager_settings keys monthly"}],
    ids=["no-mention", "text-naming-the-settings"],
)
async def test_management_otel_span_keeps_deep_request_bodies_without_secret_manager_settings(
    monkeypatch: pytest.MonkeyPatch, leaf: Mapping[str, object]
) -> None:
    def nested(levels: int) -> object:
        return leaf if levels == 0 else {f"level_{levels}": nested(levels - 1)}

    body: Final = {"key_alias": "qa-key", "metadata": nested(14)}

    assert await _otel_span_request_data(monkeypatch, body) == body


@pytest.mark.asyncio
async def test_management_otel_span_cuts_secret_manager_settings_nested_past_the_depth_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    vault_token: Final = f"vault-{uuid.uuid4().hex}"

    def nested(levels: int) -> object:
        if levels == 0:
            return {"secret_manager_settings": {"vault_token": vault_token}}
        return {f"level_{levels}": nested(levels - 1)}

    shown: Final = json.dumps(await _otel_span_request_data(monkeypatch, {"key_alias": "qa-key", "metadata": nested(12)}))

    assert vault_token not in shown
    assert '"key_alias": "qa-key"' in shown
