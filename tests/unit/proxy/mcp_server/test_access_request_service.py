from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Mapping
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from typing import TYPE_CHECKING, Final, NamedTuple, cast, override
from unittest.mock import AsyncMock

import pytest
from fastapi import HTTPException

from litellm.models.object_permission import LiteLLM_ObjectPermissionTable
from litellm.models.team import Member
from litellm.proxy._types import LitellmUserRoles, SpecialMCPServerName, SpecialMCPServerNames, UserAPIKeyAuth
from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache
from litellm.proxy.management_endpoints import team_endpoints
from litellm.proxy.mcp_server import access_request_service
from litellm.proxy.mcp_server.access_request_models import CreateMCPAccessRequestBody, ReviewMCPAccessRequestBody
from litellm.proxy.mcp_server.access_request_service import MCPAccessRequestService
from litellm.proxy.mcp_server.exceptions import MCPServerListError
from litellm.proxy.mcp_server.mcp_server_manager import MCPServerManager
from litellm.proxy.utils import PrismaClient, ProxyLogging
from litellm.types.mcp_server.mcp_server_manager import MCPServer
from litellm.types.mcp_server.tool_registry import MCPTool

if TYPE_CHECKING:
    from prisma.models import LiteLLM_MCPAccessRequest, LiteLLM_UserTable

STAMP: Final = datetime(2026, 1, 1, tzinfo=UTC)
MEMBER: Final = UserAPIKeyAuth(user_id="member", team_id="team", user_email="member@example.test")
TEAM_ADMIN: Final = UserAPIKeyAuth(user_id="team-admin", team_id="team")
OWNER: Final = UserAPIKeyAuth(user_id="owner", user_role=LitellmUserRoles.INTERNAL_USER)
ADMIN: Final = UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN)


def _row(**fields: object) -> LiteLLM_MCPAccessRequest:
    from prisma.models import LiteLLM_MCPAccessRequest

    return LiteLLM_MCPAccessRequest.model_validate(
        {
            "request_id": "request",
            "server_id": "search",
            "target_type": "team",
            "team_id": "team",
            "requested_by": "member",
            "status": "pending",
            "created_at": STAMP,
            "updated_at": STAMP,
            **fields,
        }
    )


class RequestTable:
    def __init__(self) -> None:
        self.rows: dict[str, LiteLLM_MCPAccessRequest] = {}
        self.enforce_pending_uniqueness = True
        self.history_queries: list[tuple[Mapping[str, str] | None, int | None]] = []

    async def create(self, data: Mapping[str, object]) -> LiteLLM_MCPAccessRequest:
        from prisma.errors import UniqueViolationError

        row: Final = _row(**data)
        if self.enforce_pending_uniqueness and any(
            item.status == "pending"
            and (item.target_type, item.target_user_id, item.team_id, item.server_id)
            == (row.target_type, row.target_user_id, row.team_id, row.server_id)
            for item in self.rows.values()
        ):
            raise UniqueViolationError({})
        self.rows[row.request_id] = row
        return row

    async def find_unique(self, where: Mapping[str, str]) -> LiteLLM_MCPAccessRequest | None:
        return self.rows.get(where["request_id"])

    async def find_first(self, where: Mapping[str, object]) -> LiteLLM_MCPAccessRequest | None:
        return next(iter(await self.find_many(where)), None)

    async def find_many(
        self, where: Mapping[str, object], order: Mapping[str, str] | None = None, take: int | None = None
    ) -> list[LiteLLM_MCPAccessRequest]:
        def matches(row: LiteLLM_MCPAccessRequest, query: Mapping[str, object]) -> bool:
            return all(
                any(matches(row, item) for item in cast(list[Mapping[str, object]], expected))
                if field == "OR"
                else all(matches(row, item) for item in cast(list[Mapping[str, object]], expected))
                if field == "AND"
                else getattr(row, field) in expected["in"]
                if isinstance(expected, dict)
                else getattr(row, field) == expected
                for field, expected in query.items()
            )

        self.history_queries.append((order, take))
        rows: Final = [row for row in self.rows.values() if matches(row, where)]
        ordered: Final = sorted(rows, key=lambda row: row.created_at, reverse=True) if order else rows
        return ordered[:take]

    async def update_many(self, where: Mapping[str, str], data: Mapping[str, object]) -> int:
        row: Final = self.rows[where["request_id"]]
        if row.status != where["status"]:
            return 0
        self.rows[row.request_id] = row.model_copy(update=data)
        return 1


class Database:
    def __init__(self) -> None:
        self.litellm_mcpaccessrequest = RequestTable()
        self.litellm_teamtable = SimpleNamespace(
            find_unique=AsyncMock(side_effect=self.find_team),
            find_many=AsyncMock(side_effect=self.find_teams),
            update=AsyncMock(side_effect=self.link_permission),
        )
        self.litellm_mcpservertable = SimpleNamespace(find_many=AsyncMock(return_value=[]))
        self.litellm_objectpermissiontable = SimpleNamespace(create=AsyncMock(side_effect=self.create_permission))
        self.litellm_usertable = SimpleNamespace(
            find_unique=AsyncMock(side_effect=self.find_user),
            update=AsyncMock(side_effect=self.link_user_permission),
        )
        self.permission: LiteLLM_ObjectPermissionTable | None = None
        self.permission_copies: dict[str, LiteLLM_ObjectPermissionTable] = {}
        self.key_permission_id: str | None = None
        self.user_permission_id: str | None = None
        self.team_permission_id: str | None = None
        self.team_roster: tuple[Member, ...] = (
            Member(user_id="member", role="user"),
            Member(user_id="team-admin", role="admin"),
        )
        self.committed = False

    @asynccontextmanager
    async def tx(self) -> AsyncIterator[Database]:
        self.committed = False
        rows: Final = self.litellm_mcpaccessrequest.rows.copy()
        permission: Final = self.permission
        permission_copies: Final = self.permission_copies.copy()
        user_permission_id: Final = self.user_permission_id
        team_permission_id: Final = self.team_permission_id
        try:
            yield self
        except Exception:
            self.litellm_mcpaccessrequest.rows, self.permission = rows, permission
            self.permission_copies = permission_copies
            self.user_permission_id, self.team_permission_id = user_permission_id, team_permission_id
            raise
        else:
            self.committed = True

    async def find_team(self, where: Mapping[str, str], include: Mapping[str, bool]) -> SimpleNamespace | None:
        if where["team_id"] != "team":
            return None
        permission: Final = self.find_permission(self.team_permission_id)
        return SimpleNamespace(
            team_id="team",
            object_permission_id=self.team_permission_id,
            model_dump=lambda: {
                "team_id": "team",
                "team_alias": "Platform",
                "object_permission": permission.model_dump() if permission is not None else None,
                "members_with_roles": self.team_roster,
                "admins": ["team-admin"],
                "members": ["member"],
            },
        )

    async def find_teams(self, where: Mapping[str, Mapping[str, list[str]]]) -> list[SimpleNamespace]:
        team: Final = await self.find_team({"team_id": "team"}, {})
        return [team] if team is not None and "team" in where["team_id"]["in"] else []

    async def find_user(
        self, where: Mapping[str, str], include: Mapping[str, bool] | None = None
    ) -> LiteLLM_UserTable | None:
        from prisma.models import LiteLLM_UserTable

        if where["user_id"] != "member":
            return None
        return LiteLLM_UserTable.model_construct(
            user_id="member",
            teams=["team"],
            user_email=MEMBER.user_email,
            object_permission_id=self.user_permission_id,
            object_permission=self.find_permission(self.user_permission_id),
        )

    async def link_permission(
        self, where: Mapping[str, str], data: Mapping[str, str], include: Mapping[str, bool]
    ) -> SimpleNamespace | None:
        self.team_permission_id = data["object_permission_id"]
        return await self.find_team(where, include)

    async def link_user_permission(self, where: Mapping[str, str], data: Mapping[str, str]) -> LiteLLM_UserTable | None:
        self.user_permission_id = data["object_permission_id"]
        return await self.find_user(where)

    async def create_permission(self, data: Mapping[str, object]) -> LiteLLM_ObjectPermissionTable:
        self.permission = LiteLLM_ObjectPermissionTable.model_validate({"object_permission_id": "permission", **data})
        return self.permission

    def find_permission(self, permission_id: str | None) -> LiteLLM_ObjectPermissionTable | None:
        if self.permission is not None and self.permission.object_permission_id == permission_id:
            return self.permission
        return self.permission_copies.get(permission_id) if permission_id is not None else None

    async def query_raw(self, statement: str, permission_id: str) -> list[dict[str, object]]:
        if "AS shared" in statement:
            shared: Final = (
                self.key_permission_id == permission_id
                or self.user_permission_id == self.team_permission_id == permission_id
            )
            return [{"shared": shared}]
        return [{}]

    async def execute_raw(self, statement: str, permission_id: str, value: str) -> int:
        permission: Final = self.find_permission(permission_id)
        assert permission is not None
        if statement.lstrip().startswith("INSERT INTO"):
            self.permission_copies[value] = permission.model_copy(update={"object_permission_id": value})
            return 1
        current: Final = permission.mcp_servers or []
        replaces_denied_scope: Final = """WHEN 'no-mcp-servers' = ANY("mcp_servers") THEN ARRAY[$2]""" in statement
        servers: Final = (
            [value]
            if replaces_denied_scope and SpecialMCPServerNames.no_mcp_servers.value in current
            else current
            if value in current
            else [*current, value]
        )
        updated: Final = permission.model_copy(update={"mcp_servers": servers})
        if permission_id in self.permission_copies:
            self.permission_copies[permission_id] = updated
        else:
            self.permission = updated
        return 1


class CatalogManager(MCPServerManager):
    tool_names: tuple[str, ...] | None = ()
    probe_calls = 0
    probes_in_flight = 0
    peak_probes_in_flight = 0

    @override
    async def get_tools_from_server(self, server: MCPServer, *args: object, **kwargs: object) -> list[MCPTool]:
        self.probe_calls += 1
        self.probes_in_flight += 1
        self.peak_probes_in_flight = max(self.peak_probes_in_flight, self.probes_in_flight)
        try:
            await asyncio.sleep(0)
        finally:
            self.probes_in_flight -= 1
        if self.tool_names is None:
            raise MCPServerListError(ConnectionError("Upstream is unavailable"), server.name)
        return [
            MCPTool(name=name, description="", input_schema={}, handler=lambda: None, server_id=server.server_id)
            for name in self.tool_names
        ]


class Workflow(NamedTuple):
    service: MCPAccessRequestService
    client: PrismaClient
    db: Database
    manager: CatalogManager


@pytest.fixture
def workflow(monkeypatch: pytest.MonkeyPatch) -> Workflow:
    from litellm.proxy import proxy_server
    from litellm.proxy.mcp_server import mcp_server_manager

    manager: Final = CatalogManager()
    manager.registry = {
        "search": MCPServer(
            server_id="search",
            name="Search",
            transport="http",
            discoverable=True,
            created_by="creator",
            mcp_info={"owner": "owner", "description": "Internal indexing"},
            allowed_tools=["lookup"],
            url="https://upstream.example.test/private",
            static_headers={"X-Internal": "not for catalog"},
        ),
        "hidden": MCPServer(server_id="hidden", name="Hidden", transport="http"),
        "open": MCPServer(
            server_id="open",
            name="Open",
            transport="http",
            discoverable=True,
            allow_all_keys=True,
        ),
    }
    monkeypatch.setattr(proxy_server, "prisma_client", None)
    monkeypatch.setattr(mcp_server_manager, "global_mcp_server_manager", manager)
    db: Final = Database()
    return Workflow(MCPAccessRequestService(manager), cast(PrismaClient, SimpleNamespace(db=db)), db, manager)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("allowed_tools", "upstream_available", "expected_names"),
    [(None, True, ("find", "lookup", "read")), ([], True, ("find", "lookup", "read")), (None, False, ())],
)
async def test_catalog_lists_tool_names_on_a_cold_worker(
    workflow: Workflow, allowed_tools: list[str] | None, upstream_available: bool, expected_names: tuple[str, ...]
) -> None:
    service: Final = workflow.service
    client: Final = workflow.client
    server: Final = service.manager.registry["open"]
    server.url = "https://upstream.example.test/mcp"
    server.allow_all_keys = False
    server.allowed_tools = allowed_tools

    workflow.manager.tool_names = ("read", "lookup", "find") if upstream_available else None
    catalog: Final = await service.list_catalog(MEMBER, client, search="Open")
    assert [(item.access_status, item.tool_names) for item in catalog.servers] == [("not_granted", expected_names)]
    cached_catalog: Final = await service.list_catalog(MEMBER, client, search="Open")
    assert cached_catalog == catalog
    assert workflow.manager.probe_calls == 1


@pytest.mark.asyncio
async def test_catalog_bounds_concurrent_upstream_tool_probes(workflow: Workflow) -> None:
    cap: Final = 8
    probe_count: Final = 2 * cap
    workflow.manager.registry = {
        server_id: MCPServer(server_id=server_id, name=server_id, transport="http", discoverable=True)
        for server_id in (f"probe-{index}" for index in range(probe_count))
    }
    workflow.manager.tool_names = ("lookup",)

    catalog: Final = await workflow.service.list_catalog(MEMBER, workflow.client)

    assert catalog.total == workflow.manager.probe_calls == probe_count
    assert all(item.tool_names == ("lookup",) for item in catalog.servers)
    assert workflow.manager.peak_probes_in_flight == cap


@pytest.mark.asyncio
async def test_catalog_only_exposes_safe_opt_in_metadata_with_team_status(workflow: Workflow) -> None:
    service: Final = workflow.service
    client: Final = workflow.client
    db: Final = workflow.db
    await db.litellm_mcpaccessrequest.create({})
    result: Final = await service.list_catalog(MEMBER, client, team_id="team")
    assert result.team_id == "team"
    assert [entry.access_status for entry in result.servers] == ["granted", "pending"]
    assert result.servers[1].model_dump(mode="json") == {
        "server_id": "search",
        "server_name": "Search",
        "alias": None,
        "description": "Internal indexing",
        "owner": "creator",
        "tool_names": ["lookup"],
        "transport": "http",
        "auth_type": None,
        "access_status": "pending",
        "pending_request_id": "request",
        "personal_request_pending": False,
        "pending_request_team_ids": ["team"],
    }
    filtered: Final = await service.list_catalog(MEMBER, client, team_id="team", search="INDEXING", only_ungranted=True)
    assert filtered.servers == (result.servers[1],)


@pytest.mark.asyncio
async def test_default_catalog_includes_team_access_but_personal_requests_remain_independent(
    workflow: Workflow,
) -> None:
    service: Final = workflow.service
    client: Final = workflow.client
    db: Final = workflow.db
    db.team_permission_id = "permission"
    db.permission = LiteLLM_ObjectPermissionTable(object_permission_id="permission", mcp_servers=["search"])
    personal_key: Final = MEMBER.model_copy(update={"team_id": None})
    catalog: Final = await service.list_catalog(personal_key, client)
    assert {item.server_id: item.access_status for item in catalog.servers} == {"open": "granted", "search": "granted"}
    request: Final = await service.create_request(personal_key, client, CreateMCPAccessRequestBody(server_id="search"))
    assert request.target_user_id == personal_key.user_id


@pytest.mark.asyncio
async def test_default_catalog_includes_pending_team_requests(workflow: Workflow) -> None:
    service: Final = workflow.service
    client: Final = workflow.client
    request: Final = await service.create_request(
        TEAM_ADMIN, client, CreateMCPAccessRequestBody(server_id="search", team_id="team")
    )
    catalog: Final = await service.list_catalog(MEMBER, client, search="Search")
    assert [
        (item.access_status, item.pending_request_id, item.personal_request_pending, item.pending_request_team_ids)
        for item in catalog.servers
    ] == [("pending", request.request_id, False, ("team",))]


@pytest.mark.asyncio
async def test_catalog_prioritizes_denied_tools_over_the_allowlist(workflow: Workflow) -> None:
    service: Final = workflow.service
    client: Final = workflow.client
    server: Final = service.manager.registry["search"]
    server.allowed_tools = ["find", "lookup"]
    server.disallowed_tools = ["lookup"]
    catalog: Final = await service.list_catalog(MEMBER, client, search="Search")
    assert [item.tool_names for item in catalog.servers] == [("find",)]


@pytest.mark.asyncio
@pytest.mark.parametrize(("caller", "team_id"), [(MEMBER, None), (TEAM_ADMIN, "team")])
async def test_toolset_access_counts_as_already_granted(
    workflow: Workflow, monkeypatch: pytest.MonkeyPatch, caller: UserAPIKeyAuth, team_id: str | None
) -> None:
    from litellm.proxy import proxy_server

    service: Final = workflow.service
    client: Final = workflow.client
    db: Final = workflow.db
    db.permission = LiteLLM_ObjectPermissionTable(object_permission_id="permission", mcp_toolsets=["search-tools"])
    if team_id is None:
        db.user_permission_id = "permission"
    else:
        db.team_permission_id = "permission"
    monkeypatch.setattr(proxy_server, "prisma_client", client)
    monkeypatch.setattr(proxy_server, "should_load_db_object", lambda _: False)
    monkeypatch.setattr(
        proxy_server, "mcp_state_cache", SimpleNamespace(async_get_cache=AsyncMock(return_value={"search": ["lookup"]}))
    )
    body: Final = CreateMCPAccessRequestBody(server_id="search", team_id=team_id)
    with pytest.raises(HTTPException, match="already has access") as duplicate:
        await service.create_request(caller, client, body)
    assert duplicate.value.status_code == 409


@pytest.mark.asyncio
@pytest.mark.parametrize("has_partial_index", [True, False])
async def test_default_target_is_user_even_for_a_team_key(workflow: Workflow, has_partial_index: bool) -> None:
    service: Final = workflow.service
    client: Final = workflow.client
    db: Final = workflow.db
    db.litellm_mcpaccessrequest.enforce_pending_uniqueness = has_partial_index
    body: Final = CreateMCPAccessRequestBody(server_id="search", reason="Need lookup")
    request: Final = await service.create_request(MEMBER, client, body)
    assert (request.target_type, request.target_user_id, request.team_id, request.requested_by_email) == (
        "user",
        "member",
        None,
        "member@example.test",
    )
    assert (request.status, request.reason, request.can_review) == ("pending", "Need lookup", False)
    with pytest.raises(HTTPException, match="already pending") as duplicate:
        await service.create_request(MEMBER, client, body)
    assert duplicate.value.status_code == 409
    personal: Final = await service.list_catalog(MEMBER, client)
    team: Final = await service.list_catalog(MEMBER, client, team_id="team")
    assert personal.servers[1].pending_request_id == request.request_id
    assert personal.servers[1].personal_request_pending is True
    assert personal.servers[1].pending_request_team_ids == ()
    assert team.servers[1].access_status == "not_granted"


@pytest.mark.asyncio
async def test_team_admin_can_submit_independently_of_a_personal_request(workflow: Workflow) -> None:
    service: Final = workflow.service
    client: Final = workflow.client
    await service.create_request(MEMBER, client, CreateMCPAccessRequestBody(server_id="search"))
    body: Final = CreateMCPAccessRequestBody(server_id="search", team_id="team")
    request: Final = await service.create_request(TEAM_ADMIN, client, body)
    assert (request.target_type, request.target_user_id, request.team_id, request.team_alias) == (
        "team",
        None,
        "team",
        "Platform",
    )
    with pytest.raises(HTTPException, match="already pending") as duplicate:
        await service.create_request(TEAM_ADMIN, client, body)
    assert duplicate.value.status_code == 409
    catalog: Final = await service.list_catalog(MEMBER, client, search="Search")
    assert [(item.personal_request_pending, item.pending_request_team_ids) for item in catalog.servers] == [
        (True, ("team",))
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("caller", "team", "server", "code"),
    [
        (OWNER, None, "search", 400),
        (UserAPIKeyAuth(), None, "search", 400),
        (OWNER, "team", "search", 403),
        (MEMBER, "team", "search", 403),
        (ADMIN, "unknown", "search", 404),
        (MEMBER, None, "unknown", 404),
        (MEMBER, None, "hidden", 404),
        (MEMBER, None, "open", 409),
    ],
)
async def test_request_rejects_invalid_or_already_granted_targets(
    workflow: Workflow, caller: UserAPIKeyAuth, team: str | None, server: str, code: int
) -> None:
    service: Final = workflow.service
    client: Final = workflow.client
    with pytest.raises(HTTPException) as error:
        await service.create_request(caller, client, CreateMCPAccessRequestBody(server_id=server, team_id=team))
    assert error.value.status_code == code


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("caller", "ids", "reviewable"),
    [
        (MEMBER, {"own", "team"}, set()),
        (OWNER, {"owned", "own"}, {"owned"}),
        (ADMIN, {"owned", "own", "team", "unrelated"}, {"owned", "team", "unrelated"}),
        (UserAPIKeyAuth(user_id="stranger"), set(), set()),
    ],
)
async def test_list_only_exposes_own_team_or_reviewable_requests(
    workflow: Workflow, caller: UserAPIKeyAuth, ids: set[str], reviewable: set[str]
) -> None:
    service: Final = workflow.service
    client: Final = workflow.client
    db: Final = workflow.db
    db.litellm_mcpaccessrequest.rows = {
        "own": _row(request_id="own", team_id="prior", status="approved", created_at=STAMP + timedelta(days=1)),
        "team": _row(request_id="team", server_id="open", requested_by="teammate"),
        "owned": _row(request_id="owned", team_id="other", requested_by="teammate"),
        "unrelated": _row(request_id="unrelated", team_id="other", server_id="open", requested_by="teammate"),
    }
    result: Final = await service.list_requests(caller, client)
    assert {record.request_id for record in result.requests} == ids
    assert {record.request_id for record in result.requests if record.can_review} == reviewable
    assert result.total == len(ids)
    assert result.approved_count == int("own" in ids)


@pytest.mark.asyncio
@pytest.mark.parametrize(("is_admin", "query_count"), [(True, 1), (False, 3)])
async def test_request_history_returns_only_the_most_recent_visible_rows(
    workflow: Workflow, is_admin: bool, query_count: int
) -> None:
    table: Final = workflow.db.litellm_mcpaccessrequest
    limit: Final = access_request_service._MAX_REQUEST_LIST_LIMIT
    registry: Final = workflow.manager.registry
    workflow.manager.registry = {
        **registry,
        "search": registry["search"].model_copy(update={"created_by": "member"}),
    }
    caller: Final = ADMIN if is_admin else MEMBER
    total: Final = limit * 3
    table.rows = {
        str(index): _row(
            request_id=str(index),
            team_id="other" if index % 3 == 0 else "team",
            server_id="search" if index % 3 == 0 else "open",
            requested_by="member" if index % 3 == 1 else "teammate",
            status="pending" if index < limit else "approved",
            created_at=STAMP + timedelta(seconds=index),
        )
        for index in range(total)
    }

    history: Final = await workflow.service.list_requests(caller, workflow.client)

    assert tuple(row.request_id for row in history.requests) == tuple(
        str(index) for index in range(total - 1, total - limit - 1, -1)
    )
    assert history.total == history.approved_count == limit
    assert table.history_queries == [({"created_at": "desc"}, limit)] * query_count

    pending: Final = await workflow.service.list_requests(caller, workflow.client, status="pending")

    assert tuple(row.request_id for row in pending.requests) == tuple(str(index) for index in range(limit - 1, -1, -1))
    assert pending.total == pending.approved_count == limit
    assert table.history_queries == [({"created_at": "desc"}, limit)] * (query_count * 3)


@pytest.mark.asyncio
async def test_demoted_admin_cannot_request_team_access_with_stale_legacy_role(workflow: Workflow) -> None:
    workflow.db.team_roster = (Member(user_id="team-admin", role="user"),)
    body: Final = CreateMCPAccessRequestBody(server_id="search", team_id="team")

    with pytest.raises(HTTPException, match="Only a team admin") as denied:
        await workflow.service.create_request(TEAM_ADMIN, workflow.client, body)

    assert denied.value.status_code == 403


@pytest.mark.asyncio
async def test_removed_member_cannot_list_team_requests_with_stale_membership(workflow: Workflow) -> None:
    workflow.db.team_roster = (Member(user_id="team-admin", role="admin"),)
    workflow.db.litellm_mcpaccessrequest.rows = {
        "teammates-request": _row(request_id="teammates-request", requested_by="teammate"),
    }

    result: Final = await workflow.service.list_requests(MEMBER, workflow.client, team_id="team")

    assert result.requests == ()
    assert result.total == 0


@pytest.mark.asyncio
async def test_list_filters_and_orders_overlapping_review_and_requester_access(workflow: Workflow) -> None:
    service: Final = workflow.service
    client: Final = workflow.client
    db: Final = workflow.db
    db.litellm_mcpaccessrequest.rows = {
        "older": _row(request_id="older", team_id="team", requested_by=OWNER.user_id),
        "newer": _row(request_id="newer", team_id="team", created_at=STAMP + timedelta(days=1)),
        "different-team": _row(request_id="different-team", team_id="other"),
        "different-server": _row(request_id="different-server", server_id="open", requested_by=OWNER.user_id),
    }
    result: Final = await service.list_requests(OWNER, client, team_id="team", server_id="search")
    assert tuple(record.request_id for record in result.requests) == ("newer", "older")
    assert (result.total, result.pending_count) == (2, 2)


@pytest.mark.asyncio
@pytest.mark.parametrize("existing", [True, False])
async def test_owner_approval_only_adds_team_permission_then_refreshes_cache(
    workflow: Workflow, monkeypatch: pytest.MonkeyPatch, existing: bool
) -> None:
    service: Final = workflow.service
    client: Final = workflow.client
    db: Final = workflow.db
    await db.litellm_mcpaccessrequest.create({})
    if existing:
        db.team_permission_id = "permission"
        db.permission = LiteLLM_ObjectPermissionTable(
            object_permission_id="permission",
            mcp_servers=["previous", SpecialMCPServerName.all_proxy_servers.value],
            mcp_access_groups=["other-group"],
            vector_stores=["store"],
        )
    initial: Final = db.permission
    observed: Final[list[tuple[str, object]]] = []

    async def invalidate(ids: tuple[str | None, ...], cache: object) -> None:
        assert db.committed
        observed.append(("permission", ids))

    async def refresh(team: SimpleNamespace, cache: object, logging: object) -> None:
        assert db.committed
        observed.append(("team", team.team_id))

    monkeypatch.setattr(access_request_service, "invalidate_cached_object_permissions", invalidate)
    monkeypatch.setattr(team_endpoints, "refresh_cached_team", refresh)
    body: Final = ReviewMCPAccessRequestBody(review_notes="Approved for indexing")
    result: Final = await service.approve_request(OWNER, client, "request", body, object(), object())
    assert (result.status, result.reviewed_by, result.review_notes) == ("approved", "owner", body.review_notes)
    assert db.permission is not None
    assert db.permission.mcp_servers == ([*(initial.mcp_servers or ()), "search"] if initial else ["search"])
    if initial:
        assert db.permission.model_dump(exclude={"mcp_servers"}) == initial.model_dump(exclude={"mcp_servers"})
    assert observed == [("permission", ("permission" if existing else None, "permission")), ("team", "team")]
    assert db.litellm_teamtable.update.await_count == int(not existing)
    with pytest.raises(HTTPException, match="already been decided") as repeated:
        await service.approve_request(OWNER, client, "request", body, object(), object())
    assert repeated.value.status_code == 409


@pytest.mark.asyncio
async def test_user_approval_does_not_change_permission_shared_with_key(workflow: Workflow) -> None:
    db: Final = workflow.db
    registry: Final = workflow.manager.registry
    workflow.manager.registry = {
        **registry,
        "new-server": registry["search"].model_copy(update={"server_id": "new-server"}),
    }
    original: Final = LiteLLM_ObjectPermissionTable(
        object_permission_id="shared-permission",
        mcp_servers=["existing-server"],
        mcp_access_groups=["group"],
        mcp_tool_permissions={"existing-server": ["lookup"]},
        mcp_toolsets=["toolset"],
        vector_stores=["store"],
        agents=["agent"],
    )
    db.permission = original
    db.user_permission_id = db.key_permission_id = original.object_permission_id
    request: Final = await workflow.service.create_request(
        MEMBER, workflow.client, CreateMCPAccessRequestBody(server_id="new-server")
    )
    cache: Final = UserApiKeyCache()
    reviewed: Final = await workflow.service.approve_request(
        OWNER, workflow.client, request.request_id, ReviewMCPAccessRequestBody(), cache, ProxyLogging(cache)
    )

    assert reviewed.status == "approved"
    assert db.key_permission_id == original.object_permission_id
    assert db.find_permission(db.key_permission_id) == original
    assert db.user_permission_id != original.object_permission_id
    assert db.find_permission(db.user_permission_id) == original.model_copy(
        update={"object_permission_id": db.user_permission_id, "mcp_servers": ["existing-server", "new-server"]}
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(("existing", "server_id"), [(True, "new-server"), (False, "search")])
async def test_approval_grants_only_the_user_and_refreshes_their_entitlement_cache(
    workflow: Workflow, monkeypatch: pytest.MonkeyPatch, existing: bool, server_id: str
) -> None:
    service: Final = workflow.service
    client: Final = workflow.client
    db: Final = workflow.db
    if existing:
        registry: Final = workflow.manager.registry
        workflow.manager.registry = {
            **registry,
            server_id: registry["search"].model_copy(update={"server_id": server_id}),
        }
    request: Final = await service.create_request(MEMBER, client, CreateMCPAccessRequestBody(server_id=server_id))
    if existing:
        db.user_permission_id = "permission"
        db.permission = LiteLLM_ObjectPermissionTable(
            object_permission_id="permission",
            mcp_servers=["sensitive", SpecialMCPServerNames.no_mcp_servers.value],
            agents=["agent"],
        )
    observed: Final[list[tuple[str | None, ...]]] = []

    async def invalidate(ids: tuple[str | None, ...], cache: object) -> None:
        assert db.committed
        observed.append(ids)

    async def evict(keys: tuple[str, ...], cache: object) -> None:
        assert db.committed
        observed.append(keys)

    monkeypatch.setattr(access_request_service, "invalidate_cached_object_permissions", invalidate)
    monkeypatch.setattr(access_request_service, "evict_and_broadcast", evict)
    reviewed: Final = await service.approve_request(
        OWNER, client, request.request_id, ReviewMCPAccessRequestBody(), object(), object()
    )
    assert (reviewed.status, reviewed.target_user_id, db.team_permission_id) == ("approved", "member", None)
    assert db.permission is not None
    assert db.permission.mcp_servers == [server_id]
    assert db.permission.agents == (["agent"] if existing else [])
    assert db.user_permission_id == "permission"
    assert observed == [
        ("permission" if existing else None, "permission"),
        (access_request_service.AuthObject.user_object_permission("member").key, "member"),
    ]
    with pytest.raises(HTTPException, match="already has access") as duplicate:
        await service.create_request(MEMBER, client, CreateMCPAccessRequestBody(server_id=server_id))
    assert duplicate.value.status_code == 409


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "role",
    [
        LitellmUserRoles.INTERNAL_USER,
        LitellmUserRoles.PROXY_ADMIN_VIEW_ONLY,
        LitellmUserRoles.ORG_ADMIN,
    ],
)
async def test_review_roles_without_server_ownership_cannot_decide(workflow: Workflow, role: LitellmUserRoles) -> None:
    service: Final = workflow.service
    client: Final = workflow.client
    db: Final = workflow.db
    await db.litellm_mcpaccessrequest.create({})
    caller: Final = UserAPIKeyAuth(user_id="reader", user_role=role)
    body: Final = ReviewMCPAccessRequestBody()
    with pytest.raises(HTTPException) as denied:
        await service.deny_request(caller, client, "request", body)
    with pytest.raises(HTTPException) as approved:
        await service.approve_request(caller, client, "request", body, object(), object())
    assert (denied.value.status_code, approved.value.status_code) == (403, 403)
    assert db.litellm_mcpaccessrequest.rows["request"].status == "pending"


@pytest.mark.asyncio
async def test_proxy_admin_denial_records_notes_without_grant(workflow: Workflow) -> None:
    service: Final = workflow.service
    client: Final = workflow.client
    db: Final = workflow.db
    await db.litellm_mcpaccessrequest.create({})
    body: Final = ReviewMCPAccessRequestBody(review_notes="Use approved source")
    result: Final = await service.deny_request(ADMIN, client, "request", body)
    assert (result.status, result.review_notes, result.reviewed_by) == ("denied", body.review_notes, "proxy_admin")
    assert db.permission is None
    with pytest.raises(HTTPException, match="already been decided") as repeated:
        await service.deny_request(ADMIN, client, "request", body)
    assert repeated.value.status_code == 409
