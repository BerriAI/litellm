from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from fastapi import HTTPException
from mcp.types import ListToolsResult, Tool

from litellm.mcp_client.client import MCPClient
from litellm.models.object_permission import LiteLLM_ObjectPermissionTable
from litellm.proxy._types import LitellmUserRoles, SpecialMCPServerName, SpecialMCPServerNames, UserAPIKeyAuth
from litellm.proxy.management_endpoints import team_endpoints
from litellm.proxy.mcp_server import access_request_service
from litellm.proxy.mcp_server.access_request_models import CreateMCPAccessRequestBody, ReviewMCPAccessRequestBody
from litellm.proxy.mcp_server.access_request_service import MCPAccessRequestService
from litellm.proxy.mcp_server.mcp_server_manager import MCPServerManager
from litellm.types.mcp_server.mcp_server_manager import MCPServer

STAMP = datetime(2026, 1, 1, tzinfo=UTC)
MEMBER = UserAPIKeyAuth(user_id="member", team_id="team", user_email="member@example.test")
TEAM_ADMIN = UserAPIKeyAuth(user_id="team-admin", team_id="team")
OWNER = UserAPIKeyAuth(user_id="owner", user_role=LitellmUserRoles.INTERNAL_USER)
ADMIN = UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN)


def _row(**fields):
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
    def __init__(self):
        self.rows = {}
        self.enforce_pending_uniqueness = True

    async def create(self, data):
        from prisma.errors import UniqueViolationError

        row = _row(**data)
        if self.enforce_pending_uniqueness and any(
            item.status == "pending"
            and (item.target_type, item.target_user_id, item.team_id, item.server_id)
            == (row.target_type, row.target_user_id, row.team_id, row.server_id)
            for item in self.rows.values()
        ):
            raise UniqueViolationError({})
        self.rows[row.request_id] = row
        return row

    async def find_unique(self, where):
        return self.rows.get(where["request_id"])

    async def find_first(self, where):
        return next(iter(await self.find_many(where)), None)

    async def find_many(self, where, order=None):
        def matches(row, query):
            return all(
                any(matches(row, item) for item in expected)
                if field == "OR"
                else all(matches(row, item) for item in expected)
                if field == "AND"
                else getattr(row, field) in expected["in"]
                if isinstance(expected, dict)
                else getattr(row, field) == expected
                for field, expected in query.items()
            )

        return [row for row in self.rows.values() if matches(row, where)]

    async def update_many(self, where, data):
        row = self.rows[where["request_id"]]
        if row.status != where["status"]:
            return 0
        self.rows[row.request_id] = row.model_copy(update=data)
        return 1


class Database:
    def __init__(self):
        self.litellm_mcpaccessrequest = RequestTable()
        self.litellm_teamtable = SimpleNamespace(
            find_unique=AsyncMock(side_effect=self.find_team),
            update=AsyncMock(side_effect=self.link_permission),
        )
        self.litellm_mcpservertable = SimpleNamespace(find_many=AsyncMock(return_value=[]))
        self.litellm_objectpermissiontable = SimpleNamespace(create=AsyncMock(side_effect=self.create_permission))
        self.litellm_usertable = SimpleNamespace(
            find_unique=AsyncMock(side_effect=self.find_user),
            update=AsyncMock(side_effect=self.link_user_permission),
        )
        self.query_raw = AsyncMock(return_value=[{}])
        self.permission = None
        self.user_permission_id = None
        self.team_permission_id = None
        self.committed = False

    @asynccontextmanager
    async def tx(self):
        self.committed = False
        rows, permission = self.litellm_mcpaccessrequest.rows.copy(), self.permission
        user_permission_id, team_permission_id = self.user_permission_id, self.team_permission_id
        try:
            yield self
        except Exception:
            self.litellm_mcpaccessrequest.rows, self.permission = rows, permission
            self.user_permission_id, self.team_permission_id = user_permission_id, team_permission_id
            raise
        else:
            self.committed = True

    async def find_team(self, where, include):
        if where["team_id"] != "team":
            return None
        permission = self.permission.model_dump() if self.team_permission_id else None
        return SimpleNamespace(
            team_id="team",
            object_permission_id=self.team_permission_id,
            model_dump=lambda: {
                "team_id": "team",
                "team_alias": "Platform",
                "object_permission": permission,
                "members_with_roles": [{"user_id": "member", "role": "user"}],
                "admins": ["team-admin"],
            },
        )

    async def find_user(self, where, include=None):
        from prisma.models import LiteLLM_UserTable

        if where["user_id"] != "member":
            return None
        return LiteLLM_UserTable.model_construct(
            user_id="member",
            teams=["team"],
            user_email=MEMBER.user_email,
            object_permission_id=self.user_permission_id,
            object_permission=self.permission if self.user_permission_id else None,
        )

    async def link_permission(self, where, data, include):
        self.team_permission_id = data["object_permission_id"]
        return await self.find_team(where, include)

    async def link_user_permission(self, where, data):
        self.user_permission_id = data["object_permission_id"]
        return await self.find_user(where)

    async def create_permission(self, data):
        self.permission = LiteLLM_ObjectPermissionTable(object_permission_id="permission", **data)
        return self.permission

    async def execute_raw(self, statement, permission_id, server_id):
        assert self.permission.object_permission_id == permission_id
        current = self.permission.mcp_servers
        if "array_remove" in statement:
            current = [item for item in current if item != SpecialMCPServerNames.no_mcp_servers.value]
        self.permission = self.permission.model_copy(update={"mcp_servers": list(dict.fromkeys([*current, server_id]))})
        return 1


@pytest.fixture
def workflow(monkeypatch):
    from litellm.proxy import proxy_server
    from litellm.proxy.mcp_server import mcp_server_manager

    manager = MCPServerManager()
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
    db = Database()
    return MCPAccessRequestService(manager), SimpleNamespace(db=db), db


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("allowed_tools", "upstream_available", "expected_names"),
    [(None, True, ("find", "lookup", "read")), ([], True, ("find", "lookup", "read")), (None, False, ())],
)
async def test_catalog_lists_tool_names_on_a_cold_worker(
    workflow, monkeypatch, allowed_tools, upstream_available, expected_names
):
    service, client, _ = workflow
    server = service.manager.registry["open"]
    server.url = "https://upstream.example.test/mcp"
    server.allow_all_keys = False
    server.allowed_tools = allowed_tools

    async def list_tools_result(self, raise_on_error=False):
        if not upstream_available:
            raise ConnectionError("Upstream is unavailable")
        return ListToolsResult(
            tools=[Tool(name=name, inputSchema={"type": "object"}) for name in ("read", "lookup", "find")]
        )

    monkeypatch.setattr(MCPClient, "list_tools_result", list_tools_result)
    catalog = await service.list_catalog(MEMBER, client, search="Open")
    assert [(item.access_status, item.tool_names) for item in catalog.servers] == [("not_granted", expected_names)]


@pytest.mark.asyncio
async def test_catalog_only_exposes_safe_opt_in_metadata_with_team_status(workflow):
    service, client, db = workflow
    await db.litellm_mcpaccessrequest.create({})
    result = await service.list_catalog(MEMBER, client, team_id="team")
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
    }
    filtered = await service.list_catalog(MEMBER, client, team_id="team", search="INDEXING", only_ungranted=True)
    assert filtered.servers == (result.servers[1],)


@pytest.mark.asyncio
async def test_default_catalog_includes_team_access_but_personal_requests_remain_independent(workflow):
    service, client, db = workflow
    db.team_permission_id = "permission"
    db.permission = LiteLLM_ObjectPermissionTable(object_permission_id="permission", mcp_servers=["search"])
    personal_key = MEMBER.model_copy(update={"team_id": None})
    catalog = await service.list_catalog(personal_key, client)
    assert {item.server_id: item.access_status for item in catalog.servers} == {"open": "granted", "search": "granted"}
    request = await service.create_request(personal_key, client, CreateMCPAccessRequestBody(server_id="search"))
    assert request.target_user_id == personal_key.user_id


@pytest.mark.asyncio
async def test_default_catalog_includes_pending_team_requests(workflow):
    service, client, _ = workflow
    request = await service.create_request(
        TEAM_ADMIN, client, CreateMCPAccessRequestBody(server_id="search", team_id="team")
    )
    catalog = await service.list_catalog(MEMBER, client, search="Search")
    assert [(item.access_status, item.pending_request_id) for item in catalog.servers] == [
        ("pending", request.request_id)
    ]


@pytest.mark.asyncio
async def test_catalog_prioritizes_denied_tools_over_the_allowlist(workflow):
    service, client, _ = workflow
    server = service.manager.registry["search"]
    server.allowed_tools = ["find", "lookup"]
    server.disallowed_tools = ["lookup"]
    catalog = await service.list_catalog(MEMBER, client, search="Search")
    assert [item.tool_names for item in catalog.servers] == [("find",)]


@pytest.mark.asyncio
@pytest.mark.parametrize(("caller", "team_id"), [(MEMBER, None), (TEAM_ADMIN, "team")])
async def test_toolset_access_counts_as_already_granted(workflow, monkeypatch, caller, team_id):
    from litellm.proxy import proxy_server

    service, client, db = workflow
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
    body = CreateMCPAccessRequestBody(server_id="search", team_id=team_id)
    with pytest.raises(HTTPException, match="already has access") as duplicate:
        await service.create_request(caller, client, body)
    assert duplicate.value.status_code == 409


@pytest.mark.asyncio
@pytest.mark.parametrize("has_partial_index", [True, False])
async def test_default_target_is_user_even_for_a_team_key(workflow, has_partial_index):
    service, client, db = workflow
    db.litellm_mcpaccessrequest.enforce_pending_uniqueness = has_partial_index
    body = CreateMCPAccessRequestBody(server_id="search", reason="Need lookup")
    request = await service.create_request(MEMBER, client, body)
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
    personal = await service.list_catalog(MEMBER, client)
    team = await service.list_catalog(MEMBER, client, team_id="team")
    assert personal.servers[1].pending_request_id == request.request_id
    assert team.servers[1].access_status == "not_granted"


@pytest.mark.asyncio
async def test_team_admin_can_submit_independently_of_a_personal_request(workflow):
    service, client, _ = workflow
    await service.create_request(MEMBER, client, CreateMCPAccessRequestBody(server_id="search"))
    body = CreateMCPAccessRequestBody(server_id="search", team_id="team")
    request = await service.create_request(TEAM_ADMIN, client, body)
    assert (request.target_type, request.target_user_id, request.team_id, request.team_alias) == (
        "team",
        None,
        "team",
        "Platform",
    )
    with pytest.raises(HTTPException, match="already pending") as duplicate:
        await service.create_request(TEAM_ADMIN, client, body)
    assert duplicate.value.status_code == 409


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
async def test_request_rejects_invalid_or_already_granted_targets(workflow, caller, team, server, code):
    service, client, _ = workflow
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
async def test_list_only_exposes_own_team_or_reviewable_requests(workflow, caller, ids, reviewable):
    service, client, db = workflow
    db.litellm_mcpaccessrequest.rows = {
        "own": _row(request_id="own", team_id="prior", status="approved", created_at=STAMP + timedelta(days=1)),
        "team": _row(request_id="team", server_id="open", requested_by="teammate"),
        "owned": _row(request_id="owned", team_id="other", requested_by="teammate"),
        "unrelated": _row(request_id="unrelated", team_id="other", server_id="open", requested_by="teammate"),
    }
    result = await service.list_requests(caller, client)
    assert {record.request_id for record in result.requests} == ids
    assert {record.request_id for record in result.requests if record.can_review} == reviewable
    assert result.total == len(ids)
    assert result.approved_count == int("own" in ids)


@pytest.mark.asyncio
async def test_list_filters_and_orders_overlapping_review_and_requester_access(workflow):
    service, client, db = workflow
    db.litellm_mcpaccessrequest.rows = {
        "older": _row(request_id="older", team_id="team", requested_by=OWNER.user_id),
        "newer": _row(request_id="newer", team_id="team", created_at=STAMP + timedelta(days=1)),
        "different-team": _row(request_id="different-team", team_id="other"),
        "different-server": _row(request_id="different-server", server_id="open", requested_by=OWNER.user_id),
    }
    result = await service.list_requests(OWNER, client, team_id="team", server_id="search")
    assert tuple(record.request_id for record in result.requests) == ("newer", "older")
    assert (result.total, result.pending_count) == (2, 2)


@pytest.mark.asyncio
@pytest.mark.parametrize("existing", [True, False])
async def test_owner_approval_only_adds_team_permission_then_refreshes_cache(workflow, monkeypatch, existing):
    service, client, db = workflow
    await db.litellm_mcpaccessrequest.create({})
    if existing:
        db.team_permission_id = "permission"
        db.permission = LiteLLM_ObjectPermissionTable(
            object_permission_id="permission",
            mcp_servers=["previous", SpecialMCPServerName.all_proxy_servers.value],
            mcp_access_groups=["other-group"],
            vector_stores=["store"],
        )
    initial = db.permission
    observed = []

    async def invalidate(ids, cache):
        assert db.committed
        observed.append(("permission", ids))

    async def refresh(team, cache, logging):
        assert db.committed
        observed.append(("team", team.team_id))

    monkeypatch.setattr(access_request_service, "invalidate_cached_object_permissions", invalidate)
    monkeypatch.setattr(team_endpoints, "refresh_cached_team", refresh)
    body = ReviewMCPAccessRequestBody(review_notes="Approved for indexing")
    result = await service.approve_request(OWNER, client, "request", body, object(), object())
    assert (result.status, result.reviewed_by, result.review_notes) == ("approved", "owner", body.review_notes)
    assert db.permission.mcp_servers == ([*initial.mcp_servers, "search"] if initial else ["search"])
    if initial:
        assert db.permission.model_dump(exclude={"mcp_servers"}) == initial.model_dump(exclude={"mcp_servers"})
    assert observed == [("permission", ("permission" if existing else None, "permission")), ("team", "team")]
    assert db.litellm_teamtable.update.await_count == int(not existing)
    with pytest.raises(HTTPException, match="already been decided") as repeated:
        await service.approve_request(OWNER, client, "request", body, object(), object())
    assert repeated.value.status_code == 409


@pytest.mark.asyncio
@pytest.mark.parametrize("existing", [True, False])
async def test_approval_grants_only_the_user_and_refreshes_their_entitlement_cache(workflow, monkeypatch, existing):
    service, client, db = workflow
    request = await service.create_request(MEMBER, client, CreateMCPAccessRequestBody(server_id="search"))
    if existing:
        db.user_permission_id = "permission"
        db.permission = LiteLLM_ObjectPermissionTable(
            object_permission_id="permission",
            mcp_servers=["previous", SpecialMCPServerNames.no_mcp_servers.value],
            agents=["agent"],
        )
    observed = []

    async def invalidate(ids, cache):
        assert db.committed
        observed.append(ids)

    async def evict(keys, cache):
        assert db.committed
        observed.append(keys)

    monkeypatch.setattr(access_request_service, "invalidate_cached_object_permissions", invalidate)
    monkeypatch.setattr(access_request_service, "evict_and_broadcast", evict)
    reviewed = await service.approve_request(
        OWNER, client, request.request_id, ReviewMCPAccessRequestBody(), object(), object()
    )
    assert (reviewed.status, reviewed.target_user_id, db.team_permission_id) == ("approved", "member", None)
    assert db.permission.mcp_servers == (["previous", "search"] if existing else ["search"])
    assert db.permission.agents == (["agent"] if existing else [])
    assert db.user_permission_id == "permission"
    assert observed == [
        ("permission" if existing else None, "permission"),
        (access_request_service.AuthObject.user_object_permission("member").key, "member"),
    ]
    with pytest.raises(HTTPException, match="already has access") as duplicate:
        await service.create_request(MEMBER, client, CreateMCPAccessRequestBody(server_id="search"))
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
async def test_review_roles_without_server_ownership_cannot_decide(workflow, role):
    service, client, db = workflow
    await db.litellm_mcpaccessrequest.create({})
    caller = UserAPIKeyAuth(user_id="reader", user_role=role)
    body = ReviewMCPAccessRequestBody()
    with pytest.raises(HTTPException) as denied:
        await service.deny_request(caller, client, "request", body)
    with pytest.raises(HTTPException) as approved:
        await service.approve_request(caller, client, "request", body, object(), object())
    assert (denied.value.status_code, approved.value.status_code) == (403, 403)
    assert db.litellm_mcpaccessrequest.rows["request"].status == "pending"


@pytest.mark.asyncio
async def test_proxy_admin_denial_records_notes_without_grant(workflow):
    service, client, db = workflow
    await db.litellm_mcpaccessrequest.create({})
    body = ReviewMCPAccessRequestBody(review_notes="Use approved source")
    result = await service.deny_request(ADMIN, client, "request", body)
    assert (result.status, result.review_notes, result.reviewed_by) == ("denied", body.review_notes, "proxy_admin")
    assert db.permission is None
    with pytest.raises(HTTPException, match="already been decided") as repeated:
        await service.deny_request(ADMIN, client, "request", body)
    assert repeated.value.status_code == 409
