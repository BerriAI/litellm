from collections.abc import Awaitable
from typing import Final

import pytest
from fastapi import HTTPException

import litellm
from litellm.proxy._types import LitellmUserRoles, NewMCPServerRequest, UserAPIKeyAuth
from litellm.proxy.management.roles.permissions import Permission
from litellm.proxy.mcp_server.role_writes import check_role_adds, check_role_tests
from litellm.proxy.mcp_server.utils import compute_short_server_prefix

pytestmark = pytest.mark.usefixtures("row_stores")

CREATE: Final = Permission.MCP_SERVER_CREATE
CONNECTION: Final = Permission.MCP_SERVER_CONNECTION_UPDATE
ADMIN_ONLY: Final = "Only a proxy admin can do this. No role includes it."
ADMIN: Final = UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN)


def _holder(*permissions: Permission) -> UserAPIKeyAuth:
    return UserAPIKeyAuth(user_id="u", user_role=LitellmUserRoles.INTERNAL_USER).with_role_permissions(
        frozenset(permissions)
    )


def _new(**fields: object) -> NewMCPServerRequest:
    return NewMCPServerRequest.model_validate(
        {"server_name": "new", "transport": "http", "url": "https://example.com/mcp", **fields}
    )


class _Database:
    """The names some grant already uses, and the grant searches made."""

    def __init__(self) -> None:
        self.writer_db: Final = self
        self.granted: Final[set[str]] = set()
        self.searches: Final[list[tuple[str, ...]]] = []
        self.saved: Final[list[dict[str, object]]] = []

    async def query_raw(self, _query: str, identifiers: str | list[str], *_more: object) -> list[dict[str, object]]:
        if isinstance(identifiers, str):
            return self.saved
        self.searches.append(tuple(identifiers))
        return [] if self.granted.isdisjoint(identifiers) else [{"granted": 1}]


@pytest.fixture
def database() -> _Database:
    return _Database()


def _added(database: _Database, server: NewMCPServerRequest, caller: UserAPIKeyAuth) -> Awaitable[None]:
    return check_role_adds(database, (server,), caller)


async def _refusal(check: object) -> tuple[int, str]:
    with pytest.raises(HTTPException) as refused:
        await check
    return refused.value.status_code, refused.value.detail["error"]


async def test_a_role_adds_a_remote_server_nobody_is_granted(database: _Database) -> None:
    assert await _added(database, _new(), _holder(CREATE)) is None


async def test_only_a_proxy_admin_picks_the_id(database: _Database) -> None:
    sent: Final = _new(server_id="chosen")

    assert await _refusal(_added(database, sent, _holder(CREATE, CONNECTION))) == (403, ADMIN_ONLY)
    await _added(database, sent, ADMIN)


async def test_only_a_proxy_admin_takes_a_name_a_grant_already_uses(database: _Database) -> None:
    database.granted.add("new")

    assert await _refusal(_added(database, _new(), _holder(CREATE, CONNECTION))) == (403, ADMIN_ONLY)
    await _added(database, _new(), ADMIN)


async def test_the_alias_counts_when_it_is_not_the_name(database: _Database) -> None:
    database.granted.add("other")

    assert await _refusal(_added(database, _new(alias="other"), _holder(CREATE))) == (403, ADMIN_ONLY)


@pytest.mark.parametrize(
    "running",
    [
        {"server_id": "New", "name": "x"},
        {"server_id": "s", "name": "New"},
        {"server_id": "s", "name": "x", "alias": "New"},
        {"server_id": "s", "name": "x", "server_name": "New"},
        {"server_id": "s", "name": "x", "access_groups": ["New"]},
    ],
    ids=str,
)
async def test_only_a_proxy_admin_takes_a_name_a_running_server_answers_to(
    database: _Database, monkeypatch: pytest.MonkeyPatch, running: dict[str, object]
) -> None:
    from litellm.proxy.mcp_server.mcp_server_manager import MCPServer, global_mcp_server_manager

    live: Final = MCPServer.model_validate({"transport": "http", **running})
    monkeypatch.setitem(global_mcp_server_manager.config_mcp_servers, live.server_id, live)

    assert await _refusal(_added(database, _new(), _holder(CREATE, CONNECTION))) == (403, ADMIN_ONLY)


@pytest.mark.parametrize(
    "running, taken",
    [
        ({"name": "corp_api"}, "corp__api"),
        ({"name": "corp_api"}, "corp api"),
        ({"name": "corp_api"}, "corp.api"),
        ({"name": "corp_api"}, "_corp_api"),
        ({"name": "corp api"}, "corp_api"),
        ({"name": "x", "access_groups": ["dev-group"]}, "dev"),
        ({"name": "x"}, compute_short_server_prefix("s")),
    ],
    ids=str,
)
async def test_only_a_proxy_admin_takes_a_name_whose_headers_reach_a_running_server(
    database: _Database, monkeypatch: pytest.MonkeyPatch, running: dict[str, object], taken: str
) -> None:
    from litellm.proxy.mcp_server.mcp_server_manager import MCPServer, global_mcp_server_manager

    live: Final = MCPServer.model_validate({"server_id": "s", "transport": "http", **running})
    monkeypatch.setitem(global_mcp_server_manager.config_mcp_servers, live.server_id, live)
    sent: Final = _new(server_name=taken)

    assert await _refusal(_added(database, sent, _holder(CREATE, CONNECTION))) == (403, ADMIN_ONLY)
    await _added(database, sent, ADMIN)


@pytest.mark.parametrize(
    "row, taken",
    [
        ({"alias": "corp_api"}, "corp__api"),
        ({"server_name": "corp_api"}, "corp.api"),
        ({"mcp_access_groups": ["dev-group"]}, "dev"),
        ({}, compute_short_server_prefix("s")),
    ],
    ids=str,
)
async def test_a_saved_server_this_worker_has_not_loaded_counts(
    database: _Database, row: dict[str, object], taken: str
) -> None:
    database.saved.append({"server_id": "s", "alias": None, "server_name": None, "mcp_access_groups": None, **row})

    assert await _refusal(_added(database, _new(server_name=taken), _holder(CREATE))) == (403, ADMIN_ONLY)


async def test_a_server_deleted_since_this_worker_loaded_it_holds_no_name(
    database: _Database, monkeypatch: pytest.MonkeyPatch
) -> None:
    from litellm.proxy.mcp_server.mcp_server_manager import MCPServer, global_mcp_server_manager

    gone: Final = MCPServer(server_id="gone", name="corp_api", transport="http", access_groups=["dev-group"])
    monkeypatch.setitem(global_mcp_server_manager.registry, gone.server_id, gone)

    for name in ("corp__api", "dev"):
        assert await _added(database, _new(server_name=name), _holder(CREATE)) is None


async def test_a_prefix_this_worker_hashed_again_counts(database: _Database, monkeypatch: pytest.MonkeyPatch) -> None:
    from litellm.proxy.mcp_server.mcp_server_manager import MCPServer, global_mcp_server_manager

    live: Final = MCPServer(server_id="s", name="x", transport="http", short_prefix="zQ7")
    monkeypatch.setitem(global_mcp_server_manager.registry, live.server_id, live)
    database.saved.append({"server_id": "s", "alias": "x", "server_name": "x", "mcp_access_groups": None})

    assert await _refusal(_added(database, _new(server_name="zQ7"), _holder(CREATE))) == (403, ADMIN_ONLY)


@pytest.mark.parametrize("name", ["corp_apis", "billing", "..."])
async def test_a_role_takes_a_name_no_header_shares(
    database: _Database, monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    from litellm.proxy.mcp_server.mcp_server_manager import MCPServer, global_mcp_server_manager

    live: Final = MCPServer(server_id="s", name="corp_api", transport="http", access_groups=["!!!"])
    monkeypatch.setitem(global_mcp_server_manager.config_mcp_servers, live.server_id, live)

    assert await _added(database, _new(server_name=name), _holder(CREATE)) is None


async def test_a_text_the_server_lists_show_has_to_be_text(database: _Database) -> None:
    sent: Final = _new(mcp_info={"description": 7})

    assert await _refusal(_added(database, sent, _holder(CREATE))) == (
        400,
        "mcp_info.description must be text or null.",
    )


async def test_only_a_proxy_admin_takes_a_name_on_the_public_list(
    database: _Database, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "public_mcp_servers", ["New"])

    assert await _refusal(_added(database, _new(), _holder(CREATE))) == (403, ADMIN_ONLY)


_CLIENT: Final = {"client_id": "client", "client_secret": "value"}
_SIGN_IN: Final = {"token_url": "https://id.example.com/token", "authorization_url": "https://id.example.com/authorize"}


@pytest.mark.parametrize(
    "fields",
    [
        {"mcp_info": {"mcp_server_cost_info": {}}},
        {"auth_type": "oauth2", "oauth2_flow": "authorization_code", "credentials": _CLIENT, **_SIGN_IN},
        {"auth_type": "oauth2", "credentials": {"client_id": "client"}, **_SIGN_IN},
    ],
    ids=str,
)
def test_a_role_tests_a_new_remote_server(fields: dict[str, object]) -> None:
    assert check_role_tests(_new(**fields), _holder(CREATE)) is None


@pytest.mark.parametrize(
    "fields",
    [
        {"extra_headers": ["X-A"]},
        {"spec_path": "/etc/spec.json"},
        {"server_id": "s"},
        {"server_id": "s", "url": "https://example.com/guess"},
    ],
    ids=str,
)
def test_a_test_no_role_may_run_is_refused(fields: dict[str, object]) -> None:
    with pytest.raises(HTTPException) as refused:
        check_role_tests(_new(**fields), _holder(CREATE, CONNECTION))

    assert (refused.value.status_code, refused.value.detail["error"]) == (403, ADMIN_ONLY)


# Each sends a client_credentials request when tested, whatever the saved server would do.
_SIGNS_IN_AS_THE_GATEWAY: Final = [
    {"auth_type": "oauth2", **_SIGN_IN},
    *(
        {"auth_type": auth_type, **urls}
        for auth_type in (None, "none", "api_key", "bearer_token", "token", "basic", "authorization")
        for urls in ({"token_url": _SIGN_IN["token_url"]}, _SIGN_IN)
    ),
]


@pytest.mark.parametrize("fields", _SIGNS_IN_AS_THE_GATEWAY, ids=str)
def test_a_test_that_signs_in_as_the_gateway_is_refused(fields: dict[str, object]) -> None:
    with pytest.raises(HTTPException) as refused:
        check_role_tests(_new(credentials=_CLIENT, **fields), _holder(CREATE, CONNECTION))

    assert (refused.value.status_code, refused.value.detail["error"]) == (403, ADMIN_ONLY)


async def test_a_proxy_admin_is_not_checked(database: _Database) -> None:
    assert check_role_tests(_new(server_id="s", spec_path="/spec"), ADMIN) is None
    await _added(database, _new(server_id="chosen", spec_path="/spec"), ADMIN)


async def test_an_import_looks_for_grants_once_however_many_servers_it_holds(database: _Database) -> None:
    servers: Final = tuple(_new(server_name=f"new-{number}") for number in range(3))

    await check_role_adds(database, servers, _holder(CREATE))

    assert database.searches == [("new-0", "new-1", "new-2")]
