"""What a key read shows over its permission, and how many queries that takes."""

from collections.abc import Sequence
from types import SimpleNamespace
from typing import Final
from unittest.mock import AsyncMock

import pytest

from litellm.proxy.management_helpers.holder_permissions import show_accounts
from litellm.types.proxy.auth.user_api_key_auth import UserAPIKeyAuth
from litellm.types.proxy.auth.user_roles import LitellmUserRoles

_ROWS: Final = (
    {"object_permission_id": "unset", "mcp_servers": None, "mcp_auth_profiles": {"tickets": "ops"}},
    {"object_permission_id": "empty", "mcp_servers": [], "mcp_auth_profiles": None},
)


def _client(answer: Sequence[object] | Exception) -> SimpleNamespace:
    failed: Final = isinstance(answer, Exception)
    query: Final = AsyncMock(side_effect=answer) if failed else AsyncMock(return_value=answer)
    return SimpleNamespace(db=SimpleNamespace(query_raw=query))


def _holders(*servers: tuple[str, list[str]]) -> Sequence[dict[str, object]]:
    return [
        {"object_permission_id": identity, "object_permission": {"mcp_servers": listed}} for identity, listed in servers
    ]


def _caller(role: LitellmUserRoles) -> UserAPIKeyAuth:
    return UserAPIKeyAuth(user_role=role)


@pytest.mark.parametrize("role", (LitellmUserRoles.PROXY_ADMIN, LitellmUserRoles.INTERNAL_USER))
async def test_a_page_takes_one_query_and_each_key_its_own_list(role: LitellmUserRoles) -> None:
    client: Final = _client(_ROWS)
    page: Final = _holders(("unset", []), ("empty", []), ("own", ["slack"]))

    shown: Final = await show_accounts(client, _caller(role), page)

    assert [one["object_permission"]["mcp_servers"] for one in shown] == [None, [], ["slack"]]
    assert client.db.query_raw.await_count == 1
    admin: Final = role == LitellmUserRoles.PROXY_ADMIN
    assert ("mcp_auth_profiles" in shown[0]["object_permission"]) is admin


async def test_a_page_with_no_empty_list_costs_another_viewer_no_query() -> None:
    client: Final = _client(_ROWS)
    page: Final = _holders(("own", ["slack"]))

    assert await show_accounts(client, _caller(LitellmUserRoles.INTERNAL_USER), page) == page
    client.db.query_raw.assert_not_awaited()


async def test_a_failed_read_leaves_another_viewers_page_as_it_was() -> None:
    page: Final = _holders(("unset", []))

    shown: Final = await show_accounts(_client(RuntimeError("gone")), _caller(LitellmUserRoles.INTERNAL_USER), page)

    assert shown == page
