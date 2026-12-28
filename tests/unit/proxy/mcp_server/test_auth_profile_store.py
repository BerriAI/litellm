"""Who is shown a server's accounts, and from where."""

import json
from collections.abc import Sequence
from dataclasses import dataclass, replace
from types import SimpleNamespace
from typing import Final

import pytest

from litellm.models.mcp_server import LiteLLM_MCPServerTable, ProfileView
from litellm.proxy.mcp_server.auth_profile_store import show_accounts
from litellm.types.mcp import MCPAuth, MCPTransport
from litellm.types.mcp_server.mcp_server_manager import MCPServer
from litellm.types.proxy.auth.user_api_key_auth import UserAPIKeyAuth
from litellm.types.proxy.auth.user_roles import LitellmUserRoles

_TOKEN_URL: Final = "https://issuer.example/token?tenant=query"
_MACHINE: Final = {"id": "robot", "auth_type": "oauth2", "oauth2_flow": "client_credentials", "token_url": _TOKEN_URL}
_YAML: Final = MCPServer(server_id="tickets", name="tickets", transport=MCPTransport.http, auth_profiles=[_MACHINE])
_ROW: Final = LiteLLM_MCPServerTable(server_id="tickets", transport=MCPTransport.http)
_VIEW: Final = ProfileView("robot", MCPAuth.oauth2, "client_credentials", _TOKEN_URL)


@dataclass(frozen=True, slots=True)
class _Database:
    """A server whose accounts are saved, as the account queries read it."""

    has_accounts: bool = True

    async def query_raw(self, query: str, server_ids: Sequence[str]) -> Sequence[object]:
        if "additional_auth" not in query:
            return [{"server_id": server_id} for server_id in server_ids]
        if not self.has_accounts:
            return ()
        return [{"server_id": "tickets", "stored": json.dumps([{**_MACHINE, "id": "saved"}])}]


@pytest.mark.usefixtures("row_stores")
@pytest.mark.parametrize("client", [None, SimpleNamespace(writer_db=_Database())], ids=["yaml", "saved"])
@pytest.mark.parametrize(
    "role, token_url",
    [(LitellmUserRoles.PROXY_ADMIN, _TOKEN_URL), (LitellmUserRoles.PROXY_ADMIN_VIEW_ONLY, None)],
    ids=["admin", "viewer"],
)
async def test_only_a_proxy_admin_is_shown_an_account_token_url(
    client: object, role: LitellmUserRoles, token_url: str | None
) -> None:
    caller: Final = UserAPIKeyAuth(user_role=role)

    (shown,) = await show_accounts(client, caller, (_ROW,), {"tickets": _YAML})

    assert shown.auth_profiles == (replace(_VIEW, id="robot" if client is None else "saved", token_url=token_url),)


@pytest.mark.usefixtures("row_stores")
async def test_a_stored_server_with_no_accounts_does_not_show_yaml_accounts() -> None:
    caller: Final = UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN)
    client: Final = SimpleNamespace(writer_db=_Database(has_accounts=False))

    (shown,) = await show_accounts(client, caller, (_ROW,), {"tickets": _YAML})

    assert shown.auth_profiles is None


async def test_nobody_else_is_shown_accounts() -> None:
    caller: Final = UserAPIKeyAuth(user_role=LitellmUserRoles.INTERNAL_USER)

    (shown,) = await show_accounts(None, caller, (_ROW,), {"tickets": _YAML})

    assert shown.auth_profiles is None
