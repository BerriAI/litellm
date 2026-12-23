import base64
import os
import uuid
from typing import Final

from integration._support.client import Gateway
from integration._support.mcp import McpCaller, McpPeer, mcp_peer, register_mcp
from integration._support.oauth_server import oauth_server


def _bearers_seen(peer: McpPeer) -> frozenset[str]:
    return frozenset(
        call["headers"].get(b"authorization", b"").decode()
        for call in peer.drain()
        if isinstance(call["headers"], dict)
    )


def test_a_login_token_the_proxy_cannot_open_is_never_forwarded_to_a_legacy_delegate_upstream(
    gateway: Gateway,
) -> None:
    unopenable: Final = "litellm_login_" + base64.urlsafe_b64encode(os.urandom(96)).decode().rstrip("=")
    upstream_token: Final = "upstream-" + uuid.uuid4().hex
    with mcp_peer() as peer, oauth_server() as auth, gateway.scenario() as scenario:
        alias: Final = "delegate" + uuid.uuid4().hex[:10]
        _ = register_mcp(
            scenario,
            peer,
            alias,
            auth_type="oauth2",
            oauth2_flow="authorization_code",
            delegate_auth_to_upstream=True,
            authorization_url=auth.issuer + "/authorize",
            token_url=auth.issuer + "/token",
        )

        forwarded: Final = McpCaller(
            gateway, None, "server_mcp", alias, headers={"Authorization": f"Bearer {upstream_token}"}
        ).initialize()
        assert forwarded.status == 200, forwarded.raw
        assert f"Bearer {upstream_token}" in _bearers_seen(peer)

        refused: Final = McpCaller(
            gateway, None, "server_mcp", alias, headers={"Authorization": f"Bearer {unopenable}"}
        )
        outcomes: Final = (refused.initialize(), refused.list_tools())
        assert all(outcome.status == 401 for outcome in outcomes), [outcome.raw for outcome in outcomes]
        assert not any(unopenable in seen for seen in _bearers_seen(peer))
