import base64
import hashlib
import hmac
import json
from collections.abc import Mapping
from typing import Final

import pytest
from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey
from fastapi import HTTPException
from pydantic import ValidationError

from litellm.proxy.credential_endpoints.exchange import Destination, Exchange, Outbound, check_destination
from litellm.proxy.credential_endpoints.pairing import PublicKey, derive_connection
from litellm.proxy.credential_endpoints.scoped import resolver_endpoint, verify
from litellm.proxy.credential_endpoints.targets import Target, registered_targets
from litellm.proxy.mcp_server.scoped_assignment import connector
from litellm.types.mcp import MCPAuth, MCPTransport
from litellm.types.mcp_server.mcp_server_manager import MCPServer, PinnedMCPTool

_KEY: Final = "test-installation-signature-key-for-unit-tests"
_BODY: Final = b'{"action":"list"}'
_NOW: Final = 1800000000


def _assertion() -> str:
    payload: Final = {"timestamp": _NOW, "user": "alice", "team": "red", "nonce": "a" * 32, "installation": "example"}
    encoded: Final = base64.urlsafe_b64encode(json.dumps(payload).encode()).decode().rstrip("=")
    message: Final = f"credentials.{encoded}.{hashlib.sha256(_BODY).hexdigest()}"
    return f"{encoded}.{hmac.digest(_KEY.encode(), message.encode(), 'sha256').hex()}"


def test_verified_principal_at_clock_skew_boundary() -> None:
    principal: Final = verify(_assertion(), _BODY, "credentials", _KEY, "example", _NOW + 30)
    assert (principal.user, principal.team, principal.admin) == ("alice", "red", False)


@pytest.mark.parametrize(
    ("body", "purpose", "key", "installation", "now"),
    [
        (b'{"action":"shell"}', "credentials", _KEY, "example", _NOW),
        (_BODY, "tool", _KEY, "example", _NOW),
        (_BODY, "credentials", _KEY, "another", _NOW),
        (_BODY, "credentials", "", "example", _NOW),
        (_BODY, "credentials", _KEY, "example", _NOW + 31),
        (_BODY, "credentials", _KEY, "example", _NOW - 31),
    ],
)
def test_rejects_repurposed_or_stale_assertion(
    body: bytes, purpose: str, key: str, installation: str, now: int
) -> None:
    with pytest.raises(HTTPException) as failure:
        verify(_assertion(), body, purpose, key, installation, now)
    assert failure.value.status_code == 403


_ORDERS: Final = Target(id="orders", host="staging.example.com", path="/orders/{id}")
_EXCHANGE: Final = Exchange(
    subject="sandbox",
    credential="run-00000000-0000-0000-0000-000000000001",
    binding="binding-00000000-0000-0000-0000-000000000002",
    destination=Destination(scheme="https", authority="staging.example.com:443", sni="staging.example.com"),
    request=Outbound(method="GET", host="staging.example.com", path="/orders/42", headers={}),
)


def test_approved_destination_accepts_only_missing_or_placeholder_auth() -> None:
    check_destination(_ORDERS, "42", _EXCHANGE)
    request: Final = _EXCHANGE.request.model_copy(update={"headers": {"Authorization": "Bearer moyai-placeholder"}})
    check_destination(_ORDERS, "42", _EXCHANGE.model_copy(update={"request": request}))
    override: Final = request.model_copy(update={"headers": {"Authorization": "Bearer caller-supplied"}})
    with pytest.raises(HTTPException) as failure:
        check_destination(_ORDERS, "42", _EXCHANGE.model_copy(update={"request": override}))
    assert failure.value.status_code == 403


@pytest.mark.parametrize(
    "field, change",
    [
        ("destination", {"sni": "other.example.com"}),
        ("destination", {"authority": "staging.example.com:8443"}),
        ("destination", {"scheme": "http"}),
        ("request", {"method": "POST"}),
        ("request", {"host": "other.example.com"}),
        ("request", {"path": "/orders/43"}),
        ("request", {"path": "/orders/42?redirect=other"}),
        ("request", {"path": "/orders/%34%32"}),
        ("request", {"headers": {"authorization": "Bearer another-identity"}}),
        ("request", {"headers": {"x-http-method-override": "POST"}}),
        ("request", {"headers": {"cookie": "another-identity"}}),
    ],
)
def test_exchange_refuses_unapproved_operations(field: str, change: Mapping[str, object]) -> None:
    original: Final = _EXCHANGE.destination if field == "destination" else _EXCHANGE.request
    with pytest.raises(HTTPException) as failure:
        check_destination(_ORDERS, "42", _EXCHANGE.model_copy(update={field: original.model_copy(update=change)}))
    assert failure.value.status_code == 403


def test_reject_ambiguous_or_unsafe_registration(monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(ValidationError):
        Target(id="orders", host="staging.example.com", path="/orders/../tokens")
    monkeypatch.setenv("LITELLM_CREDENTIAL_TARGETS", json.dumps([_ORDERS.model_dump(), _ORDERS.model_dump()]))
    with pytest.raises(HTTPException) as failure:
        registered_targets()
    assert failure.value.status_code == 503


@pytest.mark.parametrize(
    "override",
    [
        {"is_byok": True},
        {"authentication_token": "shared"},
        {"static_headers": {"Authorization": "override"}},
        {"extra_headers": ["Authorization"]},
        {"url": "https://clock.example.com/other"},
        {"pinned_tools": None},
    ],
)
def test_scoped_connector_requires_one_pinned_source(
    monkeypatch: pytest.MonkeyPatch, override: Mapping[str, object]
) -> None:
    server: Final = MCPServer(
        server_id="clock",
        server_name="clock",
        name="clock",
        url="https://clock.example.com/mcp",
        auth_type=MCPAuth.bearer_token,
        transport=MCPTransport.http,
        pinned_tools={"now": PinnedMCPTool()},
    )
    target: Final = Target(id="clock", use="tool", host="clock.example.com", path="/mcp", tools=("clock-now",))
    monkeypatch.setenv("LITELLM_CREDENTIAL_TARGETS", json.dumps([target.model_dump()]))
    assert connector(server) == target
    with pytest.raises(HTTPException):
        connector(server.model_copy(update=override))


@pytest.mark.parametrize("path", ["/orders/{id}", "/orders/42"])
def test_reject_overlapping_bindings(monkeypatch: pytest.MonkeyPatch, path: str) -> None:
    other: Final = Target(id="other", host=_ORDERS.host, path=path)
    monkeypatch.setenv("LITELLM_CREDENTIAL_TARGETS", json.dumps([_ORDERS.model_dump(), other.model_dump()]))
    with pytest.raises(HTTPException) as failure:
        registered_targets()
    assert failure.value.status_code == 503


def test_pairing_binds_assertions_to_the_connected_installation() -> None:
    peer: Final = PublicKey(publicKey=X25519PrivateKey.generate().public_key().public_bytes_raw().hex())
    url: Final = "https://moyai.example.com"
    connection: Final = derive_connection(url, peer, _KEY)
    assert derive_connection(url, peer, _KEY) == connection
    assert connection.signing_key not in repr(connection)
    changed: Final = derive_connection("https://other.example.com", peer, _KEY)
    assert changed.installation != connection.installation
    assert changed.signing_key != connection.signing_key
    rotated: Final = derive_connection(url, peer, "another-gateway")
    assert rotated.public_key != connection.public_key
    assert rotated.signing_key != connection.signing_key
    with pytest.raises(ValueError, match="shared key"):
        derive_connection(url, PublicKey(publicKey="0" * 64), _KEY)


def test_exchange_uses_the_gateway_base_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("LITELLM_CREDENTIAL_RESOLVER_ENDPOINT", raising=False)
    monkeypatch.delenv("LITELLM_CREDENTIAL_JWKS", raising=False)
    monkeypatch.setenv("PROXY_BASE_URL", "https://gateway.example.com/")
    assert resolver_endpoint() is None
    monkeypatch.setenv("LITELLM_CREDENTIAL_JWKS", "https://sandbox.example.com/v1/credential-vault")
    assert resolver_endpoint() == "https://gateway.example.com"
    monkeypatch.setenv("LITELLM_CREDENTIAL_RESOLVER_ENDPOINT", "https://exchange.example.com")
    assert resolver_endpoint() == "https://exchange.example.com"
    monkeypatch.setenv("LITELLM_CREDENTIAL_RESOLVER_ENDPOINT", "http://exchange.example.com")
    assert resolver_endpoint() is None
