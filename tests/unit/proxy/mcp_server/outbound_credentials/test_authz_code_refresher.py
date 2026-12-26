"""Tests for the authorization_code refresher: the refresh_token grant, parsing, and persist."""

from typing import Final

import pytest

from litellm.proxy.mcp_server.outbound_credentials.authz_code_refresher import (
    AuthorizationCodeRefresher,
    AuthorizationCodeTokenSuccess,
    AuthorizationCodeTokenUnreachable,
)
from litellm.proxy.mcp_server.outbound_credentials.oauth_token_store import (
    OAuthToken,
)
from litellm.proxy.mcp_server.outbound_credentials.result import Error, Ok

_DEAD_GRANT_CODES: Final = (
    "invalid_grant",
    "bad_refresh_token",
    "invalid_refresh_token",
    "token_expired",
    "token_revoked",
)


class _Server:
    def __init__(
        self,
        token_url="https://idp.example.com/token",
        client_id="cid",
        client_secret="sec",
        token_endpoint_auth_method=None,
        upstream_resource=None,
        url=None,
        server_id="srv",
        configured_token_url=None,
    ):
        self.oauth_identity_binding = None
        self.token_url = token_url
        self.configured_token_url = configured_token_url
        self.client_id = client_id
        self.client_secret = client_secret
        self.token_endpoint_auth_method = token_endpoint_auth_method
        self.upstream_resource = upstream_resource
        self.url = url
        self.server_id = server_id

    @property
    def effective_token_url(self):
        return self.token_url or self.configured_token_url


def _lookup(server):
    return lambda server_id: server


def _endpoint(body, sink=None):
    async def post(url, form, headers):
        if sink is not None:
            sink.append((url, form, headers))
        if body is None:
            return AuthorizationCodeTokenUnreachable(detail="test endpoint unavailable")
        return AuthorizationCodeTokenSuccess(body=body)

    return post


def _recording_persist(sink):
    async def persist(
        user_id: str,
        server_id: str,
        access_token: str,
        refresh_token: str | None,
        expires_in: int | None,
        scopes: tuple[str, ...] | None,
        cimd_client_id: str | None = None,
        refreshed_from: str | None = None,
    ) -> bool:
        sink.append((user_id, server_id, access_token, refresh_token, expires_in, scopes))
        return True

    return persist


def _refresher(server=None, body=None, *, post_sink=None, persist_sink=None, clock=lambda: 1000.0):
    return AuthorizationCodeRefresher(
        _lookup(server if server is not None else _Server()),
        _endpoint(body, post_sink),
        _recording_persist(persist_sink if persist_sink is not None else []),
        clock=clock,
    )


@pytest.mark.asyncio
async def test_refreshes_persists_and_returns_typed_token():
    persisted = []
    posted = []
    refresher = _refresher(
        body={
            "access_token": "new-at",
            "expires_in": 3600,
            "refresh_token": "new-rt",
            "scope": "a b",
        },
        post_sink=posted,
        persist_sink=persisted,
    )
    token = await refresher.refresh("alice", "srv", OAuthToken(access_token="old", refresh_token="old-rt"))

    assert isinstance(token, Ok)
    assert token.ok.access_token == "new-at"
    assert token.ok.refresh_token == "new-rt"
    assert token.ok.expires_at == 1000.0 + 3600  # clock + expires_in -> epoch
    # the rotated triple is persisted for (user, server) with parsed scopes
    assert persisted == [("alice", "srv", "new-at", "new-rt", 3600, ("a", "b"))]
    # the grant carried the refresh_token + client credentials in the body (client_secret_post default)
    url, form, headers = posted[0]
    assert url == "https://idp.example.com/token"
    assert form == {
        "grant_type": "refresh_token",
        "refresh_token": "old-rt",
        "client_id": "cid",
        "client_secret": "sec",
    }
    assert "Authorization" not in headers


@pytest.mark.asyncio
async def test_client_secret_basic_sends_authorization_header_not_body():
    """A server with token_endpoint_auth_method=client_secret_basic authenticates via HTTP Basic;
    the secret must not also leak into the form body."""
    import base64

    posted = []
    server = _Server(token_endpoint_auth_method="client_secret_basic")
    refresher = _refresher(
        server=server,
        body={"access_token": "new-at"},
        post_sink=posted,
    )
    token = await refresher.refresh("alice", "srv", OAuthToken(access_token="old", refresh_token="old-rt"))

    assert isinstance(token, Ok)
    _url, form, headers = posted[0]
    expected = "Basic " + base64.b64encode(b"cid:sec").decode()
    assert headers["Authorization"] == expected
    assert "client_secret" not in form
    assert "client_id" not in form
    assert form == {"grant_type": "refresh_token", "refresh_token": "old-rt"}


@pytest.mark.asyncio
async def test_client_secret_basic_without_secret_is_a_failed_refresh():
    """A server set to client_secret_basic but missing its secret cannot authenticate; the refresh
    returns None (failed refresh -> needs reauth) and never posts a downgraded request to the IdP."""
    posted = []
    server = _Server(client_secret=None, token_endpoint_auth_method="client_secret_basic")
    refresher = _refresher(server=server, body={"access_token": "x"}, post_sink=posted)
    assert isinstance(await refresher.refresh("a", "s", OAuthToken("old", refresh_token="rt")), Error)
    assert posted == []  # never hit the IdP


@pytest.mark.asyncio
async def test_no_refresh_token_is_not_refreshable():
    posted = []
    refresher = _refresher(body={"access_token": "x"}, post_sink=posted)
    assert isinstance(await refresher.refresh("alice", "srv", OAuthToken(access_token="old")), Error)
    assert posted == []  # never hit the IdP


@pytest.mark.asyncio
async def test_unknown_server_or_no_token_url_yields_none():
    assert isinstance(await _refresher(server=None).refresh("a", "s", OAuthToken("old", refresh_token="rt")), Error)
    no_url = _Server(token_url=None)
    assert isinstance(await _refresher(server=no_url).refresh("a", "s", OAuthToken("old", refresh_token="rt")), Error)


@pytest.mark.asyncio
async def test_grant_failure_does_not_persist():
    persisted = []
    refresher = _refresher(body=None, persist_sink=persisted)  # token_endpoint signals failure
    assert isinstance(await refresher.refresh("a", "s", OAuthToken("old", refresh_token="rt")), Error)
    assert persisted == []


@pytest.mark.asyncio
async def test_response_without_access_token_does_not_persist():
    persisted = []
    refresher = _refresher(body={"expires_in": 60}, persist_sink=persisted)
    assert isinstance(await refresher.refresh("a", "s", OAuthToken("old", refresh_token="rt")), Error)
    assert persisted == []


@pytest.mark.asyncio
async def test_unrotated_refresh_token_is_carried_forward():
    persisted = []
    refresher = _refresher(body={"access_token": "new-at"}, persist_sink=persisted)
    token = await refresher.refresh("a", "s", OAuthToken("old", refresh_token="keep-rt"))
    assert isinstance(token, Ok)
    assert token.ok.refresh_token == "keep-rt"  # response omitted refresh_token -> reuse the old one
    assert token.ok.expires_at is None  # no expires_in -> no known expiry
    assert persisted[0][3] == "keep-rt"


@pytest.mark.asyncio
@pytest.mark.parametrize("prior_scopes", [(), ("read", "write")])
async def test_unrecorded_scope_is_carried_forward(prior_scopes):
    persisted = []
    refresher = _refresher(body={"access_token": "new-at"}, persist_sink=persisted)
    token = await refresher.refresh("a", "s", OAuthToken("old", refresh_token="rt", scopes=prior_scopes))
    assert isinstance(token, Ok)
    # response omitted "scope" -> the user's recorded grant is preserved, not dropped
    assert token.ok.scopes == prior_scopes
    assert persisted[0][5] == prior_scopes


@pytest.mark.asyncio
async def test_refresh_sends_upstream_resource_when_set_explicitly():
    """A silent refresh must carry the same RFC 8707 resource its authorize/initial-token legs sent,
    or a strict authorization server rejects the refresh with invalid_target."""
    posted = []
    server = _Server(upstream_resource="https://api.example.com/mcp")
    refresher = _refresher(server=server, body={"access_token": "new-at"}, post_sink=posted)
    token = await refresher.refresh("a", "s", OAuthToken("old", refresh_token="rt"))
    assert isinstance(token, Ok)
    _url, form, _headers = posted[0]
    assert form["resource"] == "https://api.example.com/mcp"


@pytest.mark.asyncio
async def test_refresh_sends_upstream_resource_auto_derived_from_url():
    posted = []
    server = _Server(upstream_resource="auto", url="https://mcp.example.com/mcp")
    refresher = _refresher(server=server, body={"access_token": "new-at"}, post_sink=posted)
    token = await refresher.refresh("a", "s", OAuthToken("old", refresh_token="rt"))
    assert isinstance(token, Ok)
    _url, form, _headers = posted[0]
    assert form["resource"] == "https://mcp.example.com/mcp"


@pytest.mark.asyncio
async def test_refresh_omits_resource_when_unset():
    posted = []
    refresher = _refresher(body={"access_token": "new-at"}, post_sink=posted)
    token = await refresher.refresh("a", "s", OAuthToken("old", refresh_token="rt"))
    assert isinstance(token, Ok)
    _url, form, _headers = posted[0]
    assert "resource" not in form


@pytest.mark.asyncio
@pytest.mark.parametrize("scope, expected", [("read", ("read",)), ("", ()), ("   ", ())])
async def test_returned_scope_overrides_prior_when_present(scope, expected):
    persisted = []
    refresher = _refresher(
        body={"access_token": "new-at", "scope": scope},
        persist_sink=persisted,
    )
    token = await refresher.refresh("a", "s", OAuthToken("old", refresh_token="rt", scopes=("read", "write")))
    assert isinstance(token, Ok)
    assert token.ok.scopes == expected
    assert persisted[0][5] == expected


@pytest.mark.asyncio
async def test_refresh_uses_admin_entered_token_url_when_issuer_yield_empties_resolved():
    """A pinned issuer empties the resolved token_url while configured_token_url keeps the
    admin-entered value; the refresh grant must POST there instead of silently failing."""
    posted = []
    refresher = _refresher(
        server=_Server(token_url=None, configured_token_url="https://idp.example.com/token"),
        body={"access_token": "new-at", "expires_in": 3600},
        post_sink=posted,
    )
    token = await refresher.refresh("alice", "srv", OAuthToken(access_token="old", refresh_token="old-rt"))

    assert isinstance(token, Ok)
    assert token.ok.access_token == "new-at"
    assert posted[0][0] == "https://idp.example.com/token"


@pytest.mark.asyncio
async def test_identity_rejection_never_persists_or_returns_refreshed_token():
    from unittest.mock import AsyncMock

    from fastapi import HTTPException

    validator = AsyncMock(side_effect=HTTPException(status_code=403, detail="oauth_principal_mismatch"))
    persist = AsyncMock(return_value=True)
    refresher = AuthorizationCodeRefresher(
        _lookup(_Server()),
        _endpoint({"access_token": "foreign-token", "id_token": "foreign-identity"}),
        persist,
        identity_validator=validator,
    )
    assert isinstance(
        await refresher.refresh("alice", "srv", OAuthToken(access_token="old", refresh_token="old-rt")), Error
    )
    persist.assert_not_awaited()


@pytest.mark.asyncio
async def test_verified_refresh_preserves_binding_proof_in_storage():
    from unittest.mock import AsyncMock

    validator = AsyncMock(return_value="verified-binding")
    persist = AsyncMock(return_value=True)
    refresher = AuthorizationCodeRefresher(
        _lookup(_Server()),
        _endpoint({"access_token": "new", "refresh_token": "rotated"}),
        persist,
        identity_validator=validator,
    )
    token = await refresher.refresh("alice", "srv", OAuthToken(access_token="old", refresh_token="old-rt"))
    assert token.ok.access_token == "new"
    assert token.ok.refresh_token == "rotated"
    assert token.ok.identity_binding_proof == "verified-binding"
    assert persist.await_args.kwargs["identity_binding_proof"] == "verified-binding"


@pytest.mark.asyncio
async def test_cimd_refresh_on_fresh_replica_preserves_user_and_client_identity(monkeypatch):
    from litellm.types.mcp_server.mcp_server_manager import MCPServer

    monkeypatch.setenv("PROXY_BASE_URL", "https://gateway.example.com")
    server = MCPServer.model_validate(
        {
            "server_id": "srv",
            "name": "srv",
            "server_name": "srv",
            "transport": "http",
            "url": "https://mcp.example.com/mcp",
            "auth_type": "oauth2",
            "oauth2_flow": "authorization_code",
            "token_url": "https://idp.example.com/token",
            "client_id_metadata_document_supported": True,
        }
    )
    posted = []
    persisted = []
    refreshed = await _refresher(
        server=server,
        body={"access_token": "new-at", "expires_in": 3600},
        post_sink=posted,
        persist_sink=persisted,
    ).refresh("alice", "srv", OAuthToken(access_token="old-at", refresh_token="old-rt"))
    assert isinstance(refreshed, Ok)
    assert refreshed.ok.access_token == "new-at"
    assert posted == [
        (
            "https://idp.example.com/token",
            {
                "grant_type": "refresh_token",
                "refresh_token": "old-rt",
                "client_id": "https://gateway.example.com/oauth/client-metadata.json",
            },
            {},
        )
    ]
    assert persisted == [("alice", "srv", "new-at", "old-rt", 3600, ())]
    assert server.client_id is None


@pytest.mark.asyncio
async def test_saved_cimd_identity_refreshes_without_discovery(monkeypatch):
    from litellm.proxy.mcp_server.outbound_credentials.v2_token_store import V2PerUserTokenStore
    from litellm.types.mcp_server.mcp_server_manager import MCPServer

    monkeypatch.setenv("PROXY_BASE_URL", "https://gateway.example.com")
    identity = "https://gateway.example.com/oauth/client-metadata.json"
    stored = {"access_token": "old", "refresh_token": "old-rt", "cimd_client_id": identity}

    async def read_credential(user_id, server_id):
        assert (user_id, server_id) == ("alice", "srv")
        return stored

    async def persist(user_id, server_id, access_token, refresh_token, expires_in, scopes, **metadata):
        assert (user_id, server_id, access_token) == ("alice", "srv", "new")
        assert metadata["cimd_client_id"] == identity
        return True

    async def post(url, form, headers):
        assert url == "https://idp.example.com/token"
        assert form["client_id"] == identity
        assert "client_secret" not in form
        assert "Authorization" not in headers
        return AuthorizationCodeTokenSuccess(body={"access_token": "new", "refresh_token": "rotated"})

    server = MCPServer(
        server_id="srv",
        name="srv",
        transport="http",
        auth_type="oauth2",
        oauth2_flow="authorization_code",
        authorization_url="https://idp.example.com/authorize",
        token_url="https://idp.example.com/token",
    )
    token = await V2PerUserTokenStore(read_credential).fetch("alice", "srv")
    assert token is not None
    refreshed = await AuthorizationCodeRefresher(lambda _: server, post, persist).refresh("alice", "srv", token)
    assert isinstance(refreshed, Ok)
    assert refreshed.ok.access_token == "new"
    assert refreshed.ok.refresh_token == "rotated"
    assert refreshed.ok.cimd_client_id == identity


@pytest.mark.asyncio
async def test_invalid_grant_revokes_only_the_failed_credential_generation():
    from litellm.proxy.mcp_server.outbound_credentials.authz_code_refresher import AuthorizationCodeTokenDenied

    revoked: list[tuple[str, str, str, str | None]] = []

    async def endpoint(url: str, form: dict[str, str], headers: dict[str, str]) -> AuthorizationCodeTokenDenied:
        return AuthorizationCodeTokenDenied(
            status_code=400, body={"error": "invalid_grant"}, detail="token endpoint returned HTTP 400"
        )

    async def revoke(user_id: str, server_id: str, access_token: str, refresh_token: str | None) -> None:
        revoked.append((user_id, server_id, access_token, refresh_token))

    refresher: Final = AuthorizationCodeRefresher(_lookup(_Server()), endpoint, _recording_persist([]), revoke=revoke)
    outcome: Final = await refresher.refresh("alice", "srv", OAuthToken("old-at", refresh_token="dead-rt"))
    assert isinstance(outcome, Error)
    assert outcome.error.tag == "unauthorized"
    assert revoked == [("alice", "srv", "old-at", "dead-rt")]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "status, body, expected, should_revoke",
    [
        (500, {"error": "temporarily_unavailable"}, "upstream_unavailable", False),
        (500, {"error": "invalid_grant"}, "upstream_unavailable", False),
        (500, {"error": {}}, "upstream_unavailable", False),
        (429, {"error": "rate_limited"}, "upstream_unavailable", False),
        (400, {"error": "server_error"}, "upstream_unavailable", False),
        (400, {"error": "temporarily_unavailable"}, "upstream_unavailable", False),
        (200, {}, "upstream_unavailable", False),
        (401, {"error": "invalid_client"}, "misconfigured", False),
        (400, {"error": "unsupported_grant_type"}, "misconfigured", False),
        (400, {"error": "invalid_target"}, "misconfigured", False),
        (401, {}, "misconfigured", False),
        (401, {"error": "invalid_grant"}, "unauthorized", True),
        (403, {"error": "invalid_grant"}, "unauthorized", True),
        (403, {"error": "access_denied"}, "misconfigured", False),
        (403, {"error": "invalid_client"}, "misconfigured", False),
        (403, {"error": "unauthorized_client"}, "unauthorized", False),
        (403, {"error": "temporarily_unavailable"}, "upstream_unavailable", False),
        (403, {}, "misconfigured", False),
        (400, {}, "upstream_unavailable", False),
        (400, {"error": "invalid_request"}, "upstream_unavailable", False),
        (401, {"error": "access_denied"}, "upstream_unavailable", False),
        (400, {"error": "unauthorized_client"}, "unauthorized", False),
        (400, {"error": []}, "upstream_unavailable", False),
        (400, {"errors": ["Bad Request"]}, "upstream_unavailable", False),
        *((400, {"error": code}, "unauthorized", True) for code in _DEAD_GRANT_CODES),
    ],
)
async def test_transient_client_and_dead_refresh_failures_keep_their_error_classes(
    status: int, body: dict[str, object], expected: str, should_revoke: bool
) -> None:
    from litellm.proxy.mcp_server.outbound_credentials.authz_code_refresher import AuthorizationCodeTokenDenied

    revoked: list[tuple[str, str, str, str | None]] = []

    async def revoke(user_id: str, server_id: str, access_token: str, refresh_token: str | None) -> None:
        revoked.append((user_id, server_id, access_token, refresh_token))

    async def endpoint(url: str, form: dict[str, str], headers: dict[str, str]) -> AuthorizationCodeTokenDenied:
        return AuthorizationCodeTokenDenied(status_code=status, body=body, detail="denied")

    refresher: Final = AuthorizationCodeRefresher(_lookup(_Server()), endpoint, _recording_persist([]), revoke=revoke)
    outcome: Final = await refresher.refresh("alice", "srv", OAuthToken("old-at", refresh_token="rt"))
    assert isinstance(outcome, Error)
    assert outcome.error.tag == expected
    assert revoked == ([("alice", "srv", "old-at", "rt")] if should_revoke else [])


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "body, expected, should_revoke",
    [
        (
            {"error": "bad_refresh_token", "error_description": "The refresh token passed is incorrect."},
            "unauthorized",
            True,
        ),
        ({"ok": False, "error": "invalid_refresh_token"}, "unauthorized", True),
        ({"ok": False}, "upstream_unavailable", False),
        ({"error": "unauthorized_client"}, "unauthorized", False),
        ({"error": "invalid_client"}, "misconfigured", False),
        ({"error": "incorrect_client_credentials"}, "misconfigured", False),
        ({"error": "invalid_client_id"}, "misconfigured", False),
        ({"error": "bad_client_secret"}, "misconfigured", False),
        ({"error": "unsupported_grant_type"}, "misconfigured", False),
        ({"error": "server_error"}, "upstream_unavailable", False),
        ({"error": "temporarily_unavailable"}, "upstream_unavailable", False),
        ({}, "upstream_unavailable", False),
    ],
)
async def test_http_200_error_bodies_without_access_token_classify_by_error(
    body: dict[str, object], expected: str, should_revoke: bool
) -> None:
    revoked: Final[list[tuple[str, str, str, str | None]]] = []

    async def revoke(user_id: str, server_id: str, access_token: str, refresh_token: str | None) -> None:
        revoked.append((user_id, server_id, access_token, refresh_token))

    refresher: Final = AuthorizationCodeRefresher(
        _lookup(_Server()), _endpoint(body), _recording_persist([]), revoke=revoke
    )
    outcome: Final = await refresher.refresh("alice", "srv", OAuthToken("old-at", refresh_token="rt"))
    assert isinstance(outcome, Error)
    assert outcome.error.tag == expected
    assert revoked == ([("alice", "srv", "old-at", "rt")] if should_revoke else [])


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "refused_since, error, expected, recorded, revoked",
    [
        (None, None, "upstream_unavailable", [("alice", "srv", "old-at", "rt", 1000.0)], []),
        (700.1, None, "upstream_unavailable", [], []),
        (700.0, None, "unauthorized", [], [("alice", "srv", "old-at", "rt")]),
        (None, "invalid_grant", "unauthorized", [], [("alice", "srv", "old-at", "rt")]),
        (1.0, "temporarily_unavailable", "upstream_unavailable", [], []),
        (1.0, "invalid_client", "misconfigured", [], []),
    ],
)
async def test_unclear_refusal_ends_the_login_only_after_the_grace_period(
    refused_since: float | None,
    error: str | None,
    expected: str,
    recorded: list[tuple[str, str, str, str, float]],
    revoked: list[tuple[str, str, str, str | None]],
) -> None:
    from litellm.proxy.mcp_server.outbound_credentials.authz_code_refresher import AuthorizationCodeTokenDenied

    notes: Final[list[tuple[str, str, str, str, float]]] = []
    ended: Final[list[tuple[str, str, str, str | None]]] = []

    async def endpoint(url: str, form: dict[str, str], headers: dict[str, str]) -> AuthorizationCodeTokenDenied:
        return AuthorizationCodeTokenDenied(status_code=400, body={"error": error} if error else {}, detail="denied")

    async def record(user_id: str, server_id: str, access_token: str, refresh_token: str, since: float) -> None:
        notes.append((user_id, server_id, access_token, refresh_token, since))

    async def revoke(user_id: str, server_id: str, access_token: str, refresh_token: str | None) -> None:
        ended.append((user_id, server_id, access_token, refresh_token))

    refresher: Final = AuthorizationCodeRefresher(
        _lookup(_Server()),
        endpoint,
        _recording_persist([]),
        revoke=revoke,
        record_refusal=record,
        clock=lambda: 1000.0,
    )
    outcome: Final = await refresher.refresh(
        "alice", "srv", OAuthToken("old-at", refresh_token="rt", refresh_refused_since=refused_since)
    )
    assert isinstance(outcome, Error)
    assert (outcome.error.tag, notes, ended) == (expected, recorded, revoked)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "body, logged",
    [
        (
            {"error": "invalid_grant", "error_description": "stub-refresh was revoked"},
            "error=invalid_grant; ending login",
        ),
        ({"error": "invalid_request", "stub-refresh": "stubsecret"}, "error=invalid_request; keeping login"),
        ({"errors": ["Bad Request"]}, "error=none; keeping login"),
        ({"error": "stub-refresh"}, "error=unlisted; keeping login"),
        ({"error": "invalid_client_stubsecret"}, "error=unlisted; keeping login"),
        ({"error": {"code": "stub-refresh"}}, "error=unlisted; keeping login"),
    ],
)
async def test_refused_refresh_logs_the_provider_reason_without_the_token(
    body: dict[str, object], logged: str, caplog: pytest.LogCaptureFixture
) -> None:
    from litellm.proxy.mcp_server.outbound_credentials.authz_code_refresher import AuthorizationCodeTokenDenied

    async def endpoint(url: str, form: dict[str, str], headers: dict[str, str]) -> AuthorizationCodeTokenDenied:
        return AuthorizationCodeTokenDenied(status_code=400, body=body, detail="denied")

    refresher: Final = AuthorizationCodeRefresher(
        _lookup(_Server(client_secret="stubsecret")), endpoint, _recording_persist([])
    )
    with caplog.at_level("WARNING", logger="LiteLLM"):
        await refresher.refresh("alice", "srv", OAuthToken("old-at", refresh_token="stub-refresh"))
    assert f"HTTP 400, {logged}" in caplog.text
    assert not any(secret in caplog.text for secret in ("stub-refresh", "stubsecret", "old-at"))
