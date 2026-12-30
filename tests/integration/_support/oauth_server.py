"""OAuth 2.1 authorization-server double: metadata, DCR, PKCE authorization code, refresh, client credentials,
token exchange and revocation, every request recorded."""

import base64
import hashlib
import json
import secrets
import threading
import uuid
from collections.abc import Callable, Generator
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Final
from urllib.parse import parse_qs, urlencode, urlsplit

from integration._support.client import JSON_OBJECT
from integration._support.wire import Reply, Request, Wire, wire_server

TOKEN_EXCHANGE: Final = "urn:ietf:params:oauth:grant-type:token-exchange"


@dataclass(frozen=True, slots=True)
class Consent:
    client_id: str | None
    redirect_uri: str
    subject: str
    secret: str | None = field(default="test-client-secret", repr=False)
    auth_method: str = "client_secret_post"


@dataclass(slots=True)
class AuthorizationServer:
    wire: Wire
    clients: dict[str, str] = field(default_factory=dict)
    rotated_secrets: dict[str, str] = field(default_factory=dict)
    codes: dict[str, dict[str, str]] = field(default_factory=dict)
    access_tokens: dict[str, dict[str, str]] = field(default_factory=dict)
    refresh_tokens: dict[str, dict[str, str]] = field(default_factory=dict)
    revoked: set[str] = field(default_factory=set)
    auth_methods: list[str] = field(default_factory=list)
    refresh_failures: int = 0
    refresh_invalid_grant_started: threading.Event = field(default_factory=threading.Event)
    refresh_invalid_grant_release: threading.Event | None = None
    lock: threading.Lock = field(default_factory=threading.Lock)
    mint: Callable[[str], str] | None = None
    granted_scope: Callable[[str], str] | None = None
    authorization_code_expires_in: int | None = 3600
    invalid_grant_status: int = 400

    @property
    def issuer(self) -> str:
        return self.wire.url

    def drain(self) -> tuple[Request, ...]:
        return self.wire.drain()

    def token_requests(self) -> tuple[dict[str, str], ...]:
        return tuple(
            {name: values[0] for name, values in parse_qs(item.body.decode()).items()}
            for item in self.drain()
            if item.target.startswith("/token")
        )

    def is_live(self, token: str) -> bool:
        with self.lock:
            return token in self.access_tokens and token not in self.revoked

    def revoke_access_token(self, token: str) -> None:
        with self.lock:
            self.revoked.add(token)

    def revoke_refresh_tokens(self) -> None:
        with self.lock:
            self.refresh_tokens.clear()

    def rotate_client_secret(self, client_id: str, secret: str) -> None:
        with self.lock:
            self.rotated_secrets[client_id] = secret

    def fail_next_refreshes(self, count: int) -> None:
        with self.lock:
            self.refresh_failures = count

    def hold_invalid_grant_refreshes_until(self, release: threading.Event) -> None:
        with self.lock:
            self.refresh_invalid_grant_release = release

    def issue(self, grant: str, client_id: str, subject: str, scope: str) -> dict[str, object]:
        access: Final = self.mint(grant) if self.mint is not None else f"at-{grant}-{secrets.token_urlsafe(8)}"
        refresh: Final = f"rt-{secrets.token_urlsafe(8)}"
        with self.lock:
            self.access_tokens[access] = {"client_id": client_id, "subject": subject, "scope": scope, "grant": grant}
            self.refresh_tokens[refresh] = {"client_id": client_id, "subject": subject, "scope": scope}
        expires_in: Final = self.authorization_code_expires_in if grant == "authorization_code" else 3600
        return {
            "access_token": access,
            "token_type": "Bearer",
            **({"expires_in": expires_in} if expires_in is not None else {}),
            "refresh_token": refresh,
            "scope": self.granted_scope(scope) if self.granted_scope is not None else scope,
        }

    def consume_refresh(self, refresh_token: str) -> tuple[bool, dict[str, str] | None]:
        with self.lock:
            if self.refresh_failures > 0:
                self.refresh_failures -= 1
                return True, None
            return False, self.refresh_tokens.pop(refresh_token, None)


def _pkce_matches(challenge: str, verifier: str) -> bool:
    digest: Final = hashlib.sha256(verifier.encode()).digest()
    return base64.urlsafe_b64encode(digest).rstrip(b"=").decode() == challenge


def _json(status: int, body: dict[str, object]) -> Reply:
    return Reply(status=status, body=json.dumps(body).encode())


def _client_credentials(request: Request, form: dict[str, str]) -> tuple[str, str | None]:
    header: Final = request.headers.get("authorization", "")
    if header.lower().startswith("basic "):
        decoded: Final = base64.b64decode(header.split(" ", 1)[1]).decode()
        client_id, _, secret = decoded.partition(":")
        return client_id, secret
    return form.get("client_id", ""), form.get("client_secret")


@contextmanager
def oauth_server(
    *,
    consent: Consent | None = None,
    scopes: tuple[str, ...] = ("tools.read", "tools.call"),
    mint: Callable[[str], str] | None = None,
    granted_scope: Callable[[str], str] | None = None,
    authorization_code_expires_in: int | None = 3600,
    invalid_grant_status: int = 400,
) -> Generator[AuthorizationServer]:
    """``mint(grant)``, when given, chooses each issued access token instead of a random one.
    ``granted_scope(requested)``, when given, is the ``scope`` the token response reports."""
    holder: list[AuthorizationServer] = []

    def respond(request: Request) -> Reply:
        server: Final = holder[0]
        path: Final = urlsplit(request.target).path
        query: Final = {name: values[0] for name, values in parse_qs(urlsplit(request.target).query).items()}
        form: Final = {name: values[0] for name, values in parse_qs(request.body.decode()).items()}
        if path.startswith("/.well-known/oauth-authorization-server") or path == "/.well-known/openid-configuration":
            return _json(
                200,
                {
                    "issuer": server.issuer,
                    "authorization_endpoint": server.issuer + "/authorize",
                    "token_endpoint": server.issuer + "/token",
                    "registration_endpoint": server.issuer + "/register",
                    "revocation_endpoint": server.issuer + "/revoke",
                    "introspection_endpoint": server.issuer + "/introspect",
                    "scopes_supported": list(scopes),
                    "response_types_supported": ["code"],
                    "grant_types_supported": [
                        "authorization_code",
                        "refresh_token",
                        "client_credentials",
                        TOKEN_EXCHANGE,
                    ],
                    "code_challenge_methods_supported": ["S256"],
                    "token_endpoint_auth_methods_supported": ["client_secret_post", "client_secret_basic", "none"],
                },
            )
        if path == "/register" and request.method == "POST":
            metadata: Final = JSON_OBJECT.validate_json(request.body or b"{}")
            registered_id: Final = f"dcr-{uuid.uuid4().hex[:12]}"
            secret: Final = f"secret-{secrets.token_urlsafe(8)}"
            with server.lock:
                server.clients[registered_id] = secret
            return _json(
                201,
                {
                    "client_id": registered_id,
                    "client_secret": secret,
                    "client_id_issued_at": 0,
                    "redirect_uris": metadata.get("redirect_uris", []),
                    "grant_types": metadata.get("grant_types", ["authorization_code"]),
                    "token_endpoint_auth_method": metadata.get("token_endpoint_auth_method") or "client_secret_post",
                },
            )
        if path == "/authorize" and (request.method == "GET" or (consent and request.method == "POST")):
            missing: Final = tuple(
                name for name in ("client_id", "redirect_uri", "code_challenge", "state") if name not in query
            )
            if missing or query.get("code_challenge_method", "S256") != "S256" or query.get("response_type") != "code":
                return _json(400, {"error": "invalid_request", "missing": list(missing), "received": query})
            if consent:
                with server.lock:
                    valid_client: Final = (
                        query["client_id"] in server.clients
                        if consent.client_id is None
                        else query["client_id"] == consent.client_id
                    )
                if not valid_client or query["redirect_uri"] != consent.redirect_uri:
                    return _json(400, {"error": "invalid_request"})
                if request.method == "GET":
                    return Reply(
                        content_type="text/html",
                        body=(
                            b'<form method="post"><h1>Allow tool access?</h1>'
                            b'<button name="decision" value="approve">Approve</button>'
                            b'<button name="decision" value="deny">Deny</button></form>'
                        ),
                    )
                if form.get("decision") == "deny":
                    denial: Final = urlencode({"state": query["state"], "error": "access_denied"})
                    return Reply(status=303, headers={"location": f"{consent.redirect_uri}?{denial}"})
                if form.get("decision") != "approve":
                    return _json(400, {"error": "invalid_request"})
            code: Final = f"code-{secrets.token_urlsafe(8)}"
            with server.lock:
                server.codes[code] = {
                    "client_id": query["client_id"],
                    "redirect_uri": query["redirect_uri"],
                    "code_challenge": query["code_challenge"],
                    "scope": query.get("scope", " ".join(scopes)),
                }
            location: Final = (
                query["redirect_uri"]
                + ("&" if "?" in query["redirect_uri"] else "?")
                + urlencode({"code": code, "state": query["state"]})
            )
            return Reply(status=302, body=b"", headers={"location": location})
        if path == "/token" and request.method == "POST":
            grant: Final = form.get("grant_type", "")
            client_id, client_secret = _client_credentials(request, form)
            if grant == "authorization_code":
                with server.lock:
                    issued: Final = server.codes.pop(form.get("code", ""), None)
                if issued is None:
                    return _json(400, {"error": "invalid_grant", "error_description": "unknown or reused code"})
                if issued["client_id"] != client_id:
                    return _json(400, {"error": "invalid_client", "error_description": "code issued to another client"})
                if not _pkce_matches(issued["code_challenge"], form.get("code_verifier", "")):
                    return _json(400, {"error": "invalid_grant", "error_description": "pkce verifier mismatch"})
                if consent:
                    method: Final = (
                        "client_secret_basic"
                        if "authorization" in request.headers
                        else "client_secret_post"
                        if client_secret
                        else "none"
                    )
                    with server.lock:
                        valid_token_client: Final = (
                            client_id in server.clients if consent.client_id is None else client_id == consent.client_id
                        )
                        expected_secret: Final = (
                            server.clients.get(client_id) if consent.client_id is None else consent.secret
                        )
                    secret_matches: Final = method == "none" or client_secret == expected_secret
                    if (
                        not valid_token_client
                        or not secret_matches
                        or method != consent.auth_method
                        or form.get("redirect_uri") != consent.redirect_uri
                    ):
                        return _json(400, {"error": "invalid_client"})
                    with server.lock:
                        server.auth_methods.append(method)
                subject_id: Final = consent.subject if consent else "integration-user"
                return _json(200, server.issue("authorization_code", client_id, subject_id, issued["scope"]))
            if grant == "refresh_token":
                with server.lock:
                    expected_refresh_secret: Final = server.rotated_secrets.get(client_id)
                if expected_refresh_secret is not None and expected_refresh_secret != client_secret:
                    return _json(
                        401, {"error": "invalid_client", "error_description": "refresh client authentication failed"}
                    )
                transient_failure, known = server.consume_refresh(form.get("refresh_token", ""))
                if transient_failure:
                    return _json(
                        500, {"error": "temporarily_unavailable", "error_description": "scripted token endpoint outage"}
                    )
                if known is None:
                    server.refresh_invalid_grant_started.set()
                    release: Final = server.refresh_invalid_grant_release
                    if release is not None:
                        release.wait(10)
                    return _json(
                        server.invalid_grant_status,
                        {"error": "invalid_grant", "error_description": "unknown refresh token"},
                    )
                return _json(200, server.issue("refresh_token", known["client_id"], known["subject"], known["scope"]))
            if grant == "client_credentials":
                with server.lock:
                    expected: Final = server.clients.get(client_id)
                if not client_id or (expected is not None and expected != client_secret) or not client_secret:
                    return _json(401, {"error": "invalid_client"})
                return _json(200, server.issue("client_credentials", client_id, client_id, form.get("scope", "")))
            if grant == TOKEN_EXCHANGE:
                subject: Final = form.get("subject_token", "")
                if not subject:
                    return _json(400, {"error": "invalid_request", "error_description": "subject_token required"})
                if not client_id:
                    return _json(401, {"error": "invalid_client"})
                exchanged: Final = server.issue(
                    "token_exchange", client_id, f"exchanged:{subject}", form.get("scope", "")
                )
                return _json(200, {**exchanged, "issued_token_type": "urn:ietf:params:oauth:token-type:access_token"})
            return _json(400, {"error": "unsupported_grant_type", "grant_type": grant})
        if path == "/revoke" and request.method == "POST":
            with server.lock:
                server.revoked.add(form.get("token", ""))
            return Reply(status=200, body=b"{}")
        if path == "/introspect" and request.method == "POST":
            token: Final = form.get("token", "")
            with server.lock:
                info: Final = server.access_tokens.get(token)
                active: Final = info is not None and token not in server.revoked
            return _json(200, {"active": active, **(info or {})})
        return _json(404, {"error": "not_found", "path": path, "method": request.method})

    with wire_server(respond) as wire:
        holder.append(
            AuthorizationServer(
                wire,
                mint=mint,
                granted_scope=granted_scope,
                authorization_code_expires_in=authorization_code_expires_in,
                invalid_grant_status=invalid_grant_status,
            )
        )
        yield holder[0]
