"""Exceptions raised by the LiteLLM MCP proxy."""

from typing import Final
from urllib.parse import quote

from fastapi import HTTPException

from litellm.proxy.mcp_server.oauth_utils import encode_upstream_scope, well_known_root_suffix

TOKEN_EXCHANGE_SUBJECT_ERROR: Final = (
    "Missing or invalid subject token. Authenticate with your identity provider and send its token "
    "in the Authorization Bearer header. LiteLLM API keys and Admin UI sessions cannot be used for token exchange."
)


class MCPServerURLCredentialsError(HTTPException):
    """A fixed, sanitized URL-credential migration error safe for operator previews."""

    def __init__(self) -> None:
        super().__init__(
            status_code=500,
            detail=(
                "misconfigured: auth_type none cannot be used with credentials embedded in the upstream URL; "
                "remove them from the URL and configure Basic Auth with auth_type: basic and "
                "auth_value: username:password"
            ),
        )


class MCPOAuthEndpointRefused(HTTPException):
    def __init__(self, field: str) -> None:
        self.field = field
        super().__init__(status_code=503, detail=f"OAuth {field} was refused")


class MCPUpstreamAuthError(Exception):
    """Raised when an upstream MCP server returns an authentication failure
    (typically HTTP 401) and the gateway should surface it transparently to
    the client instead of swallowing it.

    Relevant for MCP servers that delegate OAuth to the upstream server,
    including pass-through servers and OAuth2 servers with
    ``delegate_auth_to_upstream`` enabled. The gateway converts this exception
    into an HTTP 401 response on single-server routes, preserving any
    ``WWW-Authenticate`` challenge emitted by the upstream so standards-
    compliant MCP clients can trigger the upstream OAuth flow.
    """

    def __init__(
        self,
        status_code: int,
        www_authenticate: str | None,
        server_name: str,
        required_scope: str | None = None,
        server_id: str | None = None,
        public_detail: object = None,
        managed_reauth: bool = False,
        local_challenge: bool = False,
        client_reauth: bool = False,
    ) -> None:
        self.status_code = status_code
        self.www_authenticate = www_authenticate
        self.server_name = server_name
        self.required_scope = required_scope
        self.server_id = server_id
        self.public_detail = TOKEN_EXCHANGE_SUBJECT_ERROR if public_detail == TOKEN_EXCHANGE_SUBJECT_ERROR else None
        self.managed_reauth = managed_reauth
        self.local_challenge = local_challenge
        self.client_reauth = client_reauth
        super().__init__(f"Upstream MCP server {server_name!r} returned {status_code}")

    def to_http_exception(
        self,
        base_url: str | None = None,
        request_path: str | None = None,
    ) -> HTTPException:
        """Convert this upstream-auth error into an ``HTTPException`` that
        preserves the upstream status code and any ``WWW-Authenticate``
        challenge, so standards-compliant MCP clients can trigger the
        upstream OAuth flow.

        When the upstream 401 omits ``WWW-Authenticate`` (non-compliant per
        RFC 7235 §3.1) we fabricate a ``Bearer resource_metadata=`` challenge
        that points at the gateway's well-known endpoint for this server, so
        MCP clients can still initiate RFC 9728 discovery against the upstream
        IdP via the gateway's proxied metadata. Callers must pass ``base_url``
        (the gateway origin, no trailing slash) so the fabricated URI is
        absolute as RFC 9728 §3.2 requires; if ``base_url`` is missing we
        skip fabrication entirely rather than emit a relative URI that strict
        clients reject in the Bearer challenge.

        When ``request_path`` is supplied and matches the legacy
        ``/{server_name}/mcp`` MCP transport route, the fabricated URI uses
        the matching legacy well-known form
        ``/.well-known/oauth-protected-resource/{server_name}/mcp``. Otherwise
        we default to the standard form
        ``/.well-known/oauth-protected-resource/mcp/{server_name}``. This
        keeps the ``resource_metadata`` URI aligned with the resource pattern
        the client originally targeted, matching the path-aware behaviour of
        ``get_passthrough_resource_metadata_url`` in ``oauth_utils.py``.
        """
        use_aggregate_metadata: Final = (
            not self.local_challenge
            and (self.required_scope is not None or self.managed_reauth)
            and request_path is not None
            and (
                request_path.rstrip("/") == "/mcp"
                or request_path.startswith("/toolset/")
                or ("," in request_path and "," not in self.server_name)
            )
        )
        requested_scope: Final = (
            " ".join(
                encode_upstream_scope(self.server_id or self.server_name, item) for item in self.required_scope.split()
            )
            if use_aggregate_metadata and self.required_scope
            else self.required_scope
        )
        prefix: Final = base_url.rstrip("/") if base_url else None
        name: Final = quote(self.server_name, safe="/:@!$&'()*+,;=")
        resource_metadata_url: Final = (
            (
                f"{prefix}/.well-known/oauth-protected-resource"
                if use_aggregate_metadata
                else f"{prefix}/.well-known/oauth-protected-resource{well_known_root_suffix()}/{name}/mcp"
                if request_path and request_path.startswith(f"/{self.server_name}/mcp")
                else f"{prefix}/.well-known/oauth-protected-resource{well_known_root_suffix()}/mcp/{name}"
            )
            if prefix and (self.status_code == 401 or self.required_scope is not None)
            else None
        )
        gateway_challenge: Final = (
            f'Bearer resource_metadata="{resource_metadata_url}"' if resource_metadata_url else None
        )
        challenge: Final = (
            gateway_challenge
            if self.managed_reauth
            else f"{gateway_challenge}, {self.www_authenticate.removeprefix('Bearer ')}"
            if self.local_challenge
            and gateway_challenge is not None
            and not (request_path and request_path.startswith("/mcp-rest"))
            and self.www_authenticate is not None
            and self.www_authenticate.startswith("Bearer ")
            else self.www_authenticate
            if self.www_authenticate is not None
            else gateway_challenge
        )
        scoped_challenge: Final = (
            (f'{challenge}, error="insufficient_scope"' if challenge else 'Bearer error="insufficient_scope"')
            + (f', scope="{requested_scope}"' if requested_scope else "")
            if self.required_scope is not None
            else challenge
        )
        detail: Final = self.public_detail or ("Forbidden" if self.status_code == 403 else "Unauthorized")
        return HTTPException(
            status_code=self.status_code,
            detail=detail,
            headers={"www-authenticate": scoped_challenge} if scoped_challenge else None,
        )


class MCPOpenApiUpstreamError(Exception):
    """An OpenAPI-backed MCP tool's upstream answered with a non-2xx that is not a 401.

    Carries the status only. The upstream's response body is deliberately dropped rather than served
    as tool content: it crosses a trust boundary and may hold prose, urls, or an error document that
    reads as data, which is how these failures came to be reported as successful tool output. This
    matches ``outcome_wire_value``'s contract for listing faults, category and status and nothing
    else. A 401 is raised as ``MCPUpstreamAuthError`` instead, so the caller learns to
    re-authenticate; every other status stays here, mirroring the regular MCP path where a 403
    deliberately does not produce a challenge.
    """

    def __init__(self, status_code: int, server_name: str) -> None:
        self.status_code = status_code
        self.server_name = server_name
        super().__init__(f"upstream returned HTTP {status_code}")


class MCPToolResultError(Exception):
    """An MCP tool call completed with ``isError=True`` in its result.

    Never raised on the wire path: streamable HTTP MCP correctly returns tool
    failures as HTTP 200 with ``result.isError: true`` per the MCP spec. This
    exception only drives the standard failure logging (``status="failure"``
    payload, OTel ERROR span) for such results.

    Lives here rather than ``utils.py`` deliberately: tests reload ``utils``
    to re-read its env-derived constants, and a reload would fork this class
    into two identities, breaking ``isinstance`` checks against instances
    created before the reload.
    """

    def __init__(self, message: str, *, answered_to_model: bool = False) -> None:
        super().__init__(message)
        self.answered_to_model: Final = answered_to_model


class MCPToolNotFoundError(ValueError):
    """The upstream listed its tools and the called one is not among them."""


class MCPServerListError(Exception):
    """Carrier for a classified per-server listing fault (``faults.list_outcomes.ServerListFault``).

    Raised where a server fetch used to silently return an empty tool list, so each boundary can
    apply its own policy: the aggregate listing absorbs it into that server's outcome, while
    single-server routes relay a truthful HTTP status instead of empty-success. The fault value is
    typed as ``object`` here only to avoid a circular import with the faults package; construction
    sites always pass a ``ServerListFault``.
    """

    def __init__(self, fault: object, server_name: str) -> None:
        self.fault = fault
        self.server_name = server_name
        super().__init__(f"Listing tools from MCP server {server_name!r} failed")
