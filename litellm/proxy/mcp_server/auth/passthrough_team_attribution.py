from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from hashlib import sha256
from itertools import chain
from typing import Final, Literal

from fastapi import HTTPException
from starlette.types import Scope
from typing_extensions import assert_never

from litellm.proxy.auth import jwt as proxy_jwt
from litellm.proxy.auth.core import TEAM_HEADER, proxy_settings
from litellm.proxy.mcp_server.oauth_utils import get_passthrough_www_authenticate
from litellm.proxy.mcp_server.utils import lookup_mcp_server_auth_in_headers
from litellm.types.mcp import MCPTransport
from litellm.types.mcp_server.mcp_server_manager import MCPServer
from litellm.types.proxy.auth.user_api_key_auth import MCPPassthroughAttribution


class AttributionBearerRequired(HTTPException):
    def __init__(self, scope: Scope, target: MCPServer, target_name: str, *, invalid_token: bool) -> None:
        self.target: Final = target
        super().__init__(
            status_code=401,
            detail="Invalid bearer token for team attribution.",
            headers={
                "WWW-Authenticate": get_passthrough_www_authenticate(
                    scope,
                    target_name if "/" not in target_name else target.server_id,
                    invalid_token=invalid_token,
                )
            },
        )


@dataclass(frozen=True, slots=True)
class AttributionChallenge:
    target: MCPServer
    target_name: str
    invalid_token: bool


@dataclass(frozen=True, slots=True)
class AttributionRejection:
    status_code: Literal[400, 403]
    detail: str


def attribution_http_exception(failure: AttributionChallenge | AttributionRejection, scope: Scope) -> HTTPException:
    match failure:
        case AttributionChallenge(target, target_name, invalid_token):
            return AttributionBearerRequired(scope, target, target_name, invalid_token=invalid_token)
        case AttributionRejection(status_code, detail):
            return HTTPException(status_code=status_code, detail=detail)
        case _:
            assert_never(failure)


def has_alternate_authorization(
    target: MCPServer,
    server_auth_headers: Mapping[str, dict[str, str]],
) -> bool:
    target_auth: Final = lookup_mcp_server_auth_in_headers(
        server_auth_headers, alias=target.alias, server_name=target.server_name, access_groups=target.access_groups
    )
    scoped_headers: Final = target_auth if isinstance(target_auth, dict) else {}
    return any(name.lower() == "authorization" for name in chain(scoped_headers, target.static_headers or {}))


def _validate_upstream(
    target: MCPServer,
    authorization_headers: Sequence[str],
    forwarded_authorization: str | None,
    deprecated_mcp_auth: str | None,
    server_auth_headers: Mapping[str, dict[str, str]],
) -> AttributionRejection | None:
    has_conflicting_headers: Final = len(authorization_headers) > 1 or (
        forwarded_authorization is not None and forwarded_authorization not in authorization_headers
    )
    if deprecated_mcp_auth or has_alternate_authorization(target, server_auth_headers) or has_conflicting_headers:
        return AttributionRejection(400, "Team attribution requires one upstream Authorization header.")
    if target.transport == MCPTransport.stdio:
        return AttributionRejection(400, "Team attribution requires an HTTP or SSE upstream.")
    if target.spec_path:
        return AttributionRejection(400, "Team attribution requires a native MCP upstream.")
    return None


async def resolve_passthrough_team(
    selected_teams: Sequence[str],
    *,
    targets: Sequence[tuple[str, MCPServer]],
    authorization_headers: Sequence[str],
    forwarded_authorization: str | None,
    deprecated_mcp_auth: str | None,
    server_auth_headers: Mapping[str, dict[str, str]],
) -> MCPPassthroughAttribution | AttributionChallenge | AttributionRejection | None:
    from litellm.proxy import proxy_server  # noqa: PLC0415  # proxy startup imports MCP

    grants: Final = proxy_server.litellm_jwtauth.mcp_passthrough_team_grants
    # Aggregate discovery withholds a request-wide bearer from fan-out. Let
    # the ordinary multi-server credential rules handle it without attribution.
    if not grants or not selected_teams or len(targets) != 1:
        return None
    if len(selected_teams) != 1:
        return AttributionRejection(400, f"Send only one {TEAM_HEADER} header.")
    team_id: Final = selected_teams[0]
    target_name, target = targets[0]

    upstream_rejection: Final = _validate_upstream(
        target, authorization_headers, forwarded_authorization, deprecated_mcp_auth, server_auth_headers
    )
    if upstream_rejection is not None:
        return upstream_rejection

    authorization: Final = next(iter(authorization_headers), "")
    scheme, _, token = authorization.partition(" ")
    if scheme.lower() != "bearer" or not token.strip():
        return AttributionChallenge(target, target_name, invalid_token=False)

    claims: Final = await proxy_jwt.verify_assertion(
        proxy_settings(),
        token.strip(),
        tuple(grant.audience for grant in grants),
        ("iss", "aud", "exp", "oid"),
    )
    if isinstance(claims, proxy_jwt.AssertionRejection):
        return AttributionChallenge(target, target_name, invalid_token=True)

    if not any(
        grant.issuer == claims.get("iss")
        and grant.audience == claims.get("aud")
        and grant.principal_object_id == claims.get("oid")
        and team_id in grant.team_ids
        for grant in grants
    ):
        return AttributionRejection(403, "The bearer token does not allow attribution to this team.")

    return MCPPassthroughAttribution(
        selected_team_id=team_id,
        server_id=target.server_id,
        authorization_digest=sha256(authorization.encode()).digest(),
    )
