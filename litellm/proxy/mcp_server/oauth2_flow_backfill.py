"""Startup backfill for oauth2 MCP server rows persisted before oauth2_flow was written.

Rows created before the write-side stamps (DCR persist, UI create, REST create) carry a
null ``oauth2_flow`` and rely on read-time field-shape inference, which cannot tell a
DCR-registered interactive server from an M2M server unless endpoint discovery succeeds
first. This backfill classifies each null row once, at rest, using signals inference
never had, and persists the result so the read path never has to infer again.

Signal order, strongest first:

1. Per-user OAuth token rows exist for the server: only the interactive flow mints
   per-user tokens, so this is definitive and immune to the discovery trap. BYOK API
   keys share the same table (``LiteLLM_MCPUserCredentials``), so only rows whose
   payload decodes as a ``type: oauth2`` token count as proof; bare keys and
   undecodable rows prove nothing about the flow.
2. ``authorization_url`` persisted: interactive needs a user-facing authorization
   endpoint; M2M (RFC 6749 section 4.4) never has one.
3. ``registration_url`` persisted: dynamic client registration (RFC 7591) exists to mint
   clients for the interactive flow; M2M servers are configured with static credentials.
4. ``token_url`` plus decryptable ``client_id`` and ``client_secret``: ambiguous, left
   unstamped. The shape is shared by M2M servers and DCR-registered interactive servers
   whose authorization endpoint lives only in discovery (registered but never signed
   in), so stamping client_credentials here could permanently route per-user traffic
   through the proxy's stored client credential. The row keeps working through the
   request-time backstop and a warning names it with the one-line fix (set oauth2_flow
   via the dashboard or ``PUT /v1/mcp/server``); a completed interactive sign-in also
   heals it via rule 1 at the next boot.
5. Anything else is interactive: matching how ``needs_user_oauth_token`` treats a null
   flow, so the stamp never changes runtime routing for rows no rule recognizes.

The backfill never stamps client_credentials: M2M is asserted by a human (config
requires it, the API accepts it, the dashboard sets it), mirroring the config-level
validation error. Runs before the first registry load on every boot and is idempotent:
a healed fleet has no null rows and the backfill exits after one query.
"""

import json
from collections import Counter
from collections.abc import Mapping, Sequence
from typing import Final, Literal, Protocol

from pydantic import JsonValue, TypeAdapter

from litellm._logging import verbose_proxy_logger
from litellm.litellm_core_utils.core_helpers import as_str_mapping
from litellm.proxy.mcp_server.db import (  # noqa: F401  # legacy module exports
    _decode_oauth_payload,  # pyright: ignore[reportPrivateUsage,reportUnusedImport]  # backwards-compatible package export
    decode_oauth_payload,
    decrypt_credentials,
)
from litellm.proxy.utils import PrismaClient
from litellm.repositories.rows.mcp_server import McpServerRowsRepository
from litellm.repositories.rows.mcp_user_credentials import McpUserCredentialsRowsRepository
from litellm.repositories.table_repositories import MCPUserCredentialsRepository
from litellm.types.mcp import MCPCredentials

OAuth2Flow = Literal["client_credentials", "authorization_code"]
BackfillRule = Literal[
    "per_user_tokens",
    "authorization_url",
    "registration_url",
    "ambiguous_m2m_shape",
    "interactive_default",
]

_BACKFILL_AUDIT_ACTOR: Final = "oauth2_flow_backfill"
_DECODED_JSON: Final = TypeAdapter(object)


class _MCPServerRow(Protocol):
    """The ``LiteLLM_MCPServerTable`` columns this backfill reads."""

    @property
    def server_id(self) -> str: ...

    @property
    def authorization_url(self) -> str | None: ...

    @property
    def registration_url(self) -> str | None: ...

    @property
    def token_url(self) -> str | None: ...

    @property
    def credentials(self) -> str | Mapping[str, JsonValue] | None: ...


class _MCPUserCredentialRow(Protocol):
    """The ``LiteLLM_MCPUserCredentials`` columns this backfill reads."""

    @property
    def server_id(self) -> str: ...

    @property
    def credential_b64(self) -> str: ...


class _MCPServerTable(Protocol):
    async def find_many(self, *, where: Mapping[str, object]) -> Sequence[_MCPServerRow]: ...

    async def update_many(self, *, where: Mapping[str, object], data: Mapping[str, str]) -> object: ...


class _MCPUserCredentialsTable(Protocol):
    async def find_many(self, *, where: Mapping[str, object]) -> Sequence[_MCPUserCredentialRow]: ...


def _mcp_server_table(prisma_client: PrismaClient) -> _MCPServerTable:
    """The MCP server table, typed so the untyped prisma client surface stops here."""
    return prisma_client.db.litellm_mcpservertable


def _mcp_user_credentials_table(prisma_client: PrismaClient) -> _MCPUserCredentialsTable:
    """The per-user MCP credential table, typed so the untyped prisma client surface stops here."""
    return MCPUserCredentialsRepository(prisma_client).table


def _decrypted_credentials(raw_credentials: str | Mapping[str, JsonValue] | None) -> MCPCredentials | None:
    if raw_credentials is None:
        return None
    parsed: Mapping[str, object] | None
    if isinstance(raw_credentials, str):
        try:
            parsed = as_str_mapping(_DECODED_JSON.validate_python(json.loads(raw_credentials)))
        except (ValueError, TypeError):
            return None
    else:
        parsed = raw_credentials if isinstance(raw_credentials, dict) else None
    if parsed is None:
        return None
    return decrypt_credentials(credentials=dict(parsed))


def classify_null_flow_row(
    *,
    has_per_user_tokens: bool,
    authorization_url: str | None,
    registration_url: str | None,
    token_url: str | None,
    credentials: MCPCredentials | None,
) -> tuple[OAuth2Flow | None, BackfillRule]:
    if has_per_user_tokens:
        return "authorization_code", "per_user_tokens"
    if authorization_url:
        return "authorization_code", "authorization_url"
    if registration_url:
        return "authorization_code", "registration_url"
    if token_url and credentials and credentials.get("client_id") and credentials.get("client_secret"):
        return None, "ambiguous_m2m_shape"
    return "authorization_code", "interactive_default"


async def backfill_null_oauth2_flows(prisma_client: PrismaClient) -> dict[BackfillRule, int]:
    """Classify every ``auth_type=oauth2`` row whose ``oauth2_flow`` is null; stamp the provable
    ones, warn on the ambiguous ones, and return counts per rule."""
    null_rows: Final[
        Sequence[_MCPServerRow]
    ] = await McpServerRowsRepository().records_by_auth_type_and_oauth2_flow_null("oauth2")
    if not null_rows:
        return {}

    server_ids: Final = [row.server_id for row in null_rows]
    token_rows: Final[
        Sequence[_MCPUserCredentialRow]
    ] = await McpUserCredentialsRowsRepository().records_by_server_id_in(server_ids)
    server_ids_with_oauth_tokens: Final[set[str]] = {
        token_row.server_id for token_row in token_rows if decode_oauth_payload(token_row.credential_b64) is not None
    }

    classified: Final = tuple(
        (
            row,
            classify_null_flow_row(
                has_per_user_tokens=row.server_id in server_ids_with_oauth_tokens,
                authorization_url=row.authorization_url,
                registration_url=row.registration_url,
                token_url=row.token_url,
                credentials=_decrypted_credentials(row.credentials),
            ),
        )
        for row in null_rows
    )

    for row, (flow, rule) in classified:
        if flow is None:
            verbose_proxy_logger.warning(
                "oauth2_flow backfill: server_id=%s is ambiguous (client credentials + token_url, "
                "no interactive signal); left unstamped. Set oauth2_flow explicitly via the "
                "dashboard or PUT /v1/mcp/server: client_credentials if this server is M2M, or "
                "complete an interactive sign-in and it will be stamped authorization_code at the "
                "next boot.",
                row.server_id,
            )
        else:
            verbose_proxy_logger.info(
                "oauth2_flow backfill: server_id=%s stamped %s (rule=%s)",
                row.server_id,
                flow,
                rule,
            )

    stamped_flows: Final = {flow for _, (flow, _) in classified if flow is not None}
    for stamped_flow in stamped_flows:
        server_ids_for_flow = [row.server_id for row, (row_flow, _) in classified if row_flow == stamped_flow]
        await _mcp_server_table(prisma_client).update_many(
            where={"server_id": {"in": server_ids_for_flow}, "oauth2_flow": None},
            data={"oauth2_flow": stamped_flow, "updated_by": _BACKFILL_AUDIT_ACTOR},
        )

    counts: Final[dict[BackfillRule, int]] = dict(Counter(rule for _, (_, rule) in classified))
    verbose_proxy_logger.info(
        "oauth2_flow backfill: processed %d oauth2 server row(s): %s",
        len(null_rows),
        counts,
    )
    return counts
