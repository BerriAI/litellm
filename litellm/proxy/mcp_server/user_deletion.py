"""The MCP credentials a deleted user leaves behind: the rows go in the transaction that deletes the user, and the
copies workers and Redis cached go once it commits."""

from collections.abc import Awaitable, Collection, Iterator
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final

from pydantic import BaseModel, ConfigDict

from litellm.proxy.mcp_server.outbound_credentials.sso_assertion_store import invalidate_sso_identity_assertion
from litellm.proxy.mcp_server.user_env_vars_cache import invalidate_user_env_vars_cache

if TYPE_CHECKING:
    from prisma import Prisma

_DELETE_CREDENTIALS_SQL: Final = (
    'DELETE FROM "LiteLLM_MCPUserCredentials" WHERE user_id = ANY($1::text[]) RETURNING user_id, server_id'
)
_DELETE_ENV_VARS_SQL: Final = (
    'DELETE FROM "LiteLLM_MCPUserEnvVars" WHERE user_id = ANY($1::text[]) RETURNING user_id, server_id'
)
_DELETE_ASSERTIONS_SQL: Final = (
    'DELETE FROM "LiteLLM_SSOIdentityAssertion" WHERE user_id = ANY($1::text[]) RETURNING user_id'
)


class _UserServer(BaseModel):
    model_config = ConfigDict(frozen=True)

    user_id: str
    server_id: str


class _AssertionOwner(BaseModel):
    model_config = ConfigDict(frozen=True)

    user_id: str


@dataclass(frozen=True, slots=True)
class DeletedMcpCredentials:
    credentials: tuple[_UserServer, ...] = ()
    env_vars: tuple[_UserServer, ...] = ()
    assertions: tuple[_AssertionOwner, ...] = ()

    def cache_evictions(self) -> Iterator[Awaitable[None]]:
        """One eviction per deleted row, to run once the transaction that deleted them commits."""
        yield from (_evict_credential(row) for row in self.credentials)
        yield from (invalidate_user_env_vars_cache(row.user_id, row.server_id) for row in self.env_vars)
        yield from (invalidate_sso_identity_assertion(row.user_id) for row in self.assertions)


async def delete_mcp_credentials_for_users(tx: "Prisma", user_ids: Collection[str]) -> DeletedMcpCredentials:
    owners: Final = sorted(user_ids)
    return DeletedMcpCredentials(
        credentials=tuple(await tx.query_raw(_DELETE_CREDENTIALS_SQL, owners, model=_UserServer)),
        env_vars=tuple(await tx.query_raw(_DELETE_ENV_VARS_SQL, owners, model=_UserServer)),
        assertions=tuple(await tx.query_raw(_DELETE_ASSERTIONS_SQL, owners, model=_AssertionOwner)),
    )


async def _evict_credential(row: _UserServer) -> None:
    """The table holds BYOK keys and OAuth grants alike, and each kind has its own caches."""
    from litellm.proxy.mcp_server.mcp_server_manager import (  # noqa: PLC0415  # avoids import cycle
        global_mcp_server_manager,
    )
    from litellm.proxy.mcp_server.operations import (  # noqa: PLC0415  # avoids import cycle
        _invalidate_byok_cred_cache,  # pyright: ignore[reportPrivateUsage]  # the one BYOK eviction every mutation runs
    )

    await _invalidate_byok_cred_cache(row.user_id, row.server_id)
    await global_mcp_server_manager.invalidate_user_oauth_token_cache(row.user_id, row.server_id)
