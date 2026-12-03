import json
from collections.abc import AsyncGenerator, Awaitable, Callable, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import datetime
from typing import TYPE_CHECKING, Final, Literal, TypeVar
from uuid import uuid4

from litellm.constants import LITELLM_PROXY_ADMIN_NAME
from litellm.litellm_core_utils.core_helpers import as_object_list
from litellm.proxy.db.exception_handler import PrismaDBExceptionHandler

if TYPE_CHECKING:
    from litellm.proxy.db.prisma_client import PrismaTransaction
    from litellm.proxy.utils import PrismaClient


@dataclass(frozen=True)
class PublicKey:
    jkt: str
    jwk_json: str


@dataclass(frozen=True)
class ConnectedIdentity:
    subject_id: str
    team_incarnation_id: str | None
    security_epoch: int


class ConnectedAppPolicyUnavailable(RuntimeError):
    pass


class ConnectedAppMembershipDenied(RuntimeError):
    pass


_T = TypeVar("_T")


class ConnectedAppRepository:
    def __init__(self, prisma: "PrismaClient") -> None:
        self._writer = prisma.writer_db

    @asynccontextmanager
    async def transaction(self, *, issuance: bool = False) -> AsyncGenerator["PrismaTransaction", None]:
        async with self._writer.tx() as tx:
            if issuance:
                await tx.execute_raw("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ")
            primary: Final = await tx.query_first(
                "SELECT NOT pg_is_in_recovery() AND current_setting('synchronous_commit') <> 'off' AS durable_primary"
            )
            if primary is None or primary["durable_primary"] is not True:
                raise ConnectedAppPolicyUnavailable("Connected apps require a PostgreSQL primary with durable commits")
            yield tx

    async def issue(self, operation: Callable[["PrismaTransaction"], Awaitable[_T]]) -> _T:
        for attempt in range(3):
            try:
                async with self.transaction(issuance=True) as tx:
                    return await operation(tx)
            except Exception as exc:
                if not (
                    PrismaDBExceptionHandler.postgres_sqlstate(exc) == "40001"
                    or PrismaDBExceptionHandler.is_deadlock_error(exc)
                ):
                    raise
                if attempt == 2:
                    raise ConnectedAppPolicyUnavailable("Connected application issuance is busy") from exc
        raise AssertionError("Unreachable")

    async def register(
        self,
        *,
        client_id: str,
        installation_id: str,
        redirect_uri: str,
        scopes: Sequence[str],
        team_ids: Sequence[str] | None,
        allow_personal: bool,
        client_auth: PublicKey,
        dpop: PublicKey,
        actor_id: str | None,
    ) -> bool:
        async with self.transaction() as tx:
            await tx.execute_raw(
                """INSERT INTO "LiteLLM_ConnectedAppGateway" (instance_id)
                   VALUES ($1::text::uuid) ON CONFLICT (singleton) DO NOTHING""",
                str(uuid4()),
            )
            installed: Final = await tx.execute_raw(
                """INSERT INTO "LiteLLM_ConnectedAppClient"
                       (client_id, gateway_id, installation_id, redirect_uri, allowed_scopes,
                        allowed_team_ids, allow_personal_context, dpop_jwk, dpop_jkt)
                   VALUES ($1, (SELECT instance_id FROM "LiteLLM_ConnectedAppGateway" WHERE singleton),
                           $2::text::uuid, $3, ARRAY(SELECT jsonb_array_elements_text($4::text::jsonb)),
                           $5::text::jsonb, $6, $7::text::jsonb, $8)
                   ON CONFLICT (installation_id) DO NOTHING""",
                client_id,
                installation_id,
                redirect_uri,
                json.dumps(tuple(scopes)),
                json.dumps(tuple(team_ids) if team_ids is not None else None),
                allow_personal,
                dpop.jwk_json,
                dpop.jkt,
            )
            if not installed:
                return False
            await self._insert_key(tx, client_id, client_auth)
            await self._audit(tx, "client_registered", client_id, actor_id)
            return True

    async def revise_key(
        self, client_id: str, kind: Literal["client_auth", "dpop"], key: PublicKey, actor_id: str | None
    ) -> Literal["ok", "not_found", "conflict"]:
        async with self.transaction() as tx:
            client: Final = await tx.query_first(
                """SELECT dpop_jkt FROM "LiteLLM_ConnectedAppClient"
                   WHERE client_id = $1 AND disabled_at IS NULL FOR UPDATE""",
                client_id,
            )
            if client is None:
                return "not_found"
            if kind == "dpop" and key.jkt == client["dpop_jkt"]:
                return "ok"
            if kind == "client_auth" and key.jkt == client["dpop_jkt"]:
                return "conflict"
            known: Final = await tx.query_first(
                """SELECT retires_at FROM "LiteLLM_ConnectedAppClientKey" WHERE client_id = $1 AND jkt = $2""",
                client_id,
                key.jkt,
            )
            if known is not None:
                return "ok" if kind == "client_auth" and known["retires_at"] is None else "conflict"
            if kind == "client_auth":
                affected: Final = await tx.execute_raw(
                    """UPDATE "LiteLLM_ConnectedAppClientKey"
                       SET retires_at = clock_timestamp() + interval '1 hour'
                       WHERE client_id = $1 AND retires_at IS NULL AND NOT EXISTS (
                           SELECT 1 FROM "LiteLLM_ConnectedAppClientKey"
                           WHERE client_id = $1 AND retires_at > clock_timestamp()
                       )""",
                    client_id,
                )
                if affected != 1:
                    return "conflict"
                await self._insert_key(tx, client_id, key)
            else:
                await tx.execute_raw(
                    """UPDATE "LiteLLM_ConnectedAppClient"
                       SET dpop_jwk = $2::text::jsonb, dpop_jkt = $3 WHERE client_id = $1""",
                    client_id,
                    key.jwk_json,
                    key.jkt,
                )
                await self._invalidate_client(tx, client_id)
            await tx.execute_raw("SELECT connected_app_bump_revision()")
            await self._audit(tx, f"{kind}_key_replaced", client_id, actor_id)
            return "ok"

    async def disable(self, client_id: str, actor_id: str | None) -> None:
        async with self.transaction() as tx:
            changed: Final = await tx.execute_raw(
                """UPDATE "LiteLLM_ConnectedAppClient" SET disabled_at = clock_timestamp()
                   WHERE client_id = $1 AND disabled_at IS NULL""",
                client_id,
            )
            if changed:
                await tx.execute_raw("SELECT connected_app_bump_revision()")
                await self._invalidate_client(tx, client_id)
                await self._audit(tx, "client_disabled", client_id, actor_id)

    @staticmethod
    async def lock_identity(
        tx: "PrismaTransaction", client_id: str, user_id: str, team_id: str | None
    ) -> ConnectedIdentity:
        # Issuance locks client -> team -> user -> optional limits -> revision before storing a code/grant.
        client: Final = await tx.query_first(
            """SELECT allowed_team_ids FROM "LiteLLM_ConnectedAppClient"
               WHERE client_id = $1 AND disabled_at IS NULL AND CASE WHEN $2::text IS NULL
                THEN allow_personal_context ELSE allowed_team_ids = 'null'::jsonb OR allowed_team_ids ? $2::text END
               FOR SHARE""",
            client_id,
            team_id,
        )
        team: Final = (
            await tx.query_first(
                """SELECT connected_app_roster_member(members_with_roles, $2) AS member
                   FROM "LiteLLM_TeamTable" WHERE team_id = $1 FOR SHARE""",
                team_id,
                user_id,
            )
            if team_id is not None
            else None
        )
        user: Final = await tx.query_first(
            """SELECT $2::text = ANY(teams) AS member,
                      to_json(teams) AS teams,
                      coalesce(metadata->'scim_active' = 'false'::jsonb, false) AS inactive
               FROM "LiteLLM_UserTable" WHERE user_id = $1 FOR SHARE""",
            user_id,
            team_id,
        )
        if client is None or user is None or user_id == LITELLM_PROXY_ADMIN_NAME:
            raise ConnectedAppMembershipDenied("Connected-app identity or membership evidence did not agree")
        if user["inactive"] is True:
            raise ConnectedAppMembershipDenied("Connected-app identity or membership evidence did not agree")
        if team_id is not None and not (team is not None and team["member"] is True and user["member"] is True):
            raise ConnectedAppMembershipDenied("Connected-app identity or membership evidence did not agree")
        if team_id is None:
            teams: Final = as_object_list(user["teams"])
            if teams is None:
                raise ConnectedAppMembershipDenied("Connected-app personal context evidence did not agree")
            others: Final = await tx.query_raw(
                """SELECT team_id, connected_app_roster_member(members_with_roles, $2) AS member
                   FROM "LiteLLM_TeamTable"
                   WHERE team_id = ANY(ARRAY(SELECT jsonb_array_elements_text($1::text::jsonb)))""",
                json.dumps(teams),
                user_id,
            )
            ceiling: Final = client["allowed_team_ids"]
            if len(others) != len(set(teams)) or any(
                row["member"] is not True
                or ceiling is None
                or (isinstance(ceiling, list) and row["team_id"] in ceiling)
                for row in others
            ):
                raise ConnectedAppMembershipDenied("Personal context requires no eligible team")
        if team_id is not None:
            await tx.query_first(
                """SELECT budget_id FROM "LiteLLM_TeamMembership"
                   WHERE team_id = $1 AND user_id = $2 FOR SHARE""",
                team_id,
                user_id,
            )
        gateway: Final = await tx.query_first(
            'SELECT security_epoch FROM "LiteLLM_ConnectedAppGateway" WHERE singleton FOR SHARE'
        )
        if gateway is None:
            raise ConnectedAppPolicyUnavailable("Connected-app gateway state is missing")
        subject: Final = await tx.query_first(
            """WITH added AS (
                   INSERT INTO "LiteLLM_ConnectedAppSubject" (user_id, subject_id)
                   VALUES ($1, $2::text::uuid) ON CONFLICT (user_id) DO NOTHING RETURNING subject_id
               )
               SELECT subject_id FROM added UNION ALL
               SELECT subject_id FROM "LiteLLM_ConnectedAppSubject" WHERE user_id = $1""",
            user_id,
            str(uuid4()),
        )
        incarnation: Final = (
            await tx.query_first(
                """WITH added AS (
                       INSERT INTO "LiteLLM_ConnectedAppTeam" (team_id, incarnation_id)
                       VALUES ($1, $2::text::uuid) ON CONFLICT (team_id) DO NOTHING RETURNING incarnation_id
                   )
                   SELECT incarnation_id FROM added UNION ALL
                   SELECT incarnation_id FROM "LiteLLM_ConnectedAppTeam" WHERE team_id = $1""",
                team_id,
                str(uuid4()),
            )
            if team_id is not None
            else None
        )
        if subject is None or (team_id is not None and incarnation is None):
            raise ConnectedAppPolicyUnavailable("Connected-app incarnation could not be read")
        epoch: Final = gateway["security_epoch"]
        if not isinstance(epoch, int):
            raise ConnectedAppPolicyUnavailable("Connected-app security epoch is invalid")
        return ConnectedIdentity(
            str(subject["subject_id"]), str(incarnation["incarnation_id"]) if incarnation else None, epoch
        )

    async def claim_replay(
        self,
        gateway_id: str,
        kind: Literal["dpop", "client_assertion"],
        namespace: str,
        digest: bytes,
        expires_at: datetime,
    ) -> bool:
        async with self.transaction() as tx:
            return bool(
                await tx.execute_raw(
                    """INSERT INTO "LiteLLM_ConnectedAppReplayClaim" (gateway_id, kind, key_or_client, jti_digest, expires_at)
                   SELECT $1::text::uuid, $2, $3, decode($4, 'hex'), $5::timestamptz
                   WHERE $5::timestamptz > clock_timestamp()
                   ON CONFLICT DO NOTHING""",
                    gateway_id,
                    kind,
                    namespace,
                    digest.hex(),
                    expires_at,
                )
            )

    async def prune_replay(self, batch_size: int) -> int:
        async with self.transaction() as tx:
            return await tx.execute_raw(
                """WITH expired AS (
                       SELECT gateway_id, kind, key_or_client, jti_digest
                       FROM "LiteLLM_ConnectedAppReplayClaim"
                       WHERE expires_at <= statement_timestamp() ORDER BY expires_at
                       LIMIT $1 FOR UPDATE SKIP LOCKED
                   )
                   DELETE FROM "LiteLLM_ConnectedAppReplayClaim" claim USING expired
                   WHERE (claim.gateway_id, claim.kind, claim.key_or_client, claim.jti_digest)
                       = (expired.gateway_id, expired.kind, expired.key_or_client, expired.jti_digest)""",
                batch_size,
            )

    @staticmethod
    async def _insert_key(tx: "PrismaTransaction", client_id: str, key: PublicKey) -> None:
        await tx.execute_raw(
            'INSERT INTO "LiteLLM_ConnectedAppClientKey" (client_id, jkt, jwk) VALUES ($1, $2, $3::text::jsonb)',
            client_id,
            key.jkt,
            key.jwk_json,
        )

    @staticmethod
    async def _invalidate_client(tx: "PrismaTransaction", client_id: str) -> None:
        await tx.execute_raw(
            """UPDATE "LiteLLM_ConnectedAppCode" SET invalidated_at = clock_timestamp()
               WHERE client_id = $1 AND invalidated_at IS NULL""",
            client_id,
        )
        await tx.execute_raw(
            """UPDATE "LiteLLM_ConnectedAppGrant" SET revoked_at = clock_timestamp()
               WHERE client_id = $1 AND revoked_at IS NULL""",
            client_id,
        )

    @staticmethod
    async def _audit(tx: "PrismaTransaction", action: str, client_id: str, actor_id: str | None) -> None:
        await tx.execute_raw(
            'INSERT INTO "LiteLLM_ConnectedAppAudit" (action, client_id, actor_id) VALUES ($1, $2, $3)',
            action,
            client_id,
            actor_id,
        )
