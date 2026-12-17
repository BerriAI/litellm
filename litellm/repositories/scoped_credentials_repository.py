"""Scoped credentials use the writer so a removal takes effect on the next read on every replica."""

from collections.abc import Mapping, Sequence
from contextlib import AbstractAsyncContextManager
from datetime import timedelta
from typing import Final, Protocol


class Transaction(Protocol):
    async def query_raw(self, query: str, *args: object) -> Sequence[Mapping[str, object]]: ...
    async def execute_raw(self, query: str, *args: object) -> int: ...


class Writer(Transaction, Protocol):
    def tx(self, *, timeout: timedelta) -> AbstractAsyncContextManager[Transaction]: ...


_COLUMNS: Final = "c.id, c.name, c.target, c.policy, c.user_id, c.team_id, c.session_id, c.expires_at::text AS expires"
_LIVE: Final = "(c.expires_at IS NULL OR c.expires_at > now())"
_OWNED: Final = "id = $1 AND (user_id = $2 OR team_id = ANY($3::text[]))"


class ScopedCredentialsRepository:
    def __init__(self, writer: Writer) -> None:
        self.writer = writer

    async def create(
        self,
        credential_id: str,
        name: str,
        target: str,
        policy: str,
        encrypted: str,
        user: str,
        team: str | None,
        session: str | None,
    ) -> None:
        await self.writer.execute_raw(
            """
            INSERT INTO "LiteLLM_ScopedCredentials"
                (id, name, target, policy, credential_b64, user_id, team_id, session_id, expires_at)
            VALUES ($1, $2, $3, $4, $5, CASE WHEN $7::text IS NULL THEN $6 END, $7::text, $8::text,
                    CASE WHEN $8::text IS NOT NULL THEN now() + interval '24 hours' END)
            """,
            credential_id,
            name,
            target,
            policy,
            encrypted,
            user,
            team,
            session,
        )

    async def eligible(self, user: str, teams: Sequence[str], session: str | None) -> Sequence[Mapping[str, object]]:
        return await self.writer.query_raw(
            f"""
            SELECT {_COLUMNS} FROM "LiteLLM_ScopedCredentials" c
            WHERE (c.user_id = $1 OR c.team_id = ANY($2::text[])) AND {_LIVE}
              AND (c.session_id IS NULL OR c.session_id = $3::text)
            ORDER BY c.created_at DESC
            """,
            user,
            list(teams),
            session,
        )

    async def rotate(self, credential_id: str, user: str, managed: Sequence[str], encrypted: str) -> bool:
        return bool(
            await self.writer.execute_raw(
                f'UPDATE "LiteLLM_ScopedCredentials" SET credential_b64 = $4 WHERE {_OWNED}',
                credential_id,
                user,
                list(managed),
                encrypted,
            )
        )

    async def delete(self, credential_id: str, user: str, managed: Sequence[str]) -> bool:
        return bool(
            await self.writer.execute_raw(
                f'DELETE FROM "LiteLLM_ScopedCredentials" WHERE {_OWNED}',
                credential_id,
                user,
                list(managed),
            )
        )

    async def grant(self, sandbox: str, user: str, credentials: Sequence[str], resources: Sequence[str]) -> None:
        async with self.writer.tx(timeout=timedelta(seconds=10)) as replacing:
            await replacing.query_raw("SELECT 1 AS locked FROM pg_advisory_xact_lock(hashtextextended($1, 0))", sandbox)
            await replacing.query_raw(
                'SELECT id FROM "LiteLLM_ScopedCredentials" WHERE id = ANY($1::text[]) ORDER BY id FOR KEY SHARE',
                list(credentials),
            )
            await replacing.execute_raw(
                'DELETE FROM "LiteLLM_CredentialGrant" WHERE sandbox_id = $1 AND user_id = $2', sandbox, user
            )
            if not credentials:
                return
            await replacing.execute_raw(
                """
                WITH renewed AS (
                    UPDATE "LiteLLM_ScopedCredentials" SET expires_at = now() + interval '24 hours'
                    WHERE id = ANY($3::text[]) AND expires_at > now()
                )
                INSERT INTO "LiteLLM_CredentialGrant" (sandbox_id, user_id, credential_id, resource, expires_at)
                SELECT $1, $2, c.id, NULLIF(granted.resource, ''), now() + interval '24 hours'
                FROM unnest($3::text[], $4::text[]) AS granted(id, resource)
                JOIN "LiteLLM_ScopedCredentials" c ON c.id = granted.id
                ON CONFLICT (sandbox_id, credential_id) DO UPDATE
                    SET resource = EXCLUDED.resource, expires_at = EXCLUDED.expires_at
                    WHERE "LiteLLM_CredentialGrant".user_id = EXCLUDED.user_id
                """,
                sandbox,
                user,
                list(credentials),
                list(resources),
            )

    async def granted(self, sandbox: str, credential_id: str) -> Mapping[str, object] | None:
        rows: Final = await self.writer.query_raw(
            f"""
            SELECT {_COLUMNS}, c.credential_b64 AS encrypted, g.user_id AS grantee, g.resource
            FROM "LiteLLM_CredentialGrant" g JOIN "LiteLLM_ScopedCredentials" c ON c.id = g.credential_id
            WHERE g.sandbox_id = $1 AND g.credential_id = $2 AND g.expires_at > now() AND {_LIVE}
            """,
            sandbox,
            credential_id,
        )
        return rows[0] if rows else None

    async def expire(self) -> None:
        await self.writer.execute_raw('DELETE FROM "LiteLLM_ScopedCredentials" WHERE expires_at <= now()')
        await self.writer.execute_raw('DELETE FROM "LiteLLM_CredentialGrant" WHERE expires_at <= now()')
