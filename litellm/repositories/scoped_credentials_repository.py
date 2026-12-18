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
            await replacing.execute_raw(
                f"""
                WITH locked AS (
                    SELECT id, {_LIVE} AS live FROM "LiteLLM_ScopedCredentials" c
                    WHERE (grants ? $1::text OR id = ANY($3::text[]))
                      AND (grants -> $1::text IS NULL OR grants -> $1::text ->> 'user_id' = $2::text)
                    ORDER BY id FOR UPDATE
                )
                UPDATE "LiteLLM_ScopedCredentials" c
                SET grants = CASE WHEN wanted.id IS NULL THEN c.grants - $1::text
                        ELSE jsonb_set(c.grants, ARRAY[$1::text], jsonb_build_object(
                            'user_id', $2::text, 'resource', NULLIF(wanted.resource, ''),
                            'expires_at', now() + interval '24 hours'))
                    END,
                    expires_at = CASE WHEN wanted.id IS NOT NULL AND c.expires_at IS NOT NULL
                        THEN now() + interval '24 hours' ELSE c.expires_at END
                FROM locked
                LEFT JOIN unnest($3::text[], $4::text[]) AS wanted(id, resource)
                    ON wanted.id = locked.id AND locked.live
                WHERE c.id = locked.id
                """,
                sandbox,
                user,
                list(credentials),
                list(resources),
            )

    async def granted(self, sandbox: str, credential_id: str) -> Mapping[str, object] | None:
        rows: Final = await self.writer.query_raw(
            f"""
            SELECT {_COLUMNS}, c.credential_b64 AS encrypted,
                   grants -> $1::text ->> 'user_id' AS grantee, grants -> $1::text ->> 'resource' AS resource
            FROM "LiteLLM_ScopedCredentials" c
            WHERE c.id = $2 AND (grants -> $1::text ->> 'expires_at')::timestamptz > now() AND {_LIVE}
            """,
            sandbox,
            credential_id,
        )
        return rows[0] if rows else None

    async def expire(self) -> None:
        await self.writer.execute_raw('DELETE FROM "LiteLLM_ScopedCredentials" WHERE expires_at <= now()')
        await self.writer.execute_raw(
            """
            WITH expired AS (
                SELECT c.id, stale.sandboxes
                FROM "LiteLLM_ScopedCredentials" c
                CROSS JOIN LATERAL (
                    SELECT array_agg(key) AS sandboxes FROM jsonb_each(c.grants)
                    WHERE (value ->> 'expires_at')::timestamptz <= now()
                ) stale
                WHERE c.grants <> '{}'::jsonb AND stale.sandboxes IS NOT NULL
                FOR UPDATE OF c SKIP LOCKED
            )
            UPDATE "LiteLLM_ScopedCredentials" c SET grants = c.grants - expired.sandboxes
            FROM expired WHERE c.id = expired.id
            """
        )
