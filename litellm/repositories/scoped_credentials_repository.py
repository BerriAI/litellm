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


_COLUMNS: Final = (
    "c.credential_id AS id, c.display_name AS name, "
    "c.credential_info ->> 'target' AS target, c.credential_info ->> 'policy' AS policy, "
    "c.user_id, c.team_id, c.credential_info ->> 'session_id' AS session_id, "
    "c.expires_at::text AS expires"
)
_SCOPED: Final = "c.credential_info ->> 'kind' = 'exchange'"
_LIVE: Final = "(c.expires_at IS NULL OR c.expires_at > now())"
_OWNED: Final = (
    "credential_id = $1 AND credential_info ->> 'kind' = 'exchange' AND (user_id = $2 OR team_id = ANY($3::text[]))"
)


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
            INSERT INTO "LiteLLM_CredentialsTable"
                (credential_id, credential_name, display_name, credential_values, credential_info,
                 user_id, team_id, expires_at, created_by, updated_by)
            VALUES ($1, 'scoped/' || $1, $2, jsonb_build_object('value', $5::text),
                    jsonb_build_object('kind', 'exchange', 'target', $3::text, 'policy', $4::text,
                                       'session_id', $8::text, 'sandbox_grants', '{}'::jsonb),
                    CASE WHEN $7::text IS NULL THEN $6 END, $7::text,
                    CASE WHEN $8::text IS NOT NULL THEN now() + interval '24 hours' END,
                    $6, $6)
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
            SELECT {_COLUMNS} FROM "LiteLLM_CredentialsTable" c
            WHERE {_SCOPED} AND (c.user_id = $1 OR c.team_id = ANY($2::text[])) AND {_LIVE}
              AND (c.credential_info ->> 'session_id' IS NULL OR c.credential_info ->> 'session_id' = $3::text)
            ORDER BY c.created_at DESC
            """,
            user,
            list(teams),
            session,
        )

    async def rotate(self, credential_id: str, user: str, managed: Sequence[str], encrypted: str) -> bool:
        return bool(
            await self.writer.execute_raw(
                f"""
                UPDATE "LiteLLM_CredentialsTable"
                SET credential_values = jsonb_build_object('value', $4::text),
                    updated_by = $2,
                    updated_at = now()
                WHERE {_OWNED}
                """,
                credential_id,
                user,
                list(managed),
                encrypted,
            )
        )

    async def delete(self, credential_id: str, user: str, managed: Sequence[str]) -> bool:
        return bool(
            await self.writer.execute_raw(
                f'DELETE FROM "LiteLLM_CredentialsTable" WHERE {_OWNED}',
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
                    SELECT credential_id AS id, {_LIVE} AS live FROM "LiteLLM_CredentialsTable" c
                    WHERE {_SCOPED}
                      AND ((c.credential_info -> 'sandbox_grants') ? $1::text OR c.credential_id = ANY($3::text[]))
                      AND (c.credential_info -> 'sandbox_grants' -> $1::text IS NULL
                           OR c.credential_info -> 'sandbox_grants' -> $1::text ->> 'user_id' = $2::text)
                    ORDER BY c.credential_id FOR UPDATE
                )
                UPDATE "LiteLLM_CredentialsTable" c
                SET credential_info = jsonb_set(
                        c.credential_info,
                        ARRAY['sandbox_grants'],
                        CASE WHEN wanted.id IS NULL
                            THEN COALESCE(c.credential_info -> 'sandbox_grants', '{{}}'::jsonb) - $1::text
                            ELSE jsonb_set(
                                COALESCE(c.credential_info -> 'sandbox_grants', '{{}}'::jsonb),
                                ARRAY[$1::text],
                                jsonb_build_object(
                                    'user_id', $2::text,
                                    'resource', NULLIF(wanted.resource, ''),
                                    'expires_at', now() + interval '24 hours'
                                )
                            )
                        END
                    ),
                    expires_at = CASE WHEN wanted.id IS NOT NULL AND c.expires_at IS NOT NULL
                        THEN now() + interval '24 hours' ELSE c.expires_at END,
                    updated_at = now()
                FROM locked
                LEFT JOIN unnest($3::text[], $4::text[]) AS wanted(id, resource)
                    ON wanted.id = locked.id AND locked.live
                WHERE c.credential_id = locked.id
                """,
                sandbox,
                user,
                list(credentials),
                list(resources),
            )

    async def granted(self, sandbox: str, credential_id: str) -> Mapping[str, object] | None:
        rows: Final = await self.writer.query_raw(
            f"""
            SELECT {_COLUMNS}, c.credential_values ->> 'value' AS encrypted,
                   c.credential_info -> 'sandbox_grants' -> $1::text ->> 'user_id' AS grantee,
                   c.credential_info -> 'sandbox_grants' -> $1::text ->> 'resource' AS resource
            FROM "LiteLLM_CredentialsTable" c
            WHERE c.credential_id = $2 AND {_SCOPED}
              AND (c.credential_info -> 'sandbox_grants' -> $1::text ->> 'expires_at')::timestamptz > now()
              AND {_LIVE}
            """,
            sandbox,
            credential_id,
        )
        return rows[0] if rows else None

    async def expire(self) -> None:
        await self.writer.execute_raw(
            """
            DELETE FROM "LiteLLM_CredentialsTable"
            WHERE credential_info ->> 'kind' = 'exchange' AND expires_at <= now()
            """
        )
        await self.writer.execute_raw(
            """
            WITH expired AS (
                SELECT c.credential_id AS id, stale.sandboxes
                FROM "LiteLLM_CredentialsTable" c
                CROSS JOIN LATERAL (
                    SELECT array_agg(key) AS sandboxes
                    FROM jsonb_each(COALESCE(c.credential_info -> 'sandbox_grants', '{}'::jsonb))
                    WHERE (value ->> 'expires_at')::timestamptz <= now()
                ) stale
                WHERE c.credential_info ->> 'kind' = 'exchange'
                  AND COALESCE(c.credential_info -> 'sandbox_grants', '{}'::jsonb) <> '{}'::jsonb
                  AND stale.sandboxes IS NOT NULL
                FOR UPDATE OF c SKIP LOCKED
            )
            UPDATE "LiteLLM_CredentialsTable" c
            SET credential_info = jsonb_set(
                c.credential_info,
                ARRAY['sandbox_grants'],
                COALESCE(c.credential_info -> 'sandbox_grants', '{}'::jsonb) - expired.sandboxes
            )
            FROM expired WHERE c.credential_id = expired.id
            """
        )
