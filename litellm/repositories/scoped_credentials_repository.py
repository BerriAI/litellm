import json
from collections.abc import Mapping, Sequence
from contextlib import AbstractAsyncContextManager
from datetime import timedelta
from typing import Final, Protocol

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter


class Transaction(Protocol):
    async def query_raw(self, query: str, *args: object) -> Sequence[Mapping[str, object]]: ...
    async def execute_raw(self, query: str, *args: object) -> int: ...


class Writer(Transaction, Protocol):
    def tx(self, *, timeout: timedelta) -> AbstractAsyncContextManager[Transaction]: ...


class EligibleCredential(BaseModel):
    model_config = ConfigDict(frozen=True, strict=True)
    id: str
    name: str
    target: str
    policy: str
    user_id: str | None
    team_id: str | None
    expires: str | None


class GrantedCredential(EligibleCredential):
    encrypted: str = Field(repr=False)
    grantee: str
    resource: str | None


_COLUMNS: Final = (
    "c.credential_id AS id, c.display_name AS name, "
    "c.credential_info ->> 'target' AS target, c.credential_info ->> 'policy' AS policy, "
    "c.user_id, c.team_id, c.expires_at::text AS expires"
)
_SCOPED: Final = "c.credential_b64 IS NOT NULL"
_LIVE: Final = "(c.expires_at IS NULL OR c.expires_at > now())"
_OWNED: Final = "credential_id = $1 AND credential_b64 IS NOT NULL AND (user_id = $2 OR team_id = $3)"
_IDS: Final = TypeAdapter(tuple[str, ...])


class ScopedCredentialsRepository:
    def __init__(self, writer: Writer) -> None:
        self.writer = writer

    async def create(
        self,
        *,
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
                (credential_id, credential_name, display_name, credential_values, credential_b64, credential_info,
                 user_id, team_id, expires_at, created_by, updated_by)
            VALUES ($1, 'scoped/' || $1, $2, '{}'::jsonb, $5,
                    jsonb_build_object('kind', 'exchange', 'target', $3::text, 'policy', $4::text,
                                       'session_id', $8::text),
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

    async def eligible(self, user: str, team: str | None, session: str | None) -> tuple[EligibleCredential, ...]:
        rows: Final = await self.writer.query_raw(
            f"""
            SELECT {_COLUMNS} FROM "LiteLLM_CredentialsTable" c
            WHERE {_SCOPED} AND (c.user_id = $1 OR c.team_id = $2) AND {_LIVE}
              AND (c.credential_info ->> 'session_id' IS NULL OR c.credential_info ->> 'session_id' = $3::text)
            ORDER BY c.created_at DESC
            """,
            user,
            team,
            session,
        )
        return tuple(EligibleCredential.model_validate(row) for row in rows)

    async def rotate(self, credential_id: str, user: str, managed: str | None, encrypted: str) -> bool:
        return bool(
            await self.writer.execute_raw(
                f"""
                UPDATE "LiteLLM_CredentialsTable" SET credential_b64 = $4,
                    updated_by = $2, updated_at = now()
                WHERE {_OWNED} AND (expires_at IS NULL OR expires_at > now())
                """,
                credential_id,
                user,
                managed,
                encrypted,
            )
        )

    async def delete(self, credential_id: str, user: str, managed: str | None) -> bool:
        return bool(
            await self.writer.execute_raw(
                f'DELETE FROM "LiteLLM_CredentialsTable" WHERE {_OWNED}', credential_id, user, managed
            )
        )

    async def grant(self, sandbox: str, user: str, wanted: Mapping[str, str | None]) -> tuple[str, ...]:
        async with self.writer.tx(timeout=timedelta(seconds=10)) as replacing:
            await replacing.query_raw("SELECT 1 AS locked FROM pg_advisory_xact_lock(hashtextextended($1, 0))", sandbox)
            changed: Final = await replacing.query_raw(
                f"""
                WITH wanted AS (
                    SELECT key AS id, value AS resource FROM jsonb_each_text($3::jsonb)
                ), locked AS (
                    SELECT credential_id AS id, {_LIVE} AS live FROM "LiteLLM_CredentialsTable" c
                    WHERE {_SCOPED} AND (c.sandbox_grants ? $1::text OR c.credential_id = ANY(ARRAY(SELECT id FROM wanted)))
                      AND (c.sandbox_grants -> $1::text IS NULL OR c.sandbox_grants -> $1::text ->> 'user_id' = $2::text
                           OR (c.sandbox_grants -> $1::text ->> 'expires_at')::timestamptz <= now())
                    ORDER BY c.credential_id FOR UPDATE
                )
                UPDATE "LiteLLM_CredentialsTable" c
                SET sandbox_grants = CASE WHEN wanted.id IS NULL THEN c.sandbox_grants - $1::text
                        ELSE jsonb_set(c.sandbox_grants, ARRAY[$1::text], jsonb_build_object(
                            'user_id', $2::text, 'resource', wanted.resource,
                            'expires_at', now() + interval '24 hours')) END,
                    expires_at = CASE WHEN wanted.id IS NOT NULL AND c.expires_at IS NOT NULL
                        THEN now() + interval '24 hours' ELSE c.expires_at END,
                    updated_at = now()
                FROM locked
                LEFT JOIN wanted ON wanted.id = locked.id AND locked.live
                WHERE c.credential_id = locked.id
                RETURNING wanted.id
                """,
                sandbox,
                user,
                json.dumps(dict(wanted)),
            )
            return _IDS.validate_python(tuple(row["id"] for row in changed if row["id"] is not None))

    async def granted(self, sandbox: str, credential_id: str) -> GrantedCredential | None:
        rows: Final = await self.writer.query_raw(
            f"""
            SELECT {_COLUMNS}, c.credential_b64 AS encrypted,
                   u.user_id AS grantee,
                   c.sandbox_grants -> $1::text ->> 'resource' AS resource
            FROM "LiteLLM_CredentialsTable" c
            JOIN "LiteLLM_UserTable" u ON u.user_id = c.sandbox_grants -> $1::text ->> 'user_id'
            LEFT JOIN "LiteLLM_TeamTable" t ON t.team_id = c.team_id
            WHERE c.credential_id = $2 AND {_SCOPED} AND {_LIVE}
              AND (c.sandbox_grants -> $1::text ->> 'expires_at')::timestamptz > now()
              AND (u.metadata -> 'scim_active') IS DISTINCT FROM 'false'::jsonb
              AND (c.user_id = u.user_id OR (t.blocked IS FALSE AND c.team_id = ANY(u.teams)))
            """,
            sandbox,
            credential_id,
        )
        return GrantedCredential.model_validate(rows[0]) if rows else None

    async def expire(self) -> None:
        await self.writer.execute_raw(
            """
            WITH expired AS (
                SELECT credential_id FROM "LiteLLM_CredentialsTable"
                WHERE credential_b64 IS NOT NULL AND expires_at <= now()
                ORDER BY credential_id FOR UPDATE SKIP LOCKED
            )
            DELETE FROM "LiteLLM_CredentialsTable" c USING expired WHERE c.credential_id = expired.credential_id
            """
        )
        await self.writer.execute_raw(
            """
            WITH locked AS (
                SELECT credential_id, sandbox_grants FROM "LiteLLM_CredentialsTable"
                WHERE credential_b64 IS NOT NULL AND sandbox_grants <> '{}'::jsonb
                  AND EXISTS (
                      SELECT 1 FROM jsonb_each(sandbox_grants)
                      WHERE (value ->> 'expires_at')::timestamptz <= now()
                  )
                ORDER BY credential_id FOR UPDATE SKIP LOCKED
            ), expired AS (
                SELECT credential_id, array_agg(key) AS sandboxes
                FROM locked CROSS JOIN LATERAL jsonb_each(sandbox_grants)
                WHERE (value ->> 'expires_at')::timestamptz <= now()
                GROUP BY credential_id
            )
            UPDATE "LiteLLM_CredentialsTable" c SET sandbox_grants = c.sandbox_grants - expired.sandboxes
            FROM expired WHERE c.credential_id = expired.credential_id
            """
        )
