"""Scoped credentials use the writer for immediate revocation across replicas."""

from collections.abc import Mapping, Sequence
from typing import Final, Protocol

from pydantic import TypeAdapter


class Writer(Protocol):
    async def query_raw(self, query: str, *args: object) -> object: ...


_ROWS: Final = TypeAdapter(list[dict[str, object]])


class ScopedCredentialsRepository:
    def __init__(self, writer: Writer) -> None:
        self.writer = writer

    async def consume(self, nonce: str) -> bool:
        return bool(
            await self.writer.query_raw(
                """INSERT INTO "LiteLLM_CredentialNonce" VALUES ($1, now() + interval '2 minutes')
               ON CONFLICT DO NOTHING RETURNING nonce""",
                nonce,
            )
        )

    async def expire(self) -> None:
        await self.writer.query_raw("""
            WITH expired AS (
                SELECT credential_id FROM "LiteLLM_CredentialAssignment"
                WHERE expires_at <= now() FOR UPDATE SKIP LOCKED
            ), forgotten AS (
                DELETE FROM "LiteLLM_CredentialNonce" WHERE expires_at <= now()
            )
            DELETE FROM "LiteLLM_CredentialsTable" c USING expired e
            WHERE c.credential_id = e.credential_id AND c.kind = 'scoped' RETURNING c.credential_id
        """)

    async def create(
        self,
        credential_id: str,
        name: str,
        encrypted: str,
        actor: str,
        installation: str,
        user: str | None,
        team: str | None,
        organization: str | None,
        session: str | None,
        use: str,
        target: str,
    ) -> None:
        await self.writer.query_raw(
            """
            WITH stored AS (
                INSERT INTO "LiteLLM_CredentialsTable"
                    (credential_id, credential_name, display_name, kind, credential_values, created_by, updated_by)
                VALUES ($1, 'scoped-' || $1, $2, 'scoped', jsonb_build_object('token', $3::text), $4, $4)
                RETURNING credential_id
            )
            INSERT INTO "LiteLLM_CredentialAssignment"
                (credential_id, installation, user_id, team_id, organization_id, session_id, expires_at, allowed_use, target)
            SELECT credential_id, $5, $6, $7, $8, $9::text,
                   CASE WHEN $9::text IS NOT NULL THEN now() + interval '24 hours' END, $10, $11
            FROM stored RETURNING credential_id
        """,
            credential_id,
            name,
            encrypted,
            actor,
            installation,
            user,
            team,
            organization,
            session,
            use,
            target,
        )

    async def eligible(
        self,
        installation: str,
        user: str,
        team: str | None,
        organization: str | None,
        session: str | None,
        credential_id: str | None,
        use: str | None,
        target: str | None,
        resolve: bool,
    ) -> Sequence[Mapping[str, object]]:
        result: Final = await self.writer.query_raw(
            """
            SELECT c.credential_id AS id, c.display_name AS name, a.user_id, a.team_id, a.organization_id,
                   a.allowed_use AS use, a.target, a.expires_at::text AS expires,
                   CASE WHEN $9 THEN c.credential_values->>'token' END AS encrypted
            FROM "LiteLLM_CredentialAssignment" a JOIN "LiteLLM_CredentialsTable" c USING (credential_id)
            WHERE c.kind = 'scoped' AND a.installation = $1
              AND (a.user_id = $2 OR a.team_id = $3 OR a.organization_id = $4)
              AND ((a.session_id IS NULL AND a.expires_at IS NULL) OR
                   (a.session_id = $5 AND c.created_by = $2 AND a.expires_at > now()))
              AND ($6::text IS NULL OR c.credential_id = $6)
              AND ($7::text IS NULL OR a.allowed_use = $7)
              AND ($8::text IS NULL OR a.target = $8)
            ORDER BY c.created_at DESC
        """,
            installation,
            user,
            team,
            organization,
            session,
            credential_id,
            use,
            target,
            resolve,
        )
        return _ROWS.validate_python(result)

    async def session(
        self, installation: str, actor: str, session: str, credential_id: str | None, renew: bool
    ) -> None:
        if renew:
            await self.writer.query_raw(
                """
                UPDATE "LiteLLM_CredentialAssignment" a SET expires_at = now() + interval '24 hours'
                FROM "LiteLLM_CredentialsTable" c WHERE a.credential_id = c.credential_id AND c.kind = 'scoped'
                  AND a.installation = $1 AND c.created_by = $2 AND a.session_id = $3 AND a.expires_at > now()
                RETURNING a.credential_id
            """,
                installation,
                actor,
                session,
            )
            return
        await self.writer.query_raw(
            """
            DELETE FROM "LiteLLM_CredentialsTable" c USING "LiteLLM_CredentialAssignment" a
            WHERE c.credential_id = a.credential_id AND c.kind = 'scoped' AND a.installation = $1
              AND c.created_by = $2 AND a.session_id = $3 AND ($4::text IS NULL OR c.credential_id = $4)
            RETURNING c.credential_id
        """,
            installation,
            actor,
            session,
            credential_id,
        )

    async def manage(self, credential_id: str, actor: str, encrypted: str | None) -> None:
        # Assignment scope and installation are immutable. The caller has checked the row by ID.
        if encrypted is None:
            await self.writer.query_raw(
                """DELETE FROM "LiteLLM_CredentialsTable"
                WHERE credential_id = $1 AND kind = 'scoped' RETURNING credential_id""",
                credential_id,
            )
        else:
            await self.writer.query_raw(
                """UPDATE "LiteLLM_CredentialsTable"
                SET credential_values = jsonb_build_object('token', $2::text), updated_by = $3, updated_at = now()
                WHERE credential_id = $1 AND kind = 'scoped' RETURNING credential_id""",
                credential_id,
                encrypted,
                actor,
            )
