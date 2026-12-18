"""Global model credentials and owner-scoped Exchange credentials share one table."""

import json
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import TYPE_CHECKING, Final, Protocol

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter

from litellm.litellm_core_utils.core_helpers import require_attributes
from litellm.models.credentials import CredentialItem
from litellm.repositories.base_repository import DbRecord, record_to_dict
from litellm.repositories.prisma_protocols import TableActions
from litellm.repositories.table_repositories import PrismaTableRepository

if TYPE_CHECKING:
    from prisma import models as prisma_models

    from litellm.proxy.db.prisma_client import PrismaWrapper


class _WriterClient(Protocol):
    @property
    def writer_db(self) -> "PrismaWrapper": ...


class _CredentialsDb(Protocol):
    @property
    def litellm_credentialstable(self) -> TableActions["prisma_models.LiteLLM_CredentialsTable"]: ...


@dataclass(frozen=True, slots=True)
class CredentialScope:
    user: str
    team: str | None = None
    managed: str | None = None
    organization: str | None = None
    managed_organization: str | None = None

    def owned(self, credential_id: str) -> Mapping[str, object]:
        shared: Final = {"team_id": self.managed, "organization_id": self.managed_organization}
        owners: Final = [{"user_id": self.user}, *({column: owner} for column, owner in shared.items() if owner)]
        return {"credential_id": credential_id, "credential_b64": {"not": None}, "OR": owners}


class CredentialTarget(BaseModel):
    model_config = ConfigDict(frozen=True, strict=True)
    id: str
    target: str
    policy: str = Field(exclude=True)


class CredentialSummary(CredentialTarget):
    name: str
    team_id: str | None
    organization_id: str | None
    expires: str | None
    manage: bool


class GrantedCredential(CredentialTarget):
    encrypted: str = Field(repr=False)
    grantee: str
    resource: str | None


_TARGET: Final = (
    "c.credential_id AS id, c.credential_info ->> 'target' AS target, c.credential_info ->> 'policy' AS policy"
)
_SCOPED: Final = "c.credential_b64 IS NOT NULL"
_GLOBAL: Final[Mapping[str, None]] = {"user_id": None, "team_id": None, "organization_id": None}
_LIVE: Final = "(c.expires_at IS NULL OR c.expires_at > now())"
_IDS: Final = TypeAdapter(tuple[str, ...])


class CredentialsRepository(PrismaTableRepository["prisma_models.LiteLLM_CredentialsTable"]):
    table_name = "litellm_credentialstable"

    @staticmethod
    def _to_model(record: DbRecord | None) -> CredentialItem | None:
        if record is None:
            return None
        data: Final = record_to_dict(record)
        return CredentialItem.model_validate(
            {
                "credential_name": data["credential_name"],
                "display_name": data.get("display_name"),
                "credential_values": data.get("credential_values") or {},
                "credential_info": data.get("credential_info") or {},
            }
        )

    @staticmethod
    def _global_name(name: str) -> Mapping[str, str | None]:
        return {"credential_name": name, **_GLOBAL}

    async def find_all(self) -> Sequence["prisma_models.LiteLLM_CredentialsTable"]:
        return await self.table.find_many(where=_GLOBAL)

    async def create(self, data: Mapping[str, object]) -> "prisma_models.LiteLLM_CredentialsTable":
        return await self.table.create(data=data)

    async def find_by_name(self, credential_name: str) -> CredentialItem | None:
        record: Final = await self.table.find_unique(where=self._global_name(credential_name))
        return self._to_model(record)

    async def update_by_name(
        self, credential_name: str, data: Mapping[str, object]
    ) -> "prisma_models.LiteLLM_CredentialsTable | None":
        return await self.table.update(where=self._global_name(credential_name), data=data)

    async def delete_by_name(self, credential_name: str) -> "prisma_models.LiteLLM_CredentialsTable | None":
        return await self.table.delete(where=self._global_name(credential_name))

    async def reencrypt_if_unchanged(
        self, stored: "prisma_models.LiteLLM_CredentialsTable", encrypted: CredentialItem, updated_by: str | None
    ) -> bool:
        """Only replace global values that still match the snapshot taken before encryption."""
        from prisma import Json

        updated: Final = await self.table.update(
            where={
                **self._global_name(stored.credential_name),
                "credential_values": {"equals": Json(stored.credential_values)},
            },
            data={
                "credential_values": Json(encrypted.credential_values),
                **({"updated_by": updated_by} if updated_by else {}),
            },
        )
        return updated is not None

    @property
    def _writer(self) -> "PrismaWrapper":
        return require_attributes(self.prisma_client, _WriterClient, "writer_db").writer_db

    @property
    def _scoped(self) -> TableActions["prisma_models.LiteLLM_CredentialsTable"]:
        # Only writes to global model credentials should publish a fleet-wide config reload.
        return require_attributes(self._writer, _CredentialsDb, self.table_name).litellm_credentialstable

    async def create_scoped(
        self,
        user: str,
        *,
        name: str,
        target: str,
        policy: str,
        encrypted: str,
        team: str | None = None,
        organization: str | None = None,
        session: str | None = None,
    ) -> str:
        from prisma import Json

        credential_id: Final = str(uuid.uuid4())
        await self._scoped.create(
            data={
                "credential_id": credential_id,
                "credential_name": f"scoped/{credential_id}",
                "display_name": name,
                "credential_values": Json({}),
                "credential_b64": encrypted,
                "credential_info": Json(
                    {"kind": "exchange", "target": target, "policy": policy, "session_id": session}
                ),
                "user_id": None if team or organization else user,
                "team_id": team,
                "organization_id": organization,
                "expires_at": datetime.now(timezone.utc) + timedelta(days=1) if session else None,
                "created_by": user,
                "updated_by": user,
            }
        )
        return credential_id

    async def eligible(
        self, scope: CredentialScope, session: str | None, ids: tuple[str, ...] | None = None
    ) -> tuple[CredentialSummary, ...]:
        rows: Final = await self._writer.query_raw(
            f"""
            SELECT {_TARGET}, c.display_name AS name, c.team_id, c.organization_id, c.expires_at::text AS expires,
                   (c.user_id IS NOT NULL OR c.team_id = $4::text OR c.organization_id = $7::text) IS TRUE AS manage
            FROM "LiteLLM_CredentialsTable" c
            WHERE {_SCOPED} AND (c.user_id = $1 OR c.team_id = $2 OR c.organization_id = $6) AND {_LIVE}
              AND (c.credential_info ->> 'session_id' IS NULL OR c.credential_info ->> 'session_id' = $3::text)
              AND ($5::text[] IS NULL OR c.credential_id = ANY($5::text[]))
            ORDER BY c.created_at DESC
            """,
            scope.user,
            scope.team,
            session,
            scope.managed,
            list(ids) if ids is not None else None,
            scope.organization,
            scope.managed_organization,
        )
        return tuple(CredentialSummary.model_validate(row) for row in rows)

    async def rotate_scoped(self, scope: CredentialScope, credential_id: str, encrypted: str) -> bool:
        live: Final = {"OR": [{"expires_at": None}, {"expires_at": {"gt": datetime.now(timezone.utc)}}]}
        return bool(
            await self._scoped.update_many(
                where={"AND": [scope.owned(credential_id), live]},
                data={"credential_b64": encrypted, "updated_by": scope.user},
            )
        )

    async def delete_scoped(self, scope: CredentialScope, credential_id: str) -> bool:
        return bool(await self._scoped.delete_many(where=scope.owned(credential_id)))

    async def grant(self, sandbox: str, user: str, wanted: Mapping[str, str | None]) -> tuple[str, ...]:
        async with self._writer.tx(timeout=timedelta(seconds=10)) as replacing:
            await replacing.query_raw("SELECT 1 AS locked FROM pg_advisory_xact_lock(hashtextextended($1, 0))", sandbox)
            changed: Final = await replacing.query_raw(
                f"""
                WITH wanted AS (
                    SELECT key AS id, value AS resource FROM jsonb_each_text($3::jsonb)
                ), locked AS (
                    SELECT credential_id AS id, {_LIVE} AS live FROM "LiteLLM_CredentialsTable" c
                    WHERE {_SCOPED}
                      AND ((c.sandbox_grants ? $1::text AND (c.sandbox_grants -> $1::text -> 'revoked') IS NULL)
                           OR c.credential_id = ANY(ARRAY(SELECT id FROM wanted)))
                      AND (c.sandbox_grants -> $1::text IS NULL OR c.sandbox_grants -> $1::text ->> 'user_id' = $2::text
                           OR (c.sandbox_grants -> $1::text ->> 'expires_at')::timestamptz <= now())
                    ORDER BY c.credential_id FOR UPDATE
                )
                UPDATE "LiteLLM_CredentialsTable" c
                SET sandbox_grants = CASE
                        WHEN wanted.id IS NOT NULL THEN jsonb_set(c.sandbox_grants, ARRAY[$1::text], jsonb_build_object(
                            'user_id', $2::text, 'resource', wanted.resource,
                            'expires_at', now() + interval '24 hours'))
                        WHEN c.sandbox_grants -> $1::text ->> 'user_id' = $2::text
                            THEN jsonb_set(c.sandbox_grants, ARRAY[$1::text, 'revoked'], 'true'::jsonb)
                        ELSE c.sandbox_grants - $1::text END,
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
        rows: Final = await self._writer.query_raw(
            f"""
            SELECT {_TARGET}, c.credential_b64 AS encrypted,
                   u.user_id AS grantee,
                   c.sandbox_grants -> $1::text ->> 'resource' AS resource
            FROM "LiteLLM_CredentialsTable" c
            JOIN "LiteLLM_UserTable" u ON u.user_id = c.sandbox_grants -> $1::text ->> 'user_id'
            LEFT JOIN "LiteLLM_TeamTable" t ON t.team_id = c.team_id
            WHERE c.credential_id = $2 AND {_SCOPED} AND {_LIVE}
              AND (c.sandbox_grants -> $1::text ->> 'expires_at')::timestamptz > now()
              AND (c.sandbox_grants -> $1::text -> 'revoked') IS NULL
              AND (u.metadata -> 'scim_active') IS DISTINCT FROM 'false'::jsonb
              AND (c.user_id = u.user_id OR (t.blocked IS FALSE AND c.team_id = ANY(u.teams))
                   OR EXISTS (SELECT 1 FROM "LiteLLM_TeamTable" o WHERE o.organization_id = c.organization_id
                              AND o.blocked IS FALSE AND o.team_id = ANY(u.teams)))
            """,
            sandbox,
            credential_id,
        )
        return GrantedCredential.model_validate(rows[0]) if rows else None

    async def expire_scoped(self) -> None:
        await self._writer.execute_raw(
            """
            WITH expired AS (
                SELECT credential_id FROM "LiteLLM_CredentialsTable"
                WHERE credential_b64 IS NOT NULL AND expires_at <= now()
                ORDER BY credential_id FOR UPDATE SKIP LOCKED
            )
            DELETE FROM "LiteLLM_CredentialsTable" c USING expired WHERE c.credential_id = expired.credential_id
            """
        )
        await self._writer.execute_raw(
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
