"""
VerificationToken repository for database operations on LiteLLM_VerificationToken.
"""

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from types import TracebackType
from typing import TYPE_CHECKING, Final, Protocol

from pydantic import TypeAdapter

from litellm.constants import UI_SESSION_TOKEN_TEAM_ID
from litellm.litellm_core_utils.core_helpers import require_attributes
from litellm.models.verification_token import (
    LiteLLM_VerificationToken,
)
from litellm.repositories import rust_database
from litellm.repositories.base_repository import (
    BaseRepository,
    DbRecord,
    record_to_dict,
)
from litellm.repositories.prisma_protocols import TableActions
from litellm.rust_bridge._rust import RustDatabaseFailure, RustKeyRepository

if TYPE_CHECKING:
    from prisma.models import (
        LiteLLM_DeletedVerificationToken as PrismaDeletedVerificationToken,
    )
    from prisma.models import (
        LiteLLM_VerificationToken as PrismaVerificationToken,
    )


class _VerificationTokenTables(Protocol):
    """The two verification token tables this repository reads and writes."""

    @property
    def litellm_verificationtoken(self) -> TableActions["PrismaVerificationToken"]: ...

    @property
    def litellm_deletedverificationtoken(self) -> TableActions["PrismaDeletedVerificationToken"]: ...


class _VerificationTokenTransactionManager(Protocol):
    async def __aenter__(self) -> _VerificationTokenTables: ...

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> bool | None: ...


class _PrismaVerificationTokenDb(_VerificationTokenTables, Protocol):
    def tx(self) -> _VerificationTokenTransactionManager: ...


class _PrismaClientView(Protocol):
    @property
    def db(self) -> _PrismaVerificationTokenDb: ...


@dataclass(frozen=True, slots=True)
class StoredKeyScope:
    user_id: str | None
    allowed_scope: str | None


STORED_KEY_SCOPE_READ_FAILURES: Final = (RustDatabaseFailure, rust_database.NoDatabaseConnected)

_CACHED_KEY: Final[TypeAdapter[Mapping[str, object] | None]] = TypeAdapter(Mapping[str, object] | None)

_JSON_ENCODED_TOKEN_FIELDS: Final = (
    "aliases",
    "config",
    "permissions",
    "metadata",
    "model_spend",
    "model_max_budget",
    "router_settings",
    "budget_limits",
    "litellm_budget_table",
)


async def find_stored_key_scope(hashed_token: str) -> StoredKeyScope | None:
    """The owner and ``allowed_scope`` the writer holds for the key, or None when no key has the hash. A hash
    rotated away from a key within its grace period answers with the active key."""
    found: Final = await rust_database.required_repository(RustKeyRepository).find_scope(hashed_token)
    return None if found is None else StoredKeyScope(user_id=found[0], allowed_scope=found[1])


class VerificationTokenRepository(BaseRepository[LiteLLM_VerificationToken]):
    """Repository for verification token (API key) database operations."""

    @property
    def _db(self) -> _PrismaVerificationTokenDb:
        return require_attributes(self._connected_client(), _PrismaClientView, "db").db

    @property
    def table(self) -> TableActions["PrismaVerificationToken"]:
        return self._db.litellm_verificationtoken

    @property
    def deleted_table(self) -> TableActions["PrismaDeletedVerificationToken"]:
        return self._db.litellm_deletedverificationtoken

    @property
    def model_class(self) -> type[LiteLLM_VerificationToken]:
        return LiteLLM_VerificationToken

    async def find_for_auth(self, hashed_token: str, *, use_writer: bool = False) -> Mapping[str, object] | None:
        """The key as auth reads it and as the auth cache holds it, read by the Rust repository: the
        ``combined_view`` row shaped into ``UserAPIKeyAuth``'s fields, with no object permission nested.

        A hash rotated away from a key within its grace period answers with the active key, so the deprecated
        token fallback needs no second call. ``use_writer`` reads the writer instead of a replica."""
        return _CACHED_KEY.validate_python(
            await rust_database.required_repository(RustKeyRepository).find(hashed_token, use_writer=use_writer)
        )

    def _to_model(self, record: DbRecord | None) -> LiteLLM_VerificationToken | None:
        """Convert a database record to a VerificationToken model."""
        if record is None:
            return None

        decoded: Final = {
            field: json.loads(value) if field in _JSON_ENCODED_TOKEN_FIELDS and isinstance(value, str) else value
            for field, value in record_to_dict(record).items()
        }
        organization_id: Final = decoded.get("organization_id")
        data: Final = (
            decoded
            if decoded.get("org_id") is not None or organization_id is None
            else {**decoded, "org_id": organization_id}
        )

        return LiteLLM_VerificationToken.model_validate(data)

    async def find_by_id(self, token: str, id_field: str = "token") -> LiteLLM_VerificationToken | None:
        return await super().find_by_id(token, id_field)

    async def find_by_alias(self, key_alias: str) -> LiteLLM_VerificationToken | None:
        """Find a token by key alias."""
        records: Final[Sequence[PrismaVerificationToken]] = await self.table.find_many(where={"key_alias": key_alias})
        if records:
            return self._to_model(records[0])
        return None

    async def find_by_user_id(self, user_id: str) -> list[LiteLLM_VerificationToken]:
        """Find all tokens belonging to a user."""
        records: Final[Sequence[PrismaVerificationToken]] = await self.table.find_many(where={"user_id": user_id})
        return self._to_model_list(records)

    async def find_newest_reusable_key(self, user_id: str, team_id: str | None) -> LiteLLM_VerificationToken | None:
        records: Final[Sequence[PrismaVerificationToken]] = await self.table.find_many(
            where={
                "user_id": user_id,
                "team_id": team_id,
                "expires": None,
                "AND": [
                    {"OR": [{"blocked": False}, {"blocked": None}]},
                    {
                        "OR": [
                            {"team_id": None},
                            {"team_id": {"not": UI_SESSION_TOKEN_TEAM_ID}},
                        ]
                    },
                ],
            },
            order={"created_at": "desc"},
        )
        return next(
            (key for key in self._to_model_list(records) if key.metadata.get("auto_registered") is not True),
            None,
        )

    async def find_by_team_id(self, team_id: str) -> list[LiteLLM_VerificationToken]:
        """Find all tokens belonging to a team."""
        records: Final[Sequence[PrismaVerificationToken]] = await self.table.find_many(where={"team_id": team_id})
        return self._to_model_list(records)

    async def find_by_project_id(self, project_id: str) -> list[LiteLLM_VerificationToken]:
        """Find all tokens belonging to a project."""
        records: Final[Sequence[PrismaVerificationToken]] = await self.table.find_many(where={"project_id": project_id})
        return self._to_model_list(records)

    async def find_active_tokens(self) -> list[LiteLLM_VerificationToken]:
        """Find all active (non-expired, non-blocked) tokens."""
        records: Final[Sequence[PrismaVerificationToken]] = await self.table.find_many(
            where={
                "blocked": {"not": True},
                "OR": [{"expires": None}, {"expires": {"gt": datetime.utcnow()}}],
            }
        )
        return self._to_model_list(records)

    def _build_token_data(
        self,
        token: str,
        key_name: str | None = None,
        key_alias: str | None = None,
        max_budget: float | None = None,
        expires: datetime | None = None,
        models: list[str] | None = None,
        aliases: dict[str, str] | None = None,
        config: Mapping[str, object] | None = None,
        user_id: str | None = None,
        team_id: str | None = None,
        agent_id: str | None = None,
        project_id: str | None = None,
        max_parallel_requests: int | None = None,
        metadata: Mapping[str, object] | None = None,
        tpm_limit: int | None = None,
        rpm_limit: int | None = None,
        budget_duration: str | None = None,
        allowed_cache_controls: list[str] | None = None,
        allowed_routes: list[str] | None = None,
        permissions: Mapping[str, object] | None = None,
        org_id: str | None = None,
        created_by: str | None = None,
        object_permission_id: str | None = None,
        access_group_ids: list[str] | None = None,
        budget_id: str | None = None,
    ) -> dict[str, object]:
        """Build data dictionary for token creation."""
        json_fields: Final = {
            "aliases": aliases,
            "config": config,
            "metadata": metadata,
            "permissions": permissions,
        }
        simple_fields: Final = {
            "token": token,
            "key_name": key_name,
            "key_alias": key_alias,
            "max_budget": max_budget,
            "expires": expires,
            "models": models,
            "user_id": user_id,
            "team_id": team_id,
            "agent_id": agent_id,
            "project_id": project_id,
            "max_parallel_requests": max_parallel_requests,
            "tpm_limit": tpm_limit,
            "rpm_limit": rpm_limit,
            "budget_duration": budget_duration,
            "allowed_cache_controls": allowed_cache_controls,
            "allowed_routes": allowed_routes,
            "object_permission_id": object_permission_id,
            "access_group_ids": access_group_ids,
            "budget_id": budget_id,
        }
        data: Final[dict[str, object]] = {k: v for k, v in simple_fields.items() if v is not None}
        for key, val in json_fields.items():
            if val is not None:
                data[key] = json.dumps(val)
        if org_id is not None:
            data["organization_id"] = org_id
        if created_by is not None:
            data["created_by"] = created_by
            data["updated_by"] = created_by
        return data

    async def create_token(
        self,
        token: str,
        key_name: str | None = None,
        key_alias: str | None = None,
        max_budget: float | None = None,
        expires: datetime | None = None,
        models: list[str] | None = None,
        aliases: dict[str, str] | None = None,
        config: Mapping[str, object] | None = None,
        user_id: str | None = None,
        team_id: str | None = None,
        agent_id: str | None = None,
        project_id: str | None = None,
        max_parallel_requests: int | None = None,
        metadata: Mapping[str, object] | None = None,
        tpm_limit: int | None = None,
        rpm_limit: int | None = None,
        budget_duration: str | None = None,
        allowed_cache_controls: list[str] | None = None,
        allowed_routes: list[str] | None = None,
        permissions: Mapping[str, object] | None = None,
        org_id: str | None = None,
        created_by: str | None = None,
        object_permission_id: str | None = None,
        access_group_ids: list[str] | None = None,
        budget_id: str | None = None,
    ) -> LiteLLM_VerificationToken:
        """Create a new verification token."""
        data: Final = self._build_token_data(
            token=token,
            key_name=key_name,
            key_alias=key_alias,
            max_budget=max_budget,
            expires=expires,
            models=models,
            aliases=aliases,
            config=config,
            user_id=user_id,
            team_id=team_id,
            agent_id=agent_id,
            project_id=project_id,
            max_parallel_requests=max_parallel_requests,
            metadata=metadata,
            tpm_limit=tpm_limit,
            rpm_limit=rpm_limit,
            budget_duration=budget_duration,
            allowed_cache_controls=allowed_cache_controls,
            allowed_routes=allowed_routes,
            permissions=permissions,
            org_id=org_id,
            created_by=created_by,
            object_permission_id=object_permission_id,
            access_group_ids=access_group_ids,
            budget_id=budget_id,
        )
        return await self.create(data)

    async def update_token(
        self,
        token: str,
        updated_by: str | None = None,
        key_name: str | None = None,
        key_alias: str | None = None,
        max_budget: float | None = None,
        expires: datetime | None = None,
        models: list[str] | None = None,
        aliases: dict[str, str] | None = None,
        config: Mapping[str, object] | None = None,
        max_parallel_requests: int | None = None,
        metadata: Mapping[str, object] | None = None,
        tpm_limit: int | None = None,
        rpm_limit: int | None = None,
        budget_duration: str | None = None,
        allowed_cache_controls: list[str] | None = None,
        allowed_routes: list[str] | None = None,
        permissions: Mapping[str, object] | None = None,
        blocked: bool | None = None,
        object_permission_id: str | None = None,
        access_group_ids: list[str] | None = None,
    ) -> LiteLLM_VerificationToken | None:
        """Update a verification token."""
        data: Final[dict[str, object]] = {}
        if updated_by is not None:
            data["updated_by"] = updated_by
        if key_name is not None:
            data["key_name"] = key_name
        if key_alias is not None:
            data["key_alias"] = key_alias
        if max_budget is not None:
            data["max_budget"] = max_budget
        if expires is not None:
            data["expires"] = expires
        if models is not None:
            data["models"] = models
        if aliases is not None:
            data["aliases"] = json.dumps(aliases)
        if config is not None:
            data["config"] = json.dumps(config)
        if max_parallel_requests is not None:
            data["max_parallel_requests"] = max_parallel_requests
        if metadata is not None:
            data["metadata"] = json.dumps(metadata)
        if tpm_limit is not None:
            data["tpm_limit"] = tpm_limit
        if rpm_limit is not None:
            data["rpm_limit"] = rpm_limit
        if budget_duration is not None:
            data["budget_duration"] = budget_duration
        if allowed_cache_controls is not None:
            data["allowed_cache_controls"] = allowed_cache_controls
        if allowed_routes is not None:
            data["allowed_routes"] = allowed_routes
        if permissions is not None:
            data["permissions"] = json.dumps(permissions)
        if blocked is not None:
            data["blocked"] = blocked
        if object_permission_id is not None:
            data["object_permission_id"] = object_permission_id
        if access_group_ids is not None:
            data["access_group_ids"] = access_group_ids

        return await self.update(token, data, id_field="token")

    async def delete_token(
        self,
        token: str,
        deleted_by: str | None = None,
        deleted_by_api_key: str | None = None,
        litellm_changed_by: str | None = None,
    ) -> LiteLLM_VerificationToken | None:
        """Delete a token and archive it to the deleted tokens table.

        Uses a transaction to ensure atomicity of the archive-then-delete operation.
        """
        token_record: Final = await self.find_by_id(token)
        if token_record is None:
            return None

        archive_data: Final = self._build_archive_data(token_record)
        archive_data["deleted_by"] = deleted_by
        archive_data["deleted_by_api_key"] = deleted_by_api_key
        archive_data["litellm_changed_by"] = litellm_changed_by
        archive_data["deleted_at"] = datetime.utcnow()

        async with self._db.tx() as tx:
            await tx.litellm_deletedverificationtoken.create(data=archive_data)
            await tx.litellm_verificationtoken.delete(where={"token": token})

        return token_record

    def _build_archive_data(self, token: LiteLLM_VerificationToken) -> dict[str, object]:
        """Build archive data with only columns present in LiteLLM_DeletedVerificationToken.

        Serializes JSON columns to strings (the archive table stores them as JSON
        columns the same way the live table does) and maps ``org_id`` onto the
        ``organization_id`` column so the foreign key is preserved.
        """
        data: Final[dict[str, object]] = token.model_dump(exclude_none=True)
        for field in ("object_permission", "litellm_budget_table", "budget_limits"):
            data.pop(field, None)

        org_id: Final = data.pop("org_id", None)
        if org_id is not None:
            data["organization_id"] = org_id

        json_fields: Final = [
            "aliases",
            "config",
            "permissions",
            "metadata",
            "model_spend",
            "model_max_budget",
            "router_settings",
        ]
        for field in json_fields:
            if field in data:
                data[field] = json.dumps(data[field])
        return data

    async def update_spend(self, token: str, spend: float) -> LiteLLM_VerificationToken | None:
        """Update token spend."""
        return await self.update(token, {"spend": spend}, id_field="token")

    async def update_last_active(self, token: str) -> LiteLLM_VerificationToken | None:
        """Update the last_active timestamp."""
        return await self.update(token, {"last_active": datetime.utcnow()}, id_field="token")

    async def block_token(self, token: str, updated_by: str | None = None) -> LiteLLM_VerificationToken | None:
        """Block a token."""
        data: Final[dict[str, object]] = {"blocked": True}
        if updated_by is not None:
            data["updated_by"] = updated_by
        return await self.update(token, data, id_field="token")

    async def unblock_token(self, token: str, updated_by: str | None = None) -> LiteLLM_VerificationToken | None:
        """Unblock a token."""
        data: Final[dict[str, object]] = {"blocked": False}
        if updated_by is not None:
            data["updated_by"] = updated_by
        return await self.update(token, data, id_field="token")
