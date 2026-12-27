"""
VerificationToken repository for database operations on LiteLLM_VerificationToken.
"""

import json
from collections.abc import Iterable, Mapping, Sequence
from types import TracebackType
from typing import TYPE_CHECKING, Final, Protocol

from pydantic import TypeAdapter

from litellm import repositories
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
from litellm.repositories.chunked_in import fetch_in_chunks
from litellm.repositories.prisma_protocols import TableActions
from litellm.rust_bridge._rust import RustKeyLookupRepository, RustKeyRepository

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

    async def find_by_tokens(self, tokens: Iterable[str]) -> list[LiteLLM_VerificationToken]:
        rows: Final = await fetch_in_chunks(
            tokens,
            lambda chunk: repositories.rows.KeyLookupRowsRepository(self.prisma_client).records_by_token_in(chunk),
        )
        return self._to_model_list(rows)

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
        repository: Final = repositories.rows.KeyLookupRowsRepository(self.prisma_client)
        if id_field == "key_id":
            return self._to_model(await repository.record_by_key_id(token))
        if id_field != "token":
            raise ValueError(f"Unknown unique field {id_field!r}")
        return self._to_model(await repository.record_by_token(token))

    async def find_by_alias(self, key_alias: str) -> LiteLLM_VerificationToken | None:
        """Find a token by key alias."""
        records: Final[Sequence[PrismaVerificationToken]] = await repositories.rows.KeyLookupRowsRepository(
            self._prisma_client
        ).records_by_key_alias(key_alias)
        if records:
            return self._to_model(records[0])
        return None

    @staticmethod
    def _lookups() -> RustKeyLookupRepository:
        return rust_database.required_repository(RustKeyLookupRepository)

    async def newest_reusable_token(self, user_id: str, team_id: str | None) -> str | None:
        """The hash of the newest key of ``user_id`` in ``team_id``, None being no team, that JWT auth may reuse: one
        that never expires, is not blocked, is not a UI session, and was not registered by JWT auth itself."""
        return await self._lookups().newest_reusable_token(
            user_id, team_id, ui_session_team_id=UI_SESSION_TOKEN_TEAM_ID
        )

    async def alias_in_use(self, key_alias: str, *, except_token: str | None = None) -> bool:
        """Whether a key other than ``except_token`` has the alias."""
        return await self._lookups().alias_in_use(key_alias, except_token=except_token)

    async def tokens_of_user(self, user_id: str) -> Sequence[str]:
        """The hash of every key ``user_id`` owns."""
        return await self._lookups().tokens_of_user(user_id)

    async def count_of_project(self, project_id: str) -> int:
        return await self._lookups().count_of_project(project_id)

    async def limits_of_team(self, team_id: str) -> Sequence[LiteLLM_VerificationToken]:
        """Every key of ``team_id``, with only its hash, throughput limits and metadata filled in."""
        return tuple(
            LiteLLM_VerificationToken.model_validate_json(row) for row in await self._lookups().limits_of_team(team_id)
        )

    async def find_by_team_id(self, team_id: str) -> list[LiteLLM_VerificationToken]:
        """Find all tokens belonging to a team."""
        records: Final[Sequence[PrismaVerificationToken]] = await repositories.rows.KeyLookupRowsRepository(
            self._prisma_client
        ).records_by_team_id(team_id)
        return self._to_model_list(records)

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
        return self._to_model(
            await repositories.rows.KeyLookupRowsRepository(self.prisma_client).update_spend_by_token(token, spend)
        )
