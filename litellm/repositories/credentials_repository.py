"""
Credentials repository for database operations on LiteLLM_CredentialsTable.

Global credential lookups exclude user and team rows. Encryption of
credential values is the caller's responsibility (see ``CredentialHelperUtils``),
so reads return the stored values verbatim.
"""

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Final, Protocol, TypeAlias

from litellm.litellm_core_utils.core_helpers import require_attributes
from litellm.models.credentials import CredentialItem
from litellm.repositories.base_repository import DbRecord, record_to_dict
from litellm.repositories.prisma_protocols import TableActions
from litellm.repositories.table_repositories import PrismaTableRepository

if TYPE_CHECKING:
    from prisma import models as prisma_models

    _CredentialsTable: TypeAlias = TableActions[prisma_models.LiteLLM_CredentialsTable]


class _PrismaCredentialsDb(Protocol):
    @property
    def litellm_credentialstable(self) -> "_CredentialsTable": ...


class _PrismaClientView(Protocol):
    @property
    def db(self) -> _PrismaCredentialsDb: ...


class _CredentialsTableRepository(PrismaTableRepository["prisma_models.LiteLLM_CredentialsTable"]):
    table_name = "litellm_credentialstable"


class CredentialsRepository:
    """Repository for credentials database operations, keyed by credential name."""

    def __init__(self, prisma_client: object):
        self._prisma_client = prisma_client

    @property
    def prisma_client(self) -> _PrismaClientView:
        if self._prisma_client is None:
            raise RuntimeError("No DB Connected. See - https://docs.litellm.ai/docs/proxy/virtual_keys")
        return require_attributes(self._prisma_client, _PrismaClientView, "db")

    @property
    def table(self) -> "_CredentialsTable":
        return _CredentialsTableRepository(self._prisma_client).table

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
        return {"credential_name": name, "user_id": None, "team_id": None}

    async def find_all(self) -> Sequence["prisma_models.LiteLLM_CredentialsTable"]:
        return await self.table.find_many(where={"user_id": None, "team_id": None})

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
