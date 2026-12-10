"""
Organization repository for database operations on LiteLLM_OrganizationTable.
"""

from collections.abc import Mapping, Sequence
from itertools import chain
from typing import TYPE_CHECKING, Final

from litellm.models.organization import LiteLLM_OrganizationTable
from litellm.repositories import rust_database
from litellm.repositories.base_repository import BaseRepository
from litellm.repositories.chunked_in import IN_LIST_CHUNK_SIZE
from litellm.repositories.prisma_protocols import TableActions
from litellm.repositories.strict_cache_refill import strict_cache_refill
from litellm.repositories.table_repositories import PrismaTableRepository
from litellm.rust_bridge._rust import RustOrganizationRepository

if TYPE_CHECKING:
    from prisma import models as prisma_models


class _OrganizationTable(PrismaTableRepository["prisma_models.LiteLLM_OrganizationTable"]):
    table_name = "litellm_organizationtable"


class OrganizationRepository(BaseRepository[LiteLLM_OrganizationTable]):
    """Repository for organization database operations."""

    @property
    def table(self) -> TableActions["prisma_models.LiteLLM_OrganizationTable"]:
        return _OrganizationTable(self._prisma_client).table

    @property
    def model_class(self) -> type[LiteLLM_OrganizationTable]:
        return LiteLLM_OrganizationTable

    async def find_by_id(
        self, organization_id: str, id_field: str = "organization_id"
    ) -> LiteLLM_OrganizationTable | None:
        return await super().find_by_id(organization_id, id_field)

    async def find_with_optional_budget(
        self, organization_id: str, *, include_budget_table: bool = False
    ) -> LiteLLM_OrganizationTable | None:
        """An organization, with its budget row when asked."""
        if strict_cache_refill():
            row: Final = await _OrganizationTable(self._prisma_client, use_writer=True).table.find_unique(
                where={"organization_id": organization_id},
                include={"litellm_budget_table": True} if include_budget_table else None,
            )
            return self._to_model(row)
        found: Final = await rust_database.required_repository(RustOrganizationRepository).find_with_optional_budget(
            organization_id, include_budget_table=include_budget_table
        )
        return rust_database.decode(LiteLLM_OrganizationTable, found)

    async def find_up_to_two_by_alias(self, organization_alias: str) -> tuple[LiteLLM_OrganizationTable, ...]:
        """At most two organizations with this alias, so the caller can refuse an ambiguous alias."""
        if strict_cache_refill():
            rows: Final = await _OrganizationTable(self._prisma_client, use_writer=True).table.find_many(
                where={"organization_alias": organization_alias},
                take=2,
            )
            return tuple(self._to_model_list(rows))
        found: Final = await rust_database.required_repository(RustOrganizationRepository).find_up_to_two_by_alias(
            organization_alias
        )
        return tuple(LiteLLM_OrganizationTable.model_validate_json(organization) for organization in found)

    async def find_by_alias(self, organization_alias: str) -> LiteLLM_OrganizationTable | None:
        """Find an organization by alias."""
        organizations: Final = await self.find_many(where={"organization_alias": organization_alias})
        return organizations[0] if organizations else None

    async def for_email_delivery(self, organization_id: str) -> "prisma_models.LiteLLM_OrganizationTable | None":
        return await _OrganizationTable(self._prisma_client, use_writer=True).table.find_unique(
            where={"organization_id": organization_id}
        )

    async def charged_with_budgets(
        self, organization_ids: Sequence[str]
    ) -> tuple["prisma_models.LiteLLM_OrganizationTable", ...]:
        table: Final = _OrganizationTable(self._prisma_client, use_writer=True).table
        pages: Final = [
            await table.find_many(
                # bounded-ok: each slice contains at most IN_LIST_CHUNK_SIZE organization IDs
                where={"organization_id": {"in": organization_ids[start : start + IN_LIST_CHUNK_SIZE]}},
                include={"litellm_budget_table": True},
            )
            for start in range(0, len(organization_ids), IN_LIST_CHUNK_SIZE)
        ]
        return tuple(chain.from_iterable(pages))

    async def create_organization(
        self,
        organization_alias: str,
        budget_id: str,
        created_by: str,
        organization_id: str | None = None,
        metadata: Mapping[str, object] | None = None,
        models: list[str] | None = None,
        object_permission_id: str | None = None,
    ) -> LiteLLM_OrganizationTable:
        """Create a new organization."""
        data: Final[dict[str, object]] = {
            "organization_alias": organization_alias,
            "budget_id": budget_id,
            "created_by": created_by,
            "updated_by": created_by,
        }
        if organization_id is not None:
            data["organization_id"] = organization_id
        if metadata is not None:
            data["metadata"] = metadata
        if models is not None:
            data["models"] = models
        if object_permission_id is not None:
            data["object_permission_id"] = object_permission_id

        return await self.create(data)

    async def update_organization(
        self,
        organization_id: str,
        updated_by: str,
        organization_alias: str | None = None,
        budget_id: str | None = None,
        metadata: Mapping[str, object] | None = None,
        models: list[str] | None = None,
        object_permission_id: str | None = None,
    ) -> LiteLLM_OrganizationTable | None:
        """Update an organization."""
        data: Final[dict[str, object]] = {"updated_by": updated_by}
        if organization_alias is not None:
            data["organization_alias"] = organization_alias
        if budget_id is not None:
            data["budget_id"] = budget_id
        if metadata is not None:
            data["metadata"] = metadata
        if models is not None:
            data["models"] = models
        if object_permission_id is not None:
            data["object_permission_id"] = object_permission_id

        return await self.update(organization_id, data, id_field="organization_id")

    async def delete_organization(self, organization_id: str) -> LiteLLM_OrganizationTable | None:
        """Delete an organization."""
        return await self.delete(organization_id, id_field="organization_id")

    async def update_spend(self, organization_id: str, spend: float) -> LiteLLM_OrganizationTable | None:
        """Update organization spend."""
        return await self.update(organization_id, {"spend": spend}, id_field="organization_id")
