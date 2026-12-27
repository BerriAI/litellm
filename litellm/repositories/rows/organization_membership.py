from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Final

from litellm.repositories import rust_database
from litellm.repositories.row_values import encode_fields
from litellm.rust_bridge._rust import RustOrganizationMembershipRepository

if TYPE_CHECKING:
    from prisma.models import LiteLLM_OrganizationMembership


class OrganizationMembershipRowsRepository:
    def __init__(self, client: object) -> None:
        self._repository: Final = rust_database.connected_repository(RustOrganizationMembershipRepository, client)

    async def records_by_user_id(
        self, user_id: str, *, use_writer: bool = False
    ) -> Sequence["LiteLLM_OrganizationMembership"]:
        from prisma.models import LiteLLM_OrganizationMembership

        rows: Final = await self._repository.records_by_user_id(
            user_id, use_writer=rust_database.read_from_writer(use_writer)
        )
        return [LiteLLM_OrganizationMembership.model_validate_json(row) for row in rows]

    async def records_by_user_id_in(
        self, user_id_in: Sequence[str], *, use_writer: bool = False
    ) -> Sequence["LiteLLM_OrganizationMembership"]:
        from prisma.models import LiteLLM_OrganizationMembership

        rows: Final = await self._repository.records_by_user_id_in(
            list(user_id_in), use_writer=rust_database.read_from_writer(use_writer)
        )
        return [LiteLLM_OrganizationMembership.model_validate_json(row) for row in rows]

    async def records_by_user_id_and_user_role(
        self, user_id: str, user_role: str, *, use_writer: bool = False
    ) -> Sequence["LiteLLM_OrganizationMembership"]:
        from prisma.models import LiteLLM_OrganizationMembership

        rows: Final = await self._repository.records_by_user_id_and_user_role(
            user_id, user_role, use_writer=rust_database.read_from_writer(use_writer)
        )
        return [LiteLLM_OrganizationMembership.model_validate_json(row) for row in rows]

    async def records_by_user_id_and_organization_id_and_user_role(
        self, user_id: str, organization_id: str, user_role: str, *, use_writer: bool = False
    ) -> Sequence["LiteLLM_OrganizationMembership"]:
        from prisma.models import LiteLLM_OrganizationMembership

        rows: Final = await self._repository.records_by_user_id_and_organization_id_and_user_role(
            user_id, organization_id, user_role, use_writer=rust_database.read_from_writer(use_writer)
        )
        return [LiteLLM_OrganizationMembership.model_validate_json(row) for row in rows]

    async def delete_by_user_id_and_organization_id(
        self, user_id: str, organization_id: str
    ) -> "LiteLLM_OrganizationMembership | None":
        from prisma.models import LiteLLM_OrganizationMembership

        stored: Final = await self._repository.delete_by_user_id_and_organization_id(user_id, organization_id)
        return rust_database.decode(LiteLLM_OrganizationMembership, stored)

    async def update_user_role_by_user_id_and_organization_id(
        self, user_id: str, organization_id: str, user_role: str | None
    ) -> "LiteLLM_OrganizationMembership | None":
        from prisma.models import LiteLLM_OrganizationMembership

        stored: Final = await self._repository.update_user_role_by_user_id_and_organization_id(
            user_id, organization_id, user_role
        )
        return rust_database.decode(LiteLLM_OrganizationMembership, stored)

    async def update_budget_id_by_user_id_and_organization_id(
        self, user_id: str, organization_id: str, budget_id: str | None
    ) -> "LiteLLM_OrganizationMembership | None":
        from prisma.models import LiteLLM_OrganizationMembership

        stored: Final = await self._repository.update_budget_id_by_user_id_and_organization_id(
            user_id, organization_id, budget_id
        )
        return rust_database.decode(LiteLLM_OrganizationMembership, stored)

    async def record_by_user_id_and_organization_id(
        self, user_id: str, organization_id: str, *, use_writer: bool = False
    ) -> "LiteLLM_OrganizationMembership | None":
        from prisma.models import LiteLLM_OrganizationMembership

        stored: Final = await self._repository.record_by_user_id_and_organization_id(
            user_id, organization_id, use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.decode(LiteLLM_OrganizationMembership, stored)

    async def records_by_organization_id_and_user_id_in(
        self, organization_id: str, user_id_in: Sequence[str], *, use_writer: bool = False
    ) -> "Sequence[LiteLLM_OrganizationMembership]":
        from prisma.models import LiteLLM_OrganizationMembership

        stored: Final = await self._repository.records_by_organization_id_and_user_id_in(
            organization_id, list(user_id_in), use_writer=rust_database.read_from_writer(use_writer)
        )
        return [LiteLLM_OrganizationMembership.model_validate_json(row) for row in stored]

    async def record_by_user_id_and_organization_id_with_budget(
        self, user_id: str, organization_id: str, *, use_writer: bool = False
    ) -> "LiteLLM_OrganizationMembership | None":
        from prisma.models import LiteLLM_OrganizationMembership

        stored: Final = await self._repository.record_by_user_id_and_organization_id_with_budget(
            user_id, organization_id, use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.decode(LiteLLM_OrganizationMembership, stored)

    async def increment_spend(self, organization_id: str, user_id: str, cost: float) -> int:
        return await self._repository.increment_spend(organization_id, user_id, cost)

    async def lock_organization_members(self, organization_id: str) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.lock_organization_members(organization_id)
        return rust_database.raw_rows(stored)

    async def delete_for_organization(self, organization_id: str) -> int:
        return await self._repository.delete_for_organization(organization_id)

    async def insert_membership(self, values: Mapping[str, object]) -> "LiteLLM_OrganizationMembership":
        from prisma.models import LiteLLM_OrganizationMembership

        stored: Final = await self._repository.insert_membership(
            encode_fields(values, ("organization_id", "user_id", "user_role", "budget_id"))
        )
        return LiteLLM_OrganizationMembership.model_validate_json(stored)

    async def delete_rows_by_user_id_in(self, user_ids: Sequence[str]) -> int:
        return await self._repository.delete_rows_by_user_id_in(list(user_ids))
