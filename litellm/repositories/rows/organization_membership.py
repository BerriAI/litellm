from collections.abc import Sequence
from typing import TYPE_CHECKING, Final

from litellm.repositories import rust_database
from litellm.rust_bridge._rust import RustOrganizationMembershipRepository

if TYPE_CHECKING:
    from prisma.models import LiteLLM_OrganizationMembership


class OrganizationMembershipRowsRepository:
    async def records_by_user_id(
        self, user_id: str, *, use_writer: bool = False
    ) -> list["LiteLLM_OrganizationMembership"]:
        from prisma.models import LiteLLM_OrganizationMembership

        rows: Final = await rust_database.required_repository(RustOrganizationMembershipRepository).records_by_user_id(
            user_id, use_writer=use_writer
        )
        return [LiteLLM_OrganizationMembership.model_validate_json(row) for row in rows]

    async def records_by_user_id_in(
        self, user_id_in: Sequence[str], *, use_writer: bool = False
    ) -> list["LiteLLM_OrganizationMembership"]:
        from prisma.models import LiteLLM_OrganizationMembership

        rows: Final = await rust_database.required_repository(
            RustOrganizationMembershipRepository
        ).records_by_user_id_in(list(user_id_in), use_writer=use_writer)
        return [LiteLLM_OrganizationMembership.model_validate_json(row) for row in rows]

    async def records_by_user_id_and_user_role(
        self, user_id: str, user_role: str, *, use_writer: bool = False
    ) -> list["LiteLLM_OrganizationMembership"]:
        from prisma.models import LiteLLM_OrganizationMembership

        rows: Final = await rust_database.required_repository(
            RustOrganizationMembershipRepository
        ).records_by_user_id_and_user_role(user_id, user_role, use_writer=use_writer)
        return [LiteLLM_OrganizationMembership.model_validate_json(row) for row in rows]

    async def records_by_user_id_and_organization_id_and_user_role(
        self, user_id: str, organization_id: str, user_role: str, *, use_writer: bool = False
    ) -> list["LiteLLM_OrganizationMembership"]:
        from prisma.models import LiteLLM_OrganizationMembership

        rows: Final = await rust_database.required_repository(
            RustOrganizationMembershipRepository
        ).records_by_user_id_and_organization_id_and_user_role(
            user_id, organization_id, user_role, use_writer=use_writer
        )
        return [LiteLLM_OrganizationMembership.model_validate_json(row) for row in rows]
