from collections.abc import Sequence
from typing import TYPE_CHECKING, Final

from litellm.repositories import rust_database
from litellm.rust_bridge._rust import RustPolicyRepository

if TYPE_CHECKING:
    from prisma.models import LiteLLM_PolicyTable


class PolicyRowsRepository:
    async def records(self, *, use_writer: bool = False) -> list["LiteLLM_PolicyTable"]:
        from prisma.models import LiteLLM_PolicyTable

        rows: Final = await rust_database.required_repository(RustPolicyRepository).records(use_writer=use_writer)
        return [LiteLLM_PolicyTable.model_validate_json(row) for row in rows]

    async def record_by_policy_id(self, policy_id: str, *, use_writer: bool = False) -> "LiteLLM_PolicyTable | None":
        from prisma.models import LiteLLM_PolicyTable

        row: Final = await rust_database.required_repository(RustPolicyRepository).record_by_policy_id(
            policy_id, use_writer=use_writer
        )
        return rust_database.decode(LiteLLM_PolicyTable, row)

    async def first_record_by_policy_name_and_version_status(
        self, policy_name: str, version_status: str, *, use_writer: bool = False
    ) -> "LiteLLM_PolicyTable | None":
        from prisma.models import LiteLLM_PolicyTable

        row: Final = await rust_database.required_repository(
            RustPolicyRepository
        ).first_record_by_policy_name_and_version_status(policy_name, version_status, use_writer=use_writer)
        return rust_database.decode(LiteLLM_PolicyTable, row)

    async def first_record_by_policy_name_by_version_number_desc(
        self, policy_name: str, *, use_writer: bool = False
    ) -> "LiteLLM_PolicyTable | None":
        from prisma.models import LiteLLM_PolicyTable

        row: Final = await rust_database.required_repository(
            RustPolicyRepository
        ).first_record_by_policy_name_by_version_number_desc(policy_name, use_writer=use_writer)
        return rust_database.decode(LiteLLM_PolicyTable, row)

    async def records_by_policy_name_by_version_number_desc(
        self, policy_name: str, *, use_writer: bool = False
    ) -> list["LiteLLM_PolicyTable"]:
        from prisma.models import LiteLLM_PolicyTable

        rows: Final = await rust_database.required_repository(
            RustPolicyRepository
        ).records_by_policy_name_by_version_number_desc(policy_name, use_writer=use_writer)
        return [LiteLLM_PolicyTable.model_validate_json(row) for row in rows]

    async def records_by_version_status_in_by_created_at_desc(
        self, version_status_in: Sequence[str], *, use_writer: bool = False
    ) -> list["LiteLLM_PolicyTable"]:
        from prisma.models import LiteLLM_PolicyTable

        rows: Final = await rust_database.required_repository(
            RustPolicyRepository
        ).records_by_version_status_in_by_created_at_desc(list(version_status_in), use_writer=use_writer)
        return [LiteLLM_PolicyTable.model_validate_json(row) for row in rows]
