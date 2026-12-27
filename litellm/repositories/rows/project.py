from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Final

from litellm.repositories import rust_database
from litellm.repositories.row_values import encode_fields
from litellm.rust_bridge._rust import RustProjectRepository

if TYPE_CHECKING:
    from prisma.models import LiteLLM_ProjectTable


class ProjectRowsRepository:
    def __init__(self, client: object) -> None:
        self._repository: Final = rust_database.connected_repository(RustProjectRepository, client)

    async def record_by_project_id(self, project_id: str, *, use_writer: bool = False) -> "LiteLLM_ProjectTable | None":
        from prisma.models import LiteLLM_ProjectTable

        row: Final = await self._repository.record_by_project_id(
            project_id, use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.decode(LiteLLM_ProjectTable, row)

    async def records_with_budget_and_object_permission(
        self, *, use_writer: bool = False
    ) -> Sequence["LiteLLM_ProjectTable"]:
        from prisma.models import LiteLLM_ProjectTable

        rows: Final = await self._repository.records_with_budget_and_object_permission(
            use_writer=rust_database.read_from_writer(use_writer)
        )
        return [LiteLLM_ProjectTable.model_validate_json(row) for row in rows]

    async def record_by_project_id_with_budget_and_object_permission(
        self, project_id: str, *, use_writer: bool = False
    ) -> "LiteLLM_ProjectTable | None":
        from prisma.models import LiteLLM_ProjectTable

        row: Final = await self._repository.record_by_project_id_with_budget_and_object_permission(
            project_id, use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.decode(LiteLLM_ProjectTable, row)

    async def records_by_team_id(self, team_id: str, *, use_writer: bool = False) -> Sequence["LiteLLM_ProjectTable"]:
        from prisma.models import LiteLLM_ProjectTable

        rows: Final = await self._repository.records_by_team_id(
            team_id, use_writer=rust_database.read_from_writer(use_writer)
        )
        return [LiteLLM_ProjectTable.model_validate_json(row) for row in rows]

    async def delete_by_project_id(self, project_id: str) -> "LiteLLM_ProjectTable | None":
        from prisma.models import LiteLLM_ProjectTable

        stored: Final = await self._repository.delete_by_project_id(project_id)
        return rust_database.decode(LiteLLM_ProjectTable, stored)

    async def app_resource_page(
        self, skip: int, take: int, *, use_writer: bool = False
    ) -> "Sequence[LiteLLM_ProjectTable]":
        from prisma.models import LiteLLM_ProjectTable

        stored: Final = await self._repository.app_resource_page(
            skip, take, use_writer=rust_database.read_from_writer(use_writer)
        )
        return [LiteLLM_ProjectTable.model_validate_json(row) for row in stored]

    async def project_model_spend(self, project_id: str, *, use_writer: bool = False) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.project_model_spend(
            project_id, use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.raw_rows(stored)

    async def lock_project_allowlists(self, model_name: str) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.lock_project_allowlists(model_name)
        return rust_database.raw_rows(stored)

    async def increment_spend(self, project_id: str, cost: float) -> int:
        return await self._repository.increment_spend(project_id, cost)

    async def lock_budget(self, project_id: str) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.lock_budget(project_id)
        return rust_database.raw_rows(stored)

    async def assign_budget(self, project_id: str, changes: Mapping[str, object]) -> "LiteLLM_ProjectTable | None":
        from prisma.models import LiteLLM_ProjectTable

        stored: Final = await self._repository.assign_budget(project_id, encode_fields(changes, ("budget_id",)))
        return rust_database.decode(LiteLLM_ProjectTable, stored)

    async def visible_projects(
        self, team_ids: Sequence[str], organization_ids: Sequence[str], *, use_writer: bool = False
    ) -> "Sequence[LiteLLM_ProjectTable]":
        from prisma.models import LiteLLM_ProjectTable

        stored: Final = await self._repository.visible_projects(
            list(team_ids), list(organization_ids), use_writer=rust_database.read_from_writer(use_writer)
        )
        return [LiteLLM_ProjectTable.model_validate_json(row) for row in stored]

    async def insert_project(self, values: Mapping[str, object]) -> "LiteLLM_ProjectTable":
        from prisma.models import LiteLLM_ProjectTable

        stored: Final = await self._repository.insert_project(
            encode_fields(
                values,
                (
                    "project_id",
                    "project_alias",
                    "description",
                    "team_id",
                    "budget_id",
                    "metadata",
                    "models",
                    "spend",
                    "model_spend",
                    "model_rpm_limit",
                    "model_tpm_limit",
                    "blocked",
                    "object_permission_id",
                    "created_at",
                    "created_by",
                    "updated_at",
                    "updated_by",
                ),
                ("metadata", "model_spend", "model_rpm_limit", "model_tpm_limit"),
            )
        )
        return LiteLLM_ProjectTable.model_validate_json(stored)

    async def change_project(self, project_id: str, changes: Mapping[str, object]) -> "LiteLLM_ProjectTable | None":
        from prisma.models import LiteLLM_ProjectTable

        stored: Final = await self._repository.change_project(
            project_id,
            encode_fields(
                changes,
                (
                    "project_alias",
                    "description",
                    "team_id",
                    "budget_id",
                    "metadata",
                    "models",
                    "spend",
                    "model_spend",
                    "model_rpm_limit",
                    "model_tpm_limit",
                    "blocked",
                    "object_permission_id",
                    "updated_at",
                    "updated_by",
                ),
                ("metadata", "model_spend", "model_rpm_limit", "model_tpm_limit"),
            ),
        )
        return rust_database.decode(LiteLLM_ProjectTable, stored)

    async def rows_for_spend_reset(
        self, budget_ids: Sequence[str], *, use_writer: bool = False
    ) -> "Sequence[LiteLLM_ProjectTable]":
        from prisma.models import LiteLLM_ProjectTable

        stored: Final = await self._repository.rows_for_spend_reset(
            list(budget_ids), use_writer=rust_database.read_from_writer(use_writer)
        )
        return [LiteLLM_ProjectTable.model_validate_json(row) for row in stored]

    async def reset_linked_spend(self, budgets: str) -> int:
        return await self._repository.reset_linked_spend(budgets)

    async def lock_reset_rows(self, budget_ids: Sequence[str]) -> None:
        await self._repository.lock_reset_rows(list(budget_ids))

    async def other_project_allocations(
        self, field: str, owner_id: str, *, use_writer: bool = False
    ) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.other_project_allocations(
            field, owner_id, use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.raw_rows(stored)

    async def first_record_by_project_alias(
        self, project_alias: str, *, use_writer: bool = False
    ) -> "LiteLLM_ProjectTable | None":
        from prisma.models import LiteLLM_ProjectTable

        stored: Final = await self._repository.first_record_by_project_alias(
            project_alias, use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.decode(LiteLLM_ProjectTable, stored)

    async def update_project(self, project_id: str, changes: Mapping[str, object]) -> "LiteLLM_ProjectTable | None":
        from prisma.models import LiteLLM_ProjectTable

        stored: Final = await self._repository.update_project(
            project_id,
            encode_fields(
                changes,
                (
                    "blocked",
                    "budget_id",
                    "description",
                    "metadata",
                    "model_rpm_limit",
                    "model_tpm_limit",
                    "models",
                    "object_permission_id",
                    "project_alias",
                    "spend",
                    "team_id",
                    "updated_by",
                ),
                ("metadata", "model_rpm_limit", "model_tpm_limit"),
            ),
        )
        return rust_database.decode(LiteLLM_ProjectTable, stored)
