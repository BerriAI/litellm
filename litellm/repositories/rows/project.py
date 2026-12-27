from typing import TYPE_CHECKING, Final

from litellm.repositories import rust_database
from litellm.rust_bridge._rust import RustProjectRepository

if TYPE_CHECKING:
    from prisma.models import LiteLLM_ProjectTable


class ProjectRowsRepository:
    async def record_by_project_id(self, project_id: str, *, use_writer: bool = False) -> "LiteLLM_ProjectTable | None":
        from prisma.models import LiteLLM_ProjectTable

        row: Final = await rust_database.required_repository(RustProjectRepository).record_by_project_id(
            project_id, use_writer=use_writer
        )
        return rust_database.decode(LiteLLM_ProjectTable, row)

    async def records_with_budget_and_object_permission(
        self, *, use_writer: bool = False
    ) -> list["LiteLLM_ProjectTable"]:
        from prisma.models import LiteLLM_ProjectTable

        rows: Final = await rust_database.required_repository(
            RustProjectRepository
        ).records_with_budget_and_object_permission(use_writer=use_writer)
        return [LiteLLM_ProjectTable.model_validate_json(row) for row in rows]

    async def record_by_project_id_with_budget_and_object_permission(
        self, project_id: str, *, use_writer: bool = False
    ) -> "LiteLLM_ProjectTable | None":
        from prisma.models import LiteLLM_ProjectTable

        row: Final = await rust_database.required_repository(
            RustProjectRepository
        ).record_by_project_id_with_budget_and_object_permission(project_id, use_writer=use_writer)
        return rust_database.decode(LiteLLM_ProjectTable, row)

    async def records_by_team_id(self, team_id: str, *, use_writer: bool = False) -> list["LiteLLM_ProjectTable"]:
        from prisma.models import LiteLLM_ProjectTable

        rows: Final = await rust_database.required_repository(RustProjectRepository).records_by_team_id(
            team_id, use_writer=use_writer
        )
        return [LiteLLM_ProjectTable.model_validate_json(row) for row in rows]
