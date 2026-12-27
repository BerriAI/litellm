from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Final

from litellm.repositories import rust_database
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
