"""
Project repository for database operations on LiteLLM_ProjectTable.
"""

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Final, Protocol

from pydantic import BaseModel, ConfigDict, TypeAdapter

from litellm import repositories
from litellm.models.project import LiteLLM_ProjectTable
from litellm.repositories import rust_database
from litellm.repositories.base_repository import BaseRepository
from litellm.repositories.prisma_protocols import TableActions
from litellm.repositories.table_repositories import PrismaTableRepository
from litellm.rust_bridge._rust import RustProjectRepository

if TYPE_CHECKING:
    from prisma import models as prisma_models


class _ModelSpendRow(BaseModel):
    model_config = ConfigDict(frozen=True)

    model: str
    spend: float


_MODEL_SPEND_ROWS: Final = TypeAdapter(tuple[_ModelSpendRow, ...])


class _RawQueries(Protocol):
    async def query_raw(self, query: str, *args: object) -> Sequence[Mapping[str, object]]: ...


async def project_model_spend(database: _RawQueries, project_id: str) -> Mapping[str, float]:
    """Spend per model across every key the project owns or owned, from the daily spend rollup."""
    rows: Final = _MODEL_SPEND_ROWS.validate_python(
        await repositories.rows.ProjectRowsRepository(database).project_model_spend(project_id)
    )
    return {row.model: row.spend for row in rows}


class _ProjectTable(PrismaTableRepository["prisma_models.LiteLLM_ProjectTable"]):
    table_name = "litellm_projecttable"


class ProjectRepository(BaseRepository[LiteLLM_ProjectTable]):
    """Repository for project database operations."""

    @property
    def table(self) -> TableActions["prisma_models.LiteLLM_ProjectTable"]:
        return _ProjectTable(self._prisma_client).table

    @property
    def model_class(self) -> type[LiteLLM_ProjectTable]:
        return LiteLLM_ProjectTable

    async def find_with_budget(self, project_id: str) -> LiteLLM_ProjectTable | None:
        """The project with its budget row."""
        return rust_database.decode(
            LiteLLM_ProjectTable,
            await rust_database.required_repository(RustProjectRepository).find_with_budget(project_id),
        )

    async def find_by_id(self, project_id: str, id_field: str = "project_id") -> LiteLLM_ProjectTable | None:
        if id_field != "project_id":
            raise ValueError(f"Unknown unique field {id_field!r}")
        return self._to_model(
            await repositories.rows.ProjectRowsRepository(self.prisma_client).record_by_project_id(project_id)
        )

    async def find_by_alias(self, project_alias: str) -> LiteLLM_ProjectTable | None:
        """Find a project by alias."""
        return self._to_model(
            await repositories.rows.ProjectRowsRepository(self.prisma_client).first_record_by_project_alias(
                project_alias
            )
        )

    async def find_by_team_id(self, team_id: str) -> list[LiteLLM_ProjectTable]:
        """Find all projects belonging to a team."""
        return self._to_model_list(
            await repositories.rows.ProjectRowsRepository(self.prisma_client).records_by_team_id(team_id)
        )

    async def update_project(
        self,
        project_id: str,
        updated_by: str,
        project_alias: str | None = None,
        description: str | None = None,
        team_id: str | None = None,
        budget_id: str | None = None,
        metadata: Mapping[str, object] | None = None,
        models: list[str] | None = None,
        model_rpm_limit: dict[str, int] | None = None,
        model_tpm_limit: dict[str, int] | None = None,
        blocked: bool | None = None,
        object_permission_id: str | None = None,
    ) -> LiteLLM_ProjectTable | None:
        """Update a project."""
        data: Final[dict[str, object]] = {"updated_by": updated_by}
        if project_alias is not None:
            data["project_alias"] = project_alias
        if description is not None:
            data["description"] = description
        if team_id is not None:
            data["team_id"] = team_id
        if budget_id is not None:
            data["budget_id"] = budget_id
        if metadata is not None:
            data["metadata"] = metadata
        if models is not None:
            data["models"] = models
        if model_rpm_limit is not None:
            data["model_rpm_limit"] = model_rpm_limit
        if model_tpm_limit is not None:
            data["model_tpm_limit"] = model_tpm_limit
        if blocked is not None:
            data["blocked"] = blocked
        if object_permission_id is not None:
            data["object_permission_id"] = object_permission_id

        return self._to_model(
            await repositories.rows.ProjectRowsRepository(self.prisma_client).update_project(project_id, data)
        )

    async def delete_project(self, project_id: str) -> LiteLLM_ProjectTable | None:
        """Delete a project."""
        return self._to_model(
            await repositories.rows.ProjectRowsRepository(self.prisma_client).delete_by_project_id(project_id)
        )

    async def update_spend(self, project_id: str, spend: float) -> LiteLLM_ProjectTable | None:
        """Update project spend."""
        return self._to_model(
            await repositories.rows.ProjectRowsRepository(self.prisma_client).update_project(
                project_id, {"spend": spend}
            )
        )
