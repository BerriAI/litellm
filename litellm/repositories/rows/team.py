from collections.abc import Sequence
from typing import TYPE_CHECKING, Final

from litellm.repositories import rust_database
from litellm.rust_bridge._rust import RustTeamRepository

if TYPE_CHECKING:
    from prisma.models import LiteLLM_TeamTable


class TeamRowsRepository:
    async def record_by_team_id(self, team_id: str, *, use_writer: bool = False) -> "LiteLLM_TeamTable | None":
        from prisma.models import LiteLLM_TeamTable

        row: Final = await rust_database.required_repository(RustTeamRepository).record_by_team_id(
            team_id, use_writer=use_writer
        )
        return rust_database.decode(LiteLLM_TeamTable, row)

    async def count_records(self, *, use_writer: bool = False) -> int:
        return await rust_database.required_repository(RustTeamRepository).count_records(use_writer=use_writer)

    async def records_by_team_id_in(
        self, team_id_in: Sequence[str], *, use_writer: bool = False
    ) -> list["LiteLLM_TeamTable"]:
        from prisma.models import LiteLLM_TeamTable

        rows: Final = await rust_database.required_repository(RustTeamRepository).records_by_team_id_in(
            list(team_id_in), use_writer=use_writer
        )
        return [LiteLLM_TeamTable.model_validate_json(row) for row in rows]

    async def records(self, *, use_writer: bool = False) -> list["LiteLLM_TeamTable"]:
        from prisma.models import LiteLLM_TeamTable

        rows: Final = await rust_database.required_repository(RustTeamRepository).records(use_writer=use_writer)
        return [LiteLLM_TeamTable.model_validate_json(row) for row in rows]

    async def records_by_organization_id_in_with_model(
        self, organization_id_in: Sequence[str], *, use_writer: bool = False
    ) -> list["LiteLLM_TeamTable"]:
        from prisma.models import LiteLLM_TeamTable

        rows: Final = await rust_database.required_repository(
            RustTeamRepository
        ).records_by_organization_id_in_with_model(list(organization_id_in), use_writer=use_writer)
        return [LiteLLM_TeamTable.model_validate_json(row) for row in rows]

    async def records_with_model(self, *, use_writer: bool = False) -> list["LiteLLM_TeamTable"]:
        from prisma.models import LiteLLM_TeamTable

        rows: Final = await rust_database.required_repository(RustTeamRepository).records_with_model(
            use_writer=use_writer
        )
        return [LiteLLM_TeamTable.model_validate_json(row) for row in rows]

    async def records_by_team_alias_asc_take_skip(
        self, take: int, skip: int, *, use_writer: bool = False
    ) -> list["LiteLLM_TeamTable"]:
        from prisma.models import LiteLLM_TeamTable

        rows: Final = await rust_database.required_repository(RustTeamRepository).records_by_team_alias_asc_take_skip(
            take, skip, use_writer=use_writer
        )
        return [LiteLLM_TeamTable.model_validate_json(row) for row in rows]

    async def record_by_team_id_with_model_and_object_permission_and_organization(
        self, team_id: str, *, use_writer: bool = False
    ) -> "LiteLLM_TeamTable | None":
        from prisma.models import LiteLLM_TeamTable

        row: Final = await rust_database.required_repository(
            RustTeamRepository
        ).record_by_team_id_with_model_and_object_permission_and_organization(team_id, use_writer=use_writer)
        return rust_database.decode(LiteLLM_TeamTable, row)

    async def first_record_by_team_id(self, team_id: str, *, use_writer: bool = False) -> "LiteLLM_TeamTable | None":
        from prisma.models import LiteLLM_TeamTable

        row: Final = await rust_database.required_repository(RustTeamRepository).first_record_by_team_id(
            team_id, use_writer=use_writer
        )
        return rust_database.decode(LiteLLM_TeamTable, row)

    async def records_by_team_id_in_with_model(
        self, team_id_in: Sequence[str], *, use_writer: bool = False
    ) -> list["LiteLLM_TeamTable"]:
        from prisma.models import LiteLLM_TeamTable

        rows: Final = await rust_database.required_repository(RustTeamRepository).records_by_team_id_in_with_model(
            list(team_id_in), use_writer=use_writer
        )
        return [LiteLLM_TeamTable.model_validate_json(row) for row in rows]

    async def records_by_created_at_desc_take(
        self, take: int, *, use_writer: bool = False
    ) -> list["LiteLLM_TeamTable"]:
        from prisma.models import LiteLLM_TeamTable

        rows: Final = await rust_database.required_repository(RustTeamRepository).records_by_created_at_desc_take(
            take, use_writer=use_writer
        )
        return [LiteLLM_TeamTable.model_validate_json(row) for row in rows]

    async def record_by_team_id_with_model(
        self, team_id: str, *, use_writer: bool = False
    ) -> "LiteLLM_TeamTable | None":
        from prisma.models import LiteLLM_TeamTable

        row: Final = await rust_database.required_repository(RustTeamRepository).record_by_team_id_with_model(
            team_id, use_writer=use_writer
        )
        return rust_database.decode(LiteLLM_TeamTable, row)

    async def records_take(self, take: int, *, use_writer: bool = False) -> list["LiteLLM_TeamTable"]:
        from prisma.models import LiteLLM_TeamTable

        rows: Final = await rust_database.required_repository(RustTeamRepository).records_take(
            take, use_writer=use_writer
        )
        return [LiteLLM_TeamTable.model_validate_json(row) for row in rows]

    async def records_by_team_alias(self, team_alias: str, *, use_writer: bool = False) -> list["LiteLLM_TeamTable"]:
        from prisma.models import LiteLLM_TeamTable

        rows: Final = await rust_database.required_repository(RustTeamRepository).records_by_team_alias(
            team_alias, use_writer=use_writer
        )
        return [LiteLLM_TeamTable.model_validate_json(row) for row in rows]
