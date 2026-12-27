from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Final

from litellm.repositories import directory_values, rust_database
from litellm.repositories.row_values import encode_fields, encode_records
from litellm.rust_bridge._rust import RustDeletedTeamRepository

if TYPE_CHECKING:
    from prisma.models import LiteLLM_DeletedTeamTable


class DeletedTeamRowsRepository:
    def __init__(self, client: object) -> None:
        self._repository: Final = rust_database.connected_repository(RustDeletedTeamRepository, client)

    async def first_record_by_team_id_by_deleted_at_desc(
        self, team_id: str, *, use_writer: bool = False
    ) -> "LiteLLM_DeletedTeamTable | None":
        from prisma.models import LiteLLM_DeletedTeamTable

        row: Final = await self._repository.first_record_by_team_id_by_deleted_at_desc(
            team_id, use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.decode(LiteLLM_DeletedTeamTable, row)

    async def archive_team(self, values: Mapping[str, object]) -> "LiteLLM_DeletedTeamTable":
        from prisma.models import LiteLLM_DeletedTeamTable

        stored: Final = await self._repository.archive_team(
            encode_fields(
                values,
                (
                    "id",
                    "team_id",
                    "team_alias",
                    "organization_id",
                    "object_permission_id",
                    "admins",
                    "members",
                    "members_with_roles",
                    "metadata",
                    "max_budget",
                    "soft_budget",
                    "spend",
                    "models",
                    "max_parallel_requests",
                    "tpm_limit",
                    "rpm_limit",
                    "tpd_limit",
                    "budget_duration",
                    "budget_reset_at",
                    "blocked",
                    "model_spend",
                    "model_max_budget",
                    "router_settings",
                    "team_member_permissions",
                    "access_group_ids",
                    "policies",
                    "model_id",
                    "allow_team_guardrail_config",
                    "created_at",
                    "updated_at",
                    "deleted_at",
                    "deleted_by",
                    "deleted_by_api_key",
                    "litellm_changed_by",
                ),
                ("members_with_roles", "metadata", "model_spend", "model_max_budget", "router_settings"),
            )
        )
        return LiteLLM_DeletedTeamTable.model_validate_json(stored)

    async def count_listed_archives(self, criteria: Mapping[str, object], *, use_writer: bool = False) -> int:
        return await self._repository.count_listed_archives(
            directory_values.filter_json(criteria, "deleted_team"),
            use_writer=rust_database.read_from_writer(use_writer),
        )

    async def listed_archives(
        self,
        criteria: Mapping[str, object],
        ordering: directory_values.Order,
        take: int,
        skip: int,
        *,
        use_writer: bool = False,
    ) -> "Sequence[LiteLLM_DeletedTeamTable]":
        from prisma.models import LiteLLM_DeletedTeamTable

        stored: Final = await self._repository.listed_archives(
            directory_values.filter_json(criteria, "deleted_team"),
            directory_values.order_values(ordering),
            take,
            skip,
            use_writer=rust_database.read_from_writer(use_writer),
        )
        return [LiteLLM_DeletedTeamTable.model_validate_json(row) for row in stored]

    async def archive_teams(self, rows: Sequence[Mapping[str, object]]) -> int:
        return await self._repository.archive_teams(
            encode_records(
                rows,
                (
                    "team_id",
                    "team_alias",
                    "organization_id",
                    "object_permission_id",
                    "admins",
                    "members",
                    "members_with_roles",
                    "metadata",
                    "max_budget",
                    "soft_budget",
                    "spend",
                    "models",
                    "max_parallel_requests",
                    "tpm_limit",
                    "rpm_limit",
                    "tpd_limit",
                    "budget_duration",
                    "budget_reset_at",
                    "blocked",
                    "model_spend",
                    "model_max_budget",
                    "router_settings",
                    "team_member_permissions",
                    "access_group_ids",
                    "policies",
                    "model_id",
                    "allow_team_guardrail_config",
                    "created_at",
                    "updated_at",
                    "deleted_at",
                    "deleted_by",
                    "deleted_by_api_key",
                    "litellm_changed_by",
                ),
                ("members_with_roles", "metadata", "model_spend", "model_max_budget", "router_settings"),
            )
        )
