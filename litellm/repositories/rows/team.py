from collections.abc import Mapping, Sequence
from datetime import datetime
from typing import TYPE_CHECKING, Final

from litellm.repositories import directory_values, rust_database
from litellm.repositories.row_values import encode_fields, encode_records
from litellm.rust_bridge._rust import RustTeamRepository

if TYPE_CHECKING:
    from prisma.models import LiteLLM_TeamTable


class TeamRowsRepository:
    def __init__(self, client: object) -> None:
        self._repository: Final = rust_database.connected_repository(RustTeamRepository, client)

    async def record_by_team_id(self, team_id: str, *, use_writer: bool = False) -> "LiteLLM_TeamTable | None":
        from prisma.models import LiteLLM_TeamTable

        row: Final = await self._repository.record_by_team_id(
            team_id, use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.decode(LiteLLM_TeamTable, row)

    async def count_records(self, *, use_writer: bool = False) -> int:
        return await self._repository.count_records(use_writer=rust_database.read_from_writer(use_writer))

    async def records_by_team_id_in(
        self, team_id_in: Sequence[str], *, prefer_writer: bool = False, use_writer: bool = False
    ) -> Sequence["LiteLLM_TeamTable"]:
        from prisma.models import LiteLLM_TeamTable

        rows: Final = await self._repository.records_by_team_id_in(
            list(team_id_in), prefer_writer=prefer_writer, use_writer=rust_database.read_from_writer(use_writer)
        )
        return [LiteLLM_TeamTable.model_validate_json(row) for row in rows]

    async def records(self, *, use_writer: bool = False) -> Sequence["LiteLLM_TeamTable"]:
        from prisma.models import LiteLLM_TeamTable

        rows: Final = await self._repository.records(use_writer=rust_database.read_from_writer(use_writer))
        return [LiteLLM_TeamTable.model_validate_json(row) for row in rows]

    async def records_by_organization_id_in_with_model(
        self, organization_id_in: Sequence[str], *, use_writer: bool = False
    ) -> Sequence["LiteLLM_TeamTable"]:
        from prisma.models import LiteLLM_TeamTable

        rows: Final = await self._repository.records_by_organization_id_in_with_model(
            list(organization_id_in), use_writer=rust_database.read_from_writer(use_writer)
        )
        return [LiteLLM_TeamTable.model_validate_json(row) for row in rows]

    async def records_with_model(self, *, use_writer: bool = False) -> Sequence["LiteLLM_TeamTable"]:
        from prisma.models import LiteLLM_TeamTable

        rows: Final = await self._repository.records_with_model(use_writer=rust_database.read_from_writer(use_writer))
        return [LiteLLM_TeamTable.model_validate_json(row) for row in rows]

    async def records_by_team_alias_asc_take_skip(
        self, take: int, skip: int, *, use_writer: bool = False
    ) -> Sequence["LiteLLM_TeamTable"]:
        from prisma.models import LiteLLM_TeamTable

        rows: Final = await self._repository.records_by_team_alias_asc_take_skip(
            take, skip, use_writer=rust_database.read_from_writer(use_writer)
        )
        return [LiteLLM_TeamTable.model_validate_json(row) for row in rows]

    async def record_by_team_id_with_model_and_object_permission_and_organization(
        self, team_id: str, *, use_writer: bool = False
    ) -> "LiteLLM_TeamTable | None":
        from prisma.models import LiteLLM_TeamTable

        row: Final = await self._repository.record_by_team_id_with_model_and_object_permission_and_organization(
            team_id, use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.decode(LiteLLM_TeamTable, row)

    async def first_record_by_team_id(self, team_id: str, *, use_writer: bool = False) -> "LiteLLM_TeamTable | None":
        from prisma.models import LiteLLM_TeamTable

        row: Final = await self._repository.first_record_by_team_id(
            team_id, use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.decode(LiteLLM_TeamTable, row)

    async def records_by_team_id_in_with_model(
        self, team_id_in: Sequence[str], *, use_writer: bool = False
    ) -> Sequence["LiteLLM_TeamTable"]:
        from prisma.models import LiteLLM_TeamTable

        rows: Final = await self._repository.records_by_team_id_in_with_model(
            list(team_id_in), use_writer=rust_database.read_from_writer(use_writer)
        )
        return [LiteLLM_TeamTable.model_validate_json(row) for row in rows]

    async def records_by_created_at_desc_take(
        self, take: int, *, use_writer: bool = False
    ) -> Sequence["LiteLLM_TeamTable"]:
        from prisma.models import LiteLLM_TeamTable

        rows: Final = await self._repository.records_by_created_at_desc_take(
            take, use_writer=rust_database.read_from_writer(use_writer)
        )
        return [LiteLLM_TeamTable.model_validate_json(row) for row in rows]

    async def record_by_team_id_with_model(
        self, team_id: str, *, use_writer: bool = False
    ) -> "LiteLLM_TeamTable | None":
        from prisma.models import LiteLLM_TeamTable

        row: Final = await self._repository.record_by_team_id_with_model(
            team_id, use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.decode(LiteLLM_TeamTable, row)

    async def records_take(self, take: int, *, use_writer: bool = False) -> Sequence["LiteLLM_TeamTable"]:
        from prisma.models import LiteLLM_TeamTable

        rows: Final = await self._repository.records_take(take, use_writer=rust_database.read_from_writer(use_writer))
        return [LiteLLM_TeamTable.model_validate_json(row) for row in rows]

    async def records_by_team_alias(
        self, team_alias: str, *, use_writer: bool = False
    ) -> Sequence["LiteLLM_TeamTable"]:
        from prisma.models import LiteLLM_TeamTable

        rows: Final = await self._repository.records_by_team_alias(
            team_alias, use_writer=rust_database.read_from_writer(use_writer)
        )
        return [LiteLLM_TeamTable.model_validate_json(row) for row in rows]

    async def records_by_organization_id_in(
        self, organization_id_in: Sequence[str], *, use_writer: bool = False
    ) -> Sequence["LiteLLM_TeamTable"]:
        from prisma.models import LiteLLM_TeamTable

        rows: Final = await self._repository.records_by_organization_id_in(
            list(organization_id_in), use_writer=rust_database.read_from_writer(use_writer)
        )
        return [LiteLLM_TeamTable.model_validate_json(row) for row in rows]

    async def update_models_by_team_id(self, team_id: str, models: Sequence[str]) -> "LiteLLM_TeamTable | None":
        from prisma.models import LiteLLM_TeamTable

        stored: Final = await self._repository.update_models_by_team_id(team_id, list(models))
        return rust_database.decode(LiteLLM_TeamTable, stored)

    async def delete_by_team_id(self, team_id: str) -> "LiteLLM_TeamTable | None":
        from prisma.models import LiteLLM_TeamTable

        stored: Final = await self._repository.delete_by_team_id(team_id)
        return rust_database.decode(LiteLLM_TeamTable, stored)

    async def update_members_by_team_id(self, team_id: str, members: Sequence[str]) -> "LiteLLM_TeamTable | None":
        from prisma.models import LiteLLM_TeamTable

        stored: Final = await self._repository.update_members_by_team_id(team_id, list(members))
        return rust_database.decode(LiteLLM_TeamTable, stored)

    async def update_metadata_by_team_id(self, team_id: str, metadata: str) -> "LiteLLM_TeamTable | None":
        from prisma.models import LiteLLM_TeamTable

        stored: Final = await self._repository.update_metadata_by_team_id(team_id, metadata)
        return rust_database.decode(LiteLLM_TeamTable, stored)

    async def update_updated_at_by_team_id(self, team_id: str, updated_at: datetime) -> "LiteLLM_TeamTable | None":
        from prisma.models import LiteLLM_TeamTable

        stored: Final = await self._repository.update_updated_at_by_team_id(team_id, rust_database.utc(updated_at))
        return rust_database.decode(LiteLLM_TeamTable, stored)

    async def update_models_by_team_id_with_model_object_permission(
        self, team_id: str, models: Sequence[str]
    ) -> "LiteLLM_TeamTable | None":
        from prisma.models import LiteLLM_TeamTable

        stored: Final = await self._repository.update_models_by_team_id_with_model_object_permission(
            team_id, list(models)
        )
        return rust_database.decode(LiteLLM_TeamTable, stored)

    async def update_team_member_permissions_by_team_id(
        self, team_id: str, team_member_permissions: Sequence[str]
    ) -> "LiteLLM_TeamTable | None":
        from prisma.models import LiteLLM_TeamTable

        stored: Final = await self._repository.update_team_member_permissions_by_team_id(
            team_id, list(team_member_permissions)
        )
        return rust_database.decode(LiteLLM_TeamTable, stored)

    async def update_rows_object_permission_id_by_team_id(self, team_id: str, object_permission_id: str | None) -> int:
        return await self._repository.update_rows_object_permission_id_by_team_id(team_id, object_permission_id)

    async def app_resource_page(
        self, skip: int, take: int, *, use_writer: bool = False
    ) -> "Sequence[LiteLLM_TeamTable]":
        from prisma.models import LiteLLM_TeamTable

        stored: Final = await self._repository.app_resource_page(
            skip, take, use_writer=rust_database.read_from_writer(use_writer)
        )
        return [LiteLLM_TeamTable.model_validate_json(row) for row in stored]

    async def teams_with_member(
        self, member_filter: str, *, use_writer: bool = False
    ) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.teams_with_member(
            member_filter, use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.raw_rows(stored)

    async def append_models(self, models: Sequence[str], team_id: str) -> int:
        return await self._repository.append_models(list(models), team_id)

    async def scim_teams(
        self, team_alias: str | None, take: int, skip: int, *, use_writer: bool = False
    ) -> "Sequence[LiteLLM_TeamTable]":
        from prisma.models import LiteLLM_TeamTable

        stored: Final = await self._repository.scim_teams(
            team_alias, take, skip, use_writer=rust_database.read_from_writer(use_writer)
        )
        return [LiteLLM_TeamTable.model_validate_json(row) for row in stored]

    async def count_scim_teams(self, team_alias: str | None, *, use_writer: bool = False) -> int:
        return await self._repository.count_scim_teams(
            team_alias, use_writer=rust_database.read_from_writer(use_writer)
        )

    async def teams_listing_model(self, model_name: str) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.teams_listing_model(model_name)
        return rust_database.raw_rows(stored)

    async def lock_team_allowlist(self, team_id: str) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.lock_team_allowlist(team_id)
        return rust_database.raw_rows(stored)

    async def lock_team_allowlists(self, model_name: str) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.lock_team_allowlists(model_name)
        return rust_database.raw_rows(stored)

    async def lock_for_agent_grant(self, team_id: str) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.lock_for_agent_grant(team_id)
        return rust_database.raw_rows(stored, timestamp_columns=("created_at",))

    async def link_agent_grant(self, permission_id: str, team_id: str) -> int:
        return await self._repository.link_agent_grant(permission_id, team_id)

    async def increment_spend(self, team_id: str, cost: float) -> int:
        return await self._repository.increment_spend(team_id, cost)

    async def lock_organization_teams(self, organization_id: str) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.lock_organization_teams(organization_id)
        return rust_database.raw_rows(stored)

    async def delete_for_organization(self, organization_id: str) -> int:
        return await self._repository.delete_for_organization(organization_id)

    async def window_limits_page(
        self, cursor: str, take: int, *, use_writer: bool = False
    ) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.window_limits_page(
            cursor, take, use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.raw_rows(stored)

    async def current_window_limits(self, row_id: str) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.current_window_limits(row_id)
        return rust_database.raw_rows(stored)

    async def compare_window_limits(self, row_id: str, expected_json: str, updated_json: str) -> int:
        return await self._repository.compare_window_limits(row_id, expected_json, updated_json)

    async def reset_spend_page(self, rows: str, guarded: bool) -> int:
        return await self._repository.reset_spend_page(rows, guarded)

    async def global_reset_teams(
        self, after: str, take: int, *, use_writer: bool = False
    ) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.global_reset_teams(
            after, take, use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.raw_rows(stored)

    async def lock_teams_for_global_reset(self) -> None:
        await self._repository.lock_teams_for_global_reset()

    async def reset_all_team_spend(self) -> int:
        return await self._repository.reset_all_team_spend()

    async def record_by_linked_model(self, model_id: int, *, use_writer: bool = False) -> "LiteLLM_TeamTable | None":
        from prisma.models import LiteLLM_TeamTable

        stored: Final = await self._repository.record_by_linked_model(
            model_id, use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.decode(LiteLLM_TeamTable, stored)

    async def append_member(self, team_id: str, user_id: str) -> "LiteLLM_TeamTable | None":
        from prisma.models import LiteLLM_TeamTable

        stored: Final = await self._repository.append_member(team_id, user_id)
        return rust_database.decode(LiteLLM_TeamTable, stored)

    async def lock_teams_for_delete(self, teams: Sequence[str]) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.lock_teams_for_delete(list(teams))
        return rust_database.raw_rows(stored)

    async def remove_selected_teams(self, teams: Sequence[str]) -> int:
        return await self._repository.remove_selected_teams(list(teams))

    async def due_for_reset(
        self, reset_at: datetime, take: int | None, *, use_writer: bool = False
    ) -> "Sequence[LiteLLM_TeamTable]":
        from prisma.models import LiteLLM_TeamTable

        stored: Final = await self._repository.due_for_reset(
            rust_database.utc(reset_at), take, use_writer=rust_database.read_from_writer(use_writer)
        )
        return [LiteLLM_TeamTable.model_validate_json(row) for row in stored]

    async def insert_team_if_new(self, values: Mapping[str, object]) -> "LiteLLM_TeamTable | None":
        from prisma.models import LiteLLM_TeamTable

        stored: Final = await self._repository.insert_team_if_new(
            encode_fields(
                values,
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
                    "created_at",
                    "updated_at",
                    "model_spend",
                    "model_max_budget",
                    "router_settings",
                    "team_member_permissions",
                    "access_group_ids",
                    "policies",
                    "default_team_member_models",
                    "budget_limits",
                    "model_id",
                    "allow_team_guardrail_config",
                ),
                (
                    "members_with_roles",
                    "metadata",
                    "model_spend",
                    "model_max_budget",
                    "router_settings",
                    "budget_limits",
                ),
            )
        )
        return rust_database.decode(LiteLLM_TeamTable, stored)

    async def upsert_team(
        self, insert_values: Mapping[str, object], changes: Mapping[str, object]
    ) -> "LiteLLM_TeamTable":
        from prisma.models import LiteLLM_TeamTable

        stored: Final = await self._repository.upsert_team(
            encode_fields(
                insert_values,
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
                    "created_at",
                    "updated_at",
                    "model_spend",
                    "model_max_budget",
                    "router_settings",
                    "team_member_permissions",
                    "access_group_ids",
                    "policies",
                    "default_team_member_models",
                    "budget_limits",
                    "model_id",
                    "allow_team_guardrail_config",
                ),
                (
                    "members_with_roles",
                    "metadata",
                    "model_spend",
                    "model_max_budget",
                    "router_settings",
                    "budget_limits",
                ),
            ),
            encode_fields(
                changes,
                (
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
                    "created_at",
                    "updated_at",
                    "model_spend",
                    "model_max_budget",
                    "router_settings",
                    "team_member_permissions",
                    "access_group_ids",
                    "policies",
                    "default_team_member_models",
                    "budget_limits",
                    "model_id",
                    "allow_team_guardrail_config",
                ),
                (
                    "members_with_roles",
                    "metadata",
                    "model_spend",
                    "model_max_budget",
                    "router_settings",
                    "budget_limits",
                ),
            ),
        )
        return LiteLLM_TeamTable.model_validate_json(stored)

    async def check_group_membership(
        self, group_id: str, stored_ids: Sequence[str], requested: Sequence[str]
    ) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.check_group_membership(group_id, list(stored_ids), list(requested))
        return rust_database.raw_rows(stored)

    async def assigned_teams(self, team_ids: Sequence[str]) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.assigned_teams(list(team_ids))
        return rust_database.raw_rows(stored)

    async def lock_assigned_teams(self, team_ids: Sequence[str]) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.lock_assigned_teams(list(team_ids))
        return rust_database.raw_rows(stored)

    async def teams_for_groups(
        self, group_ids: Sequence[str], team_ids: Sequence[str], *, use_writer: bool = False
    ) -> "Sequence[LiteLLM_TeamTable]":
        from prisma.models import LiteLLM_TeamTable

        stored: Final = await self._repository.teams_for_groups(
            list(group_ids), list(team_ids), use_writer=rust_database.read_from_writer(use_writer)
        )
        return [LiteLLM_TeamTable.model_validate_json(row) for row in stored]

    async def replace_team_groups(self, team_id: str, changes: Mapping[str, object]) -> "LiteLLM_TeamTable | None":
        from prisma.models import LiteLLM_TeamTable

        stored: Final = await self._repository.replace_team_groups(
            team_id, encode_fields(changes, ("access_group_ids",))
        )
        return rust_database.decode(LiteLLM_TeamTable, stored)

    async def model_alias_warnings(
        self, aliases: Sequence[str], take: int, *, use_writer: bool = False
    ) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.model_alias_warnings(
            list(aliases), take, use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.raw_rows(stored)

    async def callback_metadata(self, *, use_writer: bool = False) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.callback_metadata(use_writer=rust_database.read_from_writer(use_writer))
        return rust_database.raw_rows(stored)

    async def count_roster(
        self, team_id: str, filters: Sequence[Mapping[str, object]], *, use_writer: bool = False
    ) -> int:
        return await self._repository.count_roster(
            team_id, encode_records(filters, ("key", "value")), use_writer=rust_database.read_from_writer(use_writer)
        )

    async def roster_page(
        self,
        team_id: str,
        filters: Sequence[Mapping[str, object]],
        ordering: Sequence[str],
        take: int,
        skip: int,
        *,
        use_writer: bool = False,
    ) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.roster_page(
            team_id,
            encode_records(filters, ("key", "value")),
            list(ordering),
            (take, skip),
            use_writer=rust_database.read_from_writer(use_writer),
        )
        return rust_database.raw_rows(stored)

    async def admin_teams_and_keys(self, *, use_writer: bool = False) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.admin_teams_and_keys(
            use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.raw_rows(stored)

    async def team_aliases(self, *, use_writer: bool = False) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.team_aliases(use_writer=rust_database.read_from_writer(use_writer))
        return rust_database.raw_rows(stored)

    async def count_listed_teams(self, criteria: Mapping[str, object], *, use_writer: bool = False) -> int:
        return await self._repository.count_listed_teams(
            directory_values.filter_json(criteria, "team"), use_writer=rust_database.read_from_writer(use_writer)
        )

    async def listed_teams(
        self,
        criteria: Mapping[str, object],
        ordering: directory_values.Order,
        take: int,
        skip: int,
        *,
        use_writer: bool = False,
    ) -> "Sequence[LiteLLM_TeamTable]":
        from prisma.models import LiteLLM_TeamTable

        stored: Final = await self._repository.listed_teams(
            directory_values.filter_json(criteria, "team"),
            directory_values.order_values(ordering),
            take,
            skip,
            use_writer=rust_database.read_from_writer(use_writer),
        )
        return [LiteLLM_TeamTable.model_validate_json(row) for row in stored]

    async def team_suggestions(
        self,
        criteria: Mapping[str, object],
        ordering: directory_values.Order,
        take: int,
        skip: int,
        *,
        use_writer: bool = False,
    ) -> "Sequence[LiteLLM_TeamTable]":
        from prisma.models import LiteLLM_TeamTable

        stored: Final = await self._repository.team_suggestions(
            directory_values.filter_json(criteria, "team"),
            directory_values.order_values(ordering),
            take,
            skip,
            use_writer=rust_database.read_from_writer(use_writer),
        )
        return [LiteLLM_TeamTable.model_validate_json(row) for row in stored]

    async def sorted_team_ids(
        self, criteria: str, sort_key: str, take: int, skip: int, *, use_writer: bool = False
    ) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.sorted_team_ids(
            criteria,
            sort_key,
            take,
            skip,
            use_writer=rust_database.read_from_writer(use_writer),
        )
        return rust_database.raw_rows(stored)

    async def patch_scim_team(self, team_id: str, changes: Mapping[str, object]) -> "LiteLLM_TeamTable | None":
        from prisma.models import LiteLLM_TeamTable

        stored: Final = await self._repository.patch_scim_team(
            team_id, encode_fields(changes, ("team_alias", "metadata"), ("metadata",))
        )
        return rust_database.decode(LiteLLM_TeamTable, stored)

    async def permission_page(
        self, cursor: str | None, take: int, *, use_writer: bool = False
    ) -> "Sequence[LiteLLM_TeamTable]":
        from prisma.models import LiteLLM_TeamTable

        stored: Final = await self._repository.permission_page(
            cursor, take, use_writer=rust_database.read_from_writer(use_writer)
        )
        return [LiteLLM_TeamTable.model_validate_json(row) for row in stored]

    async def set_member_permissions(self, rows: Sequence[Mapping[str, object]]) -> int:
        return await self._repository.set_member_permissions(encode_records(rows, ("team_id", "permissions")))

    async def set_blocked(self, team_id: str, changes: Mapping[str, object]) -> "LiteLLM_TeamTable | None":
        from prisma.models import LiteLLM_TeamTable

        stored: Final = await self._repository.set_blocked(team_id, encode_fields(changes, ("blocked",)))
        return rust_database.decode(LiteLLM_TeamTable, stored)

    async def delete_rows_by_team_id_in(self, team_ids: Sequence[str]) -> int:
        return await self._repository.delete_rows_by_team_id_in(list(team_ids))

    async def replace_roster(self, team_id: str, members: str) -> "LiteLLM_TeamTable | None":
        from prisma.models import LiteLLM_TeamTable

        stored: Final = await self._repository.replace_roster(team_id, members)
        return rust_database.decode(LiteLLM_TeamTable, stored)

    async def roster_under_advisory_lock(self, team_id: str) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.roster_under_advisory_lock(team_id)
        return rust_database.raw_rows(stored)

    async def organization_allocations(
        self, organization_id: str, *, use_writer: bool = False
    ) -> "Sequence[LiteLLM_TeamTable]":
        from prisma.models import LiteLLM_TeamTable

        stored: Final = await self._repository.organization_allocations(
            organization_id, use_writer=rust_database.read_from_writer(use_writer)
        )
        return [LiteLLM_TeamTable.model_validate_json(row) for row in stored]

    async def lock_org_team_allocation(self, organization_id: str) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.lock_org_team_allocation(organization_id)
        return rust_database.raw_rows(stored)

    async def current_org_allocations(self, organization_id: str) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.current_org_allocations(organization_id)
        return rust_database.raw_rows(stored)

    async def create_team(self, values: Mapping[str, object]) -> "LiteLLM_TeamTable":
        from prisma.models import LiteLLM_TeamTable

        stored: Final = await self._repository.create_team(
            encode_fields(
                values,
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
                    "created_at",
                    "updated_at",
                    "model_spend",
                    "model_max_budget",
                    "router_settings",
                    "team_member_permissions",
                    "access_group_ids",
                    "policies",
                    "default_team_member_models",
                    "budget_limits",
                    "model_id",
                    "allow_team_guardrail_config",
                ),
                (
                    "members_with_roles",
                    "metadata",
                    "model_spend",
                    "model_max_budget",
                    "router_settings",
                    "budget_limits",
                ),
            )
        )
        return LiteLLM_TeamTable.model_validate_json(stored)

    async def lock_team_access_groups(self, team_id: str) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.lock_team_access_groups(team_id)
        return rust_database.raw_rows(stored)

    async def other_team_allocations(
        self, field: str, owner_id: str, *, use_writer: bool = False
    ) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.other_team_allocations(
            field, owner_id, use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.raw_rows(stored)

    async def update_team_settings(
        self,
        team_id: str,
        changes: Mapping[str, object],
        guard_budget: bool,
        expected_budget: float | None,
        expected_organization: str | None,
    ) -> "LiteLLM_TeamTable | None":
        from prisma.models import LiteLLM_TeamTable

        stored: Final = await self._repository.update_team_settings(
            team_id,
            encode_fields(
                changes,
                (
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
                    "created_at",
                    "updated_at",
                    "model_spend",
                    "model_max_budget",
                    "router_settings",
                    "team_member_permissions",
                    "access_group_ids",
                    "policies",
                    "default_team_member_models",
                    "budget_limits",
                    "model_id",
                    "allow_team_guardrail_config",
                ),
                (
                    "members_with_roles",
                    "metadata",
                    "model_spend",
                    "model_max_budget",
                    "router_settings",
                    "budget_limits",
                ),
            ),
            guard_budget,
            expected_budget,
            expected_organization,
        )
        return rust_database.decode(LiteLLM_TeamTable, stored)

    async def lock_team_window_settings(self, row_id: str) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.lock_team_window_settings(row_id)
        return rust_database.raw_rows(stored, timestamp_columns=("budget_reset_at",))

    async def update_team(self, team_id: str, changes: Mapping[str, object]) -> "LiteLLM_TeamTable | None":
        from prisma.models import LiteLLM_TeamTable

        stored: Final = await self._repository.update_team(
            team_id,
            encode_fields(
                changes,
                (
                    "admins",
                    "blocked",
                    "budget_duration",
                    "max_budget",
                    "max_parallel_requests",
                    "members",
                    "members_with_roles",
                    "metadata",
                    "models",
                    "object_permission_id",
                    "organization_id",
                    "rpm_limit",
                    "soft_budget",
                    "spend",
                    "team_alias",
                    "tpm_limit",
                ),
                ("members_with_roles", "metadata"),
            ),
        )
        return rust_database.decode(LiteLLM_TeamTable, stored)

    async def create_team_record(self, values: Mapping[str, object]) -> "LiteLLM_TeamTable":
        from prisma.models import LiteLLM_TeamTable

        stored: Final = await self._repository.create_team_record(
            encode_fields(
                values,
                (
                    "admins",
                    "budget_duration",
                    "max_budget",
                    "max_parallel_requests",
                    "members",
                    "members_with_roles",
                    "metadata",
                    "models",
                    "object_permission_id",
                    "organization_id",
                    "rpm_limit",
                    "soft_budget",
                    "team_alias",
                    "team_id",
                    "tpm_limit",
                ),
                ("members_with_roles", "metadata"),
            )
        )
        return LiteLLM_TeamTable.model_validate_json(stored)

    async def remove_member(self, team_id: str, user_id: str) -> "LiteLLM_TeamTable | None":
        from prisma.models import LiteLLM_TeamTable

        stored: Final = await self._repository.remove_member(team_id, user_id)
        return rust_database.decode(LiteLLM_TeamTable, stored)
