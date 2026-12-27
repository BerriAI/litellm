from collections.abc import Mapping, Sequence
from datetime import datetime
from typing import TYPE_CHECKING, Final, NamedTuple

from pydantic import TypeAdapter

from litellm.repositories import rust_database
from litellm.repositories.directory_values import KeyListFilters
from litellm.repositories.row_values import encode_fields
from litellm.repositories.rust_database import utc
from litellm.rust_bridge._rust import RustKeyLookupRepository

if TYPE_CHECKING:
    from prisma.models import LiteLLM_VerificationToken


class RemovedKey(NamedTuple):
    key: "LiteLLM_VerificationToken"
    claims: tuple[tuple[str, str, str], ...]


_CLAIMS: Final = TypeAdapter(tuple[tuple[str, str, str], ...])


def _removed_keys(stored: Sequence[str]) -> tuple[RemovedKey, ...]:
    from prisma.models import LiteLLM_VerificationToken

    return tuple(
        RemovedKey(LiteLLM_VerificationToken.model_validate(row["key"]), _CLAIMS.validate_python(row["claims"]))
        for row in rust_database.raw_rows(stored)
    )


class KeyLookupRowsRepository:
    def __init__(self, client: object) -> None:
        self._repository: Final = rust_database.connected_repository(RustKeyLookupRepository, client)

    async def record_by_token(self, token: str, *, use_writer: bool = False) -> "LiteLLM_VerificationToken | None":
        from prisma.models import LiteLLM_VerificationToken

        row: Final = await self._repository.record_by_token(
            token, use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.decode(LiteLLM_VerificationToken, row)

    async def records_by_agent_id_in(
        self, agent_id_in: Sequence[str], *, use_writer: bool = False
    ) -> Sequence["LiteLLM_VerificationToken"]:
        from prisma.models import LiteLLM_VerificationToken

        rows: Final = await self._repository.records_by_agent_id_in(
            list(agent_id_in), use_writer=rust_database.read_from_writer(use_writer)
        )
        return [LiteLLM_VerificationToken.model_validate_json(row) for row in rows]

    async def records_by_team_id_and_expires_lt_take(
        self, team_id: str, expires_lt: datetime, take: int, *, use_writer: bool = False
    ) -> Sequence["LiteLLM_VerificationToken"]:
        from prisma.models import LiteLLM_VerificationToken

        rows: Final = await self._repository.records_by_team_id_and_expires_lt_take(
            team_id, utc(expires_lt), take, use_writer=rust_database.read_from_writer(use_writer)
        )
        return [LiteLLM_VerificationToken.model_validate_json(row) for row in rows]

    async def records_by_token_in(
        self, token_in: Sequence[str], *, use_writer: bool = False
    ) -> Sequence["LiteLLM_VerificationToken"]:
        from prisma.models import LiteLLM_VerificationToken

        rows: Final = await self._repository.records_by_token_in(
            list(token_in), use_writer=rust_database.read_from_writer(use_writer)
        )
        return [LiteLLM_VerificationToken.model_validate_json(row) for row in rows]

    async def records_by_organization_id(
        self, organization_id: str, *, use_writer: bool = False
    ) -> Sequence["LiteLLM_VerificationToken"]:
        from prisma.models import LiteLLM_VerificationToken

        rows: Final = await self._repository.records_by_organization_id(
            organization_id, use_writer=rust_database.read_from_writer(use_writer)
        )
        return [LiteLLM_VerificationToken.model_validate_json(row) for row in rows]

    async def record_by_token_with_object_permission(
        self, token: str, *, use_writer: bool = False
    ) -> "LiteLLM_VerificationToken | None":
        from prisma.models import LiteLLM_VerificationToken

        row: Final = await self._repository.record_by_token_with_object_permission(
            token, use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.decode(LiteLLM_VerificationToken, row)

    async def records_by_key_alias_take(
        self, key_alias: str, take: int, *, use_writer: bool = False
    ) -> Sequence["LiteLLM_VerificationToken"]:
        from prisma.models import LiteLLM_VerificationToken

        rows: Final = await self._repository.records_by_key_alias_take(
            key_alias, take, use_writer=rust_database.read_from_writer(use_writer)
        )
        return [LiteLLM_VerificationToken.model_validate_json(row) for row in rows]

    async def record_by_key_id_with_object_permission(
        self, key_id: str, *, use_writer: bool = False
    ) -> "LiteLLM_VerificationToken | None":
        from prisma.models import LiteLLM_VerificationToken

        row: Final = await self._repository.record_by_key_id_with_object_permission(
            key_id, use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.decode(LiteLLM_VerificationToken, row)

    async def records_by_team_id_and_token_in(
        self, team_id: str, token_in: Sequence[str], *, use_writer: bool = False
    ) -> Sequence["LiteLLM_VerificationToken"]:
        from prisma.models import LiteLLM_VerificationToken

        rows: Final = await self._repository.records_by_team_id_and_token_in(
            team_id, list(token_in), use_writer=rust_database.read_from_writer(use_writer)
        )
        return [LiteLLM_VerificationToken.model_validate_json(row) for row in rows]

    async def records_by_key_alias_in(
        self, key_alias_in: Sequence[str], *, use_writer: bool = False
    ) -> Sequence["LiteLLM_VerificationToken"]:
        from prisma.models import LiteLLM_VerificationToken

        rows: Final = await self._repository.records_by_key_alias_in(
            list(key_alias_in), use_writer=rust_database.read_from_writer(use_writer)
        )
        return [LiteLLM_VerificationToken.model_validate_json(row) for row in rows]

    async def record_by_key_id(self, key_id: str, *, use_writer: bool = False) -> "LiteLLM_VerificationToken | None":
        from prisma.models import LiteLLM_VerificationToken

        row: Final = await self._repository.record_by_key_id(
            key_id, use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.decode(LiteLLM_VerificationToken, row)

    async def record_by_token_with_budget(
        self, token: str, *, use_writer: bool = False
    ) -> "LiteLLM_VerificationToken | None":
        from prisma.models import LiteLLM_VerificationToken

        row: Final = await self._repository.record_by_token_with_budget(
            token, use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.decode(LiteLLM_VerificationToken, row)

    async def records_by_key_alias_in_with_budget(
        self, key_alias_in: Sequence[str], *, use_writer: bool = False
    ) -> Sequence["LiteLLM_VerificationToken"]:
        from prisma.models import LiteLLM_VerificationToken

        rows: Final = await self._repository.records_by_key_alias_in_with_budget(
            list(key_alias_in), use_writer=rust_database.read_from_writer(use_writer)
        )
        return [LiteLLM_VerificationToken.model_validate_json(row) for row in rows]

    async def records_by_team_id_in(
        self, team_id_in: Sequence[str], *, use_writer: bool = False
    ) -> Sequence["LiteLLM_VerificationToken"]:
        from prisma.models import LiteLLM_VerificationToken

        rows: Final = await self._repository.records_by_team_id_in(
            list(team_id_in), use_writer=rust_database.read_from_writer(use_writer)
        )
        return [LiteLLM_VerificationToken.model_validate_json(row) for row in rows]

    async def records_by_team_id(
        self, team_id: str, *, use_writer: bool = False
    ) -> Sequence["LiteLLM_VerificationToken"]:
        from prisma.models import LiteLLM_VerificationToken

        rows: Final = await self._repository.records_by_team_id(
            team_id, use_writer=rust_database.read_from_writer(use_writer)
        )
        return [LiteLLM_VerificationToken.model_validate_json(row) for row in rows]

    async def records_by_user_id(
        self, user_id: str, *, use_writer: bool = False
    ) -> Sequence["LiteLLM_VerificationToken"]:
        from prisma.models import LiteLLM_VerificationToken

        rows: Final = await self._repository.records_by_user_id(
            user_id, use_writer=rust_database.read_from_writer(use_writer)
        )
        return [LiteLLM_VerificationToken.model_validate_json(row) for row in rows]

    async def records_by_team_id_in_by_created_at_desc_take(
        self, team_id_in: Sequence[str], take: int, *, use_writer: bool = False
    ) -> Sequence["LiteLLM_VerificationToken"]:
        from prisma.models import LiteLLM_VerificationToken

        rows: Final = await self._repository.records_by_team_id_in_by_created_at_desc_take(
            list(team_id_in), take, use_writer=rust_database.read_from_writer(use_writer)
        )
        return [LiteLLM_VerificationToken.model_validate_json(row) for row in rows]

    async def records_by_created_at_desc_take(
        self, take: int, *, use_writer: bool = False
    ) -> Sequence["LiteLLM_VerificationToken"]:
        from prisma.models import LiteLLM_VerificationToken

        rows: Final = await self._repository.records_by_created_at_desc_take(
            take, use_writer=rust_database.read_from_writer(use_writer)
        )
        return [LiteLLM_VerificationToken.model_validate_json(row) for row in rows]

    async def records_by_user_id_with_budget(
        self, user_id: str, *, use_writer: bool = False
    ) -> Sequence["LiteLLM_VerificationToken"]:
        from prisma.models import LiteLLM_VerificationToken

        rows: Final = await self._repository.records_by_user_id_with_budget(
            user_id, use_writer=rust_database.read_from_writer(use_writer)
        )
        return [LiteLLM_VerificationToken.model_validate_json(row) for row in rows]

    async def records_by_team_id_with_budget_take(
        self, team_id: str, take: int | None, *, use_writer: bool = False
    ) -> Sequence["LiteLLM_VerificationToken"]:
        from prisma.models import LiteLLM_VerificationToken

        rows: Final = await self._repository.records_by_team_id_with_budget_take(
            team_id, take, use_writer=rust_database.read_from_writer(use_writer)
        )
        return [LiteLLM_VerificationToken.model_validate_json(row) for row in rows]

    async def records_by_key_alias(
        self, key_alias: str, *, use_writer: bool = False
    ) -> Sequence["LiteLLM_VerificationToken"]:
        from prisma.models import LiteLLM_VerificationToken

        rows: Final = await self._repository.records_by_key_alias(
            key_alias, use_writer=rust_database.read_from_writer(use_writer)
        )
        return [LiteLLM_VerificationToken.model_validate_json(row) for row in rows]

    async def delete_by_token(self, token: str) -> "LiteLLM_VerificationToken | None":
        from prisma.models import LiteLLM_VerificationToken

        stored: Final = await self._repository.delete_by_token(token)
        return rust_database.decode(LiteLLM_VerificationToken, stored)

    async def record_rotation(
        self,
        token: str,
        rotation_count: int | None,
        last_rotation_at: datetime | None,
        key_rotation_at: datetime | None,
    ) -> "LiteLLM_VerificationToken | None":
        from prisma.models import LiteLLM_VerificationToken

        stored: Final = await self._repository.record_rotation(
            token,
            rotation_count,
            rust_database.utc(last_rotation_at) if last_rotation_at is not None else None,
            rust_database.utc(key_rotation_at) if key_rotation_at is not None else None,
        )
        return rust_database.decode(LiteLLM_VerificationToken, stored)

    async def update_spend_by_token(self, token: str, spend: float) -> "LiteLLM_VerificationToken | None":
        from prisma.models import LiteLLM_VerificationToken

        stored: Final = await self._repository.update_spend_by_token(token, spend)
        return rust_database.decode(LiteLLM_VerificationToken, stored)

    async def update_blocked_and_metadata_by_token(
        self, token: str, blocked: bool | None, metadata: str
    ) -> "LiteLLM_VerificationToken | None":
        from prisma.models import LiteLLM_VerificationToken

        stored: Final = await self._repository.update_blocked_and_metadata_by_token(token, blocked, metadata)
        return rust_database.decode(LiteLLM_VerificationToken, stored)

    async def update_rows_object_permission_id_by_token(self, token: str, object_permission_id: str | None) -> int:
        return await self._repository.update_rows_object_permission_id_by_token(token, object_permission_id)

    async def app_resource_page(
        self, skip: int, take: int, *, use_writer: bool = False
    ) -> "Sequence[LiteLLM_VerificationToken]":
        from prisma.models import LiteLLM_VerificationToken

        stored: Final = await self._repository.app_resource_page(
            skip, take, use_writer=rust_database.read_from_writer(use_writer)
        )
        return [LiteLLM_VerificationToken.model_validate_json(row) for row in stored]

    async def assign_missing_key_id(self, token: str, key_id: str) -> int:
        return await self._repository.assign_missing_key_id(token, key_id)

    async def key_default_tiers(self, budget_ids: Sequence[str]) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.key_default_tiers(list(budget_ids))
        return rust_database.raw_rows(stored)

    async def records_by_user_id_and_blocked(
        self, user_id: str, blocked: bool, *, use_writer: bool = False
    ) -> "Sequence[LiteLLM_VerificationToken]":
        from prisma.models import LiteLLM_VerificationToken

        stored: Final = await self._repository.records_by_user_id_and_blocked(
            user_id, blocked, use_writer=rust_database.read_from_writer(use_writer)
        )
        return [LiteLLM_VerificationToken.model_validate_json(row) for row in stored]

    async def records_by_user_id_and_team_id(
        self, user_id: str, team_id: str, *, use_writer: bool = False
    ) -> "Sequence[LiteLLM_VerificationToken]":
        from prisma.models import LiteLLM_VerificationToken

        stored: Final = await self._repository.records_by_user_id_and_team_id(
            user_id, team_id, use_writer=rust_database.read_from_writer(use_writer)
        )
        return [LiteLLM_VerificationToken.model_validate_json(row) for row in stored]

    async def delete_rows_by_token_in(self, tokens: Sequence[str]) -> int:
        return await self._repository.delete_rows_by_token_in(list(tokens))

    async def delete_rows_by_token(self, token: str) -> int:
        return await self._repository.delete_rows_by_token(token)

    async def unblocked_keys_by_user(
        self, user_id: str, *, use_writer: bool = False
    ) -> "Sequence[LiteLLM_VerificationToken]":
        from prisma.models import LiteLLM_VerificationToken

        stored: Final = await self._repository.unblocked_keys_by_user(
            user_id, use_writer=rust_database.read_from_writer(use_writer)
        )
        return [LiteLLM_VerificationToken.model_validate_json(row) for row in stored]

    async def lock_key_allowlists(self, model_name: str) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.lock_key_allowlists(model_name)
        return rust_database.raw_rows(stored)

    async def revoke_agent_keys(self, agent_id: str) -> int:
        return await self._repository.revoke_agent_keys(agent_id)

    async def increment_spend(self, token: str, cost: float, active_at: datetime) -> int:
        return await self._repository.increment_spend(token, cost, rust_database.utc(active_at))

    async def count_outside_project_team(self, project_id: str, team_id: str, *, use_writer: bool = False) -> int:
        return await self._repository.count_outside_project_team(
            project_id, team_id, use_writer=rust_database.read_from_writer(use_writer)
        )

    async def lock_organization_keys(self, organization_id: str) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.lock_organization_keys(organization_id)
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

    async def rows_for_spend_reset(
        self, budget_ids: Sequence[str], *, use_writer: bool = False
    ) -> "Sequence[LiteLLM_VerificationToken]":
        from prisma.models import LiteLLM_VerificationToken

        stored: Final = await self._repository.rows_for_spend_reset(
            list(budget_ids), use_writer=rust_database.read_from_writer(use_writer)
        )
        return [LiteLLM_VerificationToken.model_validate_json(row) for row in stored]

    async def reset_linked_spend(self, budgets: str) -> int:
        return await self._repository.reset_linked_spend(budgets)

    async def lock_reset_rows(self, budget_ids: Sequence[str]) -> None:
        await self._repository.lock_reset_rows(list(budget_ids))

    async def reset_spend_page(self, rows: str, guarded: bool) -> int:
        return await self._repository.reset_spend_page(rows, guarded)

    async def creator_billing_details(
        self, token: str, *, use_writer: bool = False
    ) -> "LiteLLM_VerificationToken | None":
        from prisma.models import LiteLLM_VerificationToken

        stored: Final = await self._repository.creator_billing_details(
            token, use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.decode(LiteLLM_VerificationToken, stored)

    async def current_digest_details(
        self, digests: Sequence[str], *, use_writer: bool = False
    ) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.current_digest_details(
            list(digests), use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.raw_rows(stored)

    async def global_reset_keys(
        self, after: str, take: int, *, use_writer: bool = False
    ) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.global_reset_keys(
            after, take, use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.raw_rows(stored)

    async def lock_keys_for_global_reset(self) -> None:
        await self._repository.lock_keys_for_global_reset()

    async def reset_all_key_spend(self) -> int:
        return await self._repository.reset_all_key_spend()

    async def collection_entities(self, entities: str) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.collection_entities(entities)
        return rust_database.raw_rows(stored)

    async def collection_rules(
        self, settings: str, take: int, skip: int, kind: str | None
    ) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.collection_rules(settings, take, skip, kind)
        return rust_database.raw_rows(stored)

    async def owner_collection_keys(
        self, owner: str, dashboard_team: str, take: int, skip: int
    ) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.owner_collection_keys(owner, dashboard_team, take, skip)
        return rust_database.raw_rows(stored)

    async def model_key_state(self, token: str, key_alias: str) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.model_key_state(token, key_alias)
        return rust_database.raw_rows(stored)

    async def lock_model_key(self, identity: str) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.lock_model_key(identity)
        return rust_database.raw_rows(stored)

    async def insert_with_budget(self, values: Mapping[str, object]) -> "LiteLLM_VerificationToken":
        from prisma.models import LiteLLM_VerificationToken

        stored: Final = await self._repository.insert_with_budget(
            encode_fields(
                values,
                (
                    "key_id",
                    "token",
                    "key_name",
                    "key_alias",
                    "soft_budget_cooldown",
                    "spend",
                    "total_spend",
                    "expires",
                    "models",
                    "aliases",
                    "config",
                    "router_settings",
                    "user_id",
                    "team_id",
                    "agent_id",
                    "project_id",
                    "permissions",
                    "max_parallel_requests",
                    "metadata",
                    "blocked",
                    "tpm_limit",
                    "rpm_limit",
                    "tpd_limit",
                    "max_budget",
                    "budget_duration",
                    "budget_reset_at",
                    "allowed_cache_controls",
                    "allowed_routes",
                    "allowed_ips",
                    "key_type",
                    "policies",
                    "access_group_ids",
                    "model_spend",
                    "model_max_budget",
                    "budget_fallbacks",
                    "budget_id",
                    "organization_id",
                    "object_permission_id",
                    "created_at",
                    "created_by",
                    "updated_at",
                    "updated_by",
                    "settings_updated_at",
                    "last_active",
                    "rotation_count",
                    "auto_rotate",
                    "rotation_interval",
                    "last_rotation_at",
                    "key_rotation_at",
                    "budget_limits",
                ),
                (
                    "aliases",
                    "config",
                    "router_settings",
                    "permissions",
                    "metadata",
                    "model_spend",
                    "model_max_budget",
                    "budget_fallbacks",
                    "budget_limits",
                ),
            )
        )
        return LiteLLM_VerificationToken.model_validate_json(stored)

    async def lock_tokens_for_delete(self, tokens: Sequence[str]) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.lock_tokens_for_delete(list(tokens))
        return rust_database.raw_rows(stored)

    async def remove_owned_keys(self, tokens: Sequence[str], owner: str | None) -> int:
        return await self._repository.remove_owned_keys(list(tokens), owner)

    async def lock_team_keys_for_delete(self, teams: Sequence[str]) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.lock_team_keys_for_delete(list(teams))
        return rust_database.raw_rows(stored)

    async def remove_team_keys(self, teams: Sequence[str]) -> int:
        return await self._repository.remove_team_keys(list(teams))

    async def expiring_budget_keys(
        self, expires: datetime, reset_at: datetime, take: int | None, *, use_writer: bool = False
    ) -> "Sequence[LiteLLM_VerificationToken]":
        from prisma.models import LiteLLM_VerificationToken

        stored: Final = await self._repository.expiring_budget_keys(
            rust_database.utc(expires),
            rust_database.utc(reset_at),
            take,
            use_writer=rust_database.read_from_writer(use_writer),
        )
        return [LiteLLM_VerificationToken.model_validate_json(row) for row in stored]

    async def keys_by_spend(
        self, tokens: Sequence[str] | None, *, use_writer: bool = False
    ) -> "Sequence[LiteLLM_VerificationToken]":
        from prisma.models import LiteLLM_VerificationToken

        stored: Final = await self._repository.keys_by_spend(
            list(tokens) if tokens is not None else None, use_writer=rust_database.read_from_writer(use_writer)
        )
        return [LiteLLM_VerificationToken.model_validate_json(row) for row in stored]

    async def first_matching_record(
        self, criteria: Mapping[str, object], *, use_writer: bool = False
    ) -> "LiteLLM_VerificationToken | None":
        from prisma.models import LiteLLM_VerificationToken

        stored: Final = await self._repository.first_matching_record(
            encode_fields(
                criteria,
                (
                    "key_id",
                    "token",
                    "key_name",
                    "key_alias",
                    "soft_budget_cooldown",
                    "spend",
                    "total_spend",
                    "expires",
                    "models",
                    "aliases",
                    "config",
                    "router_settings",
                    "user_id",
                    "team_id",
                    "agent_id",
                    "project_id",
                    "permissions",
                    "max_parallel_requests",
                    "metadata",
                    "blocked",
                    "tpm_limit",
                    "rpm_limit",
                    "tpd_limit",
                    "max_budget",
                    "budget_duration",
                    "budget_reset_at",
                    "allowed_cache_controls",
                    "allowed_routes",
                    "allowed_ips",
                    "key_type",
                    "policies",
                    "access_group_ids",
                    "model_spend",
                    "model_max_budget",
                    "budget_fallbacks",
                    "budget_id",
                    "organization_id",
                    "object_permission_id",
                    "created_at",
                    "created_by",
                    "updated_at",
                    "updated_by",
                    "settings_updated_at",
                    "last_active",
                    "rotation_count",
                    "auto_rotate",
                    "rotation_interval",
                    "last_rotation_at",
                    "key_rotation_at",
                    "budget_limits",
                ),
            ),
            use_writer=rust_database.read_from_writer(use_writer),
        )
        return rust_database.decode(LiteLLM_VerificationToken, stored)

    async def first_record_by_token(
        self, token: str, *, use_writer: bool = False
    ) -> "LiteLLM_VerificationToken | None":
        from prisma.models import LiteLLM_VerificationToken

        stored: Final = await self._repository.first_record_by_token(
            token, use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.decode(LiteLLM_VerificationToken, stored)

    async def insert_key_if_new(self, values: Mapping[str, object]) -> "LiteLLM_VerificationToken | None":
        from prisma.models import LiteLLM_VerificationToken

        stored: Final = await self._repository.insert_key_if_new(
            encode_fields(
                values,
                (
                    "key_id",
                    "token",
                    "key_name",
                    "key_alias",
                    "soft_budget_cooldown",
                    "spend",
                    "total_spend",
                    "expires",
                    "models",
                    "aliases",
                    "config",
                    "router_settings",
                    "user_id",
                    "team_id",
                    "agent_id",
                    "project_id",
                    "permissions",
                    "max_parallel_requests",
                    "metadata",
                    "blocked",
                    "tpm_limit",
                    "rpm_limit",
                    "tpd_limit",
                    "max_budget",
                    "budget_duration",
                    "budget_reset_at",
                    "allowed_cache_controls",
                    "allowed_routes",
                    "allowed_ips",
                    "key_type",
                    "policies",
                    "access_group_ids",
                    "model_spend",
                    "model_max_budget",
                    "budget_fallbacks",
                    "budget_id",
                    "organization_id",
                    "object_permission_id",
                    "created_at",
                    "created_by",
                    "updated_at",
                    "updated_by",
                    "settings_updated_at",
                    "last_active",
                    "rotation_count",
                    "auto_rotate",
                    "rotation_interval",
                    "last_rotation_at",
                    "key_rotation_at",
                    "budget_limits",
                ),
                (
                    "aliases",
                    "config",
                    "router_settings",
                    "permissions",
                    "metadata",
                    "model_spend",
                    "model_max_budget",
                    "budget_fallbacks",
                    "budget_limits",
                ),
            )
        )
        return rust_database.decode(LiteLLM_VerificationToken, stored)

    async def change_with_permission(
        self, token: str, changes: Mapping[str, object]
    ) -> "LiteLLM_VerificationToken | None":
        from prisma.models import LiteLLM_VerificationToken

        stored: Final = await self._repository.change_with_permission(
            token,
            encode_fields(
                changes,
                (
                    "key_id",
                    "key_name",
                    "key_alias",
                    "soft_budget_cooldown",
                    "spend",
                    "total_spend",
                    "expires",
                    "models",
                    "aliases",
                    "config",
                    "router_settings",
                    "user_id",
                    "team_id",
                    "agent_id",
                    "project_id",
                    "permissions",
                    "max_parallel_requests",
                    "metadata",
                    "blocked",
                    "tpm_limit",
                    "rpm_limit",
                    "tpd_limit",
                    "max_budget",
                    "budget_duration",
                    "budget_reset_at",
                    "allowed_cache_controls",
                    "allowed_routes",
                    "allowed_ips",
                    "key_type",
                    "policies",
                    "access_group_ids",
                    "model_spend",
                    "model_max_budget",
                    "budget_fallbacks",
                    "budget_id",
                    "organization_id",
                    "object_permission_id",
                    "created_at",
                    "created_by",
                    "updated_at",
                    "updated_by",
                    "settings_updated_at",
                    "last_active",
                    "rotation_count",
                    "auto_rotate",
                    "rotation_interval",
                    "last_rotation_at",
                    "key_rotation_at",
                    "budget_limits",
                ),
                (
                    "aliases",
                    "config",
                    "router_settings",
                    "permissions",
                    "metadata",
                    "model_spend",
                    "model_max_budget",
                    "budget_fallbacks",
                    "budget_limits",
                ),
            ),
        )
        return rust_database.decode(LiteLLM_VerificationToken, stored)

    async def change_key(self, token: str, changes: Mapping[str, object]) -> "LiteLLM_VerificationToken | None":
        from prisma.models import LiteLLM_VerificationToken

        stored: Final = await self._repository.change_key(
            token,
            encode_fields(
                changes,
                (
                    "key_id",
                    "key_name",
                    "key_alias",
                    "soft_budget_cooldown",
                    "spend",
                    "total_spend",
                    "expires",
                    "models",
                    "aliases",
                    "config",
                    "router_settings",
                    "user_id",
                    "team_id",
                    "agent_id",
                    "project_id",
                    "permissions",
                    "max_parallel_requests",
                    "metadata",
                    "blocked",
                    "tpm_limit",
                    "rpm_limit",
                    "tpd_limit",
                    "max_budget",
                    "budget_duration",
                    "budget_reset_at",
                    "allowed_cache_controls",
                    "allowed_routes",
                    "allowed_ips",
                    "key_type",
                    "policies",
                    "access_group_ids",
                    "model_spend",
                    "model_max_budget",
                    "budget_fallbacks",
                    "budget_id",
                    "organization_id",
                    "object_permission_id",
                    "created_at",
                    "created_by",
                    "updated_at",
                    "updated_by",
                    "settings_updated_at",
                    "last_active",
                    "rotation_count",
                    "auto_rotate",
                    "rotation_interval",
                    "last_rotation_at",
                    "key_rotation_at",
                    "budget_limits",
                ),
                (
                    "aliases",
                    "config",
                    "router_settings",
                    "permissions",
                    "metadata",
                    "model_spend",
                    "model_max_budget",
                    "budget_fallbacks",
                    "budget_limits",
                ),
            ),
        )
        return rust_database.decode(LiteLLM_VerificationToken, stored)

    async def keys_due_for_alert(
        self, now: datetime, ceiling: datetime, default_cutoff: datetime, *, use_writer: bool = False
    ) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.keys_due_for_alert(
            rust_database.utc(now),
            rust_database.utc(ceiling),
            rust_database.utc(default_cutoff),
            use_writer=rust_database.read_from_writer(use_writer),
        )
        return rust_database.raw_rows(stored, timestamp_columns=("expires",))

    async def keys_due_for_rotation(
        self, through: datetime, *, use_writer: bool = False
    ) -> "Sequence[LiteLLM_VerificationToken]":
        from prisma.models import LiteLLM_VerificationToken

        stored: Final = await self._repository.keys_due_for_rotation(
            rust_database.utc(through), use_writer=rust_database.read_from_writer(use_writer)
        )
        return [LiteLLM_VerificationToken.model_validate_json(row) for row in stored]

    async def replace_key_groups(self, token: str, changes: Mapping[str, object]) -> "LiteLLM_VerificationToken | None":
        from prisma.models import LiteLLM_VerificationToken

        stored: Final = await self._repository.replace_key_groups(token, encode_fields(changes, ("access_group_ids",)))
        return rust_database.decode(LiteLLM_VerificationToken, stored)

    async def keys_in_group(self, group_id: str, *, use_writer: bool = False) -> "Sequence[LiteLLM_VerificationToken]":
        from prisma.models import LiteLLM_VerificationToken

        stored: Final = await self._repository.keys_in_group(
            group_id, use_writer=rust_database.read_from_writer(use_writer)
        )
        return [LiteLLM_VerificationToken.model_validate_json(row) for row in stored]

    async def matching_aliases(
        self, exact: Sequence[str], prefixes: Sequence[str], max_rows: int, *, use_writer: bool = False
    ) -> "Sequence[LiteLLM_VerificationToken]":
        from prisma.models import LiteLLM_VerificationToken

        stored: Final = await self._repository.matching_aliases(
            list(exact), list(prefixes), max_rows, use_writer=rust_database.read_from_writer(use_writer)
        )
        return [LiteLLM_VerificationToken.model_validate_json(row) for row in stored]

    async def legacy_access_counts(
        self, management_route: str, info_route: str, all_team_models: str, ui_team: str, *, use_writer: bool = False
    ) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.legacy_access_counts(
            management_route,
            info_route,
            all_team_models,
            ui_team,
            use_writer=rust_database.read_from_writer(use_writer),
        )
        return rust_database.raw_rows(stored)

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

    async def key_counts_by_user_id(
        self, user_ids: Sequence[str], excluded_team: str, *, use_writer: bool = False
    ) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.key_counts_by_user_id(
            list(user_ids), excluded_team, use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.raw_rows(stored)

    async def key_counts_by_team_id(
        self, team_ids: Sequence[str], *, use_writer: bool = False
    ) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.key_counts_by_team_id(
            list(team_ids), use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.raw_rows(stored)

    async def team_user_keys(
        self, team_id: str, user_ids: Sequence[str], *, use_writer: bool = False
    ) -> "Sequence[LiteLLM_VerificationToken]":
        from prisma.models import LiteLLM_VerificationToken

        stored: Final = await self._repository.team_user_keys(
            team_id, list(user_ids), use_writer=rust_database.read_from_writer(use_writer)
        )
        return [LiteLLM_VerificationToken.model_validate_json(row) for row in stored]

    async def delete_team_user_keys(self, team_id: str, user_ids: Sequence[str]) -> int:
        return await self._repository.delete_team_user_keys(team_id, list(user_ids))

    async def remove_keys_for_users(self, user_ids: Sequence[str]) -> tuple[RemovedKey, ...]:
        stored: Final = await self._repository.remove_keys_for_users(list(user_ids))
        return _removed_keys(stored)

    async def remove_keys_for_team_users(self, team_id: str, user_ids: Sequence[str]) -> tuple[RemovedKey, ...]:
        stored: Final = await self._repository.remove_keys_for_team_users(team_id, list(user_ids))
        return _removed_keys(stored)

    async def lock_key_window_settings(self, row_id: str) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.lock_key_window_settings(row_id)
        return rust_database.raw_rows(stored, timestamp_columns=("budget_reset_at",))

    async def release_inactive_alias(self, key_alias: str, team_id: str, user_id: str, now: datetime) -> int:
        return await self._repository.release_inactive_alias(key_alias, team_id, user_id, rust_database.utc(now))

    async def lock_unassigned_key(
        self,
        token: str,
        team_id: str | None,
        models: Sequence[str],
        max_budget: float | None,
        permission_id: str | None,
    ) -> bool:
        return await self._repository.lock_unassigned_key(token, team_id, list(models), max_budget, permission_id)

    async def rotate_key(
        self, token: str, changes: Mapping[str, object], new_token: str
    ) -> "LiteLLM_VerificationToken | None":
        from prisma.models import LiteLLM_VerificationToken

        stored: Final = await self._repository.rotate_key(
            token,
            encode_fields(
                changes,
                (
                    "key_id",
                    "key_name",
                    "key_alias",
                    "soft_budget_cooldown",
                    "spend",
                    "total_spend",
                    "expires",
                    "models",
                    "aliases",
                    "config",
                    "router_settings",
                    "user_id",
                    "team_id",
                    "agent_id",
                    "project_id",
                    "permissions",
                    "max_parallel_requests",
                    "metadata",
                    "blocked",
                    "tpm_limit",
                    "rpm_limit",
                    "tpd_limit",
                    "max_budget",
                    "budget_duration",
                    "budget_reset_at",
                    "allowed_cache_controls",
                    "allowed_routes",
                    "allowed_ips",
                    "key_type",
                    "policies",
                    "access_group_ids",
                    "model_spend",
                    "model_max_budget",
                    "budget_fallbacks",
                    "budget_id",
                    "organization_id",
                    "object_permission_id",
                    "created_at",
                    "created_by",
                    "updated_at",
                    "updated_by",
                    "settings_updated_at",
                    "last_active",
                    "rotation_count",
                    "auto_rotate",
                    "rotation_interval",
                    "last_rotation_at",
                    "key_rotation_at",
                    "budget_limits",
                ),
                (
                    "aliases",
                    "config",
                    "router_settings",
                    "permissions",
                    "metadata",
                    "model_spend",
                    "model_max_budget",
                    "budget_fallbacks",
                    "budget_limits",
                ),
            ),
            new_token,
        )
        return rust_database.decode(LiteLLM_VerificationToken, stored)

    async def active_team_user_keys(
        self, team_id: str, now: datetime, user_ids: Sequence[str], *, use_writer: bool = False
    ) -> "Sequence[LiteLLM_VerificationToken]":
        from prisma.models import LiteLLM_VerificationToken

        stored: Final = await self._repository.active_team_user_keys(
            team_id, rust_database.utc(now), list(user_ids), use_writer=rust_database.read_from_writer(use_writer)
        )
        return [LiteLLM_VerificationToken.model_validate_json(row) for row in stored]

    async def active_team_keys(
        self, team_id: str, now: datetime, take: int, *, use_writer: bool = False
    ) -> "Sequence[LiteLLM_VerificationToken]":
        from prisma.models import LiteLLM_VerificationToken

        stored: Final = await self._repository.active_team_keys(
            team_id, rust_database.utc(now), take, use_writer=rust_database.read_from_writer(use_writer)
        )
        return [LiteLLM_VerificationToken.model_validate_json(row) for row in stored]

    async def change_fleet_limits(self, token: str, changes: Mapping[str, object], key_id: str) -> int:
        return await self._repository.change_fleet_limits(
            token,
            encode_fields(changes, ("tpm_limit", "rpm_limit", "models", "max_budget", "settings_updated_at")),
            key_id,
        )

    async def fleet_key_matches(
        self, key_alias: str | None, key_id: str | None, *, use_writer: bool = False
    ) -> "Sequence[LiteLLM_VerificationToken]":
        from prisma.models import LiteLLM_VerificationToken

        stored: Final = await self._repository.fleet_key_matches(
            key_alias, key_id, use_writer=rust_database.read_from_writer(use_writer)
        )
        return [LiteLLM_VerificationToken.model_validate_json(row) for row in stored]

    async def fleet_key_page(
        self, after: str | None, take: int, *, use_writer: bool = False
    ) -> "Sequence[LiteLLM_VerificationToken]":
        from prisma.models import LiteLLM_VerificationToken

        stored: Final = await self._repository.fleet_key_page(
            after, take, use_writer=rust_database.read_from_writer(use_writer)
        )
        return [LiteLLM_VerificationToken.model_validate_json(row) for row in stored]

    async def count_visible_aliases(
        self,
        session_team: str,
        admin: bool,
        user_id: str | None,
        teams: Sequence[str],
        search: str | None,
        team_id: str | None,
        *,
        use_writer: bool = False,
    ) -> int:
        return await self._repository.count_visible_aliases(
            (session_team, admin, user_id, list(teams)),
            search,
            team_id,
            use_writer=rust_database.read_from_writer(use_writer),
        )

    async def visible_aliases(
        self,
        session_team: str,
        admin: bool,
        user_id: str | None,
        teams: Sequence[str],
        search: str | None,
        team_id: str | None,
        take: int,
        skip: int,
        *,
        use_writer: bool = False,
    ) -> list[str]:
        return await self._repository.visible_aliases(
            (session_team, admin, user_id, list(teams)),
            search,
            team_id,
            (take, skip),
            use_writer=rust_database.read_from_writer(use_writer),
        )

    async def listed_keys(
        self, filters: KeyListFilters, ordering: str, take: int, skip: int, *, use_writer: bool = False
    ) -> "Sequence[LiteLLM_VerificationToken]":
        from prisma.models import LiteLLM_VerificationToken

        stored: Final = await self._repository.listed_keys(
            filters.model_dump_json(), ordering, take, skip, use_writer=rust_database.read_from_writer(use_writer)
        )
        return [LiteLLM_VerificationToken.model_validate_json(row) for row in stored]

    async def count_listed_keys(self, filters: KeyListFilters, *, use_writer: bool = False) -> int:
        return await self._repository.count_listed_keys(
            filters.model_dump_json(), use_writer=rust_database.read_from_writer(use_writer)
        )
