from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Final

from litellm.repositories import rust_database
from litellm.repositories.directory_values import KeyListFilters
from litellm.repositories.row_values import encode_records
from litellm.rust_bridge._rust import RustDeletedVerificationTokenRepository

if TYPE_CHECKING:
    from prisma.models import LiteLLM_DeletedVerificationToken


class DeletedVerificationTokenRowsRepository:
    def __init__(self, client: object) -> None:
        self._repository: Final = rust_database.connected_repository(RustDeletedVerificationTokenRepository, client)

    async def first_record_by_token_by_deleted_at_desc(
        self, token: str, *, use_writer: bool = False
    ) -> "LiteLLM_DeletedVerificationToken | None":
        from prisma.models import LiteLLM_DeletedVerificationToken

        row: Final = await self._repository.first_record_by_token_by_deleted_at_desc(
            token, use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.decode(LiteLLM_DeletedVerificationToken, row)

    async def first_record_by_key_id_by_deleted_at_asc(
        self, key_id: str, *, use_writer: bool = False
    ) -> "LiteLLM_DeletedVerificationToken | None":
        from prisma.models import LiteLLM_DeletedVerificationToken

        row: Final = await self._repository.first_record_by_key_id_by_deleted_at_asc(
            key_id, use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.decode(LiteLLM_DeletedVerificationToken, row)

    async def records_by_token_in(
        self, token_in: Sequence[str], *, use_writer: bool = False
    ) -> Sequence["LiteLLM_DeletedVerificationToken"]:
        from prisma.models import LiteLLM_DeletedVerificationToken

        rows: Final = await self._repository.records_by_token_in(
            list(token_in), use_writer=rust_database.read_from_writer(use_writer)
        )
        return [LiteLLM_DeletedVerificationToken.model_validate_json(row) for row in rows]

    async def deleted_digest_details(
        self, digests: Sequence[str], *, use_writer: bool = False
    ) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.deleted_digest_details(
            list(digests), use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.raw_rows(stored)

    async def archive_keys(self, rows: Sequence[Mapping[str, object]]) -> int:
        return await self._repository.archive_keys(
            encode_records(
                rows,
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
                    "router_settings",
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
                    "deleted_at",
                    "deleted_by",
                    "deleted_by_api_key",
                    "litellm_changed_by",
                ),
                (
                    "aliases",
                    "config",
                    "permissions",
                    "metadata",
                    "model_spend",
                    "model_max_budget",
                    "budget_fallbacks",
                    "router_settings",
                ),
            )
        )

    async def listed_deleted_keys(
        self, filters: KeyListFilters, ordering: str, take: int, skip: int, *, use_writer: bool = False
    ) -> "Sequence[LiteLLM_DeletedVerificationToken]":
        from prisma.models import LiteLLM_DeletedVerificationToken

        stored: Final = await self._repository.listed_deleted_keys(
            filters.model_dump_json(), ordering, take, skip, use_writer=rust_database.read_from_writer(use_writer)
        )
        return [LiteLLM_DeletedVerificationToken.model_validate_json(row) for row in stored]

    async def count_listed_deleted_keys(self, filters: KeyListFilters, *, use_writer: bool = False) -> int:
        return await self._repository.count_listed_deleted_keys(
            filters.model_dump_json(), use_writer=rust_database.read_from_writer(use_writer)
        )
