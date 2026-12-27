from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Final

from litellm.repositories import rust_database
from litellm.repositories.row_values import encode_fields
from litellm.rust_bridge._rust import RustEndUserRepository

if TYPE_CHECKING:
    from prisma.models import LiteLLM_EndUserTable


class EndUserRowsRepository:
    def __init__(self, client: object) -> None:
        self._repository: Final = rust_database.connected_repository(RustEndUserRepository, client)

    async def record_by_user_id(self, user_id: str, *, use_writer: bool = False) -> "LiteLLM_EndUserTable | None":
        from prisma.models import LiteLLM_EndUserTable

        row: Final = await self._repository.record_by_user_id(
            user_id, use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.decode(LiteLLM_EndUserTable, row)

    async def records_by_user_id_in(
        self, user_id_in: Sequence[str], *, use_writer: bool = False
    ) -> Sequence["LiteLLM_EndUserTable"]:
        from prisma.models import LiteLLM_EndUserTable

        rows: Final = await self._repository.records_by_user_id_in(
            list(user_id_in), use_writer=rust_database.read_from_writer(use_writer)
        )
        return [LiteLLM_EndUserTable.model_validate_json(row) for row in rows]

    async def first_record_by_user_id_with_budget_and_object_permission(
        self, user_id: str, *, use_writer: bool = False
    ) -> "LiteLLM_EndUserTable | None":
        from prisma.models import LiteLLM_EndUserTable

        row: Final = await self._repository.first_record_by_user_id_with_budget_and_object_permission(
            user_id, use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.decode(LiteLLM_EndUserTable, row)

    async def records(self, *, use_writer: bool = False) -> Sequence["LiteLLM_EndUserTable"]:
        from prisma.models import LiteLLM_EndUserTable

        rows: Final = await self._repository.records(use_writer=rust_database.read_from_writer(use_writer))
        return [LiteLLM_EndUserTable.model_validate_json(row) for row in rows]

    async def first_record_by_user_id_with_budget(
        self, user_id: str, *, use_writer: bool = False
    ) -> "LiteLLM_EndUserTable | None":
        from prisma.models import LiteLLM_EndUserTable

        row: Final = await self._repository.first_record_by_user_id_with_budget(
            user_id, use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.decode(LiteLLM_EndUserTable, row)

    async def records_by_budget_id_in(
        self, budget_id_in: Sequence[str], *, use_writer: bool = False
    ) -> Sequence["LiteLLM_EndUserTable"]:
        from prisma.models import LiteLLM_EndUserTable

        rows: Final = await self._repository.records_by_budget_id_in(
            list(budget_id_in), use_writer=rust_database.read_from_writer(use_writer)
        )
        return [LiteLLM_EndUserTable.model_validate_json(row) for row in rows]

    async def upsert_user_id_and_blocked(self, user_id: str, blocked: bool) -> "LiteLLM_EndUserTable":
        from prisma.models import LiteLLM_EndUserTable

        stored: Final = await self._repository.upsert_user_id_and_blocked(user_id, blocked)
        return LiteLLM_EndUserTable.model_validate_json(stored)

    async def delete_rows_by_user_id_in(self, user_id_in: Sequence[str]) -> int:
        return await self._repository.delete_rows_by_user_id_in(list(user_id_in))

    async def charge_user(self, user_id: str, cost: float) -> int:
        return await self._repository.charge_user(user_id, cost)

    async def reset_window_spend(self, rows: str) -> int:
        return await self._repository.reset_window_spend(rows)

    async def end_user_reset_page(
        self,
        cursor: str,
        budget_ids: Sequence[str],
        include_unlinked: bool,
        only_spent: bool,
        take: int,
        *,
        use_writer: bool = False,
    ) -> "Sequence[LiteLLM_EndUserTable]":
        from prisma.models import LiteLLM_EndUserTable

        stored: Final = await self._repository.end_user_reset_page(
            cursor,
            list(budget_ids),
            include_unlinked,
            only_spent,
            take,
            use_writer=rust_database.read_from_writer(use_writer),
        )
        return [LiteLLM_EndUserTable.model_validate_json(row) for row in stored]

    async def budget_metrics_page(
        self, include_default: bool, skip: int, take: int, *, use_writer: bool = False
    ) -> "Sequence[LiteLLM_EndUserTable]":
        from prisma.models import LiteLLM_EndUserTable

        stored: Final = await self._repository.budget_metrics_page(
            include_default, skip, take, use_writer=rust_database.read_from_writer(use_writer)
        )
        return [LiteLLM_EndUserTable.model_validate_json(row) for row in stored]

    async def budget_metrics_count(self, include_default: bool, *, use_writer: bool = False) -> int:
        return await self._repository.budget_metrics_count(
            include_default, use_writer=rust_database.read_from_writer(use_writer)
        )

    async def upsert_end_user(
        self, insert_values: Mapping[str, object], changes: Mapping[str, object]
    ) -> "LiteLLM_EndUserTable":
        from prisma.models import LiteLLM_EndUserTable

        stored: Final = await self._repository.upsert_end_user(
            encode_fields(
                insert_values,
                (
                    "user_id",
                    "alias",
                    "spend",
                    "spend_reset_window",
                    "allowed_model_region",
                    "default_model",
                    "models",
                    "budget_id",
                    "object_permission_id",
                    "blocked",
                ),
            ),
            encode_fields(
                changes,
                (
                    "alias",
                    "spend",
                    "spend_reset_window",
                    "allowed_model_region",
                    "default_model",
                    "models",
                    "budget_id",
                    "object_permission_id",
                    "blocked",
                ),
            ),
        )
        return LiteLLM_EndUserTable.model_validate_json(stored)

    async def end_user_page(
        self, search: str | None, take: int, skip: int, *, use_writer: bool = False
    ) -> "Sequence[LiteLLM_EndUserTable]":
        from prisma.models import LiteLLM_EndUserTable

        stored: Final = await self._repository.end_user_page(
            search, take, skip, use_writer=rust_database.read_from_writer(use_writer)
        )
        return [LiteLLM_EndUserTable.model_validate_json(row) for row in stored]

    async def create_end_user(self, values: Mapping[str, object]) -> "LiteLLM_EndUserTable":
        from prisma.models import LiteLLM_EndUserTable

        stored: Final = await self._repository.create_end_user(
            encode_fields(
                values,
                (
                    "user_id",
                    "alias",
                    "spend",
                    "spend_reset_window",
                    "allowed_model_region",
                    "default_model",
                    "models",
                    "budget_id",
                    "object_permission_id",
                    "blocked",
                ),
            )
        )
        return LiteLLM_EndUserTable.model_validate_json(stored)

    async def change_end_user(self, user_id: str, changes: Mapping[str, object]) -> "LiteLLM_EndUserTable | None":
        from prisma.models import LiteLLM_EndUserTable

        stored: Final = await self._repository.change_end_user(
            user_id,
            encode_fields(
                changes,
                (
                    "alias",
                    "spend",
                    "spend_reset_window",
                    "allowed_model_region",
                    "default_model",
                    "models",
                    "budget_id",
                    "object_permission_id",
                    "blocked",
                ),
            ),
        )
        return rust_database.decode(LiteLLM_EndUserTable, stored)

    async def unblock_users(self, user_ids: Sequence[str]) -> int:
        return await self._repository.unblock_users(list(user_ids))
