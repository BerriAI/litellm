from collections.abc import Mapping, Sequence
from datetime import datetime
from typing import TYPE_CHECKING, Final

from litellm.repositories import rust_database
from litellm.repositories.row_values import encode_fields, encode_records
from litellm.rust_bridge._rust import RustBudgetRepository

if TYPE_CHECKING:
    from prisma.models import LiteLLM_BudgetTable


class BudgetRowsRepository:
    def __init__(self, client: object) -> None:
        self._repository: Final = rust_database.connected_repository(RustBudgetRepository, client)

    async def first_record_by_budget_id(
        self, budget_id: str, *, use_writer: bool = False
    ) -> "LiteLLM_BudgetTable | None":
        from prisma.models import LiteLLM_BudgetTable

        row: Final = await self._repository.first_record_by_budget_id(
            budget_id, use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.decode(LiteLLM_BudgetTable, row)

    async def records_by_budget_id_in(
        self, budget_id_in: Sequence[str], *, use_writer: bool = False
    ) -> Sequence["LiteLLM_BudgetTable"]:
        from prisma.models import LiteLLM_BudgetTable

        rows: Final = await self._repository.records_by_budget_id_in(
            list(budget_id_in), use_writer=rust_database.read_from_writer(use_writer)
        )
        return [LiteLLM_BudgetTable.model_validate_json(row) for row in rows]

    async def records(self, *, use_writer: bool = False) -> Sequence["LiteLLM_BudgetTable"]:
        from prisma.models import LiteLLM_BudgetTable

        rows: Final = await self._repository.records(use_writer=rust_database.read_from_writer(use_writer))
        return [LiteLLM_BudgetTable.model_validate_json(row) for row in rows]

    async def record_by_budget_id(self, budget_id: str, *, use_writer: bool = False) -> "LiteLLM_BudgetTable | None":
        from prisma.models import LiteLLM_BudgetTable

        row: Final = await self._repository.record_by_budget_id(
            budget_id, use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.decode(LiteLLM_BudgetTable, row)

    async def delete_by_budget_id(self, budget_id: str) -> "LiteLLM_BudgetTable | None":
        from prisma.models import LiteLLM_BudgetTable

        stored: Final = await self._repository.delete_by_budget_id(budget_id)
        return rust_database.decode(LiteLLM_BudgetTable, stored)

    async def lock_budget_group(self, ids: Sequence[str]) -> None:
        await self._repository.lock_budget_group(list(ids))

    async def lock_templates(self, customer_org_id: str) -> None:
        await self._repository.lock_templates(customer_org_id)

    async def lock_window_limits(self, budget_id: str) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.lock_window_limits(budget_id)
        return rust_database.raw_rows(stored)

    async def unsupported_references(self, budget_id: str) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.unsupported_references(budget_id)
        return rust_database.raw_rows(stored)

    async def unlink_team_default(self, budget_id: str) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.unlink_team_default(budget_id)
        return rust_database.raw_rows(stored)

    async def delete_unused_budgets(self, budget_ids: Sequence[str]) -> int:
        return await self._repository.delete_unused_budgets(list(budget_ids))

    async def delete_unattached_customer_budget(self, budget_id: str) -> int:
        return await self._repository.delete_unattached_customer_budget(budget_id)

    async def insert_values(self, values: Mapping[str, object]) -> "LiteLLM_BudgetTable":
        from prisma.models import LiteLLM_BudgetTable

        stored: Final = await self._repository.insert_values(
            encode_fields(
                values,
                (
                    "rollover_max_budget",
                    "budget_id",
                    "name",
                    "max_budget",
                    "soft_budget",
                    "max_parallel_requests",
                    "tpm_limit",
                    "rpm_limit",
                    "tpd_limit",
                    "model_max_budget",
                    "model_tpm_limit",
                    "model_rpm_limit",
                    "budget_duration",
                    "budget_limits",
                    "cap_policy",
                    "budget_reset_at",
                    "budget_reset_count",
                    "allowed_models",
                    "temp_budget_increase",
                    "temp_budget_expiry",
                    "created_by",
                    "updated_by",
                ),
                ("model_max_budget", "model_tpm_limit", "model_rpm_limit", "budget_limits"),
            )
        )
        return LiteLLM_BudgetTable.model_validate_json(stored)

    async def change_values(self, budget_id: str, changes: Mapping[str, object]) -> "LiteLLM_BudgetTable | None":
        from prisma.models import LiteLLM_BudgetTable

        stored: Final = await self._repository.change_values(
            budget_id,
            encode_fields(
                changes,
                (
                    "rollover_max_budget",
                    "name",
                    "max_budget",
                    "soft_budget",
                    "max_parallel_requests",
                    "tpm_limit",
                    "rpm_limit",
                    "tpd_limit",
                    "model_max_budget",
                    "model_tpm_limit",
                    "model_rpm_limit",
                    "budget_duration",
                    "budget_limits",
                    "cap_policy",
                    "budget_reset_at",
                    "budget_reset_count",
                    "allowed_models",
                    "temp_budget_increase",
                    "temp_budget_expiry",
                    "updated_by",
                ),
                ("model_max_budget", "model_tpm_limit", "model_rpm_limit", "budget_limits"),
            ),
        )
        return rust_database.decode(LiteLLM_BudgetTable, stored)

    async def lock_rollover_memberships(self, budget_id: str) -> None:
        await self._repository.lock_rollover_memberships(budget_id)

    async def clear_membership_rollover(self, budget_id: str) -> None:
        await self._repository.clear_membership_rollover(budget_id)

    async def change_uncapped(self, budget_id: str, changes: Mapping[str, object]) -> "LiteLLM_BudgetTable | None":
        from prisma.models import LiteLLM_BudgetTable

        stored: Final = await self._repository.change_uncapped(
            budget_id,
            encode_fields(
                changes,
                (
                    "rollover_max_budget",
                    "name",
                    "max_budget",
                    "soft_budget",
                    "max_parallel_requests",
                    "tpm_limit",
                    "rpm_limit",
                    "tpd_limit",
                    "model_max_budget",
                    "model_tpm_limit",
                    "model_rpm_limit",
                    "budget_duration",
                    "budget_limits",
                    "cap_policy",
                    "budget_reset_at",
                    "budget_reset_count",
                    "allowed_models",
                    "temp_budget_increase",
                    "temp_budget_expiry",
                    "updated_by",
                ),
                ("model_max_budget", "model_tpm_limit", "model_rpm_limit", "budget_limits"),
            ),
        )
        return rust_database.decode(LiteLLM_BudgetTable, stored)

    async def count_unused_budgets(self, budget_ids: Sequence[str], *, use_writer: bool = False) -> int:
        return await self._repository.count_unused_budgets(
            list(budget_ids), use_writer=rust_database.read_from_writer(use_writer)
        )

    async def count_exclusive_project_budget(self, budget_id: str, project_id: str, *, use_writer: bool = False) -> int:
        return await self._repository.count_exclusive_project_budget(
            budget_id, project_id, use_writer=rust_database.read_from_writer(use_writer)
        )

    async def due_tier_windows(
        self, budget_ids: Sequence[str], due_before: datetime, *, use_writer: bool = False
    ) -> "Sequence[LiteLLM_BudgetTable]":
        from prisma.models import LiteLLM_BudgetTable

        stored: Final = await self._repository.due_tier_windows(
            list(budget_ids), rust_database.utc(due_before), use_writer=rust_database.read_from_writer(use_writer)
        )
        return [LiteLLM_BudgetTable.model_validate_json(row) for row in stored]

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

    async def advance_member_credit_window(
        self, budget_id: str, carry_overage: bool, reset_at: str, expected_reset_at: str | None, expected_duration: str
    ) -> int:
        return await self._repository.advance_member_credit_window(
            budget_id, carry_overage, reset_at, expected_reset_at, expected_duration
        )

    async def advance_reset_windows(self, windows: str) -> int:
        return await self._repository.advance_reset_windows(windows)

    async def due_for_reset(
        self, reset_at: datetime, take: int | None, *, use_writer: bool = False
    ) -> "Sequence[LiteLLM_BudgetTable]":
        from prisma.models import LiteLLM_BudgetTable

        stored: Final = await self._repository.due_for_reset(
            rust_database.utc(reset_at), take, use_writer=rust_database.read_from_writer(use_writer)
        )
        return [LiteLLM_BudgetTable.model_validate_json(row) for row in stored]

    async def upsert_budget(
        self, insert_values: Mapping[str, object], changes: Mapping[str, object]
    ) -> "LiteLLM_BudgetTable":
        from prisma.models import LiteLLM_BudgetTable

        stored: Final = await self._repository.upsert_budget(
            encode_fields(
                insert_values,
                (
                    "rollover_max_budget",
                    "budget_id",
                    "name",
                    "max_budget",
                    "soft_budget",
                    "max_parallel_requests",
                    "tpm_limit",
                    "rpm_limit",
                    "tpd_limit",
                    "model_max_budget",
                    "model_tpm_limit",
                    "model_rpm_limit",
                    "budget_duration",
                    "budget_limits",
                    "cap_policy",
                    "budget_reset_at",
                    "budget_reset_count",
                    "allowed_models",
                    "temp_budget_increase",
                    "temp_budget_expiry",
                    "created_at",
                    "created_by",
                    "updated_at",
                    "updated_by",
                ),
                ("model_max_budget", "model_tpm_limit", "model_rpm_limit", "budget_limits"),
            ),
            encode_fields(
                changes,
                (
                    "rollover_max_budget",
                    "name",
                    "max_budget",
                    "soft_budget",
                    "max_parallel_requests",
                    "tpm_limit",
                    "rpm_limit",
                    "tpd_limit",
                    "model_max_budget",
                    "model_tpm_limit",
                    "model_rpm_limit",
                    "budget_duration",
                    "budget_limits",
                    "cap_policy",
                    "budget_reset_at",
                    "budget_reset_count",
                    "allowed_models",
                    "temp_budget_increase",
                    "temp_budget_expiry",
                    "created_at",
                    "created_by",
                    "updated_at",
                    "updated_by",
                ),
                ("model_max_budget", "model_tpm_limit", "model_rpm_limit", "budget_limits"),
            ),
        )
        return LiteLLM_BudgetTable.model_validate_json(stored)

    async def count_listed_budgets(self, filters: Sequence[Mapping[str, object]], *, use_writer: bool = False) -> int:
        return await self._repository.count_listed_budgets(
            encode_records(filters, ("key", "value")), use_writer=rust_database.read_from_writer(use_writer)
        )

    async def listed_budgets(
        self,
        filters: Sequence[Mapping[str, object]],
        ordering: Sequence[str],
        take: int,
        skip: int,
        decimal_digits: str,
        ascii_digits: str,
        *,
        use_writer: bool = False,
    ) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.listed_budgets(
            encode_records(filters, ("key", "value")),
            list(ordering),
            (take, skip),
            (decimal_digits, ascii_digits),
            use_writer=rust_database.read_from_writer(use_writer),
        )
        return rust_database.raw_rows(stored)

    async def set_member_windows(self, budget_ids: Sequence[str], changes: Mapping[str, object]) -> int:
        return await self._repository.set_member_windows(
            list(budget_ids), encode_fields(changes, ("budget_duration", "budget_reset_at"))
        )

    async def create_member_budgets(self, rows: Sequence[Mapping[str, object]]) -> int:
        return await self._repository.create_member_budgets(
            encode_records(rows, ("budget_id", "allowed_models", "created_by", "updated_by"))
        )

    async def lock_budget_window_settings(self, row_id: str) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.lock_budget_window_settings(row_id)
        return rust_database.raw_rows(stored, timestamp_columns=("budget_reset_at",))
