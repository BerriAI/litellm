from collections.abc import Mapping, Sequence
from datetime import datetime
from typing import TYPE_CHECKING, Final

from litellm.repositories import rust_database
from litellm.repositories.row_values import encode_fields
from litellm.repositories.spend_log_filters import SpendLogFilters
from litellm.repositories.spend_log_insert import encode_cost_update, encode_spend_logs
from litellm.rust_bridge._rust import RustSpendLogRepository

if TYPE_CHECKING:
    from prisma.models import LiteLLM_SpendLogs


class SpendLogRowsRepository:
    def __init__(self, client: object) -> None:
        self._repository: Final = rust_database.connected_repository(RustSpendLogRepository, client)

    async def record_by_request_id(self, request_id: str, *, use_writer: bool = False) -> "LiteLLM_SpendLogs | None":
        from prisma.models import LiteLLM_SpendLogs

        row: Final = await self._repository.record_by_request_id(
            request_id, use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.decode(LiteLLM_SpendLogs, row)

    async def records_by_request_id_in(
        self, request_id_in: Sequence[str], *, use_writer: bool = False
    ) -> Sequence["LiteLLM_SpendLogs"]:
        from prisma.models import LiteLLM_SpendLogs

        rows: Final = await self._repository.records_by_request_id_in(
            list(request_id_in), use_writer=rust_database.read_from_writer(use_writer)
        )
        return [LiteLLM_SpendLogs.model_validate_json(row) for row in rows]

    async def records_by_start_time_desc(self, *, use_writer: bool = False) -> Sequence["LiteLLM_SpendLogs"]:
        from prisma.models import LiteLLM_SpendLogs

        rows: Final = await self._repository.records_by_start_time_desc(
            use_writer=rust_database.read_from_writer(use_writer)
        )
        return [LiteLLM_SpendLogs.model_validate_json(row) for row in rows]

    async def branch_spend(
        self, start_date: str, end_date: str, repositories: str, casefold_repo: bool, *, use_writer: bool = False
    ) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.branch_spend(
            start_date, end_date, repositories, casefold_repo, use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.raw_rows(stored)

    async def interaction_billed(self, interaction_id: str, *, use_writer: bool = False) -> bool:
        return await self._repository.interaction_billed(
            interaction_id, use_writer=rust_database.read_from_writer(use_writer)
        )

    async def key_window_seed(
        self, entity_id: str, start_at: datetime, *, use_writer: bool = False
    ) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.key_window_seed(
            entity_id, rust_database.utc(start_at), use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.raw_rows(stored)

    async def key_window_seed_before_batch(
        self, entity_id: str, start_at: datetime, before: datetime, *, use_writer: bool = False
    ) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.key_window_seed_before_batch(
            entity_id,
            rust_database.utc(start_at),
            rust_database.utc(before),
            use_writer=rust_database.read_from_writer(use_writer),
        )
        return rust_database.raw_rows(stored)

    async def team_window_seed(
        self, entity_id: str, start_at: datetime, *, use_writer: bool = False
    ) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.team_window_seed(
            entity_id, rust_database.utc(start_at), use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.raw_rows(stored)

    async def team_window_seed_before_batch(
        self, entity_id: str, start_at: datetime, before: datetime, *, use_writer: bool = False
    ) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.team_window_seed_before_batch(
            entity_id,
            rust_database.utc(start_at),
            rust_database.utc(before),
            use_writer=rust_database.read_from_writer(use_writer),
        )
        return rust_database.raw_rows(stored)

    async def user_window_seed(
        self, entity_id: str, start_at: datetime, *, use_writer: bool = False
    ) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.user_window_seed(
            entity_id, rust_database.utc(start_at), use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.raw_rows(stored)

    async def user_window_seed_before_batch(
        self, entity_id: str, start_at: datetime, before: datetime, *, use_writer: bool = False
    ) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.user_window_seed_before_batch(
            entity_id,
            rust_database.utc(start_at),
            rust_database.utc(before),
            use_writer=rust_database.read_from_writer(use_writer),
        )
        return rust_database.raw_rows(stored)

    async def insert_spend_log_deliveries(self, payloads: str) -> list[str]:
        return await self._repository.insert_spend_log_deliveries(payloads)

    async def delete_spend_log_deliveries(self, delivery_ids: Sequence[str]) -> None:
        await self._repository.delete_spend_log_deliveries(list(delivery_ids))

    async def insert_spend_log_rows(self, records: Sequence[Mapping[str, object]], legacy: bool = False) -> int:
        return len(await self._repository.insert_spend_log_rows(encode_spend_logs(records, legacy=legacy)))

    async def spend_log_jobs_charged_by_legacy(self, request_ids: Sequence[str]) -> list[str]:
        return await self._repository.spend_log_jobs_charged_by_legacy(list(request_ids))

    async def take_over_zero_cost_log(self, request_id: str, call_type: str, changes: Mapping[str, object]) -> int:
        return await self._repository.take_over_zero_cost_log(request_id, call_type, encode_cost_update(changes))

    async def cache_activity_groups(
        self,
        start: datetime,
        end: datetime,
        aliases: str,
        models: str,
        excluded: str,
        unrestricted: bool,
        owner: str | None,
        teams: str,
        *,
        use_writer: bool = False,
    ) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.cache_activity_groups(
            (rust_database.utc(start), rust_database.utc(end)),
            (aliases, models, excluded),
            (unrestricted, owner, teams),
            use_writer=rust_database.read_from_writer(use_writer),
        )
        return rust_database.raw_rows(stored)

    async def cache_activity_errors(
        self,
        start: datetime,
        end: datetime,
        aliases: str,
        models: str,
        excluded: str,
        unrestricted: bool,
        owner: str | None,
        teams: str,
        *,
        use_writer: bool = False,
    ) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.cache_activity_errors(
            (rust_database.utc(start), rust_database.utc(end)),
            (aliases, models, excluded),
            (unrestricted, owner, teams),
            use_writer=rust_database.read_from_writer(use_writer),
        )
        return rust_database.raw_rows(stored)

    async def cache_key_alias_options(
        self,
        start: datetime,
        end: datetime,
        excluded: str,
        unrestricted: bool,
        owner: str | None,
        teams: str,
        *,
        use_writer: bool = False,
    ) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.cache_key_alias_options(
            (rust_database.utc(start), rust_database.utc(end)),
            excluded,
            (unrestricted, owner, teams),
            use_writer=rust_database.read_from_writer(use_writer),
        )
        return rust_database.raw_rows(stored)

    async def cache_model_options(
        self,
        start: datetime,
        end: datetime,
        excluded: str,
        unrestricted: bool,
        owner: str | None,
        teams: str,
        *,
        use_writer: bool = False,
    ) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.cache_model_options(
            (rust_database.utc(start), rust_database.utc(end)),
            excluded,
            (unrestricted, owner, teams),
            use_writer=rust_database.read_from_writer(use_writer),
        )
        return rust_database.raw_rows(stored)

    async def prompt_caching_requests(
        self,
        start: str,
        end: str,
        take: int,
        cursor_time: str | None,
        cursor_id: str | None,
        selection: str,
        *,
        use_writer: bool = False,
    ) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.prompt_caching_requests(
            (start, end),
            take,
            (cursor_time, cursor_id),
            selection,
            use_writer=rust_database.read_from_writer(use_writer),
        )
        return rust_database.raw_rows(stored, float_columns=("spend",), timestamp_columns=("start_time", "end_time"))

    async def team_spend_by_user(
        self,
        start: str,
        end: str,
        teams: Sequence[str],
        owner: str | None,
        key_scope: Sequence[str] | None,
        *,
        use_writer: bool = False,
    ) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.team_spend_by_user(
            (start, end),
            list(teams),
            owner,
            list(key_scope) if key_scope is not None else None,
            use_writer=rust_database.read_from_writer(use_writer),
        )
        return rust_database.raw_rows(stored, float_columns=("spend",))

    async def alias_history(
        self, digests: Sequence[str], start: datetime, end: datetime, probe_size: int
    ) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.alias_history(
            list(digests), rust_database.utc(start), rust_database.utc(end), probe_size
        )
        return rust_database.raw_rows(stored)

    async def global_activity(
        self, start: datetime, end: datetime, *, use_writer: bool = False
    ) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.global_activity(
            rust_database.utc(start), rust_database.utc(end), use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.raw_rows(stored, timestamp_columns=("date",))

    async def user_activity(
        self, start: datetime, end: datetime, user_id: str | None, *, use_writer: bool = False
    ) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.user_activity(
            rust_database.utc(start),
            rust_database.utc(end),
            user_id,
            use_writer=rust_database.read_from_writer(use_writer),
        )
        return rust_database.raw_rows(stored, timestamp_columns=("date",))

    async def activity_by_model(
        self, start: datetime, end: datetime, *, use_writer: bool = False
    ) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.activity_by_model(
            rust_database.utc(start), rust_database.utc(end), use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.raw_rows(stored, timestamp_columns=("date",))

    async def user_model_activity(
        self, start: datetime, end: datetime, user_id: str | None, *, use_writer: bool = False
    ) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.user_model_activity(
            rust_database.utc(start),
            rust_database.utc(end),
            user_id,
            use_writer=rust_database.read_from_writer(use_writer),
        )
        return rust_database.raw_rows(stored, timestamp_columns=("date",))

    async def user_provider_spend(
        self, start: datetime, end: datetime, user_id: str | None, *, use_writer: bool = False
    ) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.user_provider_spend(
            rust_database.utc(start),
            rust_database.utc(end),
            user_id,
            use_writer=rust_database.read_from_writer(use_writer),
        )
        return rust_database.raw_rows(stored, float_columns=("spend",))

    async def global_provider_spend(
        self, start: datetime, end: datetime, *, use_writer: bool = False
    ) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.global_provider_spend(
            rust_database.utc(start), rust_database.utc(end), use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.raw_rows(stored, float_columns=("spend",))

    async def report_for_key(
        self,
        start: datetime,
        end: datetime,
        api_key: str,
        team_id: str | None,
        customer_id: str | None,
        *,
        use_writer: bool = False,
    ) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.report_for_key(
            (rust_database.utc(start), rust_database.utc(end)),
            api_key,
            (team_id, customer_id),
            use_writer=rust_database.read_from_writer(use_writer),
        )
        return rust_database.raw_rows(stored, float_columns=("total_cost", "total_input_tokens", "total_output_tokens"))

    async def report_for_user(
        self,
        start: datetime,
        end: datetime,
        user_id: str,
        team_id: str | None,
        customer_id: str | None,
        *,
        use_writer: bool = False,
    ) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.report_for_user(
            (rust_database.utc(start), rust_database.utc(end)),
            user_id,
            (team_id, customer_id),
            use_writer=rust_database.read_from_writer(use_writer),
        )
        return rust_database.raw_rows(stored, float_columns=("total_cost", "total_input_tokens", "total_output_tokens"))

    async def report_by_customer(
        self, start: datetime, end: datetime, team_id: str | None, customer_id: str | None, *, use_writer: bool = False
    ) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.report_by_customer(
            rust_database.utc(start),
            rust_database.utc(end),
            team_id,
            customer_id,
            use_writer=rust_database.read_from_writer(use_writer),
        )
        return rust_database.raw_rows(stored, timestamp_columns=("group_by_day",))

    async def report_by_key(
        self, start: datetime, end: datetime, team_id: str | None, customer_id: str | None, *, use_writer: bool = False
    ) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.report_by_key(
            rust_database.utc(start),
            rust_database.utc(end),
            team_id,
            customer_id,
            use_writer=rust_database.read_from_writer(use_writer),
        )
        return rust_database.raw_rows(stored, float_columns=("total_cost", "total_input_tokens", "total_output_tokens"))

    async def key_model_breakdown(
        self, start: datetime, end: datetime, api_key: str, *, use_writer: bool = False
    ) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.key_model_breakdown(
            rust_database.utc(start),
            rust_database.utc(end),
            api_key,
            use_writer=rust_database.read_from_writer(use_writer),
        )
        return rust_database.raw_rows(stored, float_columns=("total_cost", "total_input_tokens", "total_output_tokens"))

    async def organization_model_breakdown(
        self, start: datetime, end: datetime, organization_id: str, team_ids: Sequence[str], *, use_writer: bool = False
    ) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.organization_model_breakdown(
            rust_database.utc(start),
            rust_database.utc(end),
            organization_id,
            list(team_ids),
            use_writer=rust_database.read_from_writer(use_writer),
        )
        return rust_database.raw_rows(stored, float_columns=("total_cost", "total_input_tokens", "total_output_tokens"))

    async def spend_by_team_alias(
        self, start: datetime, end: datetime, *, use_writer: bool = False
    ) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.spend_by_team_alias(
            rust_database.utc(start), rust_database.utc(end), use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.raw_rows(stored, float_columns=("total_spend",))

    async def tag_totals_in_window(
        self, start: datetime, end: datetime, *, use_writer: bool = False
    ) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.tag_totals_in_window(
            rust_database.utc(start), rust_database.utc(end), use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.raw_rows(stored, float_columns=("total_spend",))

    async def team_model_breakdown(
        self, start: datetime, end: datetime, team_id: str, *, use_writer: bool = False
    ) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.team_model_breakdown(
            rust_database.utc(start),
            rust_database.utc(end),
            team_id,
            use_writer=rust_database.read_from_writer(use_writer),
        )
        return rust_database.raw_rows(stored, float_columns=("total_cost", "total_input_tokens", "total_output_tokens"))

    async def user_model_breakdown(
        self, start: datetime, end: datetime, user_id: str, *, use_writer: bool = False
    ) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.user_model_breakdown(
            rust_database.utc(start),
            rust_database.utc(end),
            user_id,
            use_writer=rust_database.read_from_writer(use_writer),
        )
        return rust_database.raw_rows(stored, float_columns=("total_cost", "total_input_tokens", "total_output_tokens"))

    async def all_request_tags(self, *, use_writer: bool = False) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.all_request_tags(use_writer=rust_database.read_from_writer(use_writer))
        return rust_database.raw_rows(stored)

    async def monthly_total(self, *, use_writer: bool = False) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.monthly_total(use_writer=rust_database.read_from_writer(use_writer))
        return rust_database.raw_rows(stored, float_columns=("total_spend",))

    async def end_user_totals(
        self, start: datetime, end: datetime, api_key: str | None, *, use_writer: bool = False
    ) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.end_user_totals(
            rust_database.utc(start),
            rust_database.utc(end),
            api_key,
            use_writer=rust_database.read_from_writer(use_writer),
        )
        return rust_database.raw_rows(stored, float_columns=("total_spend",))

    async def monthly_user_key_spend(
        self, api_key: str, user_id: str | None, *, use_writer: bool = False
    ) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.monthly_user_key_spend(
            api_key, user_id, use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.raw_rows(stored, float_columns=("spend",))

    async def monthly_user_spend(
        self, user_id: str | None, *, use_writer: bool = False
    ) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.monthly_user_spend(
            user_id, use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.raw_rows(stored, float_columns=("spend",))

    async def top_user_keys(
        self, user_id: str | None, take: int, *, use_writer: bool = False
    ) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.top_user_keys(
            user_id, take, use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.raw_rows(stored, float_columns=("total_spend",))

    async def monthly_keys(self, *, use_writer: bool = False) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.monthly_keys(use_writer=rust_database.read_from_writer(use_writer))
        return rust_database.raw_rows(stored, float_columns=("total_spend",))

    async def top_monthly_keys(self, take: int, *, use_writer: bool = False) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.top_monthly_keys(
            take, use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.raw_rows(stored, float_columns=("total_spend",))

    async def monthly_logs(self, *, use_writer: bool = False) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.monthly_logs(use_writer=rust_database.read_from_writer(use_writer))
        return rust_database.raw_rows(stored, float_columns=("spend",))

    async def monthly_key_logs(self, api_key: str, *, use_writer: bool = False) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.monthly_key_logs(
            api_key, use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.raw_rows(stored, float_columns=("spend",))

    async def top_monthly_models(self, take: int, *, use_writer: bool = False) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.top_monthly_models(
            take, use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.raw_rows(stored, float_columns=("total_spend",))

    async def top_user_models(
        self, user_id: str | None, take: int, *, use_writer: bool = False
    ) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.top_user_models(
            user_id, take, use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.raw_rows(stored, float_columns=("total_spend",))

    async def daily_team_totals(self, *, use_writer: bool = False) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.daily_team_totals(use_writer=rust_database.read_from_writer(use_writer))
        return rust_database.raw_rows(stored, float_columns=("total_spend",))

    async def refresh_monthly_spend(self) -> int:
        return await self._repository.refresh_monthly_spend()

    async def monthly_spend_view_kind(self, *, use_writer: bool = False) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.monthly_spend_view_kind(
            use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.raw_rows(stored)

    async def all_end_users(self, *, use_writer: bool = False) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.all_end_users(use_writer=rust_database.read_from_writer(use_writer))
        return rust_database.raw_rows(stored)

    async def daily_tag_spend(
        self, start: str, end: str, *, use_writer: bool = False
    ) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.daily_tag_spend(
            start, end, use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.raw_rows(stored, float_columns=("total_spend",))

    async def selected_tag_spend(
        self, start: str, end: str, tags: Sequence[str], *, use_writer: bool = False
    ) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.selected_tag_spend(
            start, end, list(tags), use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.raw_rows(stored, float_columns=("log_count", "total_spend"))

    async def team_report(
        self, start: datetime, end: datetime, team_id: str | None, customer_id: str | None, *, use_writer: bool = False
    ) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.team_report(
            rust_database.utc(start),
            rust_database.utc(end),
            team_id,
            customer_id,
            use_writer=rust_database.read_from_writer(use_writer),
        )
        return rust_database.raw_rows(stored, timestamp_columns=("group_by_day",))

    async def customer_team_report(
        self, start: datetime, end: datetime, team_id: str, customer_id: str, *, use_writer: bool = False
    ) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.customer_team_report(
            rust_database.utc(start),
            rust_database.utc(end),
            team_id,
            customer_id,
            use_writer=rust_database.read_from_writer(use_writer),
        )
        return rust_database.raw_rows(stored, timestamp_columns=("group_by_day",))

    async def disable_bitmap_scans(self) -> int:
        return await self._repository.disable_bitmap_scans()

    async def owners_by_request(self, lookup_id: str, *, use_writer: bool = False) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.owners_by_request(
            lookup_id, use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.raw_rows(stored)

    async def payload_by_request(
        self, lookup_id: str, unrestricted: bool, owner: str | None, teams: Sequence[str], *, use_writer: bool = False
    ) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.payload_by_request(
            lookup_id, (unrestricted, owner, list(teams)), use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.raw_rows(stored)

    async def owners_by_call(
        self, lookup_id: str, start: datetime | None, end: datetime | None, *, use_writer: bool = False
    ) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.owners_by_call(
            lookup_id,
            rust_database.utc_instant(start) if start is not None else None,
            rust_database.utc_instant(end) if end is not None else None,
            use_writer=rust_database.read_from_writer(use_writer),
        )
        return rust_database.raw_rows(stored)

    async def payload_by_call(
        self,
        lookup_id: str,
        start: datetime | None,
        end: datetime | None,
        unrestricted: bool,
        owner: str | None,
        teams: Sequence[str],
        *,
        use_writer: bool = False,
    ) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.payload_by_call(
            lookup_id,
            (
                rust_database.utc_instant(start) if start is not None else None,
                rust_database.utc_instant(end) if end is not None else None,
            ),
            (unrestricted, owner, list(teams)),
            use_writer=rust_database.read_from_writer(use_writer),
        )
        return rust_database.raw_rows(stored)

    async def tag_breakdown(
        self,
        unrestricted: bool,
        owner: str | None,
        teams: Sequence[str],
        start: datetime | None,
        end: datetime | None,
        *,
        use_writer: bool = False,
    ) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.tag_breakdown(
            (unrestricted, owner, list(teams)),
            (
                rust_database.utc(start) if start is not None else None,
                rust_database.utc(end) if end is not None else None,
            ),
            use_writer=rust_database.read_from_writer(use_writer),
        )
        return rust_database.raw_rows(stored, float_columns=("total_spend",))

    async def session_logs(
        self,
        session_id: str,
        take: int,
        skip: int,
        unrestricted: bool,
        owner: str | None,
        teams: Sequence[str],
        *,
        use_writer: bool = False,
    ) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.session_logs(
            session_id,
            (take, skip),
            (unrestricted, owner, list(teams)),
            use_writer=rust_database.read_from_writer(use_writer),
        )
        return rust_database.raw_rows(
            stored, timestamp_columns=("startTime", "endTime", "completionStartTime"), float_columns=("spend",)
        )

    async def daily_summary(
        self,
        start: datetime,
        end: datetime,
        api_key: str | None,
        request_id: str | None,
        user_id: str | None,
        organizations: Sequence[str] | None,
        *,
        use_writer: bool = False,
    ) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.daily_summary(
            (rust_database.utc(start), rust_database.utc(end)),
            (api_key, request_id, user_id, list(organizations) if organizations is not None else None),
            use_writer=rust_database.read_from_writer(use_writer),
        )
        return rust_database.raw_rows(stored, float_columns=("spend",))

    async def session_totals(
        self,
        session_ids: Sequence[str],
        api_keys: Sequence[str],
        name_size: int,
        take: int,
        organizations: Sequence[str] | None,
        *,
        use_writer: bool = False,
    ) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.session_totals(
            list(session_ids),
            list(api_keys),
            (name_size, take),
            list(organizations) if organizations is not None else None,
            use_writer=rust_database.read_from_writer(use_writer),
        )
        return rust_database.raw_rows(stored, float_columns=("session_total_spend", "mcp_tool_call_spend"))

    async def legacy_logs(
        self,
        start: datetime | None,
        end: datetime | None,
        api_key: str | None,
        request_id: str | None,
        user_id: str | None,
        organizations: Sequence[str] | None,
        take: int,
        *,
        use_writer: bool = False,
    ) -> "Sequence[LiteLLM_SpendLogs]":
        from prisma.models import LiteLLM_SpendLogs

        stored: Final = await self._repository.legacy_logs(
            (
                rust_database.utc(start) if start is not None else None,
                rust_database.utc(end) if end is not None else None,
            ),
            (api_key, request_id, user_id, list(organizations) if organizations is not None else None),
            take,
            use_writer=rust_database.read_from_writer(use_writer),
        )
        return [LiteLLM_SpendLogs.model_validate_json(row) for row in stored]

    async def count_session_logs(
        self, session_id: str, unrestricted: bool, owner: str | None, teams: Sequence[str], *, use_writer: bool = False
    ) -> int:
        return await self._repository.count_session_logs(
            session_id, (unrestricted, owner, list(teams)), use_writer=rust_database.read_from_writer(use_writer)
        )

    async def referenced_turns(self, ids: Sequence[str], *, use_writer: bool = False) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.referenced_turns(
            list(ids), use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.raw_rows(
            stored,
            timestamp_columns=("startTime", "endTime", "completionStartTime", "created_at", "updated_at"),
            float_columns=("spend",),
        )

    async def owned_session_turns(
        self, ids: Sequence[str], *, use_writer: bool = False
    ) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.owned_session_turns(
            list(ids), use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.raw_rows(
            stored,
            timestamp_columns=("startTime", "endTime", "completionStartTime", "created_at", "updated_at"),
            float_columns=("spend",),
        )

    async def owned_turns_on_path(
        self, ids: Sequence[str], path: Sequence[str], *, use_writer: bool = False
    ) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.owned_turns_on_path(
            list(ids), list(path), use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.raw_rows(
            stored,
            timestamp_columns=("startTime", "endTime", "completionStartTime", "created_at", "updated_at"),
            float_columns=("spend",),
        )

    async def earlier_owned_turns(
        self, ids: Sequence[str], *, use_writer: bool = False
    ) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.earlier_owned_turns(
            list(ids), use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.raw_rows(
            stored,
            timestamp_columns=("startTime", "endTime", "completionStartTime", "created_at", "updated_at"),
            float_columns=("spend",),
        )

    async def tool_call_page(
        self,
        start: str,
        end: str,
        user_id: str | None,
        team_id: str | None,
        server: str | None,
        tool: str | None,
        status: str | None,
        cursor: str | None,
        request_id: str | None,
        take: int,
        server_id: str | None,
        name: str | None,
        server_name: str | None,
        *,
        use_writer: bool = False,
    ) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.tool_call_page(
            (start, end),
            (user_id, team_id, server, tool, status),
            (cursor, request_id, take),
            (server_id, name, server_name),
            use_writer=rust_database.read_from_writer(use_writer),
        )
        return rust_database.raw_rows(stored, timestamp_columns=("started_at", "ended_at"))

    async def estimated_rows(self, *, use_writer: bool = False) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.estimated_rows(use_writer=rust_database.read_from_writer(use_writer))
        return rust_database.raw_rows(stored)

    async def matching_spend_logs(
        self, criteria: Mapping[str, object], *, use_writer: bool = False
    ) -> "Sequence[LiteLLM_SpendLogs]":
        from prisma.models import LiteLLM_SpendLogs

        stored: Final = await self._repository.matching_spend_logs(
            encode_fields(
                criteria,
                (
                    "request_id",
                    "call_type",
                    "api_key",
                    "spend",
                    "total_tokens",
                    "prompt_tokens",
                    "completion_tokens",
                    "startTime",
                    "endTime",
                    "request_duration_ms",
                    "completionStartTime",
                    "model",
                    "model_id",
                    "model_group",
                    "custom_llm_provider",
                    "api_base",
                    "user",
                    "metadata",
                    "cache_hit",
                    "cache_key",
                    "request_tags",
                    "team_id",
                    "organization_id",
                    "end_user",
                    "requester_ip_address",
                    "messages",
                    "response",
                    "session_id",
                    "status",
                    "mcp_namespaced_tool_name",
                    "billing_agent_id",
                    "agent_id",
                    "proxy_server_request",
                    "litellm_call_id",
                    "created_at",
                    "updated_at",
                ),
            ),
            use_writer=rust_database.read_from_writer(use_writer),
        )
        return [LiteLLM_SpendLogs.model_validate_json(row) for row in stored]

    async def insert_request_if_new(self, values: Mapping[str, object]) -> "LiteLLM_SpendLogs | None":
        from prisma.models import LiteLLM_SpendLogs

        stored: Final = await self._repository.insert_request_if_new(
            encode_fields(
                values,
                (
                    "request_id",
                    "call_type",
                    "api_key",
                    "spend",
                    "total_tokens",
                    "prompt_tokens",
                    "completion_tokens",
                    "startTime",
                    "endTime",
                    "request_duration_ms",
                    "completionStartTime",
                    "model",
                    "model_id",
                    "model_group",
                    "custom_llm_provider",
                    "api_base",
                    "user",
                    "metadata",
                    "cache_hit",
                    "cache_key",
                    "request_tags",
                    "team_id",
                    "organization_id",
                    "end_user",
                    "requester_ip_address",
                    "messages",
                    "response",
                    "session_id",
                    "status",
                    "mcp_namespaced_tool_name",
                    "billing_agent_id",
                    "agent_id",
                    "proxy_server_request",
                    "litellm_call_id",
                    "created_at",
                    "updated_at",
                ),
                ("metadata", "request_tags", "messages", "response", "proxy_server_request"),
            )
        )
        return rust_database.decode(LiteLLM_SpendLogs, stored)

    async def recent_identities(
        self,
        start: datetime,
        end: datetime,
        end_user: bool,
        search: str | None,
        all_rows: bool,
        owner: str | None,
        teams: Sequence[str],
        scan_limit: int,
        take: int,
        skip: int,
        *,
        use_writer: bool = False,
    ) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.recent_identities(
            (rust_database.utc(start), rust_database.utc(end)),
            (end_user, search),
            (all_rows, owner, list(teams)),
            (scan_limit, take, skip),
            use_writer=rust_database.read_from_writer(use_writer),
        )
        return rust_database.raw_rows(stored)

    async def latency_per_token(
        self,
        model_group: str | None,
        start: datetime,
        end: datetime,
        api_key: str,
        customer: str,
        *,
        use_writer: bool = False,
    ) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.latency_per_token(
            (model_group, rust_database.utc(start), rust_database.utc(end)),
            (api_key, customer),
            use_writer=rust_database.read_from_writer(use_writer),
        )
        return rust_database.raw_rows(stored)

    async def slow_model_responses(
        self,
        threshold_seconds: int,
        model_group: str | None,
        start: datetime,
        end: datetime,
        api_key: str,
        customer: str,
        *,
        use_writer: bool = False,
    ) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.slow_model_responses(
            threshold_seconds,
            (model_group, rust_database.utc(start), rust_database.utc(end)),
            (api_key, customer),
            use_writer=rust_database.read_from_writer(use_writer),
        )
        return rust_database.raw_rows(stored)

    async def request_first_token_time(
        self, model_group: str | None, start: datetime, *, use_writer: bool = False
    ) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.request_first_token_time(
            model_group, rust_database.utc(start), use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.raw_rows(stored)

    async def daily_first_token_time(
        self, model_group: str | None, start: datetime, end: datetime, *, use_writer: bool = False
    ) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.daily_first_token_time(
            model_group,
            rust_database.utc(start),
            rust_database.utc(end),
            use_writer=rust_database.read_from_writer(use_writer),
        )
        return rust_database.raw_rows(stored)

    async def count_filtered_logs(
        self,
        filters: SpendLogFilters,
        by_session: bool,
        limit: int,
        *,
        use_writer: bool = False,
    ) -> int:
        return await self._repository.count_filtered_logs(
            filters.predicates(),
            filters.scope(),
            (by_session, limit),
            use_writer=rust_database.read_from_writer(use_writer),
        )

    async def filtered_logs(
        self,
        filters: SpendLogFilters,
        order_by: str,
        descending: bool,
        take: int,
        skip: int,
        *,
        use_writer: bool = False,
    ) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.filtered_logs(
            filters.predicates(),
            filters.scope(),
            (order_by, descending, take, skip),
            use_writer=rust_database.read_from_writer(use_writer),
        )
        return rust_database.raw_rows(
            stored, timestamp_columns=("startTime", "endTime", "completionStartTime"), float_columns=("spend",)
        )

    async def filtered_log_sessions(
        self,
        filters: SpendLogFilters,
        order_by: str,
        descending: bool,
        take: int,
        skip: int,
        *,
        use_writer: bool = False,
    ) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.filtered_log_sessions(
            filters.predicates(),
            filters.scope(),
            (order_by, descending, take, skip),
            use_writer=rust_database.read_from_writer(use_writer),
        )
        return rust_database.raw_rows(
            stored, timestamp_columns=("startTime", "endTime", "completionStartTime"), float_columns=("spend",)
        )

    async def session_representatives(
        self,
        filters: SpendLogFilters,
        sessions: Sequence[str],
        keys: Sequence[str],
        *,
        use_writer: bool = False,
    ) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.session_representatives(
            filters.predicates(),
            filters.scope(),
            (list(sessions), list(keys)),
            use_writer=rust_database.read_from_writer(use_writer),
        )
        return rust_database.raw_rows(
            stored, timestamp_columns=("startTime", "endTime", "completionStartTime"), float_columns=("spend",)
        )

    async def scan_log_sessions(
        self,
        filters: SpendLogFilters,
        scan_limit: int | None,
        last_activity: str | None,
        session_key: str | None,
        api_key: str | None,
        descending: bool,
        take: int,
        skip: int,
        *,
        use_writer: bool = False,
    ) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.scan_log_sessions(
            filters.predicates(),
            filters.scope(),
            (scan_limit, last_activity, session_key, api_key),
            (descending, take, skip),
            use_writer=rust_database.read_from_writer(use_writer),
        )
        return rust_database.raw_rows(stored)
