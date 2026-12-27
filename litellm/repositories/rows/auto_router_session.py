from collections.abc import Mapping, Sequence
from datetime import datetime
from typing import TYPE_CHECKING, Final

from litellm.repositories import rust_database
from litellm.rust_bridge._rust import RustAutoRouterSessionRepository

if TYPE_CHECKING:
    from prisma.models import LiteLLM_AutoRouterSession


class AutoRouterSessionRowsRepository:
    def __init__(self, client: object) -> None:
        self._repository: Final = rust_database.connected_repository(RustAutoRouterSessionRepository, client)

    async def first_record_by_api_key_and_session_id_by_last_turn_at_desc(
        self, api_key: str, session_id: str, *, use_writer: bool = False
    ) -> "LiteLLM_AutoRouterSession | None":
        from prisma.models import LiteLLM_AutoRouterSession

        row: Final = await self._repository.first_record_by_api_key_and_session_id_by_last_turn_at_desc(
            api_key, session_id, use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.decode(LiteLLM_AutoRouterSession, row)

    async def record_turn(
        self,
        api_key: str,
        session_id: str,
        router_name: str,
        router_type: str,
        model: str,
        turn_at: str,
        total_tokens: int,
        spend: float,
        saved_spend: float,
        classifier_cost: float,
        covered: int,
        cache_hit: int,
        cache_ttl_seconds: int | None,
        cache_touched: int,
        tier: str | None,
        baseline_model: str | None,
        savings_estimated_turns: int,
        savings_estimated_actual_spend: float,
        savings_estimated_saved_spend: float,
        user_id: str,
        token_counts_recorded: int,
    ) -> int:
        return await self._repository.record_turn(
            (api_key, session_id, router_name, router_type, model, turn_at),
            (total_tokens, spend, saved_spend, classifier_cost),
            (covered, cache_hit, cache_ttl_seconds, cache_touched),
            (
                tier,
                baseline_model,
                savings_estimated_turns,
                savings_estimated_actual_spend,
                savings_estimated_saved_spend,
            ),
            (user_id, token_counts_recorded),
        )

    async def record_user_turn(
        self,
        api_key: str,
        session_id: str,
        router_name: str,
        router_type: str,
        model: str,
        turn_at: str,
        total_tokens: int,
        spend: float,
        saved_spend: float,
        classifier_cost: float,
        covered: int,
        cache_hit: int,
        cache_ttl_seconds: int | None,
        cache_touched: int,
        tier: str | None,
        baseline_model: str | None,
        savings_estimated_turns: int,
        savings_estimated_actual_spend: float,
        savings_estimated_saved_spend: float,
        user_id: str,
        token_counts_recorded: int,
    ) -> int:
        return await self._repository.record_user_turn(
            (api_key, session_id, router_name, router_type, model, turn_at),
            (total_tokens, spend, saved_spend, classifier_cost),
            (covered, cache_hit, cache_ttl_seconds, cache_touched),
            (
                tier,
                baseline_model,
                savings_estimated_turns,
                savings_estimated_actual_spend,
                savings_estimated_saved_spend,
            ),
            (user_id, token_counts_recorded),
        )

    async def benchmarks(
        self,
        start: datetime,
        end: datetime,
        api_key: str | None,
        user_id: str | None,
        first_day: str,
        last_day: str,
        *,
        use_writer: bool = False,
    ) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.benchmarks(
            (rust_database.utc(start), rust_database.utc(end)),
            (api_key, user_id),
            (first_day, last_day),
            use_writer=rust_database.read_from_writer(use_writer),
        )
        return rust_database.raw_rows(
            stored,
            float_columns=(
                "session_seconds",
                "spend",
                "saved_spend",
                "savings_estimated_actual_spend",
                "savings_estimated_saved_spend",
                "classifier_cost",
            ),
        )
