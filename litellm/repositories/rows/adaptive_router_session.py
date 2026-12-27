from collections.abc import Mapping
from typing import TYPE_CHECKING, Final

from litellm.repositories import rust_database
from litellm.repositories.row_values import encode_fields
from litellm.rust_bridge._rust import RustAdaptiveRouterSessionRepository

if TYPE_CHECKING:
    from prisma.models import LiteLLM_AdaptiveRouterSession


class AdaptiveRouterSessionRowsRepository:
    def __init__(self, client: object) -> None:
        self._repository: Final = rust_database.connected_repository(RustAdaptiveRouterSessionRepository, client)

    async def record_session_counters(
        self, insert_values: Mapping[str, object], changes: Mapping[str, object]
    ) -> "LiteLLM_AdaptiveRouterSession":
        from prisma.models import LiteLLM_AdaptiveRouterSession

        stored: Final = await self._repository.record_session_counters(
            encode_fields(
                insert_values,
                (
                    "session_id",
                    "router_name",
                    "model_name",
                    "classified_type",
                    "misalignment_count",
                    "stagnation_count",
                    "disengagement_count",
                    "satisfaction_count",
                    "failure_count",
                    "loop_count",
                    "exhaustion_count",
                    "last_user_content",
                    "last_assistant_content",
                    "tool_call_history",
                    "pending_tool_calls",
                    "turn_count",
                    "last_processed_turn",
                    "clean_credit_awarded",
                    "terminal_status",
                    "last_activity_at",
                ),
                ("tool_call_history", "pending_tool_calls"),
            ),
            encode_fields(
                changes,
                (
                    "classified_type",
                    "misalignment_count",
                    "stagnation_count",
                    "disengagement_count",
                    "satisfaction_count",
                    "failure_count",
                    "loop_count",
                    "exhaustion_count",
                    "last_user_content",
                    "last_assistant_content",
                    "tool_call_history",
                    "pending_tool_calls",
                    "turn_count",
                    "last_processed_turn",
                    "clean_credit_awarded",
                    "terminal_status",
                    "last_activity_at",
                ),
                ("tool_call_history", "pending_tool_calls"),
            ),
        )
        return LiteLLM_AdaptiveRouterSession.model_validate_json(stored)
