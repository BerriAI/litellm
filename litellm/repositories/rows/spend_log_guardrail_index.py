from collections.abc import Mapping, Sequence
from datetime import datetime
from typing import TYPE_CHECKING, Final

from litellm.repositories import rust_database
from litellm.repositories.row_values import encode_records
from litellm.rust_bridge._rust import RustSpendLogGuardrailIndexRepository

if TYPE_CHECKING:
    from prisma.models import LiteLLM_SpendLogGuardrailIndex


class SpendLogGuardrailIndexRowsRepository:
    def __init__(self, client: object) -> None:
        self._repository: Final = rust_database.connected_repository(RustSpendLogGuardrailIndexRepository, client)

    async def usage_logs(
        self,
        guardrail_ids: Sequence[str] | None,
        policy_id: str | None,
        start: datetime | None,
        end: datetime | None,
        take: int,
        skip: int,
        *,
        use_writer: bool = False,
    ) -> "Sequence[LiteLLM_SpendLogGuardrailIndex]":
        from prisma.models import LiteLLM_SpendLogGuardrailIndex

        stored: Final = await self._repository.usage_logs(
            list(guardrail_ids) if guardrail_ids is not None else None,
            policy_id,
            (
                rust_database.utc_instant(start) if start is not None else None,
                rust_database.utc_instant(end) if end is not None else None,
            ),
            (take, skip),
            use_writer=rust_database.read_from_writer(use_writer),
        )
        return [LiteLLM_SpendLogGuardrailIndex.model_validate_json(row) for row in stored]

    async def usage_action_page(
        self,
        guardrail_ids: Sequence[str] | None,
        policy_id: str | None,
        start: datetime | None,
        end: datetime | None,
        action: str,
        take: int,
        skip: int,
        *,
        use_writer: bool = False,
    ) -> tuple[Sequence[tuple[str, str]], int]:
        return await self._repository.usage_action_page(
            list(guardrail_ids) if guardrail_ids is not None else None,
            policy_id,
            (
                rust_database.utc_instant(start) if start is not None else None,
                rust_database.utc_instant(end) if end is not None else None,
            ),
            (action, take, skip),
            use_writer=rust_database.read_from_writer(use_writer),
        )

    async def usage_log_count(
        self,
        guardrail_ids: Sequence[str] | None,
        policy_id: str | None,
        start: datetime | None,
        end: datetime | None,
        *,
        use_writer: bool = False,
    ) -> int:
        return await self._repository.usage_log_count(
            list(guardrail_ids) if guardrail_ids is not None else None,
            policy_id,
            rust_database.utc_instant(start) if start is not None else None,
            rust_database.utc_instant(end) if end is not None else None,
            use_writer=rust_database.read_from_writer(use_writer),
        )

    async def index_guardrails(self, rows: Sequence[Mapping[str, object]]) -> int:
        return await self._repository.index_guardrails(
            encode_records(rows, ("request_id", "guardrail_id", "policy_id", "start_time"))
        )
