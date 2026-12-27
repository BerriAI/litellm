from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Final

from litellm.repositories import rust_database
from litellm.repositories.row_values import encode_fields
from litellm.rust_bridge._rust import RustShadowEvalAttemptRepository

if TYPE_CHECKING:
    from prisma.models import LiteLLM_ShadowEvalAttempt


class ShadowEvalAttemptRowsRepository:
    def __init__(self, client: object) -> None:
        self._repository: Final = rust_database.connected_repository(RustShadowEvalAttemptRepository, client)

    async def first_record_by_job_id_in_and_outcome_by_created_at_desc(
        self, job_id_in: Sequence[str], outcome: str, *, use_writer: bool = False
    ) -> "LiteLLM_ShadowEvalAttempt | None":
        from prisma.models import LiteLLM_ShadowEvalAttempt

        row: Final = await self._repository.first_record_by_job_id_in_and_outcome_by_created_at_desc(
            list(job_id_in), outcome, use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.decode(LiteLLM_ShadowEvalAttempt, row)

    async def attempts_by_job(self, jobs: Sequence[str], *, use_writer: bool = False) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.attempts_by_job(
            list(jobs), use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.raw_rows(stored)

    async def record_attempt(self, values: Mapping[str, object]) -> "LiteLLM_ShadowEvalAttempt":
        from prisma.models import LiteLLM_ShadowEvalAttempt

        stored: Final = await self._repository.record_attempt(
            encode_fields(
                values,
                (
                    "job_id",
                    "request_id",
                    "outcome",
                    "router_name",
                    "tier",
                    "real_model",
                    "shadow_model",
                    "confidence",
                    "judge_cost",
                    "shadow_cost",
                    "real_cost",
                    "real_classifier_cost",
                    "shadow_classifier_cost",
                    "real_cache_hit",
                    "real_grade",
                    "shadow_grade",
                    "error",
                ),
            )
        )
        return LiteLLM_ShadowEvalAttempt.model_validate_json(stored)

    async def attempt_counts(
        self, job_ids: Sequence[str], *, use_writer: bool = False
    ) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.attempt_counts(
            list(job_ids), use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.raw_rows(stored, float_columns=("spend",))

    async def attempts_by_tier(
        self, job_ids: Sequence[str], *, use_writer: bool = False
    ) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.attempts_by_tier(
            list(job_ids), use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.raw_rows(stored, float_columns=("avg_confidence", "real_spend", "shadow_spend"))

    async def attempts_by_model(
        self, job_ids: Sequence[str], *, use_writer: bool = False
    ) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.attempts_by_model(
            list(job_ids), use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.raw_rows(stored, float_columns=("avg_confidence", "real_spend", "shadow_spend"))

    async def attempts_by_leg(
        self, job_ids: Sequence[str], *, use_writer: bool = False
    ) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.attempts_by_leg(
            list(job_ids), use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.raw_rows(stored, float_columns=("avg_confidence", "real_spend", "shadow_spend"))

    async def attempts_by_router(
        self, job_ids: Sequence[str], *, use_writer: bool = False
    ) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.attempts_by_router(
            list(job_ids), use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.raw_rows(stored, float_columns=("avg_confidence", "real_spend", "shadow_spend"))

    async def attempt_totals(
        self, job_ids: Sequence[str], *, use_writer: bool = False
    ) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.attempt_totals(
            list(job_ids), use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.raw_rows(stored, float_columns=("judge_spend",))

    async def rubric_grade_counts(
        self, job_ids: Sequence[str], *, use_writer: bool = False
    ) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.rubric_grade_counts(
            list(job_ids), use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.raw_rows(stored)
