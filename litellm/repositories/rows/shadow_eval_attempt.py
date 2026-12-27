from collections.abc import Sequence
from typing import TYPE_CHECKING, Final

from litellm.repositories import rust_database
from litellm.rust_bridge._rust import RustShadowEvalAttemptRepository

if TYPE_CHECKING:
    from prisma.models import LiteLLM_ShadowEvalAttempt


class ShadowEvalAttemptRowsRepository:
    async def first_record_by_job_id_in_and_outcome_by_created_at_desc(
        self, job_id_in: Sequence[str], outcome: str, *, use_writer: bool = False
    ) -> "LiteLLM_ShadowEvalAttempt | None":
        from prisma.models import LiteLLM_ShadowEvalAttempt

        row: Final = await rust_database.required_repository(
            RustShadowEvalAttemptRepository
        ).first_record_by_job_id_in_and_outcome_by_created_at_desc(list(job_id_in), outcome, use_writer=use_writer)
        return rust_database.decode(LiteLLM_ShadowEvalAttempt, row)
