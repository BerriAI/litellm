from collections.abc import Mapping, Sequence
from datetime import datetime
from typing import TYPE_CHECKING, Final

from litellm.repositories import rust_database
from litellm.repositories.row_values import encode_fields
from litellm.repositories.rust_database import utc
from litellm.rust_bridge._rust import RustShadowEvalJobRepository

if TYPE_CHECKING:
    from prisma.models import LiteLLM_ShadowEvalJob


class ShadowEvalJobRowsRepository:
    def __init__(self, client: object) -> None:
        self._repository: Final = rust_database.connected_repository(RustShadowEvalJobRepository, client)

    async def records_by_stopped_at_null_and_ends_at_gt(
        self, ends_at_gt: datetime, *, use_writer: bool = False
    ) -> Sequence["LiteLLM_ShadowEvalJob"]:
        from prisma.models import LiteLLM_ShadowEvalJob

        rows: Final = await self._repository.records_by_stopped_at_null_and_ends_at_gt(
            utc(ends_at_gt), use_writer=rust_database.read_from_writer(use_writer)
        )
        return [LiteLLM_ShadowEvalJob.model_validate_json(row) for row in rows]

    async def records_by_group_id(
        self, group_id: str, *, use_writer: bool = False
    ) -> Sequence["LiteLLM_ShadowEvalJob"]:
        from prisma.models import LiteLLM_ShadowEvalJob

        rows: Final = await self._repository.records_by_group_id(
            group_id, use_writer=rust_database.read_from_writer(use_writer)
        )
        return [LiteLLM_ShadowEvalJob.model_validate_json(row) for row in rows]

    async def release_expired_claims(self, target_ids: Sequence[str], target_type: str) -> int:
        return await self._repository.release_expired_claims(list(target_ids), target_type)

    async def active_claims(
        self,
        direction: str,
        keys: Sequence[str],
        teams: Sequence[str],
        users: Sequence[str],
        *,
        use_writer: bool = False,
    ) -> "Sequence[LiteLLM_ShadowEvalJob]":
        from prisma.models import LiteLLM_ShadowEvalJob

        stored: Final = await self._repository.active_claims(
            direction, list(keys), list(teams), list(users), use_writer=rust_database.read_from_writer(use_writer)
        )
        return [LiteLLM_ShadowEvalJob.model_validate_json(row) for row in stored]

    async def claim_legs(self, legs: Sequence[Mapping[str, object]]) -> int:
        return await self._repository.claim_legs(
            "["
            + ",".join(
                encode_fields(
                    leg,
                    (
                        "id",
                        "group_id",
                        "target_type",
                        "target_id",
                        "router_name",
                        "router_names",
                        "models",
                        "direction",
                        "baseline_model",
                        "skip_same_model",
                        "judge_model",
                        "shadow_percentage",
                        "max_turns",
                        "max_budget",
                        "created_at",
                        "created_by",
                        "ends_at",
                        "rubric",
                        "rubric_version",
                    ),
                )
                for leg in legs
            )
            + "]"
        )

    async def seed_funnel(self, job_ids: Sequence[str]) -> int:
        return await self._repository.seed_funnel(list(job_ids))

    async def funnel_totals(
        self, job_ids: Sequence[str], *, use_writer: bool = False
    ) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.funnel_totals(
            list(job_ids), use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.raw_rows(stored)

    async def jobs_by_target(
        self, take: int, target_type: str, target_id: str, *, use_writer: bool = False
    ) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.jobs_by_target(
            take, target_type, target_id, use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.raw_rows(
            stored,
            timestamp_columns=("created_at", "ends_at", "stopped_at"),
            float_columns=("shadow_percentage", "max_budget"),
        )

    async def latest_jobs(self, take: int, *, use_writer: bool = False) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.latest_jobs(take, use_writer=rust_database.read_from_writer(use_writer))
        return rust_database.raw_rows(
            stored,
            timestamp_columns=("created_at", "ends_at", "stopped_at"),
            float_columns=("shadow_percentage", "max_budget"),
        )

    async def stop_job(self, job_id: str, operator: str, stopped_at: datetime) -> int:
        return await self._repository.stop_job(job_id, operator, rust_database.utc_instant(stopped_at))
