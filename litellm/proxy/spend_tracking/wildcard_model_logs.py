from collections.abc import Sequence
from typing import TYPE_CHECKING, Final

from pydantic import BaseModel, ConfigDict, TypeAdapter

from litellm.constants import UNKNOWN_MODEL_SPEND_LOG_MODEL
from litellm.proxy.utils import query_raw_within_statement_timeout

if TYPE_CHECKING:
    from litellm.proxy.utils import PrismaClient
    from litellm.router_api import RouterRegistry

MODEL_COUNT_LOG_LIMIT: Final = 10_000


class ResolvedModelCount(BaseModel):
    model_config = ConfigDict(frozen=True)

    model: str
    request_count: int


_MODEL_COUNTS: Final = TypeAdapter(tuple[ResolvedModelCount, ...])


class ResolvedModelCounts(BaseModel):
    model_config = ConfigDict(frozen=True)

    models: tuple[ResolvedModelCount, ...]
    is_capped: bool
    log_limit: int


async def resolved_model_counts(
    prisma_client: "PrismaClient", conditions: Sequence[str], params: Sequence[object]
) -> ResolvedModelCounts:
    where_clause: Final = " AND ".join(conditions)
    query: Final = f"""
        SELECT model, COUNT(*)::int AS request_count
        FROM (
            SELECT model
            FROM "LiteLLM_SpendLogs"
            WHERE {where_clause} AND model NOT IN ('', ${len(params) + 1}) AND strpos(model, '*') = 0
            ORDER BY "startTime" DESC, request_id DESC
            LIMIT {MODEL_COUNT_LOG_LIMIT}
        ) AS recent
        GROUP BY model
        ORDER BY request_count DESC, model
    """
    rows: Final = _MODEL_COUNTS.validate_python(
        await query_raw_within_statement_timeout(prisma_client, query, *params, UNKNOWN_MODEL_SPEND_LOG_MODEL)
    )
    return ResolvedModelCounts(
        models=rows,
        is_capped=sum(row.request_count for row in rows) == MODEL_COUNT_LOG_LIMIT,
        log_limit=MODEL_COUNT_LOG_LIMIT,
    )


def wildcard_deployment_name(registry: "RouterRegistry", model_id: object, team_id: object) -> str | None:
    if not isinstance(model_id, str) or not model_id:
        return None
    deployment: Final = registry.deployment(model_id)
    if deployment is None:
        return None
    deployment_team: Final = deployment.model_info.team_id
    if deployment_team is not None and deployment_team != team_id:
        return None
    name: Final = deployment.model_info.team_public_model_name or deployment.model_name
    return name if "*" in name else None
