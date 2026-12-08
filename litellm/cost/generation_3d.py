from typing import Final

from litellm.cost.shared.model_resolution import raw_cost_map_entry
from litellm.litellm_core_utils.core_helpers import finite_cost
from litellm.types.generation_3d import Generation3D


def generation_3d_output_rate(model: str, deployment_output_rate: object = None) -> float | None:
    configured: Final = finite_cost(deployment_output_rate)
    if configured is not None and configured >= 0:
        return configured
    row: Final = raw_cost_map_entry(model)
    rate: Final = finite_cost(row.get("output_cost_per_token")) if row else None
    return rate if rate is not None and rate >= 0 else None


def generation_3d_cost(result: Generation3D, call_type: str, deployment_output_rate: object = None) -> float | None:
    if (
        call_type not in ("aget_3d_generation", "aget_3d_generation_content")
        or result.status != "completed"
        or result.usage is None
    ):
        return 0.0
    rate: Final = generation_3d_output_rate(result.model, deployment_output_rate)
    return result.usage.completion_tokens * rate if rate is not None else None
