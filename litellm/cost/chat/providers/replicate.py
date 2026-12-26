from typing import Final

import litellm
from litellm.constants import DEFAULT_REPLICATE_GPU_PRICE_PER_SECOND


def get_replicate_completion_pricing(completion_response: dict[str, float], total_time: float = 0.0) -> float:
    # see https://replicate.com/pricing
    # for all litellm currently supported LLMs, almost all requests go to a100_80gb
    a100_80gb_price_per_second_public: Final = (
        DEFAULT_REPLICATE_GPU_PRICE_PER_SECOND  # assume all calls sent to A100 80GB for now
    )
    if total_time != 0.0:
        return a100_80gb_price_per_second_public * total_time / 1000
    ended: Final = completion_response.get("ended")
    runtime_seconds: Final = 0.0 if ended is None else max(0.0, ended - completion_response.get("created", ended))
    return a100_80gb_price_per_second_public * runtime_seconds


def is_unmapped_replicate_model(model: str) -> bool:
    """A Replicate model with no cost map row is billed by how long the request ran."""
    return (model in litellm.replicate_models or "replicate" in model) and model not in litellm.model_cost
