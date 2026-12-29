from typing import Final

import litellm
from litellm.constants import DEFAULT_REPLICATE_GPU_PRICE_PER_SECOND
from litellm.rust_bridge._rust import provider_tool_fee


def get_replicate_completion_pricing(completion_response: dict[str, float], total_time: float = 0.0) -> float:
    ended: Final = None if total_time != 0.0 else completion_response.get("ended")
    return provider_tool_fee(
        {
            "fee": "replicate_runtime",
            "per_second": DEFAULT_REPLICATE_GPU_PRICE_PER_SECOND,
            "total_time_ms": total_time,
            "runtime_seconds": 0.0 if ended is None else ended - completion_response.get("created", ended),
        }
    )


def is_unmapped_replicate_model(model: str) -> bool:
    """A Replicate model with no cost map row is billed by how long the request ran."""
    return (model in litellm.replicate_models or "replicate" in model) and model not in litellm.model_cost
