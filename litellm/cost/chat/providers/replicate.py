import time
from collections.abc import Collection
from typing import Final

from litellm.constants import DEFAULT_REPLICATE_GPU_PRICE_PER_SECOND


def is_priced_by_replicate_run_time(model: str, replicate_models: Collection[str], cost_map: Collection[str]) -> bool:
    return (model in replicate_models or "replicate" in model) and model not in cost_map


def get_replicate_completion_pricing(completion_response: dict, total_time: float = 0.0):
    # see https://replicate.com/pricing
    # for all litellm currently supported LLMs, almost all requests go to a100_80gb
    a100_80gb_price_per_second_public: Final = (
        DEFAULT_REPLICATE_GPU_PRICE_PER_SECOND  # assume all calls sent to A100 80GB for now
    )
    if total_time == 0.0:  # total time is in ms
        start_time: Final = completion_response.get("created", time.time())
        end_time: Final = getattr(completion_response, "ended", time.time())
        total_time = end_time - start_time

    return a100_80gb_price_per_second_public * total_time / 1000
