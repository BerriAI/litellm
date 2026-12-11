import time
from typing import Final

import litellm
from litellm.constants import DEFAULT_REPLICATE_GPU_PRICE_PER_SECOND


def get_replicate_completion_pricing(completion_response: dict, total_time: float = 0.0):
    # see https://replicate.com/pricing
    # for all litellm currently supported LLMs, almost all requests go to a100_80gb
    a100_80gb_price_per_second_public: Final = (
        DEFAULT_REPLICATE_GPU_PRICE_PER_SECOND  # assume all calls sent to A100 80GB for now
    )
    if total_time == 0.0:  # total_time is in ms
        # `completion_response` is a dict, so `created`/`ended` are unix timestamps in
        # seconds -- subtract them in seconds rather than routing the difference through
        # the millisecond conversion below, which under-billed this path by 1000x.
        start_time: Final = completion_response.get("created", time.time())
        end_time: Final = completion_response.get("ended", time.time())
        return a100_80gb_price_per_second_public * max(end_time - start_time, 0.0)

    return a100_80gb_price_per_second_public * total_time / 1000


def is_unmapped_replicate_model(model: str) -> bool:
    """A Replicate model with no cost map row is billed by how long the request ran."""
    return (model in litellm.replicate_models or "replicate" in model) and model not in litellm.model_cost
