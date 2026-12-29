"""
For calculating cost of fireworks ai serverless inference models.
"""

from typing import Final

from litellm.constants import (
    FIREWORKS_AI_4_B,
    FIREWORKS_AI_16_B,
    FIREWORKS_AI_56_B_MOE,
    FIREWORKS_AI_176_B_MOE,
)
from litellm.types.utils import ModelInfo
from litellm.utils import get_model_info


# Extract the number of billion parameters from the model name
# only used for together_computer LLMs
def get_base_model_for_pricing(model_name: str) -> str:
    """
    Helper function for calculating together ai pricing.

    Returns:
    - str: model pricing category if mapped else received model name
    """
    import re

    model_name = model_name.lower()

    # Check for MoE models in the form <number>x<number>b
    moe_match: Final = re.search(r"(\d+)x(\d+)b", model_name)
    if moe_match:
        total_billion: Final = int(moe_match.group(1)) * int(moe_match.group(2))
        if total_billion <= FIREWORKS_AI_56_B_MOE:
            return "fireworks-ai-moe-up-to-56b"
        elif total_billion <= FIREWORKS_AI_176_B_MOE:
            return "fireworks-ai-56b-to-176b"

    # Check for standard models in the form <number>b, where Fireworks writes 1.5b as 1p5b
    re_params_match: Final = re.search(r"(\d+(?:p\d+)?)b", model_name)
    if re_params_match is not None:
        params_billion: Final = float(re_params_match.group(1).replace("p", "."))

        # Determine the category based on the number of parameters
        if params_billion <= FIREWORKS_AI_4_B:
            return "fireworks-ai-up-to-4b"
        elif params_billion <= FIREWORKS_AI_16_B:
            return "fireworks-ai-4.1b-to-16b"
        elif params_billion > FIREWORKS_AI_16_B:
            return "fireworks-ai-above-16b"

    # If no matches, return the original model_name
    return "fireworks-ai-default"


def unlisted_model_row(model: str) -> ModelInfo | None:
    """The row a model Rust finds no Fireworks AI row for is billed on: the row its short name resolves to, else
    the row another provider lists it under, else its size tier row. None for a model with no row at all."""
    for name, provider in (
        (model, "fireworks_ai"),
        (model.removeprefix("fireworks_ai/"), None),
        (get_base_model_for_pricing(model_name=model), "fireworks_ai"),
    ):
        try:
            return get_model_info(model=name, custom_llm_provider=provider)
        except Exception:  # noqa: BLE001, S112  # the next name is tried when the cost map lacks this one
            continue
    return None
