from typing import Final

from litellm._logging import verbose_logger
from litellm.types.utils import ModelInfo
from litellm.utils import get_model_info


def cost_per_second(
    model: str, custom_llm_provider: str | None, duration: float = 0.0, row: ModelInfo | None = None
) -> tuple[float, float]:
    model_info: Final = (
        get_model_info(model=model, custom_llm_provider=custom_llm_provider or "openai") if row is None else row
    )
    output_cost_per_second: Final = model_info.get("output_cost_per_second")
    if output_cost_per_second is not None and output_cost_per_second > 0:
        verbose_logger.debug(
            "For model=%s - output_cost_per_second: %s; duration: %s",
            model,
            output_cost_per_second,
            duration,
        )
        return 0.0, output_cost_per_second * duration
    input_cost_per_second: Final = model_info.get("input_cost_per_second")
    if input_cost_per_second is not None:
        verbose_logger.debug(
            "For model=%s - input_cost_per_second: %s; duration: %s",
            model,
            input_cost_per_second,
            duration,
        )
        return input_cost_per_second * duration, 0.0
    return 0.0, 0.0
