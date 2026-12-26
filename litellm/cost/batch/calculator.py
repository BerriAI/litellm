from typing import Final

import litellm
from litellm import verbose_logger
from litellm.cost.shared.batch_rates import own_batch_rates
from litellm.cost.shared.rust_routes import rust_token_kind_cost
from litellm.types.utils import ModelInfo, Usage


def batch_cost_calculator(
    usage: Usage,
    model: str,
    custom_llm_provider: str | None = None,
    model_info: ModelInfo | None = None,
    data_residency: str | None = None,
    *,
    vertex_location: str | None = None,
) -> tuple[float, float]:
    """
    Calculate the cost of a batch job.

    Args:
        model_info: Optional deployment-level model info containing custom
            batch pricing (e.g. input_cost_per_token_batches). When provided,
            skips the global litellm.get_model_info() lookup so that
            deployment-specific pricing is used.
    """

    _, custom_llm_provider, _, _ = litellm.get_llm_provider(model=model, custom_llm_provider=custom_llm_provider)

    verbose_logger.debug(
        "Calculating batch cost per token. model=%s, custom_llm_provider=%s",
        model,
        custom_llm_provider,
    )

    if model_info is None and custom_llm_provider:
        rust_cost: Final = rust_token_kind_cost(
            "batch_line",
            model,
            custom_llm_provider,
            usage,
            data_residency=data_residency,
            vertex_location=vertex_location,
        )
        if rust_cost is not None:
            return rust_cost

    if model_info is None:
        try:
            model_info = litellm.utils.get_model_info_for_call(model, custom_llm_provider, None, None)
        except Exception:
            model_info = None
    elif not any(
        model_info.get(k) is not None
        for k in (
            "input_cost_per_token_batches",
            "input_cost_per_token",
            "output_cost_per_token_batches",
            "output_cost_per_token",
        )
    ):
        deployment_info: Final = model_info
        try:
            global_info: Final = litellm.utils.get_model_info_for_call(model, custom_llm_provider, None, None)
            if global_info:
                model_info = {
                    **global_info,
                    **{field: rate.rate for field, rate in own_batch_rates(deployment_info, global_info).items()},
                    **{key: value for key, value in deployment_info.items() if value is not None},
                }
        except Exception:
            pass

    if not model_info:
        return 0.0, 0.0

    return rust_token_kind_cost(
        "batch_line",
        model,
        custom_llm_provider or "",
        usage,
        data_residency=data_residency,
        vertex_location=vertex_location,
        row=model_info,
    ) or (0.0, 0.0)
