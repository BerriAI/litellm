from typing import Final

from litellm.constants import PROVIDERS_WHOSE_MODEL_INFO_COMES_FROM_A_SERVER
from litellm.cost.shared.model_resolution import raw_cost_map_entry
from litellm.exceptions import ModelNotMappedError
from litellm.litellm_core_utils.model_cost_table import AliasedCostEntry

_PRICE_FIELD_MARKERS: Final = ("cost", "pricing")


def _is_price_field(field: str) -> bool:
    return any(marker in field for marker in _PRICE_FIELD_MARKERS)


def is_registered_without_a_price(model: str) -> bool:
    row: Final = raw_cost_map_entry(model)
    if not isinstance(row, AliasedCostEntry):
        return False
    supplied: Final = frozenset(field for field, value in row.items() if value is not None)
    return supplied <= row.registered_fields and not any(map(_is_price_field, supplied))


def raise_if_registered_without_a_price(model: str, custom_llm_provider: str) -> None:
    """Treat a model known only from ``register_model`` metadata, such as its mode, as unmapped when pricing it."""
    if custom_llm_provider in PROVIDERS_WHOSE_MODEL_INFO_COMES_FROM_A_SERVER:
        return
    if is_registered_without_a_price(model):
        raise ModelNotMappedError(
            f"model={model}, custom_llm_provider={custom_llm_provider} is registered without a price. "
            "Add `input_cost_per_token` and `output_cost_per_token` to its registration, set to 0 if it is free."
        )
