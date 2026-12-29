from collections.abc import Mapping
from typing import Final

LITELLM_PROXY_REPORTED_COST_PARAM: Final = "_litellm_proxy_reported_cost"


def litellm_proxy_search_cost(optional_params: Mapping[str, object] | None) -> float:
    reported: Final = optional_params.get(LITELLM_PROXY_REPORTED_COST_PARAM) if optional_params is not None else None
    return reported if isinstance(reported, float) else 0.0
