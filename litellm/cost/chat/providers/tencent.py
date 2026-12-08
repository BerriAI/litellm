from typing import Final
from urllib.parse import urlparse

from litellm.cost.shared.model_resolution import raw_cost_map_entry
from litellm.cost.shared.utils import generic_cost_per_token
from litellm.types.utils import Usage

_GUANGZHOU_HOSTS: Final = frozenset({"tokenhub.tencentcloudmaas.com", "tokenhub.tencentmaas.com"})


def regional_model_key(model: str, api_base: str | None) -> str:
    host: Final = urlparse(api_base).hostname if api_base else None
    guangzhou_key: Final = f"tencent/ap-guangzhou/{model}"
    if host in _GUANGZHOU_HOSTS and raw_cost_map_entry(guangzhou_key) is not None:
        return guangzhou_key
    return model


def cost_per_token(model: str, usage: Usage, api_base: str | None = None) -> tuple[float, float]:
    return generic_cost_per_token(model=regional_model_key(model, api_base), usage=usage, custom_llm_provider="tencent")
