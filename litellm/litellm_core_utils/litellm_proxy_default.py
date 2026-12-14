from typing import TYPE_CHECKING

import litellm
from litellm.secret_managers.main import get_secret_bool

if TYPE_CHECKING:
    from litellm.types.router import LiteLLM_Params


def should_use_litellm_proxy_by_default(litellm_params: "LiteLLM_Params | None" = None) -> bool:
    return (
        get_secret_bool("USE_LITELLM_PROXY") is True
        or bool(litellm_params and litellm_params.use_litellm_proxy is True)
        or litellm.use_litellm_proxy is True
    )
