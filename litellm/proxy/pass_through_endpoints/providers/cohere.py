import os
from typing import Final

from litellm.proxy.pass_through_endpoints.provider_pass_through import (
    BuiltRequest,
    InBody,
    ProviderPassThrough,
    url_under,
)
from litellm.types.utils import LlmProviders


def _build(endpoint: str, api_key: str | None) -> BuiltRequest:
    url: Final = url_under(os.getenv("COHERE_API_BASE") or "https://api.cohere.com", endpoint)
    return BuiltRequest(url=url, headers={"Authorization": f"Bearer {api_key}"}, stream="stream" in str(url))


COHERE: Final = ProviderPassThrough(provider=LlmProviders.COHERE, models=(InBody("model"),), build=_build)
