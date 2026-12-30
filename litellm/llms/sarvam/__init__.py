from typing import Final

import httpx

from litellm.exceptions import BadRequestError
from litellm.litellm_core_utils.core_helpers import as_str_mapping


def speech_api_base(model: str, base: str | None, key: str | None, proxy_request: object) -> str | None:
    if not base:
        return None
    url: Final = httpx.URL(base)
    if url.scheme == "https" and url.host == "api.sarvam.ai" and url.port is None:
        return base
    request: Final = as_str_mapping(proxy_request)
    body: Final = as_str_mapping(request.get("body")) if request else None
    supplied: Final = proxy_request is None or (body is not None and body.get("api_key") == key)
    if url.scheme == "https" and key and supplied:
        return base
    raise BadRequestError(
        message="A custom Sarvam speech endpoint requires HTTPS and a caller-supplied API key.",
        model=model,
        llm_provider="sarvam",
    )
