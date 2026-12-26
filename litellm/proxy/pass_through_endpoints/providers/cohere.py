import os
from typing import Final

from litellm.proxy.pass_through_endpoints.llm_provider_handlers.cohere_passthrough_logging_handler import (
    cohere_chat_bill,
    cohere_embed_bill,
)
from litellm.proxy.pass_through_endpoints.provider_bills import Reads
from litellm.proxy.pass_through_endpoints.provider_pass_through import (
    BuiltRequest,
    InBody,
    IncomingRequest,
    ProviderPassThrough,
    url_under,
)
from litellm.types.utils import LlmProviders


def _build(incoming: IncomingRequest) -> BuiltRequest:
    url: Final = url_under(os.getenv("COHERE_API_BASE") or "https://api.cohere.com", incoming.endpoint)
    return BuiltRequest(url=url, headers={"Authorization": f"Bearer {incoming.api_key}"}, stream="stream" in str(url))


COHERE: Final = ProviderPassThrough(
    provider=LlmProviders.COHERE,
    models=(InBody("model"),),
    build=_build,
    bills=(Reads(cohere_chat_bill, on=("/v2/chat",)), Reads(cohere_embed_bill, on=("/v1/embed", "/v2/embed"))),
)
