"""The HTTP client every provider billing reader shares."""

from typing import Final

import httpx2 as httpx

from litellm.exceptions import Timeout
from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler, get_async_httpx_client
from litellm.types.llms.custom_http import httpxSpecialProvider

# AsyncHTTPHandler turns an httpx timeout into litellm.Timeout, so a reader must treat both as an unreachable bill.
PROVIDER_BILLING_TRANSPORT_ERRORS: Final = (httpx.HTTPError, Timeout)


def provider_billing_client() -> AsyncHTTPHandler:
    return get_async_httpx_client(llm_provider=httpxSpecialProvider.ProviderBilling)
