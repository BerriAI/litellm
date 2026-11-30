"""The HTTP client every provider billing reader shares."""

from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler, get_async_httpx_client
from litellm.types.llms.custom_http import httpxSpecialProvider


def provider_billing_client() -> AsyncHTTPHandler:
    return get_async_httpx_client(llm_provider=httpxSpecialProvider.ProviderBilling)
