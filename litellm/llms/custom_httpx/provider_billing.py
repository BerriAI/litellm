"""The HTTP client every provider billing reader shares."""

from collections.abc import Awaitable, Callable, Mapping
from typing import Final, TypeAlias

import httpx

from litellm.constants import PROVIDER_BILLING_TIMEOUT_SECONDS
from litellm.exceptions import Timeout
from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler, get_async_httpx_client
from litellm.types.llms.custom_http import httpxSpecialProvider

# AsyncHTTPHandler turns an httpx timeout into litellm.Timeout, so a reader must treat both as an unreachable bill.
PROVIDER_BILLING_TRANSPORT_ERRORS: Final = (httpx.HTTPError, Timeout)


def provider_billing_client() -> AsyncHTTPHandler:
    return get_async_httpx_client(llm_provider=httpxSpecialProvider.ProviderBilling)


BillingHttpPostJson: TypeAlias = Callable[[str, Mapping[str, object], Mapping[str, str]], Awaitable[httpx.Response]]


async def provider_billing_post_json(
    url: str, body: Mapping[str, object], headers: Mapping[str, str]
) -> httpx.Response:
    client: Final = provider_billing_client()
    return await client.post(url, json=dict(body), headers=dict(headers), timeout=PROVIDER_BILLING_TIMEOUT_SECONDS)
