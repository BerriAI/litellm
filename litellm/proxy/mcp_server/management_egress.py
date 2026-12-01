import asyncio
from typing import Final
from urllib.parse import urlsplit

import httpx2

import litellm
from litellm.litellm_core_utils.url_utils import SSRFError, is_url_destination_allowed_by_host, validate_url

DELEGATED_EGRESS_KEY: Final = "management_delegated_egress"


async def resolve_management_destination(url: str, *, allow_query: bool = False) -> tuple[str, str]:
    parts: Final = urlsplit(url)
    if parts.fragment or not is_url_destination_allowed_by_host(url, litellm.provider_url_destination_allowed_hosts):
        raise SSRFError("MCP destination is not approved")
    if parts.query and not allow_query:
        raise SSRFError("MCP destination is not approved")
    async with asyncio.timeout(2):
        return await asyncio.to_thread(validate_url, url, pin_https=True)


class ManagementEgressTransport(httpx2.AsyncHTTPTransport):
    def __init__(self, url: str) -> None:
        super().__init__(trust_env=False)
        self._origin = httpx2.URL(url)

    async def handle_async_request(self, request: httpx2.Request) -> httpx2.Response:
        origin: Final = self._origin
        target: Final = request.url
        if (target.scheme, target.host, target.port) != (origin.scheme, origin.host, origin.port):
            raise httpx2.TransportError("MCP destination changed origin")
        try:
            pinned_url, host_header = await resolve_management_destination(str(target), allow_query=True)
        except (SSRFError, ValueError, TimeoutError) as exc:
            raise httpx2.TransportError("MCP destination is not approved") from exc
        pinned: Final = httpx2.Request(
            request.method,
            pinned_url,
            headers={**request.headers, "host": host_header},
            stream=request.stream,
            extensions={**request.extensions, "sni_hostname": target.host},
        )
        response: Final = await super().handle_async_request(pinned)
        if response.is_redirect:
            await response.aclose()
            raise httpx2.TransportError("MCP management redirects are not allowed")
        return response
