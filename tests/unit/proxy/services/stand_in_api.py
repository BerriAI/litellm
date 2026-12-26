"""An API behind LiteLLM that keeps what it received, and a session token to call it with."""

from collections.abc import AsyncIterator, Mapping, Sequence
from typing import Final

import httpx

from litellm.proxy._types import UserAPIKeyAuth
from litellm.proxy.services.approvals import Approvals
from litellm.proxy.services.call_log import ServiceCall
from litellm.proxy.services.catalog import parse_config_services
from litellm.proxy.services.connections import PersonalKeys
from litellm.proxy.services.keys import ServiceKeys, SharedKeys
from litellm.proxy.services.relay import ServiceRelay
from litellm.proxy.services.runtime import open_postgres_tunnel
from litellm.proxy.services.sources import KeySource
from litellm.proxy.services.tunnel import ServiceTunnels
from litellm.repositories.agent_approval_repository import AgentApprovalRepository
from litellm.repositories.service_connection_repository import ServiceConnectionRepository
from tests._master_key import MASTER_KEY
from tests.unit.proxy.agent_sessions.running_proxy import TOKEN, Proxy

KEY: Final = "-".join(("stored", "secret", "a1b2c3"))
HEADER: Final = {"in": "header", "name": "Authorization", "prefix": "Bearer", "ref": "agent/key"}
EVERYTHING: Final = [{"methods": ["GET", "HEAD", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"], "paths": ["/*"]}]


class Chunks(httpx.AsyncByteStream):
    def __init__(self, chunks: Sequence[bytes]) -> None:
        self.chunks: Final = chunks

    async def __aiter__(self) -> AsyncIterator[bytes]:
        for chunk in self.chunks:
            yield chunk


class Api:
    """The API behind LiteLLM, reached through a real httpx client."""

    def __init__(self) -> None:
        self.received: list[httpx.Request] = []
        self.reply = httpx.Response(200, json={"ok": True})
        self.failure: Exception | None = None
        self.secret: str | None = KEY
        self.logged: list[tuple[UserAPIKeyAuth, ServiceCall]] = []
        self.services: list[Mapping[str, object]] = []
        self.http: Final = httpx.AsyncClient(transport=httpx.MockTransport(self._answer))

    async def _answer(self, request: httpx.Request) -> httpx.Response:
        self.received.append(request)
        if self.failure is not None:
            raise self.failure
        return httpx.Response(self.reply.status_code, headers=self.reply.headers.raw, stream=self.reply.stream)

    async def _read_secret(self, ref: str) -> str | None:
        return self.secret

    async def _log(self, auth: UserAPIKeyAuth, call: ServiceCall) -> None:
        self.logged.append((auth, call))

    def relay(self) -> ServiceRelay:
        return ServiceRelay(
            keys=ServiceKeys(
                SharedKeys({"default": KeySource(self._read_secret, ("agent/",))}.get),
                PersonalKeys(ServiceConnectionRepository()).find,
            ),
            approvals=Approvals(AgentApprovalRepository(), lambda: MASTER_KEY),
            configured=lambda: parse_config_services(self.services),
            client=lambda: self.http,
            log=self._log,
        )

    def tunnels(self) -> ServiceTunnels:
        return ServiceTunnels(
            keys=SharedKeys({"default": KeySource(self._read_secret, ("agent/",))}.get),
            configured=lambda: parse_config_services(self.services),
            open_tunnel=open_postgres_tunnel,
            log=self._log,
            recheck_seconds=0.05,
        )

    @property
    def sent(self) -> httpx.Request:
        return self.received[-1]

    @property
    def outcomes(self) -> list[tuple[str, str]]:
        return [(call.request, call.outcome) for _, call in self.logged]


def grants(proxy: Proxy, **names: Sequence[str]) -> None:
    proxy.session.standing = {
        **proxy.session.standing,
        **{f"{party}_services": list(given) for party, given in names.items()},
    }


async def send(proxy: Proxy, method: str, path: str, **sent: object) -> httpx.Response:
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=proxy.app), base_url="http://proxy") as client:
        headers: Final = [("Authorization", f"Bearer {TOKEN}"), *sent.pop("headers", ())]
        return await client.send(client.build_request(method, path, headers=headers, **sent))
