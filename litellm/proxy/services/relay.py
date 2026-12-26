"""Decides, in order, whether a session's request to a service may go out, and logs what became of it."""

from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from typing import Final

import httpx
from fastapi import Request
from starlette.responses import Response

from litellm.proxy._types import UserAPIKeyAuth
from litellm.proxy.agent_sessions.errors import SessionRefusal, refusal_status
from litellm.proxy.agent_sessions.gate import AdmittedSession
from litellm.proxy.services.approvals import Approvals
from litellm.proxy.services.call_log import ServiceCall
from litellm.proxy.services.catalog import Service, base_url, given_service
from litellm.proxy.services.connections import connect_url
from litellm.proxy.services.keys import ServiceKeys
from litellm.proxy.services.outgoing import outgoing_call, requested_path
from litellm.proxy.services.paths import ServicePath
from litellm.proxy.services.placement import hide_session_tokens
from litellm.proxy.services.sending import send_call
from litellm.types.proxy.services import HttpService


@dataclass(frozen=True, slots=True)
class ServiceRelay:
    keys: ServiceKeys
    approvals: Approvals
    configured: Callable[[], Mapping[str, Service]]
    client: Callable[[], httpx.AsyncClient]
    log: Callable[[UserAPIKeyAuth, ServiceCall], Awaitable[None]]

    async def handle(
        self, request: Request, name: str, auth: UserAPIKeyAuth, session: AdmittedSession, key_header: str | None
    ) -> Response | SessionRefusal:
        started_at: Final = datetime.now(timezone.utc)
        path: Final = requested_path(request, name)
        answer: Final = await self._answer(request, name, path, session, key_header)
        refused: Final = isinstance(answer, SessionRefusal)
        shown: Final = hide_session_tokens(path.raw) if isinstance(path, ServicePath) else "(unclear path)"
        await self.log(
            auth,
            ServiceCall(
                service=name,
                request=f"{request.method} {shown}",
                outcome=f"refused, {answer.code}" if refused else str(answer.status_code),
                status_code=refusal_status(answer) if refused else answer.status_code,
                started_at=started_at,
            ),
        )
        return answer

    async def _answer(
        self,
        request: Request,
        name: str,
        path: ServicePath | SessionRefusal,
        session: AdmittedSession,
        key_header: str | None,
    ) -> Response | SessionRefusal:
        grant: Final = session.grant
        service: Final = given_service(session, self.configured(), name)
        if isinstance(service, SessionRefusal):
            return service
        definition: Final = service.definition
        if not isinstance(definition, HttpService):
            return SessionRefusal(
                "request_not_allowed",
                f"{name} is a database, not an HTTP API. A client connects over a WebSocket at {base_url(name)}/connect",
            )
        if isinstance(path, SessionRefusal):
            return path
        call: Final = await outgoing_call(
            request, definition, path, for_a_person=grant.user_id is not None, key_header=key_header
        )
        if isinstance(call, SessionRefusal):
            return call
        keys: Final = await self.keys.place(service, definition, grant.user_id)
        if isinstance(keys, SessionRefusal):
            connects: Final = keys.code == "credential_not_connected"
            return replace(keys, connect_url=connect_url(request, name)) if connects else keys
        if call.needs_approval:
            refusal: Final = await self.approvals.refusal(
                grant,
                service.service_id,
                method=call.method,
                url=f"{call.url}?{call.query}",
                headers=call.headers,
                body=call.body,
            )
            if refusal is not None:
                return refusal
        return await send_call(self.client(), call, keys)
