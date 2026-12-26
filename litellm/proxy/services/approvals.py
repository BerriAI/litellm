"""Asks a person before a risky call, and lets that one exact request through once when they agree.

LiteLLM keeps only a keyed hash of the request. The platform shows the person what is asked and reports the answer."""

import asyncio
import hashlib
import hmac
import json
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from datetime import timedelta
from typing import Final

from litellm._logging import verbose_proxy_logger
from litellm.proxy.agent_sessions.errors import SessionRefusal
from litellm.proxy.services.placement import RawHeaders
from litellm.repositories.agent_approval_repository import AgentApprovalRepository
from litellm.types.proxy.agent_sessions import AgentSessionGrant

APPROVAL_LASTS: Final = timedelta(minutes=15)
QUESTION_WAITS: Final = timedelta(hours=24)
_CLAIM_SECONDS: Final = 5.0

# Headers that change between two tries of one request and never what it asks for
_CHANGING_HEADERS: Final = frozenset(
    (
        b"accept-encoding",
        b"baggage",
        b"content-length",
        b"date",
        b"host",
        b"traceparent",
        b"tracestate",
        b"user-agent",
        b"x-request-id",
    )
)

NOBODY_TO_ASK: Final = SessionRefusal(
    "request_not_allowed", "A person has to approve this request, and this session acts for no one"
)
_CANT_ASK: Final = SessionRefusal("session_policy_unavailable", "LiteLLM can't check approvals right now, try again")


def request_hash(secret: str, method: str, url: str, headers: RawHeaders, body: bytes) -> str:
    """Keyed, so the table gives nothing away about a request to someone who guesses at it."""
    kept: Final = sorted(
        (name.lower().decode("latin-1"), value.decode("latin-1"))
        for name, value in headers
        if name.lower() not in _CHANGING_HEADERS
    )
    asked: Final = json.dumps([method, url, kept, hashlib.sha256(body).hexdigest()])
    return hmac.digest(secret.encode(), f"agent approval\n{asked}".encode(), "sha256").hex()


@dataclass(frozen=True, slots=True)
class Approvals:
    repository: AgentApprovalRepository
    secret: Callable[[], str | None]

    async def refusal(
        self, grant: AgentSessionGrant, service_id: str, *, method: str, url: str, headers: RawHeaders, body: bytes
    ) -> SessionRefusal | None:
        """``None`` once, when the person agreed to exactly this request, which uses their approval up."""
        secret: Final = self.secret()
        if grant.user_id is None:
            return NOBODY_TO_ASK
        if not secret:
            return _CANT_ASK
        try:
            claim: Final = await asyncio.wait_for(
                self.repository.claim(
                    f"ap_{uuid.uuid4().hex}",
                    agent_id=grant.agent_id,
                    team_id=grant.team_id,
                    user_id=grant.user_id,
                    service_id=service_id,
                    request_hash=request_hash(secret, method, url, headers, body),
                    waits=QUESTION_WAITS,
                ),
                _CLAIM_SECONDS,
            )
        except Exception as error:  # noqa: BLE001  # the database layers raise their own error types
            verbose_proxy_logger.error("Could not check an approval: %s", type(error).__name__)
            return _CANT_ASK
        if claim.status == "used":
            return None
        if claim.status == "denied":
            return SessionRefusal("request_not_allowed", "The person said no to this request")
        return SessionRefusal(
            "approval_required",
            "A person has to approve this request. Once they do, send exactly the same one again",
            approval_id=claim.approval_id,
        )
