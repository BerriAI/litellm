"""One spend log row per service call or database statement: who, which service, what kind, and outcome, and nothing
it carried."""

import json
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Final

from litellm.proxy._types import SpendLogsPayload, UserAPIKeyAuth

SERVICE_CALL_TYPE: Final = "service_call"
_LONGEST_REQUEST: Final = 1024


@dataclass(frozen=True, slots=True)
class ServiceCall:
    service: str
    request: str
    """The method and path without the query, or the kind of a statement without its text."""
    outcome: str
    status_code: int
    started_at: datetime


def service_call_row(auth: UserAPIKeyAuth, call: ServiceCall) -> SpendLogsPayload:
    ended_at: Final = datetime.now(timezone.utc)
    failed: Final = call.status_code >= 400
    error: Final = {"error_information": {"error_code": str(call.status_code)}} if failed else {}
    described: Final = {"service": call.service, "request": call.request[:_LONGEST_REQUEST], "outcome": call.outcome}
    return SpendLogsPayload(
        request_id=str(uuid.uuid4()),
        call_type=SERVICE_CALL_TYPE,
        api_key=auth.token or "",
        spend=0.0,
        total_tokens=0,
        prompt_tokens=0,
        completion_tokens=0,
        startTime=call.started_at,
        endTime=ended_at,
        completionStartTime=None,
        model="",
        model_id="",
        model_group="",
        mcp_namespaced_tool_name=None,
        agent_id=auth.agent_id,
        api_base="",
        user=auth.user_id or "",
        metadata=json.dumps({"user_api_key": auth.token, "service_call": described, **error}),
        cache_hit="",
        cache_key="",
        request_tags="[]",
        team_id=auth.team_id or "",
        organization_id=auth.org_id or "",
        end_user="",
        requester_ip_address=None,
        custom_llm_provider="",
        messages="{}",
        response="{}",
        proxy_server_request="{}",
        session_id=None,
        request_duration_ms=int((ended_at - call.started_at).total_seconds() * 1000),
        status="failure" if failed else "success",
        litellm_call_id=None,
    )


async def log_service_call(auth: UserAPIKeyAuth, call: ServiceCall) -> None:
    from litellm.proxy.proxy_server import prisma_client
    from litellm.proxy.utils import enqueue_spend_logs

    if prisma_client is not None:
        await enqueue_spend_logs(prisma_client, (service_call_row(auth, call),))
