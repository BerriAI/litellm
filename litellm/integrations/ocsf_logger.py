"""OCSF 1.5 security-event logger for the LiteLLM proxy.

Emits one OCSF-shaped JSON line per security-relevant event to stdout or a
file (``LITELLM_OCSF_LOG_FILE``).  Three OCSF classes are covered:

- Authentication (3002): a 401 auth failure.
- Detection Finding (2004): a guardrail that flagged or intervened.
- API Activity (6003): a 429 rate-limit or 422 budget denial.

Prompt and response text are never included.  The four prompt-carrying
guardrail fields (guardrail_request, guardrail_response, match_details,
classification) are excluded from guardrail records per
``PROMPT_CARRYING_GUARDRAIL_FIELDS``.
"""

import json
import os
import sys
import time
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Final, Literal

from typing_extensions import ReadOnly, TypedDict

from litellm._logging import verbose_logger
from litellm.integrations.custom_logger import CustomLogger
from litellm.types.utils import (
    GuardrailStatus,
    StandardLoggingGuardrailInformation,
    StandardLoggingPayload,
)

if TYPE_CHECKING:
    pass

_OCSF_CLASS_AUTHENTICATION: Final = 3002
_OCSF_CLASS_DETECTION_FINDING: Final = 2004
_OCSF_CLASS_API_ACTIVITY: Final = 6003

_OCSF_STATUS_FAILURE: Final = "Failure"
_OCSF_STATUS_OTHER: Final = "Other"

_GUARDRAIL_FLAGGED_STATUSES: Final[frozenset[GuardrailStatus]] = frozenset(
    {"guardrail_flagged", "guardrail_intervened"}
)


class _OcsfMetadata(TypedDict, total=False):
    correlation_uid: ReadOnly[str]
    uid: ReadOnly[str]


class _OcsfUrl(TypedDict, total=False):
    path: ReadOnly[str]


class _OcsfHttpRequest(TypedDict, total=False):
    url: ReadOnly[_OcsfUrl]
    user_agent: ReadOnly[str]


class _OcsfSrcEndpoint(TypedDict, total=False):
    ip: ReadOnly[str]


class _OcsfActorSession(TypedDict, total=False):
    credential_uid: ReadOnly[str]


class _OcsfActor(TypedDict, total=False):
    session: ReadOnly[_OcsfActorSession]
    user_id: ReadOnly[str]
    team_id: ReadOnly[str]


class _OcsfFinding(TypedDict, total=False):
    guardrail_name: ReadOnly[str]
    guardrail_id: ReadOnly[str]
    guardrail_provider: ReadOnly[str]
    guardrail_status: ReadOnly[GuardrailStatus]
    risk_score: ReadOnly[float]
    confidence_score: ReadOnly[float]
    violation_categories: ReadOnly[Sequence[str]]
    masked_entity_count: ReadOnly[Mapping[str, int]]


class _OcsfEvent(TypedDict, total=False):
    class_uid: ReadOnly[int]
    class_name: ReadOnly[str]
    category_uid: ReadOnly[int]
    time: ReadOnly[int]
    status: ReadOnly[str]
    status_code: ReadOnly[str]
    metadata: ReadOnly[_OcsfMetadata]
    http_request: ReadOnly[_OcsfHttpRequest]
    src_endpoint: ReadOnly[_OcsfSrcEndpoint]
    actor: ReadOnly[_OcsfActor]
    finding: ReadOnly[_OcsfFinding]
    rate_limit_type: ReadOnly[str]
    rate_limit_category: ReadOnly[str]
    budget_entity_type: ReadOnly[str]
    budget_entity_id: ReadOnly[str]


def _safe_str(value: object) -> str | None:
    if value is None:
        return None
    s: Final = str(value).strip()
    return s if s else None


def _build_metadata(payload: StandardLoggingPayload) -> _OcsfMetadata:
    meta: Final[dict[str, str]] = {}
    uid: Final = _safe_str(payload.get("id"))
    if uid:
        meta["uid"] = uid
    trace_id: Final = _safe_str(payload.get("trace_id"))
    if trace_id:
        meta["correlation_uid"] = trace_id
    return meta  # type: ignore[return-value]  # dynamic subset of TypedDict fields


def _build_http_request(payload: StandardLoggingPayload) -> _OcsfHttpRequest:
    metadata: Final = payload.get("metadata") or {}
    path: Final = _safe_str(metadata.get("user_api_key_request_route"))
    user_agent: Final = _safe_str(payload.get("user_agent"))

    http_req: Final[dict[str, object]] = {}
    if path:
        http_req["url"] = {"path": path}
    if user_agent:
        http_req["user_agent"] = user_agent
    return http_req  # type: ignore[return-value]


def _build_src_endpoint(payload: StandardLoggingPayload) -> _OcsfSrcEndpoint:
    ip: Final = _safe_str(payload.get("requester_ip_address"))
    if ip:
        return {"ip": ip}
    return {}


def _build_actor(payload: StandardLoggingPayload) -> _OcsfActor:
    metadata: Final = payload.get("metadata") or {}
    actor: Final[dict[str, object]] = {}

    key_hash: Final = _safe_str(metadata.get("user_api_key_hash"))
    if key_hash:
        actor["session"] = {"credential_uid": key_hash}

    user_id: Final = _safe_str(metadata.get("user_api_key_user_id"))
    if user_id:
        actor["user_id"] = user_id

    team_id: Final = _safe_str(metadata.get("user_api_key_team_id"))
    if team_id:
        actor["team_id"] = team_id

    return actor  # type: ignore[return-value]


def _build_guardrail_finding(info: StandardLoggingGuardrailInformation) -> _OcsfFinding:
    finding: Final[dict[str, object]] = {}

    name: Final = _safe_str(info.get("guardrail_name"))
    if name:
        finding["guardrail_name"] = name

    gid: Final = _safe_str(info.get("guardrail_id"))
    if gid:
        finding["guardrail_id"] = gid

    provider: Final = _safe_str(info.get("guardrail_provider"))
    if provider:
        finding["guardrail_provider"] = provider

    status: Final = info.get("guardrail_status")
    if status:
        finding["guardrail_status"] = status

    risk_score: Final = info.get("risk_score")
    if risk_score is not None:
        finding["risk_score"] = risk_score

    confidence_score: Final = info.get("confidence_score")
    if confidence_score is not None:
        finding["confidence_score"] = confidence_score

    violation_categories: Final = info.get("violation_categories")
    if violation_categories:
        finding["violation_categories"] = violation_categories

    masked_entity_count: Final = info.get("masked_entity_count")
    if masked_entity_count:
        finding["masked_entity_count"] = masked_entity_count

    return finding  # type: ignore[return-value]


def _ocsf_timestamp(payload: StandardLoggingPayload) -> int:
    end_time: Final = payload.get("endTime")
    if isinstance(end_time, (int, float)) and end_time > 0:
        return int(end_time * 1000)
    return int(time.time() * 1000)


def _build_auth_event(payload: StandardLoggingPayload) -> _OcsfEvent:
    error_info: Final = payload.get("error_information") or {}
    event: Final[dict[str, object]] = {
        "class_uid": _OCSF_CLASS_AUTHENTICATION,
        "class_name": "Authentication",
        "category_uid": 3,
        "time": _ocsf_timestamp(payload),
        "status": _OCSF_STATUS_FAILURE,
        "metadata": _build_metadata(payload),
        "http_request": _build_http_request(payload),
        "actor": _build_actor(payload),
    }

    src_endpoint: Final = _build_src_endpoint(payload)
    if src_endpoint:
        event["src_endpoint"] = src_endpoint

    status_code: Final = _safe_str(error_info.get("error_code"))
    if status_code:
        event["status_code"] = status_code

    return event  # type: ignore[return-value]


def _build_detection_event(
    payload: StandardLoggingPayload,
    info: StandardLoggingGuardrailInformation,
) -> _OcsfEvent:
    event: Final[dict[str, object]] = {
        "class_uid": _OCSF_CLASS_DETECTION_FINDING,
        "class_name": "Detection Finding",
        "category_uid": 2,
        "time": _ocsf_timestamp(payload),
        "status": _OCSF_STATUS_OTHER,
        "metadata": _build_metadata(payload),
        "http_request": _build_http_request(payload),
        "actor": _build_actor(payload),
        "finding": _build_guardrail_finding(info),
    }

    src_endpoint: Final = _build_src_endpoint(payload)
    if src_endpoint:
        event["src_endpoint"] = src_endpoint

    return event  # type: ignore[return-value]


def _build_api_activity_event(payload: StandardLoggingPayload) -> _OcsfEvent:
    error_info: Final = payload.get("error_information") or {}
    event: Final[dict[str, object]] = {
        "class_uid": _OCSF_CLASS_API_ACTIVITY,
        "class_name": "API Activity",
        "category_uid": 6,
        "time": _ocsf_timestamp(payload),
        "status": _OCSF_STATUS_FAILURE,
        "metadata": _build_metadata(payload),
        "http_request": _build_http_request(payload),
        "actor": _build_actor(payload),
    }

    src_endpoint: Final = _build_src_endpoint(payload)
    if src_endpoint:
        event["src_endpoint"] = src_endpoint

    status_code: Final = _safe_str(error_info.get("error_code"))
    if status_code:
        event["status_code"] = status_code

    rate_limit_type: Final = _safe_str(error_info.get("error_rate_limit_type"))
    if rate_limit_type:
        event["rate_limit_type"] = rate_limit_type

    rate_limit_category: Final = _safe_str(error_info.get("error_rate_limit_category"))
    if rate_limit_category:
        event["rate_limit_category"] = rate_limit_category

    budget_entity_type: Final = _safe_str(error_info.get("error_budget_entity_type"))
    if budget_entity_type:
        event["budget_entity_type"] = budget_entity_type

    budget_entity_id: Final = _safe_str(error_info.get("error_budget_entity_id"))
    if budget_entity_id:
        event["budget_entity_id"] = budget_entity_id

    return event  # type: ignore[return-value]


def _is_auth_failure(payload: StandardLoggingPayload) -> bool:
    error_info: Final = payload.get("error_information") or {}
    return error_info.get("error_code") == "401"


def _is_budget_or_rate_limit_denial(payload: StandardLoggingPayload) -> bool:
    error_info: Final = payload.get("error_information") or {}
    code: Final = error_info.get("error_code")
    return code in ("429", "422")


def _flagged_guardrails(
    guardrail_information: list[StandardLoggingGuardrailInformation] | None,
) -> tuple[StandardLoggingGuardrailInformation, ...]:
    if not guardrail_information:
        return ()
    return tuple(
        info
        for info in guardrail_information
        if info.get("guardrail_status") in _GUARDRAIL_FLAGGED_STATUSES
    )


def _emit(event: _OcsfEvent, log_file: str | None) -> None:
    line: Final = json.dumps(event, separators=(",", ":"))
    if log_file:
        try:
            with open(log_file, "a", encoding="utf-8") as fh:
                fh.write(line + "\n")
        except OSError as exc:
            verbose_logger.error("OCSFLogger: failed to write to %s: %s", log_file, exc)
    else:
        sys.stdout.write(line + "\n")
        sys.stdout.flush()


class OCSFSecurityEventLogger(CustomLogger):
    """Emits OCSF 1.5 security events for auth failures, guardrail detections,
    and rate-limit/budget denials.

    Configuration via environment variables:
    - ``LITELLM_OCSF_LOG_FILE``: path to append JSON lines to.  Defaults to
      stdout when unset.

    Known limitation: for 401 auth failures the ``src_endpoint.ip`` and
    ``http_request.user_agent`` fields may be absent.  These fields are
    populated from ``StandardLoggingPayload`` top-level fields, which are only
    present on failure payloads built after the request is routed.  Auth
    failures that are rejected before routing (e.g. missing or revoked keys)
    do not carry requester IP or user-agent in the standard logging object.
    """

    def __init__(self, **kwargs: object) -> None:
        super().__init__(**kwargs)
        self._log_file: Final[str | None] = os.getenv("LITELLM_OCSF_LOG_FILE") or None

    def _emit_events_for_payload(self, payload: StandardLoggingPayload) -> None:
        status: Final = payload.get("status")
        if status != "failure":
            return

        if _is_auth_failure(payload):
            _emit(_build_auth_event(payload), self._log_file)
            return

        flagged: Final = _flagged_guardrails(payload.get("guardrail_information"))
        if flagged:
            for info in flagged:
                _emit(_build_detection_event(payload, info), self._log_file)
            return

        if _is_budget_or_rate_limit_denial(payload):
            _emit(_build_api_activity_event(payload), self._log_file)

    async def async_log_failure_event(
        self,
        kwargs: object,
        response_obj: object,
        start_time: object,
        end_time: object,
    ) -> None:
        try:
            if not isinstance(kwargs, dict):
                return
            payload: Final[StandardLoggingPayload | None] = kwargs.get("standard_logging_object")
            if payload is None:
                return
            self._emit_events_for_payload(payload)
        except Exception as exc:
            verbose_logger.error("OCSFLogger: unexpected error in async_log_failure_event: %s", exc, exc_info=True)

    def log_failure_event(
        self,
        kwargs: object,
        response_obj: object,
        start_time: object,
        end_time: object,
    ) -> None:
        try:
            if not isinstance(kwargs, dict):
                return
            payload: Final[StandardLoggingPayload | None] = kwargs.get("standard_logging_object")
            if payload is None:
                return
            self._emit_events_for_payload(payload)
        except Exception as exc:
            verbose_logger.error("OCSFLogger: unexpected error in log_failure_event: %s", exc, exc_info=True)
