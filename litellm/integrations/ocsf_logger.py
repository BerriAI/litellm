"""Security events from the proxy request path as OCSF 1.5 JSON lines: Authentication (3002) for a rejected
credential, Detection Finding (2004) for a guardrail that blocked, masked, or flagged, and API Activity (6003) for a
LiteLLM rate limit or budget denial. Lines go to ``LITELLM_OCSF_LOG_FILE``, or to stdout when it is unset. Prompt and
response text and the guardrail fields that can quote them are never written."""

import asyncio
import hashlib
import json
import os
import re
import sys
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING, Annotated, Final, Literal, TypeAlias

from pydantic import BaseModel, ConfigDict, TypeAdapter, ValidationError, WrapValidator
from typing_extensions import assert_never, override

from litellm._logging import verbose_logger
from litellm._version import version as litellm_version
from litellm.constants import LITELLM_PROXY_MASTER_KEY_ALIAS
from litellm.exceptions import RateLimitErrorCategory
from litellm.integrations.custom_logger import CustomLogger
from litellm.types.utils import GuardrailStatus

if TYPE_CHECKING:
    from litellm.proxy._types import UserAPIKeyAuth

Json: TypeAlias = Mapping[str, object]
Action: TypeAlias = Literal["denied", "observed", "modified"]

_PRODUCT: Final = "LiteLLM Proxy"
_UNKNOWN: Final[Json] = {"name": "unknown"}
_FAILURE: Final[Json] = {"status_id": 2, "status": "Failure"}
_LOW: Final[Json] = {"severity_id": 2, "severity": "Low"}
_MEDIUM: Final[Json] = {"severity_id": 3, "severity": "Medium"}
_SHA256_HEX: Final = re.compile(r"[0-9a-f]{64}")
_LITELLM_DENIALS: Final = frozenset(
    (RateLimitErrorCategory.LITELLM_RATE_LIMIT.value, RateLimitErrorCategory.LITELLM_BATCH_RATE_LIMIT.value)
)
_OBJECT: Final = TypeAdapter(Mapping[str, object])


def _or_none(value: object, validate: Callable[[object], object]) -> object:
    """Callers influence some of these fields, so a malformed one is dropped instead of losing the security event."""
    try:
        return validate(value)
    except ValidationError:
        return None


_Text: TypeAlias = Annotated[str | None, WrapValidator(_or_none)]
_Number: TypeAlias = Annotated[float | None, WrapValidator(_or_none)]


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True)


class _ErrorInformation(_Frozen):
    error_code: _Text = None
    llm_provider: _Text = None
    error_rate_limit_category: _Text = None
    error_rate_limit_type: _Text = None
    error_budget_entity_type: _Text = None
    error_budget_entity_id: _Text = None


class _Guardrail(_Frozen):
    guardrail_name: _Text = None
    guardrail_id: _Text = None
    guardrail_provider: _Text = None
    guardrail_status: Annotated[GuardrailStatus | None, WrapValidator(_or_none)] = None
    risk_score: _Number = None
    confidence_score: _Number = None
    violation_categories: Annotated[tuple[str, ...] | None, WrapValidator(_or_none)] = None
    masked_entity_count: Annotated[Mapping[str, int] | None, WrapValidator(_or_none)] = None


class _KeyMetadata(_Frozen):
    user_api_key_hash: _Text = None
    user_api_key_user_id: _Text = None
    user_api_key_team_id: _Text = None
    user_api_key_request_route: _Text = None


class _Client(_Frozen):
    requester_ip_address: _Text = None
    user_agent: _Text = None


class _Payload(_Client):
    id: _Text = None
    trace_id: _Text = None
    endTime: _Number = None
    metadata: Annotated[_KeyMetadata | None, WrapValidator(_or_none)] = None
    error_information: Annotated[_ErrorInformation | None, WrapValidator(_or_none)] = None
    guardrail_information: Annotated[tuple[_Guardrail, ...] | None, WrapValidator(_or_none)] = None


@dataclass(frozen=True, slots=True)
class _Caller:
    credential: str | None
    user_id: str | None
    team_id: str | None
    route: str | None
    ip: str | None
    user_agent: str | None


def _present(fields: Json) -> Json:
    return {name: value for name, value in fields.items() if value not in (None, "", (), {})}


def _credential_uid(credential: str | None) -> str | None:
    """The proxy only hashes keys that start with ``sk-``, so a rejected key of another shape arrives in clear text."""
    if not credential or credential == LITELLM_PROXY_MASTER_KEY_ALIAS or _SHA256_HEX.fullmatch(credential):
        return credential
    return hashlib.sha256(credential.encode(errors="surrogatepass")).hexdigest()


def _user(caller: _Caller) -> Json:
    return _present({"uid": caller.user_id, "groups": ({"uid": caller.team_id},) if caller.team_id else None})


def _actor(caller: _Caller) -> Json:
    session: Final = _present({"credential_uid": _credential_uid(caller.credential)})
    return _present({"user": _user(caller), "session": session}) or {"user": _UNKNOWN}


def _http_request(caller: _Caller) -> Json:
    return _present({"url": _present({"path": caller.route}), "user_agent": caller.user_agent})


def _event(
    class_uid: int, class_name: str, category: tuple[int, str], activity: tuple[int, str], payload: _Payload
) -> Json:
    category_uid, category_name = category
    activity_id, activity_name = activity
    return {
        "class_uid": class_uid,
        "class_name": class_name,
        "category_uid": category_uid,
        "category_name": category_name,
        "activity_id": activity_id,
        "activity_name": activity_name,
        "type_uid": class_uid * 100 + activity_id,
        "time": int((payload.endTime or time.time()) * 1000),
        "metadata": {
            "version": "1.5.0",
            "product": {"name": _PRODUCT, "vendor_name": "LiteLLM", "version": litellm_version},
            **_present({"uid": payload.id, "correlation_uid": payload.trace_id}),
        },
    }


def _with_action(event: Json, action_id: int, action: str) -> Json:
    metadata: Final = _OBJECT.validate_python(event["metadata"])
    return {
        **event,
        "metadata": {**metadata, "profiles": ("security_control",)},
        "action_id": action_id,
        "action": action,
    }


def _authentication(payload: _Payload, caller: _Caller) -> Json:
    return {
        **_event(3002, "Authentication", (3, "Identity & Access Management"), (1, "Logon"), payload),
        **_MEDIUM,
        **_FAILURE,
        "status_code": "401",
        "actor": _actor(caller),
        "user": _user(caller) or _UNKNOWN,
        "service": {"name": _PRODUCT},
        **_present({"src_endpoint": _present({"ip": caller.ip}), "http_request": _http_request(caller)}),
    }


def _denial(payload: _Payload, error: _ErrorInformation, caller: _Caller) -> Json:
    return {
        **_with_action(_event(6003, "API Activity", (6, "Application Activity"), (1, "Create"), payload), 2, "Denied"),
        **_MEDIUM,
        **_FAILURE,
        "actor": _actor(caller),
        "api": {"operation": caller.route or "unknown", "service": {"name": _PRODUCT}},
        "src_endpoint": _present({"ip": caller.ip}) or _UNKNOWN,
        "unmapped": {
            "litellm": _present(
                {
                    "rate_limit_category": error.error_rate_limit_category,
                    "rate_limit_type": error.error_rate_limit_type,
                    "budget_entity_type": error.error_budget_entity_type,
                    "budget_entity_id": error.error_budget_entity_id,
                }
            )
        },
        **_present({"status_code": error.error_code, "http_request": _http_request(caller)}),
    }


def _guardrail_action(guardrail: _Guardrail, request_blocked: bool) -> Action | None:
    match guardrail.guardrail_status:
        case "guardrail_intervened":
            return "denied" if request_blocked else "modified"
        case "guardrail_flagged":
            return "observed"
        case "success" if any((guardrail.masked_entity_count or {}).values()):
            return "modified"
        case "success" | "guardrail_failed_to_respond" | "not_run" | None:
            return None
        case _:
            assert_never(guardrail.guardrail_status)


def _finding_outcome(event: Json, action: Action) -> Json:
    match action:
        case "denied":
            return {**_with_action(event, 2, "Denied"), **_MEDIUM}
        case "observed":
            return {**_with_action(event, 3, "Observed"), **_LOW}
        case "modified":
            return {**_with_action(event, 4, "Modified"), **_LOW}
        case _:
            assert_never(action)


def _finding(payload: _Payload, guardrail: _Guardrail, action: Action, position: int, caller: _Caller) -> Json:
    name: Final = guardrail.guardrail_name or guardrail.guardrail_id or "guardrail"
    confidence: Final = guardrail.confidence_score
    return {
        **_finding_outcome(_event(2004, "Detection Finding", (2, "Findings"), (1, "Create"), payload), action),
        "status_id": 1,
        "status": "New",
        "finding_info": {
            "uid": f"{payload.id or payload.trace_id or 'unknown'}:{name}:{position}",
            "title": f"Guardrail {name} {action} a request",
            "analytic": {
                "type_id": 99,
                "type": guardrail.guardrail_provider or "Guardrail",
                "name": name,
                **_present({"uid": guardrail.guardrail_id}),
            },
            **_present({"types": guardrail.violation_categories}),
        },
        "evidences": (
            {
                "actor": _actor(caller),
                **_present({"src_endpoint": _present({"ip": caller.ip}), "http_request": _http_request(caller)}),
            },
        ),
        "unmapped": {
            "litellm": _present(
                {
                    "guardrail_status": guardrail.guardrail_status,
                    "risk_score": guardrail.risk_score,
                    "masked_entity_count": guardrail.masked_entity_count,
                }
            )
        },
        **_present({"confidence_score": None if confidence is None else round(confidence * 100)}),
    }


def _findings(payload: _Payload, caller: _Caller, request_blocked: bool) -> tuple[Json, ...]:
    return tuple(
        _finding(payload, guardrail, action, position, caller)
        for position, guardrail in enumerate(payload.guardrail_information or ())
        if (action := _guardrail_action(guardrail, request_blocked)) is not None
    )


def _gate_client(request_data: Json) -> _Client:
    """The auth gate records the client in ``litellm_metadata`` whenever that key exists, so any address the caller put
    in ``metadata`` must not win."""
    bucket: Final = "litellm_metadata" if "litellm_metadata" in request_data else "metadata"
    return _Client.model_validate(request_data.get(bucket) or {})


def _refused_at_the_gate(request_data: Json, route: str | None) -> bool:
    """Whether auth refused the request. The proxy marks that on the routes it logs with an object a request body
    cannot forge, which separates it from a 401 that a pass-through endpoint relays from its upstream."""
    from litellm.proxy.auth.route_checks import RouteChecks
    from litellm.proxy.utils import REJECTED_BEFORE_REQUEST_SETUP, REJECTED_BEFORE_REQUEST_SETUP_KEY

    if request_data.get(REJECTED_BEFORE_REQUEST_SETUP_KEY) is REJECTED_BEFORE_REQUEST_SETUP:
        return True
    return route is None or not (RouteChecks.runs_inference_checks(route) or RouteChecks.is_info_route(route))


def _credential_rejected(exception: Exception) -> bool:
    """The auth gate answers a bare ``Exception``, which custom auth functions commonly raise, with a 401."""
    from litellm.proxy.auth.auth_utils import is_unauthorized_error

    return is_unauthorized_error(exception) or type(exception) is Exception


def _failure_events(payload: _Payload, caller: _Caller, credential_rejected: bool) -> tuple[Json, ...]:
    error: Final = payload.error_information or _ErrorInformation()
    denied: Final = error.error_rate_limit_category in _LITELLM_DENIALS
    return (
        *((_authentication(payload, caller),) if credential_rejected else ()),
        *((_denial(payload, error, caller),) if denied else ()),
        *_findings(payload, caller, request_blocked=not denied and not error.llm_provider),
    )


def _write_stdout(lines: str) -> None:
    _ = sys.stdout.write(lines)
    sys.stdout.flush()


def _append_to_file(path: str, lines: str) -> None:
    try:
        descriptor: Final = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
        with os.fdopen(descriptor, "a", encoding="utf-8", newline="\n") as log_file:
            _ = log_file.write(lines)
    except OSError as exc:
        verbose_logger.error("OCSF security event log %s could not be written: %s", path, exc)


def _default_sink() -> Callable[[str], None]:
    path: Final = os.getenv("LITELLM_OCSF_LOG_FILE")
    return partial(_append_to_file, path) if path else _write_stdout


class OCSFSecurityEventLogger(CustomLogger):
    """Enabled with ``litellm_settings.callbacks: ["ocsf"]``. ``sink`` receives newline-terminated JSON lines."""

    def __init__(self, sink: Callable[[str], None] | None = None) -> None:
        super().__init__()
        self._sink: Final = sink or _default_sink()

    async def _emit(self, events: tuple[Json, ...]) -> None:
        if events:
            lines: Final = "".join(f"{json.dumps(event, separators=(',', ':'))}\n" for event in events)
            await asyncio.to_thread(self._sink, lines)

    @override
    async def async_post_call_failure_hook(
        self,
        request_data: Mapping[str, object],
        original_exception: Exception,
        user_api_key_dict: "UserAPIKeyAuth",
        traceback_str: str | None = None,
    ) -> None:
        payload: Final = _Payload.model_validate(request_data.get("standard_logging_object") or {})
        gated: Final = _refused_at_the_gate(request_data, user_api_key_dict.request_route)
        client: Final = _gate_client(request_data) if gated else payload
        caller: Final = _Caller(
            credential=user_api_key_dict.api_key,
            user_id=user_api_key_dict.user_id,
            team_id=user_api_key_dict.team_id,
            route=user_api_key_dict.request_route,
            ip=client.requester_ip_address,
            user_agent=client.user_agent,
        )
        await self._emit(_failure_events(payload, caller, gated and _credential_rejected(original_exception)))

    @override
    async def async_log_success_event(
        self, kwargs: Mapping[str, object], response_obj: object, start_time: object, end_time: object
    ) -> None:
        payload: Final = _Payload.model_validate(kwargs.get("standard_logging_object") or {})
        key: Final = payload.metadata or _KeyMetadata()
        caller: Final = _Caller(
            credential=key.user_api_key_hash,
            user_id=key.user_api_key_user_id,
            team_id=key.user_api_key_team_id,
            route=key.user_api_key_request_route,
            ip=payload.requester_ip_address,
            user_agent=payload.user_agent,
        )
        await self._emit(_findings(payload, caller, request_blocked=False))
