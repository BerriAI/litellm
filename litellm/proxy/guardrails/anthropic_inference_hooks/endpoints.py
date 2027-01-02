import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from itertools import chain
from typing import Final, Literal, cast  # noqa: TID251  # filtering a TypedDict by key loses its type

from fastapi import APIRouter, HTTPException, Request
from starlette.types import Receive, Scope, Send
from typing_extensions import override

from litellm._logging import verbose_proxy_logger
from litellm.cost.shared.guardrail_cost import proxy_recorded
from litellm.litellm_core_utils.core_helpers import as_str_mapping
from litellm.litellm_core_utils.litellm_logging import Logging
from litellm.litellm_core_utils.logging_worker import GLOBAL_LOGGING_WORKER
from litellm.proxy._types import UserAPIKeyAuth
from litellm.proxy.common_utils.openai_error_payload import status_typed_proxy_exception
from litellm.proxy.common_utils.switched_route import SwitchedRoute
from litellm.proxy.guardrails.anthropic_inference_hooks.scan import (
    GuardrailRun,
    active_guardrails,
    scan_frame,
    select_guardrails,
)
from litellm.proxy.guardrails.anthropic_inference_hooks.settings import INFERENCE_HOOKS_REGISTRY
from litellm.proxy.guardrails.anthropic_inference_hooks.signature import is_signed, recent_signature_headers
from litellm.proxy.guardrails.anthropic_inference_hooks.transcript import (
    HookFrame,
    MalformedFrame,
    TranscriptFrame,
    parse_frame,
)
from litellm.proxy.guardrails.anthropic_inference_hooks.verdict import (
    ALLOWED,
    Findings,
    decide,
    denial,
    findings_of,
)
from litellm.proxy.guardrails.endpoint_logging import log_as_pass_through, log_failure, record_verdict_for_logging
from litellm.proxy.middleware.request_size_limit_middleware import RequestSizeLimitMiddleware
from litellm.proxy.route_metadata import RouteCategory, route_category
from litellm.types.proxy.guardrails.anthropic_inference_hooks import (
    AnthropicInferenceHooksSettings,
    InferenceHookVerdict,
)
from litellm.types.utils import AUDIT_GUARDRAIL_FIELDS, StandardLoggingGuardrailInformation

INFERENCE_HOOKS_ROUTE: Final = "/guardrails/anthropic_inference_hooks"
_POLICY_CLAIMS: Final = (
    "guardrails",
    "applied_guardrails",
    "applied_policies",
    "policy_sources",
    "_guardrail_pipelines",
    "_pipeline_managed_guardrails",
)


class InferenceHooksRoute(SwitchedRoute):
    """Exists only while ``general_settings.anthropic_inference_hooks`` is set, and reads no body over its limit."""

    @property
    @override
    def switched_off(self) -> bool:
        return INFERENCE_HOOKS_REGISTRY.get() is None

    @override
    async def handle(self, scope: Scope, receive: Receive, send: Send) -> None:
        settings: Final = INFERENCE_HOOKS_REGISTRY.get()
        if settings is None:
            await super().handle(scope, receive, send)
            return
        await RequestSizeLimitMiddleware(
            super().handle,
            get_max_request_size_mb=lambda: settings.max_request_size_mb,
            is_request_size_limit_enabled=lambda: True,
        )(scope, receive, send)


router: Final = APIRouter(route_class=InferenceHooksRoute)


def _asked(runs: Sequence[GuardrailRun]) -> tuple[str, ...]:
    return tuple(run.outcome.guardrail for run in runs if run.was_asked)


def _hook_log(
    frame: HookFrame,
    webhook_id: str | None,
    verdict: Literal["allow", "deny", "error"],
    findings: Findings,
    runs: Sequence[GuardrailRun],
) -> Mapping[str, object]:
    actor: Final = as_str_mapping(frame.actor) or {}
    source: Final = as_str_mapping(frame.source) or {}
    asked: Final = _asked(runs)
    return {
        "verdict": verdict,
        "frame_type": frame.type,
        "scanned": bool(asked),
        "guardrails": list(asked),
        "blocked_by": [outcome.guardrail for outcome in findings.blocked],
        "redacted_by": [outcome.guardrail for outcome in findings.redacted],
        "failed": [outcome.guardrail for outcome in findings.failed],
        "actor_id": actor.get("id"),
        "actor_email": actor.get("email_address"),
        "source_application": source.get("application"),
        "webhook_id": webhook_id,
    }


def _without_text(entry: StandardLoggingGuardrailInformation) -> StandardLoggingGuardrailInformation:
    kept: Final = {field: value for field, value in entry.items() if field in AUDIT_GUARDRAIL_FIELDS}
    return proxy_recorded(cast(StandardLoggingGuardrailInformation, kept))  # cast-ok: a subset of the entry's fields


def _text_free_guardrail_log(runs: Sequence[GuardrailRun]) -> dict[str, object]:  # mutable-ok: read as request data
    entries: Final = chain.from_iterable(run.log_entries for run in runs)
    return {"metadata": {"standard_logging_guardrail_information": list(map(_without_text, entries))}}


@dataclass(frozen=True, slots=True)
class _LoggedCall:
    data: dict[str, object]  # mutable-ok: the loggers read what is written on the request dict
    logging_obj: Logging


def _drop_policy_claims(call: _LoggedCall) -> None:
    """Take out what the log set-up recorded for guardrail policies, which this route does not run."""
    logged: Final = as_str_mapping(call.logging_obj.model_call_details.get("litellm_params")) or {}  # pyright: ignore[reportUnknownMemberType, reportUnknownArgumentType]  # a bare dict
    for metadata in (call.data.get("metadata"), logged.get("metadata")):
        if isinstance(metadata, dict):
            for claim in _POLICY_CLAIMS:
                metadata.pop(claim, None)  # pyright: ignore[reportUnknownMemberType]  # a bare dict


async def _start_log(
    request: Request, caller: UserAPIKeyAuth, hook_log: Mapping[str, object], runs: Sequence[GuardrailRun]
) -> _LoggedCall | None:
    """The log record of a decided verdict, or None when it could not be set up, which must not cost the verdict.

    The set-up starts the hanging-request alert of a call, and a decided verdict has nothing left to wait for.
    """
    from litellm.proxy.common_request_processing import ProxyBaseLLMRequestProcessing, request_litellm_call_id
    from litellm.proxy.proxy_server import general_settings_view, proxy_config, proxy_logging_obj, version

    processing: Final = ProxyBaseLLMRequestProcessing(
        data={"metadata": {"spend_logs_metadata": {"anthropic_inference_hook": hook_log}}}
    )
    try:
        prepared: Final = await processing.common_processing_pre_call_logic(  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]  # returns a bare dict
            request=request,
            general_settings={**general_settings_view(), "enforced_params": None},
            user_api_key_dict=caller,
            version=version,
            proxy_logging_obj=proxy_logging_obj,
            proxy_config=proxy_config,
            route_type="apply_guardrail",
            skip_guardrails=True,
        )
        call: Final = _LoggedCall(prepared[0], prepared[1])  # pyright: ignore[reportUnknownArgumentType]  # a bare dict
        log_as_pass_through(call.logging_obj)
        _drop_policy_claims(call)
        call.logging_obj.model_call_details["applied_guardrails"] = list(dict.fromkeys(_asked(runs)))
        record_verdict_for_logging(_text_free_guardrail_log(runs), call.data, call.logging_obj)
    except Exception:  # noqa: BLE001  # request checks and custom callbacks raise anything
        verbose_proxy_logger.exception("Anthropic Inference hooks: this verdict is returned but will not be logged")
        return None
    finally:
        try:
            call_id: Final = request_litellm_call_id(processing.data)  # pyright: ignore[reportUnknownArgumentType, reportUnknownMemberType]  # a bare dict
            await proxy_logging_obj.update_request_status(litellm_call_id=call_id, status="success")
        except Exception:  # noqa: BLE001  # whatever stopping an alert raises, the verdict is already decided
            verbose_proxy_logger.exception("Anthropic Inference hooks: the hanging-request alert was not stopped")
    return call


async def _verified_body(settings: AnthropicInferenceHooksSettings | None, request: Request) -> bytes | None:
    signed: Final = recent_signature_headers(request.headers, time.time())
    if settings is None or signed is None:
        return None
    body: Final = await request.body()
    return body if is_signed(settings.signing_secrets, signed, body) else None


@router.post(
    INFERENCE_HOOKS_ROUTE,
    openapi_extra=route_category(RouteCategory.RUNS_CALLER_INPUT),
    response_model=InferenceHookVerdict,
    response_model_exclude_none=True,
)
async def anthropic_inference_hooks(request: Request) -> InferenceHookVerdict:
    """Answer one signed Anthropic Inference hooks frame with the verdict of this proxy's guardrails."""
    from litellm.proxy.proxy_server import proxy_logging_obj
    from litellm.proxy.utils import handle_exception_on_proxy

    start_time: Final = datetime.now(timezone.utc)
    settings: Final = INFERENCE_HOOKS_REGISTRY.get()
    body: Final = await _verified_body(settings, request)
    if settings is None or body is None:
        raise HTTPException(status_code=401, detail="The request is not signed with the configured signing secret")
    frame: Final = parse_frame(body)
    if isinstance(frame, MalformedFrame):
        raise HTTPException(status_code=400, detail=f"Not an Inference hooks frame: {frame.reason}")

    runs: Final = (
        await scan_frame(select_guardrails(settings, active_guardrails()), frame)
        if isinstance(frame, TranscriptFrame)
        else ()
    )
    findings: Final = findings_of(runs)
    verdict: Final = decide(findings, block_on_redaction=settings.block_on_redaction)

    caller: Final = UserAPIKeyAuth(request_route=INFERENCE_HOOKS_ROUTE)
    hook_log: Final = _hook_log(frame, request.headers.get("webhook-id"), verdict, findings, runs)
    call: Final = await _start_log(request, caller, hook_log, runs)

    if verdict == "error":
        names: Final = ", ".join(f"'{outcome.guardrail}'" for outcome in findings.failed)
        failure: Final = HTTPException(status_code=503, detail=f"Guardrail {names} could not check this request")
        error: Final = (
            failure
            if call is None
            else await log_failure(failure, call.data, call.logging_obj, proxy_logging_obj, caller)
        )
        raise handle_exception_on_proxy(
            status_typed_proxy_exception(error) if isinstance(error, HTTPException) else error
        )

    if call is None:
        return ALLOWED if verdict == "allow" else denial(findings, None)
    answer: Final = ALLOWED if verdict == "allow" else denial(findings, call.logging_obj.litellm_call_id)
    GLOBAL_LOGGING_WORKER.ensure_initialized_and_enqueue(
        async_coroutine=call.logging_obj.async_success_handler(
            result={"response": answer.model_dump(exclude_none=True)},
            start_time=start_time,
            end_time=datetime.now(timezone.utc),
            cache_hit=False,
        )
    )
    return answer
