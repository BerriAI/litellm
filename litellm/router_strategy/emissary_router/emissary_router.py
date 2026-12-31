from __future__ import annotations

import logging
import uuid
from collections.abc import Mapping, Sequence
from types import MappingProxyType
from typing import Final, Protocol

from litellm._logging import verbose_router_logger
from litellm.caching.redis_cache import RedisTimeoutLogThrottle
from litellm.litellm_core_utils.initialize_dynamic_callback_params import initialize_standard_callback_dynamic_params
from litellm.litellm_core_utils.redact_messages import (
    is_redacted_no_log_call,
    should_redact_message_logging,  # pyright: ignore[reportUnknownVariableType]  # takes an untyped dict
)
from litellm.router_strategy.emissary_router.breaker import ConsecutiveFailureBreaker
from litellm.router_strategy.emissary_router.client import (
    COUNTED_FAILURES,
    EmissaryCallFailure,
    EmissaryRouteResponse,
    route_body,
)
from litellm.router_strategy.emissary_router.config import EmissaryRouterConfig
from litellm.router_strategy.emissary_router.state import (
    EmissaryPick,
    EmissaryRouteState,
    read_route_state,
    write_route_state,
)
from litellm.router_strategy.emissary_router.template import RouterConfigTemplate
from litellm.types.router import PreRoutingHookResponse
from litellm.types.utils import EmissaryFallbackReason, EmissaryLoggedCandidate, StandardLoggingRoutingDecision

SUPPORTED_CALL_TYPES: Final = frozenset({"completion", "acompletion", "anthropic_messages", "responses", "aresponses"})
_LOG_INTERVAL_SECONDS: Final = 60.0


class EmissaryRouting(Protocol):
    async def route(self, body: Mapping[str, object]) -> EmissaryRouteResponse | EmissaryCallFailure: ...

    async def report_usage(
        self, decision_id: str, payload: Mapping[str, object], timeout_s: float
    ) -> None | EmissaryCallFailure: ...


def _logged(pick: EmissaryPick) -> EmissaryLoggedCandidate:
    return {"label": pick.label, "model_group": pick.model_group, "confidence": pick.confidence, "effort": pick.effort}


def _outcome(state: EmissaryRouteState) -> StandardLoggingRoutingDecision:
    decided: Final[StandardLoggingRoutingDecision] = (
        {"emissary_decision_id": state.decision_id} if state.decision_id is not None else {}
    )
    reason: Final[StandardLoggingRoutingDecision] = (
        {"emissary_reason": state.reason} if state.reason is not None else {}
    )
    fallback: Final[StandardLoggingRoutingDecision] = (
        {"emissary_fallback_reason": state.fallback_reason} if state.fallback_reason is not None else {}
    )
    status: Final[StandardLoggingRoutingDecision] = (
        {"emissary_error_status": state.error_status} if state.error_status is not None else {}
    )
    return {**decided, **reason, **fallback, **status}


def _message_logging_off(request_kwargs: Mapping[str, object]) -> bool:
    return is_redacted_no_log_call(request_kwargs) or any(
        should_redact_message_logging(
            {"litellm_params": request_kwargs, "standard_callback_dynamic_params": own_settings}
        )
        for own_settings in (None, initialize_standard_callback_dynamic_params(dict(request_kwargs)))
    )


class EmissaryRouter:
    def __init__(
        self,
        model_name: str,
        config: EmissaryRouterConfig,
        client: EmissaryRouting,
        template: RouterConfigTemplate,
        breaker: ConsecutiveFailureBreaker | None,
    ) -> None:
        self.model_name = model_name
        self.config = config
        self.client = client
        self.strategy_key: Final = uuid.uuid4().hex
        self._template: Final = template
        self._breaker: Final = breaker
        self._log_throttle: Final = RedisTimeoutLogThrottle(_LOG_INTERVAL_SECONDS)
        self._effort_routing: Final = MappingProxyType(
            {mapping.model_group: mapping.effort_routing for mapping in config.models}
        )
        self._default_pick: Final = EmissaryPick(label=config.default, model_group=config.default_group)

    def _log(self, level: int, message: str, *args: object) -> None:
        if self._log_throttle.admit() is None:
            verbose_router_logger.debug(message, *args)
            return
        verbose_router_logger.log(level, message, *args)

    def _fallback(
        self,
        trace_id: str | None,
        reason: EmissaryFallbackReason,
        error_status: int | None = None,
        decided: EmissaryRouteResponse | None = None,
        redact: bool = False,
    ) -> EmissaryRouteState:
        return EmissaryRouteState(
            router_model_name=self.model_name,
            strategy_key=self.strategy_key,
            trace_id=trace_id,
            decision_id=decided.decision_id if decided is not None else None,
            reason=decided.reason if decided is not None and not redact else None,
            picks=(self._default_pick,),
            warnings=tuple(warning.code for warning in decided.warnings) if decided is not None else (),
            fallback_reason=reason,
            error_status=error_status,
            calls=0,
        )

    def _failed(self, trace_id: str | None, failure: EmissaryCallFailure, redact: bool) -> EmissaryRouteState:
        if self._breaker is not None and failure.reason in COUNTED_FAILURES:
            self._breaker.record_failure()
        elif self._breaker is not None:
            self._breaker.record_success()
        if failure.reason in ("unauthorized", "invalid_router_config"):
            self._log(
                logging.ERROR,
                "emissary router %s: /v1/route failed with %s (status %s): %s",
                self.model_name,
                failure.reason,
                failure.status,
                "details hidden because message logging is off" if redact else failure.detail,
            )
        return self._fallback(trace_id, failure.reason, error_status=failure.status)

    def _decided(self, trace_id: str | None, response: EmissaryRouteResponse, redact: bool) -> EmissaryRouteState:
        if self._breaker is not None:
            self._breaker.record_success()
        if response.warnings:
            self._log(
                logging.WARNING,
                "emissary router %s: Emissary warnings: %s",
                self.model_name,
                "; ".join(
                    warning.code if redact else f"{warning.code}: {warning.message}" for warning in response.warnings
                ),
            )
        labels: Final = self.config.label_by_group
        dropped: Final = tuple(c.model_id for c in response.candidates if c.model_id not in labels)
        if dropped:
            verbose_router_logger.warning(
                "emissary router %s: dropped %d candidates for unmapped model groups%s",
                self.model_name,
                len(dropped),
                "" if redact else f" {dropped}",
            )
        first_by_group: Final = {c.model_id: c for c in reversed(response.candidates)}
        picks: Final = tuple(
            EmissaryPick(label=labels[c.model_id], model_group=c.model_id, confidence=c.confidence, effort=c.effort)
            for c in response.candidates
            if c.model_id in labels and first_by_group[c.model_id] is c
        )
        if not picks:
            return self._fallback(trace_id, "no_mapped_candidate", decided=response, redact=redact)
        return EmissaryRouteState(
            router_model_name=self.model_name,
            strategy_key=self.strategy_key,
            trace_id=trace_id,
            decision_id=response.decision_id,
            reason=None if redact else response.reason,
            picks=picks,
            warnings=tuple(warning.code for warning in response.warnings),
            fallback_reason=None,
            error_status=None,
            calls=0,
        )

    async def _decide(
        self,
        model: str,
        request_kwargs: Mapping[str, object],
        messages: Sequence[Mapping[str, object]] | None,
        input: object,
        trace_id: str | None,
    ) -> EmissaryRouteState:
        try:
            body: Final = route_body(
                template=self._template.current(),
                model=model,
                messages=messages,
                input=input,
                request_kwargs=request_kwargs,
            )
            outcome: Final = await self.client.route(body)
        except Exception as error:  # noqa: BLE001  # a routing bug must serve the default, never fail the request
            self._log(
                logging.ERROR,
                "emissary router %s: routing raised %s; serving the default",
                self.model_name,
                type(error).__name__,
            )
            return self._fallback(trace_id, "invalid_response")
        match outcome:
            case EmissaryCallFailure() as failure:
                return self._failed(trace_id, failure, _message_logging_off(request_kwargs))
            case EmissaryRouteResponse() as response:
                return self._decided(trace_id, response, _message_logging_off(request_kwargs))

    async def _new_state(
        self,
        model: str,
        request_kwargs: Mapping[str, object],
        messages: Sequence[Mapping[str, object]] | None,
        input: object,
        call_type: str | None,
    ) -> EmissaryRouteState:
        trace: Final = request_kwargs.get("litellm_trace_id")
        trace_id: Final = trace if isinstance(trace, str) else None
        if call_type not in SUPPORTED_CALL_TYPES:
            return self._fallback(trace_id, "unsupported_request_type")
        if self._breaker is not None and not self._breaker.allow():
            return self._fallback(trace_id, "circuit_open")
        return await self._decide(model, request_kwargs, messages, input, trace_id)

    def _response(
        self,
        pick: EmissaryPick,
        index: int,
        state: EmissaryRouteState,
        messages: Sequence[Mapping[str, object]] | None,
    ) -> PreRoutingHookResponse:
        pin_effort: Final = pick.effort is not None and self._effort_routing.get(pick.model_group, False)
        decision: Final[StandardLoggingRoutingDecision] = {
            "router_type": "emissary",
            "router_model_name": self.model_name,
            "routed_model": pick.model_group,
            "emissary_router_model": self.config.router_model,
            "emissary_attempt": index,
            "emissary_candidates": tuple(_logged(candidate) for candidate in state.picks),
            "emissary_warnings": state.warnings,
            **_outcome(state),
        }
        return PreRoutingHookResponse(
            model=pick.model_group,
            messages=[dict(message) for message in messages] if messages is not None else None,
            routing_decision=decision,
            litellm_params={"reasoning_effort": pick.effort} if pin_effort else None,
        )

    async def async_pre_routing_hook(
        self,
        model: str,
        request_kwargs: Mapping[str, object],
        messages: Sequence[Mapping[str, object]] | None = None,
        input: object = None,
        specific_deployment: bool | None = False,
        call_type: str | None = None,
    ) -> PreRoutingHookResponse | None:
        if model != self.model_name:
            return None
        stored: Final = read_route_state(request_kwargs)
        current: Final = (
            stored if stored is not None and stored.trace_id == request_kwargs.get("litellm_trace_id") else None
        )
        if current is not None and current.router_model_name != self.model_name:
            upstream: Final = self._fallback(current.trace_id, "decided_upstream")
            return self._response(self._default_pick, 0, upstream, messages)
        groups: Final = self.config.label_by_group
        trusted: Final = (
            current if current is not None and all(pick.model_group in groups for pick in current.picks) else None
        )
        state: Final = (
            trusted if trusted is not None else await self._new_state(model, request_kwargs, messages, input, call_type)
        )
        index: Final = min(state.calls, len(state.picks) - 1)
        if isinstance(request_kwargs, dict):
            write_route_state(request_kwargs, state.model_copy(update={"calls": state.calls + 1}))
        return self._response(state.picks[index], index, state, messages)
