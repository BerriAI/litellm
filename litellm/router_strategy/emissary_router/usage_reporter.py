from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Coroutine, Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING, Final, Protocol

from pydantic import BaseModel

from litellm._logging import verbose_router_logger
from litellm.integrations.custom_logger import CustomLogger
from litellm.litellm_core_utils.core_helpers import as_str_mapping, attribute_or_none, error_status_code
from litellm.litellm_core_utils.redact_messages import is_redacted_no_log_call
from litellm.responses.streaming_iterator import spawn_logging_task
from litellm.router_strategy.emissary_router.client import COUNTED_FAILURES
from litellm.router_strategy.emissary_router.config import EmissaryRouterConfig
from litellm.router_strategy.emissary_router.emissary_router import EmissaryRouting
from litellm.router_strategy.emissary_router.state import EmissaryPick, read_route_state

if TYPE_CHECKING:
    from litellm.types.proxy.auth.user_api_key_auth import UserAPIKeyAuth

REPORT_TIMEOUT_SECONDS: Final = 5.0
REPORT_RETRY_DELAYS_SECONDS: Final = (0.5, 1.0)
_SUCCESS_STATUS: Final = 200
_UNKNOWN_FAILURE_STATUS: Final = 500
_NO_FIELDS: Final[Mapping[str, object]] = MappingProxyType({})


class DecidingRouter(Protocol):
    @property
    def model_name(self) -> str: ...

    @property
    def config(self) -> EmissaryRouterConfig: ...

    @property
    def client(self) -> EmissaryRouting: ...

    @property
    def strategy_key(self) -> str: ...


@dataclass(frozen=True, slots=True)
class _Decision:
    decision_id: str
    last_served: EmissaryPick


def usage_payload(response_obj: object) -> Mapping[str, object]:
    if isinstance(response_obj, BaseModel):
        usage: Final = attribute_or_none(response_obj, "usage")
        return usage.model_dump(exclude_none=True) if isinstance(usage, BaseModel) else {}
    fields: Final = as_str_mapping(response_obj)
    usage_fields: Final = as_str_mapping(fields.get("usage")) if fields is not None else None
    return dict(usage_fields) if usage_fields is not None else {}


def _spawn_logging_task(report: Coroutine[object, object, None]) -> object:
    return spawn_logging_task(asyncio.get_running_loop(), report, task_name="emissary usage report")


def _deployment_id(litellm_params: Mapping[str, object]) -> str | None:
    model_info: Final = as_str_mapping(litellm_params.get("model_info"))
    deployment: Final = model_info.get("id") if model_info is not None else None
    return deployment if isinstance(deployment, str) else None


class EmissaryUsageReporter(CustomLogger):
    """Reports the model that served an Emissary-routed request, and its usage, to Emissary, which
    keeps the first report per decision and charges its fee on it. The report is sent in the
    background, so a slow Emissary never holds the request's later callbacks. A successful ``no-log``
    request isn't reported, not even when ``no_log_mode: redact`` runs the callbacks for it."""

    def __init__(
        self,
        router: DecidingRouter,
        group_of_deployment: Callable[[str], str | None],
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
        spawn: Callable[[Coroutine[object, object, None]], object] = _spawn_logging_task,
    ) -> None:
        super().__init__()
        self.strategy_key: Final = router.strategy_key
        self._router: Final = router
        self._group_of_deployment: Final = group_of_deployment
        self._sleep: Final = sleep
        self._spawn: Final = spawn

    async def async_log_success_event(
        self, kwargs: Mapping[str, object], response_obj: object, start_time: object, end_time: object
    ) -> None:
        try:
            litellm_params: Final = as_str_mapping(kwargs.get("litellm_params")) or _NO_FIELDS
            decision: Final = self._decision(litellm_params)
            if decision is None or is_redacted_no_log_call(litellm_params):
                return
            deployment: Final = _deployment_id(litellm_params)
            served: Final = self._group_of_deployment(deployment) if deployment is not None else None
            self._report(
                decision,
                served if served is not None else decision.last_served.model_group,
                usage_payload(response_obj),
                _SUCCESS_STATUS,
            )
        except Exception:  # noqa: BLE001  # a usage report must never break the request's logging
            self._log_report_failure()

    async def async_post_call_failure_hook(
        self,
        request_data: Mapping[str, object],
        original_exception: Exception,
        user_api_key_dict: UserAPIKeyAuth,
        traceback_str: str | None = None,
    ) -> None:
        try:
            decision: Final = self._decision(request_data)
            if decision is None:
                return
            self._report(
                decision,
                decision.last_served.model_group,
                {},
                error_status_code(original_exception, _UNKNOWN_FAILURE_STATUS),
            )
        except Exception:  # noqa: BLE001  # a usage report must never break the request's failure handling
            self._log_report_failure()

    def _decision(self, container: Mapping[str, object]) -> _Decision | None:
        state: Final = read_route_state(container)
        if state is None or state.strategy_key != self.strategy_key or state.decision_id is None:
            return None
        return _Decision(state.decision_id, state.picks[max(min(state.calls, len(state.picks)), 1) - 1])

    def _report(self, decision: _Decision, group: str, usage: Mapping[str, object], status: int) -> None:
        payload: Final = {
            "model": self._router.config.label_by_group.get(group, group),
            "usage": usage,
            "status": status,
        }
        _ = self._spawn(self._send_in_background(decision.decision_id, payload))

    async def _send_in_background(self, decision_id: str, payload: Mapping[str, object]) -> None:
        try:
            await self._send(decision_id, payload, REPORT_RETRY_DELAYS_SECONDS)
        except Exception:  # noqa: BLE001  # a background report has no caller to raise to
            self._log_report_failure()

    def _log_report_failure(self) -> None:
        verbose_router_logger.debug("emissary router %s: usage report failed", self._router.model_name, exc_info=True)

    async def _send(self, decision_id: str, payload: Mapping[str, object], retry_delays: tuple[float, ...]) -> None:
        failure: Final = await self._router.client.report_usage(decision_id, payload, REPORT_TIMEOUT_SECONDS)
        if failure is None:
            return
        if failure.reason not in COUNTED_FAILURES or not retry_delays:
            verbose_router_logger.debug(
                "emissary router %s: usage report for decision %s failed with %s (status %s)",
                self._router.model_name,
                decision_id,
                failure.reason,
                failure.status,
            )
            return
        await self._sleep(retry_delays[0])
        await self._send(decision_id, payload, retry_delays[1:])
