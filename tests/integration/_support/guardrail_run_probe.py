"""A user guardrail whose request scripts the run it logs, so a test controls the duration, status and guardrail id of
every entry the Guardrails Monitor rolls up.

The last user message carries ``guardrail-run:`` and then a JSON object keyed by input type, ``request`` for pre_call
and ``response`` for post_call. Each value may set ``status`` (default ``success``), a numeric ``duration`` in seconds (no
key logs no duration; ``NaN``, ``Infinity`` and ``-Infinity`` are read as floats) and ``guardrail_id``. A
``guardrail_intervened`` run blocks the request after it is logged, as a vendor block does."""

import json
from collections.abc import Mapping
from typing import Final, Literal

from fastapi import HTTPException

from litellm.integrations.custom_guardrail import CustomGuardrail
from litellm.types.guardrails import GuardrailEventHooks
from litellm.types.utils import GenericGuardrailAPIInputs, GuardrailStatus, GuardrailTracingDetail

MARKER: Final = "guardrail-run:"
_EVENTS: Final[Mapping[str, GuardrailEventHooks]] = {
    "request": GuardrailEventHooks.pre_call,
    "response": GuardrailEventHooks.post_call,
}
_STATUSES: Final[Mapping[str, GuardrailStatus]] = {
    "success": "success",
    "guardrail_intervened": "guardrail_intervened",
    "guardrail_flagged": "guardrail_flagged",
    "guardrail_failed_to_respond": "guardrail_failed_to_respond",
    "not_run": "not_run",
}


def _scripted_runs(request_data: Mapping[str, object]) -> Mapping[str, object]:
    messages: Final = request_data.get("messages")
    last: Final = messages[-1] if isinstance(messages, list) and messages else None
    content: Final = last.get("content") if isinstance(last, dict) else None
    if not isinstance(content, str) or MARKER not in content:
        return {}
    runs: Final = json.loads(content.split(MARKER, 1)[1])
    return runs if isinstance(runs, dict) else {}


class ScriptedRunGuardrail(CustomGuardrail):
    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: dict[
            str, object
        ],  # mutable-ok: the request the proxy hands every guardrail, logged into in place
        input_type: Literal["request", "response"],
        logging_obj: object = None,
    ) -> GenericGuardrailAPIInputs:
        run: Final = _scripted_runs(request_data).get(input_type)
        if not isinstance(run, dict):
            return inputs
        status: Final = _STATUSES[str(run.get("status", "success"))]
        scripted_duration: Final = run.get("duration")
        guardrail_id: Final = run.get("guardrail_id")
        tracing: Final[GuardrailTracingDetail | None] = (
            {"guardrail_id": guardrail_id} if isinstance(guardrail_id, str) else None
        )
        self.add_standard_logging_guardrail_information_to_request_data(
            guardrail_json_response={"scripted": input_type},
            request_data=request_data,
            guardrail_status=status,
            duration=float(scripted_duration) if isinstance(scripted_duration, int | float) else None,
            event_type=_EVENTS[input_type],
            tracing_detail=tracing,
        )
        if status == "guardrail_intervened":
            raise HTTPException(status_code=400, detail="blocked by the scripted guardrail run")
        return inputs
