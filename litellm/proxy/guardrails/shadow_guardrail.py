import copy
from collections.abc import AsyncGenerator, AsyncIterable, Awaitable, Callable, Mapping
from typing import Final, Protocol, TypeVar

from litellm.integrations.custom_guardrail import CustomGuardrail, is_guardrail_intervention
from litellm.litellm_core_utils.core_helpers import (
    as_object_list,
    as_str_mapping,
    get_metadata_variable_name_from_kwargs,
)
from litellm.types.guardrails import GuardrailEventHooks
from litellm.types.utils import GuardrailStatus

_VERDICTS: Final = "standard_logging_guardrail_information"
_LIVE_REQUEST_OBJECTS: Final = frozenset(("litellm_logging_obj", "guardrail_to_apply"))
_Chunk = TypeVar("_Chunk")


class _ShadowStreamHook(Protocol[_Chunk]):
    def __call__(
        self,
        *,
        request_data: dict[str, object],  # mutable-ok: disposable hook payload
        response: AsyncIterable[_Chunk],
    ) -> AsyncIterable[_Chunk]: ...


def _shadow_request(data: Mapping[str, object]) -> dict[str, object]:  # mutable-ok: disposable hook payload
    return {
        key: _shadow_metadata(value) if key in ("metadata", "litellm_metadata") else copy.deepcopy(value)
        for key, value in data.items()
        if key not in _LIVE_REQUEST_OBJECTS
    }


def _shadow_metadata(value: object) -> object:
    metadata: Final = as_str_mapping(value)
    if metadata is None:
        return copy.deepcopy(value)
    return {
        key: copy.deepcopy(item) for key, item in metadata.items() if key not in (_VERDICTS, "litellm_parent_otel_span")
    }


def _recorded_statuses(data: Mapping[str, object]) -> tuple[object, ...]:
    metadata: Final = as_str_mapping(data.get(get_metadata_variable_name_from_kwargs(data)))
    entries: Final = as_object_list(metadata.get(_VERDICTS)) if metadata is not None else None
    verdicts: Final = (as_str_mapping(entry) for entry in entries or ())
    return tuple(verdict.get("guardrail_status") for verdict in verdicts if verdict is not None)


def _exception_status(error: Exception) -> GuardrailStatus:
    return "shadow_would_block" if is_guardrail_intervention(error) else "shadow_failed"


def _shadow_status(result: object, statuses: tuple[object, ...], event: GuardrailEventHooks) -> GuardrailStatus | None:
    if "guardrail_intervened" in statuses or (event == GuardrailEventHooks.pre_call and isinstance(result, str)):
        return "shadow_would_block"
    if isinstance(result, Exception):
        return _exception_status(result)
    if "guardrail_failed_to_respond" in statuses:
        return "shadow_failed"
    if statuses and all(verdict == "not_run" for verdict in statuses):
        return None
    return "shadow_passed"


async def _evaluate_shadow(
    data: Mapping[str, object],
    event: GuardrailEventHooks,
    evaluate: Callable[[dict[str, object]], Awaitable[object]],  # mutable-ok: hook receives a disposable copy
) -> GuardrailStatus | None:
    try:
        scratch: Final = _shadow_request(data)
        result: Final = await evaluate(scratch)
    except Exception as error:  # noqa: BLE001  # a shadow verdict must not affect the live request
        return _exception_status(error)
    return _shadow_status(result, _recorded_statuses(scratch), event)


class ShadowGuardrail:
    @staticmethod
    async def stream(
        guardrail: CustomGuardrail,
        data: dict[str, object],  # mutable-ok: guardrail verdicts are appended to the request metadata
        upstream: AsyncIterable[_Chunk],
        evaluate: _ShadowStreamHook[_Chunk],
    ) -> AsyncGenerator[_Chunk, None]:
        scanned: Final[list[_Chunk]] = []  # mutable-ok: accumulate private copies until the stream ends
        copy_error: Exception | None = None  # rebind-ok: first copy failure is reported at stream end
        async for chunk in upstream:
            if copy_error is None:
                try:
                    scanned.append(copy.deepcopy(chunk))
                except Exception as error:  # noqa: BLE001  # copying a shadow chunk cannot stop the live stream
                    copy_error = error
            yield chunk

        async def copied_stream() -> AsyncGenerator[_Chunk, None]:
            for item in scanned:
                yield item

        async def scan(scratch: dict[str, object]) -> None:  # mutable-ok: disposable hook payload
            if copy_error is not None:
                raise copy_error
            async for _ in evaluate(request_data=scratch, response=copied_stream()):
                pass

        if scanned or copy_error is not None:
            await ShadowGuardrail.run(guardrail, data, GuardrailEventHooks.post_call, scan)

    @staticmethod
    async def run(
        guardrail: CustomGuardrail,
        data: dict[str, object],  # mutable-ok: guardrail verdicts are appended to the request metadata
        event: GuardrailEventHooks,
        evaluate: Callable[[dict[str, object]], Awaitable[object]],  # mutable-ok: hook receives a disposable copy
    ) -> None:
        status: Final = await _evaluate_shadow(data, event, evaluate)
        if status is None:
            return
        guardrail.add_standard_logging_guardrail_information_to_request_data(  # pyright: ignore[reportUnknownMemberType]  # logging accepts the legacy request dict
            guardrail_json_response=None,
            request_data=data,
            guardrail_status=status,
            event_type=event,
            tracing_detail={"guardrail_id": guardrail.shadow_guardrail_id},
        )
