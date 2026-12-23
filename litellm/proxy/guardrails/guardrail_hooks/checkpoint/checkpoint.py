"""Check Point AI Guardrails on LiteLLM's unified guardrail path.

Every supported endpoint reaches `apply_guardrail` through its guardrail translation, so Check Point always screens
an OpenAI Chat Completions view of the call and the translation writes any rewrite back in the endpoint's format.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from itertools import chain
from typing import (
    TYPE_CHECKING,
    Final,
    Literal,
    TypeGuard,  # noqa: TID251  # _conforms narrows only what its TypeAdapter accepted
    TypeVar,
)

from fastapi import HTTPException
from pydantic import JsonValue, TypeAdapter, ValidationError

import litellm
from litellm._logging import verbose_proxy_logger
from litellm.integrations.custom_guardrail import (
    CustomGuardrail,
    log_guardrail_information,  # pyright: ignore[reportUnknownVariableType]  # decorator is untyped upstream
)
from litellm.litellm_core_utils.api_route_to_call_types import get_call_types_for_route
from litellm.litellm_core_utils.core_helpers import as_str_mapping, get_metadata_variable_name_from_kwargs
from litellm.llms import get_guardrail_translation_mapping
from litellm.llms.custom_httpx.http_handler import get_async_httpx_client, httpxSpecialProvider
from litellm.proxy.common_utils.callback_utils import (
    add_guardrail_scan_id,
    add_guardrail_to_applied_guardrails_header,
)
from litellm.secret_managers.main import get_secret_str
from litellm.types.guardrails import GuardrailEventHooks, Mode, SupportedGuardrailIntegrations
from litellm.types.llms.openai import AllMessageValues, ChatCompletionToolParam
from litellm.types.proxy.guardrails.guardrail_hooks.checkpoint import CheckPointGuardrailConfigModel
from litellm.types.utils import ChatCompletionMessageToolCall, GenericGuardrailAPIInputs

from . import screening
from .errors import Blocked, Failure, ScreeningFailed, ScreeningUnavailable

if TYPE_CHECKING:
    from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
    from litellm.types.guardrails import LitellmParams
    from litellm.types.utils import GuardrailStatus


_PROVIDER: Final = SupportedGuardrailIntegrations.CHECKPOINT.value
_DEFAULT_TIMEOUT_SECONDS: Final = 60.0
_DEFAULT_API_BASE: Final = "https://api.lakera.ai"
_API: Final = "openai.v1.chat_completions"
_BLOCK_MESSAGE: Final = "Violated Check Point guardrail policy"
_SKIP_FLAGS: Final = ("skip_system_message_in_guardrail", "skip_tool_message_in_guardrail", "scan_only_tool_results")
# Guardrail settings LiteLLM's translations read to decide what goes into a request view.
_VIEW_SETTINGS: Final = (*_SKIP_FLAGS, "scan_tool_calls_as_text")
_NO_REQUEST_VIEW: Final = ScreeningFailed("Check Point can't see the request this answer belongs to")
_DIFFERENT_SHAPE: Final = "Check Point returned a rewrite of a different shape"
_INVALID_REWRITE: Final = "Check Point returned an invalid rewrite"
_MESSAGES: Final = TypeAdapter(list[AllMessageValues])
_TOOLS: Final = TypeAdapter(list[ChatCompletionToolParam])
_TOOL_CALLS: Final = TypeAdapter(list[ChatCompletionMessageToolCall])
_T = TypeVar("_T")


class CheckPointGuardrail(CustomGuardrail):
    records_own_guardrail_information = True

    def __init__(self, *, guardrail_name: str, litellm_params: LitellmParams) -> None:
        super().__init__(  # pyright: ignore[reportUnknownMemberType]  # CustomGuardrail also accepts untyped kwargs
            guardrail_name=guardrail_name,
            supported_event_hooks=self.get_supported_event_hooks(),
            event_hook=_event_hook(litellm_params.mode),
            default_on=litellm_params.default_on or False,
        )
        skipped_flag: Final = _skipped_messages_flag(litellm_params)
        if skipped_flag is not None:
            raise ValueError(f"Check Point screens the whole conversation, so {skipped_flag} is not supported")
        self.api_key = litellm_params.api_key or get_secret_str("CHECKPOINT_API_KEY")
        self.api_base = litellm_params.api_base or get_secret_str("CHECKPOINT_API_BASE") or _DEFAULT_API_BASE
        self.project_id = litellm_params.project_id or get_secret_str("CHECKPOINT_PROJECT_ID")
        self.labels: Mapping[str, object] = as_str_mapping(litellm_params.metadata) or {}  # pyright: ignore[reportUnknownMemberType, reportUnknownArgumentType]  # a sibling config declares metadata as a bare dict
        self.extra_headers = tuple(litellm_params.extra_headers or ())
        self.timeout = litellm_params.timeout or _DEFAULT_TIMEOUT_SECONDS
        self.unreachable_fallback = litellm_params.unreachable_fallback
        self.fail_on_error = litellm_params.fail_on_error is not False
        # Read by LiteLLM's streaming hook to screen each stream once, when it ends. The setting stays an undeclared
        # extra, because Bedrock and Noma read their own copy from the extras of the shared LitellmParams.
        extras: Final = litellm_params.model_extra or {}
        self.streaming_buffer_until_moderated = extras.get("streaming_buffer_until_moderated") is not False
        self.streaming_end_of_stream_only = True
        self.async_handler = get_async_httpx_client(llm_provider=httpxSpecialProvider.GuardrailCallback)

    @staticmethod
    def get_config_model() -> type[CheckPointGuardrailConfigModel]:
        return CheckPointGuardrailConfigModel

    @classmethod
    def get_supported_event_hooks(cls) -> list[GuardrailEventHooks]:  # mutable-ok: overrides CustomGuardrail
        # `apply_guardrail` can't tell a during-call screening from a pre-call one, and a during-call rewrite
        # would race the provider call.
        return [GuardrailEventHooks.pre_call, GuardrailEventHooks.post_call]

    def scans_all_response_texts_in_one_call(self) -> bool:
        return True

    @log_guardrail_information
    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: dict[str, object],  # mutable-ok: matches CustomGuardrail.apply_guardrail
        input_type: Literal["request", "response"],
        logging_obj: LiteLLMLoggingObj | None = None,
    ) -> GenericGuardrailAPIInputs:
        outcome: Final = (
            await self._screen_request(inputs, request_data)
            if input_type == "request"
            else await self._screen_response(inputs, request_data)
        )
        match outcome:
            case Blocked():
                raise _http_error(outcome)
            case ScreeningFailed() | ScreeningUnavailable():
                if self.fail_on_error:
                    raise _http_error(outcome)
                verbose_proxy_logger.critical(
                    "%s: Check Point screening failed (%s), the %s passes unscreened",
                    self.guardrail_name,
                    outcome.message,
                    input_type,
                )
                return inputs
            case _:
                return outcome

    async def _screen_request(
        self,
        inputs: GenericGuardrailAPIInputs,
        data: dict[str, object],  # mutable-ok: the request dict the hooks write into
    ) -> GenericGuardrailAPIInputs | Failure:
        verdict: Final = await self._screen(
            GuardrailEventHooks.pre_call, data, _chat_request(inputs, inputs.get("model"))
        )
        if not isinstance(verdict, screening.Verdict):
            return inputs if verdict is None else verdict
        if verdict.action in ("allow", "monitor"):
            return inputs
        if verdict.action == "block":
            return _blocked(verdict)
        rewritten_request: Final = verdict.llm_request or {}
        rewritten: Final = rewritten_request.get("messages")
        if not isinstance(rewritten, list):
            return ScreeningFailed("Check Point returned no request rewrite", verdict.screening_id)
        tools_update: Final = _tools_update(inputs, rewritten_request, verdict.screening_id)
        if isinstance(tools_update, ScreeningFailed):
            return tools_update
        if inputs.get("structured_messages"):
            if not _conforms(rewritten, _MESSAGES):
                return ScreeningFailed(_INVALID_REWRITE, verdict.screening_id)
            return {**inputs, "structured_messages": rewritten, **tools_update}
        texts: Final = _texts(rewritten, len(inputs.get("texts") or []), verdict.screening_id)
        return texts if isinstance(texts, ScreeningFailed) else {**inputs, "texts": texts, **tools_update}

    async def _screen_response(
        self,
        inputs: GenericGuardrailAPIInputs,
        data: dict[str, object],  # mutable-ok: the request dict the hooks write into
    ) -> GenericGuardrailAPIInputs | Failure:
        texts: Final = inputs.get("texts") or []
        tool_calls: Final = inputs.get("tool_calls") or []
        model: Final = inputs.get("model") or data.get("model")
        request_view: Final = await _request_view(self, data)
        if isinstance(request_view, ScreeningFailed):
            return request_view
        verdict: Final = await self._screen(
            GuardrailEventHooks.post_call,
            data,
            _chat_request(request_view, model),
            _chat_response(model, texts, tool_calls),
        )
        if not isinstance(verdict, screening.Verdict):
            return inputs if verdict is None else verdict
        if verdict.action in ("allow", "monitor"):
            return inputs
        if verdict.action == "block":
            return _blocked(verdict)
        message: Final = _response_message(verdict.llm_response)
        if message is None:
            return ScreeningFailed("Check Point returned no response rewrite", verdict.screening_id)
        rewritten_texts: Final = _texts((message,), len(texts), verdict.screening_id)
        if isinstance(rewritten_texts, ScreeningFailed):
            return rewritten_texts
        rewritten_calls: Final = message.get("tool_calls") or []
        # LiteLLM keeps the original tool calls when their number changes, so such a rewrite can't apply.
        if not isinstance(rewritten_calls, list) or len(rewritten_calls) != len(tool_calls):
            return ScreeningFailed(_DIFFERENT_SHAPE, verdict.screening_id)
        if not tool_calls:
            return {**inputs, "texts": rewritten_texts}
        calls: Final = _validated(_TOOL_CALLS, rewritten_calls, verdict.screening_id)
        if isinstance(calls, ScreeningFailed):
            return calls
        return {**inputs, "texts": rewritten_texts, "tool_calls": calls}

    async def _screen(
        self,
        event: GuardrailEventHooks,
        data: dict[str, object],  # mutable-ok: the request dict the hooks write into
        request: Mapping[str, object],
        response: Mapping[str, object] | None = None,
    ) -> screening.Verdict | ScreeningFailed | ScreeningUnavailable | None:
        """None when Check Point is unreachable and the guardrail fails open."""
        payload: Final = screening.screening_request(
            api=_API,
            request=request,
            response=response,
            project_id=self.project_id,
            data=data,
            metadata=_metadata(data),
            labels=self.labels,
            guardrail_name=self.guardrail_name,
            extra_headers=self.extra_headers,
        )
        add_guardrail_to_applied_guardrails_header(request_data=data, guardrail_name=self.guardrail_name)
        verdict: Final = await screening.screen(
            self.async_handler,
            url=f"{self.api_base.rstrip('/')}/llm/v1/screen",
            api_key=self.api_key,
            payload=payload,
            timeout=self.timeout,
        )
        if isinstance(verdict, ScreeningFailed):
            return verdict
        if isinstance(verdict, ScreeningUnavailable):
            self._log(data, event, {"error": verdict.message}, "guardrail_failed_to_respond")
            if self.unreachable_fallback != "fail_open":
                return verdict
            verbose_proxy_logger.critical(
                "%s: Check Point screening unavailable (%s), %s passes unscreened",
                self.guardrail_name,
                verdict.message,
                event,
            )
            return None
        add_guardrail_scan_id(
            data, verdict.screening_id, guardrail_name=self.guardrail_name, provider=_PROVIDER, stage=event
        )
        self._log(
            data,
            event,
            verdict.model_dump(include={"action", "screening_id", "breakdown"}, exclude_none=True),
            "success" if verdict.action == "allow" else "guardrail_flagged",
        )
        return verdict

    def _log(
        self,
        data: dict[str, object],  # mutable-ok: the request dict the hooks write into
        event: GuardrailEventHooks,
        result: Mapping[str, object],
        status: GuardrailStatus,
    ) -> None:
        self.add_standard_logging_guardrail_information_to_request_data(  # pyright: ignore[reportUnknownMemberType]  # untyped base helper
            request_data=data,
            event_type=event,
            guardrail_provider=_PROVIDER,
            guardrail_json_response=result,
            guardrail_status=status,
        )


def _event_hook(
    mode: str | Sequence[str] | Mode,
) -> GuardrailEventHooks | list[GuardrailEventHooks] | Mode:  # mutable-ok: CustomGuardrail takes event_hook as a list
    if isinstance(mode, str):
        return GuardrailEventHooks(mode)
    if isinstance(mode, Mode):
        return mode
    return [GuardrailEventHooks(item) for item in mode]


def _metadata(data: Mapping[str, object]) -> Mapping[str, object]:
    return as_str_mapping(data.get(get_metadata_variable_name_from_kwargs(data))) or {}


def _chat_request(view: GenericGuardrailAPIInputs, model: object) -> Mapping[str, object]:
    """A request view as a Chat Completions request. Text-only views become one user message per text."""
    messages: Final = view.get("structured_messages") or [
        {"role": "user", "content": text} for text in view.get("texts") or []
    ]
    tools: Final = view.get("tools")
    return {"model": model if isinstance(model, str) else "", "messages": messages} | (
        {"tools": tools} if tools else {}
    )


def _chat_response(model: object, texts: Sequence[str], tool_calls: Sequence[object]) -> Mapping[str, object]:
    """One assistant message holding each text as its own part, so a rewrite maps back by position."""
    message: Final = {"role": "assistant", "content": [{"type": "text", "text": text} for text in texts] or None}
    return {
        "id": "checkpoint-screening",
        "object": "chat.completion",
        "created": 0,
        "model": model if isinstance(model, str) else "",
        "choices": [
            {
                "index": 0,
                "finish_reason": "tool_calls" if tool_calls else "stop",
                "message": message | ({"tool_calls": tool_calls} if tool_calls else {}),
            }
        ],
    }


# Response screening needs the request in the same view request screening gets, tool definitions converted to
# Chat Completions included. LiteLLM builds that view only inside its translations, which hand it out solely by
# calling `apply_guardrail`. So the route's translation runs again on a scratch copy of the request, with a stand-in
# guardrail that captures the view and stops the translation before anything is screened or written back.
class _CapturedRequestView(Exception):
    def __init__(self, view: GenericGuardrailAPIInputs) -> None:
        super().__init__()
        self.view = view


class _RequestViewCapture(CustomGuardrail):
    records_own_guardrail_information = True

    def __init__(self, guardrail: CustomGuardrail) -> None:
        super().__init__(guardrail_name=guardrail.guardrail_name)  # pyright: ignore[reportUnknownMemberType]  # CustomGuardrail also accepts untyped kwargs
        for setting in _VIEW_SETTINGS:
            setattr(self, setting, getattr(guardrail, setting, None))

    @log_guardrail_information
    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: dict[str, object],  # mutable-ok: matches CustomGuardrail.apply_guardrail
        input_type: Literal["request", "response"],
        logging_obj: LiteLLMLoggingObj | None = None,
    ) -> GenericGuardrailAPIInputs:
        raise _CapturedRequestView(inputs)


async def _request_view(
    guardrail: CustomGuardrail, data: Mapping[str, object]
) -> GenericGuardrailAPIInputs | ScreeningFailed:
    """LiteLLM's view of the request for the route the client called, empty when it has nothing to screen.

    Fails when LiteLLM has no view of the route, so an answer is never screened without its prompt.
    """
    metadata: Final = _metadata(data)
    route: Final = metadata.get("user_api_key_request_route")
    call_types: Final = get_call_types_for_route(route) if isinstance(route, str) else None
    if not call_types:
        return _NO_REQUEST_VIEW
    try:
        translation: Final = get_guardrail_translation_mapping(call_types[0])()
    except ValueError:
        return _NO_REQUEST_VIEW
    # The stand-in's own guardrail logging lands in the scratch metadata, never on the real request.
    scratch: Final = {key: value for key, value in data.items() if key != "litellm_logging_obj"} | {
        get_metadata_variable_name_from_kwargs(data): dict(metadata)
    }
    try:
        await translation.process_input_messages(data=scratch, guardrail_to_apply=_RequestViewCapture(guardrail))
    except _CapturedRequestView as captured:
        return captured.view
    return GenericGuardrailAPIInputs()


def _response_message(response: Mapping[str, JsonValue] | None) -> Mapping[str, JsonValue] | None:
    choices: Final = response.get("choices") if response else None
    first: Final = choices[0] if isinstance(choices, list) and choices else None
    message: Final = first.get("message") if isinstance(first, dict) else None
    return message if isinstance(message, dict) else None


def _part_text(part: JsonValue) -> str | None:
    text: Final = part.get("text") if isinstance(part, dict) else None
    return text if isinstance(text, str) else None


def _message_texts(message: JsonValue | Mapping[str, JsonValue]) -> tuple[str, ...]:
    content: Final = message.get("content") if isinstance(message, Mapping) else None
    if isinstance(content, str):
        return (content,)
    if isinstance(content, list):
        return tuple(text for text in map(_part_text, content) if text is not None)
    return ()


def _texts(
    messages: Sequence[JsonValue | Mapping[str, JsonValue]], count: int, screening_id: str | None
) -> list[str] | ScreeningFailed:  # mutable-ok: GenericGuardrailAPIInputs.texts is a list
    """The text of each message, or of each text part of its content, in order."""
    texts: Final = list(chain.from_iterable(map(_message_texts, messages)))
    if len(texts) != count:
        return ScreeningFailed(_DIFFERENT_SHAPE, screening_id)
    return texts


def _validated(adapter: TypeAdapter[_T], rewrite: JsonValue, screening_id: str | None) -> _T | ScreeningFailed:
    try:
        return adapter.validate_python(rewrite)
    except ValidationError:
        return ScreeningFailed(_INVALID_REWRITE, screening_id)


def _tools_update(
    inputs: GenericGuardrailAPIInputs, rewritten_request: Mapping[str, JsonValue], screening_id: str | None
) -> GenericGuardrailAPIInputs | ScreeningFailed:
    if not inputs.get("tools") or "tools" not in rewritten_request:
        return GenericGuardrailAPIInputs()
    tools: Final = rewritten_request["tools"]
    if not _conforms(tools, _TOOLS):
        return ScreeningFailed(_INVALID_REWRITE, screening_id)
    return GenericGuardrailAPIInputs(tools=tools)


def _conforms(rewrite: object, adapter: TypeAdapter[_T]) -> TypeGuard[_T]:  # guard-ok: the adapter validates the value
    """Checks a rewrite without replacing it with the validated copy, which turns `Iterable` content into one-shot
    iterators and drops keys the TypedDicts don't declare."""
    try:
        _ = adapter.validate_python(rewrite)
    except ValidationError:
        return False
    return True


def _blocked(verdict: screening.Verdict) -> Blocked:
    return Blocked(_BLOCK_MESSAGE, verdict.screening_id)


def _http_error(failure: Failure) -> HTTPException:
    detail: Final = {"error": failure.message}
    status: Final = 400 if isinstance(failure, Blocked) else 502
    return HTTPException(status, detail | {"screening_id": failure.screening_id} if failure.screening_id else detail)


def _flag_enabled(litellm_params: LitellmParams, flag: str) -> bool:
    """A flag left unset on the guardrail falls back to LiteLLM's global default, as the translations do."""
    configured: Final[object] = getattr(litellm_params, flag, None)
    return bool(getattr(litellm, flag, False) if configured is None else configured)


def _skipped_messages_flag(litellm_params: LitellmParams) -> str | None:
    return next((flag for flag in _SKIP_FLAGS if _flag_enabled(litellm_params, flag)), None)
