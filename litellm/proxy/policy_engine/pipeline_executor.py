"""
Pipeline Executor - Executes guardrail pipelines with conditional step logic.

Runs guardrails sequentially per pipeline step definitions, handling
pass/fail actions (allow, block, next, modify_response) and data forwarding.
"""

import copy
import time
from collections.abc import Callable, Mapping, Sequence
from types import MappingProxyType
from typing import TYPE_CHECKING, Final, Literal, TypeAlias, TypeVar, cast

from pydantic import BaseModel, TypeAdapter

import litellm
from litellm._logging import verbose_proxy_logger
from litellm.constants import LOGS_GUARDRAIL_INFORMATION_MARKER
from litellm.integrations.custom_guardrail import (
    CustomGuardrail,
    ModifyResponseException,
)
from litellm.integrations.custom_logger import CustomLogger, subclass_overrides_hook
from litellm.litellm_core_utils.core_helpers import (
    get_metadata_variable_name_from_kwargs,
    get_or_create_metadata_bucket,
    independent_snapshot,
)
from litellm.llms.base_llm.guardrail_translation.utils import UnappliableRequestRewrite
from litellm.proxy.common_utils.callback_utils import add_guardrail_to_applied_guardrails_header
from litellm.proxy.guardrails.guardrail_hooks.unified_guardrail.unified_guardrail import (
    UnifiedLLMGuardrails,
    inline_request_images,
)
from litellm.types.guardrails import GuardrailEventHooks
from litellm.types.proxy.policy_engine.pipeline_types import (
    DETECT_ONLY_PIPELINE_ACTIONS,
    PipelineExecutionResult,
    PipelineStep,
    PipelineStepResult,
)
from litellm.types.utils import CallTypesLiteral, GenericGuardrailAPIInputs, StandardLoggingGuardrailInformation

if TYPE_CHECKING:
    from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
    from litellm.llms.base_llm.guardrail_translation.base_translation import (
        BaseTranslation,
    )
    from litellm.proxy._types import UserAPIKeyAuth

try:
    from fastapi.exceptions import HTTPException
except ImportError:
    HTTPException = None

_LEGACY_HOOK_REPLACEMENT: Final = TypeAdapter(object)


class UndeliverableStreamRewrite(Exception):
    def __init__(self, guardrail_name: str, reason: str) -> None:
        super().__init__(guardrail_name, reason)
        self.guardrail_name: Final = guardrail_name
        self.reason: Final = reason

    def __str__(self) -> str:
        return (
            f"Guardrail '{self.guardrail_name}' rewrote the streamed response but the rewrite cannot be written "
            f"back to the stream: {self.reason}"
        )


def _tool_call_shape(tool_call: object) -> tuple[object, object]:
    plain: Final = tool_call.model_dump() if isinstance(tool_call, BaseModel) else tool_call
    function: Final = plain.get("function") if isinstance(plain, Mapping) else None
    if not isinstance(function, Mapping):
        return (None, None)
    return (function.get("name"), function.get("arguments"))


def _text_snapshot(texts: Sequence[str] | None) -> tuple[str, ...] | None:
    return None if texts is None else tuple(texts)


def _scanned_texts(texts: Sequence[str] | None) -> tuple[str, ...]:
    return tuple(texts or ())


def _tool_call_shapes(tool_calls: Sequence[object] | None) -> tuple[tuple[object, object], ...] | None:
    return None if tool_calls is None else tuple(_tool_call_shape(tool_call) for tool_call in tool_calls)


def _rewrote(sent: tuple[object, ...] | None, returned: tuple[object, ...] | None) -> bool:
    return sent is not None and returned is not None and returned != sent


def _count_change(sent: tuple[object, ...] | None, returned: tuple[object, ...] | None) -> tuple[int, int] | None:
    if sent is None or returned is None or len(returned) == len(sent):
        return None
    return (len(sent), len(returned))


def _tool_call_count_mismatch_reason(sent: Sequence[object] | None, returned: Sequence[object] | None) -> str | None:
    sent_count: Final = len(sent or ())
    returned_count: Final = len(returned or ())
    if sent_count == returned_count:
        return None
    return f"the legacy hook returned {returned_count} tool calls for a stream that carried {sent_count}"


_GuardrailMethodT = TypeVar("_GuardrailMethodT", bound=Callable[..., object])


def _logged_by_inner_guardrail(method: _GuardrailMethodT) -> _GuardrailMethodT:
    vars(method)[LOGS_GUARDRAIL_INFORMATION_MARKER] = True
    return method


class _StreamRewriteObserver(CustomGuardrail):
    """Stand-in handed to the endpoint translation in place of a streaming pipeline step's
    guardrail. It records whether the guardrail returned different output than it was given,
    which for guardrails like Bedrock's ANONYMIZED action is only known at runtime. Text and
    tool-call rewrites are deliverable on translations that write them back across the
    buffered chunks (``delivers_ended_stream_rewrites``); rewrites on any other translation or
    on a stream the client already received live, and a rewrite that drops or adds a tool
    call on any translation, are discarded by the executor, which releases the original chunks.
    With ``keeps_tool_calls`` the translation gets the tool calls back as it sent them.
    The inner guardrail's ``apply_guardrail`` already records the guardrail information
    and span, so the observer's stays out of ``log_guardrail_information``."""

    def __init__(self, inner: CustomGuardrail, *, keeps_tool_calls: bool = False) -> None:
        super().__init__(guardrail_name=inner.guardrail_name)
        self.inner: Final = inner
        self.keeps_tool_calls: Final = keeps_tool_calls
        self.rewrote_texts = False
        self.rewrote_tool_calls = False
        self.tool_call_count_change: tuple[int, int] | None = None

    def scans_all_response_texts_in_one_call(self) -> bool:
        return self.inner.scans_all_response_texts_in_one_call()

    def scans_each_text_separately(self) -> bool:
        return self.inner.scans_each_text_separately()

    def structured_messages_cover_full_request(self) -> bool:
        return self.inner.structured_messages_cover_full_request()

    @_logged_by_inner_guardrail
    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: dict[str, object],  # mutable-ok: matches CustomGuardrail.apply_guardrail
        input_type: Literal["request", "response"],
        logging_obj: "LiteLLMLoggingObj | None" = None,
    ) -> GenericGuardrailAPIInputs:
        sent_texts: Final = _text_snapshot(inputs.get("texts"))
        sent_tool_shapes: Final = _tool_call_shapes(inputs.get("tool_calls"))
        kept_tool_calls: Final = copy.deepcopy(inputs.get("tool_calls")) if self.keeps_tool_calls else None
        guarded: Final = await self.inner.apply_guardrail(
            inputs=inputs, request_data=request_data, input_type=input_type, logging_obj=logging_obj
        )
        outputs: Final[GenericGuardrailAPIInputs] = (
            guarded if kept_tool_calls is None else {**guarded, "tool_calls": kept_tool_calls}
        )
        returned_tool_shapes: Final = _tool_call_shapes(outputs.get("tool_calls"))
        self.rewrote_texts = self.rewrote_texts or _rewrote(sent_texts, _text_snapshot(outputs.get("texts")))
        self.rewrote_tool_calls = self.rewrote_tool_calls or _rewrote(sent_tool_shapes, returned_tool_shapes)
        self.tool_call_count_change = self.tool_call_count_change or _count_change(
            sent_tool_shapes, returned_tool_shapes
        )
        return outputs

    def rewrote_every_tool_call_in_place(self) -> bool:
        return self.rewrote_tool_calls and self.tool_call_count_change is None

    def discard_reason(self, rewrite_undeliverable_reason: str | None) -> str | None:
        if self.tool_call_count_change is not None:
            sent, returned = self.tool_call_count_change
            return (
                f"the guardrail returned {returned} tool calls for a stream that carried {sent}, and a rewrite "
                "that drops or adds a tool call cannot be written back"
            )
        if rewrite_undeliverable_reason is not None and (self.rewrote_texts or self.rewrote_tool_calls):
            return rewrite_undeliverable_reason
        return None


def _rewrite_undeliverable_reason(translation_delivers_rewrites: bool, stream_already_sent: bool) -> str | None:
    if stream_already_sent:
        return "the client already received the stream live"
    if not translation_delivers_rewrites:
        return "this endpoint's streaming pipeline does not write ended-stream rewrites back yet"
    return None


class _ScannedTextRecorder(CustomGuardrail):
    def __init__(self, guardrail_name: str) -> None:
        super().__init__(guardrail_name=guardrail_name)
        self.inputs: GenericGuardrailAPIInputs | None = None

    def scans_all_response_texts_in_one_call(self) -> bool:
        return True

    @_logged_by_inner_guardrail
    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: dict[str, object],  # mutable-ok: matches CustomGuardrail.apply_guardrail
        input_type: Literal["request", "response"],
        logging_obj: "LiteLLMLoggingObj | None" = None,
    ) -> GenericGuardrailAPIInputs:
        self.inputs = inputs
        return inputs


class _LegacyHookStreamAdapter(CustomGuardrail):
    """Runs a guardrail that only implements the legacy post-call hook (no unified
    ``apply_guardrail``, or ``use_native_lifecycle_hooks``) as a streaming pipeline step. The
    endpoint translation hands it the texts it scanned plus the assembled response under
    ``request_data["response"]``; the hook gets that response in the shape its route gives
    non-streaming hooks, an exception it raises ends the stream through the executor's
    fail/error classification, and the response it hands back, or the one it changed in place
    and returned ``None`` for, is re-scanned by the same translation so its texts reach the
    client through the translation's ended-stream write-back. Tool calls the hook rewrote go to the translation's
    tool-call write-back like a unified guardrail's. A replacement whose scanned texts or tool
    calls do not line up with the originals by count is undeliverable, so the executor releases
    the original chunks."""

    def __init__(
        self,
        inner: CustomGuardrail,
        endpoint_translation: "BaseTranslation",
        user_api_key_dict: "UserAPIKeyAuth",
    ) -> None:
        super().__init__(guardrail_name=inner.guardrail_name)
        self.inner: Final = inner
        self.endpoint_translation: Final = endpoint_translation
        self.user_api_key_dict: Final = user_api_key_dict

    def scans_all_response_texts_in_one_call(self) -> bool:
        return True

    def structured_messages_cover_full_request(self) -> bool:
        return self.inner.structured_messages_cover_full_request()

    @_logged_by_inner_guardrail
    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: dict[str, object],  # mutable-ok: matches CustomGuardrail.apply_guardrail
        input_type: Literal["request", "response"],
        logging_obj: "LiteLLMLoggingObj | None" = None,
    ) -> GenericGuardrailAPIInputs:
        hooked: Final = self.endpoint_translation.post_call_hook_response(request_data.get("response"))
        replacement: Final = _LEGACY_HOOK_REPLACEMENT.validate_python(
            await self.inner.async_post_call_success_hook(
                data=request_data,
                user_api_key_dict=self.user_api_key_dict,
                response=hooked,
            )
        )
        rewrite: Final = hooked if replacement is None else replacement
        if rewrite is None:
            return inputs
        rescanned: Final = await self._rescan(rewrite, logging_obj)
        guardrail_name: Final = self.guardrail_name or "unknown"
        if rescanned is None:
            raise UndeliverableStreamRewrite(
                guardrail_name, "the legacy hook's response could not be rescanned by this endpoint's translation"
            )
        rewritten: Final = rescanned.get("texts")
        returned_text_count: Final = len(_scanned_texts(rewritten))
        sent_text_count: Final = len(_scanned_texts(inputs.get("texts")))
        if returned_text_count != sent_text_count:
            raise UndeliverableStreamRewrite(
                guardrail_name,
                f"the legacy hook returned {returned_text_count} texts for a stream that carried {sent_text_count}",
            )
        sent_tool_calls: Final = inputs.get("tool_calls")
        rewritten_tool_calls: Final = rescanned.get("tool_calls")
        tool_call_count_mismatch: Final = _tool_call_count_mismatch_reason(sent_tool_calls, rewritten_tool_calls)
        if tool_call_count_mismatch is not None:
            raise UndeliverableStreamRewrite(guardrail_name, tool_call_count_mismatch)
        texts_update: Final[GenericGuardrailAPIInputs] = {"texts": rewritten} if rewritten else {}
        tool_calls_update: Final[GenericGuardrailAPIInputs] = (
            {"tool_calls": rewritten_tool_calls}
            if rewritten_tool_calls is not None
            and _rewrote(_tool_call_shapes(sent_tool_calls), _tool_call_shapes(rewritten_tool_calls))
            else {}
        )
        rewritten_inputs: Final[GenericGuardrailAPIInputs] = {**inputs, **texts_update, **tool_calls_update}
        return rewritten_inputs

    async def _rescan(
        self, response: object, logging_obj: "LiteLLMLoggingObj | None"
    ) -> GenericGuardrailAPIInputs | None:
        recorder: Final = _ScannedTextRecorder(self.guardrail_name or "unknown")
        await self.endpoint_translation.process_output_response(
            response=response,
            guardrail_to_apply=recorder,
            litellm_logging_obj=logging_obj,
            user_api_key_dict=self.user_api_key_dict,
        )
        return recorder.inputs


_PIPELINE_EVENT_HOOKS: Final = MappingProxyType(
    {
        "pre_call": GuardrailEventHooks.pre_call,
        "post_call": GuardrailEventHooks.post_call,
        "during_call": GuardrailEventHooks.during_call,
    }
)


def _pipeline_stream_scope_allows(
    callback: CustomGuardrail,
    hook_input: Mapping[str, object],
    mode: str,
    streaming_chunks: list[object] | None,
) -> bool:
    event_type: Final = _PIPELINE_EVENT_HOOKS.get(mode)
    if event_type is None:
        return True
    return callback.stream_scope_allows(
        hook_input if streaming_chunks is None else {**hook_input, "stream": True},
        event_type,
    )


def _prepare_hook_input(
    step: PipelineStep,
    callback: CustomGuardrail,
    data: dict,  # mutable-ok: same request-payload shape the hooks mutate
    raw_request_snapshot: dict[str, object] | None,  # mutable-ok: same request-payload shape as data
) -> tuple[dict[str, object], bool]:  # mutable-ok: returns that same request-payload dict
    """Inject the step's guardrail name into metadata so should_run_guardrail() allows it,
    and pick the payload the step scans: a scan_raw_request step evaluates the pristine
    pre-pipeline snapshot instead of `data` (which earlier pass_data steps in this same
    pipeline may have already rewritten), same reason the normal sequential/parallel
    guardrail loops do this."""
    if "metadata" not in data:
        data["metadata"] = {}
    data["metadata"]["guardrails"] = [step.guardrail]

    scans_raw_request: Final = callback.scan_raw_request
    hook_input: Final[dict] = (  # mutable-ok: same request-payload shape as data
        independent_snapshot(raw_request_snapshot) if scans_raw_request and raw_request_snapshot is not None else data
    )
    if hook_input is not data:
        hook_input.setdefault("metadata", {})["guardrails"] = [step.guardrail]
    return hook_input, scans_raw_request


async def _run_pre_call_hook(
    target: CustomLogger,
    callback: CustomGuardrail,
    data: dict[str, object],  # mutable-ok: the request payload the run is recorded on
    hook_input: dict[str, object],  # mutable-ok: same request-payload shape the hooks mutate
    user_api_key_dict: "UserAPIKeyAuth",
    call_type: str,
) -> dict[str, object] | None:
    try:
        response: Final = await target.async_pre_call_hook(
            user_api_key_dict=user_api_key_dict,
            cache=None,
            data=hook_input,
            call_type=call_type,
        )
    except Exception:
        callback.mark_pre_call_hook_ran(data, raised=True)
        raise
    callback.mark_pre_call_hook_ran(data)
    if not isinstance(response, dict):
        return None
    payload: Final = cast(dict[str, object], response)  # cast-ok: a pre_call hook returns the request payload
    callback.mark_pre_call_hook_ran(payload)
    return payload


def _name_step_that_ran(
    request_data: dict[str, object],  # mutable-ok: the request payload the step's name is recorded on
    metadata_key: Literal["metadata", "litellm_metadata"],
    guardrail_name: str,
) -> None:
    """Name a step that ran in the applied guardrails of the metadata bucket the pipeline's request started with."""
    existing: Final = request_data.get(metadata_key)
    bucket: Final[dict[str, object]] = (  # mutable-ok: the request's own metadata bucket, written in place
        cast("dict[str, object]", existing)  # cast-ok: metadata buckets are str-keyed
        if isinstance(existing, dict)
        else {}
    )
    request_data[metadata_key] = bucket  # rebind-ok: the step's name is recorded on the request payload
    add_guardrail_to_applied_guardrails_header(request_data={metadata_key: bucket}, guardrail_name=guardrail_name)


_ATTACHMENT_SCANNED_KEYS: Final = ("messages", "input")
_PAYLOAD_MAPPING: Final = TypeAdapter(Mapping[str, object])
_PAYLOAD_LIST: Final = TypeAdapter(list[object])


_CarryItem: TypeAlias = tuple[object, object, object, Callable[[object], None]]


def _collect_inlined_replacements(
    before: object, after: object
) -> tuple[Mapping[str, str], Mapping[str, Mapping[str, object]]]:
    from collections import deque

    string_replacements: Final[dict[str, str]] = {}  # mutable-ok: populated by iterative walk
    source_replacements: Final[dict[str, Mapping[str, object]]] = {}  # mutable-ok: populated by iterative walk
    stack: Final[deque[tuple[object, object]]] = deque([(before, after)])  # mutable-ok: iterative walk stack
    while stack:
        cur_before, cur_after = stack.pop()
        if cur_before == cur_after:
            continue
        if isinstance(cur_before, str) and isinstance(cur_after, str):
            string_replacements[cur_before] = cur_after
        elif isinstance(cur_before, Mapping) and isinstance(cur_after, Mapping):
            old = _PAYLOAD_MAPPING.validate_python(cur_before)
            new = _PAYLOAD_MAPPING.validate_python(cur_after)
            old_url = old.get("url")
            if old.get("type") == "url" and isinstance(old_url, str) and new.get("type") == "base64":
                source_replacements[old_url] = new
            else:
                for key, new_val in new.items():
                    if key in old and old[key] != new_val:
                        stack.append((old[key], new_val))
        elif isinstance(cur_before, list) and isinstance(cur_after, list):
            olds = _PAYLOAD_LIST.validate_python(cur_before)
            news = _PAYLOAD_LIST.validate_python(cur_after)
            if len(olds) == len(news):
                for old_item, new_item in zip(olds, news, strict=True):
                    stack.append((old_item, new_item))
    return MappingProxyType(string_replacements), MappingProxyType(source_replacements)


def _rewrite_image_part(
    mapping: Mapping[str, object],
    string_replacements: Mapping[str, str],
    source_replacements: Mapping[str, Mapping[str, object]],
) -> Mapping[str, object] | None:
    part_type: Final = mapping.get("type")
    if part_type in ("image_url", "input_image"):
        image_url: Final = mapping.get("image_url")
        if isinstance(image_url, str) and image_url in string_replacements:
            return {**mapping, "image_url": string_replacements[image_url]}
        if isinstance(image_url, Mapping):
            image_url_map: Final = _PAYLOAD_MAPPING.validate_python(image_url)
            url: Final = image_url_map.get("url")
            if isinstance(url, str) and url in string_replacements:
                return {**mapping, "image_url": {**image_url_map, "url": string_replacements[url]}}
    elif part_type == "image":
        source: Final = mapping.get("source")
        if isinstance(source, Mapping):
            source_map: Final = _PAYLOAD_MAPPING.validate_python(source)
            source_url: Final = source_map.get("url")
            if source_map.get("type") == "url" and isinstance(source_url, str) and source_url in source_replacements:
                return {**mapping, "source": dict(source_replacements[source_url])}
    return None


def _apply_inlined_replacements(
    target: object,
    string_replacements: Mapping[str, str],
    source_replacements: Mapping[str, Mapping[str, object]],
) -> object:
    if not string_replacements and not source_replacements:
        return target
    from collections import deque
    from functools import partial

    root: Final[list[object]] = [target]  # mutable-ok: single-slot output cell for iterative rewrite
    stack: Final[deque[tuple[object, Callable[[object], None]]]] = deque(  # mutable-ok: iterative worklist stack
        [(target, partial(root.__setitem__, 0))]
    )
    while stack:
        node, assign = stack.pop()
        if isinstance(node, Mapping):
            mapping = _PAYLOAD_MAPPING.validate_python(node)
            rewritten = _rewrite_image_part(mapping, string_replacements, source_replacements)
            if rewritten is not None:
                assign(rewritten)
            else:
                rebuilt: dict[str, object] = dict(mapping)  # mutable-ok: populated by child worklist items
                for key, val in mapping.items():
                    stack.append((val, partial(rebuilt.__setitem__, key)))
                assign(rebuilt)
        elif isinstance(node, list):
            items = _PAYLOAD_LIST.validate_python(node)
            rebuilt_list: list[object] = list(items)  # mutable-ok: populated by child worklist items
            for idx, item in enumerate(items):
                stack.append((item, partial(rebuilt_list.__setitem__, idx)))
            assign(rebuilt_list)
        else:
            assign(node)
    return root[0]


def _carry_scan_changes(before: object, after: object, target: object) -> object:
    """Apply what a scan changed, from `before` to `after`, at the same place in `target`."""
    from collections import deque
    from functools import partial

    root: Final[list[object]] = [target]  # mutable-ok: single-slot output cell for iterative merge
    first: Final[_CarryItem] = (before, after, target, partial(root.__setitem__, 0))
    stack: Final[deque[_CarryItem]] = deque([first])  # mutable-ok: iterative worklist stack
    while stack:
        cur_before, cur_after, cur_target, assign = stack.pop()
        value: object
        if cur_before == cur_after:
            value = cur_target
        elif cur_target == cur_before:
            value = copy.deepcopy(cur_after)
        elif isinstance(cur_before, Mapping) and isinstance(cur_after, Mapping) and isinstance(cur_target, Mapping):
            old = _PAYLOAD_MAPPING.validate_python(cur_before)
            new = _PAYLOAD_MAPPING.validate_python(cur_after)
            current = _PAYLOAD_MAPPING.validate_python(cur_target)
            merged: dict[str, object] = {  # mutable-ok: populated by child worklist items
                key: val for key, val in current.items() if key not in old or key in new
            }
            for key, new_val in new.items():
                if old.get(key) != new_val and (key in current or key not in old):
                    if key in current:
                        stack.append((old.get(key), new_val, current[key], partial(merged.__setitem__, key)))
                    else:
                        merged[key] = copy.deepcopy(new_val)
            value = merged
        elif isinstance(cur_before, list) and isinstance(cur_after, list) and isinstance(cur_target, list):
            olds = _PAYLOAD_LIST.validate_python(cur_before)
            news = _PAYLOAD_LIST.validate_python(cur_after)
            currents = _PAYLOAD_LIST.validate_python(cur_target)
            string_replacements, source_replacements = _collect_inlined_replacements(olds, news)
            value = _apply_inlined_replacements(currents, string_replacements, source_replacements)
        else:
            value = cur_target
        assign(value)
    return root[0]


def _carry_inlined_images(
    before_scan: Mapping[str, object],
    hook_input: Mapping[str, object],
    data: dict[str, object],  # mutable-ok: the outgoing request the step's copy was taken from
) -> None:
    """A scan_raw_request step scans a copy of the request, so the images the scan downloaded
    go into the outgoing request too, and the model reads the bytes the filter read."""
    carried: Final = {
        key: _carry_scan_changes(before, hook_input.get(key), data.get(key))
        for key, before in before_scan.items()
        if hook_input.get(key) is not before
    }
    data.update(carried)


async def _inline_step_images(
    callback: CustomGuardrail,
    hook_input: dict[str, object],  # mutable-ok: the step's copy of the request, rewritten by the scan
    data: dict[str, object],  # mutable-ok: the outgoing request the step's copy was taken from
    call_type: CallTypesLiteral,
    raw_request_snapshot: dict[str, object] | None = None,  # mutable-ok: request snapshot
) -> None:
    if not PipelineExecutor.supports_unified_execution(callback):
        return
    if not callback.should_run_guardrail(data=hook_input, event_type=GuardrailEventHooks.pre_call):  # pyright: ignore[reportUnknownMemberType]  # CustomGuardrail.should_run_guardrail has untyped data param
        return
    before_scan: Final = {key: hook_input.get(key) for key in _ATTACHMENT_SCANNED_KEYS}
    await inline_request_images(callback, hook_input, call_type)
    if hook_input is not data:
        _carry_inlined_images(before_scan, hook_input, data)
    if raw_request_snapshot is not None and hook_input is not raw_request_snapshot:
        _carry_inlined_images(before_scan, hook_input, raw_request_snapshot)


def _release_original_chunks(
    guardrail_name: str,
    reason: str,
    streaming_chunks: list[object],  # mutable-ok: shared buffered-stream chunks, restored in place
    originals: Sequence[object],
) -> None:
    streaming_chunks[:] = originals  # rebind-ok: the caller's buffer is the stream the client receives
    verbose_proxy_logger.warning(
        "Pipeline: guardrail '%s' rewrote the streamed response but the rewrite could not be written back to "
        "the stream: %s. The whole rewrite, text rewrites included, was discarded and the original stream released",
        guardrail_name,
        reason,
    )


def _log_discarded_tool_call_rewrites(guardrail_name: str, reason: str) -> None:
    verbose_proxy_logger.warning(
        "Pipeline: guardrail '%s' rewrote tool calls of the streamed response but they could not be written back to "
        "the stream: %s. Those rewrites were discarded, and its text rewrites, if any, were delivered",
        guardrail_name,
        reason,
    )


class PipelineExecutor:
    """Executes guardrail pipelines with ordered, conditional step logic."""

    @staticmethod
    async def execute_steps(
        steps: list[PipelineStep],
        mode: str,
        data: dict,
        user_api_key_dict: "UserAPIKeyAuth",
        call_type: str,
        policy_name: str,
        raw_request_snapshot: dict[str, object] | None = None,  # mutable-ok: same request-payload shape as data
        streaming_chunks: list[object] | None = None,  # mutable-ok: shared buffered-stream chunks, read per step
        endpoint_translation: "BaseTranslation | None" = None,
        stream_already_sent: bool = False,
        record_metrics: bool = True,
    ) -> PipelineExecutionResult:
        """
        Execute pipeline steps sequentially with conditional actions.

        Args:
            steps: Ordered list of pipeline steps
            mode: Event hook mode (pre_call, post_call)
            data: Request data dict
            user_api_key_dict: User API key auth
            call_type: Type of call (completion, etc.)
            policy_name: Name of the owning policy (for logging)
            raw_request_snapshot: pristine pre-pipeline, pre-guardrail request
                (taken by the caller before any guardrail or pipeline ran), so a
                step whose guardrail opted into ``scan_raw_request`` evaluates
                the original request instead of whatever an earlier
                ``pass_data`` step in this same pipeline already rewrote.
            streaming_chunks: buffered chunks of a completed stream. When set
                (with ``endpoint_translation``), post_call steps scan the
                assembled streamed output through the endpoint translation
                instead of calling ``async_post_call_success_hook``.
            endpoint_translation: the guardrail translation for the streamed
                endpoint, resolved by the caller.
            stream_already_sent: the client already received ``streaming_chunks``
                live, so each step's rewrite is discarded right after the step and
                every later step scans what the client received.
            record_metrics: count each step whose guardrail ran in the
                ``litellm_guardrail_*`` metrics. Off for a test run, which is not traffic.

        Returns:
            PipelineExecutionResult with terminal action and step results
        """
        step_results: Final[list[PipelineStepResult]] = []
        metadata_key: Final = get_metadata_variable_name_from_kwargs(
            cast(Mapping[str, object], data)  # cast-ok: the request payload is str-keyed
        )
        working_data = data.copy()
        if "metadata" in working_data:
            working_data["metadata"] = working_data["metadata"].copy()
        shared_snapshot: Final[dict[str, object] | None] = (  # mutable-ok: shared snapshot
            dict(cast(Mapping[str, object], raw_request_snapshot))  # cast-ok: snapshot is str-keyed
            if raw_request_snapshot is not None and raw_request_snapshot is data
            else raw_request_snapshot
        )

        for i, step in enumerate(steps):
            start_time = time.perf_counter()

            (
                outcome,
                modified_data,
                error_detail,
                original_exception,
            ) = await PipelineExecutor._run_step(
                step=step,
                mode=mode,
                data=working_data,
                user_api_key_dict=user_api_key_dict,
                call_type=call_type,
                metadata_key=metadata_key,
                raw_request_snapshot=shared_snapshot,
                streaming_chunks=streaming_chunks,
                endpoint_translation=endpoint_translation,
                stream_already_sent=stream_already_sent,
            )

            duration = time.perf_counter() - start_time

            if record_metrics:
                _record_step_metrics(step.guardrail, outcome, original_exception, duration, mode)

            action = _pipeline_action_for_step(step, outcome, original_exception)

            step_result = PipelineStepResult(
                guardrail_name=step.guardrail,
                outcome=outcome,
                action_taken=action,
                modified_data=modified_data,
                error_detail=error_detail,
                duration_seconds=round(duration, 4),
            )
            step_results.append(step_result)

            verbose_proxy_logger.debug(
                "Pipeline '%s' step %s: guardrail=%s, outcome=%s, action=%s",
                policy_name,
                i,
                step.guardrail,
                outcome,
                action,
            )

            # Forward modified data to the next step if pass_data is True;
            # post_call response replacements always chain, matching the flat
            # callback loop where each hook sees the previous hook's response
            if modified_data is not None and (step.pass_data or mode == "post_call"):
                working_data = {**working_data, **modified_data}

            # Handle terminal actions
            if action == "allow":
                return _allow_result(step_results=step_results, working_data=working_data, request_data=data)

            if action == "block":
                _carry_working_guardrail_information(working_data=working_data, request_data=data)
                return PipelineExecutionResult(
                    terminal_action="block",
                    step_results=step_results,
                    error_message=error_detail,
                    original_exception=original_exception,
                    modified_data=working_data if working_data != data else None,
                )

            if action == "modify_response":
                _carry_working_guardrail_information(working_data=working_data, request_data=data)
                return PipelineExecutionResult(
                    terminal_action="modify_response",
                    step_results=step_results,
                    modify_response_message=step.modify_response_message or error_detail,
                    modified_data=working_data if working_data != data else None,
                )

            # action == "next" → continue to next step

        # Ran out of steps without a terminal action → default allow
        return _allow_result(step_results=step_results, working_data=working_data, request_data=data)

    @staticmethod
    async def _run_streaming_step(
        step: PipelineStep,
        callback: CustomGuardrail,
        endpoint_translation: "BaseTranslation",
        streaming_chunks: list[object],  # mutable-ok: shared buffered-stream chunks the translation rewrites in place
        hook_input: dict[str, object],  # mutable-ok: same request-payload shape as data
        user_api_key_dict: "UserAPIKeyAuth",
        litellm_logging_obj: "LiteLLMLoggingObj | None",
        stream_already_sent: bool,
        metadata_key: Literal["metadata", "litellm_metadata"],
    ) -> None:
        """Run one streaming post_call step through the endpoint translation, delivering
        text and tool-call rewrites on translations that support ended-stream write-back. A
        guardrail without the unified interface runs its legacy post-call hook against the
        assembled response through ``_LegacyHookStreamAdapter``. A rewrite that cannot reach the
        client (one on a translation without write-back, one on a stream the client already received
        live, one that drops or adds a tool call, or one the translation or adapter refused with
        ``UndeliverableStreamRewrite``) is
        discarded: the buffered chunks go back to the originals and the step passes, so the
        client gets the stream the merge base sent. When the refused rewrite changed tool calls, the
        guardrail runs again on the originals with its tool call rewrites left out, so its text
        rewrites still reach the client. The guardrail is named in the
        applied-guardrails header either way, since it ran. The response an
        earlier step's translation stored under ``request_data["response"]`` is dropped first,
        so this step's hook sees the stream as the steps before it left it."""
        scanner: Final = (
            callback
            if PipelineExecutor.supports_unified_execution(callback)
            else _LegacyHookStreamAdapter(callback, endpoint_translation, user_api_key_dict)
        )
        rewrite_undeliverable_reason: Final = _rewrite_undeliverable_reason(
            type(endpoint_translation).delivers_ended_stream_rewrites, stream_already_sent
        )
        originals: Final = copy.deepcopy(streaming_chunks)

        async def undeliverable_reason(observer: _StreamRewriteObserver) -> str | None:
            hook_input.pop("response", None)
            try:
                if rewrite_undeliverable_reason is None:
                    await endpoint_translation.process_output_streaming_response(
                        responses_so_far=streaming_chunks,
                        guardrail_to_apply=observer,
                        litellm_logging_obj=litellm_logging_obj,
                        user_api_key_dict=user_api_key_dict,
                        request_data=hook_input,
                        deliver_ended_stream_rewrites=True,
                    )
                else:
                    await endpoint_translation.process_output_streaming_response(
                        responses_so_far=streaming_chunks,
                        guardrail_to_apply=observer,
                        litellm_logging_obj=litellm_logging_obj,
                        user_api_key_dict=user_api_key_dict,
                        request_data=hook_input,
                    )
            except UndeliverableStreamRewrite as undeliverable:
                return undeliverable.reason
            return observer.discard_reason(rewrite_undeliverable_reason)

        try:
            observer: Final = _StreamRewriteObserver(scanner)
            reason: Final = await undeliverable_reason(observer)
            if reason is None:
                return
            if rewrite_undeliverable_reason is None and observer.rewrote_every_tool_call_in_place():
                streaming_chunks[:] = copy.deepcopy(originals)  # rebind-ok: the caller's buffer is the client's stream
                if await undeliverable_reason(_StreamRewriteObserver(scanner, keeps_tool_calls=True)) is None:
                    _log_discarded_tool_call_rewrites(step.guardrail, reason)
                    return
            _release_original_chunks(step.guardrail, reason, streaming_chunks, originals)
        finally:
            _name_step_that_ran(hook_input, metadata_key, step.guardrail)

    @staticmethod
    async def _run_step(
        step: PipelineStep,
        mode: str,
        data: dict,
        user_api_key_dict: "UserAPIKeyAuth",
        call_type: str,
        metadata_key: Literal["metadata", "litellm_metadata"],
        raw_request_snapshot: dict[str, object] | None = None,  # mutable-ok: same request-payload shape as data
        streaming_chunks: list[object] | None = None,  # mutable-ok: shared buffered-stream chunks, read per step
        endpoint_translation: "BaseTranslation | None" = None,
        stream_already_sent: bool = False,
    ) -> tuple[
        Literal["pass", "fail", "error", "skip"],
        dict[str, object] | None,
        str | None,
        Exception | None,
    ]:
        """
        Run a single pipeline step's guardrail.

        Returns:
            Tuple of (outcome, modified_data, error_detail, original_exception):
            - outcome: "pass", "fail", "error", or "skip"
            - modified_data: dict if guardrail returned modified data, else None
            - error_detail: error message string if fail/error, else None
            - original_exception: the exception the guardrail raised, so the
              pipeline can re-raise it verbatim and match the direct-attachment
              response/trace, else None
        """
        callback: Final = PipelineExecutor.find_guardrail_callback(step.guardrail)
        if callback is None:
            verbose_proxy_logger.warning("Pipeline: guardrail '%s' not found in callbacks", step.guardrail)
            return ("error", None, f"Guardrail '{step.guardrail}' not found", None)

        hook_data: Final[Mapping[str, object]] = cast(Mapping[str, object], data)  # cast-ok: payload
        if not _pipeline_stream_scope_allows(callback, hook_data, mode, streaming_chunks):
            return ("skip", None, None, None)

        hook_input, scans_raw_request = _prepare_hook_input(step, callback, data, raw_request_snapshot)
        snapshot_entries_before: Final = len(recorded_guardrail_information(hook_input))
        data_entries_before: Final = len(recorded_guardrail_information(hook_data))
        step_completed = False  # rebind-ok: distinguishes normal completion from CancelledError/GeneratorExit
        step_status = "success"  # rebind-ok: updated in except block for finally action metrics
        step_exc: BaseException | None = None  # rebind-ok: captured across try/except for finally action metrics

        # Use unified_guardrail path if callback implements apply_guardrail
        target: CustomLogger = callback
        use_unified: Final = PipelineExecutor.supports_unified_execution(callback)
        if use_unified and streaming_chunks is None:
            target = UnifiedLLMGuardrails()

        try:
            if mode == "pre_call":
                await _inline_step_images(callback, hook_input, data, call_type, raw_request_snapshot)  # pyright: ignore[reportArgumentType, reportUnknownArgumentType]  # request payload dicts and call_type are untyped here
            if use_unified and streaming_chunks is None:
                hook_input["guardrail_to_apply"] = callback
            if mode == "pre_call":
                response = await _run_pre_call_hook(target, callback, data, hook_input, user_api_key_dict, call_type)
            elif mode == "post_call" and streaming_chunks is not None:
                if endpoint_translation is None:
                    return (
                        "error",
                        None,
                        f"Guardrail '{step.guardrail}' cannot run on a stream without an endpoint translation",
                        None,
                    )
                await PipelineExecutor._run_streaming_step(
                    step=step,
                    callback=callback,
                    endpoint_translation=endpoint_translation,
                    streaming_chunks=streaming_chunks,
                    hook_input=hook_input,
                    user_api_key_dict=user_api_key_dict,
                    litellm_logging_obj=data.get("litellm_logging_obj"),
                    stream_already_sent=stream_already_sent,
                    metadata_key=metadata_key,
                )
                response = None
            elif mode == "post_call":
                _name_step_that_ran(
                    cast(dict[str, object], data),  # cast-ok: the request payload is str-keyed
                    metadata_key,
                    step.guardrail,
                )
                response = await target.async_post_call_success_hook(
                    user_api_key_dict=user_api_key_dict,
                    data=data,
                    response=data.get("response"),
                )
            else:
                return ("error", None, f"Unsupported pipeline mode: {mode}", None)

            step_completed = True  # rebind-ok: distinguishes normal completion from CancelledError/GeneratorExit

            # Normal return means pass. A scan_raw_request step is block-only,
            # same contract as run_in_parallel/scan_raw_request elsewhere: any
            # data it returned is discarded, since applying it on top of the
            # raw snapshot would silently undo whatever an earlier step in
            # this pipeline already did. A post_call hook's non-None return is
            # a replacement response (the flat callback-loop contract), carried
            # under the same "response" key the step input uses.
            if response is None or scans_raw_request:
                return ("pass", None, None, None)
            if mode == "post_call":
                return (
                    "pass",
                    {"response": response},
                    None,
                    None,
                )
            return ("pass", response if isinstance(response, dict) else None, None, None)

        except Exception as e:
            step_exc = e  # rebind-ok: captured across try/except for finally action metrics
            step_status = "error"  # rebind-ok: updated in except block for finally action metrics
            if CustomGuardrail._is_guardrail_intervention(e):
                error_msg: Final = _extract_error_message(e)
                return ("fail", None, error_msg, e)
            else:
                verbose_proxy_logger.error("Pipeline: unexpected error from guardrail '%s': %s", step.guardrail, e)
                return ("error", None, str(e), e)
        finally:
            if hook_input is not data:
                _append_guardrail_information(
                    request_data=data,
                    entries=recorded_guardrail_information(hook_input)[snapshot_entries_before:],
                )
            if step_completed or step_exc is not None:
                from litellm.proxy.utils import ProxyLogging

                ProxyLogging.emit_guardrail_action_metrics(
                    guardrail_name=step.guardrail,
                    hook_type=mode,
                    request_data=hook_data,
                    recorded_before=data_entries_before,
                    status=step_status,
                    exc=step_exc,
                    user_api_key_dict=user_api_key_dict,
                )

    @staticmethod
    def supports_unified_execution(callback: CustomGuardrail) -> bool:
        """Whether this guardrail runs through the unified apply_guardrail path."""
        return (
            subclass_overrides_hook(type(callback), "apply_guardrail", CustomGuardrail)
            and not callback.use_native_lifecycle_hooks
        )

    @staticmethod
    def supports_streaming_execution(callback: CustomGuardrail) -> bool:
        """Whether a streaming pipeline step can run this guardrail against the buffered
        stream: through the unified path, or through its post-call hook on the assembled
        response when that hook is its only streaming path. A guardrail with its own
        streaming iterator hook, or with neither hook, keeps running on its own."""
        callback_type: Final = type(callback)
        return PipelineExecutor.supports_unified_execution(callback) or (
            callback_type.async_post_call_success_hook is not CustomLogger.async_post_call_success_hook
            and callback_type.async_post_call_streaming_iterator_hook
            is CustomLogger.async_post_call_streaming_iterator_hook
        )

    @staticmethod
    def find_guardrail_callback(guardrail_name: str) -> CustomGuardrail | None:
        """Look up an initialized guardrail callback by name from litellm.callbacks."""
        for callback in litellm.callbacks:
            if isinstance(callback, CustomGuardrail):
                if callback.guardrail_name == guardrail_name:
                    return callback
        return None


def _allow_result(
    step_results: Sequence[PipelineStepResult],
    working_data: dict[str, object],  # mutable-ok: same request-payload shape as execute_steps' data
    request_data: dict[str, object],  # mutable-ok: same request-payload shape as execute_steps' data
) -> PipelineExecutionResult:
    """Build the terminal-allow result, propagating pipeline modifications without the per-step guardrail override."""
    restored: Final = _restore_request_guardrails(working_data, request_data)
    return PipelineExecutionResult(
        terminal_action="allow",
        step_results=list(step_results),
        modified_data=restored if restored != request_data else None,
    )


def _restore_request_guardrails(
    working_data: dict[str, object],  # mutable-ok: same request-payload shape as execute_steps' data
    request_data: dict[str, object],  # mutable-ok: same request-payload shape as execute_steps' data
) -> dict[str, object]:  # mutable-ok: merged back into the request dict, which downstream code mutates
    """
    Restore the request's own metadata["guardrails"] activation list.

    _run_step overrides it to [step.guardrail] so should_run_guardrail() allows each
    step; letting that override escape via modified_data permanently drops every
    independently activated guardrail from later lifecycle stages (post_call, etc.).
    """
    working_metadata: Final = working_data.get("metadata")
    if not isinstance(working_metadata, dict):
        return working_data
    request_metadata: Final = request_data.get("metadata")
    original_guardrails: Final = request_metadata.get("guardrails") if isinstance(request_metadata, dict) else None
    stripped: Final = {k: v for k, v in working_metadata.items() if k != "guardrails"}
    if original_guardrails is not None:
        restored: Final = {**stripped, "guardrails": original_guardrails}
        return {**working_data, "metadata": restored}
    if not stripped and not isinstance(request_metadata, dict):
        return {k: v for k, v in working_data.items() if k != "metadata"}
    return {**working_data, "metadata": stripped}


_GUARDRAIL_INFORMATION_KEY: Final = "standard_logging_guardrail_information"


def recorded_guardrail_information(source: Mapping[str, object]) -> list[StandardLoggingGuardrailInformation]:
    bucket: Final = source.get(get_metadata_variable_name_from_kwargs(source))
    recorded: Final = bucket.get(_GUARDRAIL_INFORMATION_KEY) if isinstance(bucket, dict) else None
    return recorded if isinstance(recorded, list) else []


def _append_guardrail_information(
    request_data: dict[str, object],  # mutable-ok: same request-payload shape as execute_steps' data
    entries: Sequence[StandardLoggingGuardrailInformation],
) -> None:
    if not entries:
        return
    _, request_bucket = get_or_create_metadata_bucket(request_data)
    existing: Final = request_bucket.get(_GUARDRAIL_INFORMATION_KEY)
    if isinstance(existing, list):
        existing.extend(entries)
        return
    request_bucket[_GUARDRAIL_INFORMATION_KEY] = list(entries)


def _carry_working_guardrail_information(
    working_data: Mapping[str, object],
    request_data: dict[str, object],  # mutable-ok: same request-payload shape as execute_steps' data
) -> None:
    recorded: Final = recorded_guardrail_information(working_data)
    existing: Final = recorded_guardrail_information(request_data)
    if recorded is existing:
        return
    _append_guardrail_information(request_data=request_data, entries=[e for e in recorded if e not in existing])


def _step_metric_status(outcome: str, original_exception: Exception | None) -> tuple[str, str | None] | None:
    """The ``status`` and ``error_type`` metric labels for a step, or None when the step never
    reached its guardrail: skipped, not configured, or an unsupported mode."""
    if outcome == "pass":
        return ("success", None)
    if original_exception is None:
        return None
    if outcome == "fail":
        return ("intervened", None)
    return ("error", type(original_exception).__name__)


def _record_step_metrics(
    guardrail_name: str,
    outcome: str,
    original_exception: Exception | None,
    latency_seconds: float,
    hook_type: str,
) -> None:
    """Count a step whose guardrail ran in the ``litellm_guardrail_*`` metrics a directly
    attached guardrail reports to."""
    from litellm.proxy.utils import ProxyLogging

    labels: Final = _step_metric_status(outcome, original_exception)
    if labels is None:
        return
    status, error_type = labels
    ProxyLogging.emit_guardrail_metrics(
        guardrail_name=guardrail_name,
        latency_seconds=latency_seconds,
        status=status,
        error_type=error_type,
        hook_type=hook_type,
    )


def _pipeline_action_for_step(step: PipelineStep, outcome: str, original_exception: Exception | None) -> str:
    """
    The action a step takes: block when its guardrail returned a rewrite the endpoint
    cannot apply, whatever on_fail and on_error say, else the action configured for
    the outcome.
    """
    if isinstance(original_exception, UnappliableRequestRewrite):
        return "block"
    return _pipeline_action_for_outcome(step, outcome)


def _pipeline_action_for_outcome(step: PipelineStep, outcome: str) -> str:
    """
    Map pipeline step outcome to the configured action.

    - skip -> next (stream_scope mismatch; do not apply on_pass/on_fail)
    - pass -> on_pass
    - fail -> on_fail (content/policy intervention)
    - error -> on_error if set, else on_fail (backward compatible)
    """
    if outcome == "skip":
        return "next"
    if outcome == "pass":
        return step.on_pass
    if outcome == "fail":
        return step.on_fail
    if step.on_error is not None:
        return step.on_error
    return step.on_fail


def pipeline_step_is_detect_only(step: PipelineStep) -> bool:
    """Whether every action the step can take leaves the response as the provider sent it. A block or a
    modify_response acts on the stream, so a step that can reach either must see its verdict before the
    client sees the chunks; a step that can only allow or pass to the next step takes its verdict after"""
    reachable_actions: Final = frozenset(
        _pipeline_action_for_outcome(step, outcome) for outcome in ("pass", "fail", "error")
    )
    return reachable_actions <= DETECT_ONLY_PIPELINE_ACTIONS


def _extract_error_message(e: Exception) -> str:
    """Extract a human-readable error message from a guardrail exception."""
    if isinstance(e, ModifyResponseException):
        return str(e)
    if HTTPException is not None and isinstance(e, HTTPException):
        detail: Final[object] = getattr(e, "detail", None)
        if detail:
            return str(detail)
    return str(e)
