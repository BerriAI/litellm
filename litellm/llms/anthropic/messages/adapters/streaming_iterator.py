# What is this?
## Translates OpenAI call to Anthropic `/v1/messages` format
import copy
import io
import itertools
import traceback
from collections import deque
from collections.abc import AsyncIterator, Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import (
    TYPE_CHECKING,
    Final,
    Literal,
    Protocol,
    TypeAlias,
    cast,
    get_args,
    runtime_checkable,
)

from pydantic import TypeAdapter
from typing_extensions import assert_never

import litellm
from litellm._logging import verbose_logger
from litellm._uuid import uuid
from litellm.exceptions import ContextWindowExceededError, MidStreamFallbackError
from litellm.litellm_core_utils.core_helpers import (
    FinishEvidence,
    as_object_list,
    as_str_mapping,
    attribute_items,
    finish_evidence_of,
    joined,
)
from litellm.litellm_core_utils.hidden_params import set_hidden_params
from litellm.litellm_core_utils.prompt_templates.factory import THOUGHT_SIGNATURE_SEPARATOR
from litellm.litellm_core_utils.prompt_templates.reasoning_utils import (
    gemini_thought_signature,
    is_real_gemini_thought_signature,
    tool_call_thought_signature,
)
from litellm.llms.anthropic.messages.safeguards import StreamedSafeguardResults
from litellm.llms.anthropic.messages.utils import anthropic_sse_frame
from litellm.llms.base_llm.chat.transformation import BaseLLMException
from litellm.types.llms.anthropic import (
    AnthropicStopDetails,
    AppliedEdit,
    CompactionBlock,
    ContentBlockDelta,
    ContentThinkingSignatureBlockDelta,
    ContextManagementResponse,
    MessageBlockDelta,
    MessageDelta,
    StreamingContentBlockDeltaType,
    UsageDelta,
    UsageIteration,
)
from litellm.types.llms.openai import (
    AllMessageValues,
    ChatCompletionRedactedThinkingBlock,
    ChatCompletionThinkingBlock,
    ChatCompletionToolParam,
)
from litellm.types.utils import AdapterCompletionStreamWrapper, ChatCompletionDeltaToolCall, Delta, Function

if TYPE_CHECKING:
    from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObject
    from litellm.llms.anthropic.messages.safeguards import SafeguardsEvaluator
    from litellm.types.utils import ModelResponseStream


_STREAMING_DELTA_TYPES: Final = frozenset(get_args(StreamingContentBlockDeltaType))
_SSE_EVENT: Final = TypeAdapter(Mapping[str, object])
_THINKING_BLOCK: Final[TypeAdapter[ChatCompletionThinkingBlock | ChatCompletionRedactedThinkingBlock]] = TypeAdapter(
    ChatCompletionThinkingBlock | ChatCompletionRedactedThinkingBlock
)
_PROMPT_MESSAGES: Final = TypeAdapter(list[AllMessageValues])
_PROMPT_TOOLS: Final = TypeAdapter(list[ChatCompletionToolParam])
_AnthropicStreamEvent: TypeAlias = dict[str, object] | MessageBlockDelta | ContentBlockDelta


class _UsageDeltaWithIterations(UsageDelta, total=False):
    iterations: list[UsageIteration]


class _ChunkStream(Protocol):
    def __iter__(self) -> "Iterator[ModelResponseStream]": ...

    def __aiter__(self) -> "AsyncIterator[ModelResponseStream]": ...


@runtime_checkable
class _AsyncCloseable(Protocol):
    async def aclose(self) -> None: ...


@runtime_checkable
class _FailureLoggingWaiter(Protocol):
    @property
    def has_dispatched_failure_logging(self) -> bool: ...

    async def wait_for_failure_logging(self, timeout: float | None) -> None: ...


def _optional_attr(obj: object, name: str) -> object:
    return getattr(obj, name, None)


def _optional_attr_sequence(obj: object, name: str) -> Sequence[object]:
    value: Final = getattr(obj, name, None)
    return value if value else ()


def _is_blank_delta(chunk: "ModelResponseStream") -> bool:
    from litellm.llms.anthropic.common_utils import is_empty_unsigned_thinking_block
    from litellm.llms.anthropic.messages.native.utils import refusal_reply_text

    choice: Final = chunk.choices[0]
    if choice.finish_reason is not None:
        return False
    delta: Final = choice.delta
    if getattr(delta, "tool_calls", None):
        return False
    if getattr(delta, "content", None):
        return False
    if refusal_reply_text(delta):
        return False
    if getattr(delta, "reasoning_content", None):
        return False
    # thinking_blocks whose entries are all empty AND unsigned must not
    # open a block: the emitted {"type": "thinking", "thinking": ""} gets
    # replayed as history and Anthropic rejects it (LIT-6357). A signed
    # entry opens the block so the client receives the replay signature.
    if any(
        isinstance(b, dict) and not is_empty_unsigned_thinking_block(b)
        for b in attribute_items(delta, "thinking_blocks")
    ):
        return False
    return True


def _error_status_and_message(exc: Exception) -> tuple[int, str]:
    if isinstance(exc, (BaseLLMException, MidStreamFallbackError, ContextWindowExceededError)):
        return exc.status_code, exc.message
    return 500, str(exc) or "Upstream stream ended before completion"


def _provider_error(exc: Exception) -> Exception:
    if isinstance(exc, MidStreamFallbackError) and exc.original_exception is not None:
        return exc.original_exception
    return exc


def _mid_stream_error_sse_event(exc: Exception) -> bytes:
    from litellm.anthropic_interface.exceptions.exception_mapping_utils import (
        anthropic_error_sse_frame,
    )

    status_code, message = _error_status_and_message(exc)
    return anthropic_error_sse_frame(status_code=status_code, raw_message=message).encode()


def _delta_payload_field(delta_type: StreamingContentBlockDeltaType) -> str:
    match delta_type:
        case "text_delta":
            return "text"
        case "input_json_delta":
            return "partial_json"
        case "thinking_delta":
            return "thinking"
        case "signature_delta":
            return "signature"
        case _:
            assert_never(delta_type)


def _first_thinking_block(chunk: "ModelResponseStream") -> Mapping[str, object] | None:
    delta: Final = _optional_attr(chunk.choices[0], "delta") if chunk.choices else None
    blocks: Final = _optional_attr_sequence(delta, "thinking_blocks")
    return as_str_mapping(blocks[0]) if blocks else None


def _thinking_block_index(block: Mapping[str, object] | None) -> int | None:
    index: Final = block.get("index") if block is not None else None
    return index if isinstance(index, int) else None


def _closes_thinking_block(block: Mapping[str, object] | None) -> bool:
    return block is not None and _thinking_block_index(block) is not None and bool(block.get("signature"))


def _optional_str_attr(obj: object, name: str) -> str | None:
    value: Final = _optional_attr(obj, name)
    return value if isinstance(value, str) else None


def _optional_int_attr(obj: object, name: str, *, default: int) -> int:
    value: Final = _optional_attr(obj, name)
    return value if isinstance(value, int) else default


def _harvest_gemini_thought_signature(chunk: "ModelResponseStream") -> str | None:
    choices: Final = _optional_attr_sequence(chunk, "choices")
    if len(choices) != 1:
        return None
    delta: Final = _optional_attr(choices[0], "delta")
    if delta is None:
        return None
    for tool_call in _optional_attr_sequence(delta, "tool_calls"):
        sig = tool_call_thought_signature(tool_call, id_separator=THOUGHT_SIGNATURE_SEPARATOR)
        if sig is not None:
            return sig
    fields: Final = as_str_mapping(_optional_attr(delta, "provider_specific_fields"))
    if fields is not None:
        raw_sigs: Final = as_object_list(fields.get("thought_signatures"))
        if raw_sigs is not None:
            from_delta: Final = next(
                (sig for sig in reversed(raw_sigs) if isinstance(sig, str) and is_real_gemini_thought_signature(sig)),
                None,
            )
            if from_delta is not None:
                return from_delta
    return None


def _chunk_has_tool_calls(chunk: "ModelResponseStream") -> bool:
    choices: Final = _optional_attr_sequence(chunk, "choices")
    return len(choices) == 1 and bool(_optional_attr(_optional_attr(choices[0], "delta"), "tool_calls"))


def _chunk_has_finish_reason(chunk: "ModelResponseStream") -> bool:
    choices: Final = _optional_attr_sequence(chunk, "choices")
    return len(choices) == 1 and _optional_attr(choices[0], "finish_reason") is not None


@dataclass(frozen=True, slots=True)
class _ToolCallPart:
    index: int
    call_id: str | None
    call_type: str | None
    name: str | None
    arguments: str
    thought_signature: str | None = None

    @staticmethod
    def from_entries(index: int, entries: Sequence[object]) -> "_ToolCallPart":
        functions: Final = tuple(_optional_attr(entry, "function") for entry in entries)
        return _ToolCallPart(
            index=index,
            call_id=next(filter(None, (_optional_str_attr(entry, "id") for entry in entries)), None),
            call_type=next(filter(None, (_optional_str_attr(entry, "type") for entry in entries)), None),
            name=next(filter(None, (_optional_str_attr(function, "name") for function in functions)), None),
            arguments="".join(_optional_str_attr(function, "arguments") or "" for function in functions),
            thought_signature=next(
                filter(
                    None,
                    (tool_call_thought_signature(entry, id_separator=THOUGHT_SIGNATURE_SEPARATOR) for entry in entries),
                ),
                None,
            ),
        )

    def extended(self, parts: "Sequence[_ToolCallPart]") -> "_ToolCallPart":
        return replace(
            self, arguments=self.arguments + "".join(part.arguments for part in parts if part.index == self.index)
        )

    def to_tool_call(self) -> ChatCompletionDeltaToolCall:
        tool_call: Final = ChatCompletionDeltaToolCall(
            id=self.call_id,
            type=self.call_type,
            function=Function(name=self.name, arguments=self.arguments),
            index=self.index,
        )
        if self.thought_signature is not None:
            tool_call["provider_specific_fields"] = {"thought_signature": self.thought_signature}
        return tool_call


@dataclass(frozen=True, slots=True)
class _ThinkingPiece:
    text: str
    signature: str
    index: int | None

    @staticmethod
    def of(chunk: "ModelResponseStream") -> "_ThinkingPiece | None":
        choices: Final = _optional_attr_sequence(chunk, "choices")
        if len(choices) != 1 or _optional_attr(choices[0], "finish_reason") is not None:
            return None
        delta: Final = _optional_attr(choices[0], "delta")
        if _optional_attr(delta, "content") or _optional_attr(delta, "tool_calls"):
            return None
        blocks: Final = _optional_attr_sequence(delta, "thinking_blocks")
        if not blocks:
            reasoning: Final = _optional_str_attr(delta, "reasoning_content")
            return _ThinkingPiece(text=reasoning, signature="", index=None) if reasoning else None
        block: Final = as_str_mapping(blocks[0]) if len(blocks) == 1 else None
        if block is None or block.get("type") != "thinking":
            return None
        text: Final = block.get("thinking")
        signature: Final = block.get("signature")
        index: Final = block.get("index")
        return _ThinkingPiece(
            text=text if isinstance(text, str) else "",
            signature=signature if isinstance(signature, str) else "",
            index=index if isinstance(index, int) else None,
        )

    def block(self, *, text: str, signature: str) -> ChatCompletionThinkingBlock:
        if self.index is None:
            return ChatCompletionThinkingBlock(type="thinking", thinking=text, signature=signature or None)
        return ChatCompletionThinkingBlock(
            type="thinking", thinking=text, signature=signature or None, index=self.index
        )


class _CombinedChunkSplitter:
    """
    Splits a streaming chunk that carries BOTH response content and a
    ``finish_reason`` into two chunks: a content-only chunk followed by a
    finish-only chunk, and a chunk that carries several tool calls into one chunk
    per call (see ``_route_tool_calls``).

    ``AnthropicStreamWrapper`` (via ``translate_streaming_openai_response_to_anthropic``)
    assumes content and ``finish_reason`` never arrive in the same chunk — true for
    real provider streams, but false for fake-streamed providers (e.g. Vertex AI
    Gemma ``:predict``) where ``MockResponseIterator`` collapses the entire response
    into a single chunk. Without this split the assumption causes all content to be
    silently dropped (only the ``message_delta`` stop event is emitted).

    Supports both sync and async iteration, since ``AnthropicStreamWrapper`` exposes
    both ``__next__`` and ``__anext__``. An instance is single-mode: callers must
    iterate it either synchronously or asynchronously, never both — the two modes
    hold independent iterator references on the upstream stream and mixing them
    would advance them out of sync.
    """

    def __init__(self, completion_stream: _ChunkStream):
        self._stream: _ChunkStream = completion_stream
        self._sync_iter: Iterator[ModelResponseStream] | None = None
        self._async_iter: AsyncIterator[ModelResponseStream] | None = None
        self._buffer: deque[ModelResponseStream] = deque()
        self._held_calls: Mapping[int, tuple[ModelResponseStream, _ToolCallPart]] = MappingProxyType({})
        self._live_call_index: int | None = None
        self._held_signature: ModelResponseStream | None = None
        self._unsigned_thinking = io.StringIO()
        self._unsigned_thinking_length = 0
        self._thinking_index: int | None = None
        self._pending_gemini_raw_signature: str | None = None
        self._last_emitted_gemini_raw_signature: str | None = None
        self._saw_thinking_in_turn = False
        self._saw_tool_calls_in_turn = False
        self._in_gemini_thinking_block = False
        self._last_chunk_template: ModelResponseStream | None = None
        self._closed = False

    async def aclose(self) -> None:
        if self._closed:
            return
        self._closed = True
        if isinstance(self._stream, _AsyncCloseable):
            await self._stream.aclose()

    @property
    def has_dispatched_failure_logging(self) -> bool:
        return isinstance(self._stream, _FailureLoggingWaiter) and self._stream.has_dispatched_failure_logging is True

    async def wait_for_failure_logging(self, timeout: float | None) -> None:
        if isinstance(self._stream, _FailureLoggingWaiter):
            await self._stream.wait_for_failure_logging(timeout=timeout)

    @property
    def chunks(self) -> "list[ModelResponseStream] | None":
        return cast(  # cast-ok: chunks is a list of ModelResponseStream on the inner stream
            "list[ModelResponseStream] | None", getattr(self._stream, "chunks", None)
        )

    @property
    def finish_evidence(self) -> FinishEvidence:
        return finish_evidence_of(self._stream)

    @property
    def messages(self) -> "list[AllMessageValues] | None":
        return cast(  # cast-ok: messages is a list of AllMessageValues on the inner stream
            "list[AllMessageValues] | None", getattr(self._stream, "messages", None)
        )

    @staticmethod
    def _is_combined(chunk: "ModelResponseStream") -> bool:
        """True if ``chunk`` carries response content AND a finish_reason."""
        from litellm.llms.anthropic.messages.native.utils import refusal_reply_text

        choices: Final = _optional_attr_sequence(chunk, "choices")
        if not choices:
            return False
        choice: Final = choices[0]
        if _optional_attr(choice, "finish_reason") is None:
            return False
        delta: Final = _optional_attr(choice, "delta")
        if delta is None:
            return False
        return bool(
            _optional_attr(delta, "content")
            or _optional_attr(delta, "tool_calls")
            or _optional_attr(delta, "reasoning_content")
            or _optional_attr(delta, "thinking_blocks")
            or refusal_reply_text(delta)
        )

    _PAYLOAD_FIELD_GROUPS: "tuple[tuple[str, ...], ...]" = (
        ("reasoning_content", "thinking_blocks"),
        ("content",),
        ("tool_calls",),
    )

    @staticmethod
    def _clear_usage(chunk: "ModelResponseStream") -> None:
        if hasattr(chunk, "usage"):
            chunk.usage = None
        hidden_params: Final = getattr(chunk, "_hidden_params", None)
        if isinstance(hidden_params, dict) and "usage" in hidden_params:
            set_hidden_params(chunk, {key: value for key, value in hidden_params.items() if key != "usage"})

    @staticmethod
    def _split_by_payload_kind(chunk: "ModelResponseStream") -> "tuple[ModelResponseStream, ...]":
        """Return ``(chunk,)``, or one piece per payload kind it carries.

        Each piece's delta is rebuilt as a fresh ``Delta`` carrying exactly one
        payload kind (reasoning, text, tool calls), in native Anthropic block
        order: thinking, then text, then tool_use. Runs downstream of
        ``_split``, which has already peeled ``finish_reason`` and usage onto
        their own finish chunk.

        Chunks that must not be split pass through unchanged: multi-choice
        chunks (the translators read every choice, so slicing one would drop
        or repeat payload) and tool-argument continuations (splitting one
        would close the in-flight ``tool_use`` block mid-arguments). A
        reasoning piece whose ``thinking_blocks`` carry no signature is
        normalized to ``reasoning_content`` so the synthesized block start
        stays empty and the thinking text is emitted exactly once.
        """
        choices: Final = _optional_attr_sequence(chunk, "choices")
        if len(choices) != 1:
            return (chunk,)
        delta: Final = _optional_attr(choices[0], "delta")
        if delta is None:
            return (chunk,)
        tool_calls: Final = _optional_attr_sequence(delta, "tool_calls")
        if tool_calls and not any(
            _optional_attr(_optional_attr(tool_call, "function"), "name") for tool_call in tool_calls
        ):
            return (chunk,)
        present_groups: Final = tuple(
            group
            for group in _CombinedChunkSplitter._PAYLOAD_FIELD_GROUPS
            if any(_optional_attr(delta, field) for field in group)
        )
        if len(present_groups) <= 1:
            return (chunk,)

        pieces: Final = tuple(copy.deepcopy(chunk) for _ in present_groups)
        for index, (piece, group) in enumerate(zip(pieces, present_groups)):
            copied_delta = piece.choices[0].delta
            reasoning_content = (
                getattr(copied_delta, "reasoning_content", None) if "reasoning_content" in group else None
            )
            thinking_blocks = (
                copied_delta.thinking_blocks
                if "thinking_blocks" in group and hasattr(copied_delta, "thinking_blocks")
                else None
            )
            unsigned_text = _CombinedChunkSplitter._unsigned_thinking_text(thinking_blocks) if thinking_blocks else None
            if unsigned_text:
                reasoning_content = unsigned_text
                thinking_blocks = None
            role = getattr(copied_delta, "role", None) if index == 0 else None
            piece.choices[0].delta = Delta(
                role=role,
                reasoning_content=reasoning_content if reasoning_content else None,
                thinking_blocks=thinking_blocks if thinking_blocks else None,
                content=(copied_delta.content if "content" in group and copied_delta.content else None),
                tool_calls=(copied_delta.tool_calls if "tool_calls" in group and copied_delta.tool_calls else None),
            )
        return pieces

    @staticmethod
    def _tool_call_parts(tool_calls: Sequence[object]) -> "tuple[_ToolCallPart, ...]":
        indexed: Final = tuple(
            (_optional_int_attr(tool_call, "index", default=position), tool_call)
            for position, tool_call in enumerate(tool_calls)
        )
        return tuple(
            _ToolCallPart.from_entries(index, tuple(entry for entry_index, entry in indexed if entry_index == index))
            for index in dict.fromkeys(index for index, _ in indexed)
        )

    @staticmethod
    def _with_tool_call(
        chunk: "ModelResponseStream", part: "_ToolCallPart", *, keep_role: bool
    ) -> "ModelResponseStream":
        piece: Final = copy.deepcopy(chunk)
        role: Final = getattr(piece.choices[0].delta, "role", None) if keep_role else None
        piece.choices[0].delta = Delta(role=role, tool_calls=[part.to_tool_call()])
        return piece

    def _release_held_calls(self) -> "tuple[ModelResponseStream, ...]":
        released: Final = tuple(
            self._with_tool_call(template, part, keep_role=False)
            for _, (template, part) in sorted(self._held_calls.items())
        )
        self._held_calls = MappingProxyType({})
        self._live_call_index = None
        return released

    def _route_tool_calls(self, chunk: "ModelResponseStream") -> "tuple[ModelResponseStream, ...]":
        """Anthropic ``tool_use`` blocks are sequential, so only the first call a chunk opens streams live.

        Later calls are held, gather their fragments by ``index``, and are written whole on the next
        non-tool chunk or at stream end.
        """
        choices: Final = _optional_attr_sequence(chunk, "choices")
        tool_calls: Final = (
            _optional_attr_sequence(_optional_attr(choices[0], "delta"), "tool_calls") if len(choices) == 1 else ()
        )
        if not tool_calls:
            return (*self._release_held_calls(), chunk) if choices else (chunk,)
        parts: Final = self._tool_call_parts(tool_calls)
        held: Final = self._held_calls
        if not held and len(parts) == 1:
            if parts[0].name:
                self._live_call_index = parts[0].index
            return (chunk,)

        new_parts: Final = tuple(part for part in parts if part.index not in held)
        live_index: Final = (
            self._live_call_index
            if self._live_call_index is not None
            else next((part.index for part in new_parts if part.name), None)
        )
        self._live_call_index = live_index
        live: Final = tuple(part for part in new_parts if not part.name or part.index == live_index)
        self._held_calls = MappingProxyType(
            {
                **{index: (template, held_part.extended(parts)) for index, (template, held_part) in held.items()},
                **{part.index: (chunk, part) for part in new_parts if part.name and part.index != live_index},
            }
        )
        return tuple(self._with_tool_call(chunk, part, keep_role=position == 0) for position, part in enumerate(live))

    @staticmethod
    def _split(chunk: "ModelResponseStream") -> "list[ModelResponseStream]":
        """Return ``[chunk]``, or ``[content_chunk, finish_chunk]`` if combined."""
        if not _CombinedChunkSplitter._is_combined(chunk):
            return [chunk]

        # Content chunk: keep the delta payload, clear the finish_reason.
        content_chunk: Final = copy.deepcopy(chunk)
        content_chunk.choices[0].finish_reason = None
        _CombinedChunkSplitter._clear_usage(content_chunk)

        # Finish chunk: keep finish_reason (and usage), clear the delta payload.
        finish_chunk: Final = copy.deepcopy(chunk)
        finish_delta: Final = finish_chunk.choices[0].delta
        finish_delta.content = None
        if hasattr(finish_delta, "tool_calls"):
            finish_delta.tool_calls = None
        if hasattr(finish_delta, "reasoning_content"):
            finish_delta.reasoning_content = None
        if hasattr(finish_delta, "thinking_blocks"):
            finish_delta.thinking_blocks = None
        return [content_chunk, finish_chunk]

    @staticmethod
    def _with_thinking_block(
        chunk: "ModelResponseStream",
        block: ChatCompletionThinkingBlock | ChatCompletionRedactedThinkingBlock,
        *,
        keep_role: bool,
    ) -> "ModelResponseStream":
        piece: Final = copy.deepcopy(chunk)
        role: Final = getattr(piece.choices[0].delta, "role", None) if keep_role else None
        thinking: Final = block.get("thinking") if block["type"] == "thinking" else None
        piece.choices[0].delta = Delta(role=role, reasoning_content=thinking or None, thinking_blocks=[block])
        return piece

    @staticmethod
    def _split_thinking_blocks(chunk: "ModelResponseStream") -> "tuple[ModelResponseStream, ...]":
        """Anthropic streams one content block per thinking block, so a delta carrying several is split per block."""
        choices: Final = _optional_attr_sequence(chunk, "choices")
        if len(choices) != 1:
            return (chunk,)
        delta: Final = _optional_attr(choices[0], "delta")
        blocks: Final = _optional_attr_sequence(delta, "thinking_blocks")
        if len(blocks) < 2 or _optional_attr(delta, "content") or _optional_attr(delta, "tool_calls"):
            return (chunk,)
        return tuple(
            _CombinedChunkSplitter._with_thinking_block(
                chunk, _THINKING_BLOCK.validate_python(block), keep_role=position == 0
            )
            for position, block in enumerate(blocks)
        )

    @staticmethod
    def _without_sibling_finish(chunk: "ModelResponseStream") -> "ModelResponseStream":
        choices: Final = _optional_attr_sequence(chunk, "choices")
        if (
            len(choices) != 1
            or _optional_attr(choices[0], "index") in (None, 0)
            or _optional_attr(choices[0], "finish_reason") is None
        ):
            return chunk
        unfinished: Final = copy.deepcopy(chunk)
        unfinished.choices[0].finish_reason = None
        return unfinished

    @staticmethod
    def _carries_only_unrenderable_reasoning_details(chunk: "ModelResponseStream") -> bool:
        choices: Final = _optional_attr_sequence(chunk, "choices")
        return (
            len(choices) == 1
            and getattr(chunk, "usage", None) is None
            and bool(_optional_attr_sequence(_optional_attr(choices[0], "delta"), "reasoning_details"))
            and _is_blank_delta(chunk)
        )

    def _gemini_carrier_chunk(
        self,
        template: "ModelResponseStream",
        block: ChatCompletionThinkingBlock | ChatCompletionRedactedThinkingBlock,
    ) -> "ModelResponseStream":
        carrier: Final = self._with_thinking_block(template, block, keep_role=False)
        carrier.choices[0].finish_reason = None
        self._clear_usage(carrier)
        return carrier

    def _consume_gemini_signature(self) -> str | None:
        raw: Final = self._pending_gemini_raw_signature
        if raw is None or raw == self._last_emitted_gemini_raw_signature:
            return None
        self._pending_gemini_raw_signature = None
        self._last_emitted_gemini_raw_signature = raw
        return gemini_thought_signature(raw)

    def _gemini_pending_carrier(
        self, template: "ModelResponseStream", *, allow_redacted: bool
    ) -> "ModelResponseStream | None":
        if self._in_gemini_thinking_block:
            self._in_gemini_thinking_block = False
            wrapped: Final = self._consume_gemini_signature()
            if wrapped is None:
                return None
            return self._gemini_carrier_chunk(
                template,
                ChatCompletionThinkingBlock(type="thinking", thinking="", signature=wrapped),
            )
        if allow_redacted and (self._saw_thinking_in_turn or self._saw_tool_calls_in_turn):
            wrapped_redacted: Final = self._consume_gemini_signature()
            if wrapped_redacted is None:
                return None
            return self._gemini_carrier_chunk(
                template,
                ChatCompletionRedactedThinkingBlock(type="redacted_thinking", data=wrapped_redacted),
            )
        return None

    def _attach_gemini_signature(self, chunk: "ModelResponseStream") -> "tuple[ModelResponseStream, ...]":
        if _optional_attr_sequence(chunk, "choices"):
            self._last_chunk_template = chunk
        piece: Final = _ThinkingPiece.of(chunk)
        if piece is not None:
            self._saw_thinking_in_turn = True
            self._in_gemini_thinking_block = True
            if (
                piece.signature
                and self._pending_gemini_raw_signature is not None
                and piece.signature == self._pending_gemini_raw_signature
            ):
                wrapped: Final = self._consume_gemini_signature()
                if wrapped is not None:
                    keep_role: Final = bool(_optional_attr(chunk.choices[0].delta, "role"))
                    return (
                        self._with_thinking_block(
                            chunk, piece.block(text=piece.text, signature=wrapped), keep_role=keep_role
                        ),
                    )
            return (chunk,)
        if not _optional_attr_sequence(chunk, "choices"):
            return (chunk,)
        carrier: Final = self._gemini_pending_carrier(
            chunk,
            allow_redacted=(_chunk_has_tool_calls(chunk) or _chunk_has_finish_reason(chunk)),
        )
        return (carrier, chunk) if carrier is not None else (chunk,)

    def _flush_end_of_stream(self) -> "tuple[ModelResponseStream, ...]":
        template: Final = self._last_chunk_template
        carrier: Final = self._gemini_pending_carrier(template, allow_redacted=True) if template is not None else None
        pending: Final = (carrier,) if carrier is not None else ()
        return (*pending, *self._end_thinking_run(), *self._release_held_calls())

    def _expand(self, chunk: "ModelResponseStream") -> "tuple[ModelResponseStream, ...]":
        if _chunk_has_tool_calls(chunk):
            self._saw_tool_calls_in_turn = True
        harvested_sig: Final = _harvest_gemini_thought_signature(chunk)
        if harvested_sig is not None and harvested_sig != self._last_emitted_gemini_raw_signature:
            self._pending_gemini_raw_signature = harvested_sig
        if self._carries_only_unrenderable_reasoning_details(chunk):
            return ()
        split_chunks: Final = tuple(
            split_chunk
            for combined_chunk in self._split(self._without_sibling_finish(chunk))
            for split_chunk in self._split_by_payload_kind(combined_chunk)  # comprehension-ok: flattens nested splits
        )
        block_chunks: Final = tuple(itertools.chain.from_iterable(map(self._split_thinking_blocks, split_chunks)))
        gemini_signed_chunks: Final = tuple(
            itertools.chain.from_iterable(map(self._attach_gemini_signature, block_chunks))
        )
        signed_chunks: Final = tuple(itertools.chain.from_iterable(map(self._defer_signature, gemini_signed_chunks)))
        return tuple(itertools.chain.from_iterable(map(self._route_tool_calls, signed_chunks)))

    def _end_thinking_run(self) -> "tuple[ModelResponseStream, ...]":
        held: Final = self._held_signature
        self._held_signature = None
        self._unsigned_thinking = io.StringIO()
        self._unsigned_thinking_length = 0
        self._thinking_index = None
        return (held,) if held is not None else ()

    def _defer_signature(self, chunk: "ModelResponseStream") -> "tuple[ModelResponseStream, ...]":
        """Stream a signed thinking chunk's new text as thinking and send its signature once, when the block ends.

        Anthropic-shaped producers stream unsigned text and then sign it, either with no text or
        restating the unsigned text, which passes through untouched. Mistral signs every chunk while
        each one still carries new text, which would otherwise collapse into ``signature_delta``
        events and lose the text.
        """
        piece: Final = _ThinkingPiece.of(chunk)
        released: Final = self._end_thinking_run() if piece is None or piece.index != self._thinking_index else ()
        if piece is None:
            return (*released, chunk)
        self._thinking_index = piece.index
        if not piece.signature:
            self._unsigned_thinking_length += self._unsigned_thinking.write(piece.text)
            return (*released, chunk)
        self._held_signature = None
        if not piece.text or self._restates_unsigned_thinking(piece.text):
            return (*released, chunk)
        signature_chunk: Final = self._with_thinking_block(
            chunk, piece.block(text="", signature=piece.signature), keep_role=False
        )
        self._clear_usage(signature_chunk)
        self._held_signature = signature_chunk
        return (*released, self._with_thinking_block(chunk, piece.block(text=piece.text, signature=""), keep_role=True))

    def _restates_unsigned_thinking(self, text: str) -> bool:
        return len(text) == self._unsigned_thinking_length and text == self._unsigned_thinking.getvalue()

    def __iter__(self) -> "Iterator[ModelResponseStream]":
        return self

    @staticmethod
    def _unsigned_thinking_text(
        blocks: Sequence[Mapping[str, object]],
    ) -> str | None:
        """Return the combined thinking text when no block carries a signature.

        The block opener seeds a ``thinking_blocks`` start body with the full
        thinking text while the delta re-emits it, so SSE accumulators would
        collect it twice; the ``reasoning_content`` branch opens an empty body.
        Signature-carrying blocks are kept intact so ``signature_delta``
        suppression of the full-text snapshot still applies.
        """
        if any(block.get("signature") for block in blocks if isinstance(block, dict)):
            return None
        thinking_text: Final = joined(
            "",
            (
                block.get("thinking") or ""
                for block in blocks
                if isinstance(block, dict) and block.get("type") == "thinking"
            ),
        )
        return thinking_text or None

    def __next__(self) -> "ModelResponseStream":
        if self._buffer:
            return self._buffer.popleft()
        if self._sync_iter is None:
            self._sync_iter = iter(self._stream)
        while not self._buffer:
            try:
                chunk = next(self._sync_iter)
            except StopIteration:
                self._buffer.extend(self._flush_end_of_stream())
                if not self._buffer:
                    raise
                break
            self._buffer.extend(self._expand(chunk))
        return self._buffer.popleft()

    def __aiter__(self) -> "AsyncIterator[ModelResponseStream]":
        return self

    async def __anext__(self) -> "ModelResponseStream":
        if self._buffer:
            return self._buffer.popleft()
        if self._async_iter is None:
            self._async_iter = self._stream.__aiter__()
        while not self._buffer:
            try:
                chunk = await self._async_iter.__anext__()
            except StopAsyncIteration:
                self._buffer.extend(self._flush_end_of_stream())
                if not self._buffer:
                    raise
                break
            self._buffer.extend(self._expand(chunk))
        return self._buffer.popleft()


class AnthropicStreamWrapper(AdapterCompletionStreamWrapper):
    """
    - first chunk return 'message_start'
    - content block must be started and stopped
    - finish_reason must map exactly to anthropic reason, else anthropic client won't be able to parse it.
    """

    from litellm.types.llms.anthropic import (
        ContentBlockContentBlockDict,
        ContentBlockStart,
        ContentBlockStartText,
        TextBlock,
    )

    sent_first_chunk: bool = False
    sent_content_block_start: bool = False
    sent_content_block_finish: bool = False
    current_content_block_type: Literal["text", "tool_use", "thinking", "redacted_thinking"] = "text"
    current_thinking_block_index: int | None = None
    current_thinking_block_closed: bool = False
    sent_last_message: bool = False
    holding_chunk: ContentBlockDelta | None = None
    holding_stop_reason_chunk: MessageBlockDelta | None = None
    queued_usage_chunk: bool = False
    current_content_block_index: int = 0

    def __init__(
        self,
        completion_stream: _ChunkStream,
        model: str,
        tool_name_mapping: dict[str, str] | None = None,
        applied_edits: list[AppliedEdit] | None = None,
        compaction_block: CompactionBlock | None = None,
        iterations_usage: list[UsageIteration] | None = None,
        litellm_logging_obj: "LiteLLMLoggingObject | None" = None,
        safeguards_evaluator: "SafeguardsEvaluator | None" = None,
        completion_request: Mapping[str, object] | None = None,
    ):
        # Wrap the upstream stream so chunks that carry both content and a
        # finish_reason (fake-streamed providers) are split into two — see
        # _CombinedChunkSplitter.
        combined_chunk_splitter: Final = _CombinedChunkSplitter(completion_stream)
        super().__init__(combined_chunk_splitter)
        self._combined_chunk_splitter: Final = combined_chunk_splitter
        self.model = model
        self.completion_request: Final = completion_request
        self._message_id: str = f"msg_{uuid.uuid4()}"
        if litellm_logging_obj is not None:
            litellm_logging_obj.record_streamed_anthropic_message_id(self._message_id)
        self.litellm_logging_obj = litellm_logging_obj
        self.safeguards_evaluator: Final = safeguards_evaluator
        # Mapping of truncated tool names to original names (for OpenAI's 64-char limit)
        self.tool_name_mapping = tool_name_mapping or {}
        # Polyfill applied_edits on final message_delta.
        self.applied_edits: list[AppliedEdit] = list(applied_edits or [])
        # Synthesized compaction block from compact_20260112 polyfill (streaming).
        self.compaction_block = compaction_block
        self.iterations_usage = iterations_usage
        # The provider's error behind this stream's error frame, for a router that accounts for it.
        self.stream_failure: Exception | None = None
        self._refusal_text: str = ""
        self._paused_turn: bool = False
        self._claude_refusal_stop_details: AnthropicStopDetails | None = None
        self.sent_compaction_block: bool = False
        # Per-phase flags so the compaction block's start/delta/stop events
        # are emitted (and the public state machine is advanced) in
        # lock-step with the caller actually consuming each event. Pre-
        # queuing all three would set ``sent_content_block_finish=True``
        # before the client received ``content_block_stop``, leaving the
        # observable state inconsistent during the drain window.
        self.sent_compaction_block_start: bool = False
        self.sent_compaction_block_delta: bool = False
        # Per-instance queue for buffering multiple chunks. Must be initialized
        # here (not at class level) so concurrent streams don't share the same
        # deque and corrupt each other's SSE event order.
        self.chunk_queue: deque[_AnthropicStreamEvent] = deque()
        # Per-instance default content block. Must be initialized here (not at
        # class level) so concurrent streams don't share the same mutable dict
        # — `_should_start_new_content_block` mutates `tool_block["name"]` in
        # place, which would otherwise leak across streams.
        self.current_content_block_start: AnthropicStreamWrapper.ContentBlockContentBlockDict = self.TextBlock(
            type="text",
            text="",
        )
        self._unsigned_thinking_block_index: int | None = None

    @property
    def chunks(self) -> "list[ModelResponseStream] | None":
        return self._combined_chunk_splitter.chunks

    @property
    def finish_evidence(self) -> FinishEvidence:
        return self._combined_chunk_splitter.finish_evidence

    @property
    def messages(self) -> "list[AllMessageValues] | None":
        return self._combined_chunk_splitter.messages

    def _merge_usage_into_held_stop_reason_chunk(self, chunk: "ModelResponseStream") -> MessageBlockDelta:
        """Merge usage data from ``chunk`` into the held ``message_delta`` chunk.

        Shared by both the sync ``__next__`` and async ``__anext__`` paths so
        the subtle hold-and-merge logic (cache tokens, ``context_management``
        attachment, ``UsageDelta`` shape) lives in exactly one place.

        Caller is responsible for managing ``self.holding_stop_reason_chunk``
        and ``self.queued_usage_chunk`` state and for queuing the returned
        merged chunk.
        """
        assert self.holding_stop_reason_chunk is not None
        merged_chunk: Final = self.holding_stop_reason_chunk.copy()
        if "delta" not in merged_chunk:
            merged_chunk["delta"] = {}

        from .transformation import LiteLLMAnthropicMessagesAdapter

        usage_dict: UsageDelta = LiteLLMAnthropicMessagesAdapter.translate_openai_usage_to_anthropic_usage_delta(
            chunk.usage
        )
        if self.applied_edits and "context_management" not in merged_chunk:
            merged_chunk["context_management"] = ContextManagementResponse(applied_edits=list(self.applied_edits))
        return self._augment_message_delta_usage({**merged_chunk, "usage": usage_dict})

    def _handle_choiceless_chunk(self, chunk: "ModelResponseStream") -> bool:
        """Consume an OpenAI-compatible chunk that carries no ``choices``.

        ``choices`` is legitimately empty on metadata-only chunks; the final
        usage chunk emitted when ``stream_options.include_usage`` is set is the
        common case (vLLM and other OpenAI-compatible servers do this). Such a
        chunk carries no content-block information, so the caller must not run
        the content-block state machine over it.

        Returns True when a merged ``message_delta`` was queued (usage folded
        into the held stop-reason chunk); False when the chunk should be
        skipped entirely.
        """
        if self.holding_stop_reason_chunk is not None and _optional_attr(chunk, "usage") is not None:
            self.chunk_queue.append(self._merge_usage_into_held_stop_reason_chunk(chunk))
            self.queued_usage_chunk = True
            self.holding_stop_reason_chunk = None
            return True
        return False

    def _ensure_context_management_attached(self, message_delta_chunk: MessageBlockDelta) -> MessageBlockDelta:
        """Attach ``context_management`` to a ``message_delta`` chunk if
        ``self.applied_edits`` is non-empty and the chunk does not already
        carry it. Returns the (possibly new) chunk dict.

        Centralizing this guard ensures every ``message_delta`` emission
        path (merge-with-usage and direct-flush-of-held) consistently
        surfaces ``applied_edits`` to the client.
        """
        if not self.applied_edits or "context_management" in message_delta_chunk:
            return message_delta_chunk
        augmented: Final = message_delta_chunk.copy()
        augmented["context_management"] = ContextManagementResponse(applied_edits=list(self.applied_edits))
        return augmented

    def _augment_message_delta_usage(self, message_delta_chunk: MessageBlockDelta) -> MessageBlockDelta:
        """Attach polyfill compaction iteration usage to the final message_delta.

        Also defensively re-attaches ``context_management`` so the direct
        held-chunk flush path stays in sync with the merge path's guarantee
        when ``self.applied_edits`` is non-empty.
        """
        message_delta_chunk = self._ensure_context_management_attached(message_delta_chunk)
        if self.iterations_usage is None:
            return message_delta_chunk
        usage: Final = message_delta_chunk.get("usage")
        if not isinstance(usage, dict) or "iterations" in usage:
            return message_delta_chunk

        input_tokens: Final = usage.get("input_tokens", 0) or 0
        output_tokens: Final = usage.get("output_tokens", 0) or 0
        augmented: Final = message_delta_chunk.copy()
        augmented_usage: Final[_UsageDeltaWithIterations] = {**usage}
        iterations: Final[list[UsageIteration]] = list(self.iterations_usage)
        # Only emit a ``message`` iteration when we have real token data.
        # Without a separate usage chunk (e.g. provider sent finish_reason
        # alone), the held ``message_delta`` carries placeholder zeros from
        # the translate step; reporting a zero-token iteration would be
        # misleading and inconsistent with the non-streaming path.
        if input_tokens > 0 or output_tokens > 0:
            message_iteration: Final[UsageIteration] = {
                "type": "message",
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
            }
            iterations.append(message_iteration)
        augmented_usage["iterations"] = iterations
        return {**augmented, "usage": augmented_usage}

    def _next_compaction_event(self) -> dict[str, object] | None:
        """Return the next compaction content-block SSE event, or ``None``.

        Anthropic delivers compaction as a single delta (no token-by-token
        streaming), but we still surface it as a proper
        start → delta → stop trio. Each call returns exactly one event so
        the state machine (``sent_content_block_finish``,
        ``current_content_block_index``) is advanced *only* when the
        terminal stop event is actually handed back to the caller. This
        prevents an observable window where the flags claim the block is
        finished while the stop event is still buffered.
        """
        if self.compaction_block is None or self.sent_compaction_block:
            return None

        compaction_index: Final = self.current_content_block_index

        if not self.sent_compaction_block_start:
            self.sent_compaction_block_start = True
            return {
                "type": "content_block_start",
                "index": compaction_index,
                # Mirror the text-block shape ({"type": "text", "text": ""}):
                # send an empty ``content`` field so clients that introspect
                # ``content_block_start`` see the full block schema. The
                # actual summary text arrives via the ``content_block_delta``
                # below.
                "content_block": {"type": "compaction", "content": ""},
            }

        if not self.sent_compaction_block_delta:
            self.sent_compaction_block_delta = True
            summary_content: Final = self.compaction_block.get("content") or ""
            return {
                "type": "content_block_delta",
                "index": compaction_index,
                "delta": {"type": "compaction_delta", "content": summary_content},
            }

        stop_event: Final[dict[str, object]] = {
            "type": "content_block_stop",
            "index": compaction_index,
        }
        # Don't touch ``sent_content_block_finish`` here: that flag is the
        # state machine for the regular text/tool_use/thinking block and is
        # independent of the synthetic compaction block lifecycle. Conflating
        # them would let outside observers (subclass overrides, introspection
        # hooks, exception paths) see ``sent_content_block_finish=True``
        # without any regular content block ever having started.
        self._increment_content_block_index()
        self.sent_compaction_block = True
        return stop_event

    def _create_initial_usage_delta(self) -> UsageDelta:
        """
        Optionally estimate prompt tokens without consuming upstream chunks.

        Output and cache counts start at zero. Provider usage in message_delta
        remains authoritative. Failed estimates fall back to zero.
        """
        return UsageDelta(
            input_tokens=(
                self._estimate_initial_input_tokens()
                if litellm.anthropic_messages_estimate_initial_input_tokens is True
                else 0
            ),
            output_tokens=0,
            cache_creation_input_tokens=0,
            cache_read_input_tokens=0,
        )

    def _estimate_initial_input_tokens(self) -> int:
        try:
            request: Final = self.completion_request or {}
            messages: Final = _PROMPT_MESSAGES.validate_python(request.get("messages", self.messages))
            if not messages:
                return 0
            materialized_messages: Final = cast(  # cast-ok: JSON-mode serialization preserves validated message types and materializes iterable content
                list[AllMessageValues], _PROMPT_MESSAGES.dump_python(messages, mode="json")
            )
            model: Final = request.get("model", self.model)
            tools: Final = request.get("tools")
            return litellm.token_counter(  # pyright: ignore[reportUnknownMemberType]  # token_counter's public signature is partially untyped
                model=model if isinstance(model, str) else self.model,
                messages=materialized_messages,
                tools=_PROMPT_TOOLS.validate_python(tools) if tools is not None else None,
                use_default_image_token_count=True,
            )
        except Exception:  # noqa: BLE001  # prompt estimation must not interrupt the stream
            return 0

    def __next__(self) -> _AnthropicStreamEvent:
        return self._signed_thinking_event(self._next_event())

    async def __anext__(self) -> _AnthropicStreamEvent:
        return self._signed_thinking_event(await self._anext_event())

    def _signed_thinking_event(self, event: _AnthropicStreamEvent) -> _AnthropicStreamEvent:
        match event:
            case {"type": "content_block_start", "index": int() as index, "content_block": {"type": "thinking"}}:
                self._unsigned_thinking_block_index = index
                return event
            case {"type": "content_block_delta", "index": int() as index, "delta": {"type": "signature_delta"}} if (
                index == self._unsigned_thinking_block_index
            ):
                self._unsigned_thinking_block_index = None
                return event
            case {"type": "content_block_stop", "index": int() as index} if (
                index == self._unsigned_thinking_block_index
            ):
                self._unsigned_thinking_block_index = None
                self.chunk_queue.appendleft(event)
                return ContentBlockDelta(
                    type="content_block_delta",
                    index=index,
                    delta=ContentThinkingSignatureBlockDelta(type="signature_delta", signature=""),
                )
            case _:
                return event

    def _next_event(self) -> _AnthropicStreamEvent:
        from .transformation import LiteLLMAnthropicMessagesAdapter

        try:
            # Always return queued chunks first
            if self.chunk_queue:
                return self.chunk_queue.popleft()

            # Queue initial chunks if not sent yet
            if self.sent_first_chunk is False:
                self.sent_first_chunk = True
                self.chunk_queue.append(
                    {
                        "type": "message_start",
                        "message": {
                            "id": self._message_id,
                            "type": "message",
                            "role": "assistant",
                            "content": [],
                            "model": self.model,
                            "stop_reason": None,
                            "stop_sequence": None,
                            "usage": self._create_initial_usage_delta(),
                        },
                    }
                )
                return self.chunk_queue.popleft()

            if self.sent_compaction_block is False and self.compaction_block is not None:
                compaction_event: Final = self._next_compaction_event()
                if compaction_event is not None:
                    return compaction_event

            for chunk in self.completion_stream:
                if chunk == "None" or chunk is None:
                    raise Exception

                if not getattr(chunk, "choices", None):
                    if self._handle_choiceless_chunk(chunk):
                        return self.chunk_queue.popleft()
                    continue

                should_start_new_block = self._should_start_new_content_block(chunk)
                is_opening_first_block = self.sent_content_block_start is False
                if is_opening_first_block and _is_blank_delta(chunk):
                    continue
                if is_opening_first_block:
                    self.sent_content_block_start = True
                    self.sent_content_block_finish = False
                    self.chunk_queue.append(
                        {
                            "type": "content_block_start",
                            "index": self.current_content_block_index,
                            "content_block": self.current_content_block_start,
                        }
                    )
                elif should_start_new_block:
                    self._increment_content_block_index()

                # applied_edits only needs to flow to the final message_delta
                # (when finish_reason is set); skip threading it through every
                # intermediate chunk. For the hold-and-merge path below,
                # context_management is attached directly to the merged chunk,
                # so the translated ``processed_chunk`` would be discarded —
                # skip the applied_edits attachment in that case to avoid
                # allocating a throwaway ``MessageBlockDelta``.
                will_merge_into_held = (
                    self.holding_stop_reason_chunk is not None and getattr(chunk, "usage", None) is not None
                )
                is_final_chunk = chunk.choices[0].finish_reason is not None
                processed_chunk = LiteLLMAnthropicMessagesAdapter().translate_streaming_openai_response_to_anthropic(
                    response=chunk,
                    current_content_block_index=self.current_content_block_index,
                    applied_edits=(self.applied_edits if is_final_chunk and not will_merge_into_held else None),
                )
                processed_chunk = self._with_stop_reason_fields(processed_chunk)

                # Check if this is a usage chunk and we have a held stop_reason chunk
                if will_merge_into_held:
                    merged_chunk = self._merge_usage_into_held_stop_reason_chunk(chunk)
                    self.chunk_queue.append(merged_chunk)
                    self.queued_usage_chunk = True
                    self.holding_stop_reason_chunk = None
                    return self.chunk_queue.popleft()

                if self.queued_usage_chunk:
                    # Usage has already been merged + emitted. Any trailing
                    # provider events would violate Anthropic SSE ordering
                    # (no chunks may follow the final ``message_delta``), so
                    # silently drop them — matches the async ``__anext__``
                    # behavior where the block-handling logic is gated on
                    # ``not self.queued_usage_chunk``.
                    continue

                if should_start_new_block and not is_opening_first_block and not self.sent_content_block_finish:
                    # Queue the sequence: content_block_stop -> content_block_start
                    # -> (optionally) the trigger chunk's delta.
                    #
                    # The synthesized content_block_start always carries an
                    # empty body, so the chunk that *triggered* the transition
                    # also carries the new block's first delta. It must be
                    # re-emitted or the first token of the new block is lost.
                    # This applies to text_delta and thinking_delta (the first
                    # non-empty text/thinking token) as well as input_json_delta
                    # (providers like xAI/Gemini bundle tool arguments with the
                    # function name/id in a single chunk).

                    # 1. Stop current content block
                    self.chunk_queue.append(
                        {
                            "type": "content_block_stop",
                            "index": max(self.current_content_block_index - 1, 0),
                        }
                    )

                    # 2. Start new content block
                    self.chunk_queue.append(
                        {
                            "type": "content_block_start",
                            "index": self.current_content_block_index,
                            "content_block": self.current_content_block_start,
                        }
                    )

                    # 3. If the trigger chunk carries delta content, queue it
                    # so the first delta of the new block is not silently dropped.
                    if self._delta_has_content(processed_chunk):
                        self.chunk_queue.append(processed_chunk)

                    self.sent_content_block_finish = False
                    return self.chunk_queue.popleft()

                if processed_chunk["type"] == "content_block_delta" and not self._delta_has_content(processed_chunk):
                    # A tool_use block opens with empty arguments (Bedrock Converse's
                    # ``contentBlockStart``, OpenAI's ``arguments: ""``), so flush the
                    # block start queued above instead of waiting for the next upstream
                    # chunk, which on a trailing-burst provider is the whole generation.
                    if self.chunk_queue:
                        return self.chunk_queue.popleft()
                    continue

                if processed_chunk["type"] == "message_delta" and self.sent_content_block_finish is False:
                    # Queue both the content_block_stop and the message_delta
                    self.chunk_queue.append(
                        {
                            "type": "content_block_stop",
                            "index": self.current_content_block_index,
                        }
                    )
                    self.sent_content_block_finish = True
                    if processed_chunk.get("delta", {}).get("stop_reason") is not None:
                        self.holding_stop_reason_chunk = processed_chunk
                    else:
                        processed_chunk = self._augment_message_delta_usage(processed_chunk)
                        self.chunk_queue.append(processed_chunk)
                    return self.chunk_queue.popleft()
                elif self.holding_chunk is not None:
                    self.chunk_queue.append(self.holding_chunk)
                    if processed_chunk.get("type") == "message_delta":
                        processed_chunk = self._augment_message_delta_usage(processed_chunk)
                    self.chunk_queue.append(processed_chunk)
                    self.holding_chunk = None
                    return self.chunk_queue.popleft()
                else:
                    if processed_chunk.get("type") == "message_delta":
                        processed_chunk = self._augment_message_delta_usage(processed_chunk)
                    self.chunk_queue.append(processed_chunk)
                    return self.chunk_queue.popleft()

            # Handle any remaining held chunks after stream ends. The
            # buffered ``holding_chunk`` (a ``content_block_delta``) must
            # precede the final ``message_delta`` so Anthropic SSE event
            # ordering is preserved. When ``queued_usage_chunk`` is True,
            # the final ``message_delta`` has already been emitted; any
            # buffered content delta is dropped rather than emitted after
            # ``message_delta`` (which would violate SSE ordering and may
            # confuse strict Anthropic SDK clients).
            if not self.queued_usage_chunk:
                if self.holding_chunk is not None:
                    self.chunk_queue.append(self.holding_chunk)
                    self.holding_chunk = None
                if self.holding_stop_reason_chunk is not None:
                    # A final ``message_delta`` must be preceded by
                    # ``content_block_stop`` so the emitted SSE stays in
                    # valid Anthropic order (... -> content_block_stop ->
                    # message_delta). Emit ``content_block_stop`` here if
                    # the active content block was not already closed.
                    if not self.sent_content_block_finish:
                        self.chunk_queue.append(
                            {
                                "type": "content_block_stop",
                                "index": self.current_content_block_index,
                            }
                        )
                        self.sent_content_block_finish = True
                    self.chunk_queue.append(self._augment_message_delta_usage(self.holding_stop_reason_chunk))
                    self.holding_stop_reason_chunk = None
            else:
                self.holding_chunk = None

            if not self.sent_last_message:
                self.sent_last_message = True
                self.chunk_queue.append({"type": "message_stop"})

            if self.chunk_queue:
                return self.chunk_queue.popleft()

            raise StopIteration
        except StopIteration:
            if self.chunk_queue:
                return self.chunk_queue.popleft()
            # Handle any held stop_reason chunk. Emit ``content_block_stop``
            # first if the active content block was not already closed, so
            # Anthropic SSE ordering is preserved (content_block_stop ->
            # message_delta).
            if self.holding_stop_reason_chunk is not None:
                if not self.sent_content_block_finish:
                    self.sent_content_block_finish = True
                    self.chunk_queue.append(self._augment_message_delta_usage(self.holding_stop_reason_chunk))
                    self.holding_stop_reason_chunk = None
                    return {
                        "type": "content_block_stop",
                        "index": self.current_content_block_index,
                    }
                held: Final = self._augment_message_delta_usage(self.holding_stop_reason_chunk)
                self.holding_stop_reason_chunk = None
                return held
            if self.sent_last_message is False:
                self.sent_last_message = True
                return {"type": "message_stop"}
            raise StopIteration

    async def _anext_event(self) -> _AnthropicStreamEvent:
        from .transformation import LiteLLMAnthropicMessagesAdapter

        try:
            # Always return queued chunks first
            if self.chunk_queue:
                return self.chunk_queue.popleft()

            # Queue initial chunks if not sent yet
            if self.sent_first_chunk is False:
                self.sent_first_chunk = True
                self.chunk_queue.append(
                    {
                        "type": "message_start",
                        "message": {
                            "id": self._message_id,
                            "type": "message",
                            "role": "assistant",
                            "content": [],
                            "model": self.model,
                            "stop_reason": None,
                            "stop_sequence": None,
                            "usage": self._create_initial_usage_delta(),
                        },
                    }
                )
                return self.chunk_queue.popleft()

            if self.sent_compaction_block is False and self.compaction_block is not None:
                compaction_event: Final = self._next_compaction_event()
                if compaction_event is not None:
                    return compaction_event

            async for chunk in self.completion_stream:
                if chunk == "None" or chunk is None:
                    raise Exception

                if not getattr(chunk, "choices", None):
                    if self._handle_choiceless_chunk(chunk):
                        return self.chunk_queue.popleft()
                    continue

                should_start_new_block = self._should_start_new_content_block(chunk)
                is_opening_first_block = self.sent_content_block_start is False
                if is_opening_first_block and _is_blank_delta(chunk):
                    continue
                if is_opening_first_block:
                    self.sent_content_block_start = True
                    self.sent_content_block_finish = False
                    self.chunk_queue.append(
                        {
                            "type": "content_block_start",
                            "index": self.current_content_block_index,
                            "content_block": self.current_content_block_start,
                        }
                    )
                elif should_start_new_block:
                    self._increment_content_block_index()

                # applied_edits only needs to flow to the final message_delta
                # (when finish_reason is set); skip threading it through every
                # intermediate chunk. For the hold-and-merge path below,
                # context_management is attached directly to the merged chunk,
                # so the translated ``processed_chunk`` would be discarded —
                # skip the applied_edits attachment in that case to avoid
                # allocating a throwaway ``MessageBlockDelta``.
                will_merge_into_held = (
                    self.holding_stop_reason_chunk is not None and getattr(chunk, "usage", None) is not None
                )
                is_final_chunk = chunk.choices[0].finish_reason is not None
                processed_chunk = LiteLLMAnthropicMessagesAdapter().translate_streaming_openai_response_to_anthropic(
                    response=chunk,
                    current_content_block_index=self.current_content_block_index,
                    applied_edits=(self.applied_edits if is_final_chunk and not will_merge_into_held else None),
                )
                processed_chunk = self._with_stop_reason_fields(processed_chunk)

                # Check if this is a usage chunk and we have a held stop_reason chunk
                if will_merge_into_held:
                    merged_chunk = self._merge_usage_into_held_stop_reason_chunk(chunk)
                    self.chunk_queue.append(merged_chunk)
                    self.queued_usage_chunk = True
                    self.holding_stop_reason_chunk = None
                    return self.chunk_queue.popleft()

                # Check if this processed chunk has a stop_reason - hold it for next chunk

                if not self.queued_usage_chunk:
                    if should_start_new_block and not is_opening_first_block and not self.sent_content_block_finish:
                        # Queue the sequence: content_block_stop -> content_block_start
                        # -> (optionally) the trigger chunk's delta.
                        #
                        # The synthesized content_block_start always carries an
                        # empty body, so the chunk that *triggered* the transition
                        # also carries the new block's first delta. It must be
                        # re-emitted or the first token of the new block is lost.
                        # This applies to text_delta and thinking_delta (the
                        # first non-empty text/thinking token) as well as
                        # input_json_delta (providers like xAI/Gemini bundle tool
                        # arguments with the function name/id in a single chunk).

                        # 1. Stop current content block
                        self.chunk_queue.append(
                            {
                                "type": "content_block_stop",
                                "index": max(self.current_content_block_index - 1, 0),
                            }
                        )
                        self.chunk_queue.append(
                            {
                                "type": "content_block_start",
                                "index": self.current_content_block_index,
                                "content_block": self.current_content_block_start,
                            }
                        )

                        # 3. If the trigger chunk carries delta content, queue it
                        # so the first delta of the new block is not silently dropped.
                        if self._delta_has_content(processed_chunk):
                            self.chunk_queue.append(processed_chunk)

                        # Reset state for new block
                        self.sent_content_block_finish = False
                        return self.chunk_queue.popleft()

                    if processed_chunk["type"] == "content_block_delta" and not self._delta_has_content(
                        processed_chunk
                    ):
                        # See ``__next__``: flush the queued block start (issue #32004).
                        if self.chunk_queue:
                            return self.chunk_queue.popleft()
                        continue

                    if processed_chunk["type"] == "message_delta" and self.sent_content_block_finish is False:
                        # Queue both the content_block_stop and the holding chunk
                        self.chunk_queue.append(
                            {
                                "type": "content_block_stop",
                                "index": self.current_content_block_index,
                            }
                        )
                        self.sent_content_block_finish = True
                        if processed_chunk.get("delta", {}).get("stop_reason") is not None:
                            self.holding_stop_reason_chunk = processed_chunk
                        else:
                            processed_chunk = self._augment_message_delta_usage(processed_chunk)
                            self.chunk_queue.append(processed_chunk)
                        return self.chunk_queue.popleft()
                    elif self.holding_chunk is not None:
                        # Queue both chunks
                        self.chunk_queue.append(self.holding_chunk)
                        if processed_chunk.get("type") == "message_delta":
                            processed_chunk = self._augment_message_delta_usage(processed_chunk)
                        self.chunk_queue.append(processed_chunk)
                        self.holding_chunk = None
                        return self.chunk_queue.popleft()
                    else:
                        if processed_chunk.get("type") == "message_delta":
                            processed_chunk = self._augment_message_delta_usage(processed_chunk)
                        self.chunk_queue.append(processed_chunk)
                        return self.chunk_queue.popleft()

            # Handle any remaining held chunks after stream ends. The
            # buffered ``holding_chunk`` (a ``content_block_delta``) must
            # precede the final ``message_delta`` so Anthropic SSE event
            # ordering is preserved. When ``queued_usage_chunk`` is True,
            # the final ``message_delta`` has already been emitted; any
            # buffered content delta is dropped rather than emitted after
            # ``message_delta`` (which would violate SSE ordering and may
            # confuse strict Anthropic SDK clients).
            if not self.queued_usage_chunk:
                if self.holding_chunk is not None:
                    self.chunk_queue.append(self.holding_chunk)
                    self.holding_chunk = None
                if self.holding_stop_reason_chunk is not None:
                    # A final ``message_delta`` must be preceded by
                    # ``content_block_stop`` so the emitted SSE stays in
                    # valid Anthropic order (... -> content_block_stop ->
                    # message_delta). Emit ``content_block_stop`` here if
                    # the active content block was not already closed.
                    if not self.sent_content_block_finish:
                        self.chunk_queue.append(
                            {
                                "type": "content_block_stop",
                                "index": self.current_content_block_index,
                            }
                        )
                        self.sent_content_block_finish = True
                    self.chunk_queue.append(self._augment_message_delta_usage(self.holding_stop_reason_chunk))
                    self.holding_stop_reason_chunk = None
            else:
                self.holding_chunk = None

            if not self.sent_last_message:
                self.sent_last_message = True
                self.chunk_queue.append({"type": "message_stop"})

            # Return queued items if any
            if self.chunk_queue:
                return self.chunk_queue.popleft()

            raise StopIteration

        except StopIteration:
            # Handle any remaining queued chunks before stopping
            if self.chunk_queue:
                return self.chunk_queue.popleft()
            # Handle any held stop_reason chunk — clear after capturing so a
            # subsequent ``__anext__`` call doesn't re-emit the same chunk
            # (matches the sync ``__next__`` path). Emit ``content_block_stop``
            # first if the active content block was not already closed, so
            # Anthropic SSE ordering is preserved (content_block_stop ->
            # message_delta).
            if self.holding_stop_reason_chunk is not None:
                if not self.sent_content_block_finish:
                    self.sent_content_block_finish = True
                    self.chunk_queue.append(self._augment_message_delta_usage(self.holding_stop_reason_chunk))
                    self.holding_stop_reason_chunk = None
                    return {
                        "type": "content_block_stop",
                        "index": self.current_content_block_index,
                    }
                held: Final = self._augment_message_delta_usage(self.holding_stop_reason_chunk)
                self.holding_stop_reason_chunk = None
                return held
            if not self.sent_last_message:
                self.sent_last_message = True
                return {"type": "message_stop"}
            raise StopAsyncIteration

    def anthropic_sse_wrapper(self) -> Iterator[bytes]:
        """
        Convert AnthropicStreamWrapper dict chunks to Server-Sent Events format.
        Similar to the Bedrock bedrock_sse_wrapper implementation.

        This wrapper ensures dict chunks are SSE formatted with both event and data lines.
        """
        try:
            for chunk in self:
                yield anthropic_sse_frame(chunk)
        except Exception as e:  # noqa: BLE001  # boundary before the caller: any upstream failure becomes an Anthropic error event
            verbose_logger.exception("Anthropic Adapter - mid-stream error: %s", e)
            yield _mid_stream_error_sse_event(e)

    async def aclose(self) -> None:
        await self._combined_chunk_splitter.aclose()

    async def async_anthropic_sse_wrapper(self) -> AsyncIterator[bytes]:
        """
        Async version of anthropic_sse_wrapper.
        Convert AnthropicStreamWrapper dict chunks to Server-Sent Events format.
        """
        safeguard_results: Final = (
            StreamedSafeguardResults(self.safeguards_evaluator) if self.safeguards_evaluator is not None else None
        )
        try:
            async for chunk in self:
                if safeguard_results is None:
                    yield anthropic_sse_frame(chunk)
                else:
                    yield anthropic_sse_frame(await safeguard_results.observe(_SSE_EVENT.validate_python(chunk)))
        except Exception as e:  # noqa: BLE001  # boundary before the socket: any upstream failure becomes an Anthropic error event
            verbose_logger.exception("Anthropic Adapter - mid-stream error: %s", e)
            logging_obj: Final = self.litellm_logging_obj
            provider_error: Final = _provider_error(e)
            self.stream_failure = provider_error
            if logging_obj is not None and logging_obj.on_detached_stream_failure is not None:
                if provider_error is e:
                    raise
                raise provider_error from e
            stream_has_dispatched_failure_logging: Final = self._combined_chunk_splitter.has_dispatched_failure_logging
            if stream_has_dispatched_failure_logging:
                await self._combined_chunk_splitter.wait_for_failure_logging(timeout=None)
            elif logging_obj is not None:
                try:
                    await logging_obj.dispatch_failure_handlers(
                        exception=provider_error,
                        traceback_exception=traceback.format_exc(),
                        prefer_async_handlers=True,
                    )
                except Exception as failure_handler_error:  # noqa: BLE001  # a failing failure handler must not also drop the error frame
                    verbose_logger.exception(
                        "Anthropic Adapter - failure handler raised while reporting a mid-stream error: %s",
                        failure_handler_error,
                    )
            yield _mid_stream_error_sse_event(e)

    def _increment_content_block_index(self):
        self.current_content_block_index += 1

    def _with_stop_reason_fields(
        self,
        processed_chunk: ContentBlockDelta | MessageBlockDelta,
    ) -> ContentBlockDelta | MessageBlockDelta:
        if processed_chunk["type"] != "message_delta":
            return processed_chunk
        delta: Final = processed_chunk["delta"]
        if self._paused_turn:
            paused_delta: Final[MessageDelta] = {**delta, "stop_reason": "pause_turn"}
            paused_chunk: Final[MessageBlockDelta] = {**processed_chunk, "delta": paused_delta}
            return paused_chunk
        if delta.get("stop_reason") == "refusal" and self._claude_refusal_stop_details is not None:
            claude_refusal_delta: Final[MessageDelta] = {**delta, "stop_details": self._claude_refusal_stop_details}
            claude_refusal_chunk: Final[MessageBlockDelta] = {**processed_chunk, "delta": claude_refusal_delta}
            return claude_refusal_chunk
        if not self._refusal_text or delta.get("stop_reason") == "max_tokens":
            return processed_chunk
        from litellm.llms.anthropic.messages.native.utils import (
            refusal_stop_details,
        )

        refusal_delta: Final[MessageDelta] = {
            **delta,
            "stop_reason": "refusal",
            "stop_details": refusal_stop_details(self._refusal_text),
        }
        refusal_chunk: Final[MessageBlockDelta] = {**processed_chunk, "delta": refusal_delta}
        return refusal_chunk

    @staticmethod
    def _delta_has_content(processed_chunk: Mapping[str, object]) -> bool:
        """Return True if a translated chunk carries a non-empty
        ``content_block_delta`` payload.

        Gates every ``content_block_delta`` emission. An empty delta carries
        no information, and the translate fallback types empty deltas as
        ``text_delta`` regardless of the active block's type — emitting one
        into an open ``thinking`` block (e.g. Bedrock Converse sends an empty
        reasoning delta mid-block) crashes strict Anthropic SDK clients with
        "Content block is not a text block".

        Also gates re-emission after a block transition: when an upstream
        chunk both *triggers* a new content block (its type differs from the
        active block) and *carries* delta content, that content belongs to
        the new block. The synthesized ``content_block_start`` from
        ``_translate_streaming_openai_chunk_to_anthropic_content_block``
        carries an empty text, tool-use or unsigned thinking body, and only a
        signed thinking block's text rides on the start because its delta is
        a ``signature_delta``. So the trigger chunk's delta must be re-queued
        or the first token of the new block (the first non-empty text or
        unsigned thinking delta, or bundled tool arguments) is silently
        dropped.

        Delta types outside ``StreamingContentBlockDeltaType`` — the closed
        set the translate layer can produce — are treated as empty. The
        per-type payload lookup is exhaustively matched against that set in
        ``_delta_payload_field``, so extending the translate layer with a new
        delta type fails type-checking here until it is handled.
        """
        if processed_chunk.get("type") != "content_block_delta":
            return False
        delta: Final = processed_chunk.get("delta")
        if not isinstance(delta, dict):
            return False
        delta_type: Final = delta.get("type")
        if delta_type not in _STREAMING_DELTA_TYPES:
            return False
        return bool(delta.get(_delta_payload_field(delta_type)))

    def _record_anthropic_stop_fields(self, delta: object) -> None:
        from litellm.llms.anthropic.messages.native.utils import (
            anthropic_refusal_stop_details,
            anthropic_stop_reason,
        )

        if anthropic_stop_reason(delta) == "pause_turn":
            self._paused_turn = True
        claude_refusal_stop_details: Final = anthropic_refusal_stop_details(delta)
        if claude_refusal_stop_details is not None:
            self._claude_refusal_stop_details = claude_refusal_stop_details

    def _should_start_new_content_block(self, chunk: "ModelResponseStream") -> bool:
        """
        Determine if we should start a new content block based on the processed chunk.
        Override this method with your specific logic for detecting new content blocks.

        Examples of when you might want to start a new content block:
        - Switching from text to tool calls
        - Different content types in the response
        - Specific markers in the content
        """
        from litellm.llms.anthropic.messages.native.utils import refusal_reply_text

        from .transformation import LiteLLMAnthropicMessagesAdapter

        self._record_anthropic_stop_fields(chunk.choices[0].delta)
        if chunk.choices[0].finish_reason is not None:
            return False

        refusal_text: Final = refusal_reply_text(chunk.choices[0].delta)
        if refusal_text is not None:
            self._refusal_text = self._refusal_text + refusal_text

        (
            block_type,
            content_block_start,
        ) = LiteLLMAnthropicMessagesAdapter().translate_streaming_openai_chunk_to_anthropic_content_block(
            choices=chunk.choices
        )

        # Restore original tool name if it was truncated for OpenAI's 64-char limit
        if block_type == "tool_use":
            # Type narrowing: content_block_start is ToolUseBlock when block_type is "tool_use"
            from typing import cast

            from litellm.types.llms.anthropic import ToolUseBlock

            tool_block = cast(ToolUseBlock, content_block_start)

            if tool_block.get("name"):
                truncated_name: Final = tool_block["name"]
                original_name: Final = self.tool_name_mapping.get(truncated_name, truncated_name)
                tool_block["name"] = original_name

        thinking_block: Final = _first_thinking_block(chunk)
        thinking_block_index: Final = _thinking_block_index(thinking_block)
        previous_thinking_block_index: Final = self.current_thinking_block_index
        follows_closed_thinking_block: Final = self.current_thinking_block_closed and block_type == "thinking"
        self.current_thinking_block_closed = _closes_thinking_block(thinking_block)
        if (
            thinking_block_index is not None
            or block_type != self.current_content_block_type
            or follows_closed_thinking_block
        ):
            self.current_thinking_block_index = thinking_block_index

        if block_type != self.current_content_block_type:
            self.current_content_block_type = block_type
            self.current_content_block_start = content_block_start
            return True

        if follows_closed_thinking_block or (
            thinking_block_index is not None
            and previous_thinking_block_index is not None
            and thinking_block_index != previous_thinking_block_index
        ):
            self.current_content_block_start = content_block_start
            return True

        # For parallel tool calls, we'll necessarily have a new content block
        # if we get a function name since it signals a new tool call
        if block_type == "tool_use":
            from typing import cast

            from litellm.types.llms.anthropic import ToolUseBlock

            tool_block = cast(ToolUseBlock, content_block_start)
            if tool_block.get("name"):
                self.current_content_block_type = block_type
                self.current_content_block_start = content_block_start
                return True

        return False


class AnthropicSSEStream(AsyncIterator[bytes]):
    """
    AsyncIterator[bytes] view of AnthropicStreamWrapper returned to callers of
    translate_completion_output_params_streaming. Keeps the wrapper reachable so
    the proxy's disconnect-time partial billing can read the inner chat stream's
    collected chunks, messages, and model; a bare async generator would hide them.
    """

    def __init__(
        self, anthropic_wrapper: AnthropicStreamWrapper, bridged_hidden_params: Mapping[str, object] | None = None
    ) -> None:
        self._anthropic_wrapper = anthropic_wrapper
        self._byte_stream: Final[AsyncIterator[bytes]] = anthropic_wrapper.async_anthropic_sse_wrapper()
        self._hidden_params: dict[str, object] = dict(bridged_hidden_params or {})  # mutable-ok: the proxy tags it

    @property
    def stream_failure(self) -> Exception | None:
        return self._anthropic_wrapper.stream_failure

    @property
    def chunks(self) -> "list[ModelResponseStream] | None":
        return self._anthropic_wrapper.chunks

    @property
    def finish_evidence(self) -> FinishEvidence:
        return self._anthropic_wrapper.finish_evidence

    @property
    def messages(self) -> "list[AllMessageValues] | None":
        return self._anthropic_wrapper.messages

    @property
    def model(self) -> str:
        return self._anthropic_wrapper.model

    async def __anext__(self) -> bytes:
        return await self._byte_stream.__anext__()

    async def aclose(self) -> None:
        try:
            await self._byte_stream.aclose()
        finally:
            await self._anthropic_wrapper.aclose()
