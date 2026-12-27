from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, ClassVar, Final, Optional, Protocol

from litellm.litellm_core_utils.core_helpers import has_attributes

if TYPE_CHECKING:
    from fastapi import HTTPException

    from litellm.integrations.custom_guardrail import (
        CustomGuardrail,
        ModifyResponseException,
    )
    from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
    from litellm.types.llms.openai import AllMessageValues
    from litellm.types.proxy.auth.user_api_key_auth import UserAPIKeyAuth


class _ModelDumpable(Protocol):
    def model_dump(self) -> object: ...


@dataclass(slots=True)
class StreamTransformSink:
    """Out-parameter used by ``process_output_streaming_response`` to hand the
    guardrailed streaming state back to the caller.

    The streaming text-transform path must not mutate ``responses_so_far`` (it is
    the raw accumulator the guardrail re-reads every round), so the guardrailed
    accumulated text per choice (``mutated_text_per_choice``, keyed by
    ``StreamingChoices.index``) and the per-choice trailing holdback the guardrail
    requested (``holdback_per_choice``, from ``stream_holdback_chars``) are
    reported here instead of in place. The OpenAI chat handler populates both, and
    the A2A handler reports the rewritten text of each streamed reply keyed by its
    position, since an A2A event is sent as soon as it is scanned. The hook passes
    a fresh sink per round and reads it afterwards. A
    mutable dataclass is deliberate: it is a write-once output parameter for a
    single call, not shared state.
    """

    mutated_text_per_choice: dict[int, str] = field(default_factory=dict)
    holdback_per_choice: dict[int, int] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class StreamingScanKey:
    """What a streaming guardrail round would hand to ``apply_guardrail``. Two keys
    compare equal when the round would scan the same content again; ``stream_ended``
    stays out of the comparison and only says whether the handler is on its
    end-of-stream path, where an empty payload is still scanned today.
    ``tool_calls_in_flight`` also stays out of the comparison: it flags that tool
    calls have streamed which this round cannot scan yet, so a buffered window
    holding them must stay withheld until the end-of-stream scan covers them."""

    texts: tuple[str, ...]
    tool_calls: tuple[str, ...] = ()
    stream_ended: bool = field(default=False, compare=False)
    tool_calls_in_flight: bool = field(default=False, compare=False)

    @property
    def has_nothing_to_scan(self) -> bool:
        return not self.stream_ended and not any(self.texts) and not self.tool_calls


class BaseTranslation(ABC):
    delivers_ended_stream_rewrites: ClassVar[bool] = False
    """Whether ``process_output_streaming_response`` accepts
    ``deliver_ended_stream_rewrites=True`` and, on an ended (fully buffered)
    stream, writes guardrail text and tool-call rewrites back across
    ``responses_so_far`` so a buffered pipeline can release rewritten chunks,
    raising ``UndeliverableStreamRewrite`` for a shape it cannot place. Rewrites
    on every other translation are undeliverable: the pipeline executor
    discards them and releases the original chunks."""

    assembles_streamed_response: ClassVar[bool] = False
    """Whether ``process_output_streaming_response`` stores the assembled response of an
    ended stream under ``request_data["response"]`` before scanning it, the way the chat,
    Responses, and Messages translations do. A streaming pipeline runs a guardrail that only
    has the legacy post-call hook against that response, so on a translation without it such
    a guardrail keeps running on its own."""

    def post_call_hook_response(self, response: object) -> object:
        """The ``response`` this endpoint's non-streaming post-call hooks receive, derived from
        the object the translation stores under ``request_data["response"]`` while scanning an
        ended stream. Chat and Responses scan that shape already; a translation that scans a
        different one (Messages scans an OpenAI-shaped ModelResponse) overrides this."""
        return response

    @staticmethod
    def transform_user_api_key_dict_to_metadata(
        user_api_key_dict: object,
    ) -> dict[str, object]:
        """
        Transform user_api_key_dict to a metadata dict with prefixed keys.

        Converts keys like 'user_id' to 'user_api_key_user_id' to clearly indicate
        the source of the metadata.

        Args:
            user_api_key_dict: UserAPIKeyAuth object or dict with user information

        Returns:
            Dict with keys prefixed with 'user_api_key_'
        """
        if user_api_key_dict is None:
            return {}

        # Convert to dict if it's a Pydantic object
        user_dict: Final = (
            user_api_key_dict.model_dump()
            if has_attributes(user_api_key_dict, _ModelDumpable, "model_dump")
            else user_api_key_dict
        )

        if not isinstance(user_dict, dict):
            return {}

        # Transform keys to be prefixed with 'user_api_key_'
        transformed: Final[dict[str, object]] = {}
        for key, value in user_dict.items():
            # Skip None values and internal fields
            if value is None or key.startswith("_") or key in ("parent_otel_span", "user_api_key_parent_otel_span"):
                continue

            # If key already has the prefix, use as-is, otherwise add prefix
            if key.startswith("user_api_key_"):
                transformed[key] = value
            else:
                transformed[f"user_api_key_{key}"] = value

        return transformed

    @staticmethod
    def merge_user_api_key_metadata_into_request(
        request_data: dict[str, object],  # mutable-ok: proxy hooks share and mutate the request payload dict in place
        user_api_key_dict: Optional["UserAPIKeyAuth"],
    ) -> None:
        """
        Add the prefixed ``user_api_key_*`` metadata to the request's resolved
        metadata bucket without overwriting existing keys.

        Writes must go through ``get_or_create_metadata_bucket``: creating a
        ``litellm_metadata`` key on a route whose bucket is ``metadata`` (chat
        completions) flips the bucket for every later metadata write, and spend
        logging never sees those writes (e.g. guardrail_information).
        """
        from litellm.litellm_core_utils.core_helpers import (
            get_or_create_metadata_bucket,
        )

        user_metadata: Final = BaseTranslation.transform_user_api_key_dict_to_metadata(user_api_key_dict)
        if not user_metadata:
            return
        _, metadata_bucket = get_or_create_metadata_bucket(request_data)
        for key, value in user_metadata.items():
            metadata_bucket.setdefault(key, value)

    async def record_unscanned_reasoning(
        self,
        data: dict[str, object],  # mutable-ok: guardrails record what they did on the request
        guardrail_to_apply: "CustomGuardrail",
    ) -> None:
        return None

    @abstractmethod
    async def process_input_messages(
        self,
        data: dict[str, object],
        guardrail_to_apply: "CustomGuardrail",
        litellm_logging_obj: Optional["LiteLLMLoggingObj"] = None,
    ) -> Any:
        """
        Process input messages with guardrails.

        Note: user_api_key_dict metadata should be available in the data dict.
        """

    @abstractmethod
    async def process_output_response(
        self,
        response: Any,
        guardrail_to_apply: "CustomGuardrail",
        litellm_logging_obj: Optional["LiteLLMLoggingObj"] = None,
        user_api_key_dict: Optional["UserAPIKeyAuth"] = None,
        request_data: dict[str, object] | None = None,
    ) -> Any:
        """
        Process output response with guardrails.

        Args:
            response: The response object from the LLM
            guardrail_to_apply: The guardrail instance to apply
            litellm_logging_obj: Optional logging object
            user_api_key_dict: User API key metadata (passed separately since response doesn't contain it)
        """

    async def process_output_streaming_response(
        self,
        responses_so_far: list[Any],
        guardrail_to_apply: "CustomGuardrail",
        litellm_logging_obj: Optional["LiteLLMLoggingObj"] = None,
        user_api_key_dict: Optional["UserAPIKeyAuth"] = None,
        request_data: dict[str, object] | None = None,
        stream_transform_sink: StreamTransformSink | None = None,
        deliver_ended_stream_rewrites: bool = False,
    ) -> object:
        """
        Process output streaming response with guardrails.

        Optional to override in subclasses. ``stream_transform_sink`` is the
        out-parameter used by handlers that support streaming text
        transformations (see ``StreamTransformSink``); base handlers ignore it.
        ``deliver_ended_stream_rewrites`` is passed True only when the caller
        holds the whole buffered stream and the subclass declares
        ``delivers_ended_stream_rewrites``: the handler then writes
        guardrail text and tool-call rewrites back across ``responses_so_far``
        instead of discarding them.
        """
        return responses_so_far

    def get_streaming_scan_key(self, responses_so_far: Sequence[object]) -> StreamingScanKey | None:
        return None

    def needs_ended_stream_scan(self, guardrail: "CustomGuardrail", responses_so_far: Sequence[object]) -> bool:
        """Whether the end-of-stream round scans ``guardrail`` even when a sampled round already covered every
        text, because this translation hands that guardrail marks only the ended round carries."""
        return False

    def starts_client_tool_call(self, item: object) -> bool:
        """Whether this one stream item starts or carries a tool call the client runs. Read from the item alone,
        so holding tool calls for a guardrail's end-of-stream verdict never re-walks the stream.

        The base answer is True for a translation that scans its stream: one that cannot tell a tool call apart
        holds its whole stream for the verdict, so a guardrail that asks for the hold never has one released
        early. A translation that never scans a stream gives no verdict to hold for, so its stream stays live.
        A translation whose stream carries no tool calls answers False."""
        from litellm.integrations.custom_logger import subclass_overrides_hook

        return subclass_overrides_hook(type(self), "process_output_streaming_response", BaseTranslation)

    def split_whole_stream_frames(self, carried: object | None, item: object) -> tuple[object | None, object | None]:
        """Cut a stream item at the last frame boundary of the wire format. Returns the whole frames in ``carried``
        plus ``item`` (None while no frame has completed) and the unterminated rest to carry into the next item
        (None when ``item`` ends on a boundary). A stream whose items are whole events keeps ``item`` as it is."""
        return item, carried

    def released_stream_as_ended(self, responses_so_far: Sequence[object]) -> tuple[object, ...]:
        """The chunks a client left the stream with, closed the way this endpoint ends a stream, so the
        end-of-stream scan also inspects tool calls the stream never finished"""
        return tuple(responses_so_far)

    def build_block_sse_chunks(
        self,
        exc: "ModifyResponseException",
        stream_started: bool = False,
        responses_so_far: Sequence[object] | None = None,
    ) -> Sequence[bytes] | None:
        """
        Build the streaming chunks that deliver a guardrail block message and
        cleanly terminate the stream in this provider's wire format.

        ``stream_started`` is True when real chunks were already sent to the
        client: the result must *continue* the in-progress message (e.g. close
        the open content block and append the block message) rather than start
        a new one, which clients reject. ``responses_so_far`` provides the prior
        chunks needed to do so. When False, nothing has been sent and a
        standalone block message is emitted.

        Returns None when the format has no safe terminator; the caller then
        re-raises ``exc`` so the proxy can surface a clean error instead.
        Override in provider subclasses that support synthesizing a block
        stream.
        """
        return None

    def build_stream_error_items(
        self,
        exc: "HTTPException",
        responses_so_far: Sequence[object] | None = None,
    ) -> Sequence[object] | None:
        """
        Build the stream items that surface a guardrail HTTPException (a block
        with the default exception-on-block config, or a failed scan) after the
        response has already started streaming, in this endpoint's wire format.

        Called only once chunks have been sent: the HTTP status is gone, so the
        failure must travel as an in-stream error frame. ``responses_so_far``
        holds the chunks the client has already received, for formats whose
        error frame continues the stream (e.g. sequence numbers).

        Returns None when the format has no in-stream error frame; the caller
        then re-raises ``exc``. Override in endpoint subclasses.
        """
        return None

    def get_structured_messages(
        self, data: dict[str, object], *, keep_tool_errors: bool = False
    ) -> list["AllMessageValues"] | None:
        """
        Convert request data to OpenAI-spec structured messages.

        Override in subclasses for format-specific conversion. ``keep_tool_errors`` copies a provider's
        tool-failure marker onto tool messages as ``is_error``; only for copies that are never sent to a model.

        Returns None if no convertible content is found.
        """
        return None

    def extract_request_tool_names(self, data: dict[str, object]) -> list[str]:
        """
        Extract tool names from the request body for allowlist/policy checks.
        Override in tool-capable handlers; default returns [].
        """
        return []
