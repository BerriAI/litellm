"""
Compression Interception Handler

CustomLogger that compresses inbound Anthropic Messages requests and fulfills
litellm_content_retrieve tool calls server-side via the typed agentic loop plan.
"""

import itertools
import time
import uuid
from collections.abc import Callable, Mapping, Sequence
from typing import ClassVar, Final, Protocol, cast

from pydantic import TypeAdapter, ValidationError
from typing_extensions import ReadOnly, TypedDict

from litellm._logging import verbose_logger
from litellm.compression import compress
from litellm.compression.compress import COUNTED_SHARE_OF_CONTEXT_WINDOW, binds_thinking_to_history
from litellm.exceptions import BadRequestError
from litellm.integrations.custom_logger import CustomLogger
from litellm.litellm_core_utils.allowed_tools_tool_choice import allowed_tools_tool_choice_with_function
from litellm.litellm_core_utils.asyncify import asyncify
from litellm.litellm_core_utils.call_kwargs import optional_str
from litellm.litellm_core_utils.core_helpers import int_of
from litellm.litellm_core_utils.get_llm_provider_logic import resolve_model_and_provider_for_metadata
from litellm.litellm_core_utils.harness_context import reminder_markers_for_request
from litellm.litellm_core_utils.token_counter import max_input_tokens
from litellm.llms.anthropic.common_utils import AnthropicModelInfo
from litellm.llms.anthropic.messages.native.handler import serves_messages_natively
from litellm.llms.anthropic.messages.utils import object_mapping
from litellm.types.compression import CompressedResult
from litellm.types.integrations.compression_interception import (
    CompressionInterceptionConfig,
    CompressionSavingsMetadata,
)
from litellm.types.integrations.custom_logger import (
    AgenticLoopPlan,
    AgenticLoopRequestPatch,
)
from litellm.types.utils import CallTypes
from litellm.utils import (
    ModelInfoLookupMiss,
    catalog_with_runtime_registrations,
    lookup_model_info_for_registration,
)

LITELLM_CONTENT_RETRIEVE_TOOL_NAME: Final = "litellm_content_retrieve"
_CACHE_TTL_SECONDS: Final = 15 * 60
_CONTENT_BLOCKS: Final = TypeAdapter(list[Mapping[str, object]])


class _AgenticLoopParams(TypedDict, total=False):
    """The ``agentic_loop_params`` entry the agentic loop driver records on the logging object."""

    model: ReadOnly[str]


class _AgenticLoopLoggingObj(Protocol):
    """Logging object view exposing the untyped call details this handler reads."""

    @property
    def model_call_details(self) -> Mapping[str, _AgenticLoopParams]: ...


def _text_blocks_streamed_before_first_tool_use(response: object) -> tuple[Mapping[str, str], ...]:
    message: Final = object_mapping(response)
    if message is None:
        return ()
    try:
        blocks: Final = _CONTENT_BLOCKS.validate_python(message.get("content"))
    except ValidationError:
        return ()
    leading_blocks: Final = itertools.takewhile(lambda block: block.get("type") != "tool_use", blocks)
    texts: Final = (block.get("text") for block in leading_blocks if block.get("type") == "text")
    return tuple({"type": "text", "text": text} for text in texts if isinstance(text, str) and text)


_ASSUMED_CONTEXT_WINDOW: Final = 128_000


def _read_back_breaks_thinking(model: str, kwargs: Mapping[str, object], binds_thinking: bool) -> bool:
    # TODO(#57426): offer the retrieval tool on these requests too once a read-back hands the client thinking it can
    # replay. Today a streamed read-back merges two responses' thinking, and a model that binds thinking to the
    # history rejects thinking signed after a read-back the client never saw, so the next turn answers 400.
    if kwargs.get("stream") is not True and not binds_thinking:
        return False
    try:
        resolved_model, provider = resolve_model_and_provider_for_metadata(
            model, optional_str(kwargs.get("custom_llm_provider"))
        )
    except BadRequestError:
        return True
    return AnthropicModelInfo.will_think(resolved_model, provider, kwargs)


def _is_github_copilot(model: str, kwargs: Mapping[str, object]) -> bool:
    try:
        _resolved_model, provider = resolve_model_and_provider_for_metadata(
            model, optional_str(kwargs.get("custom_llm_provider")), optional_str(kwargs.get("api_base"))
        )
    except BadRequestError:
        return False
    return provider == "github_copilot"


def _context_window(model: str, model_info: Mapping[str, object]) -> int:
    deployment_limit: Final = model_info.get("max_input_tokens")
    limit: Final = deployment_limit if isinstance(deployment_limit, int) else max_input_tokens(model)
    return _ASSUMED_CONTEXT_WINDOW if limit is None else limit


def _window_is_known(model: str, model_info: Mapping[str, object]) -> bool:
    if isinstance(model_info.get("max_input_tokens"), int):
        return True
    mapped: Final = lookup_model_info_for_registration(model, None)
    if isinstance(mapped, ModelInfoLookupMiss):
        return False
    row: Final = catalog_with_runtime_registrations().get(mapped["key"])
    limit: Final = None if row is None else row.get("max_input_tokens")
    return isinstance(limit, int) and limit > 0


def _compression_savings_from_counts(
    original_tokens: object, compressed_tokens: object
) -> CompressionSavingsMetadata | None:
    if isinstance(original_tokens, bool) or not isinstance(original_tokens, int):
        return None
    if isinstance(compressed_tokens, bool) or not isinstance(compressed_tokens, int):
        return None
    if compressed_tokens < 0 or original_tokens < compressed_tokens:
        return None
    return CompressionSavingsMetadata(
        tokens_before=original_tokens,
        tokens_after=compressed_tokens,
        tokens_saved=original_tokens - compressed_tokens,
        source="compression_interception",
    )


def _counts_past(tokens: object, limit: int) -> bool:
    return isinstance(tokens, int) and not isinstance(tokens, bool) and tokens > limit


def _record_compression_savings(kwargs: dict[str, object], savings: CompressionSavingsMetadata) -> None:
    """
    Attach savings to the request's litellm metadata so they land in the
    SpendLog row's metadata JSON under ``compression_savings``.

    ``/v1/messages`` requests carry proxy metadata under ``litellm_metadata``
    (the ``metadata`` key is Anthropic's own API field). The existing dict is
    updated in place because the proxy and the logging object hold references
    to the same object; replacing it would orphan writes made through those
    references.
    """
    existing: Final = kwargs.get("litellm_metadata")
    if isinstance(existing, dict):
        existing["compression_savings"] = savings
        return
    kwargs["litellm_metadata"] = {"compression_savings": savings}


class CompressionInterceptionLogger(CustomLogger):
    """
    CustomLogger that implements transparent prompt compression + retrieval loops.

    Flow:
    1. Compress inbound /v1/messages requests in pre-call hook.
    2. Inject litellm_content_retrieve tool and persist compressed cache by call_id.
    3. Detect retrieval tool_use blocks in first model response.
    4. Build typed rerun plan with tool_result blocks from the compressed cache.
    """

    server_fulfilled_tool_names: ClassVar[frozenset[str]] = frozenset({LITELLM_CONTENT_RETRIEVE_TOOL_NAME})

    def __init__(
        self,
        enabled: bool = True,
        compression_trigger: int = 200_000,
        compression_target: int | None = None,
        embedding_model: str | None = None,
        embedding_model_params: dict[str, object] | None = None,
        route_answers_retrieval: Callable[[str, Mapping[str, object]], bool] = serves_messages_natively,
    ):
        super().__init__()
        self.enabled = enabled
        self.compression_trigger = compression_trigger
        self.compression_target = compression_target
        self.embedding_model = embedding_model
        self.embedding_model_params = embedding_model_params
        self._route_answers_retrieval = route_answers_retrieval
        self._compression_cache_by_call_id: dict[str, tuple[dict[str, str], float]] = {}

    @classmethod
    def from_config_yaml(cls, config: CompressionInterceptionConfig) -> "CompressionInterceptionLogger":
        return cls(
            enabled=bool(config.get("enabled", True)),
            compression_trigger=int(config.get("compression_trigger", 200_000)),
            compression_target=config.get("compression_target"),
            embedding_model=config.get("embedding_model"),
            embedding_model_params=config.get("embedding_model_params"),
        )

    @staticmethod
    def initialize_from_proxy_config(
        litellm_settings: Mapping[str, CompressionInterceptionConfig],
        callback_specific_params: Mapping[str, object],
    ) -> "CompressionInterceptionLogger":
        compression_params: CompressionInterceptionConfig = {}
        if "compression_interception_params" in litellm_settings:
            compression_params = litellm_settings["compression_interception_params"]
        elif "compression_interception" in callback_specific_params and isinstance(
            callback_specific_params["compression_interception"], dict
        ):
            compression_params = cast(
                CompressionInterceptionConfig,
                callback_specific_params["compression_interception"],
            )
        return CompressionInterceptionLogger.from_config_yaml(compression_params)

    async def async_pre_call_deployment_hook(
        self, kwargs: dict[str, object], call_type: CallTypes | None
    ) -> dict[str, object] | None:
        if not self.enabled:
            return None
        if call_type is not None and call_type != CallTypes.anthropic_messages:
            return None
        if int_of(kwargs.get("_agentic_loop_depth", 0) or 0) > 0:
            return None

        messages: Final = kwargs.get("messages")
        model: Final = kwargs.get("model")
        custom_llm_provider: Final = kwargs.get("custom_llm_provider")
        model_info: Final = object_mapping(kwargs.get("model_info")) or {}
        base_model: Final = kwargs.get("base_model") or model_info.get("base_model")
        thinking_block_binding: Final = model_info.get("supports_thinking_block_binding")
        if not isinstance(messages, list) or not isinstance(model, str):
            return None

        if self._has_retrieval_tool(kwargs.get("tools")):
            return None

        self._prune_expired_cache()

        catalog_model: Final = base_model if isinstance(base_model, str) and base_model else model
        binds_thinking: Final = (
            thinking_block_binding
            if isinstance(thinking_block_binding, bool)
            else any(
                binds_thinking_to_history(name, optional_str(custom_llm_provider)) for name in (model, catalog_model)
            )
        )
        # TODO(#61439): compress GitHub Copilot like every other route once a Copilot login that can call Claude on
        # /v1/messages gives live proof there. Until then its requests are compressed as before that change, apart
        # from the character cut on a request that would overflow a known window and the tool call input every
        # pass that drops tool exchanges now counts.
        context_window: Final = _context_window(catalog_model, model_info)
        window_is_known: Final = _window_is_known(catalog_model, model_info)
        reads_back: Final = not _is_github_copilot(model, kwargs)
        left_whole_until_overflow: Final = reads_back and (
            not self._route_answers_retrieval(model, kwargs)
            or _read_back_breaks_thinking(catalog_model, kwargs, binds_thinking)
        )

        async def compress_request(
            drops_left_out_tool_exchanges: bool, trigger: int, cuts_by_characters: bool
        ) -> CompressedResult:
            return await asyncify(compress)(
                messages=messages,
                model=model,
                call_type=CallTypes.anthropic_messages,
                compression_trigger=trigger,
                compression_target=(
                    self.compression_trigger * 7 // 10 if self.compression_target is None else self.compression_target
                ),
                embedding_model=self.embedding_model,
                embedding_model_params=self.embedding_model_params,
                custom_llm_provider=custom_llm_provider if isinstance(custom_llm_provider, str) else None,
                base_model=base_model if isinstance(base_model, str) else None,
                thinking_block_binding=thinking_block_binding if isinstance(thinking_block_binding, bool) else None,
                stub_attachments_past_tokens=int(context_window * COUNTED_SHARE_OF_CONTEXT_WINDOW),
                drops_left_out_tool_exchanges=drops_left_out_tool_exchanges,
                harness_markers=reminder_markers_for_request(kwargs),
                cuts_by_characters=cuts_by_characters,
            )

        # The local count never reads above the provider's, so a request it puts past the window is one the provider
        # rejects. That request is compressed as before #61439, dropping left-out tool exchanges: one on a route
        # left whole below that size, and one whose kept tool calls alone still overflow the window. A route left
        # whole cannot answer a read-back, so its request is never offered the retrieval tool. A GitHub Copilot
        # request cannot read a cut back either, so it gets the second pass, the only one that cuts its messages by
        # characters, only past a known window. A pass that cannot read its cut back cuts by characters only past a
        # window from the model's own cost map row or the deployment, never the copy a Router writes for it, since a
        # request past an assumed or family-default window may still fit the real one.
        first_pass: Final = await compress_request(
            drops_left_out_tool_exchanges=not reads_back or left_whole_until_overflow,
            trigger=max(self.compression_trigger, context_window)
            if left_whole_until_overflow
            else self.compression_trigger,
            cuts_by_characters=reads_back and (window_is_known or not left_whole_until_overflow),
        )
        still_overflows: Final = (
            not left_whole_until_overflow
            and (reads_back or window_is_known)
            and _counts_past(first_pass.get("compressed_tokens"), context_window)
        )
        compressed: Final = (
            await compress_request(
                drops_left_out_tool_exchanges=True,
                trigger=self.compression_trigger,
                cuts_by_characters=window_is_known,
            )
            if still_overflows
            else first_pass
        )

        cache: Final = compressed.get("cache", {})
        skip_reason: Final = compressed.get("compression_skipped_reason")
        compressed_tools: Final = compressed.get("tools", [])

        # Only mutate kwargs when compression actually produced a result, which
        # can be stubbed images alone with nothing to read back and so no cache.
        # If compression was a no-op (below trigger, invalid tool sequence, etc.),
        # leave ``messages`` and ``tools`` untouched — injecting an empty
        # ``tools: []`` onto a request that originally had no tools breaks
        # Anthropic Messages requests.
        rewrites_request: Final = (
            skip_reason is None
            if reads_back or still_overflows
            else bool(cache or compressed.get("replayed_thinking_dropped"))
        )
        if rewrites_request:
            kwargs["messages"] = compressed["messages"]
            if compressed_tools and not left_whole_until_overflow:
                kwargs["tools"] = self._merge_tools(
                    existing_tools=cast(list[dict[str, object]] | None, kwargs.get("tools")),
                    compressed_tools=compressed_tools,
                )
                if "tool_choice" in kwargs:
                    kwargs["tool_choice"] = allowed_tools_tool_choice_with_function(
                        kwargs["tool_choice"], LITELLM_CONTENT_RETRIEVE_TOOL_NAME
                    )
            call_id = cast(str | None, kwargs.get("litellm_call_id"))
            if not call_id:
                call_id = str(uuid.uuid4())
                kwargs["litellm_call_id"] = call_id
            self._compression_cache_by_call_id[call_id] = ({} if left_whole_until_overflow else cache, time.time())
            savings: Final = _compression_savings_from_counts(
                original_tokens=compressed.get("original_tokens"),
                compressed_tokens=compressed.get("compressed_tokens"),
            )
            if savings is not None:
                _record_compression_savings(kwargs=kwargs, savings=savings)
            if compressed.get("replayed_thinking_dropped"):
                verbose_logger.info(
                    "CompressionInterception: dropped the replayed thinking past the compression trigger "
                    "[call_id=%s model=%s]",
                    call_id,
                    model,
                )
            verbose_logger.debug(
                "CompressionInterception: compressed request [call_id=%s original=%d compressed=%d cached_keys=%d]",
                call_id,
                compressed.get("original_tokens"),
                compressed.get("compressed_tokens"),
                len(cache),
            )
        elif skip_reason is not None:
            verbose_logger.debug(
                "CompressionInterception: compression skipped [reason=%s original=%d compressed=%d]",
                skip_reason,
                compressed.get("original_tokens"),
                compressed.get("compressed_tokens"),
            )

        return kwargs

    async def async_should_run_agentic_loop(
        self,
        response: object,
        model: str,
        messages: Sequence[Mapping[str, object]],
        tools: Sequence[Mapping[str, object]] | None,
        stream: bool,
        custom_llm_provider: str,
        kwargs: Mapping[str, object],
    ) -> tuple[bool, dict[str, object]]:
        if not self.enabled:
            return False, {}
        if not self._has_retrieval_tool(tools):
            return False, {}

        tool_calls, thinking_blocks = self._extract_retrieval_tool_calls(response=response)
        if not tool_calls:
            return False, {}

        return True, {
            "tool_calls": tool_calls,
            "thinking_blocks": thinking_blocks,
            "tool_type": "compression_retrieval",
        }

    async def async_build_agentic_loop_plan(
        self,
        tools: Mapping[str, object],
        model: str,
        messages: list[dict[str, object]],
        response: object,
        anthropic_messages_provider_config: object,
        anthropic_messages_optional_request_params: Mapping[str, object],
        logging_obj: _AgenticLoopLoggingObj | None,
        stream: bool,
        kwargs: Mapping[str, object],
    ) -> AgenticLoopPlan:
        self._prune_expired_cache()
        tool_calls: Final = cast(list[dict[str, object]], tools.get("tool_calls", []))
        thinking_blocks: Final = cast(list[dict[str, object]], tools.get("thinking_blocks", []))

        call_id: Final = self._resolve_call_id(logging_obj=logging_obj, kwargs=kwargs)
        cache: Final = self._get_cache(call_id=call_id)
        retrieval_results: Final = [self._resolve_retrieval_content(tc, cache) for tc in tool_calls]
        streamed_text_blocks: Final = _text_blocks_streamed_before_first_tool_use(response) if stream else ()

        assistant_message: Final = dict[str, object](
            {
                "role": "assistant",
                "content": thinking_blocks
                + list(streamed_text_blocks)
                + [
                    {
                        "type": "tool_use",
                        "id": tc.get("id"),
                        "name": tc.get("name", LITELLM_CONTENT_RETRIEVE_TOOL_NAME),
                        "input": tc.get("input", {}),
                    }
                    for tc in tool_calls
                ],
            }
        )
        user_message: Final = dict[str, object](
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": tool_calls[i].get("id"),
                        "content": retrieval_results[i],
                    }
                    for i in range(len(tool_calls))
                ],
            }
        )
        follow_up_messages: Final = messages + [assistant_message, user_message]

        max_tokens: Final = cast(
            int | None,
            anthropic_messages_optional_request_params.get("max_tokens") or kwargs.get("max_tokens"),
        )
        optional_params_without_max_tokens: Final = {
            k: v for k, v in anthropic_messages_optional_request_params.items() if k != "max_tokens"
        }

        full_model_name = model
        if logging_obj is not None:
            agentic_params: Final = logging_obj.model_call_details.get("agentic_loop_params", {})
            full_model_name = agentic_params.get("model", model)

        request_patch: Final = AgenticLoopRequestPatch(
            model=full_model_name,
            messages=follow_up_messages,
            max_tokens=max_tokens,
            optional_params=optional_params_without_max_tokens,
            kwargs=self._prepare_followup_kwargs(kwargs=kwargs),
        )

        return AgenticLoopPlan(
            run_agentic_loop=True,
            request_patch=request_patch,
            metadata={"tool_type": "compression_retrieval", "call_id": call_id or ""},
        )

    def _prune_expired_cache(self) -> None:
        now: Final = time.time()
        self._compression_cache_by_call_id = {
            call_id: (cache, created_at)
            for call_id, (
                cache,
                created_at,
            ) in self._compression_cache_by_call_id.items()
            if now - created_at <= _CACHE_TTL_SECONDS
        }

    def _get_cache(self, call_id: str | None) -> dict[str, str]:
        if not call_id:
            return {}
        cache_entry: Final = self._compression_cache_by_call_id.get(call_id)
        if cache_entry is None:
            return {}
        return cache_entry[0]

    def _resolve_call_id(self, logging_obj: _AgenticLoopLoggingObj | None, kwargs: Mapping[str, object]) -> str | None:
        if logging_obj is not None:
            logging_call_id: Final = getattr(logging_obj, "litellm_call_id", None)
            if isinstance(logging_call_id, str) and logging_call_id:
                return logging_call_id
        kwargs_call_id: Final = kwargs.get("litellm_call_id")
        return kwargs_call_id if isinstance(kwargs_call_id, str) else None

    def _resolve_retrieval_content(self, tool_call: Mapping[str, object], cache: Mapping[str, str]) -> str:
        raw_input: Final = tool_call.get("input", {})
        key = ""
        if isinstance(raw_input, dict):
            key = str(raw_input.get("key", "") or "")
        if not key:
            return "No retrieval key provided."
        if key in cache:
            return cache[key]
        return f"[compressed content key '{key}' not found]"

    def _extract_retrieval_tool_calls(
        self, response: object
    ) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
        if isinstance(response, dict):
            content = response.get("content", [])
        else:
            content = getattr(response, "content", []) or []

        if not isinstance(content, list):
            return [], []

        tool_calls: Final[list[dict[str, object]]] = []
        thinking_blocks: Final[list[dict[str, object]]] = []

        for block in content:
            if isinstance(block, dict):
                block_type = block.get("type")
                block_name = block.get("name")
                if block_type in ("thinking", "redacted_thinking"):
                    thinking_blocks.append(block)
                if block_type == "tool_use" and block_name == LITELLM_CONTENT_RETRIEVE_TOOL_NAME:
                    tool_calls.append(
                        {
                            "id": block.get("id"),
                            "type": "tool_use",
                            "name": block_name,
                            "input": block.get("input", {}),
                        }
                    )
            else:
                block_type = getattr(block, "type", None)
                block_name = getattr(block, "name", None)
                if block_type == "thinking":
                    thinking_blocks.append(
                        {
                            "type": "thinking",
                            "thinking": getattr(block, "thinking", ""),
                            "signature": getattr(block, "signature", ""),
                        }
                    )
                elif block_type == "redacted_thinking":
                    thinking_blocks.append(
                        {
                            "type": "redacted_thinking",
                            "data": getattr(block, "data", ""),
                        }
                    )
                if block_type == "tool_use" and block_name == LITELLM_CONTENT_RETRIEVE_TOOL_NAME:
                    tool_calls.append(
                        {
                            "id": getattr(block, "id", None),
                            "type": "tool_use",
                            "name": block_name,
                            "input": getattr(block, "input", {}) or {},
                        }
                    )

        return tool_calls, thinking_blocks

    def _prepare_followup_kwargs(self, kwargs: Mapping[str, object]) -> dict[str, object]:
        internal_keys: Final = {"litellm_logging_obj"}
        return {
            k: v for k, v in kwargs.items() if not k.startswith("_compression_interception") and k not in internal_keys
        }

    def _has_retrieval_tool(self, tools: object) -> bool:
        if not isinstance(tools, list):
            return False
        for tool in tools:
            if not isinstance(tool, dict):
                continue
            function = tool.get("function")
            if tool.get("type") == "function" and isinstance(function, dict):
                if function.get("name") == LITELLM_CONTENT_RETRIEVE_TOOL_NAME:
                    return True
            if tool.get("type") == "custom" and tool.get("name") == LITELLM_CONTENT_RETRIEVE_TOOL_NAME:
                return True
        return False

    def _merge_tools(
        self,
        existing_tools: Sequence[Mapping[str, object]] | None,
        compressed_tools: Sequence[Mapping[str, object]],
    ) -> list[Mapping[str, object]]:
        merged: Final = list(existing_tools or [])
        if self._has_retrieval_tool(merged):
            return merged
        merged.extend(compressed_tools)
        return merged
