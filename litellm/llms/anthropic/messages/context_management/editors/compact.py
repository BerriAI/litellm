"""``compact_20260112`` polyfill (server-side context compaction).

Mirrors Anthropic's native ``compact_20260112`` for non-Anthropic providers:

- Scans the message history for an existing ``compaction`` block; everything
  before it is dropped (slice).
- If still over the configured trigger, calls a separately-configured
  summarization model and synthesizes a fresh ``compaction`` block.
- The summary is injected as a system-message prefix on the downstream call
  (the user/assistant log carries no ``compaction`` block downstream).
- The synthesized ``compaction`` block is returned via ``PolyfillResult`` so
  the response adapter can prepend it to the response ``content`` array.
"""

from collections.abc import Awaitable, Mapping, Sequence
from typing import TYPE_CHECKING, Final, Optional, Protocol, TypeVar, Union, cast

from typing_extensions import NotRequired, ReadOnly, TypedDict, Unpack

import litellm
from litellm._logging import verbose_logger
from litellm.litellm_core_utils.asyncify import asyncify
from litellm.llms.anthropic.messages.caller_model_checks import (
    caller_can_call_model,
    caller_within_model_budget,
    caller_within_model_rate_limit,
)
from litellm.llms.anthropic.messages.utils import (
    ProxySubCallLoggingKwargs,
    proxy_general_settings,
    proxy_sub_call_metadata,
)
from litellm.types.llms.anthropic import (
    AppliedEdit,
    CompactionBlock,
    UsageIteration,
)
from litellm.types.utils import CONTEXT_MANAGEMENT_SUMMARY_CALL_ORIGIN

if TYPE_CHECKING:
    from litellm.litellm_core_utils.streaming_handler import CustomStreamWrapper
    from litellm.router import Router
    from litellm.types.llms.anthropic import (
        AllAnthropicPassThroughMessageValues,
        AllAnthropicToolsValues,
    )
    from litellm.types.llms.openai import ChatCompletionToolParam
    from litellm.types.proxy.auth.user_api_key_auth import UserAPIKeyAuth
    from litellm.types.utils import ModelResponse

from ..constants import (
    COMPACT_DEFAULT_INSTRUCTIONS,
    COMPACT_DEFAULT_TRIGGER_TOKENS,
    COMPACT_EDIT_TYPE,
    COMPACT_MIN_TRIGGER_TOKENS,
    COMPACT_NO_TOOL_CALLS_SUFFIX,
    COMPACT_SUMMARY_MAX_TOKENS,
    COMPACT_SUMMARY_MAX_TOKENS_SETTING_KEY,
    COMPACT_SUMMARY_MODEL_SETTING_KEY,
    COMPACT_SUMMARY_SYSTEM_PREFIX,
    COMPACT_SUMMARY_TIMEOUT_SECONDS,
    text_in_summary_tags,
)
from ..errors import AnthropicContextManagementError
from ..result import PolyfillResult

_MsgT = TypeVar("_MsgT", bound=Mapping[str, object])


def _as_object(value: object) -> object:
    return value


def _is_tool_result_block(block: object) -> bool:
    return isinstance(block, dict) and block.get("type") in ("tool_result",)


class _SummaryCallKwargs(ProxySubCallLoggingKwargs):
    model: ReadOnly[str]
    max_tokens: ReadOnly[int]
    timeout: ReadOnly[float]
    litellm_metadata: ReadOnly[Mapping[str, object]]
    user: ReadOnly[NotRequired[str]]
    allowed_model_region: ReadOnly[NotRequired[str]]


class _SummaryOptionalKwargs(TypedDict, total=False):
    user: ReadOnly[str]
    allowed_model_region: ReadOnly[str]


class _SummaryAcompletion(Protocol):
    def __call__(
        self,
        *,
        messages: Sequence[Mapping[str, object]],
        **kwargs: Unpack[_SummaryCallKwargs],  # kwargs-ok: forwarded verbatim to acompletion, which owns them
    ) -> "Awaitable[ModelResponse | CustomStreamWrapper]": ...


def _read_summary_model_setting() -> str | None:
    """Look up the configured summarization model from proxy general_settings."""
    value: Final = proxy_general_settings().get(COMPACT_SUMMARY_MODEL_SETTING_KEY)
    return value if isinstance(value, str) and value else None


def _read_summary_max_tokens_setting() -> int:
    """Look up the configured summary ``max_tokens`` from proxy general_settings.

    Falls back to :data:`COMPACT_SUMMARY_MAX_TOKENS` when the setting is
    missing or invalid (non-positive int, wrong type). Operators tune this
    when the default doesn't fit their chosen summary model's output budget.
    """
    value: Final = proxy_general_settings().get(COMPACT_SUMMARY_MAX_TOKENS_SETTING_KEY)
    if isinstance(value, int) and value > 0:
        return value
    return COMPACT_SUMMARY_MAX_TOKENS


def _find_latest_compaction_index(
    messages: Sequence[Mapping[str, object]],
) -> tuple[int | None, int | None]:
    """Return (message_index, block_index) of the most recent compaction block.

    ``None, None`` if no compaction block is present. Iterates from the end so
    only the latest one is considered.
    """
    for msg_idx in range(len(messages) - 1, -1, -1):
        content = messages[msg_idx].get("content")
        if not isinstance(content, list):
            continue
        for blk_idx in range(len(content) - 1, -1, -1):
            block = content[blk_idx]
            if isinstance(block, dict) and block.get("type") == "compaction":
                return msg_idx, blk_idx
    return None, None


def slice_around_compaction_block(
    messages: Sequence[_MsgT],
) -> tuple[Sequence[_MsgT | dict[str, object]], dict[str, object] | None]:
    """Apply Anthropic's "drop everything before the compaction block" rule.

    Returns ``(sliced_messages_with_compaction_block, compaction_block_dict)``
    if a block was found, else ``(original_messages, None)``. The sliced result
    keeps the compaction block in the assistant turn that originally carried
    it (in practice it's the only block in that turn) so callers can still
    extract the summary text from it.
    """
    msg_idx, blk_idx = _find_latest_compaction_index(messages)
    if msg_idx is None or blk_idx is None:
        return messages, None

    original_msg: Final = messages[msg_idx]
    original_content: Final = original_msg["content"]
    if not isinstance(original_content, list):
        return messages, None
    original_blocks: Final = cast("Sequence[dict[str, object]]", original_content)
    compaction_block: Final = original_blocks[blk_idx]

    # Per Anthropic's contract everything before the compaction block is
    # dropped, including earlier blocks within the same assistant message.
    sliced_content: Final = list(original_blocks[blk_idx:])

    sliced_messages: Final = [{**original_msg, "content": sliced_content}, *messages[msg_idx + 1 :]]
    return sliced_messages, compaction_block


def _strip_compaction_blocks(
    messages: Sequence[dict[str, object]],
) -> list[dict[str, object]]:
    """Drop any ``compaction`` content blocks from messages.

    Used to build the downstream-bound message list — the adapter has no
    concept of a compaction block, so it must not see one.
    """
    cleaned: Final[list[dict[str, object]]] = []
    for msg in messages:
        content = msg.get("content")
        if not isinstance(content, list):
            cleaned.append(msg)
            continue
        filtered = [block for block in content if not (isinstance(block, dict) and block.get("type") == "compaction")]
        if not filtered:
            # The compaction block was the only content; drop the whole turn.
            continue
        cleaned.append({**msg, "content": filtered})
    return cleaned


def history_after_client_compaction(
    messages: Sequence[dict[str, object]],
    system: str | Sequence[Mapping[str, object]] | None,
) -> tuple[list[dict[str, object]], str | Sequence[Mapping[str, object]] | None]:
    """Return the history the API keeps after the latest compaction block, without it, and the system with its summary."""
    sliced, block = slice_around_compaction_block(messages)
    if block is None:
        return list(messages), system
    tail: Final = _strip_compaction_blocks(sliced)
    summary: Final = block.get("content")
    if not isinstance(summary, str) or not summary:
        return tail, system
    return tail, _augment_system_with_summary(_system_to_text(system) or None, summary)


def _augment_system_with_summary(
    system: str | list[dict[str, object]] | None,
    summary_text: str,
) -> str | list[dict[str, object]]:
    """Prepend a "Previous conversation summary: ..." block to ``system``."""
    prefix: Final = f"{COMPACT_SUMMARY_SYSTEM_PREFIX}{summary_text}\n\n"
    if system is None:
        return prefix.rstrip()
    if isinstance(system, str):
        return f"{prefix}{system}"
    # List of content blocks: prepend the prefix to the first text block,
    # otherwise insert a new text block at the head.
    for idx, block in enumerate(system):
        if isinstance(block, dict) and block.get("type") == "text":
            existing = block.get("text", "") or ""
            new_block = {**block, "text": f"{prefix}{existing}"}
            return [*system[:idx], new_block, *system[idx + 1 :]]
    return [{"type": "text", "text": prefix.rstrip()}, *system]


def _resolve_trigger_tokens(edit_spec: Mapping[str, object]) -> tuple[int, list[str]]:
    """Validate and resolve ``trigger.value``.

    Raises ``AnthropicContextManagementError`` if the explicitly-supplied value
    is below the 50k minimum. Unknown ``trigger.type`` values fall back to
    ``input_tokens`` with a warning.
    """
    warnings: Final[list[str]] = []
    trigger: Final = edit_spec.get("trigger") or {}
    if not isinstance(trigger, dict):
        warnings.append("trigger_not_a_dict_using_default")
        return COMPACT_DEFAULT_TRIGGER_TOKENS, warnings

    trigger_type: Final = trigger.get("type", "input_tokens")
    if trigger_type != "input_tokens":
        warnings.append(f"unsupported_trigger_type_{trigger_type}_using_input_tokens")

    value: Final = trigger.get("value")
    if value is None:
        return COMPACT_DEFAULT_TRIGGER_TOKENS, warnings
    if not isinstance(value, int):
        warnings.append("trigger_value_not_int_using_default")
        return COMPACT_DEFAULT_TRIGGER_TOKENS, warnings
    if value < COMPACT_MIN_TRIGGER_TOKENS:
        raise AnthropicContextManagementError(
            status_code=400,
            message=(
                f"context_management.compact_20260112.trigger.value must be at "
                f"least {COMPACT_MIN_TRIGGER_TOKENS} tokens"
            ),
        )
    return value, warnings


def _build_summary_prompt(edit_spec: Mapping[str, object], tools: Sequence[Mapping[str, object]] | None) -> str:
    custom: Final = edit_spec.get("instructions")
    if isinstance(custom, str) and custom.strip():
        return custom
    prompt = COMPACT_DEFAULT_INSTRUCTIONS
    if tools:
        prompt = f"{prompt}{COMPACT_NO_TOOL_CALLS_SUFFIX}"
    return prompt


def _count_effective_tokens(
    model: str,
    effective_messages: Sequence[dict[str, object]],
    compaction_block: CompactionBlock | None,
    tools: list[dict[str, object]] | None,
    system: str | list[dict[str, object]] | None = None,
) -> int:
    """Token-count the conversation as it will appear downstream.

    The compaction block (if any) becomes a system prefix on the downstream
    call, so its content still counts even though it isn't in ``messages``.
    The system prompt (which may already include a prior compaction summary
    prepended via ``_augment_system_with_summary``) is also counted so the
    threshold check matches the downstream ``input_tokens`` metric.
    """
    # Local import to avoid pulling the adapter at module load time.
    from litellm.llms.anthropic.messages.adapters.transformation import (
        LiteLLMAnthropicMessagesAdapter,
    )

    messages_without_compaction: Final = _strip_compaction_blocks(effective_messages)
    adapter: Final = LiteLLMAnthropicMessagesAdapter()
    try:
        openai_shape = adapter.translate_anthropic_messages_to_openai(
            messages=cast(
                "list[AllAnthropicPassThroughMessageValues]",
                messages_without_compaction,
            ),
            preserve_midturn_system=True,
        )
    except Exception as e:
        verbose_logger.debug(
            "compact_20260112: anthropic→openai translation failed during token "
            "count, falling back to raw messages: %s",
            e,
        )
        openai_shape = messages_without_compaction

    # Translate Anthropic-shaped tools (``input_schema``) to OpenAI-shaped
    # tools (``{"type": "function", "function": {...}}``) so ``token_counter``
    # gets a consistent format regardless of which counting path it uses.
    # An inaccurate tool token count here could cause the polyfill to skip
    # needed compaction or trigger unnecessary summarization.
    openai_tools: list[dict[str, object]] | None = None
    if tools:
        try:
            translated_tools, _ = adapter.translate_anthropic_tools_to_openai(
                tools=cast("list[AllAnthropicToolsValues]", tools)
            )
            openai_tools = cast(list[dict[str, object]], translated_tools)
        except Exception as e:
            verbose_logger.debug(
                "compact_20260112: anthropic→openai tools translation failed "
                "during token count, falling back to raw tools: %s",
                e,
            )
            openai_tools = tools

    total = litellm.token_counter(
        model=model,
        messages=cast(list[dict[str, object]], openai_shape),
        tools=cast("list[ChatCompletionToolParam] | None", openai_tools),
    )
    if compaction_block is not None:
        content: Final = compaction_block.get("content") or ""
        if content:
            total += litellm.token_counter(model=model, text=content)
    return total + count_system_tokens(model, system)


def count_system_tokens(model: str, system: str | Sequence[Mapping[str, object]] | None) -> int:
    system_text: Final = _system_to_text(system)
    return litellm.token_counter(model=model, text=system_text) if system_text else 0


def _system_to_text(
    system: str | Sequence[Mapping[str, object]] | None,
) -> str:
    """Flatten an Anthropic-style ``system`` value into a single string for
    token counting. Returns ``""`` when ``system`` carries no text."""
    if system is None:
        return ""
    if isinstance(system, str):
        return system
    return "\n".join(
        text
        for block in system
        if isinstance(block, Mapping)
        and block.get("type") == "text"
        and isinstance(text := block.get("text"), str)
        and text
    )


def _select_last_user_question(
    messages: Sequence[dict[str, object]],
) -> list[dict[str, object]]:
    """Pick the most recent ``user`` turn that is a real question.

    Returns a one-element message list with any ``tool_result`` blocks
    stripped: after compaction the paired ``tool_use`` assistant turn no
    longer exists in the downstream context, so forwarding ``tool_result``
    blocks would translate to orphaned ``role=tool`` messages on
    non-Anthropic providers (OpenAI, Gemini, …) and cause a 400 error.

    Falls back to a synthetic continuation prompt if no eligible turn
    exists (e.g. the conversation only ever contained ``tool_result``
    turns, or contained no user turns at all). The downstream call always
    needs a non-empty user message.
    """
    blocks: Sequence[object]
    for msg in reversed(messages):
        if msg.get("role") != "user":
            continue
        content = msg.get("content")
        if isinstance(content, list):
            blocks = [*map(_as_object, content)]
            filtered = [blk for blk in blocks if not _is_tool_result_block(blk)]
            if not filtered:
                # Purely tool_result — skip and look for an earlier turn.
                continue
            if len(filtered) < len(blocks):
                return [{**msg, "content": filtered}]
        return [msg]
    return [
        {
            "role": "user",
            "content": "Please continue based on the conversation summary above.",
        }
    ]


def _extract_summary_text(raw: str | None) -> str | None:
    if not raw:
        return None
    tagged: Final = text_in_summary_tags(raw)
    if tagged is None:
        return None
    summary: Final = tagged.strip()
    return summary or None


def _system_to_openai_message(
    system: str | list[dict[str, object]] | None,
) -> dict[str, object] | None:
    """Translate Anthropic-shaped ``system`` to an OpenAI system message.

    Accepts a bare string or a list of Anthropic content blocks; returns
    ``None`` if no usable text is present. Only ``type=="text"`` blocks are
    carried over — the summary model has no use for ``cache_control`` or
    other non-text metadata.
    """
    if isinstance(system, str):
        return {"role": "system", "content": system} if system else None
    if isinstance(system, list):
        parts: Final[list[object]] = [
            block.get("text", "") for block in system if isinstance(block, dict) and block.get("type") == "text"
        ]
        joined: Final = "\n\n".join(part for part in parts if isinstance(part, str) and part)
        return {"role": "system", "content": joined} if joined else None
    return None


def _build_summary_messages(
    effective_messages: Sequence[dict[str, object]],
    prompt: str,
    system: str | list[dict[str, object]] | None = None,
) -> Sequence[Mapping[str, object]]:
    """Build the OpenAI-shape message list for the summary call.

    The caller's ``system`` prompt is prepended (the default summarization
    instructions reference "the initial task above", which lives in that
    system prompt); the conversation history is translated to OpenAI shape;
    the summarization prompt is appended as a final user turn.
    """
    from litellm.llms.anthropic.messages.adapters.transformation import (
        LiteLLMAnthropicMessagesAdapter,
    )

    stripped: Final = _strip_compaction_blocks(effective_messages)
    try:
        openai_messages = LiteLLMAnthropicMessagesAdapter().translate_anthropic_messages_to_openai(
            messages=cast(
                "list[AllAnthropicPassThroughMessageValues]",
                stripped,
            ),
            preserve_midturn_system=True,
        )
    except Exception as e:
        verbose_logger.warning(
            "compact_20260112: anthropic→openai translation failed when "
            "building summary call; falling back to raw shape: %s",
            e,
        )
        openai_messages = stripped

    summary_messages: Final[list[Mapping[str, object]]] = []
    system_message: Final = _system_to_openai_message(system)
    if system_message is not None:
        summary_messages.append(system_message)
    summary_messages.extend(openai_messages)
    # If the last turn is already a user message, merge the summarization
    # prompt into it. Some providers (and strict OpenAI-compatible endpoints)
    # reject two consecutive ``role=user`` messages, which would otherwise
    # silently fall into the ``summary_call_failed`` error path.
    if summary_messages and _is_user_message(summary_messages[-1]):
        last_msg: Final = summary_messages[-1]
        summary_messages[-1] = {
            **last_msg,
            "content": _append_text_to_content(last_msg.get("content"), prompt),
        }
    else:
        summary_messages.append({"role": "user", "content": prompt})
    return summary_messages


def _is_user_message(msg: object) -> bool:
    return isinstance(msg, dict) and msg.get("role") == "user"


def _append_text_to_content(content: object, extra_text: str) -> object:
    """Append ``extra_text`` to an OpenAI-shape message ``content`` field.

    Handles the two common shapes: ``str`` and ``list`` of content parts.
    For unexpected/empty shapes, fall back so the caller gets a usable value.
    """
    if content is None or content == "":
        return extra_text
    if isinstance(content, str):
        return f"{content}\n\n{extra_text}"
    if isinstance(content, list):
        appended: Final[Sequence[object]] = [*map(_as_object, content), {"type": "text", "text": extra_text}]
        return appended
    return [content, {"type": "text", "text": extra_text}]


async def _call_summary_model(
    *,
    summary_model: str,
    summary_messages: Sequence[Mapping[str, object]],
    metadata: Mapping[str, object],
    llm_router: Optional["Router"],
    allowed_model_region: str | None = None,
    max_tokens: int = COMPACT_SUMMARY_MAX_TOKENS,
    logging_kwargs: ProxySubCallLoggingKwargs | None = None,
) -> Union["ModelResponse", "CustomStreamWrapper"]:
    """Invoke the configured summary model.

    Prefers ``llm_router.acompletion`` so the model alias resolves against the
    proxy's ``model_list``; falls back to ``litellm.acompletion`` if no router
    is available (e.g. SDK usage outside the proxy).
    """
    # ``max_tokens`` is required by providers like Anthropic and silently
    # accepted by providers that don't strictly require it (OpenAI etc.).
    # Setting a sensible default here means the feature works regardless of
    # which model an admin configures as ``context_management_summary_model``;
    # operators can override via ``context_management_summary_max_tokens`` in
    # ``general_settings`` when the default doesn't fit the chosen model's
    # output budget.
    # The propagated proxy auth/spend-attribution fields (``user_api_key`` etc.)
    # must travel as ``litellm_metadata`` — that is the parameter the proxy's
    # post-call spend hooks read for budget attribution. The provider-level
    # ``metadata`` kwarg corresponds to the upstream API request body and would
    # not flow into spend tracking.
    # ``allowed_model_region`` must travel as a top-level kwarg because the
    # router enforces region restrictions by reading ``request_kwargs`` directly
    # (see ``Router._common_checks_available_deployment``); without this the
    # summary subrequest could be routed to a deployment outside the caller's
    # permitted region.
    # ``timeout`` bounds how long a slow/unresponsive summary model can stall
    # the parent ``/v1/messages`` request. On timeout the caller catches the
    # exception and surfaces ``applied_edits[0].error = "summary_call_failed"``,
    # forwarding the request without compaction rather than hanging.
    # The end-user id must also travel as the top-level ``user`` kwarg: legacy
    # limiter hooks and prometheus end-user tracking read it from there rather
    # than from ``litellm_metadata``, so without it the summary tokens would not
    # debit the caller's end-user counters.
    end_user_id: Final = metadata.get("user_api_key_end_user_id")
    user_kwargs: Final = (
        _SummaryOptionalKwargs(user=end_user_id)
        if isinstance(end_user_id, str) and end_user_id
        else _SummaryOptionalKwargs()
    )
    region_kwargs: Final = (
        _SummaryOptionalKwargs(allowed_model_region=allowed_model_region)
        if allowed_model_region is not None
        else _SummaryOptionalKwargs()
    )
    call_kwargs: Final[_SummaryCallKwargs] = {
        **(logging_kwargs or {}),
        "model": summary_model,
        "max_tokens": max_tokens,
        "timeout": COMPACT_SUMMARY_TIMEOUT_SECONDS,
        "litellm_metadata": metadata,
        **user_kwargs,
        **region_kwargs,
    }
    router_acompletion: Final[_SummaryAcompletion | None] = getattr(llm_router, "acompletion", None)
    if llm_router is not None and router_acompletion is not None:
        return await router_acompletion(messages=summary_messages, **call_kwargs)
    return await litellm.acompletion(messages=[*summary_messages], **call_kwargs)


def _extract_response_text(response: object) -> str | None:
    try:
        choices: Final[Sequence[object] | None] = getattr(response, "choices", None)
        if choices is None:
            return None
        choice: Final = choices[0]
        message: Final = getattr(choice, "message", None)
        content: Final = getattr(message, "content", None)
        if isinstance(content, str):
            return content
        # Some providers return a list of content parts.
        if isinstance(content, list):
            text_parts: Final = [
                part.get("text", "") for part in content if isinstance(part, dict) and part.get("type") == "text"
            ]
            return "".join(text_parts) or None
    except (AttributeError, IndexError, KeyError):
        return None
    return None


def _extract_usage(response: object) -> tuple[int, int]:
    usage: Final[object] = getattr(response, "usage", None)
    if usage is None:
        return 0, 0
    prompt_tokens: Final[int | None] = getattr(usage, "prompt_tokens", 0)
    completion_tokens: Final[int | None] = getattr(usage, "completion_tokens", 0)
    return int(prompt_tokens or 0), int(completion_tokens or 0)


def apply_client_compaction_block_history(
    *,
    messages: list[dict[str, object]],
    system: str | list[dict[str, object]] | None,
) -> PolyfillResult | None:
    """Honor client-sent compaction blocks without a ``compact_20260112`` edit.

    When the request omits ``context_management`` but the message history already
    contains a ``compaction`` content block (e.g. Claude Code client-side
    compaction), apply the same slice-only forwarding as the under-threshold
    path: the prior summary is prepended to ``system`` and the post-compaction
    tail is forwarded unchanged (with compaction blocks stripped) so recent
    turns the summary does not cover are preserved.
    """
    effective_messages, prior_compaction_block = slice_around_compaction_block(messages)
    if prior_compaction_block is None:
        return None

    verbose_logger.info(
        "compact_20260112: client compaction block in message history; "
        "applying slice-only forwarding (no context_management edit)"
    )

    prior_summary_text: Final = prior_compaction_block.get("content") or ""
    augmented_system: str | list[dict[str, object]] | None = system
    if isinstance(prior_summary_text, str) and prior_summary_text:
        augmented_system = _augment_system_with_summary(system, prior_summary_text)
        verbose_logger.info(
            "compact_20260112: compaction summary added to main call system prefix (%s chars)",
            len(prior_summary_text),
        )

    # Post-compaction turns are recent context the prior summary does not cover,
    # so forward them unchanged. Only fall back to the last user question if the
    # strip leaves the downstream call with nothing to answer.
    downstream_messages = _strip_compaction_blocks(effective_messages)
    if not downstream_messages:
        downstream_messages = _select_last_user_question(effective_messages)

    return PolyfillResult(
        messages=downstream_messages,
        system=augmented_system,
        applied_edits=[],
    )


async def apply_compact_20260112(
    *,
    model: str,
    messages: list[dict[str, object]],
    tools: list[dict[str, object]] | None,
    system: str | list[dict[str, object]] | None,
    edit_spec: dict[str, object],
    litellm_metadata: Mapping[str, object] | None = None,
    llm_router: Optional["Router"] = None,
    user_api_key_auth: Optional["UserAPIKeyAuth"] = None,
    sub_call_logging_kwargs: ProxySubCallLoggingKwargs | None = None,
    parent_trace_id: str | None = None,
    count_only: bool = False,
) -> PolyfillResult:
    """Apply ``compact_20260112``; return a ``PolyfillResult``.

    See module docstring for the algorithm. Errors are best-effort: when the
    summary call fails or the response is malformed, the editor returns the
    pre-summary state (with ``applied_edits[0].error`` populated) so the
    original request still proceeds.
    """
    # Validation runs first. Raising AnthropicContextManagementError here is
    # the only path on which the polyfill aborts the request.
    trigger_tokens, warnings = _resolve_trigger_tokens(edit_spec)
    verbose_logger.info(
        "compact_20260112: request has compaction trigger (input_tokens threshold=%s)",
        trigger_tokens,
    )
    if edit_spec.get("pause_after_compaction"):
        warnings.append("pause_after_compaction_ignored")

    applied: Final[AppliedEdit] = {"type": COMPACT_EDIT_TYPE}
    if warnings:
        applied["warnings"] = warnings

    # Phase A: slice around any existing compaction block. Runs before the
    # opt-in gate below so that even when summarization is disabled we still
    # strip Anthropic-only ``compaction`` blocks from messages going to
    # non-Anthropic backends (which would reject them).
    effective_messages, prior_compaction_block = slice_around_compaction_block(messages)
    prior_summary_text: Final = prior_compaction_block.get("content") if prior_compaction_block else None
    augmented_system: str | list[dict[str, object]] | None = system
    if isinstance(prior_summary_text, str) and prior_summary_text:
        augmented_system = _augment_system_with_summary(system, prior_summary_text)
        verbose_logger.info(
            "compact_20260112: compaction summary added to main call system prefix (%s chars)",
            len(prior_summary_text),
        )

    downstream_messages = _strip_compaction_blocks(effective_messages)

    # Opt-in gate: no summary model configured → no-op (but still return the
    # Phase A-sliced/stripped messages so compaction blocks don't leak).
    summary_model: Final = None if count_only else _read_summary_model_setting()
    if summary_model is None:
        applied["error"] = "summary_model_not_configured"
        # Slice-only forwarding: ``augmented_system`` already carries any prior
        # compaction summary, and the post-compaction tail in
        # ``downstream_messages`` is recent context the summary does not cover,
        # so forward it unchanged. Only fall back to the last user question when
        # the strip leaves nothing for the downstream call to answer.
        if not downstream_messages:
            downstream_messages = _select_last_user_question(effective_messages)
        return PolyfillResult(
            messages=downstream_messages,
            system=augmented_system,
            applied_edits=[applied],
        )

    # Phase B: threshold check.
    try:
        current_tokens = await asyncify(_count_effective_tokens)(
            model=model,
            effective_messages=effective_messages,
            # ``augmented_system`` already carries the prior compaction summary
            # (prepended via ``_augment_system_with_summary``); pass ``None``
            # here so we don't double-count the summary text.
            compaction_block=None,
            tools=tools,
            system=augmented_system,
        )
    except Exception as e:
        verbose_logger.warning("compact_20260112: token_counter failed; assuming under threshold: %s", e)
        current_tokens = 0

    verbose_logger.debug("compact_20260112: current_tokens=%s trigger=%s", current_tokens, trigger_tokens)

    if current_tokens <= trigger_tokens:
        # Slice-only path: the prior compaction summary already lives in
        # ``augmented_system``. Post-compaction turns are recent context the
        # summary does not cover, so forward ``downstream_messages`` (the
        # post-compaction tail with compaction blocks stripped) unchanged.
        # Only fall back to the last user question when the strip leaves
        # nothing for the downstream call to answer.
        if not downstream_messages:
            downstream_messages = _select_last_user_question(effective_messages)
        return PolyfillResult(
            messages=downstream_messages,
            system=augmented_system,
            applied_edits=[applied],
        )

    # Phase C: summarize. ``augmented_system`` carries any prior compaction
    # summary so multi-round compaction does not lose accumulated history —
    # ``effective_messages`` only contains turns since the last compaction.
    summary_access: Final = await caller_can_call_model(
        user_api_key_auth=user_api_key_auth,
        model=summary_model,
        llm_router=llm_router,
        parent_litellm_metadata=litellm_metadata,
        parent_trace_id=parent_trace_id,
    )
    if summary_access != "allowed":
        verbose_logger.warning(
            "compact_20260112: caller not authorized for summary_model=%s; skipping summary call",
            summary_model,
        )
        applied["error"] = "summary_model_access_denied"
        return PolyfillResult(
            messages=downstream_messages,
            system=augmented_system,
            applied_edits=[applied],
        )

    summary_budget: Final = await caller_within_model_budget(
        user_api_key_auth=user_api_key_auth,
        model=summary_model,
    )
    if summary_budget != "allowed":
        verbose_logger.warning(
            "compact_20260112: caller over model budget for summary_model=%s; skipping summary call",
            summary_model,
        )
        applied["error"] = "summary_model_budget_exceeded"
        return PolyfillResult(
            messages=downstream_messages,
            system=augmented_system,
            applied_edits=[applied],
        )

    summary_rate_limit: Final = await caller_within_model_rate_limit(
        user_api_key_auth=user_api_key_auth,
        model=summary_model,
    )
    if summary_rate_limit != "allowed":
        verbose_logger.warning(
            "compact_20260112: caller over rate limit for summary_model=%s; skipping summary call",
            summary_model,
        )
        applied["error"] = "summary_model_rate_limit_exceeded"
        return PolyfillResult(
            messages=downstream_messages,
            system=augmented_system,
            applied_edits=[applied],
        )

    prompt: Final = _build_summary_prompt(edit_spec, tools)
    summary_messages: Final = _build_summary_messages(effective_messages, prompt, system=augmented_system)
    propagated_metadata: Final = proxy_sub_call_metadata(litellm_metadata, CONTEXT_MANAGEMENT_SUMMARY_CALL_ORIGIN)
    allowed_model_region: Final = getattr(user_api_key_auth, "allowed_model_region", None)

    try:
        response: Final = await _call_summary_model(
            summary_model=summary_model,
            summary_messages=summary_messages,
            metadata=propagated_metadata,
            llm_router=llm_router,
            allowed_model_region=allowed_model_region,
            max_tokens=_read_summary_max_tokens_setting(),
            logging_kwargs=sub_call_logging_kwargs,
        )
    except Exception as e:
        verbose_logger.warning("compact_20260112: summary call failed: %s", e)
        applied["error"] = "summary_call_failed"
        return PolyfillResult(
            messages=downstream_messages,
            system=augmented_system,
            applied_edits=[applied],
        )

    summary_text: Final = _extract_summary_text(_extract_response_text(response))
    if summary_text is None:
        applied["error"] = "summary_extraction_failed"
        return PolyfillResult(
            messages=downstream_messages,
            system=augmented_system,
            applied_edits=[applied],
        )

    summary_input_tokens, summary_output_tokens = _extract_usage(response)
    applied["summary_input_tokens"] = summary_input_tokens
    applied["summary_output_tokens"] = summary_output_tokens

    compaction_block: Final[CompactionBlock] = {
        "type": "compaction",
        "content": summary_text,
    }
    iterations_usage: Final[list[UsageIteration]] = [
        {
            "type": "compaction",
            "input_tokens": summary_input_tokens,
            "output_tokens": summary_output_tokens,
        }
    ]

    # Per Anthropic's contract, everything before the compaction block is
    # dropped. Phase D: the user/assistant log goes empty; the summary lives
    # on the system message instead. Anthropic requires a non-empty messages
    # array, so keep the most recent original user *question* turn so the
    # model has something to answer. Skip ``tool_result``-only user turns:
    # in Anthropic's format those are role=user but represent the response
    # from a tool, and surfacing one as the sole downstream message would
    # produce an orphaned ``tool``-role message on non-Anthropic providers
    # with no matching ``tool_calls`` in the prior assistant history. If no
    # eligible turn exists, fall back to a synthetic continuation prompt so
    # the downstream call still has a non-empty user message.
    summarized_system: Final = _augment_system_with_summary(system, summary_text)
    verbose_logger.info(
        "compact_20260112: compaction summary added to main call system prefix (%s chars)",
        len(summary_text),
    )
    downstream_messages_after_summary: Final = _select_last_user_question(effective_messages)

    return PolyfillResult(
        messages=downstream_messages_after_summary,
        system=summarized_system,
        applied_edits=[applied],
        compaction_block=compaction_block,
        iterations_usage=iterations_usage,
    )
