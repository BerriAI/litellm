"""The assistant messages a chat UI sends back when it rebuilds each turn from the response it got, instead of the
message exactly as LiteLLM returned it."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Final, cast

from lifecycle import ResourceManager
from llm_translation.sdk_clients import SdkClients
from model_launch.conversations import SUITE_TURNS, ChatClient, Rebuild, Stock, as_returned, assert_agent_finishes
from model_launch.launch_models import LaunchRoute
from model_launch.legs import KnownBug, Leg, anthropic_models, launch
from openai.types.chat import ChatCompletionMessage, ChatCompletionMessageParam
from proxy_client import ProxyClient
from pydantic import TypeAdapter, ValidationError

_BLOCKS: Final = TypeAdapter(list[dict[str, object]])

MOVED_THINKING_REJECTION: Final = ("bound to a different conversation", "Content that preceded this block")

CONTENT_PARTS_BUG: Final = KnownBug(
    anthropic_models,
    "LiteLLM replays a Claude turn sent back as content parts with its thinking moved ahead of the text it followed, "
    "and Claude 5.6 refuses a thinking block whose preceding content changed",
    MOVED_THINKING_REJECTION,
)
NO_TEXT_OFFSET_BUG: Final = KnownBug(
    anthropic_models,
    "LiteLLM cannot place Claude's thinking once a chat client drops text_offset, so it replays every block ahead of "
    "the text, and Claude 5.6 refuses a block written after text that comes back before it",
    MOVED_THINKING_REJECTION,
)
_KEPT_BLOCK_KEYS: Final = frozenset({"type", "thinking", "signature", "data"})


def _thinking_blocks(message: ChatCompletionMessage) -> tuple[Mapping[str, object], ...]:
    extra: Final = message.model_extra or {}
    try:
        return tuple(_BLOCKS.validate_python(extra.get("thinking_blocks") or []))
    except ValidationError:
        return ()


def _tool_calls(message: ChatCompletionMessage) -> list[dict[str, object]]:
    return [
        {
            "id": call.id,
            "type": "function",
            "function": {"name": call.function.name, "arguments": call.function.arguments},
        }
        for call in message.tool_calls or ()
        if call.type == "function"
    ]


def _returned(message: ChatCompletionMessage) -> dict[str, object]:
    return dict(cast(Mapping[str, object], as_returned(message)[0]))


def kept_fields_only(message: ChatCompletionMessage) -> tuple[ChatCompletionMessageParam, ...]:
    """Role, string content, tool calls and the signed thinking blocks, without text_offset, index, provider fields,
    reasoning items or reasoning content."""
    blocks: Final = [
        {key: value for key, value in block.items() if key in _KEPT_BLOCK_KEYS} for block in _thinking_blocks(message)
    ]
    calls: Final = _tool_calls(message)
    rebuilt: Final[dict[str, object]] = {
        "role": "assistant",
        "content": message.content or "",
        **({"tool_calls": calls} if calls else {}),
        **({"thinking_blocks": blocks} if blocks else {}),
    }
    return (cast(ChatCompletionMessageParam, rebuilt),)


def content_as_parts(message: ChatCompletionMessage) -> tuple[ChatCompletionMessageParam, ...]:
    returned: Final = _returned(message)
    if not message.content:
        return (cast(ChatCompletionMessageParam, returned),)
    return (cast(ChatCompletionMessageParam, {**returned, "content": [{"type": "text", "text": message.content}]}),)


def split_tool_turn(message: ChatCompletionMessage) -> tuple[ChatCompletionMessageParam, ...]:
    """A text-only assistant message, then a second assistant message holding only the tool calls."""
    calls: Final = _tool_calls(message)
    if not calls:
        return as_returned(message)
    text_part: Final = {key: value for key, value in _returned(message).items() if key != "tool_calls"}
    return (
        cast(ChatCompletionMessageParam, text_part),
        cast(ChatCompletionMessageParam, {"role": "assistant", "content": None, "tool_calls": calls}),
    )


def without_thinking_blocks(message: ChatCompletionMessage) -> tuple[ChatCompletionMessageParam, ...]:
    returned: Final = _returned(message)
    return (
        cast(ChatCompletionMessageParam, {key: value for key, value in returned.items() if key != "thinking_blocks"}),
    )


def assert_rebuilt_history_holds(
    proxy: ProxyClient,
    resources: ResourceManager,
    sdk: SdkClients,
    model: str,
    provider_route: LaunchRoute,
    leg: Leg,
    rebuild: Rebuild,
    known_bug: KnownBug | None = None,
) -> None:
    deployment: Final = launch(proxy, resources, sdk, model, provider_route, known_bug)
    assert_agent_finishes(
        lambda: deployment.hold(leg, SUITE_TURNS, Stock.uniform(), chat_client=ChatClient(rebuild=rebuild))
    )
