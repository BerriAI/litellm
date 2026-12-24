"""Client-side tool-calling loop helpers for litellm.completion."""

from collections.abc import Awaitable, Callable, Sequence
from typing import Final, TypeAlias, cast

from typing_extensions import TypedDict, Unpack

from litellm.constants import DEFAULT_TOOL_LOOP_MAX_ROUNDS
from litellm.litellm_core_utils.allowed_tools_tool_choice import (
    allowed_tools_tool_choice_in_effect,
    refuse_tool_calls_the_choice_excludes,
)
from litellm.litellm_core_utils.core_helpers import drops_unsupported_params
from litellm.types.llms.openai import (
    AllMessageValues,
    ChatCompletionAssistantMessage,
    ChatCompletionAssistantToolCall,
    ChatCompletionToolCallFunctionChunk,
    ChatCompletionToolMessage,
    ChatCompletionToolParam,
)
from litellm.types.utils import ChatCompletionMessageToolCall, Message, ModelResponse

ToolExecutor: TypeAlias = Callable[[ChatCompletionMessageToolCall], ChatCompletionToolMessage]
AsyncToolExecutor: TypeAlias = Callable[[ChatCompletionMessageToolCall], Awaitable[ChatCompletionToolMessage]]


class _ToolLoopCompletionKwargs(TypedDict, total=False, extra_items=object):
    """Extra keywords forwarded verbatim to ``litellm.completion``, which owns their contract."""


class ToolLoopMaxRoundsExceeded(RuntimeError):
    max_rounds: int

    def __init__(self, max_rounds: int) -> None:
        self.max_rounds = max_rounds
        super().__init__(f"model still requested tool calls on round {max_rounds} of {max_rounds}")


def _tool_choice_in_effect(max_rounds: int, model: str, completion_kwargs: _ToolLoopCompletionKwargs) -> object:
    if max_rounds < 1:
        raise ValueError(f"max_rounds must be >= 1, got {max_rounds}")
    if completion_kwargs.get("stream"):
        raise ValueError("run_tool_loop requires whole responses; stream=True is not supported")
    drop_params: Final = completion_kwargs.get("drop_params", completion_kwargs.get("best_effort"))
    return allowed_tools_tool_choice_in_effect(
        completion_kwargs.get("tool_choice"), model, drops_unsupported_params(drop_params)
    )


def _expect_model_response(response: object) -> ModelResponse:
    if not isinstance(response, ModelResponse):
        raise TypeError(f"run_tool_loop requires completion to return a ModelResponse, got {type(response).__name__}")
    return response


def _assistant_tool_call(tool_call: ChatCompletionMessageToolCall) -> ChatCompletionAssistantToolCall:
    provider_fields: Final[object] = getattr(tool_call, "provider_specific_fields", None)
    caller: Final[object] = getattr(tool_call, "caller", None)
    return cast(  # cast-ok: dict literal with provider_specific_fields and caller spread in only when set
        "ChatCompletionAssistantToolCall",
        {
            "id": tool_call.id,
            "type": "function",
            "function": ChatCompletionToolCallFunctionChunk(
                name=tool_call.function.name, arguments=tool_call.function.arguments
            ),
            **({"provider_specific_fields": provider_fields} if provider_fields else {}),
            **({"caller": caller} if caller else {}),
        },
    )


def _assistant_message(
    message: Message, tool_calls: tuple[ChatCompletionMessageToolCall, ...], replays_provider_specific_fields: bool
) -> ChatCompletionAssistantMessage:
    from litellm.completion_extras.litellm_responses_transformation.history import retained_replay_fields

    return cast(  # cast-ok: dict literal with the optional message fields spread in only when set
        "ChatCompletionAssistantMessage",
        {
            "role": "assistant",
            "content": message.content,
            "tool_calls": [_assistant_tool_call(tc) for tc in tool_calls],
            **{
                key: value
                for key, value in (
                    ("thinking_blocks", getattr(message, "thinking_blocks", None)),
                    ("reasoning_items", getattr(message, "reasoning_items", None)),
                    (
                        "provider_specific_fields",
                        getattr(message, "provider_specific_fields", None)
                        if replays_provider_specific_fields
                        else retained_replay_fields(getattr(message, "provider_specific_fields", None)),
                    ),
                )
                if value is not None
            },
        },
    )


def _function_tool_call(tool_call: object) -> ChatCompletionMessageToolCall:
    if not isinstance(tool_call, ChatCompletionMessageToolCall):
        raise TypeError(
            f"run_tool_loop only executes function tool calls, got custom tool call {getattr(tool_call, 'id', None)}"
        )
    return tool_call


def _function_tool_calls(message: Message) -> tuple[ChatCompletionMessageToolCall, ...]:
    return tuple(_function_tool_call(tool_call) for tool_call in message.tool_calls or ())


def _client_tool_calls(
    message: Message, tool_calls: tuple[ChatCompletionMessageToolCall, ...]
) -> tuple[ChatCompletionMessageToolCall, ...]:
    from litellm.llms.anthropic.common_utils import tool_call_is_rebuilt_as_server_tool_use

    provider_specific_fields: Final = getattr(message, "provider_specific_fields", None)
    return tuple(
        tool_call
        for tool_call in tool_calls
        if not tool_call_is_rebuilt_as_server_tool_use(tool_call.id, provider_specific_fields)
    )


def _refuse_tool_calls_the_choice_excludes(
    tool_calls: tuple[ChatCompletionMessageToolCall, ...], model: str, tool_choice: object
) -> None:
    refuse_tool_calls_the_choice_excludes(
        tool_choice, tuple(tool_call.function.name or "" for tool_call in tool_calls), model
    )


def _replays_provider_specific_fields(
    message: Message,
    tool_calls: tuple[ChatCompletionMessageToolCall, ...],
    client_tool_calls: tuple[ChatCompletionMessageToolCall, ...],
) -> bool:
    from litellm.completion_extras.litellm_responses_transformation.transformation import carries_tool_search_items
    from litellm.llms.anthropic.common_utils import carries_anthropic_server_state

    return (
        client_tool_calls != tool_calls
        or carries_anthropic_server_state(message)
        or carries_tool_search_items(getattr(message, "provider_specific_fields", None))
    )


def run_tool_loop(
    *,
    model: str,
    messages: Sequence[AllMessageValues],
    tools: Sequence[ChatCompletionToolParam],
    execute_tool: ToolExecutor,
    max_rounds: int = DEFAULT_TOOL_LOOP_MAX_ROUNDS,
    **completion_kwargs: Unpack[_ToolLoopCompletionKwargs],  # kwargs-ok: forwarded verbatim to litellm.completion
) -> str | None:
    """Call completion, execute each requested tool, and repeat until the model answers.

    Returns the final assistant message content. Raises ToolLoopMaxRoundsExceeded when the
    model is still requesting tools after max_rounds completions.

    Example:
        execute = functools.partial(run_repo_tool, repository="litellm", revision="main")
        answer = litellm.run_tool_loop(
            model="anthropic/claude-sonnet-5-5", messages=messages, tools=tools, execute_tool=execute
        )
    """
    import litellm

    tool_choice: Final = _tool_choice_in_effect(max_rounds, model, completion_kwargs)
    history: tuple[AllMessageValues, ...] = tuple(messages)  # rebind-ok: rounds append new turns
    for round_number in range(1, max_rounds + 1):
        message = (
            _expect_model_response(
                litellm.completion(model=model, messages=list(history), tools=list(tools), **completion_kwargs)
            )
            .choices[0]
            .message
        )
        if not message.tool_calls:
            return message.content
        tool_calls = _function_tool_calls(message)
        client_tool_calls = _client_tool_calls(message, tool_calls)
        if not client_tool_calls:
            return message.content
        if round_number == max_rounds:
            break
        _refuse_tool_calls_the_choice_excludes(client_tool_calls, model, tool_choice)
        tool_results = tuple(execute_tool(tool_call) for tool_call in client_tool_calls)
        history = (
            *history,
            _assistant_message(
                message, tool_calls, _replays_provider_specific_fields(message, tool_calls, client_tool_calls)
            ),
            *tool_results,
        )
    raise ToolLoopMaxRoundsExceeded(max_rounds)


async def arun_tool_loop(
    *,
    model: str,
    messages: Sequence[AllMessageValues],
    tools: Sequence[ChatCompletionToolParam],
    execute_tool: AsyncToolExecutor,
    max_rounds: int = DEFAULT_TOOL_LOOP_MAX_ROUNDS,
    **completion_kwargs: Unpack[_ToolLoopCompletionKwargs],  # kwargs-ok: forwarded verbatim to litellm.acompletion
) -> str | None:
    """Async version of run_tool_loop, awaiting each execute_tool call in order.

    Returns the final assistant message content. Raises ToolLoopMaxRoundsExceeded when the
    model is still requesting tools after max_rounds completions.

    Example:
        execute = functools.partial(arun_repo_tool, repository="litellm", revision="main")
        answer = await litellm.arun_tool_loop(
            model="anthropic/claude-sonnet-5-5", messages=messages, tools=tools, execute_tool=execute
        )
    """
    import litellm

    tool_choice: Final = _tool_choice_in_effect(max_rounds, model, completion_kwargs)
    history: tuple[AllMessageValues, ...] = tuple(messages)  # rebind-ok: rounds append new turns
    for round_number in range(1, max_rounds + 1):
        message = (
            _expect_model_response(
                await litellm.acompletion(model=model, messages=list(history), tools=list(tools), **completion_kwargs)
            )
            .choices[0]
            .message
        )
        if not message.tool_calls:
            return message.content
        tool_calls = _function_tool_calls(message)
        client_tool_calls = _client_tool_calls(message, tool_calls)
        if not client_tool_calls:
            return message.content
        if round_number == max_rounds:
            break
        _refuse_tool_calls_the_choice_excludes(client_tool_calls, model, tool_choice)
        tool_results = tuple([await execute_tool(tool_call) for tool_call in client_tool_calls])
        history = (
            *history,
            _assistant_message(
                message, tool_calls, _replays_provider_specific_fields(message, tool_calls, client_tool_calls)
            ),
            *tool_results,
        )
    raise ToolLoopMaxRoundsExceeded(max_rounds)
