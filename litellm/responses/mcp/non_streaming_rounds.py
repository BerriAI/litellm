from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from typing import Final

from litellm.responses.mcp.litellm_proxy_mcp_handler import LiteLLM_Proxy_MCP_Handler, MCPToolResult
from litellm.responses.mcp.round_billing import billed_with_next_round, first_round_billed_on_failure
from litellm.responses.streaming_iterator import BaseResponsesAPIStreamingIterator
from litellm.types.llms.openai import ResponsesAPIResponse
from litellm.types.utils import CostBreakdown

ExecuteTools = Callable[[Sequence[object]], Awaitable[Sequence[MCPToolResult]]]
FollowUp = Callable[
    [Sequence[object], bool],
    Awaitable[tuple[ResponsesAPIResponse | BaseResponsesAPIStreamingIterator, CostBreakdown | None]],
]
ToolCallsOf = Callable[[ResponsesAPIResponse], Sequence[object]]


@dataclass(frozen=True, slots=True)
class ToolRounds:
    billed: ResponsesAPIResponse
    breakdown: CostBreakdown | None
    tool_results: tuple[MCPToolResult, ...]


@dataclass(frozen=True, slots=True)
class _State:
    response: ResponsesAPIResponse
    billed: ResponsesAPIResponse
    breakdown: CostBreakdown | None
    history: str | tuple[object, ...] | None
    tool_results: tuple[MCPToolResult, ...]
    completed_rounds: int


@dataclass(frozen=True, slots=True)
class RoundSteps:
    execute_tools: ExecuteTools
    follow_up: FollowUp
    tool_calls_of: ToolCallsOf
    max_rounds: int
    preserve_reasoning: bool
    logging_obj: object


def _history_of(original_input: str | Sequence[object] | None) -> str | tuple[object, ...] | None:
    return original_input if original_input is None or isinstance(original_input, str) else tuple(original_input)


def _finished(state: _State) -> ToolRounds:
    return ToolRounds(state.billed, state.breakdown, state.tool_results)


async def run_tool_rounds(
    first: ResponsesAPIResponse,
    first_breakdown: CostBreakdown | None,
    tool_calls: Sequence[object],
    original_input: str | Sequence[object] | None,
    steps: RoundSteps,
) -> ToolRounds | BaseResponsesAPIStreamingIterator | None:
    """Runs the gateway's MCP tool rounds for a non-streamed request until the model answers without a tool call or
    the round cap is reached, when the last follow-up goes out without tools, as the streamed path does.

    Returns None when the first round's tools produced no result, so the caller keeps the first response as it is, and
    returns a follow-up that is not a Responses API response unchanged."""
    return await _run_round(
        _State(first, first, first_breakdown, _history_of(original_input), (), 0), tool_calls, steps
    )


async def _run_round(
    state: _State, tool_calls: Sequence[object], steps: RoundSteps
) -> ToolRounds | BaseResponsesAPIStreamingIterator | None:
    with first_round_billed_on_failure(steps.logging_obj, state.billed):
        results: Final = await steps.execute_tools(tool_calls)
        if not results:
            return None if state.completed_rounds == 0 else _finished(state)
        follow_up_input: Final = LiteLLM_Proxy_MCP_Handler.create_follow_up_input(
            response=state.response,
            tool_results=results,
            original_input=state.history,
            preserve_reasoning=steps.preserve_reasoning,
        )
        capped: Final = state.completed_rounds + 1 >= steps.max_rounds
        response, breakdown = await steps.follow_up(follow_up_input, capped)
    if not isinstance(response, ResponsesAPIResponse):
        return response
    billed, billed_breakdown = billed_with_next_round(state.billed, state.breakdown, response, breakdown)
    after: Final = _State(
        response,
        billed,
        billed_breakdown,
        tuple(follow_up_input),
        (*state.tool_results, *results),
        state.completed_rounds + 1,
    )
    next_calls: Final = () if capped else steps.tool_calls_of(response)
    return await _run_round(after, next_calls, steps) if next_calls else _finished(after)
