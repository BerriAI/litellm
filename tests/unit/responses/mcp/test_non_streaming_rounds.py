from collections.abc import Sequence
from types import MappingProxyType
from typing import Final
from unittest.mock import MagicMock

import pytest

from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
from litellm.responses.mcp.litellm_proxy_mcp_handler import LiteLLM_Proxy_MCP_Handler, MCPToolResult
from litellm.responses.mcp.non_streaming_rounds import RoundSteps, ToolRounds, run_tool_rounds
from litellm.types.llms.openai import ResponsesAPIResponse
from litellm.types.utils import CostBreakdown


def _round(
    response_id: str, cost: float, call_id: str | None = None, served_from_cache: bool = False
) -> ResponsesAPIResponse:
    output: Final = (
        ({"type": "function_call", "id": f"fc_{call_id}", "call_id": call_id, "name": "lookup", "arguments": "{}"},)
        if call_id
        else ({"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "done"}]},)
    )
    response: Final = ResponsesAPIResponse.model_validate(
        MappingProxyType(
            {
                "id": response_id,
                "object": "response",
                "created_at": 1,
                "status": "completed",
                "model": "gpt-5.6",
                "output": output,
                "usage": MappingProxyType({"input_tokens": 10, "output_tokens": 2, "total_tokens": 12}),
            }
        )
    )
    response.hidden_params["response_cost"] = cost
    if served_from_cache:
        response.hidden_params["cache_hit"] = True
    return response


class _Provider:
    """Answers each follow-up with the next scripted round and records what it was sent."""

    def __init__(self, rounds: Sequence[tuple[ResponsesAPIResponse, CostBreakdown | None]]) -> None:
        self.rounds = list(rounds)
        self.sent: list[tuple[tuple[object, ...], bool]] = []

    async def follow_up(self, follow_up_input: Sequence[object], capped: bool) -> tuple[object, CostBreakdown | None]:
        self.sent.append((tuple(follow_up_input), capped))
        return self.rounds.pop(0)


async def _execute(calls: Sequence[object]) -> Sequence[MCPToolResult]:
    call_ids: Final = (LiteLLM_Proxy_MCP_Handler.extract_tool_call_details(call)[2] for call in calls)
    return tuple(
        MCPToolResult(tool_call_id=call_id, name="lookup", arguments="{}", result=f"result of {call_id}")
        for call_id in call_ids
    )


async def _execute_nothing(calls: Sequence[object]) -> Sequence[MCPToolResult]:
    return ()


def _steps(provider: _Provider, max_rounds: int = 5, logging_obj: object = None, execute=_execute) -> RoundSteps:
    return RoundSteps(
        execute_tools=execute,
        follow_up=provider.follow_up,
        tool_calls_of=LiteLLM_Proxy_MCP_Handler.extract_tool_calls_from_response,
        max_rounds=max_rounds,
        preserve_reasoning=True,
        logging_obj=logging_obj,
    )


def _sent_tool_outputs(follow_up_input: Sequence[object]) -> list[str]:
    return [
        item["call_id"]
        for item in follow_up_input
        if isinstance(item, dict) and item.get("type") == "function_call_output"
    ]


@pytest.mark.asyncio
async def test_sequential_tool_rounds_all_run_before_the_answer_with_the_history_growing():
    first: Final = _round("resp_1", 0.001, call_id="c1")
    provider: Final = _Provider(
        (
            (_round("resp_2", 0.001, call_id="c2"), None),
            (_round("resp_3", 0.001, call_id="c3"), None),
            (_round("resp_4", 0.001), None),
        )
    )

    rounds: Final = await run_tool_rounds(first, None, (first.output[0],), "look up three things", _steps(provider))

    assert isinstance(rounds, ToolRounds)
    assert rounds.billed.id == "resp_4"
    assert [result["tool_call_id"] for result in rounds.tool_results] == ["c1", "c2", "c3"]
    assert [_sent_tool_outputs(sent) for sent, _ in provider.sent] == [["c1"], ["c1", "c2"], ["c1", "c2", "c3"]]
    assert [capped for _, capped in provider.sent] == [False, False, False]


@pytest.mark.asyncio
async def test_the_capped_follow_up_goes_out_without_tools_and_stops_the_rounds():
    first: Final = _round("resp_1", 0.001, call_id="c1")
    provider: Final = _Provider(((_round("resp_2", 0.001, call_id="c2"), None), (_round("resp_3", 0.001), None)))

    rounds: Final = await run_tool_rounds(first, None, (first.output[0],), "look up", _steps(provider, max_rounds=2))

    assert isinstance(rounds, ToolRounds)
    assert [capped for _, capped in provider.sent] == [False, True], "the round that reaches the cap drops its tools"
    assert rounds.billed.id == "resp_3"
    assert [result["tool_call_id"] for result in rounds.tool_results] == ["c1", "c2"]


@pytest.mark.asyncio
async def test_a_model_that_answers_after_one_tool_round_gets_one_follow_up():
    first: Final = _round("resp_1", 0.001, call_id="c1")
    provider: Final = _Provider(((_round("resp_2", 0.001), None),))

    rounds: Final = await run_tool_rounds(first, None, (first.output[0],), "look up", _steps(provider))

    assert isinstance(rounds, ToolRounds)
    assert len(provider.sent) == 1
    assert rounds.billed.id == "resp_2"


@pytest.mark.asyncio
async def test_no_tool_result_keeps_the_first_response_and_makes_no_follow_up():
    first: Final = _round("resp_1", 0.001, call_id="c1")
    provider: Final = _Provider(())

    rounds: Final = await run_tool_rounds(
        first, None, (first.output[0],), "look up", _steps(provider, execute=_execute_nothing)
    )

    assert rounds is None
    assert provider.sent == []


def _breakdown(total: float) -> CostBreakdown:
    return {
        "input_cost": total - 0.0012,
        "output_cost": 0.0002,
        "total_cost": total,
        "margin_percent": 0.0,
        "margin_fixed_amount": 0.001,
        "margin_total_amount": 0.001,
    }


@pytest.mark.asyncio
async def test_a_cached_middle_round_still_charges_the_fixed_margin_once_across_the_paid_rounds():
    """Rounds 1 and 3 are paid and round 2 came from the cache, so the request pays both paid rounds and one margin."""
    first: Final = _round("resp_1", 0.0032, call_id="c1")
    provider: Final = _Provider(
        (
            (_round("resp_2", 0.0, call_id="c2", served_from_cache=True), None),
            (_round("resp_3", 0.0098), _breakdown(0.0098)),
        )
    )

    rounds: Final = await run_tool_rounds(first, _breakdown(0.0032), (first.output[0],), "look up", _steps(provider))

    assert isinstance(rounds, ToolRounds)
    assert rounds.billed.hidden_params["response_cost"] == pytest.approx(0.0032 + 0.0098 - 0.001)
    assert rounds.billed.hidden_params.get("cache_hit") is False
    assert rounds.breakdown is not None
    assert rounds.breakdown["total_cost"] == pytest.approx(0.0032 + 0.0098 - 0.001)
    assert rounds.breakdown["margin_fixed_amount"] == pytest.approx(0.001)


@pytest.mark.asyncio
async def test_a_failed_follow_up_bills_every_round_that_already_ran():
    first: Final = _round("resp_1", 0.003, call_id="c1")
    provider: Final = _Provider(((_round("resp_2", 0.004, call_id="c2"), None),))
    logging_obj: Final = MagicMock(spec=LiteLLMLoggingObj)

    with pytest.raises(IndexError):
        await run_tool_rounds(first, None, (first.output[0],), "look up", _steps(provider, logging_obj=logging_obj))

    usage, cost = logging_obj.record_partial_usage_for_failure.call_args.args
    assert cost == pytest.approx(0.003 + 0.004)
    assert (usage.prompt_tokens, usage.completion_tokens) == (20, 4)


@pytest.mark.asyncio
async def test_a_tool_call_in_the_capped_reply_is_not_run():
    """The capped follow-up carries no tools, but a provider can still answer with a call. The rounds stop there."""
    first: Final = _round("resp_1", 0.001, call_id="c1")
    provider: Final = _Provider(((_round("resp_2", 0.001, call_id="c2"), None),))

    rounds: Final = await run_tool_rounds(first, None, (first.output[0],), "look up", _steps(provider, max_rounds=1))

    assert isinstance(rounds, ToolRounds)
    assert [capped for _, capped in provider.sent] == [True]
    assert [result["tool_call_id"] for result in rounds.tool_results] == ["c1"]
