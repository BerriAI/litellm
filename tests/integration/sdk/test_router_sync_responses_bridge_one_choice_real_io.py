import json
import uuid
from collections.abc import Callable
from typing import Final

from integration._support.responses_replay import MODEL, PICK, PLAN, WEATHER_TOOL, WEATHER_TURN, responses_upstream
from integration._support.wire import Reply, Request, wire_server

from litellm import Router
from litellm.types.utils import (
    ChatCompletionMessageCustomToolCall,
    ChatCompletionMessageToolCall,
    Choices,
    ModelResponse,
)

_GROUP: Final = "responses-bridge"
_WEATHER_CALL: Final = ("call_weather", "get_weather", '{"city":"Tokyo"}')


def _cut_off_at_the_output_cap(request: Request) -> Reply:
    assert (request.method, request.target) == ("POST", "/responses"), request.target
    return Reply(
        body=json.dumps(
            {
                "id": f"resp_{uuid.uuid4().hex}",
                "object": "response",
                "created_at": 1789788253,
                "status": "incomplete",
                "incomplete_details": {"reason": "max_output_tokens"},
                "model": MODEL,
                "output": list(WEATHER_TURN),
                "usage": {"input_tokens": 10, "output_tokens": 5, "total_tokens": 15},
            }
        ).encode()
    )


def _tool_call(
    call: ChatCompletionMessageToolCall | ChatCompletionMessageCustomToolCall,
) -> tuple[str, str | None, str]:
    if isinstance(call, ChatCompletionMessageCustomToolCall):
        return (call.id, call.custom.name, call.custom.input)
    return (call.id, call.function.name, call.function.arguments)


def _outcome(choice: Choices) -> tuple[str, str | None, tuple[tuple[str, str | None, str], ...]]:
    return (
        choice.finish_reason,
        choice.message.content,
        tuple(_tool_call(call) for call in choice.message.tool_calls or ()),
    )


def _choices(respond: Callable[[Request], Reply]) -> tuple[Choices, ...]:
    with wire_server(respond) as wire:
        router: Final = Router(
            model_list=[
                {
                    "model_name": _GROUP,
                    "litellm_params": {
                        "model": f"openai/responses/{MODEL}",
                        "api_base": wire.url,
                        "api_key": "synthetic-openai-key",
                    },
                }
            ]
        )
        response: Final = router.completion(
            model=_GROUP,
            messages=[{"role": "user", "content": f"Pick a city and check if it rains there {uuid.uuid4().hex}"}],
            tools=[WEATHER_TOOL],
        )
        posted: Final = tuple((request.method, request.target) for request in wire.drain())
    assert posted == (("POST", "/responses"),), posted
    assert isinstance(response, ModelResponse), type(response)
    return tuple(response.choices)


def test_sync_router_returns_responses_text_and_tool_call_in_one_choice() -> None:
    choices: Final = _choices(responses_upstream(WEATHER_TURN))
    assert tuple(_outcome(choice) for choice in choices) == (("tool_calls", PLAN + PICK, (_WEATHER_CALL,)),), (
        f"a choices[0] reader must get both status lines and the tool call, got {choices}"
    )


def test_sync_router_reports_length_for_responses_text_and_tool_call_cut_off_at_the_output_cap() -> None:
    choices: Final = _choices(_cut_off_at_the_output_cap)
    assert tuple(_outcome(choice) for choice in choices) == (("length", PLAN + PICK, (_WEATHER_CALL,)),), (
        f"a cut-off tool-call turn must report length in its one choice, got {choices}"
    )
