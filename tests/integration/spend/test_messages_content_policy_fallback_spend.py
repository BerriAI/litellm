import json
from typing import Final

import pytest
from integration._support.client import Gateway, eventually
from integration._support.database import read_rows
from integration._support.wire import Reply, Request, wire_server
from pydantic import JsonValue

_BLOCKED: Final[dict[str, JsonValue]] = {
    "candidates": [{"finishReason": "SAFETY", "index": 0}],
    "usageMetadata": {"promptTokenCount": 9, "totalTokenCount": 9},
}
_ANSWERED: Final[dict[str, JsonValue]] = {
    "id": "msg_rescued",
    "type": "message",
    "role": "assistant",
    "model": "claude-haiku-5-5",
    "content": [{"type": "text", "text": "Waves fold light."}],
    "stop_reason": "end_turn",
    "stop_sequence": None,
    "usage": {"input_tokens": 12, "output_tokens": 7},
}


def _respond(request: Request) -> Reply:
    return Reply(body=json.dumps(_BLOCKED if "generateContent" in request.target else _ANSWERED).encode())


@pytest.mark.parametrize("route", ("/v1/messages", "/v1/chat/completions"))
def test_a_blocked_reply_rescued_by_claude_logs_claudes_tokens_on_top_of_the_blocked_attempt(
    gateway: Gateway, route: str
) -> None:
    with wire_server(_respond) as wire, gateway.scenario() as scenario:
        blocked: Final = scenario.model(
            model="gemini/gemini-2.5-flash",
            api_base=wire.url,
            api_key="synthetic-gemini-key",
            input_cost_per_token=0.001,
            output_cost_per_token=0.002,
        )
        rescuer: Final = scenario.model(
            model="anthropic/claude-haiku-5-5",
            api_base=wire.url,
            api_key="synthetic-anthropic-key",
            input_cost_per_token=0.01,
            output_cost_per_token=0.02,
        )
        response: Final = gateway.request(
            "POST",
            route,
            {
                "model": blocked,
                "max_tokens": 64,
                "messages": [{"role": "user", "content": "describe a lighthouse"}],
                "content_policy_fallbacks": [{blocked: [rescuer]}],
            },
        )
        assert response.status_code == 200, response.text
        assert "Waves fold light." in response.text
        rows: Final = eventually(
            lambda: read_rows(
                "SELECT model_group, custom_llm_provider, prompt_tokens, completion_tokens, spend "
                'FROM "LiteLLM_SpendLogs" WHERE model_group IN (%s, %s)',
                (blocked, rescuer),
            ),
            lambda values: len(values) >= 1,
            seconds=70,
        )

        assert [(row["model_group"], row["custom_llm_provider"]) for row in rows] == [(rescuer, "anthropic")]
        assert (rows[0]["prompt_tokens"], rows[0]["completion_tokens"]) == (9 + 12, 7)
        assert float(str(rows[0]["spend"])) == pytest.approx(9 * 0.001 + 12 * 0.01 + 7 * 0.02)
        assert float(response.headers["x-litellm-response-cost"]) == pytest.approx(float(str(rows[0]["spend"])))
