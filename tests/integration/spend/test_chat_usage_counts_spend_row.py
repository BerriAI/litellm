import json
import uuid
from collections.abc import Callable
from hashlib import sha256
from typing import Final

import pytest
from integration._support.client import JSON_OBJECT, Gateway, eventually
from integration._support.database import read_rows
from integration._support.wire import Reply, Request, wire_server

_PROMPT: Final = "usage counts control"
_PROMPT_TOKENS: Final = 16
_COMPLETION_TOKENS: Final = 28
_INPUT_RATE: Final = 0.001
_OUTPUT_RATE: Final = 0.002


def _chat_completion_with_both_usage_shapes(request_id: str) -> Callable[[Request], Reply]:
    def respond(request: Request) -> Reply:
        assert request.target.split("?", 1)[0].endswith("/chat/completions"), request.target
        body: Final = JSON_OBJECT.validate_json(request.body)
        assert body.get("stream") is not True, body
        return Reply(
            body=json.dumps(
                {
                    "id": request_id,
                    "object": "chat.completion",
                    "created": 1,
                    "model": body["model"],
                    "choices": [
                        {"index": 0, "message": {"role": "assistant", "content": "OK"}, "finish_reason": "stop"}
                    ],
                    "usage": {
                        "prompt_tokens": _PROMPT_TOKENS,
                        "completion_tokens": _COMPLETION_TOKENS,
                        "total_tokens": _PROMPT_TOKENS + _COMPLETION_TOKENS,
                        "input_tokens": _PROMPT_TOKENS,
                        "output_tokens": 0,
                    },
                }
            ).encode()
        )

    return respond


@pytest.mark.parametrize("path", ["/v1/chat/completions", "/v1/messages"])
def test_spend_row_keeps_completion_tokens_when_chat_upstream_also_reports_zero_output_tokens(
    gateway: Gateway, path: str
) -> None:
    request_id: Final = f"chatcmpl-{uuid.uuid4().hex}"
    with (
        wire_server(_chat_completion_with_both_usage_shapes(request_id)) as wire,
        gateway.scenario() as scenario,
    ):
        model: Final = scenario.model(
            model="hosted_vllm/usage-check",
            api_base=f"{wire.url}/v1",
            input_cost_per_token=_INPUT_RATE,
            output_cost_per_token=_OUTPUT_RATE,
        )
        key: Final = scenario.key(models=[model])
        response: Final = gateway.request(
            "POST",
            path,
            {"model": model, "max_tokens": 32, "messages": [{"role": "user", "content": _PROMPT}]},
            key=key,
        )
        assert response.status_code == 200, response.text
        rows: Final = eventually(
            lambda: read_rows(
                'SELECT prompt_tokens, completion_tokens, total_tokens, spend FROM "LiteLLM_SpendLogs" '
                "WHERE api_key=%s",
                (sha256(key.encode()).hexdigest(),),
            ),
            lambda values: len(values) == 1,
            seconds=70,
        )

    assert (rows[0]["prompt_tokens"], rows[0]["completion_tokens"], rows[0]["total_tokens"]) == (
        _PROMPT_TOKENS,
        _COMPLETION_TOKENS,
        _PROMPT_TOKENS + _COMPLETION_TOKENS,
    ), rows
    assert float(str(rows[0]["spend"])) == pytest.approx(
        _PROMPT_TOKENS * _INPUT_RATE + _COMPLETION_TOKENS * _OUTPUT_RATE
    ), rows
