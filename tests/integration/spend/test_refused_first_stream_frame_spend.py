"""A provider that answers 200 and opens its stream with an error did not lose its caller.

The proxy turns that first error frame into a JSON error response and closes the stream itself.
The caller is still there and read the provider's error, so the request must not be logged or
charged as a caller who left before the first chunk.
"""

import json
from hashlib import sha256
from typing import Final

from integration._support.client import Gateway, eventually
from integration._support.database import read_rows
from integration._support.wire import Reply, Request, wire_server
from pydantic import JsonValue

INPUT_RATE: Final = 0.001
OUTPUT_RATE: Final = 0.002
QUOTA_ERROR: Final = {"error": {"code": 429, "message": "quota used up", "status": "RESOURCE_EXHAUSTED"}}
REFUSED_PROMPT: Final = "refuse this stream"


def _frame(payload: dict[str, JsonValue]) -> bytes:
    return f"data: {json.dumps(payload)}\n\n".encode()


def _answered_frames() -> tuple[bytes, ...]:
    return (
        _frame({"candidates": [{"content": {"parts": [{"text": "answered"}], "role": "model"}, "index": 0}]}),
        _frame(
            {
                "candidates": [{"content": {"parts": [], "role": "model"}, "finishReason": "STOP", "index": 0}],
                "usageMetadata": {"promptTokenCount": 3, "candidatesTokenCount": 1, "totalTokenCount": 4},
            }
        ),
    )


def _respond(request: Request) -> Reply:
    assert ":streamGenerateContent" in request.target, request.target
    refused: Final = REFUSED_PROMPT in request.body.decode()
    return Reply(content_type="text/event-stream", chunks=(_frame(QUOTA_ERROR),) if refused else _answered_frames())


def _statuses_for_key(key: str) -> list[JsonValue]:
    rows: Final = read_rows(
        'SELECT status FROM "LiteLLM_SpendLogs" WHERE api_key=%s ORDER BY "startTime"',
        (sha256(key.encode()).hexdigest(),),
    )
    return [row["status"] for row in rows]


def _stream_generate_content(gateway: Gateway, model: str, key: str, prompt: str) -> tuple[int, str]:
    response: Final = gateway.request(
        "POST",
        f"/v1beta/models/{model}:streamGenerateContent?alt=sse",
        {"contents": [{"role": "user", "parts": [{"text": prompt}]}]},
        key=key,
    )
    return response.status_code, response.text


def test_a_gemini_stream_that_opens_with_an_error_is_not_logged_as_a_caller_who_left(gateway: Gateway) -> None:
    with wire_server(_respond) as wire, gateway.scenario() as scenario:
        model: Final = scenario.model(
            model="gemini/gemini-2.5-flash",
            api_base=wire.url,
            input_cost_per_token=INPUT_RATE,
            output_cost_per_token=OUTPUT_RATE,
        )
        key: Final = scenario.key(models=[model])

        refused_status, refused_body = _stream_generate_content(gateway, model, key, REFUSED_PROMPT)
        assert refused_status == 429, refused_body
        assert json.loads(refused_body) == QUOTA_ERROR, "the caller must read the provider's own error"

        answered_status, answered_body = _stream_generate_content(gateway, model, key, "answer this stream")
        assert answered_status == 200, answered_body

        statuses: Final = eventually(lambda: _statuses_for_key(key), lambda values: values[-1:] == ["success"], seconds=70)
        assert statuses == ["success"], (
            "the refused stream's caller never left, so by the time the later request is logged "
            f"it must have no client-disconnect failure row, got {statuses}"
        )
