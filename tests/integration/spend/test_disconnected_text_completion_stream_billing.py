"""A caller who leaves a text completion stream before its first chunk still gets a spend row.

With `stream_ttft_timeout` on the deployment the router reads the stream's first chunk itself to time
it, so the proxy is handed a stream that already holds provider output. The caller never took that
output, and the request must be logged as the client disconnect it was, as it is without the setting.
"""

import json
import threading
from hashlib import sha256
from typing import Final
from uuid import uuid4

import httpx2 as httpx
import pytest
from integration._support.client import Gateway, eventually
from integration._support.database import read_rows
from integration._support.wire import Reply, Request, wire_server
from pydantic import JsonValue

INPUT_RATE: Final = 0.001
OUTPUT_RATE: Final = 0.002


def _text_chunk(text: str) -> bytes:
    payload: Final = {
        "id": "cmpl-left-early",
        "object": "text_completion",
        "created": 1,
        "model": "gpt-3.5-turbo-instruct",
        "choices": [{"index": 0, "text": text, "finish_reason": None}],
    }
    return f"data: {json.dumps(payload, separators=(',', ':'))}\n\n".encode()


def _follow_up_completion() -> bytes:
    payload: Final = {
        "id": f"cmpl-follow-up-{uuid4().hex}",
        "object": "text_completion",
        "created": 1,
        "model": "gpt-3.5-turbo-instruct",
        "choices": [{"index": 0, "text": "done", "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 3, "completion_tokens": 1, "total_tokens": 4},
    }
    return json.dumps(payload).encode()


def _rows_for_key(key: str) -> list[dict[str, JsonValue]]:
    return read_rows(
        'SELECT status, prompt_tokens, completion_tokens FROM "LiteLLM_SpendLogs" WHERE api_key=%s ORDER BY "startTime"',
        (sha256(key.encode()).hexdigest(),),
    )


@pytest.mark.parametrize(
    "deployment_settings",
    [
        pytest.param({"stream_ttft_timeout": 30}, id="stream_ttft_timeout"),
        pytest.param({}, id="no_first_output_deadline"),
    ],
)
@pytest.mark.timeout(180)
def test_a_text_completion_stream_left_before_its_first_chunk_writes_one_failure_spend_row(
    gateway: Gateway, deployment_settings: dict[str, JsonValue]
) -> None:
    caller_left: Final = threading.Event()

    def respond(request: Request) -> Reply:
        if request.target == "/v1/models":
            return Reply(body=json.dumps({"object": "list", "data": []}).encode())
        assert request.target.endswith("/completions"), request.target
        if not json.loads(request.body).get("stream"):
            return Reply(body=_follow_up_completion())
        return Reply(
            content_type="text/event-stream",
            chunks=(_text_chunk("first"), _text_chunk("second"), _text_chunk("third"), b"data: [DONE]\n\n"),
            gate_before_first=caller_left,
            pause_between_chunks=1.0,
        )

    with wire_server(respond) as wire, gateway.scenario() as scenario:
        model: Final = scenario.model(
            model="text-completion-openai/gpt-3.5-turbo-instruct",
            api_base=f"{wire.url}/v1",
            input_cost_per_token=INPUT_RATE,
            output_cost_per_token=OUTPUT_RATE,
            **deployment_settings,
        )
        key: Final = scenario.key(models=[model])
        try:
            with (
                pytest.raises(httpx.ReadTimeout),
                gateway.client.stream(
                    "POST",
                    "/v1/completions",
                    json={"model": model, "prompt": "left before the first chunk", "stream": True, "max_tokens": 16},
                    headers={"Authorization": f"Bearer {key}"},
                    timeout=httpx.Timeout(15, read=1.0),
                ) as response,
            ):
                _ = next(line for line in response.iter_lines() if line.startswith("data:"))
        finally:
            caller_left.set()

        _ = eventually(wire.open_connections, lambda still_open: still_open == 0, seconds=30)
        follow_up: Final = gateway.request(
            "POST", "/v1/completions", {"model": model, "prompt": "sent after the stream closed"}, key=key
        )
        assert follow_up.status_code == 200, follow_up.text

        rows: Final = eventually(
            lambda: _rows_for_key(key), lambda values: values[-1:] and values[-1]["status"] == "success", seconds=70
        )
        assert [row["status"] for row in rows] == ["failure", "success"], (
            "a caller who left before the first chunk must get exactly one failure spend row "
            f"by the time a later request is logged, got {rows}"
        )
        assert int(str(rows[0]["prompt_tokens"])) > 0, rows
        assert rows[0]["completion_tokens"] == 0, rows
