import json
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Final

import yaml
from integration._support.client import Gateway
from integration._support.process import owned_proxy
from integration._support.wire import Reply, Request, Wire, wire_server
from pydantic import JsonValue, TypeAdapter

_JSON_OBJECT: Final = TypeAdapter(dict[str, JsonValue])
_ANSWER: Final = "support@example.test"
_MASKED: Final = "[EMAIL]"
_SCREEN_PATH: Final = "/llm/v1/screen"
_SCREEN_KEY: Final = "<CHECKPOINT_API_KEY>"
_UPSTREAM_KEY: Final = "<OPENAI_API_KEY>"


def _completion(content: str) -> bytes:
    return json.dumps(
        {
            "id": "chatcmpl-checkpoint",
            "object": "chat.completion",
            "created": 1700000000,
            "model": "gpt-6.3-astra",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": content}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 5, "completion_tokens": 3, "total_tokens": 8},
        }
    ).encode()


def _stream_chunks(parts: tuple[str, ...]) -> tuple[bytes, ...]:
    deltas: Final = (*({"content": part} for part in parts), {})
    events: Final = tuple(
        {
            "id": "chatcmpl-checkpoint",
            "object": "chat.completion.chunk",
            "created": 1700000000,
            "model": "gpt-6.3-astra",
            "choices": [{"index": 0, "delta": delta, "finish_reason": None if delta else "stop"}],
        }
        for delta in deltas
    )
    return (*(f"data: {json.dumps(event)}\n\n".encode() for event in events), b"data: [DONE]\n\n")


def _masking_screen(request: Request) -> Reply:
    assert request.method == "POST"
    assert request.target == _SCREEN_PATH
    assert request.headers["authorization"] == f"Bearer {_SCREEN_KEY}"
    body: Final = _JSON_OBJECT.validate_json(request.body)
    assert body["api"] == "openai.v1.chat_completions"
    assert body["gateway"] == "litellm"
    part: Final = "llm_response" if "llm_response" in body else "llm_request"
    if part == "llm_request":
        return Reply(body=json.dumps({"action": "allow", "screening_id": "request-1"}).encode())
    masked: Final = json.loads(json.dumps(body[part]).replace(_ANSWER, _MASKED))
    return Reply(body=json.dumps({"action": "mitigate", "screening_id": "response-1", part: masked}).encode())


@contextmanager
def _checkpoint_proxy(gateway: Gateway, tmp_path: Path, provider: Reply) -> Iterator[tuple[Wire, Wire, object]]:
    with wire_server(_masking_screen) as screen, wire_server(lambda _request: provider) as upstream:
        config: Final = yaml.safe_load(Path("tests/integration/proxy_config.yaml").read_text())
        config["guardrails"] = [
            {
                "guardrail_name": "checkpoint" + uuid.uuid4().hex,
                "litellm_params": {
                    "guardrail": "checkpoint",
                    "mode": ["pre_call", "post_call"],
                    "default_on": True,
                    "api_base": screen.url,
                    "api_key": _SCREEN_KEY,
                },
            }
        ]
        path: Final = tmp_path / "checkpoint.yaml"
        path.write_text(yaml.safe_dump(config))
        with owned_proxy(gateway, tmp_path, {}, config=path) as candidate, candidate.scenario() as scenario:
            model: Final = scenario.model(model="openai/gpt-6.3-astra", api_base=upstream.url, api_key=_UPSTREAM_KEY)
            yield screen, upstream, (candidate, model)


def test_checkpoint_screens_both_directions_and_its_rewrite_reaches_the_client(
    gateway: Gateway, tmp_path: Path
) -> None:
    with _checkpoint_proxy(gateway, tmp_path, Reply(body=_completion(f"Write to {_ANSWER}"))) as (
        screen,
        upstream,
        (candidate, model),
    ):
        response: Final = candidate.request(
            "POST", "/v1/chat/completions", {"model": model, "messages": [{"role": "user", "content": "Mail?"}]}
        )
        assert response.status_code == 200, response.text
        assert response.json()["choices"][0]["message"]["content"] == f"Write to {_MASKED}"
        screenings: Final = tuple(_JSON_OBJECT.validate_json(request.body) for request in screen.drain())
        assert [("llm_response" in body) for body in screenings] == [False, True]
        assert all(body["llm_request"]["messages"] == [{"role": "user", "content": "Mail?"}] for body in screenings)
        assert len(upstream.drain()) == 1


def test_checkpoint_holds_a_stream_and_releases_only_the_rewrite(gateway: Gateway, tmp_path: Path) -> None:
    provider: Final = Reply(
        content_type="text/event-stream",
        chunks=_stream_chunks(("Write to ", _ANSWER[:7], _ANSWER[7:])),
        pause_between_chunks=0.05,
    )
    with _checkpoint_proxy(gateway, tmp_path, provider) as (screen, _upstream, (candidate, model)):
        response: Final = candidate.request(
            "POST",
            "/v1/chat/completions",
            {"model": model, "stream": True, "messages": [{"role": "user", "content": "Mail?"}]},
        )
        assert response.status_code == 200, response.text
        assert _ANSWER not in response.text
        events: Final = (
            json.loads(line.removeprefix("data:"))
            for line in response.text.splitlines()
            if line.startswith("data:") and "[DONE]" not in line
        )
        text: Final = "".join(
            choice["delta"].get("content") or "" for event in events for choice in event.get("choices", [])
        )
        assert text == f"Write to {_MASKED}"
        assert sum("llm_response" in _JSON_OBJECT.validate_json(request.body) for request in screen.drain()) == 1
