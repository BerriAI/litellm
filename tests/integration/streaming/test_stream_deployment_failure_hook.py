import json
from collections.abc import Iterator
from pathlib import Path
from typing import Final

import pytest
import yaml
from integration._support.client import (
    JSON_OBJECT,
    Gateway,
    eventually,
    gateway_from_environment,
    list_value,
    object_value,
)
from integration._support.process import owned_proxy
from integration._support.wire import Reply, Request, Wire, wire_server
from pydantic import JsonValue

_PARTIAL: Final = "Partial answer before the provider error"
_ERROR: Final = "scripted mid-stream failure"
_PRIMARY: Final = "primary"
_SECONDARY: Final = "secondary"
_CONTINUE: Final = "Continue after the first stream fails"
_CONTINUATION: Final = "Partial continuation from the fallback"
_UNFINISHED: Final = "End without a finish reason"
_FINISHED: Final = "End with a finish reason"
_CAPTURE: Final = """
import os

import httpx

from litellm.integrations.custom_logger import CustomLogger


class Capture(CustomLogger):
    async def async_post_call_failure_deployment_hook(self, request_data, exception, call_type, fallback_depth=None):
        async with httpx.AsyncClient(trust_env=False) as client:
            response = await client.post(os.environ["DEPLOYMENT_HOOK_SINK"], json={
                "deployment": request_data["model_info"]["id"],
                "messages": request_data["messages"],
                "exception": type(exception).__name__,
                "depth": fallback_depth,
                "call_type": call_type,
            })
            response.raise_for_status()


capture = Capture()
"""


def _frame(body: dict[str, JsonValue]) -> bytes:
    return b"data: " + json.dumps(body).encode() + b"\n\n"


def _provider(request: Request) -> Reply:
    if request.method != "POST":
        return Reply(body=b'{"object": "list", "data": []}')
    body: Final = JSON_OBJECT.validate_json(request.body)
    model: Final = body["model"]
    continuation: Final = any(
        object_value(message).get("content") == _CONTINUE for message in list_value(body["messages"])
    )
    if model == _PRIMARY and not continuation:
        return Reply(status=429, body=b'{"error": {"message": "scripted rate limit", "type": "rate_limit_error"}}')
    assert model in (_PRIMARY, _SECONDARY), model
    content: Final = _CONTINUATION if continuation and model == _SECONDARY else _PARTIAL
    ending: Final = object_value(list_value(body["messages"])[0]).get("content")
    tail: Final = (
        ()
        if ending == _UNFINISHED
        else (
            _frame(
                {
                    "id": "chatcmpl-synthetic",
                    "object": "chat.completion.chunk",
                    "created": 1,
                    "model": model,
                    "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                }
            ),
            b"data: [DONE]\n\n",
        )
        if ending == _FINISHED
        else (_frame({"error": {"message": _ERROR, "type": "server_error", "code": "500"}}),)
    )
    return Reply(
        content_type="text/event-stream",
        chunks=(
            _frame(
                {
                    "id": "chatcmpl-synthetic",
                    "object": "chat.completion.chunk",
                    "created": 1,
                    "model": model,
                    "choices": [{"index": 0, "delta": {"role": "assistant", "content": content}}],
                }
            ),
            *tail,
        ),
    )


def _accept(_request: Request) -> Reply:
    return Reply()


@pytest.fixture(scope="module")
def hook_proxy(tmp_path_factory: pytest.TempPathFactory) -> Iterator[tuple[Gateway, Wire, Wire]]:
    directory: Final = tmp_path_factory.mktemp("stream-deployment-failure-hook")
    (directory / "deployment_hook.py").write_text(_CAPTURE)
    base: Final = JSON_OBJECT.validate_python(yaml.safe_load(Path("tests/integration/proxy_config.yaml").read_text()))
    config: Final = directory / "deployment-hook.yaml"
    with wire_server(_provider) as upstream, wire_server(_accept) as sink, gateway_from_environment() as shared:
        config.write_text(
            yaml.safe_dump(
                {
                    **base,
                    "model_list": [
                        {
                            "model_name": group,
                            "model_info": {"id": group, "supports_assistant_prefill": True},
                            "litellm_params": {
                                "model": f"openai/{group}",
                                "api_base": upstream.url + "/v1",
                                "api_key": "synthetic-local-only",
                                "max_retries": 0,
                            },
                        }
                        for group in (_PRIMARY, _SECONDARY)
                    ],
                    "litellm_settings": {
                        **object_value(base["litellm_settings"]),
                        "callbacks": ["deployment_hook.capture"],
                    },
                    "router_settings": {
                        **object_value(base["router_settings"]),
                        "fallbacks": [{_PRIMARY: [_SECONDARY]}],
                        "num_retries": 0,
                        "disable_cooldowns": True,
                        "enable_mid_stream_fallback_continuation": True,
                    },
                }
            )
        )
        with owned_proxy(
            shared,
            directory,
            {"DEPLOYMENT_HOOK_SINK": sink.url, "STORE_MODEL_IN_DB": "False"},
            config=config,
            workers=2,
        ) as proxy:
            yield proxy, upstream, sink


@pytest.mark.parametrize("group", [_PRIMARY, _SECONDARY], ids=["fallback-stream", "direct-stream"])
def test_deployment_hook_reports_a_post_content_stream_failure_once(
    hook_proxy: tuple[Gateway, Wire, Wire], group: str
) -> None:
    proxy, upstream, sink = hook_proxy
    messages: Final = [{"role": "user", "content": f"Stream an answer for {group}"}]
    response: Final = proxy.request(
        "POST", "/v1/chat/completions", {"model": group, "messages": messages, "stream": True}
    )
    assert response.status_code == 200, response.text
    assert 0 <= response.text.find(_PARTIAL) < response.text.find(_ERROR), response.text
    calls: Final = tuple(
        body["model"]
        for request in upstream.drain()
        if request.target.endswith("/chat/completions")
        and (body := JSON_OBJECT.validate_json(request.body))["messages"] == messages
    )
    assert calls == ((_PRIMARY, _SECONDARY) if group == _PRIMARY else (_SECONDARY,)), calls

    observed: Final[list[dict[str, JsonValue]]] = []

    def failure_records() -> tuple[dict[str, JsonValue], ...]:
        observed.extend(
            record
            for request in sink.drain()
            if (record := JSON_OBJECT.validate_json(request.body))["messages"] == messages
        )
        return tuple(observed)

    failures: Final = eventually(
        failure_records,
        lambda records: any(record["deployment"] == _SECONDARY for record in records),
        return_last_on_timeout=True,
    )
    expected: Final = (
        (
            {"deployment": _PRIMARY, "exception": "RateLimitError", "depth": None},
            {"deployment": _SECONDARY, "exception": "APIConnectionError", "depth": 1},
        )
        if group == _PRIMARY
        else ({"deployment": _SECONDARY, "exception": "APIConnectionError", "depth": None},)
    )
    assert failures == tuple({**record, "messages": messages, "call_type": "acompletion"} for record in expected)


def test_each_failed_stream_in_a_continuation_reports_its_deployment(
    hook_proxy: tuple[Gateway, Wire, Wire],
) -> None:
    proxy, upstream, sink = hook_proxy
    messages: Final = [{"role": "user", "content": _CONTINUE}]
    response: Final = proxy.request(
        "POST", "/v1/chat/completions", {"model": _PRIMARY, "messages": messages, "stream": True}
    )
    assert response.status_code == 200, response.text
    assert 0 <= response.text.find(_PARTIAL) < response.text.find(_CONTINUATION) < response.text.find(_ERROR), (
        response.text
    )
    calls: Final = tuple(
        JSON_OBJECT.validate_json(request.body)["model"]
        for request in upstream.drain()
        if request.target.endswith("/chat/completions")
    )
    assert calls == (_PRIMARY, _SECONDARY), calls
    assert tuple(JSON_OBJECT.validate_json(request.body) for request in sink.drain()) == (
        {
            "deployment": _PRIMARY,
            "exception": "APIConnectionError",
            "depth": None,
            "messages": messages,
            "call_type": "acompletion",
        },
        {
            "deployment": _SECONDARY,
            "exception": "APIConnectionError",
            "depth": 1,
            "messages": [*messages, {"role": "assistant", "content": _PARTIAL, "prefix": True}],
            "call_type": "acompletion",
        },
    )


@pytest.mark.parametrize(
    ("prompt", "failed"), [(_UNFINISHED, True), (_FINISHED, False)], ids=["unfinished", "finished"]
)
def test_deployment_hook_distinguishes_unfinished_and_finished_streams(
    hook_proxy: tuple[Gateway, Wire, Wire], prompt: str, failed: bool
) -> None:
    proxy, upstream, sink = hook_proxy
    messages: Final = [{"role": "user", "content": prompt}]
    response: Final = proxy.request(
        "POST", "/v1/chat/completions", {"model": _SECONDARY, "messages": messages, "stream": True}
    )
    assert response.status_code == 200, response.text
    assert _PARTIAL in response.text, response.text
    assert ('"error":' in response.text) is failed, response.text
    assert ('"finish_reason":"stop"' in response.text) is not failed, response.text
    assert tuple(
        JSON_OBJECT.validate_json(request.body)["messages"]
        for request in upstream.drain()
        if request.target.endswith("/chat/completions")
    ) == (messages,)
    expected: Final = (
        (
            {
                "deployment": _SECONDARY,
                "exception": "APIConnectionError",
                "depth": None,
                "messages": messages,
                "call_type": "acompletion",
            },
        )
        if failed
        else ()
    )
    assert tuple(JSON_OBJECT.validate_json(request.body) for request in sink.drain()) == expected
