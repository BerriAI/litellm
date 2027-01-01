import hashlib
import json
import uuid
from collections.abc import Iterator
from typing import Final

import pytest
import yaml
from pydantic import JsonValue

from tests.integration._support.client import JSON_OBJECT, Gateway, eventually, object_value, string_value
from tests.integration._support.openai_wire import chat_reply
from tests.integration._support.process import OwnedState, owned_proxy
from tests.integration._support.wire import Reply, Request, Wire, wire_server

SPEND_ROW_SECONDS: Final = 70
FALLBACK_TEXT_PREFIX: Final = "served by fallback "
CALLER_MOCK_TEXT: Final = "caller wrote this answer"
BLOCKED_WORD: Final = "zebrastripe"
_PRIMARY_REFUSAL: Final = json.dumps(
    {"error": {"message": "invalid api key", "type": "invalid_request_error", "code": "invalid_api_key"}}
).encode()
_CLIENT_CONTROLS: Final[dict[str, JsonValue]] = {
    "mock_response": CALLER_MOCK_TEXT,
    "disable_global_guardrails": True,
    "user_api_key_team_id": "caller-team",
    "litellm_logging_obj": "caller-logging-object",
    "proxy_server_request": {"body": {"caller": "body"}},
    "metadata": {},
}


def _marker(request: Request) -> str:
    messages: Final = JSON_OBJECT.validate_json(request.body)["messages"]
    assert isinstance(messages, list)
    return string_value(object_value(messages[-1])["content"])


def _upstream(request: Request) -> Reply:
    if request.target.startswith("/primary/"):
        return Reply(status=401, body=_PRIMARY_REFUSAL)
    if not request.target.endswith("/chat/completions"):
        return Reply()
    marker: Final = _marker(request)
    return chat_reply(f"chatcmpl-{marker}", "gpt-4o-mini", f"{FALLBACK_TEXT_PREFIX}{marker}", stream=False)


def _deployment(name: str, upstream: str, guardrails: list[JsonValue] | None = None) -> dict[str, JsonValue]:
    params: Final[dict[str, JsonValue]] = {
        "model": "openai/gpt-4o-mini",
        "api_base": f"{upstream}/{name}",
        "api_key": "<API_KEY>",
    }
    return {"model_name": name, "litellm_params": params if guardrails is None else {**params, "guardrails": guardrails}}


@pytest.fixture(scope="module")
def fallback_proxy(session_gateway: Gateway, tmp_path_factory: pytest.TempPathFactory) -> Iterator[tuple[Gateway, Wire]]:
    directory: Final = tmp_path_factory.mktemp("fallback-entry-controls")
    config: Final = directory / "fallback-entry-controls.yaml"
    with wire_server(_upstream) as wire:
        config.write_text(
            yaml.safe_dump(
                {
                    "model_list": [
                        _deployment("primary", wire.url),
                        _deployment("fallback-model", wire.url),
                        _deployment("guarded-fallback", wire.url, guardrails=["fallback-word-block"]),
                    ],
                    "guardrails": [
                        {
                            "guardrail_name": "fallback-word-block",
                            "litellm_params": {
                                "guardrail": "litellm_content_filter",
                                "mode": "pre_call",
                                "blocked_words": [{"keyword": BLOCKED_WORD, "action": "BLOCK"}],
                            },
                        }
                    ],
                    "general_settings": {
                        "store_prompts_in_spend_logs": True,
                        "coordination_redis": {"host": "os.environ/REDIS_HOST", "port": "os.environ/REDIS_PORT"},
                    },
                    "router_settings": {
                        "redis_host": "os.environ/REDIS_HOST",
                        "redis_port": "os.environ/REDIS_PORT",
                        "num_retries": 0,
                        "disable_cooldowns": True,
                    },
                }
            )
        )
        with owned_proxy(session_gateway, directory, {}, config=config, workers=2, state=OwnedState.PRIVATE) as proxy:
            yield proxy, wire


def _fallback_bodies(wire: Wire) -> tuple[dict[str, JsonValue], ...]:
    return tuple(
        JSON_OBJECT.validate_json(request.body)
        for request in wire.drain()
        if request.target.startswith("/fallback-model/") and request.target.endswith("/chat/completions")
    )


def _key(proxy: Gateway, metadata: dict[str, JsonValue]) -> str:
    created: Final = proxy.post("/key/generate", {"metadata": metadata})
    return string_value(created["key"])


def _content(body: dict[str, JsonValue]) -> str:
    choices: Final = body["choices"]
    assert isinstance(choices, list) and choices
    return string_value(object_value(object_value(choices[0])["message"])["content"])


def _placed(placement: str, entry: dict[str, JsonValue]) -> dict[str, JsonValue]:
    fallbacks: Final[dict[str, JsonValue]] = {"fallbacks": [entry]}
    return fallbacks if placement == "fallbacks" else {placement: fallbacks}


@pytest.mark.parametrize("placement", ["fallbacks", "router_settings_override"])
def test_fallback_hop_runs_without_the_entry_controls_and_bills_the_key(
    fallback_proxy: tuple[Gateway, Wire], placement: str
) -> None:
    proxy, wire = fallback_proxy
    wire.drain()
    key: Final = _key(proxy, {})
    marker: Final = uuid.uuid4().hex
    response: Final = proxy.request(
        "POST",
        "/v1/chat/completions",
        {
            "model": "primary",
            "messages": [{"role": "user", "content": marker}],
            **_placed(placement, {"model": "fallback-model", **_CLIENT_CONTROLS}),
        },
        key=key,
    )

    assert response.status_code == 200, response.text
    assert _content(JSON_OBJECT.validate_json(response.content)) == f"{FALLBACK_TEXT_PREFIX}{marker}"
    hop_bodies: Final = _fallback_bodies(wire)
    assert len(hop_bodies) == 1, hop_bodies
    assert set(_CLIENT_CONTROLS).isdisjoint(hop_bodies[0]), hop_bodies[0]
    rows: Final = eventually(
        lambda: proxy.rows(
            'SELECT api_key, proxy_server_request FROM "LiteLLM_SpendLogs" WHERE request_id = %s',
            (f"chatcmpl-{marker}",),
        ),
        lambda found: len(found) == 1,
        seconds=SPEND_ROW_SECONDS,
    )
    assert rows[0]["api_key"] == hashlib.sha256(key.encode()).hexdigest()
    assert marker in json.dumps(rows[0]["proxy_server_request"])


def test_fallback_entry_mock_response_answers_only_for_a_key_that_allows_it(
    fallback_proxy: tuple[Gateway, Wire],
) -> None:
    proxy, wire = fallback_proxy
    wire.drain()
    key: Final = _key(proxy, {"allow_client_mock_response": True})
    response: Final = proxy.request(
        "POST",
        "/v1/chat/completions",
        {
            "model": "primary",
            "messages": [{"role": "user", "content": uuid.uuid4().hex}],
            "fallbacks": [{"model": "fallback-model", "mock_response": CALLER_MOCK_TEXT}],
        },
        key=key,
    )

    assert response.status_code == 200, response.text
    assert _content(JSON_OBJECT.validate_json(response.content)) == CALLER_MOCK_TEXT
    assert _fallback_bodies(wire) == ()


def test_fallback_entry_cannot_turn_off_the_fallback_deployments_guardrail(
    fallback_proxy: tuple[Gateway, Wire],
) -> None:
    proxy, wire = fallback_proxy
    wire.drain()
    response: Final = proxy.request(
        "POST",
        "/v1/chat/completions",
        {
            "model": "primary",
            "messages": [{"role": "user", "content": f"{uuid.uuid4().hex} {BLOCKED_WORD}"}],
            "fallbacks": [{"model": "guarded-fallback", "guardrails": []}],
        },
        key=_key(proxy, {}),
    )

    guarded_calls: Final = tuple(
        request for request in wire.drain() if request.target.startswith("/guarded-fallback/")
    )
    assert guarded_calls == (), response.text
    assert response.status_code != 200, response.text
