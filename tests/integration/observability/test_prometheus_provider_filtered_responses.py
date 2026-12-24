from __future__ import annotations

import json
import uuid
from collections.abc import Iterator, Mapping
from types import MappingProxyType
from typing import Final

import pytest
from pydantic import JsonValue

from tests.integration._support.client import Gateway, eventually, gateway_from_environment
from tests.integration._support.process import owned_proxy
from tests.integration._support.prometheus_series import REQUESTS, Sample, scrape, series_cap_config
from tests.integration._support.vertex import service_account_json
from tests.integration._support.wire import Reply, Request, Wire, wire_server

_FILTERED: Final = "litellm_provider_filtered_responses_total"
_VERTEX_PROJECT: Final = "scripted-vertex-project"
_USAGE: Final[Mapping[str, JsonValue]] = MappingProxyType({"promptTokenCount": 9, "totalTokenCount": 9})
_PARTIAL: Final[Mapping[str, JsonValue]] = MappingProxyType(
    {"candidates": [{"content": {"role": "model", "parts": [{"text": "Waves fold"}]}, "index": 0}]}
)
_ENDINGS: Final[Mapping[str, Mapping[str, JsonValue]]] = MappingProxyType(
    {
        "prompt-blocked": {"promptFeedback": {"blockReason": "PROHIBITED_CONTENT"}},
        "candidate-flagged": {"candidates": [{"finishReason": "SAFETY", "index": 0}]},
        "answered": {
            "candidates": [
                {"content": {"role": "model", "parts": [{"text": " light."}]}, "finishReason": "STOP", "index": 0}
            ]
        },
    }
)


def _respond(request: Request) -> Reply:
    if request.target == "/_oauth/token":
        return Reply(
            body=json.dumps({"access_token": "scripted-token", "token_type": "Bearer", "expires_in": 3600}).encode()
        )
    ending: Final = next(name for name in _ENDINGS if name.encode() in request.body)
    final: Final = {**_ENDINGS[ending], "usageMetadata": dict(_USAGE)}
    if "streamGenerateContent" not in request.target:
        return Reply(body=json.dumps(final).encode())
    frames: Final = (final,) if ending == "prompt-blocked" else (dict(_PARTIAL), final)
    return Reply(
        content_type="text/event-stream",
        chunks=tuple(f"data: {json.dumps(frame)}\n\n".encode() for frame in frames),
    )


@pytest.fixture(scope="module")
def upstream() -> Iterator[Wire]:
    with wire_server(_respond) as wire:
        yield wire


@pytest.fixture(scope="module")
def gateway(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Gateway]:
    directory: Final = tmp_path_factory.mktemp("prometheus-provider-filtered")
    samples: Final = directory / "prometheus-multiproc"
    samples.mkdir()
    with (
        gateway_from_environment() as shared,
        owned_proxy(
            shared,
            directory,
            {"PROMETHEUS_MULTIPROC_DIR": str(samples)},
            config=series_cap_config(directory, {}),
            workers=2,
        ) as owned,
    ):
        yield owned


def _credentials(provider: str, upstream: Wire) -> Mapping[str, JsonValue]:
    if provider == "gemini":
        return {"api_key": "synthetic-gemini-key"}
    return {
        "api_key": None,
        "vertex_project": _VERTEX_PROJECT,
        "vertex_location": "us-central1",
        "vertex_credentials": service_account_json(_VERTEX_PROJECT, upstream.url),
    }


def _chat(prompt: str, stream: bool) -> Mapping[str, JsonValue]:
    return {"messages": [{"role": "user", "content": prompt}], "stream": stream}


def _call(route: str, model: str, prompt: str) -> tuple[str, Mapping[str, JsonValue]]:
    native: Final[Mapping[str, JsonValue]] = {"contents": [{"role": "user", "parts": [{"text": prompt}]}]}
    match route:
        case "chat" | "chat-stream":
            return "/v1/chat/completions", {"model": model, **_chat(prompt, route == "chat-stream")}
        case "messages" | "messages-stream":
            return "/v1/messages", {"model": model, "max_tokens": 64, **_chat(prompt, route == "messages-stream")}
        case "responses" | "responses-stream":
            return "/v1/responses", {"model": model, "input": prompt, "stream": route == "responses-stream"}
        case "generate-content":
            return f"/v1beta/models/{model}:generateContent", native
        case _:
            return f"/v1beta/models/{model}:streamGenerateContent?alt=sse", native


def _series(samples: tuple[Sample, ...], name: str, backend: str) -> Mapping[tuple[str | None, str | None], float]:
    return {
        (sample.labels.get("api_provider"), sample.labels.get("reason")): sample.value
        for sample in samples
        if sample.name == name and sample.labels.get("model") == backend
    }


@pytest.mark.parametrize("provider", ("gemini", "vertex_ai"))
@pytest.mark.parametrize(
    "route",
    (
        "chat",
        "chat-stream",
        "messages",
        "messages-stream",
        "responses",
        "responses-stream",
        "generate-content",
        "stream-generate-content",
    ),
)
def test_a_provider_filtered_200_is_counted_once_under_its_native_reason(
    gateway: Gateway, upstream: Wire, route: str, provider: str
) -> None:
    with gateway.scenario() as scenario:
        backends: Final = {ending: f"gemini-3.8-flash-{uuid.uuid4().hex}" for ending in _ENDINGS}
        key: Final = scenario.key()
        credentials: Final = _credentials(provider, upstream)
        for ending, backend in backends.items():
            model = scenario.model(model=f"{provider}/{backend}", api_base=upstream.url, **credentials)
            path, body = _call(route, model, f"{ending} {uuid.uuid4().hex}")
            response = gateway.request("POST", path, body, key=key)
            assert response.status_code == 200, response.text
        samples: Final = eventually(
            lambda: scrape(gateway),
            lambda found: all(_requests(found, backend) == 1 for backend in backends.values()),
            seconds=30,
        )
        assert {ending: _series(samples, _FILTERED, backend) for ending, backend in backends.items()} == {
            "prompt-blocked": {(provider, "PROHIBITED_CONTENT"): 1},
            "candidate-flagged": {(provider, "SAFETY"): 1},
            "answered": {},
        }


def _requests(samples: tuple[Sample, ...], backend: str) -> float:
    return sum(sample.value for sample in samples if sample.name == REQUESTS and sample.labels.get("model") == backend)
