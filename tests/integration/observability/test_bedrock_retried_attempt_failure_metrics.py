from __future__ import annotations

import json
import re
import threading
import uuid
from collections import Counter
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final
from urllib.parse import unquote

import httpx
import pytest
import yaml

from tests.integration._support.client import Gateway, eventually, gateway_from_environment
from tests.integration._support.process import owned_proxy
from tests.integration._support.prometheus_series import Sample, scrape
from tests.integration._support.wire import Reply, Request, Wire, wire_server

_BEDROCK_MODEL: Final = "us.anthropic.claude-sonnet-5-6"
_CHAT_GROUP: Final = "retried-bedrock-chat"
_MESSAGES_GROUP: Final = "retried-bedrock-messages"
_THROTTLED_ATTEMPTS: Final = 2
_NUM_RETRIES: Final = 3
_THROTTLED: Final = Reply(status=429, body=b'{"message": "Too many requests, please wait before trying again."}')
_MARKER: Final = re.compile(r"marker-([0-9a-f]{32})")
_FAILURES: Final = "litellm_deployment_failure_responses_total"
_TOTAL: Final = "litellm_deployment_total_requests_total"
_SUCCESSES: Final = "litellm_deployment_success_responses_total"
_PROXY_FAILURES: Final = "litellm_proxy_failed_requests_metric_total"


@dataclass(frozen=True, slots=True)
class _Rig:
    gateway: Gateway
    upstream: Wire


def _converse_answer() -> bytes:
    return json.dumps(
        {
            "output": {"message": {"role": "assistant", "content": [{"text": "recovered"}]}},
            "stopReason": "end_turn",
            "usage": {"inputTokens": 3, "outputTokens": 1, "totalTokens": 4},
            "metrics": {"latencyMs": 5},
        }
    ).encode()


def _invoke_answer() -> bytes:
    return json.dumps(
        {
            "id": f"msg_{uuid.uuid4().hex}",
            "type": "message",
            "role": "assistant",
            "model": _BEDROCK_MODEL,
            "content": [{"type": "text", "text": "recovered"}],
            "stop_reason": "end_turn",
            "usage": {"input_tokens": 3, "output_tokens": 1},
        }
    ).encode()


class _ThrottleFirstAttempts:
    def __init__(self) -> None:
        self._lock: Final = threading.Lock()
        self._seen: Final[Counter[str]] = Counter()  # mutable-ok: attempts per request, read under the lock

    def __call__(self, request: Request) -> Reply:
        found: Final = _MARKER.search(request.body.decode(errors="replace"))
        assert found is not None, request.body[:300]
        with self._lock:
            self._seen[found.group(1)] += 1
            attempt: Final = self._seen[found.group(1)]
        if attempt <= _THROTTLED_ATTEMPTS:
            return _THROTTLED
        target: Final = unquote(request.target)
        if target.endswith("/converse"):
            return Reply(body=_converse_answer())
        assert target.endswith("/invoke"), target
        return Reply(body=_invoke_answer())


def _config(directory: Path, upstream: Wire) -> Path:
    configuration: Final = yaml.safe_load(Path("tests/integration/proxy_config.yaml").read_text())
    params: Final = {"api_base": upstream.url, "api_key": "synthetic-bedrock-bearer", "aws_region_name": "us-east-1"}
    configuration["model_list"] = [
        {"model_name": _CHAT_GROUP, "litellm_params": {"model": f"bedrock/converse/{_BEDROCK_MODEL}", **params}},
        {"model_name": _MESSAGES_GROUP, "litellm_params": {"model": f"bedrock/invoke/{_BEDROCK_MODEL}", **params}},
    ]
    configuration["litellm_settings"]["callbacks"] = ["prometheus"]
    configuration.setdefault("router_settings", {}).update(
        {"num_retries": _NUM_RETRIES, "retry_after": 0, "allowed_fails": 100}
    )
    path: Final = directory / "bedrock-retried-attempt-failure-metrics.yaml"
    path.write_text(yaml.safe_dump(configuration))
    return path


@pytest.fixture(scope="module")
def rig(tmp_path_factory: pytest.TempPathFactory) -> Iterator[_Rig]:
    directory: Final = tmp_path_factory.mktemp("bedrock-retried-attempt-failure-metrics")
    samples: Final = directory / "prometheus-multiproc"
    samples.mkdir()
    with (
        wire_server(_ThrottleFirstAttempts()) as upstream,
        gateway_from_environment() as shared,
        owned_proxy(
            shared,
            directory,
            {"PROMETHEUS_MULTIPROC_DIR": str(samples)},
            config=_config(directory, upstream),
            workers=2,
        ) as owned,
    ):
        yield _Rig(owned, upstream)


def _total(samples: Sequence[Sample], name: str, group: str, **labels: str) -> float:
    return sum(
        sample.value
        for sample in samples
        if sample.name == name
        and sample.labels.get("requested_model") == group
        and all(sample.labels.get(key) == value for key, value in labels.items())
    )


def _send(rig: _Rig, route: str, group: str, marker: str) -> httpx.Response:
    body: Final[Mapping[str, object]] = {
        "model": group,
        "max_tokens": 16,
        "messages": [{"role": "user", "content": f"retried attempt marker-{marker}"}],
    }
    return rig.gateway.request("POST", route, body)  # pyright: ignore[reportArgumentType]  # a JSON request body


@pytest.mark.parametrize(
    ("route", "group", "path_suffix"),
    (
        pytest.param("/v1/chat/completions", _CHAT_GROUP, "/converse", id="chat-converse"),
        pytest.param("/v1/messages", _MESSAGES_GROUP, "/invoke", id="messages-invoke"),
    ),
)
def test_every_throttled_attempt_the_router_retries_is_counted_as_a_deployment_failure(
    rig: _Rig, route: str, group: str, path_suffix: str
) -> None:
    rig.upstream.drain()
    marker: Final = uuid.uuid4().hex
    response: Final = _send(rig, route, group, marker)

    assert response.status_code == 200, response.text[:500]
    assert response.headers.get("x-litellm-attempted-retries") == str(_THROTTLED_ATTEMPTS)
    attempts: Final = tuple(
        unquote(request.target) for request in rig.upstream.drain() if marker in request.body.decode(errors="replace")
    )
    assert len(attempts) == _THROTTLED_ATTEMPTS + 1, attempts
    assert all(target.endswith(path_suffix) for target in attempts), attempts

    samples: Final = eventually(
        lambda: scrape(rig.gateway),
        lambda read: _total(read, _SUCCESSES, group) >= 1 and _total(read, _FAILURES, group) >= _THROTTLED_ATTEMPTS,
        seconds=30,
        return_last_on_timeout=True,
    )
    assert _total(samples, _SUCCESSES, group) == 1
    assert _total(samples, _FAILURES, group, exception_status="429") == _THROTTLED_ATTEMPTS
    assert _total(samples, _FAILURES, group) == _THROTTLED_ATTEMPTS
    assert _total(samples, _TOTAL, group) == len(attempts)
    assert _total(samples, _PROXY_FAILURES, group) == 0
