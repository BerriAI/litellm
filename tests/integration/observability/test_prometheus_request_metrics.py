from __future__ import annotations

import json
import time
import uuid
from hashlib import sha256
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Final

import httpx
import pytest
import yaml
from litellm.constants import LITELLM_PROXY_MASTER_KEY_ALIAS
from litellm.types.integrations.prometheus import LATENCY_BUCKETS

from tests.integration._support.client import Gateway, eventually, gateway_from_environment, object_value
from tests.integration._support.process import owned_proxy
from tests.integration._support.prometheus_series import (
    FAILED_FALLBACKS,
    SUCCESSFUL_FALLBACKS,
    Sample,
    label_values,
    scrape,
)
from tests.integration._support.wire import Reply, Request, Wire, wire_server

_GOOD: Final = "prometheus-good-endpoint"
_LIMITED: Final = "prometheus-rate-limited-endpoint"
_FAILING: Final = "prometheus-failing-endpoint"
_LATENCY: Final = "prometheus-latency-endpoint"
_DECODE: Final = "prometheus-decode-endpoint"
_SINGLE_TOKEN: Final = "prometheus-single-token-endpoint"
_CUT_AFTER_ROLE: Final = "prometheus-cut-after-role-endpoint"
_STREAM_FALLBACK: Final = "prometheus-stream-fallback-endpoint"
_CUT: Final = "prometheus-cut-stream-endpoint"
_FINISHED: Final = "prometheus-finished-stream-endpoint"
_ABANDONED: Final = "prometheus-abandoned-stream-endpoint"
_CHAT: Final = "/chat/completions"
_OTHER_SURFACES: Final = ("/v1/messages", "/v1/responses")
_SURFACES: Final = MappingProxyType(
    {
        _CHAT: MappingProxyType({"messages": [{"role": "user", "content": "metrics"}]}),
        "/v1/messages": MappingProxyType({"messages": [{"role": "user", "content": "metrics"}], "max_tokens": 16}),
        "/v1/responses": MappingProxyType({"input": "metrics"}),
    }
)
_END_USER: Final = f"prometheus-end-user-{uuid.uuid4().hex}"
_STREAMED_TOKENS: Final = 5
_PAUSE_SECONDS: Final = 0.3
_CUT_AFTER_SECONDS: Final = 1.0


@dataclass(frozen=True, slots=True)
class _Rig:
    gateway: Gateway
    upstream: Wire


def _frame(delta: dict[str, str], finish_reason: str | None = None, usage: dict[str, int] | None = None) -> bytes:
    chunk: Final = {
        "id": "chatcmpl-streamed",
        "object": "chat.completion.chunk",
        "created": 1,
        "model": "gpt-4o-mini",
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
        **({} if usage is None else {"usage": usage}),
    }
    return f"data: {json.dumps(chunk)}\n\n".encode()


def _streamed(completion_tokens: int) -> Reply:
    usage: Final = {
        "prompt_tokens": 3,
        "completion_tokens": completion_tokens,
        "total_tokens": 3 + completion_tokens,
    }
    return Reply(
        content_type="text/event-stream",
        chunks=(
            _frame({"role": "assistant", "content": ""}),
            *(_frame({"content": "token "}) for _ in range(completion_tokens)),
            _frame({}, finish_reason="stop", usage=usage),
            b"data: [DONE]\n\n",
        ),
        pause_between_chunks=_PAUSE_SECONDS,
    )


def _cut_after_role() -> Reply:
    error: Final = {"error": {"message": "upstream overloaded", "type": "server_error", "code": "500"}}
    return Reply(
        content_type="text/event-stream",
        chunks=(_frame({"role": "assistant", "content": ""}), f"data: {json.dumps(error)}\n\n".encode()),
        pause_between_chunks=_CUT_AFTER_SECONDS,
    )


def _event(event: dict[str, object]) -> bytes:
    return f"event: {event['type']}\ndata: {json.dumps(event)}\n\n".encode()


def _responses_stream(model: str) -> Reply:
    response: Final = {"id": "resp_streamed", "object": "response", "created_at": 1, "model": model, "output": []}
    message: Final = {"id": "msg_streamed", "type": "message", "role": "assistant", "status": "completed"}
    text: Final = {"type": "output_text", "text": "token", "annotations": []}
    usage: Final = {"input_tokens": 3, "output_tokens": 1, "total_tokens": 4}
    done: Final = {**response, "status": "completed", "output": [{**message, "content": [text]}], "usage": usage}
    delta: Final = {"item_id": "msg_streamed", "output_index": 0, "content_index": 0, "delta": "token"}
    return Reply(
        content_type="text/event-stream",
        chunks=(
            _event(
                {"type": "response.created", "sequence_number": 0, "response": {**response, "status": "in_progress"}}
            ),
            _event({"type": "response.output_text.delta", "sequence_number": 1, **delta}),
            _event({"type": "response.completed", "sequence_number": 2, "response": done}),
        ),
        abort_after=2 if model == "cut" else None,
    )


def _respond(request: Request) -> Reply:
    body: Final = json.loads(request.body)
    if body.get("stream") and body["model"] == "cut-after-role":
        return _cut_after_role()
    if body["model"] == "429":
        return Reply(
            status=429,
            body=json.dumps({"error": {"message": "rate limited", "type": "rate_limit_error", "code": "429"}}).encode(),
        )
    if request.target.endswith("/responses"):
        return _responses_stream(body["model"])
    if body["model"] == "cut":
        return Reply(
            content_type="text/event-stream",
            chunks=(_frame({"role": "assistant", "content": "token "}), b"data: never sent\n\n"),
            abort_after=1,
        )
    if body.get("stream"):
        return _streamed(1 if body["model"] == "single-token" else _STREAMED_TOKENS)
    return Reply(
        body=json.dumps(
            {
                "id": f"chatcmpl-{uuid.uuid4().hex}",
                "object": "chat.completion",
                "created": 1,
                "model": "gpt-4o-mini",
                "choices": [
                    {"index": 0, "message": {"role": "assistant", "content": "metered"}, "finish_reason": "stop"}
                ],
                "usage": {"prompt_tokens": 3, "completion_tokens": 1, "total_tokens": 4},
            }
        ).encode()
    )


def _config(directory: Path, upstream: Wire) -> Path:
    configuration: Final = yaml.safe_load(Path("tests/integration/proxy_config.yaml").read_text())
    params: Final = {"api_key": "sk-fixture", "api_base": f"{upstream.url}/v1"}
    configuration["model_list"] = [
        *configuration["model_list"],
        *(
            {
                "model_name": name,
                "litellm_params": {
                    "model": "openai/gpt-4o-mini",
                    "input_cost_per_token": 0.001,
                    "output_cost_per_token": 0.002,
                    **params,
                },
            }
            for name in (_GOOD, _LATENCY)
        ),
        {"model_name": _CUT_AFTER_ROLE, "litellm_params": {"model": "openai/cut-after-role", **params}},
        {"model_name": _STREAM_FALLBACK, "litellm_params": {"model": "openai/gpt-4o-mini", **params}},
        {"model_name": _DECODE, "litellm_params": {"model": "openai/gpt-4o-mini", **params}},
        {"model_name": _SINGLE_TOKEN, "litellm_params": {"model": "openai/single-token", **params}},
        {"model_name": _LIMITED, "litellm_params": {"model": "openai/429", **params}},
        {"model_name": _CUT, "litellm_params": {"model": "openai/cut", **params}},
        {"model_name": _FINISHED, "litellm_params": {"model": "openai/gpt-4o-mini", **params}},
        {"model_name": _ABANDONED, "litellm_params": {"model": "openai/gpt-4o-mini", **params}},
        {"model_name": _FAILING, "litellm_params": {"model": "openai/429", **params}},
        *(
            {"model_name": f"{_CUT}{surface}", "litellm_params": {"model": "openai/cut", **params}}
            for surface in _OTHER_SURFACES
        ),
        *(
            {"model_name": f"{_FINISHED}{surface}", "litellm_params": {"model": "openai/gpt-4o-mini", **params}}
            for surface in _OTHER_SURFACES
        ),
    ]
    configuration["litellm_settings"]["callbacks"] = ["prometheus"]
    configuration["litellm_settings"]["disable_end_user_cost_tracking_prometheus_only"] = True
    configuration.setdefault("router_settings", {})["num_retries"] = 0
    configuration["router_settings"]["fallbacks"] = [{_CUT_AFTER_ROLE: [_STREAM_FALLBACK]}]
    path: Final = directory / "prometheus-request-metrics.yaml"
    path.write_text(yaml.safe_dump(configuration))
    return path


@pytest.fixture(scope="module")
def rig(tmp_path_factory: pytest.TempPathFactory) -> Iterator[_Rig]:
    directory: Final = tmp_path_factory.mktemp("prometheus-request-metrics")
    with (
        wire_server(_respond) as upstream,
        gateway_from_environment() as shared,
        owned_proxy(shared, directory, {}, config=_config(directory, upstream)) as owned,
    ):
        yield _Rig(owned, upstream)


def _ask(rig: _Rig, model: str, key: str | None = None, **extra: list[str] | str) -> httpx.Response:
    return rig.gateway.request(
        "POST",
        "/chat/completions",
        {"model": model, "messages": [{"role": "user", "content": f"metrics {uuid.uuid4().hex}"}], **extra},
        key=key,
    )


def _series(samples: Sequence[Sample], name: str, **labels: str) -> tuple[Sample, ...]:
    return tuple(
        sample
        for sample in samples
        if sample.name == name and all(sample.labels.get(label) == value for label, value in labels.items())
    )


def _until(rig: _Rig, name: str, **labels: str) -> tuple[Sample, ...]:
    return eventually(lambda: _series(scrape(rig.gateway), name, **labels), bool, seconds=30)


def test_a_rate_limited_call_counts_as_a_failed_and_a_429_total_request(rig: _Rig) -> None:
    response: Final = _ask(rig, _FAILING)
    assert response.status_code == 429, response.text
    assert len(rig.upstream.drain()) == 1
    failed: Final = _until(
        rig,
        "litellm_proxy_failed_requests_metric_total",
        api_key_alias="None",
        exception_class="Openai.RateLimitError",
        exception_status="429",
        hashed_api_key=LITELLM_PROXY_MASTER_KEY_ALIAS,
        requested_model=_FAILING,
        route="/chat/completions",
    )
    assert [sample.value for sample in failed] == [1.0]
    totals: Final = _until(
        rig,
        "litellm_proxy_total_requests_metric_total",
        hashed_api_key=LITELLM_PROXY_MASTER_KEY_ALIAS,
        requested_model=_FAILING,
        status_code="429",
    )
    assert [sample.value for sample in totals] == [1.0]


def test_a_good_call_exports_latency_histograms_on_the_shared_buckets_without_the_end_user(rig: _Rig) -> None:
    response: Final = _ask(rig, _LATENCY, user=_END_USER, tags=["teamB"])
    assert response.status_code == 200, response.text
    assert len(rig.upstream.drain()) == 1
    master: Final = {
        "api_key_alias": "None",
        "hashed_api_key": LITELLM_PROXY_MASTER_KEY_ALIAS,
        "requested_model": _LATENCY,
    }
    _until(rig, "litellm_request_total_latency_metric_bucket", le="0.005", **master)
    _until(rig, "litellm_llm_api_latency_metric_bucket", le="0.005", **master)
    for name in ("litellm_request_total_latency_metric_count", "litellm_llm_api_latency_metric_count"):
        assert [sample.value for sample in _until(rig, name, **master)] == [1.0], name
    samples: Final = scrape(rig.gateway)
    assert _END_USER not in label_values(samples)
    expected: Final = {str(bucket).replace("inf", "+Inf") for bucket in LATENCY_BUCKETS}
    for name in (
        "litellm_request_total_latency_metric_bucket",
        "litellm_llm_api_latency_metric_bucket",
        "litellm_overhead_latency_metric_bucket",
    ):
        assert {sample.labels["le"] for sample in _series(samples, name)} == expected, name


def _stream(rig: _Rig, model: str) -> float:
    body: Final = {
        "model": model,
        "messages": [{"role": "user", "content": f"metrics {uuid.uuid4().hex}"}],
        "stream": True,
    }
    with rig.gateway.client.stream(
        "POST", "/chat/completions", json=body, headers={"Authorization": f"Bearer {rig.gateway.key}"}
    ) as response:
        chunks: Final = response.iter_bytes()
        first_chunk: Final = next(chunks)
        first_chunk_at: Final = time.monotonic()
        later_chunks: Final = b"".join(chunks)
        ended_at: Final = time.monotonic()
    text: Final = (first_chunk + later_chunks).decode()
    assert response.status_code == 200, text
    assert text.rstrip().endswith("data: [DONE]"), text
    assert len(rig.upstream.drain()) == 1
    return ended_at - first_chunk_at


def test_a_stream_reports_its_decode_time_per_token_after_the_first_as_latency_per_output_token(rig: _Rig) -> None:
    client_decode_seconds: Final = _stream(rig, _DECODE)
    name: Final = "litellm_deployment_latency_per_output_token"
    assert [sample.value for sample in _until(rig, f"{name}_count", model_group=_DECODE)] == [1.0]
    per_token: Final = [sample.value for sample in _until(rig, f"{name}_sum", model_group=_DECODE)]
    assert len(per_token) == 1, per_token
    paced_seconds: Final = (_STREAMED_TOKENS - 1) * _PAUSE_SECONDS
    assert client_decode_seconds >= paced_seconds, f"the client saw the stream paced over {client_decode_seconds}s"
    assert per_token[0] >= 0.9 * client_decode_seconds / (_STREAMED_TOKENS - 1), (
        f"{per_token[0]} is not the {client_decode_seconds}s the client waited after its first chunk "
        f"spread over the {_STREAMED_TOKENS - 1} tokens that followed the first"
    )


def test_a_single_token_stream_counts_as_a_success_without_a_latency_per_output_token_sample(rig: _Rig) -> None:
    _stream(rig, _SINGLE_TOKEN)
    succeeded: Final = _until(rig, "litellm_deployment_success_responses_total", requested_model=_SINGLE_TOKEN)
    assert [sample.value for sample in succeeded] == [1.0]
    samples: Final = scrape(rig.gateway)
    assert _series(samples, "litellm_output_tokens_metric_total", requested_model=_SINGLE_TOKEN)
    assert not _series(samples, "litellm_deployment_latency_per_output_token_count", model_group=_SINGLE_TOKEN)


def test_a_stream_cut_after_its_first_chunk_reports_the_fallbacks_own_time_to_first_token(rig: _Rig) -> None:
    response: Final = rig.gateway.request(
        "POST",
        "/chat/completions",
        {
            "model": _CUT_AFTER_ROLE,
            "messages": [{"role": "user", "content": f"cut {uuid.uuid4().hex}"}],
            "stream": True,
        },
    )
    assert response.status_code == 200, response.text
    assert "token" in response.text and response.text.rstrip().endswith("data: [DONE]"), response.text
    assert [json.loads(request.body)["model"] for request in rig.upstream.drain()] == ["cut-after-role", "gpt-4o-mini"]
    name: Final = "litellm_llm_api_time_to_first_token_metric"
    assert [sample.value for sample in _until(rig, f"{name}_count", model_group=_STREAM_FALLBACK)] == [1.0]
    ttft: Final = [sample.value for sample in _until(rig, f"{name}_sum", model_group=_STREAM_FALLBACK)]
    fallback_stream_seconds: Final = (_STREAMED_TOKENS + 2) * _PAUSE_SECONDS
    assert len(ttft) == 1 and 0 <= ttft[0] < fallback_stream_seconds / 2, (
        f"{ttft} is not the time the fallback took to send its own first chunk"
    )


def test_client_side_fallbacks_count_one_success_and_one_failure(rig: _Rig) -> None:
    recovered: Final = _ask(rig, _LIMITED, fallbacks=[_GOOD])
    assert recovered.status_code == 200, recovered.text
    missing: Final = f"unknown-model-{uuid.uuid4().hex[:8]}"
    failed: Final = _ask(rig, _LIMITED, fallbacks=[missing])
    assert failed.status_code >= 400, failed.text
    rig.upstream.drain()
    shared: Final = {
        "api_key_alias": "None",
        "exception_class": "Openai.RateLimitError",
        "exception_status": "429",
        "hashed_api_key": LITELLM_PROXY_MASTER_KEY_ALIAS,
        "requested_model": _LIMITED,
    }
    succeeded: Final = _until(rig, "litellm_deployment_successful_fallbacks_total", fallback_model=_GOOD, **shared)
    assert [sample.value for sample in succeeded] == [1.0]
    lost: Final = _until(rig, "litellm_deployment_failed_fallbacks_total", fallback_model=missing, **shared)
    assert [sample.value for sample in lost] == [1.0]


def _stream_through_fallback(
    rig: _Rig, fallback: str, *, leave_after_first_chunk: bool = False, surface: str = _CHAT
) -> str:
    body: Final = {"model": _LIMITED, "stream": True, "fallbacks": [fallback], **_SURFACES[surface]}
    with rig.gateway.client.stream(
        "POST", surface, json=body, headers={"Authorization": f"Bearer {rig.gateway.key}"}
    ) as response:
        assert response.status_code == 200, response.read()
        chunks: Final = response.iter_bytes()
        text: Final = next(chunks).decode() if leave_after_first_chunk else b"".join(chunks).decode()
    rig.upstream.drain()
    return text


def _fallbacks(rig: _Rig, fallback: str) -> dict[str, list[float]]:
    samples: Final = scrape(rig.gateway)
    return {
        name: [sample.value for sample in _series(samples, name, fallback_model=fallback, requested_model=_LIMITED)]
        for name in (SUCCESSFUL_FALLBACKS, FAILED_FALLBACKS)
    }


def test_a_streamed_fallback_counts_as_successful_only_once_its_stream_finishes(rig: _Rig) -> None:
    assert _stream_through_fallback(rig, _FINISHED).rstrip().endswith("data: [DONE]")
    counted: Final = eventually(lambda: _fallbacks(rig, _FINISHED), lambda seen: any(seen.values()), seconds=30)
    assert counted == {SUCCESSFUL_FALLBACKS: [1.0], FAILED_FALLBACKS: []}


def test_a_streamed_fallback_whose_stream_breaks_counts_as_failed(rig: _Rig) -> None:
    assert 'data: {"error":' in _stream_through_fallback(rig, _CUT)
    counted: Final = eventually(lambda: _fallbacks(rig, _CUT), lambda seen: any(seen.values()), seconds=30)
    assert counted == {SUCCESSFUL_FALLBACKS: [], FAILED_FALLBACKS: [1.0]}


@pytest.mark.parametrize("surface", _OTHER_SURFACES)
def test_a_streamed_fallback_on_the_messages_and_responses_endpoints_counts_as_its_stream_turned_out(
    rig: _Rig, surface: str
) -> None:
    finished: Final = f"{_FINISHED}{surface}"
    cut: Final = f"{_CUT}{surface}"
    assert "token" in _stream_through_fallback(rig, finished, surface=surface)
    assert "error" in _stream_through_fallback(rig, cut, surface=surface)
    ended: Final = eventually(lambda: _fallbacks(rig, finished), lambda seen: any(seen.values()), seconds=30)
    broke: Final = eventually(lambda: _fallbacks(rig, cut), lambda seen: any(seen.values()), seconds=30)
    assert ended == {SUCCESSFUL_FALLBACKS: [1.0], FAILED_FALLBACKS: []}
    assert broke == {SUCCESSFUL_FALLBACKS: [], FAILED_FALLBACKS: [1.0]}


def test_a_streamed_fallback_the_client_leaves_midway_counts_as_successful_once(rig: _Rig) -> None:
    assert _stream_through_fallback(rig, _ABANDONED, leave_after_first_chunk=True)
    counted: Final = eventually(lambda: _fallbacks(rig, _ABANDONED), lambda seen: any(seen.values()), seconds=30)
    assert counted == {SUCCESSFUL_FALLBACKS: [1.0], FAILED_FALLBACKS: []}


@dataclass(frozen=True, slots=True)
class _Budget:
    remaining: float
    total: float
    hours: float


def _budget(samples: Sequence[Sample], scope: str, label: str, identity: str) -> _Budget | None:
    remaining: Final = _series(samples, f"litellm_remaining_{scope}_budget_metric", **{label: identity})
    total: Final = _series(samples, f"litellm_{scope}_max_budget_metric", **{label: identity})
    hours: Final = _series(samples, f"litellm_{scope}_budget_remaining_hours_metric", **{label: identity})
    if len(remaining) != 1 or len(total) != 1 or len(hours) != 1:
        return None
    return _Budget(remaining[0].value, total[0].value, hours[0].value)


def _reconciled(rig: _Rig, scope: str, label: str, identity: str, info: str, field: str, lookup: str) -> _Budget:
    def read() -> tuple[_Budget | None, float]:
        record: Final = object_value(rig.gateway.get(info, {field: lookup})[_INFO_FIELDS[info]])
        return _budget(scrape(rig.gateway), scope, label, identity), float(str(record["max_budget"])) - float(
            str(record["spend"])
        )

    budget, remaining = eventually(
        read,
        lambda state: (
            state[0] is not None and state[0].remaining < 10.0 and abs(state[1] - state[0].remaining) <= 0.001
        ),
        seconds=60,
    )
    assert budget is not None
    assert abs(remaining - budget.remaining) <= 0.001
    return budget


_INFO_FIELDS: Final = {"/team/info": "team_info", "/key/info": "info", "/user/info": "user_info"}


def test_a_team_call_exports_remaining_max_and_hours_gauges_matching_team_info(rig: _Rig) -> None:
    with rig.gateway.scenario() as scenario:
        team: Final = scenario.team(max_budget=10, budget_duration="7d")
        key: Final = scenario.key(team_id=team)
        assert _ask(rig, _GOOD, key).status_code == 200
        assert len(rig.upstream.drain()) == 1
        budget: Final = _reconciled(rig, "team", "team", team, "/team/info", "team_id", team)
        assert budget.total == 10.0
        assert 0 < budget.hours <= 168


def test_a_key_call_exports_remaining_max_and_hours_gauges_matching_key_info(rig: _Rig) -> None:
    with rig.gateway.scenario() as scenario:
        key: Final = scenario.key(max_budget=10, budget_duration="7d")
        assert _ask(rig, _GOOD, key).status_code == 200
        assert len(rig.upstream.drain()) == 1
        hashed: Final = sha256(key.encode()).hexdigest()
        budget: Final = _reconciled(rig, "api_key", "hashed_api_key", hashed, "/key/info", "key", key)
        assert budget.total == 10.0
        assert 0 <= budget.hours <= 168


def test_a_user_call_exports_remaining_max_and_hours_gauges_matching_user_info(rig: _Rig) -> None:
    with rig.gateway.scenario() as scenario:
        user: Final = f"prometheus-user-{uuid.uuid4().hex}"
        scenario.user(user_id=user, max_budget=10, budget_duration="7d")
        key: Final = scenario.key(user_id=user)
        assert _ask(rig, _GOOD, key).status_code == 200
        assert len(rig.upstream.drain()) == 1
        budget: Final = _reconciled(rig, "user", "user", user, "/user/info", "user_id", user)
        assert budget.total == 10.0
        assert 0 <= budget.hours <= 168


def test_a_user_email_labels_the_spend_and_failed_request_series_of_its_keys(rig: _Rig) -> None:
    with rig.gateway.scenario() as scenario:
        email: Final = f"prometheus-{uuid.uuid4().hex}@example.com"
        user: Final = f"prometheus-email-{uuid.uuid4().hex}"
        scenario.user(user_id=user, user_email=email)
        key: Final = scenario.key(user_id=user)
        assert _ask(rig, _GOOD, key).status_code == 200
        assert len(rig.upstream.drain()) == 1
        spend: Final = _until(rig, "litellm_spend_metric_total", user_email=email)
        assert [(sample.labels["user"], sample.value) for sample in spend] == [(user, pytest.approx(0.005))]
        assert email in label_values(scrape(rig.gateway))
        assert _ask(rig, _FAILING, key).status_code == 429
        assert len(rig.upstream.drain()) == 1
        failed: Final = _until(
            rig, "litellm_proxy_failed_requests_metric_total", user_email=email, requested_model=_FAILING
        )
        assert [(sample.labels["user"], sample.value) for sample in failed] == [(user, 1.0)]
