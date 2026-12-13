"""Real-IO SDK integration tests for sync OpenAI and shared HTTP (Azure AI) recovered 4xx retry paths."""

from __future__ import annotations

import uuid
from collections.abc import Mapping
from datetime import datetime
from typing import Final

import pytest
from integration._support.client import eventually
from integration._support.wire import wire_server
from integration.observability._recovered_4xx_support import (
    SYNTHETIC_PROVIDER_KEY,
    Recovered4xxUpstream,
)

import litellm
from litellm.integrations.custom_logger import CustomLogger

pytestmark: Final = pytest.mark.timeout(120)


class _InMemorySyncProbe(CustomLogger):
    """Captures pre-call and sync success callbacks for direct SDK real-IO tests."""

    def __init__(self) -> None:
        self.pre_calls: list[dict[str, object]] = []
        self.successes: list[dict[str, object]] = []

    def log_pre_api_call(self, model: str, messages: object, kwargs: Mapping[str, object]) -> None:
        self.pre_calls.append(
            {
                "litellm_call_id": kwargs.get("litellm_call_id"),
                "model": model,
            }
        )

    def log_success_event(
        self, kwargs: Mapping[str, object], response_obj: object, start_time: datetime, end_time: datetime
    ) -> None:
        standard: Final = kwargs.get("standard_logging_object")
        additional_args: Final = kwargs.get("additional_args")
        self.successes.append(
            {
                "litellm_call_id": kwargs.get("litellm_call_id"),
                "response_id": getattr(response_obj, "id", None),
                "standard_recovered": (
                    standard.get("recovered_provider_errors") if isinstance(standard, Mapping) else None
                ),
                "details_recovered": kwargs.get("recovered_provider_errors"),
                "retried_request_body": kwargs.get("retried_request_body"),
                "complete_input_dict": (
                    additional_args.get("complete_input_dict") if isinstance(additional_args, Mapping) else None
                ),
                "optional_params": kwargs.get("optional_params"),
                "messages": kwargs.get("messages"),
            }
        )


def _assert_single_recovered(records: object, *, status_code: int, trigger: str) -> None:
    assert isinstance(records, list) and len(records) == 1, f"expected 1 recovered error, got {records!r}"
    entry: Final = records[0]
    assert isinstance(entry, dict), entry
    assert entry["attempt"] == 1, entry
    assert entry["status_code"] == status_code, entry
    assert entry["trigger"] == trigger, entry


@pytest.fixture
def sync_probe(monkeypatch: pytest.MonkeyPatch) -> _InMemorySyncProbe:
    probe: Final = _InMemorySyncProbe()
    for attr in (
        "callbacks",
        "success_callback",
        "failure_callback",
        "input_callback",
        "_async_success_callback",
        "_async_failure_callback",
        "_async_input_callback",
        "service_callback",
    ):
        existing = getattr(litellm, attr, None)
        if isinstance(existing, list):
            monkeypatch.setattr(litellm, attr, list(existing))
    monkeypatch.setattr(litellm, "callbacks", [*list(litellm.callbacks), probe])
    monkeypatch.setattr(litellm, "success_callback", [*list(litellm.success_callback), probe])
    return probe


@pytest.mark.parametrize("stream", [False, True], ids=["non_stream", "stream"])
def test_openai_sync_completion_422_param_drop_reports_recovered_error_and_single_pre_call(
    stream: bool,
    sync_probe: _InMemorySyncProbe,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    upstream: Final = Recovered4xxUpstream()
    marker: Final = f"h13-openai-sync-422-{stream}-{uuid.uuid4().hex}"
    call_id: Final = str(uuid.uuid4())
    monkeypatch.setattr(litellm, "drop_params", True)
    with wire_server(upstream) as server:
        result: Final = litellm.completion(
            model="openai/gpt-4o-mini",
            api_base=f"{server.url}/v1",
            api_key=SYNTHETIC_PROVIDER_KEY,
            messages=[{"role": "user", "content": marker}],
            seed=42,
            drop_params=True,
            stream=stream,
            litellm_call_id=call_id,
        )
        if stream:
            chunks: Final = list(result)
            text: Final = "".join(
                (chunk.choices[0].delta.content or "") for chunk in chunks if getattr(chunk, "choices", None)
            )
            assert text == f"ok:{marker}", text
        else:
            assert result.choices[0].message.content == f"ok:{marker}"
    expected_response_id: Final = f"chatcmpl-{marker}"
    matching_successes: Final = eventually(
        lambda: [item for item in sync_probe.successes if item.get("response_id") == expected_response_id],
        bool,
        seconds=15,
    )

    attempts: Final = upstream.requests_for(marker)
    assert len(attempts) == 2, attempts
    assert attempts[0].get("seed") == 42 and "seed" not in attempts[1]

    event: Final = matching_successes[0]
    _assert_single_recovered(
        event["standard_recovered"],
        status_code=422,
        trigger="unprocessable_entity_param_drop",
    )
    retried: Final = event["retried_request_body"]
    assert isinstance(retried, dict) and "seed" not in retried, retried
    actual_call_id: Final = event["litellm_call_id"]
    pre_calls: Final = [item for item in sync_probe.pre_calls if item.get("litellm_call_id") == actual_call_id]
    assert len(pre_calls) == 1, pre_calls


@pytest.mark.parametrize(
    ("trigger", "messages"),
    [
        (
            "alternating_roles_rewrite",
            [
                {"role": "user", "content": "first-user"},
                {"role": "user", "content": "h13-openai-sync-alternating-roles-MARKER"},
            ],
        ),
        (
            "last_message_user_rewrite",
            [
                {"role": "user", "content": "h13-openai-sync-last-msg-user-MARKER"},
                {"role": "assistant", "content": "h13-openai-sync-last-msg-user-MARKER"},
            ],
        ),
        (
            "tool_call_index_strip",
            [
                {"role": "user", "content": "call"},
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call_sync_1",
                            "index": 0,
                            "type": "function",
                            "function": {"name": "ping", "arguments": "{}"},
                        }
                    ],
                },
                {"role": "tool", "tool_call_id": "call_sync_1", "content": "pong"},
                {"role": "user", "content": "h13-openai-sync-tool-index-MARKER"},
            ],
        ),
    ],
    ids=["alternating_roles", "last_message_user", "tool_call_index_strip"],
)
def test_openai_sync_completion_400_message_rewrites_report_recovered_error(
    trigger: str,
    messages: list[dict[str, object]],
    sync_probe: _InMemorySyncProbe,
) -> None:
    upstream: Final = Recovered4xxUpstream()
    token: Final = uuid.uuid4().hex
    rendered_messages: Final = [
        {
            k: (v.replace("MARKER", token) if isinstance(v, str) else v)
            for k, v in message.items()
        }
        for message in messages
    ]
    call_id: Final = str(uuid.uuid4())
    with wire_server(upstream) as server:
        result: Final = litellm.completion(
            model="openai/gpt-4o-mini",
            api_base=f"{server.url}/v1",
            api_key=SYNTHETIC_PROVIDER_KEY,
            messages=rendered_messages,
            litellm_call_id=call_id,
        )
        assert result.choices[0].message.content is not None
        response_id: Final = result.id
    matching_successes: Final = eventually(
        lambda: [item for item in sync_probe.successes if item.get("response_id") == response_id],
        bool,
        seconds=15,
    )

    event: Final = matching_successes[0]
    _assert_single_recovered(event["standard_recovered"], status_code=400, trigger=trigger)
    actual_call_id: Final = event["litellm_call_id"]
    pre_calls: Final = [item for item in sync_probe.pre_calls if item.get("litellm_call_id") == actual_call_id]
    assert len(pre_calls) == 1, pre_calls


@pytest.mark.parametrize("stream", [False, True], ids=["non_stream", "stream"])
def test_azure_ai_sync_completion_422_recovery_reports_recovered_error_and_preserves_original(
    stream: bool,
    sync_probe: _InMemorySyncProbe,
) -> None:
    upstream: Final = Recovered4xxUpstream()
    marker: Final = f"h14-azure-sync-422-{stream}-{uuid.uuid4().hex}"
    call_id: Final = str(uuid.uuid4())
    with wire_server(upstream) as server:
        result: Final = litellm.completion(
            model="azure_ai/mistral-large",
            api_base=server.url,
            api_key=SYNTHETIC_PROVIDER_KEY,
            messages=[{"role": "user", "content": marker}],
            seed=42,
            drop_params=True,
            stream=stream,
            litellm_call_id=call_id,
        )
        if stream:
            chunks: Final = list(result)
            text: Final = "".join(
                (chunk.choices[0].delta.content or "") for chunk in chunks if getattr(chunk, "choices", None)
            )
            assert text == f"ok:{marker}", text
        else:
            assert result.choices[0].message.content == f"ok:{marker}"
    expected_response_id: Final = f"chatcmpl-{marker}"
    matching_successes: Final = eventually(
        lambda: [item for item in sync_probe.successes if item.get("response_id") == expected_response_id],
        bool,
        seconds=15,
    )

    attempts: Final = upstream.requests_for(marker)
    assert len(attempts) == 2, attempts
    assert attempts[0].get("seed") == 42 and "seed" not in attempts[1]

    event: Final = matching_successes[0]
    _assert_single_recovered(
        event["standard_recovered"],
        status_code=422,
        trigger="unprocessable_entity_param_drop",
    )
    optional_params: Final = event["optional_params"]
    assert isinstance(optional_params, dict) and optional_params.get("seed") == 42, optional_params
    retried: Final = event["retried_request_body"]
    assert isinstance(retried, dict) and "seed" not in retried, retried
