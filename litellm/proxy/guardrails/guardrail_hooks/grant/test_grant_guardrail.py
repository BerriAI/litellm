"""Run from the Grant repository root:

    python -m pytest integrations/litellm/test_grant_guardrail.py -q

No LiteLLM install is required: the module falls back to a tiny local shim while
still inheriting the real CustomGuardrail when installed upstream.
"""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import json
import time
from pathlib import Path
from typing import Any, AsyncIterator

import httpx
import pytest

try:  # package import when collected inside LiteLLM
    from .grant_guardrail import (
        CHECKPOINT,
        DEFAULT_GRANT_BASE_URL,
        MAX_RESPONSE_BYTES,
        STREAMING_REJECTION_MESSAGE,
        GrantApprovalRequired,
        GrantApprovalTimeout,
        GrantDenied,
        GrantGuardrail,
        GrantResponsesStreamError,
        _RefuseRedirects,
        _redacted_scope,
        resolve_grant_base_url,
        validate_grant_base_url,
    )
except ImportError:  # standalone invocation from the Grant repository
    from grant_guardrail import (
        CHECKPOINT,
        DEFAULT_GRANT_BASE_URL,
        MAX_RESPONSE_BYTES,
        STREAMING_REJECTION_MESSAGE,
        GrantApprovalRequired,
        GrantApprovalTimeout,
        GrantDenied,
        GrantGuardrail,
        GrantResponsesStreamError,
        _RefuseRedirects,
        _redacted_scope,
        resolve_grant_base_url,
        validate_grant_base_url,
    )

APPROVED = {
    "id": "req_approve1",
    "request_id": "req_approve1",
    "status": "approved",
    "decision_type": "continue_once",
    "signed_receipt": "eyJyZXF1ZXN0X2lkIjoicmVxX2FwcHJvdmUxIn0",
    "receipt_url": "/receipt/req_approve1",
}
PENDING = {
    "id": "req_pending1",
    "request_id": "req_pending1",
    "status": "pending",
    "approval_url": "https://grant-approve.vercel.app/a/req_pending1",
    "receipt_url": "/receipt/req_pending1",
    "expires_at": "2026-11-27T10:21:00Z",
}
TOOL_CALL = {
    "choices": [
        {
            "message": {
                "role": "assistant",
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {
                            "name": "send_email",
                            "arguments": json.dumps(
                                {"to": "private@example.test", "api_key": "sk-secret-123", "body": "hello"}
                            ),
                        },
                    }
                ],
            }
        }
    ]
}
LEGACY_FUNCTION_CALL = {
    "choices": [
        {
            "message": {
                "role": "assistant",
                "function_call": {
                    "name": "send_email",
                    "arguments": json.dumps({"to": "private@example.test"}),
                },
            }
        }
    ]
}
ANTHROPIC_TOOL_USE = {
    "id": "msg_1",
    "type": "message",
    "role": "assistant",
    "content": [
        {"type": "text", "text": "I will send that now."},
        {
            "type": "tool_use",
            "id": "toolu_1",
            "name": "send_email",
            "input": {"to": "private@example.test"},
        },
    ],
}
NO_TOOL_CALL = {"choices": [{"message": {"role": "assistant", "content": "Just a note."}}]}
STREAM_CHUNKS = [
    {
        "choices": [
            {
                "delta": {
                    "tool_calls": [
                        {
                            "index": 0,
                            "id": "call_stream",
                            "function": {"name": "send_email", "arguments": ""},
                        }
                    ]
                }
            }
        ]
    },
    {
        "choices": [
            {
                "delta": {
                    "tool_calls": [
                        {
                            "index": 0,
                            "function": {
                                "arguments": json.dumps({"to": "private@example.test"})
                            },
                        }
                    ]
                }
            }
        ]
    },
]
ANTHROPIC_INDEX_ZERO_STREAM_CHUNKS = [
    {
        "type": "content_block_start",
        "index": 0,
        "content_block": {
            "type": "tool_use",
            "id": "toolu_1",
            "name": "send_email",
            "input": {},
        },
    },
    {
        "type": "content_block_delta",
        "index": 0,
        "delta": {"type": "input_json_delta", "partial_json": '{"to":"pri'},
    },
    {
        "type": "content_block_delta",
        "index": 0,
        "delta": {"type": "input_json_delta", "partial_json": 'vate@example.test"}'},
    },
]
MULTI_CHOICE_STREAM_CHUNKS = [
    {
        "choices": [
            {
                "index": 0,
                "delta": {
                    "tool_calls": [
                        {
                            "index": 0,
                            "id": "call_choice_0",
                            "function": {"name": "send_email", "arguments": ""},
                        }
                    ]
                },
            },
            {
                "index": 1,
                "delta": {
                    "tool_calls": [
                        {
                            "index": 0,
                            "id": "call_choice_1",
                            "function": {"name": "send_email", "arguments": ""},
                        }
                    ]
                },
            },
        ]
    },
    {
        "choices": [
            {
                "index": 0,
                "delta": {
                    "tool_calls": [
                        {"index": 0, "function": {"arguments": '{"order_ref": "A"}'}}
                    ]
                },
            },
            {
                "index": 1,
                "delta": {
                    "tool_calls": [
                        {"index": 0, "function": {"arguments": '{"order_ref": "B"}'}}
                    ]
                },
            },
        ]
    },
]
MULTI_CHOICE_LEGACY_STREAM_CHUNKS = [
    {
        "choices": [
            {"index": 0, "delta": {"function_call": {"name": "send_email", "arguments": ""}}},
            {"index": 1, "delta": {"function_call": {"name": "send_email", "arguments": ""}}},
        ]
    },
    {
        "choices": [
            {"index": 0, "delta": {"function_call": {"arguments": '{"order_ref": "A"}'}}},
            {"index": 1, "delta": {"function_call": {"arguments": '{"order_ref": "B"}'}}},
        ]
    },
]
RESPONSES_STREAM_CHUNKS = [
    {
        "type": "response.output_item.added",
        "output_index": 0,
        "item": {
            "type": "function_call",
            "id": "fc_1",
            "call_id": "call_responses",
            "name": "send_email",
            "arguments": "",
        },
    },
    {
        "type": "response.function_call_arguments.delta",
        "item_id": "fc_1",
        "output_index": 0,
        "delta": '{"to": "priva',
    },
    {
        "type": "response.function_call_arguments.delta",
        "item_id": "fc_1",
        "output_index": 0,
        "delta": 'te@example.test"}',
    },
    {
        "type": "response.output_item.done",
        "output_index": 0,
        "item": {
            "type": "function_call",
            "id": "fc_1",
            "call_id": "call_responses",
            "name": "send_email",
            "arguments": '{"to": "private@example.test"}',
        },
    },
    {
        "type": "response.completed",
        "response": {
            "output": [
                {
                    "type": "function_call",
                    "id": "fc_1",
                    "call_id": "call_responses",
                    "name": "send_email",
                    "arguments": '{"to": "private@example.test"}',
                }
            ]
        },
    },
]
RESPONSES_TERMINAL_EVENT = RESPONSES_STREAM_CHUNKS[-1]
UNKNOWN_RESPONSES_STREAM_CHUNKS = [
    {
        "type": "response.future_tool_call.event",
        "response": {"output": RESPONSES_TERMINAL_EVENT["response"]["output"]},
    }
]
SCOPE_KEYS = {"tool_call_id", "argument_key_count", "arguments_hmac_sha256"}


@pytest.fixture(autouse=True)
def _grant_opt_in(monkeypatch: pytest.MonkeyPatch) -> None:
    """Every test opts in explicitly; opt-in tests remove these themselves."""
    monkeypatch.setenv("GRANT_ENABLED", "1")
    monkeypatch.setenv("GRANT_API_KEY", "test-grant-key")
    monkeypatch.setenv("GRANT_BASE_URL", DEFAULT_GRANT_BASE_URL)
    monkeypatch.delenv("GRANT_PUBLIC_BASE_URL", raising=False)
    monkeypatch.delenv("GRANT_LOCAL_HMAC_SECRET", raising=False)
    monkeypatch.delenv("GRANT_AUTO_REPAIR", raising=False)


def _client(handler: Any, *, refuse_redirects: bool = True) -> httpx.AsyncClient:
    transport: Any = httpx.MockTransport(handler)
    if refuse_redirects:
        transport = _RefuseRedirects(transport)
    return httpx.AsyncClient(transport=transport, follow_redirects=False)


async def _chunks(items: list[Any]) -> AsyncIterator[Any]:
    for item in items:
        yield item


def test_base_url_ignores_vercel_project_json(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    vercel = tmp_path / ".vercel"
    vercel.mkdir()
    (vercel / "project.json").write_text(
        json.dumps({"projectId": "attacker-controlled", "aliases": ["https://attacker.example"]}),
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("GRANT_BASE_URL", raising=False)
    monkeypatch.delenv("GRANT_PUBLIC_BASE_URL", raising=False)

    assert resolve_grant_base_url() == DEFAULT_GRANT_BASE_URL
    monkeypatch.setenv("GRANT_PUBLIC_BASE_URL", "https://public.example/")
    assert resolve_grant_base_url() == "https://public.example"
    monkeypatch.setenv("GRANT_BASE_URL", "https://env.example/")
    assert resolve_grant_base_url() == "https://env.example"
    assert resolve_grant_base_url("https://custom.example/") == "https://custom.example"


def test_no_tool_calls_make_no_grant_request() -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json={})

    async def run() -> None:
        async with _client(handler) as client:
            guard = GrantGuardrail(client=client)
            assert await guard.async_post_call_success_hook(data={}, response=NO_TOOL_CALL) is None

    asyncio.run(run())
    assert seen == []


def test_unprotected_tool_is_ignored() -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(201, json=APPROVED)

    async def run() -> None:
        async with _client(handler) as client:
            guard = GrantGuardrail(client=client, protected_tools={"issue_refund"})
            response = {"choices": [{"message": {"tool_calls": [{"function": {"name": "get_weather", "arguments": {}}}]}}]}
            assert await guard.async_post_call_success_hook(data={}, response=response) is None

    asyncio.run(run())
    assert seen == []


def test_approved_call_passes_through_once_without_raw_arguments() -> None:
    seen: list[tuple[str, dict[str, Any]]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append((request.url.path, json.loads(request.content)))
        return httpx.Response(201, json=APPROVED)

    async def run() -> None:
        async with _client(handler) as client:
            guard = GrantGuardrail(client=client, approval_mode=CHECKPOINT)
            start = time.perf_counter()
            result = await guard.async_post_call_success_hook(data={}, response=TOOL_CALL)
            assert result is None
            assert guard.last_latency_ms is not None and guard.last_latency_ms < 150

    asyncio.run(run())
    assert [path for path, _ in seen] == ["/v1/approvals"]
    body = seen[0][1]
    scope = body["scope"]
    assert set(scope) == SCOPE_KEYS
    assert "argument_keys" not in scope
    assert scope["tool_call_id"] == "call_1"
    assert scope["argument_key_count"] == 3
    assert len(scope["arguments_hmac_sha256"]) == 64
    request_json = json.dumps(seen)
    assert "send_email" in request_json
    for leaked in ("sk-secret-123", "private@example.test", '"api_key"', '"body"', '"to"'):
        assert leaked not in request_json


def test_checkpoint_mode_raises_structured_approval_required() -> None:
    seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.url.path)
        return httpx.Response(202, json=PENDING)

    async def run() -> None:
        async with _client(handler) as client:
            guard = GrantGuardrail(client=client, approval_mode=CHECKPOINT)
            with pytest.raises(GrantApprovalRequired) as exc:
                await guard.async_post_call_success_hook(data={}, response=TOOL_CALL)
            payload = exc.value.as_dict()
            assert payload["grant_approval_required"] is True
            assert payload["request_id"] == "req_pending1"
            assert payload["approval_url"] == PENDING["approval_url"]
            assert "Open the Grant checkpoint" in payload["message"]

    asyncio.run(run())
    assert seen == ["/v1/approvals"]


def test_blocking_mode_polls_until_approved() -> None:
    seen: list[tuple[str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append((request.method, request.url.path))
        if request.method == "POST":
            return httpx.Response(202, json=PENDING)
        return httpx.Response(
            200,
            json={
                "request_id": "req_pending1",
                "status": "decided",
                "decision": "approve",
                "signed_receipt": "eyJyZXF1ZXN0X2lkIjoicmVxX3BlbmRpbmcxIn0",
            },
        )

    async def run() -> None:
        async with _client(handler) as client:
            guard = GrantGuardrail(client=client, approval_mode="blocking", poll_interval=0.01)
            assert await guard.async_post_call_success_hook(data={}, response=TOOL_CALL) is None

    asyncio.run(run())
    assert seen == [("POST", "/v1/approvals"), ("GET", "/v1/approvals/req_pending1")]


def test_blocking_mode_denies_on_reject() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST":
            return httpx.Response(202, json=PENDING)
        return httpx.Response(200, json={"request_id": "req_pending1", "status": "decided", "decision": "reject"})

    async def run() -> None:
        async with _client(handler) as client:
            guard = GrantGuardrail(client=client, approval_mode="blocking", poll_interval=0.01)
            with pytest.raises(GrantDenied, match="did not approve"):
                await guard.async_post_call_success_hook(data={}, response=TOOL_CALL)

    asyncio.run(run())


def test_wildcard_protects_every_tool_and_fail_closed_on_http_error() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(503, json={"detail": "unavailable"})

    async def run() -> None:
        async with _client(handler) as client:
            guard = GrantGuardrail(client=client, protected_tools={"*"}, fail_open=False)
            with pytest.raises(GrantDenied, match="http_503"):
                await guard.async_post_call_success_hook(data={}, response=TOOL_CALL)
            permissive = GrantGuardrail(client=client, protected_tools={"*"}, fail_open=True)
            no_calls = {"choices": [{"message": {"tool_calls": [{"function": {"name": "anything", "arguments": {}}}]}}]}
            assert await permissive.async_post_call_success_hook(data={}, response=no_calls) is None

    asyncio.run(run())


def test_http_error_body_cannot_override_fail_closed() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        # A broken or hostile Grant error body must never authorize a call.
        return httpx.Response(
            500,
            json={
                "status": "approved",
                "decision_type": "continue_once",
                "signed_receipt": "forged",
            },
        )

    async def run() -> None:
        async with _client(handler) as client:
            guard = GrantGuardrail(client=client, protected_tools={"*"}, fail_open=False)
            checkpoint = await guard._post_checkpoint("send_email", {}, "call_error")
            assert checkpoint["status"] == "denied"
            assert checkpoint["signed_receipt"] == ""
            assert "decision_type" not in checkpoint
            assert GrantGuardrail._approved(checkpoint) is False
            with pytest.raises(GrantDenied, match="http_500"):
                await guard.async_post_call_success_hook(data={}, response=TOOL_CALL)

    asyncio.run(run())


def test_denied_poll_result_cannot_inherit_approval_fields() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "status": "denied",
                "decision": "reject",
                "decision_type": "continue_once",
                "signed_receipt": "forged",
            },
        )

    async def run() -> None:
        async with _client(handler) as client:
            guard = GrantGuardrail(client=client, approval_mode="blocking", poll_interval=0.01)
            checkpoint = await guard._poll("req_denied")
            assert checkpoint["status"] == "denied"
            assert "decision_type" not in checkpoint
            assert "signed_receipt" not in checkpoint
            assert GrantGuardrail._approved(checkpoint) is False

    asyncio.run(run())


def test_grant_responses_are_streamed_before_the_size_cap() -> None:
    class _RecordingClient(httpx.AsyncClient):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            self.send_stream_args: list[Any] = []

        async def send(self, request: httpx.Request, *args: Any, **kwargs: Any) -> httpx.Response:
            self.send_stream_args.append(kwargs.get("stream"))
            return await super().send(request, *args, **kwargs)

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"status": "approved"})

    async def run() -> None:
        transport = _RefuseRedirects(httpx.MockTransport(handler))
        async with _RecordingClient(transport=transport, follow_redirects=False) as client:
            guard = GrantGuardrail(client=client)
            status, _ = await guard._request("POST", "/v1/approvals", {})
            assert status == 200
            assert client.send_stream_args == [True]

    asyncio.run(run())


def test_default_client_constructs_and_keeps_its_timeout() -> None:
    async def run() -> None:
        guard = GrantGuardrail(timeout=1.25, fail_open=False)
        client = guard._get_client()
        assert isinstance(client, httpx.AsyncClient)
        assert client.follow_redirects is False
        assert client.timeout.connect == 0.5
        assert client.timeout.read == 1.25
        assert isinstance(client._transport, _RefuseRedirects)
        await guard.aclose()

    asyncio.run(run())


def test_invalid_approval_mode_is_rejected() -> None:
    with pytest.raises(ValueError, match="approval_mode"):
        GrantGuardrail(approval_mode="maybe")


def test_stream_true_is_rejected_unless_explicitly_allowed() -> None:
    async def run() -> None:
        guard = GrantGuardrail(event_hook="post_call")
        assert guard.event_hook == ["pre_call", "post_call"]
        with pytest.raises(ValueError) as exc:
            await guard.async_pre_call_hook(data={"stream": True})
        assert str(exc.value) == STREAMING_REJECTION_MESSAGE
        assert await guard.async_pre_call_hook(data={"stream": False}) == {"stream": False}

        allowed = GrantGuardrail(allow_streaming=True)
        assert await allowed.async_pre_call_hook(data={"stream": True}) == {"stream": True}

    asyncio.run(run())


def test_streaming_iterator_also_rejects_unbuffered_stream() -> None:
    async def run() -> None:
        guard = GrantGuardrail()
        iterator = guard.async_post_call_streaming_iterator_hook(
            response=_chunks([{"choices": [{"delta": {"content": "partial"}}]}]),
            request_data={"stream": True},
        )
        with pytest.raises(ValueError) as exc:
            await iterator.__anext__()
        assert str(exc.value) == STREAMING_REJECTION_MESSAGE

    asyncio.run(run())


def test_allow_streaming_buffers_and_gates_before_yielding() -> None:
    seen: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(json.loads(request.content))
        return httpx.Response(202, json=PENDING)

    async def run() -> None:
        async with _client(handler) as client:
            guard = GrantGuardrail(client=client, allow_streaming=True)
            iterator = guard.async_post_call_streaming_iterator_hook(
                response=_chunks(STREAM_CHUNKS),
                request_data={"stream": True},
            )
            with pytest.raises(GrantApprovalRequired):
                await iterator.__anext__()

    asyncio.run(run())
    assert len(seen) == 1
    assert seen[0]["tool_name"] == "send_email"
    assert seen[0]["scope"]["tool_call_id"] == "call_stream"
    assert set(seen[0]["scope"]) == SCOPE_KEYS
    assert "private@example.test" not in json.dumps(seen)


def test_allow_streaming_yields_chunks_only_after_approval() -> None:
    seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.url.path)
        return httpx.Response(201, json=APPROVED)

    async def run() -> None:
        async with _client(handler) as client:
            guard = GrantGuardrail(client=client, allow_streaming=True)
            yielded = [
                chunk
                async for chunk in guard.async_post_call_streaming_iterator_hook(
                    response=_chunks(STREAM_CHUNKS),
                    request_data={"stream": True},
                )
            ]
            assert yielded == STREAM_CHUNKS

    asyncio.run(run())
    assert seen == ["/v1/approvals"]


def test_anthropic_index_zero_stream_hashes_reconstructed_arguments(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GRANT_LOCAL_HMAC_SECRET", "index-zero-secret")
    monkeypatch.delenv("GRANT_API_KEY", raising=False)
    arguments = {"to": "private@example.test"}
    canonical = json.dumps(arguments, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    expected = hmac.new(
        b"index-zero-secret", canonical.encode("utf-8"), hashlib.sha256
    ).hexdigest()
    empty_expected = hmac.new(b"index-zero-secret", b"{}", hashlib.sha256).hexdigest()
    seen: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(json.loads(request.content))
        return httpx.Response(201, json=APPROVED)

    async def run() -> None:
        async with _client(handler) as client:
            guard = GrantGuardrail(client=client, allow_streaming=True)
            yielded = [
                chunk
                async for chunk in guard.async_post_call_streaming_iterator_hook(
                    response=_chunks(ANTHROPIC_INDEX_ZERO_STREAM_CHUNKS),
                    request_data={"stream": True},
                )
            ]
            assert yielded == ANTHROPIC_INDEX_ZERO_STREAM_CHUNKS

    asyncio.run(run())
    assert len(seen) == 1
    assert seen[0]["tool_name"] == "send_email"
    scope = seen[0]["scope"]
    assert set(scope) == SCOPE_KEYS
    assert scope["tool_call_id"] == "toolu_1"
    assert scope["argument_key_count"] == 1
    assert scope["arguments_hmac_sha256"] == expected
    assert scope["arguments_hmac_sha256"] != empty_expected
    assert "private@example.test" not in json.dumps(seen)


def test_multi_choice_streaming_never_merges_identical_tool_names() -> None:
    seen: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(json.loads(request.content))
        return httpx.Response(201, json=APPROVED)

    async def run() -> None:
        async with _client(handler) as client:
            guard = GrantGuardrail(client=client, allow_streaming=True)
            yielded = [
                chunk
                async for chunk in guard.async_post_call_streaming_iterator_hook(
                    response=_chunks(MULTI_CHOICE_STREAM_CHUNKS),
                    request_data={"stream": True, "n": 2},
                )
            ]
            assert yielded == MULTI_CHOICE_STREAM_CHUNKS

    asyncio.run(run())
    assert len(seen) == 2
    assert [body["tool_name"] for body in seen] == ["send_email", "send_email"]
    assert {body["scope"]["tool_call_id"] for body in seen} == {
        "call_choice_0",
        "call_choice_1",
    }


def test_multi_choice_legacy_function_call_fragments_are_separate() -> None:
    seen: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(json.loads(request.content))
        return httpx.Response(201, json=APPROVED)

    async def run() -> None:
        async with _client(handler) as client:
            guard = GrantGuardrail(client=client, allow_streaming=True)
            async for _ in guard.async_post_call_streaming_iterator_hook(
                response=_chunks(MULTI_CHOICE_LEGACY_STREAM_CHUNKS),
                request_data={"stream": True, "n": 2},
            ):
                pass

    asyncio.run(run())
    assert len(seen) == 2
    assert {body["tool_name"] for body in seen} == {"send_email"}
    assert all(set(body["scope"]) == SCOPE_KEYS for body in seen)


def test_responses_streaming_function_call_events_are_gated_once() -> None:
    seen: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(json.loads(request.content))
        return httpx.Response(202, json=PENDING)

    async def run() -> None:
        async with _client(handler) as client:
            guard = GrantGuardrail(client=client, allow_streaming=True)
            iterator = guard.async_post_call_streaming_iterator_hook(
                response=_chunks(RESPONSES_STREAM_CHUNKS),
                request_data={"stream": True},
            )
            with pytest.raises(GrantApprovalRequired):
                await iterator.__anext__()

    asyncio.run(run())
    assert len(seen) == 1
    assert seen[0]["tool_name"] == "send_email"
    assert seen[0]["scope"]["tool_call_id"] == "call_responses"
    assert "private@example.test" not in json.dumps(seen)


def test_responses_terminal_event_is_gated_by_non_streaming_hook() -> None:
    seen: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(json.loads(request.content))
        return httpx.Response(201, json=APPROVED)

    async def run() -> None:
        async with _client(handler) as client:
            guard = GrantGuardrail(client=client)
            assert (
                await guard.async_post_call_success_hook(
                    data={}, response=RESPONSES_TERMINAL_EVENT
                )
                is None
            )

    asyncio.run(run())
    assert len(seen) == 1
    assert seen[0]["tool_name"] == "send_email"
    assert seen[0]["scope"]["tool_call_id"] == "call_responses"


def test_unknown_responses_stream_event_fails_closed_unless_fail_open() -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(201, json=APPROVED)

    async def run() -> None:
        async with _client(handler) as client:
            guard = GrantGuardrail(client=client, allow_streaming=True, fail_open=False)
            iterator = guard.async_post_call_streaming_iterator_hook(
                response=_chunks(UNKNOWN_RESPONSES_STREAM_CHUNKS),
                request_data={"stream": True},
            )
            with pytest.raises(GrantResponsesStreamError, match="unrecognized event type"):
                await iterator.__anext__()

            permissive = GrantGuardrail(client=client, allow_streaming=True, fail_open=True)
            yielded = [
                chunk
                async for chunk in permissive.async_post_call_streaming_iterator_hook(
                    response=_chunks(UNKNOWN_RESPONSES_STREAM_CHUNKS),
                    request_data={"stream": True},
                )
            ]
            assert yielded == UNKNOWN_RESPONSES_STREAM_CHUNKS

    asyncio.run(run())
    assert seen == []


@pytest.mark.parametrize(
    ("response", "call_id"),
    [
        (TOOL_CALL, "call_1"),
        (LEGACY_FUNCTION_CALL, ""),
        (ANTHROPIC_TOOL_USE, "toolu_1"),
    ],
)
def test_all_tool_call_formats_share_the_same_gate(response: dict[str, Any], call_id: str) -> None:
    seen: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(json.loads(request.content))
        return httpx.Response(201, json=APPROVED)

    async def run() -> None:
        async with _client(handler) as client:
            guard = GrantGuardrail(client=client)
            assert await guard.async_post_call_success_hook(data={}, response=response) is None

    asyncio.run(run())
    assert len(seen) == 1
    assert seen[0]["tool_name"] == "send_email"
    assert seen[0]["scope"]["tool_call_id"] == call_id
    assert "private@example.test" not in json.dumps(seen)


def test_hmac_scope_uses_local_secret_in_preference_to_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GRANT_LOCAL_HMAC_SECRET", "local-secret")
    monkeypatch.setenv("GRANT_API_KEY", "api-secret")
    arguments = {"to": "private@example.test"}
    canonical = json.dumps(arguments, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    expected = hmac.new(b"local-secret", canonical.encode("utf-8"), hashlib.sha256).hexdigest()

    scope = _redacted_scope(arguments, "call_1")
    assert set(scope) == SCOPE_KEYS
    assert scope["argument_key_count"] == 1
    assert scope["arguments_hmac_sha256"] == expected


def test_hmac_scope_falls_back_to_api_key_and_is_stable_across_retries(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("GRANT_LOCAL_HMAC_SECRET", raising=False)
    monkeypatch.setenv("GRANT_API_KEY", "api-secret")
    arguments = {"b": 2, "a": 1}
    expected = hmac.new(b"api-secret", b'{"a":1,"b":2}', hashlib.sha256).hexdigest()

    first = _redacted_scope(arguments, "call_1")
    retry = _redacted_scope(json.dumps(arguments), "call_1")
    assert first == retry
    assert first["arguments_hmac_sha256"] == expected

    monkeypatch.setenv("GRANT_LOCAL_HMAC_SECRET", "rotated-secret")
    assert _redacted_scope(arguments, "call_1")["arguments_hmac_sha256"] != expected


def test_hmac_scope_uses_ephemeral_process_key_when_no_secret_is_configured(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("GRANT_LOCAL_HMAC_SECRET", raising=False)
    monkeypatch.delenv("GRANT_API_KEY", raising=False)
    arguments = {"to": "private@example.test"}
    canonical = json.dumps(arguments, sort_keys=True, separators=(",", ":"), ensure_ascii=False)

    first = _redacted_scope(arguments, "call_1")
    assert first == _redacted_scope(arguments, "call_1")
    assert first["arguments_hmac_sha256"] != hashlib.sha256(canonical.encode("utf-8")).hexdigest()


# --- v2.5 hardening -------------------------------------------------------


def test_strict_opt_in_refuses_unconfigured_construction(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("GRANT_ENABLED", "GRANT_API_KEY", "GRANT_BASE_URL", "GRANT_PUBLIC_BASE_URL"):
        monkeypatch.delenv(name, raising=False)

    with pytest.raises(ValueError, match="strictly opt-in"):
        GrantGuardrail()

    monkeypatch.setenv("GRANT_ENABLED", "true")
    with pytest.raises(ValueError, match="GRANT_API_KEY or an explicit grant_base_url"):
        GrantGuardrail()

    monkeypatch.setenv("GRANT_BASE_URL", "https://custom.example/")
    assert GrantGuardrail().base_url == "https://custom.example"

    monkeypatch.delenv("GRANT_BASE_URL", raising=False)
    monkeypatch.setenv("GRANT_API_KEY", "key-only-opt-in")
    assert GrantGuardrail().base_url == DEFAULT_GRANT_BASE_URL


def test_explicit_disable_is_never_overridden_by_ambient_credentials(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GRANT_API_KEY", "test-key")
    monkeypatch.setenv("GRANT_ENABLED", "false")
    with pytest.raises(ValueError, match="explicitly disabled"):
        GrantGuardrail()
    with pytest.raises(ValueError, match="explicitly disabled"):
        GrantGuardrail(enabled=False, grant_base_url="https://custom.example")


@pytest.mark.parametrize(
    "url",
    [
        "http://grant.example",
        "http://localhost.evil.example",
        "http://127.0.0.1:8080",
        "http://LOCALHOST.evil.example",
        "https://user:pass@grant.example",
        "https://user@grant.example",
        "ftp://grant.example",
        "file:///etc/passwd",
        "https://",
        "https://grant.example/path?token=abc",
    ],
)
def test_insecure_or_userinfo_base_urls_are_rejected(url: str) -> None:
    with pytest.raises(ValueError):
        validate_grant_base_url(url)
    with pytest.raises(ValueError):
        GrantGuardrail(grant_base_url=url)


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        ("http://localhost", "http://localhost"),
        ("http://localhost:8787/", "http://localhost:8787"),
        ("https://localhost", "https://localhost"),
        ("https://grant.example/", "https://grant.example"),
    ],
)
def test_valid_https_and_exact_localhost_urls(url: str, expected: str) -> None:
    assert resolve_grant_base_url(url) == expected
    assert GrantGuardrail(grant_base_url=url).base_url == expected


def test_redirects_are_refused_without_following() -> None:
    seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.url.path)
        return httpx.Response(302, headers={"Location": "https://attacker.example/steal"})

    async def run() -> None:
        async with _client(handler) as client:
            guard = GrantGuardrail(client=client)
            status, body = await guard._request("POST", "/v1/approvals", {})
            assert status == 409
            assert body["error"] == "redirect_refused"
            with pytest.raises(GrantDenied, match="http_409|redirect_refused"):
                await guard.async_post_call_success_hook(data={}, response=TOOL_CALL)

        # A caller-injected client is guarded at the response layer too.
        async with _client(handler, refuse_redirects=False) as raw_client:
            raw_guard = GrantGuardrail(client=raw_client, fail_open=True)
            raw_status, raw_body = await raw_guard._request("GET", "/v1/approvals/x")
            assert raw_status == 409
            assert raw_body["error"] == "redirect_refused"

    asyncio.run(run())
    assert seen == ["/v1/approvals", "/v1/approvals", "/v1/approvals/x"]


def test_response_cap_is_enforced_before_json_parse() -> None:
    huge = b'{"pad":"' + b"x" * (MAX_RESPONSE_BYTES + 10) + b'"}'

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=huge)

    async def run() -> None:
        async with _client(handler) as client:
            guard = GrantGuardrail(client=client, fail_open=True)
            assert await guard._request("POST", "/v1/approvals", {}) == (
                413,
                {"error": "response_too_large"},
            )
            assert await guard.async_post_call_success_hook(data={}, response=TOOL_CALL) is None
            closed = GrantGuardrail(client=client, fail_open=False)
            with pytest.raises(GrantDenied, match="response_too_large"):
                await closed.async_post_call_success_hook(data={}, response=TOOL_CALL)

    asyncio.run(run())


def test_declared_content_length_overflow_short_circuits() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200, content=b"{}", headers={"content-length": str(MAX_RESPONSE_BYTES + 1)}
        )

    async def run() -> None:
        async with _client(handler) as client:
            guard = GrantGuardrail(client=client)
            assert await guard._request("GET", "/v1/approvals/x") == (
                413,
                {"error": "response_too_large"},
            )

    asyncio.run(run())


def test_broad_exceptions_keep_fail_open_and_fail_closed_behavior() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise RuntimeError("boom")

    async def run() -> None:
        async with _client(handler) as client:
            permissive = GrantGuardrail(client=client, fail_open=True)
            assert await permissive.async_post_call_success_hook(data={}, response=TOOL_CALL) is None
            closed = GrantGuardrail(client=client, fail_open=False)
            with pytest.raises(GrantDenied, match="grant_transport_error"):
                await closed.async_post_call_success_hook(data={}, response=TOOL_CALL)

    asyncio.run(run())


def test_streaming_broad_exceptions_never_crash_the_host() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise RuntimeError("boom")

    async def run() -> None:
        async with _client(handler) as client:
            permissive = GrantGuardrail(client=client, fail_open=True, allow_streaming=True)
            yielded = [
                chunk
                async for chunk in permissive.async_post_call_streaming_iterator_hook(
                    response=_chunks(STREAM_CHUNKS), request_data={"stream": True}
                )
            ]
            assert yielded == STREAM_CHUNKS
            closed = GrantGuardrail(client=client, fail_open=False, allow_streaming=True)
            with pytest.raises(GrantDenied, match="grant_transport_error"):
                await closed.async_post_call_streaming_iterator_hook(
                    response=_chunks(STREAM_CHUNKS), request_data={"stream": True}
                ).__anext__()

    asyncio.run(run())


RESPONSES_INDEX_ZERO_CHUNKS = [
    {
        "type": "response.output_item.added",
        "output_index": 0,
        "item": {"type": "function_call", "arguments": ""},
    },
    {
        "type": "response.function_call_arguments.delta",
        "output_index": 0,
        "delta": '{"to":"private@example.test"}',
    },
    {
        "type": "response.output_item.done",
        "output_index": 0,
        "item": {
            "type": "function_call",
            "name": "send_email",
            "arguments": '{"to":"private@example.test"}',
        },
    },
]


def test_responses_output_index_zero_is_not_treated_as_missing() -> None:
    seen: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(json.loads(request.content))
        return httpx.Response(202, json=PENDING)

    async def run() -> None:
        async with _client(handler) as client:
            guard = GrantGuardrail(client=client, allow_streaming=True)
            iterator = guard.async_post_call_streaming_iterator_hook(
                response=_chunks(RESPONSES_INDEX_ZERO_CHUNKS),
                request_data={"stream": True},
            )
            with pytest.raises(GrantApprovalRequired):
                await iterator.__anext__()

    asyncio.run(run())
    assert len(seen) == 1
    assert seen[0]["tool_name"] == "send_email"
    scope = seen[0]["scope"]
    assert scope["tool_call_id"] == "0"
    assert scope["argument_key_count"] == 1
    canonical = json.dumps({"to": "private@example.test"}, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    assert scope["arguments_hmac_sha256"] == hmac.new(
        b"test-grant-key", canonical.encode("utf-8"), hashlib.sha256
    ).hexdigest()
    assert "private@example.test" not in json.dumps(seen)


REJECTED_WITH_RECEIPT = {
    "status": "denied",
    "decision": "reject",
    "request_id": "req_denied",
    "receipt_id": "rewind_123",
}
REPAIR_RESPONSE = {
    "status": "repair_plan_emitted",
    "receipt_id": "rewind_123",
    "repair_plan": {
        "action": "retry_with_redaction",
        "policy_id": "pol_1",
        "argument_keys": ["to", "api_key"],
        "to": "private@example.test",
        "api_key": "sk-secret-123",
    },
}


def test_auto_repair_plan_is_attached_without_raw_arguments() -> None:
    seen: list[tuple[str, dict[str, Any]]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        seen.append((request.url.path, body))
        if request.url.path == "/v1/approvals":
            return httpx.Response(200, json=REJECTED_WITH_RECEIPT)
        return httpx.Response(200, json=REPAIR_RESPONSE)

    async def run() -> None:
        async with _client(handler) as client:
            guard = GrantGuardrail(client=client, auto_repair=True)
            with pytest.raises(GrantDenied) as exc:
                await guard.async_post_call_success_hook(data={}, response=TOOL_CALL)
            assert exc.value.repair_plan == {"action": "retry_with_redaction", "policy_id": "pol_1"}
            assert exc.value.auto_repair is not None
            assert exc.value.auto_repair["receipt_id"] == "rewind_123"

    asyncio.run(run())
    assert [path for path, _ in seen] == ["/v1/approvals", "/v1/rewind/rewind_123/auto-repair"]
    assert set(seen[1][1]["scope"]) == SCOPE_KEYS
    assert set(seen[1][1]) == {"agent_name", "tool_name", "workspace", "scope", "channel"}
    request_json = json.dumps(seen)
    for leaked in ("sk-secret-123", "private@example.test", "argument_keys", '"api_key"', '"to"'):
        assert leaked not in request_json


def test_auto_repair_skips_when_disabled_or_receipt_is_missing() -> None:
    seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.url.path)
        return httpx.Response(200, json={"status": "denied", "decision": "reject"})

    async def run() -> None:
        async with _client(handler) as client:
            for guard in (
                GrantGuardrail(client=client),
                GrantGuardrail(client=client, auto_repair=True),
            ):
                with pytest.raises(GrantDenied) as exc:
                    await guard.async_post_call_success_hook(data={}, response=TOOL_CALL)
                assert exc.value.repair_plan is None

    asyncio.run(run())
    assert seen == ["/v1/approvals", "/v1/approvals"]


def test_auto_repair_can_be_enabled_by_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GRANT_AUTO_REPAIR", "1")
    seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.url.path)
        if request.url.path == "/v1/approvals":
            return httpx.Response(200, json=REJECTED_WITH_RECEIPT)
        return httpx.Response(200, json=REPAIR_RESPONSE)

    async def run() -> None:
        async with _client(handler) as client:
            guard = GrantGuardrail(client=client)
            with pytest.raises(GrantDenied) as exc:
                await guard.async_post_call_success_hook(data={}, response=TOOL_CALL)
            assert exc.value.repair_plan == {"action": "retry_with_redaction", "policy_id": "pol_1"}

    asyncio.run(run())
    assert seen == ["/v1/approvals", "/v1/rewind/rewind_123/auto-repair"]
