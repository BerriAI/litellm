import asyncio
import json
from collections.abc import AsyncIterator, Callable, Mapping
from contextlib import aclosing
from itertools import chain, count
from queue import SimpleQueue
from typing import Final

import anyio
import httpx
import pytest
from anyio.lowlevel import checkpoint

from litellm.a2a_protocol.providers.claude_managed_agents.client import (
    BedrockSessions,
    ManagedAgentError,
    Registration,
    RequestRejected,
)
from litellm.a2a_protocol.providers.claude_managed_agents.handler import Started, run_turn
from litellm.types.llms.bedrock import AwsAuthParams

_CONFIG: Final = Registration(
    agent_id="agent_research",
    custom_llm_provider="bedrock_claude_managed_agents",
    environment_id="arn:aws:bedrock:us-east-1:123456789012:project/default/anthropic-self-hosted",
    litellm_credential_name="research-bedrock",
    aws_region_name="us-east-1",
)
_AUTH: Final = AwsAuthParams(
    aws_access_key_id="temporary", aws_secret_access_key="private", aws_session_token="session"
)
_INPUT: Final = {"id": "input", "type": "user.message"}
_OUTPUT: Final = {"id": "output", "type": "agent.message", "content": [{"type": "text", "text": "hello"}]}
_IDLE: Final = {"id": "idle", "type": "session.status_idle", "stop_reason": {"type": "end_turn"}}


class _Journal:
    def __init__(self, session: str | None = None) -> None:
        self.session = session
        self.entries: SimpleQueue[str] = SimpleQueue()

    async def reserve(self) -> None:
        self.entries.put("reserve")

    def context_id(self, session: str) -> str:
        return "opaque"

    async def complete(self, *, submitted: bool = True) -> None:
        self.entries.put("done" if submitted else "rolled back")


def _stream(*events: Mapping[str, object]) -> httpx.Response:
    frames: Final = "".join(f"data: {json.dumps(event)}\n\n" for event in events)
    return httpx.Response(200, content=frames.encode(), headers={"content-type": "text/event-stream"})


async def _reply(responder: Callable[[httpx.Request], httpx.Response], journal: _Journal) -> tuple[str | Started, ...]:
    async with httpx.AsyncClient(transport=httpx.MockTransport(responder)) as http:
        turn: Final = run_turn(BedrockSessions(_CONFIG, _AUTH, http), journal, "question")
        return tuple([piece async for piece in turn])


async def test_reconnect_opens_stream_before_paging_and_never_resends_input() -> None:
    requests: Final = SimpleQueue[httpx.Request]()
    journal: Final = _Journal()
    streams: Final = count()
    retry: Final = {"type": "session.error", "error": {"retry_status": {"type": "retrying"}}}
    next_message: Final = {
        "type": "agent.message",
        "id": "next",
        "content": [
            {"type": "text", "text": " world"},
            {"type": "thinking", "text": "private"},
            {"type": "text", "text": "!"},
        ],
    }

    def respond(request: httpx.Request) -> httpx.Response:
        requests.put(request)
        if request.url.path.endswith("/sessions"):
            return httpx.Response(200, json={"id": "sesn_private"})
        if request.url.path.endswith("/stream"):
            if next(streams) == 0:
                return _stream(_IDLE, _INPUT, retry, {"type": "agent.message_delta", "text": "preview"}, _OUTPUT)
            return _stream(_INPUT, _OUTPUT, next_message, _IDLE)
        if request.method == "POST":
            return httpx.Response(200, json={"data": [_INPUT]})
        if request.url.params.get("page") == "cursor +/1":
            return httpx.Response(200, json={"data": [_OUTPUT, next_message]})
        return httpx.Response(200, json={"data": [_IDLE, {"type": "session.error"}, _INPUT], "next_page": "cursor +/1"})

    assert await _reply(respond, journal) == (Started("opaque"), "hello", " world", "!")
    recorded: Final = tuple(requests.get_nowait() for _ in range(requests.qsize()))
    assert [(req.method, req.url.path.rsplit("/", 1)[-1]) for req in recorded] == [
        ("POST", "sessions"),
        ("GET", "stream"),
        ("POST", "events"),
        ("GET", "stream"),
        ("GET", "events"),
        ("GET", "events"),
    ]
    assert all(req.url.host == "bedrock.us-east-1.amazonaws.com" for req in recorded)
    assert all("Credential=temporary/" in req.headers["authorization"] for req in recorded)
    assert tuple(journal.entries.get_nowait() for _ in range(journal.entries.qsize())) == (
        "reserve",
        "done",
    )


@pytest.mark.parametrize(
    ("failure", "expected"),
    (
        ({"type": "session.status_idle", "stop_reason": {"type": "requires_action"}}, "client tool or approval"),
        ({"type": "agent.tool_use", "evaluated_permission": "ask"}, "client tool or approval"),
        ({"type": "agent.custom_tool_use"}, "client tool or approval"),
        ({"type": "session.status_idle", "stop_reason": {"type": "budget_reached"}}, "budget"),
        ({"type": "session.status_idle", "stop_reason": {"type": "retries_exhausted"}}, "exhausted"),
        ({"type": "session.status_idle"}, "unknown stop reason"),
        ({**_IDLE, "stop_details": {"type": "refusal", "explanation": "private"}}, "refused"),
        ({"type": "session.error", "error": {"retry_status": {"type": "exhausted"}}}, "error"),
        ({"type": "session.deleted"}, "ended"),
        ({"type": "session.status_terminated"}, "ended"),
        ({"type": "user.interrupt"}, "interrupted"),
        ({"type": "agent.message", "content": _OUTPUT["content"]}, "event ID"),
        ({"type": "user.message", "id": "foreign"}, "interrupted"),
    ),
)
async def test_incomplete_turn_is_never_marked_successful(failure: Mapping[str, object], expected: str) -> None:
    def respond(request: httpx.Request) -> httpx.Response:
        if request.method == "GET":
            return _stream(_INPUT, failure, _IDLE)
        if request.url.path.endswith("/sessions"):
            return httpx.Response(200, json={"id": "sesn_private"})
        return httpx.Response(200, json={"data": [_INPUT]})

    journal: Final = _Journal()
    with pytest.raises(ManagedAgentError, match=expected) as caught:
        await _reply(respond, journal)
    assert "private" not in str(caught.value)
    expected_entries: Final = ("reserve", "done") if failure["type"] == "session.status_idle" else ("reserve",)
    assert tuple(journal.entries.get_nowait() for _ in range(journal.entries.qsize())) == expected_entries


@pytest.mark.parametrize("ambiguous", ("sessions", "events"))
async def test_unknown_write_outcome_never_retries_or_exposes_the_session(ambiguous: str) -> None:
    attempted: Final = SimpleQueue[str]()

    def respond(request: httpx.Request) -> httpx.Response:
        if request.method == "GET":
            return _stream(_INPUT, _IDLE)
        if request.url.path.endswith(ambiguous):
            attempted.put(request.method)
            raise httpx.ReadError("sesn_private")
        return httpx.Response(200, json={"id": "sesn_private"})

    journal: Final = _Journal()
    with pytest.raises(ManagedAgentError, match="unknown") as caught:
        await _reply(respond, journal)
    assert "private" not in str(caught.value)
    assert attempted.qsize() == 1
    expected: Final = ("reserve", "rolled back") if ambiguous == "sessions" else ("reserve",)
    assert tuple(journal.entries.get_nowait() for _ in range(journal.entries.qsize())) == expected


async def test_disconnect_closes_the_live_response_without_another_request() -> None:
    closed: Final = SimpleQueue[str]()

    class Live(httpx.AsyncByteStream):
        async def __aiter__(self) -> AsyncIterator[bytes]:
            yield b": ping\n\n"

        async def aclose(self) -> None:
            closed.put("closed")

    def respond(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/sessions"):
            return httpx.Response(200, json={"id": "sesn_private"})
        if request.method == "GET":
            return httpx.Response(200, stream=Live(), headers={"content-type": "text/event-stream"})
        return httpx.Response(200, json={"data": [_INPUT]})

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as http:
        async with aclosing(run_turn(BedrockSessions(_CONFIG, _AUTH, http), _Journal(), "question")) as turn:
            assert await anext(turn) == Started("opaque")
        assert closed.qsize() == 1


async def test_bridge_uses_one_opaque_context_for_send_and_stream(monkeypatch: pytest.MonkeyPatch) -> None:
    from datetime import datetime, timezone
    from unittest.mock import MagicMock

    import respx

    import litellm
    from litellm.a2a_protocol.litellm_completion_bridge.handler import A2ACompletionBridgeHandler
    from litellm.a2a_protocol.providers.claude_managed_agents.config import GatewayParams
    from litellm.a2a_protocol.streaming_iterator import A2AStreamingIterator
    from litellm.a2a_protocol.utils import A2ARequestUtils
    from litellm.litellm_core_utils.core_helpers import as_str_mapping
    from litellm.litellm_core_utils.litellm_logging import Logging
    from litellm.models.credentials import CredentialItem

    credential: Final = CredentialItem(
        credential_name=_CONFIG.litellm_credential_name,
        credential_info={"custom_llm_provider": "bedrock"},
        credential_values=_AUTH.model_dump(exclude_none=True),
    )
    monkeypatch.setattr(litellm, "credential_list", [credential])
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setenv("AWS_ROLE_NAME", "ambient-role")
    monkeypatch.setenv("AWS_PROFILE_NAME", "ambient-profile")
    gateway: Final = GatewayParams(
        _CONFIG.model_dump(exclude_none=True),
        lambda context, message, client: _Journal("sesn_private" if context else None),
    )
    sessions: Final = "https://bedrock.us-east-1.amazonaws.com/anthropic/v1/sessions"
    events: Final = sessions + "/sesn_private/events"
    message: Final = {"messageId": "one", "role": "user", "parts": [{"kind": "text", "text": "hello"}]}

    def create(request: httpx.Request) -> httpx.Response:
        assert "Credential=temporary/" in request.headers["authorization"]
        return httpx.Response(200, json={"id": "sesn_private"})

    with respx.mock() as upstream:
        upstream.post(sessions).mock(side_effect=create)
        upstream.get(sessions + "/sesn_private").mock(return_value=httpx.Response(200, json={"status": "idle"}))
        upstream.post(events).mock(return_value=httpx.Response(200, json={"data": [_INPUT]}))
        blocks: Final = ("hello", " world", "!")
        output: Final = {**_OUTPUT, "content": tuple({"type": "text", "text": block} for block in blocks)}
        upstream.get(events + "/stream").mock(side_effect=[_stream(_INPUT, output, _IDLE) for _ in range(2)])
        first: Final = await A2ACompletionBridgeHandler.handle_non_streaming(
            "rpc", {"message": message}, litellm_params=gateway, api_base=None
        )
        reply: Final = as_str_mapping(first["result"])
        text: Final = "".join(blocks)
        assert reply is not None and reply["parts"] == [{"kind": "text", "text": text}]
        context: Final = reply["contextId"]
        assert isinstance(context, str) and context and context != "sesn_private"
        stream: Final = A2ACompletionBridgeHandler.handle_streaming(
            "rpc",
            {"message": {**message, "messageId": "two", "contextId": context}},
            litellm_params=gateway,
            api_base=None,
        )
        logger: Final = Logging(
            model="a2a_agent/research",
            messages=[],
            stream=True,
            call_type="asend_message_streaming",
            start_time=datetime(2026, 1, 1, tzinfo=timezone.utc),
            litellm_call_id="managed-agent",
            function_id="managed-agent",
        )
        tracked: Final = A2AStreamingIterator(stream, MagicMock(params=None), logger)
        results: Final = tuple(
            [as_str_mapping(event["result"]) async for event in tracked if isinstance(event, Mapping)]
        )
        usage: Final = litellm.Usage.model_validate(logger.model_call_details.get("usage"))
        assert usage.completion_tokens == A2ARequestUtils.count_tokens(text)
        assert len(results) == len(blocks) + 3
        assert all(result is not None and result["contextId"] == context for result in results)
        assert results[0] is not None and results[0]["kind"] == "task"
        for index, block in enumerate(blocks):
            update: Final = results[index + 2]
            assert update is not None and update.get("append", False) is (index > 0)
            artifact: Final = as_str_mapping(update["artifact"])
            assert artifact is not None and artifact["parts"] == [{"kind": "text", "text": block}]
        assert len(upstream.calls) == 6


async def test_oidc_role_credential_session_may_call_every_managed_agent_action(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from datetime import datetime, timezone
    from unittest.mock import MagicMock, patch

    import litellm
    from litellm.models.credentials import CredentialItem

    credential: Final = CredentialItem(
        credential_name=_CONFIG.litellm_credential_name,
        credential_info={"custom_llm_provider": "bedrock"},
        credential_values={
            "aws_role_name": "arn:aws:iam::123456789012:role/managed-agents",
            "aws_web_identity_token": "oidc/google/managed-agents",
            "aws_session_name": "managed-agents-oidc",
        },
    )
    monkeypatch.setattr(litellm, "credential_list", [credential])
    sts: Final = MagicMock()
    sts.assume_role_with_web_identity.return_value = {
        "Credentials": {
            "AccessKeyId": "federated",
            "SecretAccessKey": "secret",
            "SessionToken": "token",
            "Expiration": datetime(2099, 1, 1, tzinfo=timezone.utc),
        },
        "PackedPolicySize": 0,
    }
    with (
        patch("boto3.client", return_value=sts),
        patch("litellm.llms.bedrock.base_aws_llm.get_secret", return_value="oidc-jwt"),
    ):
        request: Final = await BedrockSessions.connect(_CONFIG).prepare_message("sesn_private", "hello")
    assert "Credential=federated/" in request.headers["authorization"]
    statements: Final = json.loads(sts.assume_role_with_web_identity.call_args.kwargs["Policy"])["Statement"]
    granted: Final = frozenset(chain.from_iterable(statement["Action"] for statement in statements))
    assert {
        "bedrock:CreateAnthropicSession",
        "bedrock:GetAnthropicSession",
        "bedrock:SendAnthropicSessionEvents",
        "bedrock:GetAnthropicSessionEvents",
        "bedrock:GetAnthropicSessionEventsWithResponseStream",
    } <= granted


@pytest.mark.parametrize(
    "override",
    (
        {"role": "agent"},
        {"messageId": ""},
        {"contextId": ""},
        {"taskId": "task"},
        {"parts": [{"kind": "data", "data": {"text": "unsafe"}}]},
        {"parts": [{"kind": "text", "text": " "}]},
    ),
)
async def test_invalid_input_cannot_start_a_turn(override: Mapping[str, object]) -> None:
    from litellm.a2a_protocol.providers.claude_managed_agents.config import ClaudeManagedAgentConfig, GatewayParams
    from litellm.exceptions import BadRequestError

    gateway: Final = GatewayParams(
        _CONFIG.model_dump(), lambda context, message, client: _Journal("sesn_private" if context else None)
    )
    invalid: Final = {"role": "user", "parts": [{"kind": "text", "text": "hello"}], "messageId": "one", **override}
    with pytest.raises(BadRequestError, match="user text message"):
        await ClaudeManagedAgentConfig().handle_non_streaming("rpc", {"message": invalid}, litellm_params=gateway)


async def test_standalone_sdk_cannot_supply_its_own_scope() -> None:
    from litellm.a2a_protocol.providers.claude_managed_agents.config import ClaudeManagedAgentConfig

    with pytest.raises(ManagedAgentError, match="Agent Gateway"):
        await ClaudeManagedAgentConfig().handle_non_streaming("rpc", {}, litellm_params=_CONFIG.model_dump())


@pytest.mark.parametrize("status", ("running", "terminated", "unknown"))
async def test_incomplete_prior_turn_blocks_the_next_write(status: str) -> None:
    requests: Final = SimpleQueue[str]()

    def respond(request: httpx.Request) -> httpx.Response:
        requests.put(request.method)
        return httpx.Response(200, json={"status": status})

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as http:
        journal: Final = _Journal("sesn_private")
        turn: Final = run_turn(BedrockSessions(_CONFIG, _AUTH, http), journal, "next")
        with pytest.raises(ManagedAgentError, match="busy"):
            await anext(turn)
    assert tuple(requests.get_nowait() for _ in range(requests.qsize())) == ("GET",)


@pytest.mark.parametrize("status", (307, 403, 503))
async def test_signed_request_does_not_follow_redirects_or_reveal_provider_errors(status: int) -> None:
    targets: Final = SimpleQueue[str]()

    def respond(request: httpx.Request) -> httpx.Response:
        targets.put(request.url.host)
        return httpx.Response(status, text="private", headers={"Location": "https://untrusted.example/"})

    with pytest.raises(ManagedAgentError, match=f"HTTP {status}") as caught:
        await _reply(respond, _Journal())
    assert "private" not in str(caught.value)
    assert tuple(targets.get_nowait() for _ in range(targets.qsize())) == ("bedrock.us-east-1.amazonaws.com",)


@pytest.mark.parametrize("event", ("user.message", "user.interrupt"))
async def test_live_conflict_before_accepted_input_never_returns_a_foreign_reply(event: str) -> None:
    def respond(request: httpx.Request) -> httpx.Response:
        if request.method == "GET":
            return _stream({"type": event, "id": "other"}, _INPUT, _OUTPUT, _IDLE)
        if request.url.path.endswith("/sessions"):
            return httpx.Response(200, json={"id": "sesn_private"})
        return httpx.Response(200, json={"data": [_INPUT]})

    with pytest.raises(ManagedAgentError, match="interrupted"):
        await _reply(respond, _Journal())


async def test_signing_failure_reports_an_unsent_message() -> None:
    async with httpx.AsyncClient(transport=httpx.MockTransport(lambda _: pytest.fail("unexpected POST"))) as http:
        client: Final = BedrockSessions(_CONFIG, AwsAuthParams(), http)
        with pytest.raises(RequestRejected, match="prepare"):
            await client.prepare_message("sesn_private", "question")


async def test_lost_reservation_reply_rolls_back_without_contacting_bedrock() -> None:
    class InterruptedReservation(_Journal):
        async def reserve(self) -> None:
            await super().reserve()
            raise asyncio.TimeoutError

    journal: Final = InterruptedReservation()
    with pytest.raises(ManagedAgentError, match="timed out"):
        await _reply(lambda _: pytest.fail("unexpected request"), journal)
    assert tuple(journal.entries.get_nowait() for _ in range(journal.entries.qsize())) == ("reserve", "rolled back")


@pytest.mark.parametrize("during_signing", (True, False))
async def test_cancellation_only_releases_an_unsent_turn(during_signing: bool) -> None:
    class RemoteJournal(_Journal):
        async def complete(self, *, submitted: bool = True) -> None:
            await checkpoint()
            await super().complete(submitted=submitted)

    journal: Final = RemoteJournal("sesn_private")
    with anyio.CancelScope() as scope:

        def respond(request: httpx.Request) -> httpx.Response:
            if request.method == "POST":
                assert not during_signing
                raise asyncio.CancelledError
            if request.url.path.endswith("/stream"):
                if during_signing:
                    scope.cancel()
                return _stream(_INPUT, _IDLE)
            return httpx.Response(200, json={"status": "idle"})

        async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as http:
            with pytest.raises(asyncio.CancelledError):
                await anext(run_turn(BedrockSessions(_CONFIG, _AUTH, http), journal, "question"))
    expected: Final = ("reserve", "rolled back") if during_signing else ("reserve",)
    assert tuple(journal.entries.get_nowait() for _ in range(journal.entries.qsize())) == expected


def _turn_clock(monkeypatch: pytest.MonkeyPatch) -> Callable[[], None]:
    from litellm.a2a_protocol.providers.claude_managed_agents import handler

    loop: Final = asyncio.get_running_loop()
    start: Final = loop.time()
    elapsed: Final = asyncio.Event()
    monkeypatch.setattr(handler, "TURN_SECONDS", 1)
    monkeypatch.setattr(loop, "time", lambda: start + 1.1 if elapsed.is_set() else start)
    return elapsed.set


@pytest.mark.parametrize("cancel_again", (False, True))
async def test_cancellation_during_rejection_waits_for_rollback(
    cancel_again: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    expire_turn: Final = _turn_clock(monkeypatch)
    started: Final = asyncio.Event()
    finish: Final = asyncio.Event()
    closed: Final = asyncio.Event()

    class Live(httpx.AsyncByteStream):
        async def __aiter__(self) -> AsyncIterator[bytes]:
            yield _stream(_INPUT, _IDLE).content

        async def aclose(self) -> None:
            await asyncio.sleep(0)
            closed.set()

    class DelayedJournal(_Journal):
        async def complete(self, *, submitted: bool = True) -> None:
            started.set()
            await finish.wait()
            await super().complete(submitted=submitted)

    def respond(request: httpx.Request) -> httpx.Response:
        if request.method == "POST":
            return httpx.Response(429, json={"error": {"type": "rate_limit_error"}})
        if request.url.path.endswith("/stream"):
            return httpx.Response(200, stream=Live(), headers={"content-type": "text/event-stream"})
        return httpx.Response(200, json={"status": "idle"})

    journal: Final = DelayedJournal("sesn_private")
    task: Final = asyncio.create_task(_reply(respond, journal))
    task.add_done_callback(lambda _: started.set())
    await started.wait()
    task.cancel()
    if cancel_again:
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        task.cancel()
    expire_turn()
    asyncio.get_running_loop().call_soon(finish.set)
    with pytest.raises(asyncio.CancelledError):
        await task
    assert closed.is_set()
    assert tuple(journal.entries.get_nowait() for _ in range(journal.entries.qsize())) == ("reserve", "rolled back")


@pytest.mark.parametrize("cancelled", (True, False))
async def test_turn_deadline_preserves_cancellation(monkeypatch: pytest.MonkeyPatch, cancelled: bool) -> None:
    expire_turn: Final = _turn_clock(monkeypatch)

    class ExpiringJournal(_Journal):
        async def reserve(self) -> None:
            await super().reserve()
            if cancelled:
                raise asyncio.CancelledError
            expire_turn()
            await asyncio.sleep(0)
            await asyncio.sleep(0)
            pytest.fail("The deadline did not stop the turn")

        async def complete(self, *, submitted: bool = True) -> None:
            expire_turn()
            await asyncio.sleep(0)
            await super().complete(submitted=submitted)

    journal: Final = ExpiringJournal()
    expected: Final = asyncio.CancelledError if cancelled else ManagedAgentError
    with pytest.raises(expected, match=None if cancelled else "timed out"):
        await _reply(lambda _: pytest.fail("Unexpected request"), journal)
    assert tuple(journal.entries.get_nowait() for _ in range(journal.entries.qsize())) == ("reserve", "rolled back")


@pytest.mark.parametrize("error", (httpx.CloseError, ConnectionResetError))
async def test_stream_close_error_preserves_a_completed_turn(error: type[Exception]) -> None:
    class BrokenClose(httpx.AsyncByteStream):
        async def __aiter__(self) -> AsyncIterator[bytes]:
            yield _stream(_INPUT, _OUTPUT, _IDLE).content

        async def aclose(self) -> None:
            raise error("socket closed")

    def respond(request: httpx.Request) -> httpx.Response:
        if request.method == "POST":
            return httpx.Response(200, json={"data": [_INPUT]})
        if request.url.path.endswith("/stream"):
            return httpx.Response(200, stream=BrokenClose(), headers={"content-type": "text/event-stream"})
        return httpx.Response(200, json={"status": "idle"})

    assert await _reply(respond, _Journal("sesn_private")) == (Started("opaque"), "hello")


@pytest.mark.parametrize("rejected", (True, False))
@pytest.mark.parametrize("error", (httpx.ConnectError, httpx.ReadError, asyncio.CancelledError))
async def test_message_response_survives_a_connection_error_at_eof(rejected: bool, error: type[BaseException]) -> None:
    class Reply(httpx.AsyncByteStream):
        async def __aiter__(self) -> AsyncIterator[bytes]:
            yield json.dumps({"error": {"type": "rate_limit_error"}} if rejected else {"data": [_INPUT]}).encode()

        async def aclose(self) -> None:
            raise error("socket closed")

    def respond(request: httpx.Request) -> httpx.Response:
        if request.method == "POST":
            return httpx.Response(429 if rejected else 200, stream=Reply())
        if request.url.path.endswith("/stream"):
            return _stream(_INPUT, _OUTPUT, _IDLE)
        return httpx.Response(200, json={"status": "idle"})

    journal: Final = _Journal("sesn_private")
    if error is asyncio.CancelledError:
        with pytest.raises(asyncio.CancelledError):
            await _reply(respond, journal)
        expected: Final = ("reserve", "rolled back") if rejected else ("reserve",)
        assert tuple(journal.entries.get_nowait() for _ in range(journal.entries.qsize())) == expected
        return
    if rejected:
        with pytest.raises(RequestRejected, match="429"):
            await _reply(respond, journal)
    else:
        assert await _reply(respond, journal) == (Started("opaque"), "hello")
    assert tuple(journal.entries.get_nowait() for _ in range(journal.entries.qsize())) == (
        "reserve",
        "rolled back" if rejected else "done",
    )


async def test_reconnect_timeout_never_reports_an_accepted_message_as_unsent() -> None:
    streams: Final = count()

    def respond(request: httpx.Request) -> httpx.Response:
        if request.method == "POST":
            return httpx.Response(200, json={"data": [_INPUT]})
        if request.url.path.endswith("/stream"):
            if next(streams):
                raise httpx.ConnectTimeout("timeout")
            return _stream(_INPUT, _OUTPUT)
        return httpx.Response(200, json={"status": "idle"})

    journal: Final = _Journal("sesn_private")
    with pytest.raises(ManagedAgentError, match="may still be running"):
        await _reply(respond, journal)
    assert tuple(journal.entries.get_nowait() for _ in range(journal.entries.qsize())) == ("reserve",)


async def test_release_error_does_not_replace_confirmed_success() -> None:
    class InterruptedRelease(_Journal):
        async def complete(self, *, submitted: bool = True) -> None:
            raise OSError("connection lost")

    def respond(request: httpx.Request) -> httpx.Response:
        if request.method == "GET":
            return _stream(_INPUT, _OUTPUT, _IDLE)
        if request.url.path.endswith("/sessions"):
            return httpx.Response(200, json={"id": "sesn_private"})
        return httpx.Response(200, json={"data": [_INPUT]})

    assert await _reply(respond, InterruptedRelease()) == (Started("opaque"), "hello")


def test_registration_accepts_gateway_controls_returned_by_list() -> None:
    settings: Final = {
        "is_public": False,
        "require_trace_id_on_calls_to_agent": True,
        "require_trace_id_on_calls_by_agent": True,
        "max_iterations": 8,
        "max_budget_per_session": 1,
    }
    registered: Final = Registration.model_validate({**_CONFIG.model_dump(), **settings})
    assert registered.agent_id == _CONFIG.agent_id
