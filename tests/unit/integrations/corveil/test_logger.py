import asyncio
import gzip
import json
import re
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from types import MappingProxyType
from typing import Final

import httpx
import pytest

import litellm
from litellm._logging import verbose_logger
from litellm.constants import SESSION_ID_GENERATED_METADATA_KEY
from litellm.integrations.corveil import CorveilLogger
from litellm.integrations.corveil import logger as corveil_logger
from litellm.integrations.corveil.conversation import owned_conversation_id
from litellm.integrations.custom_logger import CustomLogger
from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler
from litellm.types.integrations.corveil import CorveilSettings

FAKE_KEY: Final = "sk-citadel-TESTTESTTEST"

FIRST_ASKED: Final = 1_760_000_000.0
FIRST_ANSWERED: Final = FIRST_ASKED + 4
SECOND_ASKED: Final = FIRST_ASKED + 30
SECOND_ANSWERED: Final = FIRST_ASKED + 33
QUESTIONS: Final = (
    "Draft a two-sentence status update on the rollout for the platform team.",
    "Now shorten that update to one sentence and mention Friday's check.",
)
METADATA: Final = MappingProxyType(
    {
        "user_api_key_user_email": "Dana@Example.com",
        "user_api_key_team_alias": "platform",
        "user_api_key_team_id": "team-1",
        "user_api_key_alias": "dana-laptop",
    }
)
# What litellm_params carry when the caller named the conversation. Without request_correlation_in_logs, LiteLLM
# then logs that id as the payload's trace_id, which is how _payload names each conversation.
NAMED: Final = MappingProxyType({"litellm_session_id": "named-by-the-caller"})


def _id(session_id: str, metadata: Mapping[str, object] = METADATA) -> str:
    """The id a session sent with ``metadata``'s key is buffered and uploaded under."""
    return owned_conversation_id(session_id, {"metadata": dict(metadata)})


def _sent_to(request: httpx.Request) -> str:
    """The conversation an upload belongs to: its id without the suffix every upload gets of its own."""
    prefix, suffix = "/api/crow-sessions/litellm-", "/artifacts"
    path: Final = request.url.path
    assert path.startswith(prefix)
    assert path.endswith(suffix)
    conversation_id, upload_suffix = path[len(prefix) : -len(suffix)].split("-")
    assert len(upload_suffix) == 12
    return conversation_id


def _settings(**overrides: object) -> CorveilSettings:
    defaults: Final = CorveilSettings(
        api_key=FAKE_KEY,
        keys_by_email=MappingProxyType({}),
        url="https://corveil.test",
        idle_seconds=60,
    )
    return replace(defaults, **overrides)


class Clock:
    def __init__(self, now: float) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now


class Corveil:
    """A stand-in for Corveil that answers every upload, or every health check, with one status. Nothing leaves the test."""

    def __init__(self, status: int = 201, check_status: int = 200) -> None:
        self.status = status
        self.check_status = check_status
        self.requests: list[httpx.Request] = []

    def handle(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if request.method == "GET":
            return httpx.Response(self.check_status, json={"object": "list", "data": []})
        return httpx.Response(self.status, json={"id": "artifact"})

    def async_client(self) -> AsyncHTTPHandler:
        return AsyncHTTPHandler(client=httpx.AsyncClient(transport=httpx.MockTransport(self.handle)))

    def sync_client(self) -> httpx.Client:
        return httpx.Client(transport=httpx.MockTransport(self.handle))

    def lines(self, index: int = 0) -> list[dict[str, object]]:
        return [json.loads(line) for line in gzip.decompress(self.requests[index].content).decode().splitlines()]


def _unreachable(request: httpx.Request) -> httpx.Response:
    raise httpx.ConnectError("connection refused", request=request)


class Unreachable:
    """A Corveil that cannot be reached, for both the async uploads and the sync flush at exit."""

    @staticmethod
    def async_client() -> AsyncHTTPHandler:
        return AsyncHTTPHandler(client=httpx.AsyncClient(transport=httpx.MockTransport(_unreachable)))

    @staticmethod
    def sync_client() -> httpx.Client:
        return httpx.Client(transport=httpx.MockTransport(_unreachable))


def _logger(corveil: Corveil, clock: Clock, settings: CorveilSettings | None = None) -> CorveilLogger:
    return CorveilLogger(
        settings=settings or _settings(),
        http_client=corveil.async_client(),
        shutdown_client=corveil.sync_client,
        clock=clock,
    )


def _payload(
    conversation_id: str,
    messages: Sequence[Mapping[str, object]],
    answer: str,
    started: float,
    ended: float,
    **fields: object,
) -> dict[str, object]:
    return {
        "trace_id": conversation_id,
        "messages": list(messages),
        "response": {"choices": [{"message": {"role": "assistant", "content": answer}}]},
        "startTime": started,
        "endTime": ended,
        "metadata": dict(METADATA),
        "model": "gpt-5",
        "custom_llm_provider": "openai",
        "call_type": "acompletion",
        "prompt_tokens": 20,
        "completion_tokens": 8,
        "total_tokens": 28,
        "response_cost": 0.0012,
        **fields,
    }


def _two_turns(logger: CorveilLogger, conversation_id: str, **fields: object) -> None:
    first: Final = {"role": "user", "content": QUESTIONS[0]}
    second: Final = {"role": "user", "content": QUESTIONS[1]}
    logger.record(_payload(conversation_id, [first], "answer 1", FIRST_ASKED, FIRST_ANSWERED, **fields), NAMED)
    replayed: Final = [first, {"role": "assistant", "content": "answer 1"}, second]
    logger.record(_payload(conversation_id, replayed, "answer 2", SECOND_ASKED, SECOND_ANSWERED, **fields), NAMED)


def _in_event_loop(test: Callable[[], None]) -> None:
    async def run() -> None:
        test()
        await asyncio.sleep(0)

    asyncio.run(run())


async def _recorded_then_flushed(logger: CorveilLogger, clock: Clock, conversation_id: str, **fields: object) -> None:
    clock.now = SECOND_ANSWERED
    _two_turns(logger, conversation_id, **fields)
    clock.now = SECOND_ANSWERED + 61
    await logger.flush_idle()


def test_a_quiet_conversation_is_uploaded_once_in_the_transcript_shape_corveil_reads() -> None:
    corveil: Final = Corveil()
    clock: Final = Clock(SECOND_ANSWERED)
    logger: Final = _logger(corveil, clock)

    asyncio.run(_recorded_then_flushed(logger, clock, "conv-1"))

    assert len(corveil.requests) == 1
    request: Final = corveil.requests[0]
    assert request.url.host == "corveil.test"
    assert _sent_to(request) == _id("conv-1")
    assert request.headers["Authorization"] == f"Bearer {FAKE_KEY}"
    assert request.headers["Content-Type"] == "application/x-ndjson"
    assert dict(request.url.params) == {
        "harness": "unknown",
        "format": "ndjson",
        "event_count": "5",
        "agent_kind": "litellm",
        "name": "LiteLLM · dana@example.com · platform",
    }
    usage, *turns = corveil.lines()
    assert usage == {
        "type": "litellm_usage",
        "prompt_tokens": 40,
        "completion_tokens": 16,
        "total_tokens": 56,
        "models": ["gpt-5"],
        "requests": 2,
        "cost": 0.0024,
    }
    assert [(turn["type"], turn["timestamp"]) for turn in turns] == [
        ("user", "2025-10-09T08:53:20Z"),
        ("assistant", "2025-10-09T08:53:24Z"),
        ("user", "2025-10-09T08:53:50Z"),
        ("assistant", "2025-10-09T08:53:53Z"),
    ]
    assert [turn["message"]["content"] for turn in turns] == [
        QUESTIONS[0],
        "answer 1",
        QUESTIONS[1],
        [{"type": "text", "text": "answer 2"}],
    ]
    assert logger.conversations == {}


def test_a_conversation_that_is_still_active_is_not_uploaded() -> None:
    corveil: Final = Corveil()
    clock: Final = Clock(SECOND_ANSWERED)
    logger: Final = _logger(corveil, clock)

    async def run() -> None:
        _two_turns(logger, "conv-active")
        clock.now = SECOND_ANSWERED + 59
        await logger.flush_idle()

    asyncio.run(run())

    assert corveil.requests == []
    assert tuple(logger.conversations) == (_id("conv-active"),)


def test_a_claude_code_conversation_is_marked_as_claude() -> None:
    corveil: Final = Corveil()
    clock: Final = Clock(SECOND_ANSWERED)
    logger: Final = _logger(corveil, clock)

    asyncio.run(
        _recorded_then_flushed(
            logger, clock, "conv-claude", call_type="anthropic_messages", custom_llm_provider="anthropic"
        )
    )

    assert dict(corveil.requests[0].url.params)["harness"] == "claude"


def test_requests_are_grouped_by_session_id_when_each_has_its_own_trace_id() -> None:
    corveil: Final = Corveil()
    logger: Final = _logger(corveil, Clock(SECOND_ANSWERED))
    first: Final = {"role": "user", "content": QUESTIONS[0]}

    def record() -> None:
        logger.record(
            _payload("request-1", [first], "answer 1", FIRST_ASKED, FIRST_ANSWERED, session_id="conv-s"), NAMED
        )
        replayed: Final = [first, {"role": "assistant", "content": "answer 1"}, {"role": "user", "content": "more"}]
        logger.record(
            _payload("request-2", replayed, "answer 2", SECOND_ASKED, SECOND_ANSWERED, session_id="conv-s"), NAMED
        )

    _in_event_loop(record)

    assert tuple(logger.conversations) == (_id("conv-s"),)
    assert logger.conversations[_id("conv-s")].calls == 2


def test_a_client_that_resends_only_the_new_question_still_builds_the_whole_conversation() -> None:
    corveil: Final = Corveil()
    clock: Final = Clock(SECOND_ANSWERED)
    logger: Final = _logger(corveil, clock)

    async def run() -> None:
        logger.record(
            _payload("conv-n", [{"role": "user", "content": QUESTIONS[0]}], "a1", FIRST_ASKED, FIRST_ANSWERED), NAMED
        )
        logger.record(
            _payload("conv-n", [{"role": "user", "content": QUESTIONS[1]}], "a2", SECOND_ASKED, SECOND_ANSWERED), NAMED
        )
        clock.now = SECOND_ANSWERED + 61
        await logger.flush_idle()

    asyncio.run(run())

    _, *turns = corveil.lines()
    assert [(turn["type"], turn["timestamp"]) for turn in turns] == [
        ("user", "2025-10-09T08:53:20Z"),
        ("assistant", "2025-10-09T08:53:24Z"),
        ("user", "2025-10-09T08:53:50Z"),
        ("assistant", "2025-10-09T08:53:53Z"),
    ]


def test_traffic_with_message_logging_off_is_not_kept() -> None:
    logger: Final = _logger(Corveil(), Clock(SECOND_ANSWERED))
    redacted: Final = [{"role": "user", "content": "redacted-by-litellm"}]

    _in_event_loop(lambda: logger.record(_payload("conv-r", redacted, "", FIRST_ASKED, FIRST_ANSWERED), NAMED))

    assert logger.conversations == {}


def _warnings(caplog: pytest.LogCaptureFixture, text: str) -> int:
    """How many warnings mention ``text``. The capture handler can see one record twice, so records count once."""
    return len(
        {id(record) for record in caplog.records if record.levelname == "WARNING" and text in record.getMessage()}
    )


def test_a_request_that_names_no_session_is_not_kept_and_says_so_once(caplog: pytest.LogCaptureFixture) -> None:
    """Without a caller's id, LiteLLM's trace_id is new for every request, so grouping by it would keep each alone."""
    logger: Final = _logger(Corveil(), Clock(SECOND_ANSWERED))
    first: Final = {"role": "user", "content": QUESTIONS[0]}

    def record() -> None:
        for trace_id in ("request-1", "request-2", "request-3"):
            logger.record(_payload(trace_id, [first], "answer", FIRST_ASKED, FIRST_ANSWERED), {})

    verbose_logger.addHandler(caplog.handler)
    try:
        with caplog.at_level("WARNING", logger=verbose_logger.name):
            _in_event_loop(record)
    finally:
        verbose_logger.removeHandler(caplog.handler)

    assert logger.conversations == {}
    assert logger.buffered_bytes == 0
    assert _warnings(caplog, "requests that name no session are not sent") == 1


@pytest.mark.parametrize("metadata_key", ["metadata", "litellm_metadata"])
def test_a_session_id_the_proxy_generated_for_one_request_is_not_a_conversation(metadata_key: str) -> None:
    logger: Final = _logger(Corveil(), Clock(SECOND_ANSWERED))
    generated: Final = {"litellm_session_id": "minted", metadata_key: {SESSION_ID_GENERATED_METADATA_KEY: True}}

    _in_event_loop(
        lambda: logger.record(
            _payload("minted", [{"role": "user", "content": QUESTIONS[0]}], "a", FIRST_ASKED, FIRST_ANSWERED),
            generated,
        )
    )

    assert logger.conversations == {}


@pytest.mark.parametrize("session_id", [None, "conv-router"])
def test_router_requests_are_kept_only_when_they_name_a_session(
    monkeypatch: pytest.MonkeyPatch, session_id: str | None
) -> None:
    """
    Drives real requests through litellm's Router, as the proxy does.

    The Router gives every request a litellm_trace_id of its own, which must not count as naming a conversation.
    """
    logger: Final = _logger(Corveil(), Clock(SECOND_ANSWERED))
    seen: list[str] = []
    monkeypatch.setattr(litellm, "callbacks", [logger])
    monkeypatch.setattr(logger, "_warn_unnamed_once", lambda: seen.append("unnamed"))
    router: Final = litellm.Router(
        model_list=[
            {
                "model_name": "chat",
                "litellm_params": {"model": "openai/gpt-4o-mini", "api_key": "sk-unused", "mock_response": "answer"},
            }
        ]
    )
    session: Final = {} if session_id is None else {"litellm_session_id": session_id}

    async def run() -> None:
        _ = await router.acompletion(
            model="chat", messages=[{"role": "user", "content": QUESTIONS[0]}], metadata=dict(METADATA), **session
        )
        deadline: Final = time.monotonic() + 10
        while not seen and not logger.conversations and time.monotonic() < deadline:
            await asyncio.sleep(0.05)

    asyncio.run(run())

    if session_id is None:
        assert (seen, logger.conversations) == (["unnamed"], {})
    else:
        assert (seen, tuple(logger.conversations)) == ([], (_id(session_id),))


def test_images_files_and_long_tool_output_are_compacted_when_recorded() -> None:
    """The buffer holds what will be uploaded, not the request as sent, and a replayed history still lines up."""
    corveil: Final = Corveil()
    clock: Final = Clock(SECOND_ANSWERED)
    logger: Final = _logger(corveil, clock)
    image: Final = {"type": "image_url", "image_url": {"url": "data:image/png;base64," + "A" * 50_000}}
    pdf: Final = {"type": "document", "source": {"type": "base64", "data": "B" * 50_000}}
    tool_result: Final = {"type": "tool_result", "tool_use_id": "t1", "content": "y" * 5000}
    first: Final = [
        {"role": "system", "content": "s" * 10_000},
        {"role": "user", "content": [{"type": "text", "text": QUESTIONS[0]}, image, pdf]},
    ]
    replayed: Final = [
        *first,
        {"role": "assistant", "content": "answer 1", "tool_calls": [{"id": "t1", "arguments": "z" * 10_000}]},
        {"role": "user", "content": [tool_result]},
    ]

    async def run() -> None:
        logger.record(_payload("conv-big", first, "answer 1", FIRST_ASKED, FIRST_ANSWERED), NAMED)
        logger.record(_payload("conv-big", replayed, "answer 2", SECOND_ASKED, SECOND_ANSWERED), NAMED)
        stored = logger.conversations[_id("conv-big")]
        assert stored.calls == 2
        assert [message["role"] for message in stored.messages] == ["system", "user", "assistant", "user"]
        assert stored.size < 3000
        assert logger.buffered_bytes == stored.size
        clock.now = SECOND_ANSWERED + 61
        await logger.flush_idle()

    asyncio.run(run())

    _, opening, answer, tool_turn, _final = corveil.lines()
    assert opening["message"]["content"] == [
        {"type": "text", "text": QUESTIONS[0]},
        {"type": "text", "text": "[image]"},
        {"type": "text", "text": "[document]"},
    ]
    assert answer["message"]["content"] == "answer 1"
    assert tool_turn["message"]["content"] == [
        {"type": "tool_result", "tool_use_id": "t1", "content": "y" * 2000 + "\n[cut 3000 chars]"}
    ]
    assert logger.buffered_bytes == 0


def test_the_buffer_stops_at_its_byte_limit_and_warns_once_until_uploads_make_room(
    caplog: pytest.LogCaptureFixture,
) -> None:
    corveil: Final = Corveil()
    clock: Final = Clock(SECOND_ANSWERED)
    logger: Final = _logger(corveil, clock)

    async def run() -> None:
        _two_turns(logger, "conv-a")
        logger.settings = replace(logger.settings, max_buffered_bytes=logger.buffered_bytes + 10)
        _two_turns(logger, "conv-b")
        _two_turns(logger, "conv-b")
        assert tuple(logger.conversations) == (_id("conv-a"),)
        clock.now = SECOND_ANSWERED + 61
        await logger.flush_idle()
        assert (logger.conversations, logger.buffered_bytes) == ({}, 0)
        _two_turns(logger, "conv-c")
        _two_turns(logger, "conv-d")

    verbose_logger.addHandler(caplog.handler)
    try:
        with caplog.at_level("WARNING", logger=verbose_logger.name):
            asyncio.run(run())
    finally:
        verbose_logger.removeHandler(caplog.handler)

    assert [_sent_to(request) for request in corveil.requests] == [_id("conv-a")]
    assert tuple(logger.conversations) == (_id("conv-c"),)
    assert logger.buffered_bytes == logger.conversations[_id("conv-c")].size
    assert _warnings(caplog, "buffer is full") == 2


def test_the_upload_body_is_built_off_the_event_loop(monkeypatch: pytest.MonkeyPatch) -> None:
    """Serializing and gzipping a long transcript must not stall every other request on the proxy."""
    corveil: Final = Corveil()
    clock: Final = Clock(SECOND_ANSWERED)
    logger: Final = _logger(corveil, clock)
    built_on: Final[list[int]] = []
    build_upload: Final = corveil_logger.build_upload

    def recorded(*args: object, **kwargs: object) -> object:
        built_on.append(threading.get_ident())
        return build_upload(*args, **kwargs)

    monkeypatch.setattr(corveil_logger, "build_upload", recorded)
    asyncio.run(_recorded_then_flushed(logger, clock, "conv-thread"))

    assert len(corveil.requests) == 1
    assert len(built_on) == 1
    assert built_on[0] != threading.get_ident()


@pytest.mark.parametrize(
    ("teams", "kept"),
    [
        (frozenset(), True),
        (frozenset({"team-1"}), True),
        (frozenset({"platform"}), True),
        (frozenset({"other-team"}), False),
    ],
)
def test_only_the_configured_teams_are_kept(teams: frozenset[str], kept: bool) -> None:
    logger: Final = _logger(Corveil(), Clock(SECOND_ANSWERED), _settings(teams=teams))

    _in_event_loop(lambda: _two_turns(logger, "conv-t"))

    assert (_id("conv-t") in logger.conversations) is kept


def test_a_conversation_shorter_than_the_minimum_is_dropped_without_an_upload() -> None:
    corveil: Final = Corveil()
    clock: Final = Clock(FIRST_ANSWERED)
    logger: Final = _logger(corveil, clock)

    async def run() -> None:
        logger.record(
            _payload("conv-1t", [{"role": "user", "content": "hi"}], "hello", FIRST_ASKED, FIRST_ANSWERED), NAMED
        )
        clock.now = FIRST_ANSWERED + 61
        await logger.flush_idle()

    asyncio.run(run())

    assert corveil.requests == []
    assert logger.conversations == {}


@pytest.mark.parametrize(("status", "retried"), [(201, False), (409, False), (401, False), (503, True)])
def test_only_an_answer_that_could_change_is_retried(status: int, retried: bool) -> None:
    corveil: Final = Corveil(status)
    clock: Final = Clock(SECOND_ANSWERED)
    logger: Final = _logger(corveil, clock)

    asyncio.run(_recorded_then_flushed(logger, clock, "conv-retry"))

    assert len(corveil.requests) == 1
    assert logger.conversations == {}
    assert [pending.conversation_id for pending in logger.pending.values()] == ([_id("conv-retry")] if retried else [])
    for kept in logger.pending.values():
        assert kept.attempts == 1
        assert kept.retry_at > clock.now


def test_a_failing_conversation_is_given_up_after_five_attempts() -> None:
    corveil: Final = Corveil(503)
    clock: Final = Clock(SECOND_ANSWERED)
    logger: Final = _logger(corveil, clock)

    async def run() -> None:
        await _recorded_then_flushed(logger, clock, "conv-down")
        for _ in range(10):
            clock.now += 3600
            await logger.flush_idle()

    asyncio.run(run())

    assert len(corveil.requests) == 5
    assert (logger.conversations, logger.pending, logger.buffered_bytes) == ({}, {}, 0)


def test_shutdown_sends_what_is_still_buffered() -> None:
    corveil: Final = Corveil()
    logger: Final = _logger(corveil, Clock(SECOND_ANSWERED))

    _in_event_loop(lambda: _two_turns(logger, "conv-shutdown"))
    logger.flush_all_sync()

    assert [_sent_to(request) for request in corveil.requests] == [_id("conv-shutdown")]


def test_a_dry_run_logs_the_conversation_and_sends_nothing(caplog: pytest.LogCaptureFixture) -> None:
    corveil: Final = Corveil()
    clock: Final = Clock(SECOND_ANSWERED)
    logger: Final = _logger(corveil, clock, _settings(api_key="", dry_run=True))

    verbose_logger.addHandler(caplog.handler)
    try:
        with caplog.at_level("INFO", logger=verbose_logger.name):
            asyncio.run(_recorded_then_flushed(logger, clock, "conv-dry"))
    finally:
        verbose_logger.removeHandler(caplog.handler)

    assert corveil.requests == []
    assert re.search(
        rf"dry run, would send conversation {_id('conv-dry')}-[0-9a-f]{{12}} "
        r"\(LiteLLM user dana@example\.com\): 4 turns, 56 tokens",
        caplog.text,
    )
    assert "cost $0.0024 as LiteLLM reports it" in caplog.text


def test_without_a_key_nothing_is_sent() -> None:
    corveil: Final = Corveil()
    clock: Final = Clock(SECOND_ANSWERED)
    logger: Final = _logger(corveil, clock, _settings(api_key=""))

    asyncio.run(_recorded_then_flushed(logger, clock, "conv-nokey"))
    logger.flush_all_sync()

    assert corveil.requests == []


def test_a_person_with_their_own_key_is_sent_with_it() -> None:
    """Without a shared key only the per-person key can carry the upload, so it reaching Corveil proves it was used."""
    corveil: Final = Corveil()
    clock: Final = Clock(SECOND_ANSWERED)
    settings: Final = _settings(api_key="", keys_by_email=MappingProxyType({"dana@example.com": FAKE_KEY}))
    logger: Final = _logger(corveil, clock, settings)

    asyncio.run(_recorded_then_flushed(logger, clock, "conv-own-key"))

    assert corveil.requests[0].headers["Authorization"] == f"Bearer {FAKE_KEY}"


def test_a_session_id_someone_else_used_first_does_not_send_your_requests_with_their_key() -> None:
    """
    Session ids come from callers, so another user can send yours first.

    Their conversation and yours stay apart, and yours is never sent with the Corveil key of the first sender.
    """
    corveil: Final = Corveil()
    clock: Final = Clock(SECOND_ANSWERED)
    settings: Final = _settings(
        api_key="", keys_by_email=MappingProxyType({"mallory@example.com": FAKE_KEY}), min_user_turns=1
    )
    logger: Final = _logger(corveil, clock, settings)
    mallory: Final = {**METADATA, "user_api_key_user_email": "mallory@example.com", "user_api_key_hash": "hash-m"}
    dana: Final = {**METADATA, "user_api_key_hash": "hash-d"}
    secret: Final = "Dana's question that only Dana's own Corveil may see"
    seeded: Final = [{"role": "user", "content": "hello"}]

    async def run() -> None:
        logger.record(_payload("shared", seeded, "hi", FIRST_ASKED, FIRST_ANSWERED, metadata=mallory), NAMED)
        logger.record(
            _payload(
                "shared", [{"role": "user", "content": secret}], "ok", SECOND_ASKED, SECOND_ANSWERED, metadata=dana
            ),
            NAMED,
        )
        assert set(logger.conversations) == {_id("shared", mallory), _id("shared", dana)}
        clock.now = SECOND_ANSWERED + 61
        await logger.flush_idle()

    asyncio.run(run())

    assert [_sent_to(request) for request in corveil.requests] == [_id("shared", mallory)]
    assert secret not in gzip.decompress(corveil.requests[0].content).decode()


def test_a_long_session_id_is_kept_at_a_fixed_length_and_counted() -> None:
    corveil: Final = Corveil()
    clock: Final = Clock(SECOND_ANSWERED)
    logger: Final = _logger(corveil, clock)
    session_id: Final = "s" * 1_000_000

    def run() -> None:
        logger.record(
            _payload(session_id, [{"role": "user", "content": QUESTIONS[0]}], "a", FIRST_ASKED, FIRST_ANSWERED),
            {"litellm_session_id": session_id},
        )

    _in_event_loop(run)

    assert [len(conversation_id) for conversation_id in logger.conversations] == [32]
    stored: Final = logger.conversations[_id(session_id)]
    assert logger.buffered_bytes == stored.size
    assert 32 < stored.size < 1000


def test_a_transport_failure_is_retried_later() -> None:
    clock: Final = Clock(SECOND_ANSWERED)

    logger: Final = CorveilLogger(
        settings=_settings(),
        http_client=Unreachable.async_client(),
        shutdown_client=Unreachable.sync_client,
        clock=clock,
    )

    asyncio.run(_recorded_then_flushed(logger, clock, "conv-offline"))

    (kept,) = logger.pending.values()
    assert kept.conversation_id == _id("conv-offline")
    assert kept.attempts == 1
    assert kept.retry_at > clock.now


THIRD_QUESTION: Final = "Add that the dashboards move to the new cluster on Monday."


class StoringCorveil:
    """
    A Corveil that keeps the first transcript sent under each id and answers any other under that id with 409.

    ``losing_answers`` uploads are stored but answered with a timeout, and ``held`` keeps every upload open until the
    test sets it.
    """

    def __init__(self, failures: int = 0, losing_answers: int = 0) -> None:
        self.failures = failures
        self.losing_answers = losing_answers
        self.held = asyncio.Event()
        self.held.set()
        self.attempts: list[str] = []
        self.stored: dict[str, list[dict[str, object]]] = {}

    def _answer(self, request: httpx.Request) -> httpx.Response:
        if self.failures:
            self.failures -= 1
            return httpx.Response(503)
        if request.url.path in self.stored:
            return httpx.Response(409)
        self.stored[request.url.path] = [
            json.loads(line) for line in gzip.decompress(request.content).decode().splitlines()
        ]
        if self.losing_answers:
            self.losing_answers -= 1
            raise httpx.ReadTimeout("no answer", request=request)
        return httpx.Response(201)

    async def handle(self, request: httpx.Request) -> httpx.Response:
        self.attempts.append(request.url.path)
        await self.held.wait()
        return self._answer(request)

    def handle_sync(self, request: httpx.Request) -> httpx.Response:
        self.attempts.append(request.url.path)
        return self._answer(request)

    def logger(self, clock: Clock, settings: CorveilSettings | None = None) -> CorveilLogger:
        return CorveilLogger(
            settings=settings or _settings(),
            http_client=AsyncHTTPHandler(client=httpx.AsyncClient(transport=httpx.MockTransport(self.handle))),
            shutdown_client=lambda: httpx.Client(transport=httpx.MockTransport(self.handle_sync)),
            clock=clock,
        )

    def questions(self) -> list[list[object]]:
        """The user turns of each stored transcript, in the order they arrived."""
        return [
            [line["message"]["content"] for line in lines if line["type"] == "user"] for lines in self.stored.values()
        ]

    def usage(self, field: str) -> list[object]:
        return [lines[0][field] for lines in self.stored.values()]


def _third_request(replays_history: bool) -> list[dict[str, str]]:
    third: Final = {"role": "user", "content": THIRD_QUESTION}
    if not replays_history:
        return [third]
    return [
        {"role": "user", "content": QUESTIONS[0]},
        {"role": "assistant", "content": "answer 1"},
        {"role": "user", "content": QUESTIONS[1]},
        {"role": "assistant", "content": "answer 2"},
        third,
    ]


def _record_third(logger: CorveilLogger, clock: Clock, conversation_id: str, replays_history: bool) -> None:
    messages: Final = _third_request(replays_history)
    logger.record(_payload(conversation_id, messages, "answer 3", clock.now, clock.now + 2), NAMED)


async def _until_uploading(corveil: StoringCorveil, attempts: int = 1) -> None:
    for _ in range(500):
        if len(corveil.attempts) >= attempts:
            return
        await asyncio.sleep(0.01)
    raise AssertionError("no upload started")


async def _flush_until_empty(logger: CorveilLogger, clock: Clock) -> None:
    for _ in range(6):
        clock.now += 3600
        await logger.flush_idle()
    assert (logger.conversations, logger.pending, logger.buffered_bytes) == ({}, {}, 0)


def _parts(replays_history: bool) -> list[list[object]]:
    """The user turns Corveil should hold when a third question came after the first two were sent."""
    second: Final = [*QUESTIONS, THIRD_QUESTION] if replays_history else [THIRD_QUESTION]
    return [list(QUESTIONS), second]


def test_a_session_resumed_after_its_upload_is_sent_again_under_an_id_of_its_own() -> None:
    """Corveil keeps one transcript per id, so a second upload under the first one's id would be lost to a 409."""
    clock: Final = Clock(SECOND_ANSWERED)

    async def run() -> StoringCorveil:
        corveil: Final = StoringCorveil()
        logger: Final = corveil.logger(clock)
        await _recorded_then_flushed(logger, clock, "conv-resumed")
        assert (logger.conversations, logger.pending) == ({}, {})
        clock.now += 3600
        _record_third(logger, clock, "conv-resumed", replays_history=True)
        await _flush_until_empty(logger, clock)
        return corveil

    corveil: Final = asyncio.run(run())

    first, second = corveil.attempts
    assert first != second
    assert first.rsplit("-", 1)[0] == second.rsplit("-", 1)[0]
    assert corveil.questions() == _parts(replays_history=True)
    assert corveil.usage("total_tokens") == [56, 28]
    assert corveil.usage("requests") == [2, 1]
    assert corveil.usage("cost") == [0.0024, 0.0012]


def test_two_workers_that_start_a_session_at_the_same_moment_send_their_parts_under_different_ids() -> None:
    corveil: Final = Corveil()

    async def run() -> None:
        for _worker in range(2):
            clock = Clock(SECOND_ANSWERED)
            await _recorded_then_flushed(_logger(corveil, clock), clock, "conv-split")

    asyncio.run(run())

    assert [_sent_to(request) for request in corveil.requests] == [_id("conv-split")] * 2
    assert len({request.url.path for request in corveil.requests}) == 2


@pytest.mark.parametrize("session_id", ["s", "s" * 1_000_000], ids=["short", "1 MB"])
def test_the_uploaded_id_fits_corveils_limit(session_id: str) -> None:
    corveil: Final = Corveil()
    clock: Final = Clock(SECOND_ANSWERED)

    asyncio.run(_recorded_then_flushed(_logger(corveil, clock), clock, session_id))

    assert len(corveil.requests[0].url.path.split("/")[3]) <= 200


@pytest.mark.parametrize("replays_history", [True, False])
@pytest.mark.parametrize(
    ("failures", "losing_answers"),
    [(0, 0), (2, 0), (0, 1)],
    ids=["accepted", "refused twice", "stored but the answer is lost"],
)
def test_a_request_that_arrives_during_an_upload_is_neither_lost_nor_counted_twice(
    replays_history: bool, failures: int, losing_answers: int
) -> None:
    """However the upload in flight ends, the earlier turns arrive once and the new request arrives in the next part."""
    clock: Final = Clock(SECOND_ANSWERED)

    async def run() -> StoringCorveil:
        corveil: Final = StoringCorveil(failures, losing_answers)
        logger: Final = corveil.logger(clock)
        _two_turns(logger, "conv-busy")
        clock.now += 61
        corveil.held.clear()
        flush: Final = asyncio.create_task(logger.flush_idle())
        await _until_uploading(corveil)
        _record_third(logger, clock, "conv-busy", replays_history)
        held: Final = (*logger.conversations.values(), *(pending.conversation for pending in logger.pending.values()))
        assert logger.buffered_bytes == sum(conversation.size for conversation in held)
        corveil.held.set()
        await flush
        await _flush_until_empty(logger, clock)
        return corveil

    corveil: Final = asyncio.run(run())

    assert sorted(corveil.questions(), key=len) == sorted(_parts(replays_history), key=len)
    assert sum(corveil.usage("total_tokens")) == 3 * 28
    assert sum(corveil.usage("requests")) == 3
    assert len(corveil.attempts) == 2 + failures + losing_answers
    assert len(set(corveil.attempts)) == 2


def test_a_request_that_arrives_while_an_upload_waits_to_retry_leaves_that_upload_as_it_was() -> None:
    clock: Final = Clock(SECOND_ANSWERED)

    async def run() -> StoringCorveil:
        corveil: Final = StoringCorveil(losing_answers=1)
        logger: Final = corveil.logger(clock)
        await _recorded_then_flushed(logger, clock, "conv-waiting")
        assert [pending.attempts for pending in logger.pending.values()] == [1]
        _record_third(logger, clock, "conv-waiting", replays_history=False)
        await _flush_until_empty(logger, clock)
        return corveil

    corveil: Final = asyncio.run(run())

    first, retry, second = corveil.attempts
    assert first == retry != second
    assert corveil.questions() == _parts(replays_history=False)
    assert corveil.usage("total_tokens") == [56, 28]


def test_shutdown_sends_an_unanswered_upload_under_the_id_it_already_has() -> None:
    clock: Final = Clock(SECOND_ANSWERED)

    async def run() -> tuple[StoringCorveil, CorveilLogger]:
        corveil: Final = StoringCorveil(losing_answers=1)
        logger: Final = corveil.logger(clock)
        await _recorded_then_flushed(logger, clock, "conv-exit")
        _record_third(logger, clock, "conv-exit", replays_history=False)
        return corveil, logger

    corveil, logger = asyncio.run(run())
    logger.flush_all_sync()

    first, retry, second = corveil.attempts
    assert first == retry != second
    assert corveil.questions() == _parts(replays_history=False)
    assert corveil.usage("total_tokens") == [56, 28]


def test_a_conversation_that_becomes_active_while_it_waits_its_turn_is_not_sent_yet() -> None:
    clock: Final = Clock(SECOND_ANSWERED)

    async def run() -> None:
        corveil: Final = StoringCorveil()
        logger: Final = corveil.logger(clock)
        _two_turns(logger, "conv-first")
        _two_turns(logger, "conv-second")
        clock.now += 61
        corveil.held.clear()
        flush: Final = asyncio.create_task(logger.flush_idle())
        await _until_uploading(corveil)
        _record_third(logger, clock, "conv-second", replays_history=True)
        corveil.held.set()
        await flush

        assert corveil.questions() == [list(QUESTIONS)]
        assert tuple(logger.conversations) == (_id("conv-second"),)
        assert logger.conversations[_id("conv-second")].calls == 3

        clock.now += 61
        await logger.flush_idle()
        assert corveil.questions() == [list(QUESTIONS), [*QUESTIONS, THIRD_QUESTION]]
        assert corveil.usage("requests") == [2, 3]

    asyncio.run(run())


def test_a_key_saved_after_the_logger_started_is_used_without_a_restart(monkeypatch: pytest.MonkeyPatch) -> None:
    """The admin ui writes CORVEIL_API_KEY into the proxy's environment, possibly after the logger was built."""
    monkeypatch.delenv("CORVEIL_API_KEY", raising=False)
    monkeypatch.setenv("CORVEIL_URL", "https://corveil.test/")
    monkeypatch.setenv("CORVEIL_SESSION_IDLE_SECONDS", "60")
    corveil: Final = Corveil()
    clock: Final = Clock(SECOND_ANSWERED)
    logger: Final = CorveilLogger(http_client=corveil.async_client(), shutdown_client=corveil.sync_client, clock=clock)

    async def run() -> None:
        _two_turns(logger, "conv-late-key")
        monkeypatch.setenv("CORVEIL_API_KEY", FAKE_KEY)
        clock.now = SECOND_ANSWERED + 61
        await logger.flush_idle()

    asyncio.run(run())

    assert [(request.url.host, _sent_to(request)) for request in corveil.requests] == [
        ("corveil.test", _id("conv-late-key"))
    ]
    assert corveil.requests[0].headers["Authorization"] == f"Bearer {FAKE_KEY}"


@pytest.mark.parametrize(
    ("check_status", "status", "message"),
    [
        (200, "healthy", None),
        (401, "unhealthy", "Corveil at https://corveil.test rejected CORVEIL_API_KEY (401)"),
        (403, "unhealthy", "Corveil at https://corveil.test rejected CORVEIL_API_KEY (403)"),
        (503, "unhealthy", "Corveil at https://corveil.test answered 503"),
    ],
)
def test_the_health_check_asks_corveil_whether_it_accepts_the_key(
    check_status: int, status: str, message: str | None
) -> None:
    corveil: Final = Corveil(check_status=check_status)
    logger: Final = _logger(corveil, Clock(SECOND_ANSWERED))

    result: Final = asyncio.run(logger.async_health_check())

    assert result == {"status": status, "error_message": message}
    (request,) = corveil.requests
    assert (request.method, str(request.url)) == ("GET", "https://corveil.test/v1/models")
    assert request.headers["Authorization"] == f"Bearer {FAKE_KEY}"


@pytest.mark.parametrize("key_works", [True, False])
def test_the_health_check_is_right_for_a_gateway_only_key(key_works: bool) -> None:
    """
    Corveil's default kind of key may upload conversations and use /v1, but the rest of its API answers it 401.

    A revoked, expired or wrong key gets a 401 everywhere.
    """

    def corveil(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200 if key_works and request.url.path.startswith("/v1/") else 401)

    logger: Final = CorveilLogger(
        settings=_settings(),
        http_client=AsyncHTTPHandler(client=httpx.AsyncClient(transport=httpx.MockTransport(corveil))),
    )

    result: Final = asyncio.run(logger.async_health_check())

    assert result["status"] == ("healthy" if key_works else "unhealthy")


@pytest.mark.parametrize(
    ("check_status", "status", "message"),
    [
        (
            200,
            "healthy",
            "Corveil at https://corveil.test is reachable. Only per-email keys are configured "
            "(CORVEIL_KEYS_BY_EMAIL), and they are not checked",
        ),
        (503, "unhealthy", "Corveil at https://corveil.test answered 503"),
    ],
)
def test_the_health_check_with_only_per_email_keys_says_they_are_not_checked(
    check_status: int, status: str, message: str
) -> None:
    corveil: Final = Corveil(check_status=check_status)
    settings: Final = _settings(api_key="", keys_by_email=MappingProxyType({"dana@example.com": FAKE_KEY}))

    result: Final = asyncio.run(_logger(corveil, Clock(SECOND_ANSWERED), settings).async_health_check())

    assert result == {"status": status, "error_message": message}
    (request,) = corveil.requests
    assert str(request.url) == "https://corveil.test/health"
    assert "Authorization" not in request.headers


def test_the_health_check_without_a_key_does_not_call_corveil() -> None:
    corveil: Final = Corveil()
    logger: Final = _logger(corveil, Clock(SECOND_ANSWERED), _settings(api_key=""))

    result: Final = asyncio.run(logger.async_health_check())

    assert result == {"status": "unhealthy", "error_message": "CORVEIL_API_KEY is not set"}
    assert corveil.requests == []


def test_the_health_check_reports_an_unreachable_corveil() -> None:
    logger: Final = CorveilLogger(
        settings=_settings(),
        http_client=Unreachable.async_client(),
        shutdown_client=Unreachable.sync_client,
    )

    result: Final = asyncio.run(logger.async_health_check())

    assert result == {
        "status": "unhealthy",
        "error_message": "could not reach Corveil at https://corveil.test, ConnectError",
    }


def test_the_callback_name_loads_this_logger() -> None:
    from litellm.litellm_core_utils.litellm_logging import _init_custom_logger_compatible_class

    logger: Final = _init_custom_logger_compatible_class("corveil", internal_usage_cache=None, llm_router=None)

    assert isinstance(logger, CorveilLogger)


def _dashboard_config() -> dict:
    path: Final = Path(litellm.__file__).parent / "integrations" / "callback_configs.json"
    return next(config for config in json.loads(path.read_text()) if config["id"] == "corveil")


def test_corveil_is_offered_in_the_ui_callback_registry() -> None:
    from litellm.proxy._types import AllCallbacks

    entry: Final = AllCallbacks().corveil

    assert entry.litellm_callback_name == "corveil"
    assert entry.ui_callback_name == "Corveil"


def test_the_dashboard_dropdown_asks_for_a_secret_key_and_an_optional_url() -> None:
    entry: Final = _dashboard_config()

    assert entry["displayName"] == "Corveil"
    assert entry["dynamic_params"]["CORVEIL_API_KEY"]["type"] == "password"
    assert entry["dynamic_params"]["CORVEIL_API_KEY"]["required"] is True
    assert entry["dynamic_params"]["CORVEIL_URL"]["required"] is False


def test_the_dropdown_fields_are_the_env_vars_the_logger_reads() -> None:
    assert tuple(_dashboard_config()["dynamic_params"]) == tuple(CustomLogger.get_callback_env_vars("corveil"))


def test_the_dropdown_logo_asset_exists() -> None:
    logo: Final = _dashboard_config()["logo"]
    asset: Final = Path(litellm.__file__).parent / "ui" / "litellm-dashboard" / "public" / "assets" / "logos" / logo

    assert asset.is_file()


def test_litellm_requests_reach_the_conversation(monkeypatch: pytest.MonkeyPatch) -> None:
    """Drives real litellm calls, so the payload fields the logger reads are the ones litellm sends."""
    corveil: Final = Corveil()
    logger: Final = _logger(corveil, Clock(SECOND_ANSWERED))

    monkeypatch.setattr(litellm, "callbacks", [logger])

    async def run() -> int:
        history: list[dict[str, object]] = []
        for index, question in enumerate(QUESTIONS):
            history.append({"role": "user", "content": question})
            response = await litellm.acompletion(
                model="openai/gpt-4o-mini",
                messages=list(history),
                mock_response=f"answer {index + 1}",
                litellm_session_id="conv-live",
                metadata=dict(METADATA),
                api_key="sk-unused",
            )
            history.append({"role": "assistant", "content": response.choices[0].message.content})
        deadline: Final = time.monotonic() + 10
        while time.monotonic() < deadline:
            conversation = logger.conversations.get(_id("conv-live"))
            if conversation is not None and conversation.calls == 2:
                return conversation.calls
            await asyncio.sleep(0.05)
        return 0

    assert asyncio.run(run()) == 2
    conversation: Final = logger.conversations[_id("conv-live")]
    assert conversation.email == "dana@example.com"
    assert conversation.total_tokens > 0
    assert [message["role"] for message in conversation.messages] == ["user", "assistant", "user"]
    assert conversation.final == "answer 2"
