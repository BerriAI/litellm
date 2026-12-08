import asyncio
from collections.abc import Callable, Mapping
from datetime import datetime, timezone
from typing import Final

import httpx
import pytest
from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import (
    ExportTraceServiceRequest,
    ExportTraceServiceResponse,
)
from opentelemetry.proto.trace.v1.trace_pb2 import Span

from litellm.integrations.lens.collection import CollectionDecision, CollectionMode, LensSubject
from litellm.integrations.lens.exporter import MAX_BUFFER_EVENTS, MAX_EVENT_BYTES
from litellm.integrations.lens.gateway_callback import (
    RECEIPT_SECONDS,
    GatewayLensLogger,
    default_gateway_message_content,
)
from litellm.integrations.lens.policy import LENS_LOGGING_POLICY_PARAM, CollectionSnapshot, LensLoggingPolicy
from tests.unit.integrations.lens.collection_database import CollectionDatabase

STARTED: Final = datetime(2026, 1, 1, tzinfo=timezone.utc)
OWNER: Final = LensSubject(key_id="example-key-hash", user_id="owner", team_id="team")
MESSAGES: Final = (
    {"role": "user", "content": "First turn"},
    {"role": "assistant", "content": "First reply"},
    {"role": "user", "content": "Second turn"},
)


async def _no_wait(_seconds: float) -> None:
    return None


def _call(
    call_id: str = "call",
    *,
    subject: LensSubject | None = OWNER,
    admission: CollectionSnapshot | None = None,
    content: str = "A reply",
    reached_provider: bool = True,
) -> dict[str, object]:
    return {
        "call_type": "acompletion",
        "api_call_start_time": STARTED if reached_provider else None,
        "litellm_params": {
            "litellm_session_id": "conversation",
            LENS_LOGGING_POLICY_PARAM: LensLoggingPolicy(True, "owner", subject, admission),
        },
        "standard_logging_object": {
            "id": call_id,
            "model": "test-model",
            "call_type": "acompletion",
            "session_id": "",
            "messages": list(MESSAGES),
            "response": {
                "id": call_id,
                "model": "test-model",
                "choices": [{"message": {"role": "assistant", "content": content}}],
            },
            "prompt_tokens": 3,
            "completion_tokens": 2,
        },
    }


class Lens:
    """Stands in for the Lens trace endpoint and keeps every span it accepted."""

    def __init__(self, statuses: tuple[int, ...] = ()) -> None:
        self.statuses: Final = list(statuses)
        self.posts = 0
        self.spans: Final[list[Span]] = []
        self.attempts: Final[list[tuple[tuple[bytes, bytes], ...]]] = []

    def receive(self, request: httpx.Request) -> httpx.Response:
        self.posts += 1
        status: Final = self.statuses.pop(0) if self.statuses else 200
        batch: Final = ExportTraceServiceRequest.FromString(request.content)
        sent: Final = [span for resource in batch.resource_spans for span in resource.scope_spans[0].spans]
        self.attempts.append(tuple((span.trace_id, span.span_id) for span in sent))
        if status == 200:
            self.spans.extend(sent)
        return httpx.Response(status, content=ExportTraceServiceResponse().SerializeToString())

    def attributes(self) -> list[dict[str, str]]:
        return [{a.key: a.value.string_value for a in span.attributes} for span in self.spans]


async def _delivered(
    calls: list[dict[str, object]],
    *,
    lens: Lens,
    database: CollectionDatabase,
    settings: Mapping[str, object] | None = None,
    clock: Callable[[], float] = lambda: 0.0,
    failed: bool = False,
) -> GatewayLensLogger:
    async def decide(subjects: tuple[LensSubject, ...]) -> Mapping[LensSubject, CollectionDecision]:
        from litellm.integrations.lens.collection import collection_decisions

        try:
            return await collection_decisions(database, subjects, automatic=True)
        except OSError:
            return {}

    async with httpx.AsyncClient(
        base_url="https://lens.example", transport=httpx.MockTransport(lens.receive)
    ) as client:
        logger: Final = GatewayLensLogger(
            client,
            database,
            settings if settings is not None else {"message_logging": True},
            decide=decide,
            configured=lambda: database.settings() if database.mode is not None else None,
            sleep=_no_wait,
            clock=clock,
        )
        logger.start()
        log: Final = logger.async_log_failure_event if failed else logger.async_log_success_event
        for call in calls:
            await log(call, None, STARTED, STARTED)
        await logger.aclose()
    return logger


@pytest.mark.asyncio
async def test_a_burst_of_calls_reaches_lens_in_one_request_after_one_policy_read() -> None:
    lens: Final = Lens()
    database: Final = CollectionDatabase("everyone", {})
    logger: Final = await _delivered([_call(f"call-{i}") for i in range(200)], lens=lens, database=database)
    assert (len(lens.spans), lens.posts, database.decision_reads) == (200, 1, 1)
    assert (logger.spans_sent, logger.spans_dropped) == (200, 0)
    assert len({span.trace_id for span in lens.spans}) == 200
    assert all(not span.parent_span_id for span in lens.spans)
    assert {attributes["session.id"] for attributes in lens.attributes()} == {"conversation"}


@pytest.mark.asyncio
async def test_the_logging_callback_returns_while_lens_is_still_answering() -> None:
    release: Final = asyncio.Event()
    reached: Final = asyncio.Event()

    async def slow(_request: httpx.Request) -> httpx.Response:
        reached.set()
        await release.wait()
        return httpx.Response(200, content=ExportTraceServiceResponse().SerializeToString())

    database: Final = CollectionDatabase("everyone", {})

    async def decide(subjects: tuple[LensSubject, ...]) -> Mapping[LensSubject, CollectionDecision]:
        return dict.fromkeys(subjects, CollectionDecision(enabled=True, source="gateway"))

    async with httpx.AsyncClient(base_url="https://lens.example", transport=httpx.MockTransport(slow)) as client:
        logger: Final = GatewayLensLogger(
            client, database, {}, decide=decide, configured=database.settings, sleep=_no_wait
        )
        logger.start()
        await logger.async_log_success_event(_call("first"), None, STARTED, STARTED)
        await reached.wait()
        await logger.async_log_success_event(_call("second"), None, STARTED, STARTED)
        assert (logger.spans_sent, len(logger.queue)) == (0, 1)
        release.set()
        await logger.aclose()
    assert (logger.spans_sent, logger.spans_dropped) == (2, 0)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("at_start", "at_delivery", "deployment", "captured"),
    (
        (True, True, None, True),
        (False, True, None, False),
        (True, False, None, False),
        (None, True, None, True),
        (True, True, "NO_CONTENT", False),
    ),
    ids=("allowed-throughout", "off-at-start", "turned-off-before-delivery", "no-start-record", "deployment-redacts"),
)
async def test_prompts_and_replies_are_sent_only_if_capture_was_on_from_start_to_delivery(
    at_start: bool | None,
    at_delivery: bool,
    deployment: str | None,
    captured: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if deployment is not None:
        monkeypatch.setenv("OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT", deployment)
    lens: Final = Lens()
    database: Final = CollectionDatabase("everyone", {})
    database.message_content = at_delivery
    admission: Final = None if at_start is None else CollectionSnapshot(paused=False, message_content=at_start)
    await _delivered([_call(admission=admission)], lens=lens, database=database, settings={})
    (attributes,) = lens.attributes()
    assert ("gen_ai.output.messages" in attributes, "gen_ai.input.messages" in attributes) == (captured, captured)
    if captured:
        assert "Second turn" in attributes["gen_ai.input.messages"]
        assert "First turn" not in attributes["gen_ai.input.messages"]
    assert lens.spans[0].attributes and attributes["gen_ai.request.model"] == "test-model"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("mode", "admission", "subject", "reached_provider", "sent"),
    (
        ("everyone", None, OWNER, True, 1),
        (None, None, OWNER, True, 0),
        ("paused", None, OWNER, True, 0),
        ("everyone", CollectionSnapshot(paused=True, message_content=None), OWNER, True, 0),
        ("everyone", None, None, True, 0),
        ("everyone", None, OWNER, False, 0),
        ("selected", None, OWNER, True, 0),
        ("selected", None, LensSubject(user_id="enrolled"), True, 1),
    ),
    ids=(
        "everyone",
        "never-configured",
        "paused",
        "started-while-paused",
        "unauthenticated",
        "never-reached-a-provider",
        "selected-not-enrolled",
        "selected-enrolled",
    ),
)
async def test_a_call_is_traced_only_when_the_gateway_policy_covers_it(
    mode: CollectionMode | None,
    admission: CollectionSnapshot | None,
    subject: LensSubject | None,
    reached_provider: bool,
    sent: int,
) -> None:
    lens: Final = Lens()
    database: Final = CollectionDatabase(mode, {"enrolled": {"user_setting": True}})
    logger: Final = await _delivered(
        [_call(subject=subject, admission=admission, reached_provider=reached_provider)], lens=lens, database=database
    )
    assert (len(lens.spans), logger.spans_dropped) == (sent, 0)


@pytest.mark.asyncio
async def test_an_unreadable_policy_drops_the_traces_and_counts_them() -> None:
    lens: Final = Lens()
    database: Final = CollectionDatabase("everyone", {})
    database.available = False
    logger: Final = await _delivered([_call("one"), _call("two")], lens=lens, database=database)
    assert (lens.posts, logger.spans_dropped, logger.last_error) == (0, 2, "collection policy unavailable")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("statuses", "posts", "sent", "dropped"),
    (((503, 429, 200), 3, 1, 0), ((503, 503, 503), 3, 0, 1), ((400,), 1, 0, 1)),
    ids=("recovers", "gives-up", "rejected"),
)
async def test_transient_lens_failures_are_retried_and_lasting_ones_are_counted(
    statuses: tuple[int, ...], posts: int, sent: int, dropped: int
) -> None:
    lens: Final = Lens(statuses)
    logger: Final = await _delivered([_call()], lens=lens, database=CollectionDatabase("everyone", {}))
    assert (lens.posts, logger.spans_sent, logger.spans_dropped) == (posts, sent, dropped)


@pytest.mark.asyncio
async def test_failed_calls_are_traced_as_errors() -> None:
    lens: Final = Lens()
    await _delivered([_call()], lens=lens, database=CollectionDatabase("everyone", {}), failed=True)
    assert lens.spans[0].status.code == 2


@pytest.mark.asyncio
async def test_key_identity_is_left_out_when_the_deployment_redacts_it(monkeypatch: pytest.MonkeyPatch) -> None:
    identified: Final = Lens()
    await _delivered([_call()], lens=identified, database=CollectionDatabase("everyone", {}))
    monkeypatch.setattr("litellm.redact_user_api_key_info", True)
    redacted: Final = Lens()
    await _delivered([_call()], lens=redacted, database=CollectionDatabase("everyone", {}))
    assert identified.attributes()[0]["litellm.api_key.hash"] == "example-key-hash"
    assert identified.attributes()[0]["litellm.metadata.user_api_key_user_id"] == "owner"
    assert not {key for key in redacted.attributes()[0] if key.startswith(("litellm.api_key", "litellm.team"))}
    assert "litellm.metadata.user_api_key_user_id" not in redacted.attributes()[0]


@pytest.mark.asyncio
async def test_a_conversation_over_the_export_budget_is_traced_without_its_content() -> None:
    lens: Final = Lens()
    database: Final = CollectionDatabase("everyone", {})
    database.message_content = True
    logger: Final = await _delivered([_call(content="x" * (MAX_EVENT_BYTES + 1))], lens=lens, database=database)
    (attributes,) = lens.attributes()
    assert "gen_ai.output.messages" not in attributes and "gen_ai.input.messages" not in attributes
    assert (attributes["gen_ai.request.model"], logger.spans_dropped) == ("test-model", 0)


@pytest.mark.asyncio
async def test_the_latest_delivery_is_recorded_at_most_once_per_interval() -> None:
    now: Final = [0.0]
    database: Final = CollectionDatabase("everyone", {})
    lens: Final = Lens()

    async def decide(subjects: tuple[LensSubject, ...]) -> Mapping[LensSubject, CollectionDecision]:
        return dict.fromkeys(subjects, CollectionDecision(enabled=True, source="gateway"))

    async def deliver_each(_seconds: float) -> None:
        await asyncio.sleep(0)

    async with httpx.AsyncClient(
        base_url="https://lens.example", transport=httpx.MockTransport(lens.receive)
    ) as client:
        logger: Final = GatewayLensLogger(
            client, database, {}, decide=decide, configured=database.settings, sleep=deliver_each, clock=lambda: now[0]
        )
        logger.start()
        for index, elapsed in enumerate((0.0, RECEIPT_SECONDS / 2, RECEIPT_SECONDS)):
            now[0] = elapsed
            await logger.async_log_success_event(_call(f"call-{index}"), None, STARTED, STARTED)
            while logger.spans_sent <= index:
                await asyncio.sleep(0)
        await logger.aclose()
    assert (len(lens.spans), len(database.receipts)) == (3, 2)
    assert {receipt["span_id"] for receipt in database.receipts} <= {span.span_id.hex() for span in lens.spans}


@pytest.mark.asyncio
async def test_a_full_buffer_drops_new_traces_instead_of_growing() -> None:
    database: Final = CollectionDatabase("everyone", {})
    async with httpx.AsyncClient(
        base_url="https://lens.example", transport=httpx.MockTransport(Lens().receive)
    ) as client:
        logger: Final = GatewayLensLogger(client, database, {}, configured=database.settings)
        for index in range(MAX_BUFFER_EVENTS + 5):
            await logger.async_log_success_event(_call(f"call-{index}"), None, STARTED, STARTED)
        assert (len(logger.queue), logger.spans_dropped) == (MAX_BUFFER_EVENTS, 5)
        await logger.aclose()
    assert logger.spans_dropped == MAX_BUFFER_EVENTS + 5


@pytest.mark.parametrize(("mode", "included"), [("NO_CONTENT", False), ("true", False), ("SPAN_ONLY", True)])
def test_gateway_content_default_respects_the_deployment_span_capture_mode(
    mode: str, included: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT", mode)
    assert default_gateway_message_content({"message_logging": True}) is included
    assert not default_gateway_message_content({"message_logging": False})


@pytest.mark.asyncio
async def test_a_record_that_cannot_be_read_is_counted_and_does_not_stop_later_traces() -> None:
    lens: Final = Lens()
    unreadable: Final = {
        **_call("unreadable"),
        "standard_logging_object": {"id": "unreadable", "metadata": "not-a-mapping"},
    }
    logger: Final = await _delivered(
        [unreadable, _call("readable")], lens=lens, database=CollectionDatabase("everyone", {})
    )
    assert (len(lens.spans), logger.spans_sent, logger.spans_dropped) == (1, 1, 1)
    assert lens.attributes()[0]["litellm.call_id"] == "readable"


@pytest.mark.asyncio
async def test_a_retried_delivery_reuses_each_calls_identity_so_lens_can_recognize_the_repeat() -> None:
    lens: Final = Lens((503, 200))
    await _delivered([_call("first"), _call("second")], lens=lens, database=CollectionDatabase("everyone", {}))
    first_try, second_try = lens.attempts
    assert first_try == second_try and len(set(first_try)) == 2
