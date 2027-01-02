import asyncio
import base64
import copy
import json
import os
from collections.abc import Iterator
from datetime import datetime, timezone
from typing import Final, cast
from urllib.parse import parse_qs
from unittest.mock import MagicMock

import httpx2 as httpx
import pytest
import respx

import litellm
from litellm.integrations.sqs import SQSLogger
from litellm.types.utils import StandardLoggingPayload


@pytest.fixture(autouse=True)
def _httpx_transport(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    litellm.in_memory_llm_clients_cache.flush_cache()
    yield
    litellm.in_memory_llm_clients_cache.flush_cache()


def _fixed_signing_time() -> datetime:
    return datetime(2025, 1, 1, tzinfo=timezone.utc)


@pytest.mark.asyncio
async def test_async_send_batch_dispatches_queued_payload(
    monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter
) -> None:
    monkeypatch.setattr("botocore.auth.get_current_datetime", _fixed_signing_time)
    monkeypatch.setattr("litellm.aws_sqs_callback_params", {})
    queue_url: Final = "https://sqs.us-east-1.amazonaws.com/123456789012/test-queue"
    sent: Final = asyncio.Event()
    payload: Final = cast(
        StandardLoggingPayload,
        {
            "model": "openai/gpt-5.5",
            "messages": [{"role": "user", "content": "queued request"}],
        },
    )

    async def respond(_request: httpx.Request) -> httpx.Response:
        sent.set()
        return httpx.Response(200)

    route: Final = respx_mock.post(queue_url).mock(side_effect=respond)
    logger: Final = SQSLogger(
        sqs_queue_url=queue_url,
        sqs_region_name="us-east-1",
        sqs_aws_access_key_id="unit-access-key",
        sqs_aws_secret_access_key="unit-secret-key",
    )
    logger.log_queue = [payload]

    await logger.async_send_batch()
    await sent.wait()

    assert route.call_count == 1
    assert json.loads(parse_qs(route.calls.last.request.content.decode())["MessageBody"][0]) == payload


def test_sqs_logger_init_without_encryption(monkeypatch):
    monkeypatch.setattr("litellm.aws_sqs_callback_params", {})
    monkeypatch.setattr(asyncio, "create_task", MagicMock())
    logger = SQSLogger(sqs_queue_url="https://example.com", sqs_region_name="us-west-2")
    assert logger.sqs_queue_url == "https://example.com"
    assert logger.app_crypto is None


def test_sqs_logger_init_with_encryption(monkeypatch):
    monkeypatch.setattr("litellm.aws_sqs_callback_params", {})
    monkeypatch.setattr(asyncio, "create_task", MagicMock())
    key_b64 = base64.b64encode(os.urandom(32)).decode()

    logger = SQSLogger(
        sqs_queue_url="https://example.com",
        sqs_region_name="us-west-2",
        sqs_aws_use_application_level_encryption=True,
        sqs_app_encryption_key_b64=key_b64,
        sqs_app_encryption_aad="tenant=bill",
    )
    assert logger.app_crypto is not None
    assert logger.sqs_app_encryption_aad == "tenant=bill"


def test_sqs_logger_init_with_encryption_missing_key(monkeypatch):
    monkeypatch.setattr("litellm.aws_sqs_callback_params", {})
    monkeypatch.setattr(asyncio, "create_task", MagicMock())
    with pytest.raises(ValueError, match="required when encryption is enabled"):
        SQSLogger(
            sqs_queue_url="https://example.com",
            sqs_region_name="us-west-2",
            sqs_aws_use_application_level_encryption=True,
        )


@pytest.mark.asyncio
async def test_async_log_success_event_adds_to_queue(monkeypatch):
    monkeypatch.setattr("litellm.aws_sqs_callback_params", {})
    monkeypatch.setattr(asyncio, "create_task", MagicMock())
    logger = SQSLogger(sqs_queue_url="https://example.com", sqs_region_name="us-west-2")

    fake_payload = {"some": "data"}
    await logger.async_log_success_event({"standard_logging_object": fake_payload}, None, None, None)
    assert fake_payload in logger.log_queue


@pytest.mark.asyncio
async def test_async_log_failure_event_adds_to_queue(monkeypatch):
    monkeypatch.setattr("litellm.aws_sqs_callback_params", {})
    monkeypatch.setattr(asyncio, "create_task", MagicMock())
    logger = SQSLogger(sqs_queue_url="https://example.com", sqs_region_name="us-west-2")

    fake_payload = {"fail": True}
    await logger.async_log_failure_event({"standard_logging_object": fake_payload}, None, None, None)
    assert fake_payload in logger.log_queue


@pytest.mark.parametrize("hook", ["async_log_success_event", "async_log_failure_event"])
@pytest.mark.asyncio
async def test_strip_base64_queues_a_stripped_copy_and_leaves_the_shared_payload(
    monkeypatch: pytest.MonkeyPatch, hook: str
) -> None:
    monkeypatch.setattr("litellm.aws_sqs_callback_params", {})
    monkeypatch.setattr(asyncio, "create_task", MagicMock())
    logger: Final = SQSLogger(
        sqs_queue_url="https://example.com", sqs_region_name="us-west-2", sqs_strip_base64_files=True
    )
    image: Final = {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}
    pdf: Final = {"type": "file", "file": {"file_data": "data:application/pdf;base64,BBBB"}}
    shared: Final = {
        "id": "shared-payload",
        "messages": [
            {"role": "user", "content": [{"type": "text", "text": "first"}]},
            {
                "role": "user",
                "content": [{"type": "text", "text": "second"}, image],
                "name": "data:image/png;base64,CC",
            },
            {"role": "user", "content": [pdf, {"type": "text", "text": "third"}]},
        ],
    }
    untouched: Final = copy.deepcopy(shared)
    held_messages: Final = shared["messages"]

    await getattr(logger, hook)({"standard_logging_object": shared}, None, None, None)

    assert shared == untouched
    assert shared["messages"] is held_messages
    assert logger.log_queue == [
        {
            "id": "shared-payload",
            "messages": [
                {"role": "user", "content": [{"type": "text", "text": "first"}]},
                {"role": "user", "content": [{"type": "text", "text": "second"}], "name": "[BASE64_REDACTED]"},
                {"role": "user", "content": [{"type": "text", "text": "third"}]},
            ],
        }
    ]


class _RefusesCopy:
    def __copy__(self) -> "_RefusesCopy":
        raise TypeError("this message object cannot be copied")


@pytest.mark.parametrize("hook", ["async_log_success_event", "async_log_failure_event"])
@pytest.mark.asyncio
async def test_strip_base64_still_queues_when_a_message_entry_cannot_be_copied(
    monkeypatch: pytest.MonkeyPatch, hook: str
) -> None:
    monkeypatch.setattr("litellm.aws_sqs_callback_params", {})
    monkeypatch.setattr(asyncio, "create_task", MagicMock())
    logger: Final = SQSLogger(
        sqs_queue_url="https://example.com", sqs_region_name="us-west-2", sqs_strip_base64_files=True
    )
    image: Final = {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}
    shared: Final = {
        "id": "uncopyable-entry",
        "messages": [_RefusesCopy(), {"role": "user", "content": [{"type": "text", "text": "kept"}, image]}],
    }

    await getattr(logger, hook)({"standard_logging_object": shared}, None, None, None)

    assert shared["messages"][1]["content"] == [{"type": "text", "text": "kept"}, image]
    assert logger.log_queue == [
        {"id": "uncopyable-entry", "messages": [{"role": "user", "content": [{"type": "text", "text": "kept"}]}]}
    ]


@pytest.mark.asyncio
async def test_strip_base64_removes_file_and_nontext_entries():
    logger = SQSLogger(sqs_strip_base64_files=True)

    payload = {
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Hello world"},
                    {
                        "type": "image",
                        "file": {"file_data": "data:image/png;base64,AAAA"},
                    },
                    {
                        "type": "file",
                        "file": {"file_data": "data:application/pdf;base64,BBBB"},
                    },
                ],
            },
            {
                "role": "assistant",
                "content": [
                    {"type": "text", "text": "Response"},
                    {
                        "type": "audio",
                        "file": {"file_data": "data:audio/wav;base64,CCCC"},
                    },
                ],
            },
        ]
    }

    stripped = await logger._strip_base64_from_messages(payload)

    assert len(stripped["messages"][0]["content"]) == 1
    assert stripped["messages"][0]["content"][0]["text"] == "Hello world"

    assert len(stripped["messages"][1]["content"]) == 1
    assert stripped["messages"][1]["content"][0]["text"] == "Response"

    for msg in stripped["messages"]:
        for content in msg["content"]:
            assert "file" not in content
            assert content.get("type") == "text"


@pytest.mark.asyncio
async def test_async_send_batch_posts_the_queue_url_and_encoded_payload(
    monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter
) -> None:
    monkeypatch.setattr("botocore.auth.get_current_datetime", _fixed_signing_time)
    monkeypatch.setattr("litellm.aws_sqs_callback_params", {})
    monkeypatch.setattr(asyncio, "create_task", MagicMock())
    queue_url: Final = "https://sqs.us-east-1.amazonaws.com/123456789012/test-queue"
    payload: Final = cast(
        StandardLoggingPayload,
        {
            "model": "openai/gpt-5.5",
            "messages": [{"role": "user", "content": "log this request"}],
            "response": {"choices": [{"message": {"content": "logged"}}]},
        },
    )
    route: Final = respx_mock.post(queue_url).mock(return_value=httpx.Response(200))
    logger: Final = SQSLogger(
        sqs_queue_url=queue_url,
        sqs_region_name="us-east-1",
        sqs_aws_access_key_id="unit-access-key",
        sqs_aws_secret_access_key="unit-secret-key",
    )

    logger.log_queue = [payload]
    await logger.async_send_batch()

    body: Final = parse_qs(route.calls.last.request.content.decode())
    assert route.call_count == 1
    assert body["Action"] == ["SendMessage"]
    assert body["Version"] == ["2012-11-05"]
    assert json.loads(body["MessageBody"][0]) == payload


@pytest.mark.asyncio
async def test_async_send_batch_handles_a_rejected_queue_request(
    monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter
) -> None:
    monkeypatch.setattr("botocore.auth.get_current_datetime", _fixed_signing_time)
    monkeypatch.setattr("litellm.aws_sqs_callback_params", {})
    monkeypatch.setattr(asyncio, "create_task", MagicMock())
    queue_url: Final = "https://sqs.us-east-1.amazonaws.com/123456789012/test-queue"
    payload: Final = cast(
        StandardLoggingPayload,
        {
            "model": "openai/gpt-5.5",
            "messages": [{"role": "user", "content": "log this request"}],
            "response": {"choices": [{"message": {"content": "logged"}}]},
        },
    )
    route: Final = respx_mock.post(queue_url).mock(return_value=httpx.Response(403, text="rejected"))
    logger: Final = SQSLogger(
        sqs_queue_url=queue_url,
        sqs_region_name="us-east-1",
        sqs_aws_access_key_id="unit-access-key",
        sqs_aws_secret_access_key="unit-secret-key",
    )

    logger.log_queue = [payload]
    await logger.async_send_batch()

    body: Final = parse_qs(route.calls.last.request.content.decode())
    assert route.call_count == 1
    assert json.loads(body["MessageBody"][0]) == payload


def _logged_request(label: str) -> StandardLoggingPayload:
    return cast(StandardLoggingPayload, {"model": "openai/gpt-5.5", "messages": [{"role": "user", "content": label}]})


@pytest.mark.asyncio
async def test_flush_keeps_events_for_the_next_flush_when_sqs_fails_to_take_them(
    monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter
) -> None:
    monkeypatch.setattr("botocore.auth.get_current_datetime", _fixed_signing_time)
    monkeypatch.setattr("litellm.aws_sqs_callback_params", {})
    queue_url: Final = "https://sqs.us-east-1.amazonaws.com/123456789012/test-queue"
    throttled_body: Final = "<ErrorResponse><Error><Code>RequestThrottled</Code></Error></ErrorResponse>"
    first_answers: Final[dict[str, httpx.Response | httpx.ReadTimeout]] = {
        "timed out": httpx.ReadTimeout("timed out"),
        "server error": httpx.Response(503),
        "throttled": httpx.Response(400, text=throttled_body),
        "access denied": httpx.Response(
            403, text="<ErrorResponse><Error><Code>AccessDenied</Code></Error></ErrorResponse>"
        ),
    }
    attempts: Final[list[str]] = []
    delivered: Final[list[str]] = []
    logger: Final = SQSLogger(
        sqs_queue_url=queue_url,
        sqs_region_name="us-east-1",
        sqs_aws_access_key_id="unit-access-key",
        sqs_aws_secret_access_key="unit-secret-key",
    )

    async def respond(request: httpx.Request) -> httpx.Response:
        label: Final = json.loads(parse_qs(request.content.decode())["MessageBody"][0])["messages"][0]["content"]
        attempts.append(label)
        if label == "accepted":
            logger.log_queue.append(_logged_request("arrived during the flush"))
        answer: Final = first_answers.pop(label, httpx.Response(200))
        if isinstance(answer, httpx.ReadTimeout):
            raise answer
        if answer.status_code == 200:
            delivered.append(label)
        return answer

    respx_mock.post(queue_url).mock(side_effect=respond)
    logger.log_queue = [
        _logged_request(label) for label in ("timed out", "server error", "accepted", "throttled", "access denied")
    ]

    await logger.flush_queue()
    async with asyncio.timeout(5):
        while len(attempts) < 5:
            await asyncio.sleep(0.01)
    await asyncio.sleep(0.05)

    assert logger.log_queue == [
        _logged_request(label) for label in ("timed out", "server error", "throttled", "arrived during the flush")
    ]

    await logger.flush_queue()

    assert logger.log_queue == []
    assert sorted(delivered) == [
        "accepted",
        "arrived during the flush",
        "server error",
        "throttled",
        "timed out",
    ]
    assert attempts.count("accepted") == 1
    assert attempts.count("access denied") == 1


@pytest.mark.asyncio
async def test_flush_stops_sending_a_backlog_once_sqs_takes_none_of_a_batch(
    monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter
) -> None:
    monkeypatch.setattr("botocore.auth.get_current_datetime", _fixed_signing_time)
    monkeypatch.setattr("litellm.aws_sqs_callback_params", {})
    queue_url: Final = "https://sqs.us-east-1.amazonaws.com/123456789012/test-queue"
    logger: Final = SQSLogger(
        sqs_queue_url=queue_url,
        sqs_region_name="us-east-1",
        sqs_aws_access_key_id="unit-access-key",
        sqs_aws_secret_access_key="unit-secret-key",
        sqs_batch_size=2,
    )
    backlog: Final = [_logged_request(f"request {number}") for number in range(5)]
    logger.log_queue = list(backlog)
    route: Final = respx_mock.post(queue_url).mock(return_value=httpx.Response(503))

    await logger.flush_queue()

    assert route.call_count == 2, "only the first batch of 2 should be tried while SQS is down"
    assert logger.log_queue == backlog

    route.mock(return_value=httpx.Response(200))
    await logger.flush_queue()

    assert route.call_count == 7
    assert logger.log_queue == []


@pytest.mark.asyncio
async def test_flush_resends_one_event_per_flush_while_sqs_stays_down(
    monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter
) -> None:
    monkeypatch.setattr("botocore.auth.get_current_datetime", _fixed_signing_time)
    monkeypatch.setattr("litellm.aws_sqs_callback_params", {})
    queue_url: Final = "https://sqs.us-east-1.amazonaws.com/123456789012/test-queue"
    logger: Final = SQSLogger(
        sqs_queue_url=queue_url,
        sqs_region_name="us-east-1",
        sqs_aws_access_key_id="unit-access-key",
        sqs_aws_secret_access_key="unit-secret-key",
        sqs_batch_size=3,
    )
    backlog: Final = [_logged_request(f"request {number}") for number in range(5)]
    logger.log_queue = list(backlog)
    route: Final = respx_mock.post(queue_url).mock(return_value=httpx.Response(503))

    await logger.flush_queue()
    sends_in_first_flush: Final = route.call_count
    await logger.flush_queue()
    await logger.flush_queue()

    assert sends_in_first_flush == 3
    assert route.call_count == 5, "each flush after the first failed one should resend 1 event, not the whole batch"
    assert logger.log_queue == backlog

    route.mock(return_value=httpx.Response(200))
    await logger.flush_queue()

    assert route.call_count == 10, "once SQS takes the single event, the same flush should send the rest"
    assert logger.log_queue == []


@pytest.mark.asyncio
async def test_flush_gives_up_on_a_send_sqs_never_answers_and_keeps_its_event(
    monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter
) -> None:
    monkeypatch.setattr("botocore.auth.get_current_datetime", _fixed_signing_time)
    monkeypatch.setattr("litellm.aws_sqs_callback_params", {})
    monkeypatch.setattr("litellm.integrations.sqs.SQS_SEND_TIMEOUT_SECONDS", 0.01)
    queue_url: Final = "https://sqs.us-east-1.amazonaws.com/123456789012/test-queue"
    logger: Final = SQSLogger(
        sqs_queue_url=queue_url,
        sqs_region_name="us-east-1",
        sqs_aws_access_key_id="unit-access-key",
        sqs_aws_secret_access_key="unit-secret-key",
    )
    never_answered: Final = asyncio.Event()

    async def hang(_request: httpx.Request) -> httpx.Response:
        await never_answered.wait()
        return httpx.Response(200)

    respx_mock.post(queue_url).mock(side_effect=hang)
    logger.log_queue = [_logged_request("sent to a silent queue")]

    async with asyncio.timeout(5):
        await logger.flush_queue()

    assert logger.log_queue == [_logged_request("sent to a silent queue")]


@pytest.mark.asyncio
async def test_health_check_reports_unhealthy_when_sqs_never_answers(
    monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter
) -> None:
    monkeypatch.setattr("botocore.auth.get_current_datetime", _fixed_signing_time)
    monkeypatch.setattr("litellm.aws_sqs_callback_params", {})
    monkeypatch.setattr("litellm.integrations.sqs.SQS_SEND_TIMEOUT_SECONDS", 0.01)
    queue_url: Final = "https://sqs.us-east-1.amazonaws.com/123456789012/test-queue"
    logger: Final = SQSLogger(
        sqs_queue_url=queue_url,
        sqs_region_name="us-east-1",
        sqs_aws_access_key_id="unit-access-key",
        sqs_aws_secret_access_key="unit-secret-key",
    )
    never_answered: Final = asyncio.Event()

    async def hang(_request: httpx.Request) -> httpx.Response:
        await never_answered.wait()
        return httpx.Response(200)

    respx_mock.post(queue_url).mock(side_effect=hang)

    async with asyncio.timeout(5):
        status: Final = await logger.async_health_check()

    assert status["status"] == "unhealthy"


@pytest.mark.asyncio
async def test_strip_base64_returns_text_only_messages_unchanged() -> None:
    logger: Final = SQSLogger(sqs_strip_base64_files=True)
    payload: Final = {
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Hello world"},
                    {"type": "text", "text": "Keep this sentence"},
                ],
            },
            {"role": "assistant", "content": [{"type": "text", "text": "Response"}]},
        ]
    }

    assert await logger._strip_base64_from_messages(payload) == payload


@pytest.mark.asyncio
async def test_strip_base64_handles_empty_or_missing_messages():
    logger = SQSLogger(sqs_strip_base64_files=True)

    payload_no_messages = {}
    stripped1 = await logger._strip_base64_from_messages(payload_no_messages)
    assert stripped1 == payload_no_messages

    payload_empty = {"messages": []}
    stripped2 = await logger._strip_base64_from_messages(payload_empty)
    assert stripped2 == payload_empty


@pytest.mark.asyncio
async def test_strip_base64_mixed_nested_objects():
    logger = SQSLogger(sqs_strip_base64_files=True)

    payload = {
        "messages": [
            {
                "role": "system",
                "content": [
                    {"type": "text", "text": "Keep me"},
                    {"type": "custom", "metadata": "ignore but non-text"},
                    {"foo": "bar"},
                    {"file": {"file_data": "data:application/pdf;base64,XXX"}},
                ],
                "extra": {"trace_id": "123"},
            }
        ]
    }

    stripped = await logger._strip_base64_from_messages(payload)

    content = stripped["messages"][0]["content"]
    assert len(content) == 2
    assert {"type": "text", "text": "Keep me"} in content
    assert {"foo": "bar"} in content
    assert stripped["messages"][0]["extra"]["trace_id"] == "123"


@pytest.mark.asyncio
async def test_strip_base64_recursive_redaction():
    logger = SQSLogger(sqs_strip_base64_files=True)
    payload = {
        "messages": [
            {
                "content": [
                    {"type": "text", "text": "normal text"},
                    {
                        "type": "text",
                        "text": "data:image/png;base64,iVBORw0KGgoAAAANSUhEUg",
                    },
                    {
                        "type": "text",
                        "text": "Nested: {'data': 'data:application/pdf;base64,AAA...'}",
                    },
                    {"file": {"file_data": "data:application/pdf;base64,AAAA"}},
                    {"metadata": {"preview": "data:audio/mp3;base64,AAAAA=="}},
                ]
            }
        ]
    }

    result = await logger._strip_base64_from_messages(payload)
    content = result["messages"][0]["content"]

    assert not any("file" in c for c in content)
    for c in content:
        if isinstance(c, dict):
            s = json.dumps(c).lower()
            assert "base64," not in s, f"Found real base64 blob in: {s}"


@pytest.mark.asyncio
async def test_strip_base64_preserves_responses_api_input_and_output_text() -> None:
    logger: Final = SQSLogger(sqs_strip_base64_files=True)
    payload: Final = cast(
        StandardLoggingPayload,
        {
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "input_text", "text": "Summarize the attached contract"},
                        {"type": "input_text", "text": "Inline preview: data:image/png;base64,iVBORw0KGgo="},
                        {
                            "type": "input_file",
                            "file_data": "data:application/pdf;base64,JVBERi0xLjQK",
                            "filename": "c.pdf",
                        },
                        {
                            "type": "input_image",
                            "image_url": "data:image/png;base64,AAAA",
                        },
                    ],
                },
                {
                    "role": "assistant",
                    "content": [
                        {"type": "output_text", "text": "Here is the summary."},
                    ],
                },
            ]
        },
    )

    stripped: Final = await logger._strip_base64_from_messages(payload)

    assert stripped["messages"] == [
        {
            "role": "user",
            "content": [
                {"type": "input_text", "text": "Summarize the attached contract"},
                {"type": "input_text", "text": "Inline preview: [BASE64_REDACTED]"},
            ],
        },
        {
            "role": "assistant",
            "content": [
                {"type": "output_text", "text": "Here is the summary."},
            ],
        },
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("queue_status", "queue_url", "expected_status", "expected_error"),
    [
        (200, "https://sqs.us-east-1.amazonaws.com/123456789012/test-queue", "healthy", None),
        (403, "https://sqs.us-east-1.amazonaws.com/123456789012/test-queue", "unhealthy", "status 403"),
        (200, None, "unhealthy", "not sent (ValueError)"),
    ],
    ids=["accepted", "rejected by the queue", "no queue configured"],
)
async def test_async_health_check_reports_whether_the_test_message_was_delivered(
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
    queue_status: int,
    queue_url: str | None,
    expected_status: str,
    expected_error: str | None,
) -> None:
    monkeypatch.setattr("botocore.auth.get_current_datetime", _fixed_signing_time)
    monkeypatch.setattr("litellm.aws_sqs_callback_params", {})
    monkeypatch.setattr(asyncio, "create_task", MagicMock())
    if queue_url is not None:
        respx_mock.post(queue_url).mock(return_value=httpx.Response(queue_status))
    logger: Final = SQSLogger(
        sqs_queue_url=queue_url,
        sqs_region_name="us-east-1",
        sqs_aws_access_key_id="unit-access-key",
        sqs_aws_secret_access_key="unit-secret-key",
    )

    health: Final = await logger.async_health_check()

    assert health["status"] == expected_status
    assert (health["error_message"] is None) if expected_error is None else (expected_error in health["error_message"])
    assert "123456789012" not in str(health["error_message"])
