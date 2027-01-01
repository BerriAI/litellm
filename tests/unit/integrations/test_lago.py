import json
from datetime import datetime, timezone
from typing import Final

import httpx
import pytest

import litellm
from litellm.integrations.lago import LagoLogger
from litellm.llms.custom_httpx.http_handler import HTTPHandler
from litellm.types.utils import ModelResponse, Usage

CALL_TIME: Final = datetime(2026, 1, 1, tzinfo=timezone.utc)


@pytest.fixture
def lago_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LAGO_API_KEY", "lago-key")
    monkeypatch.setenv("LAGO_API_BASE", "https://lago.example")
    monkeypatch.setenv("LAGO_API_EVENT_CODE", "llm-usage")
    monkeypatch.delenv("LAGO_API_CHARGE_BY", raising=False)


def test_lago_event_bills_the_response_token_usage_to_the_end_user(lago_env: None) -> None:
    sent: Final[list[httpx.Request]] = []

    def lago(request: httpx.Request) -> httpx.Response:
        sent.append(request)
        return httpx.Response(200, json={})

    logger: Final = LagoLogger()
    logger.sync_http_handler = HTTPHandler(client=httpx.Client(transport=httpx.MockTransport(lago)))
    response: Final = ModelResponse(model="gpt-4o", usage=Usage(prompt_tokens=12, completion_tokens=5, total_tokens=17))

    logger.log_success_event(
        kwargs={
            "model": "gpt-4o",
            "response_cost": 0.002,
            "litellm_params": {"metadata": {}, "proxy_server_request": {"body": {"user": "end-user-1"}}},
        },
        response_obj=response,
        start_time=CALL_TIME,
        end_time=CALL_TIME,
    )

    assert [str(request.url) for request in sent] == ["https://lago.example/api/v1/events"]
    event: Final = json.loads(sent[0].content)["event"]
    assert event["external_subscription_id"] == "end-user-1"
    assert event["code"] == "llm-usage"
    assert event["properties"] == {
        "model": "gpt-4o",
        "response_cost": 0.002,
        "prompt_tokens": 12,
        "completion_tokens": 5,
        "total_tokens": 17,
    }


def _lago_logger_recording_events() -> tuple[LagoLogger, list[httpx.Request]]:
    sent: Final[list[httpx.Request]] = []

    def lago(request: httpx.Request) -> httpx.Response:
        sent.append(request)
        return httpx.Response(200, json={})

    logger: Final = LagoLogger()
    logger.sync_http_handler = HTTPHandler(client=httpx.Client(transport=httpx.MockTransport(lago)))
    return logger, sent


def _log_success(logger: LagoLogger, litellm_params: dict[str, object]) -> None:
    logger.log_success_event(
        kwargs={"model": "gpt-4o", "response_cost": 0.002, "litellm_params": litellm_params},
        response_obj=ModelResponse(model="gpt-4o", usage=Usage(prompt_tokens=12, completion_tokens=5, total_tokens=17)),
        start_time=CALL_TIME,
        end_time=CALL_TIME,
    )


def test_lago_charges_no_one_for_an_end_user_the_proxy_dropped(lago_env: None, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(litellm, "validate_end_user_id_in_db", True)
    logger, sent = _lago_logger_recording_events()

    with pytest.raises(Exception, match="External Customer ID is not set"):
        _log_success(
            logger,
            {
                "metadata": {"user_api_key_end_user_id": None},
                "proxy_server_request": {"body": {"user": "dropped-end-user"}},
            },
        )

    assert sent == []


@pytest.mark.parametrize(
    "metadata_buckets",
    [
        pytest.param({"metadata": {"user_api_key_end_user_id": "kept-end-user"}}, id="metadata"),
        pytest.param(
            {"metadata": {}, "litellm_metadata": {"user_api_key_end_user_id": "kept-end-user"}}, id="litellm_metadata"
        ),
    ],
)
def test_lago_charges_the_end_user_the_proxy_kept(
    lago_env: None, monkeypatch: pytest.MonkeyPatch, metadata_buckets: dict[str, object]
) -> None:
    monkeypatch.setattr(litellm, "validate_end_user_id_in_db", True)
    logger, sent = _lago_logger_recording_events()

    _log_success(logger, {**metadata_buckets, "proxy_server_request": {"body": {"user": "body-end-user"}}})

    assert [json.loads(request.content)["event"]["external_subscription_id"] for request in sent] == ["kept-end-user"]


def test_lago_keeps_charging_the_body_user_when_validation_is_off(
    lago_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "validate_end_user_id_in_db", False)
    logger, sent = _lago_logger_recording_events()

    _log_success(
        logger,
        {
            "metadata": {"user_api_key_end_user_id": "header-end-user"},
            "proxy_server_request": {"body": {"user": "body-end-user"}},
        },
    )

    assert [json.loads(request.content)["event"]["external_subscription_id"] for request in sent] == ["body-end-user"]
