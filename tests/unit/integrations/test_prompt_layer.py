import json
from collections.abc import Mapping
from datetime import datetime, timezone
from typing import Final

import httpx
import pytest

import litellm
from litellm.integrations.prompt_layer import PromptLayerLogger
from litellm.llms.custom_httpx.http_handler import HTTPHandler

CALL_TIME: Final = datetime(2026, 1, 1, tzinfo=timezone.utc)
REQUEST_KWARGS: Final = {
    "model": "gpt-4o",
    "messages": [{"role": "user", "content": "hi"}],
    "optional_params": {"temperature": 0.2},
    "litellm_params": {"metadata": {"pl_tags": ["prod"], "team": "search", "_otel_internal": {"spans_logged": {}}}},
}


def _log_to_promptlayer(
    monkeypatch: pytest.MonkeyPatch, track_request_body: object, request_kwargs: Mapping[str, object] = REQUEST_KWARGS
) -> tuple[list[tuple[str, object]], list[str]]:
    posted: Final[list[tuple[str, object]]] = []
    logged: Final[list[str]] = []

    def promptlayer(request: httpx.Request) -> httpx.Response:
        posted.append((request.url.path, json.loads(request.content)))
        if request.url.path == "/rest/track-request":
            return httpx.Response(200, json=track_request_body)
        return httpx.Response(200, json={"success": True})

    monkeypatch.setenv("PROMPTLAYER_API_KEY", "pl-key")
    monkeypatch.setattr(
        litellm, "module_level_client", HTTPHandler(client=httpx.Client(transport=httpx.MockTransport(promptlayer)))
    )
    PromptLayerLogger().log_event(
        kwargs=request_kwargs,
        response_obj={"id": "chatcmpl-1"},
        start_time=CALL_TIME,
        end_time=CALL_TIME,
        print_verbose=logged.append,
    )
    return posted, logged


def test_prompt_layer_tracks_metadata_under_the_request_id_it_got_back(monkeypatch: pytest.MonkeyPatch) -> None:
    posted, _ = _log_to_promptlayer(monkeypatch, {"success": True, "request_id": 42})

    assert [path for path, _ in posted] == ["/rest/track-request", "/rest/track-metadata"]
    track_request: Final = posted[0][1]
    assert isinstance(track_request, dict)
    assert track_request["tags"] == ["prod"]
    assert track_request["kwargs"] == {
        "model": "gpt-4o",
        "messages": [{"role": "user", "content": "hi"}],
        "temperature": 0.2,
    }
    assert posted[1][1] == {"request_id": 42, "api_key": "pl-key", "metadata": {"team": "search"}}


def test_prompt_layer_sends_nothing_for_a_request_whose_metadata_is_none(monkeypatch: pytest.MonkeyPatch) -> None:
    posted, _ = _log_to_promptlayer(
        monkeypatch,
        {"success": True, "request_id": 42},
        {**REQUEST_KWARGS, "litellm_params": {"metadata": None}},
    )

    assert posted == [], "a call with no metadata reached PromptLayer, which it never did before this log was restored"


@pytest.mark.parametrize(
    ("track_request_body", "logged_error"),
    [
        ({"success": False, "request_id": 42}, "Promptlayer did not successfully log the response!"),
        (["success", "request_id"], "'list' object has no attribute 'get'"),
    ],
)
def test_prompt_layer_skips_metadata_and_logs_the_error_when_tracking_did_not_succeed(
    monkeypatch: pytest.MonkeyPatch, track_request_body: object, logged_error: str
) -> None:
    posted, logged = _log_to_promptlayer(monkeypatch, track_request_body)

    assert [path for path, _ in posted] == ["/rest/track-request"]
    assert logged_error in logged[-1]


_TEXT_PART: Final = {"type": "text", "text": "What is in this picture?"}
_IMAGE_PART: Final = {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0KGgoAAAANSUhEUg=="}}


@pytest.mark.parametrize(
    ("strip_files", "logged_content"),
    [(True, [_TEXT_PART]), (False, [_TEXT_PART, _IMAGE_PART])],
)
def test_prompt_layer_tracked_messages_drop_attachments_only_when_strip_base64_files_from_logs_is_on(
    monkeypatch: pytest.MonkeyPatch, strip_files: bool, logged_content: list[dict[str, object]]
) -> None:
    monkeypatch.setattr(litellm, "strip_base64_files_from_logs", strip_files)
    request_kwargs: Final = {**REQUEST_KWARGS, "messages": [{"role": "user", "content": [_TEXT_PART, _IMAGE_PART]}]}

    posted, logged = _log_to_promptlayer(monkeypatch, {"success": True}, request_kwargs)

    assert [path for path, _ in posted] == ["/rest/track-request"], logged
    track_request: Final = posted[0][1]
    assert isinstance(track_request, dict)
    assert track_request["kwargs"]["messages"] == [{"role": "user", "content": logged_content}]


def test_prompt_layer_tracks_the_metadata_of_a_request_that_carries_the_callers_otel_span(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    request_kwargs: Final = {
        **REQUEST_KWARGS,
        "litellm_params": {"metadata": {"team": "search", "litellm_parent_otel_span": object()}},
    }

    posted, logged = _log_to_promptlayer(monkeypatch, {"success": True, "request_id": 42}, request_kwargs)

    assert posted[1:] == [
        ("/rest/track-metadata", {"request_id": 42, "api_key": "pl-key", "metadata": {"team": "search"}})
    ], logged
