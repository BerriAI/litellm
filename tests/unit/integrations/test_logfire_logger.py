import json
import sys
from collections.abc import Mapping
from datetime import datetime, timedelta, timezone
from types import ModuleType, SimpleNamespace
from typing import Final

import pytest
from logfire.testing import CaptureLogfire

import litellm
from litellm.integrations.logfire_logger import LogfireLevel, LogfireLogger

_CHART_QUESTION: Final = {"type": "text", "text": "What does this chart show?"}
_CHART_IMAGE: Final = {"type": "image_url", "image_url": {"url": "data:image/png;base64,QUJD"}}
_CHART_TOOL_NOTE: Final = {"type": "text", "text": "Rendered the chart."}
_CHART_TOOL_IMAGE: Final = {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "QUJD"}}
_MESSAGES_WITH_ATTACHMENTS: Final = [
    {
        "role": "user",
        "content": [
            _CHART_QUESTION,
            _CHART_IMAGE,
            {"type": "tool_result", "tool_use_id": "toolu_chart", "content": [_CHART_TOOL_NOTE, _CHART_TOOL_IMAGE]},
        ],
    }
]
_MESSAGES_WITHOUT_ATTACHMENTS: Final = [
    {
        "role": "user",
        "content": [
            _CHART_QUESTION,
            {"type": "tool_result", "tool_use_id": "toolu_chart", "content": [_CHART_TOOL_NOTE]},
        ],
    }
]
_FIXED_START: Final = datetime(2026, 1, 1, tzinfo=timezone.utc)


def _span_data_sent_to_logfire(
    monkeypatch: pytest.MonkeyPatch, kwargs: Mapping[str, object]
) -> list[Mapping[str, object]]:
    sent: Final[list[Mapping[str, object]]] = []  # mutable-ok: captures what the Logfire SDK receives
    logfire: Final = ModuleType("logfire")
    logfire.DEFAULT_LOGFIRE_INSTANCE = SimpleNamespace(config=SimpleNamespace(send_to_logfire=False))
    logfire.with_settings = lambda custom_scope_suffix: SimpleNamespace(
        info=lambda message_template, **span_data: sent.append(span_data)
    )
    monkeypatch.setitem(sys.modules, "logfire", logfire)

    LogfireLogger().log_event(
        kwargs=kwargs,
        start_time=_FIXED_START,
        end_time=_FIXED_START + timedelta(seconds=1),
        print_verbose=lambda message: None,
        level=LogfireLevel.INFO,
        response_obj={"id": "chatcmpl-chart", "usage": {}},
    )
    return sent


@pytest.mark.parametrize(
    ("strip", "exported_messages"),
    [(True, _MESSAGES_WITHOUT_ATTACHMENTS), (False, _MESSAGES_WITH_ATTACHMENTS)],
    ids=["strip_on", "strip_off"],
)
def test_logfire_request_messages_drop_attachments_only_when_strip_base64_files_from_logs_is_on(
    monkeypatch: pytest.MonkeyPatch, strip: bool, exported_messages: list[dict[str, object]]
) -> None:
    monkeypatch.setattr(litellm, "strip_base64_files_from_logs", strip)

    sent: Final = _span_data_sent_to_logfire(
        monkeypatch,
        {
            "model": "gpt-4o",
            "call_type": "completion",
            "messages": _MESSAGES_WITH_ATTACHMENTS,
            "litellm_params": {"metadata": {}},
        },
    )

    assert [span_data["request_data"]["messages"] for span_data in sent] == [exported_messages]


def test_logfire_leaves_out_the_markers_otel_keeps_in_the_request_metadata(capfire: CaptureLogfire) -> None:
    LogfireLogger().log_event(
        kwargs={
            "model": "gpt-4o-mini",
            "call_type": "acompletion",
            "messages": [{"role": "user", "content": "hi"}],
            "litellm_params": {"metadata": {"team": "search", "_otel_internal": {"spans_logged": {}}}},
        },
        response_obj={"id": "chatcmpl-1", "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}},
        start_time=datetime(2026, 1, 1),
        end_time=datetime(2026, 1, 1),
        print_verbose=print,
        level=LogfireLevel.INFO,
    )

    (span,) = capfire.exporter.exported_spans_as_dict()
    request_data: Final = json.loads(str(span["attributes"]["request_data"]))
    assert request_data["metadata"] == {"team": "search"}
