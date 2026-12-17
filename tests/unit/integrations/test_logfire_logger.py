import json
from datetime import datetime
from typing import Final

from logfire.testing import CaptureLogfire

from litellm.integrations.logfire_logger import LogfireLevel, LogfireLogger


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
