import json
from datetime import datetime, timezone

import pytest

from litellm.repositories.spend_log_insert import encode_spend_logs


@pytest.mark.parametrize(
    "rows",
    [(), ({"request_id": "request", "unknown_column": 1},), ({"request_id": "first"}, {"spend": 1})],
)
def test_insert_rejects_empty_unknown_or_inconsistent_columns(rows):
    with pytest.raises(ValueError, match="Spend log insert requires"):
        encode_spend_logs(rows)


def test_insert_keeps_json_and_timestamps_in_bound_data():
    timestamp = datetime(2026, 11, 2, tzinfo=timezone.utc)
    request_id = "request'); DROP TABLE unrelated; --"
    encoded = encode_spend_logs(
        (
            {
                "request_id": request_id,
                "startTime": timestamp,
                "metadata": '{"project":"project"}',
                "request_tags": '["tag"]',
                "messages": '[{"role":"user","content":"hello"}]',
            },
        )
    )
    row = json.loads(encoded)[0]
    assert row["request_id"] == request_id
    assert row["startTime"] == timestamp.isoformat()
    assert row["metadata"] == {"project": "project"}
    assert row["request_tags"] == ["tag"]
    assert row["messages"] == [{"role": "user", "content": "hello"}]
