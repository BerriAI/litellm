from datetime import datetime, timezone

from litellm.proxy.db.health_check_latest import LatestHealthCheckRow


def test_latest_health_check_row_handles_non_json_details_string():
    now = datetime.now(timezone.utc)
    row = LatestHealthCheckRow(
        health_check_id="hc-1",
        model_name="gpt-4",
        status="unhealthy",
        details="plain text error",
        checked_at=now,
        created_at=now,
        updated_at=now,
    )
    assert row.details == "plain text error"
