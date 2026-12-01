import os
from pathlib import Path
from typing import Final

import psycopg

_MIGRATIONS: Final = Path(__file__).parents[4] / "litellm/proxy-extras/litellm_proxy_extras/migrations"


def test_latency_migration_preserves_populated_guardrail_rollups_without_inventing_samples() -> None:
    baseline: Final = _MIGRATIONS / "20260219181415_baseline_diff/migration.sql"
    latency: Final = _MIGRATIONS / "20261130000000_add_guardrail_latency_rollup/migration.sql"
    with psycopg.connect(os.environ["DATABASE_URL"], autocommit=True) as connection:
        connection.execute(baseline.read_bytes())
        connection.execute(
            'INSERT INTO "LiteLLM_DailyGuardrailMetrics" '
            "(guardrail_id, date, requests_evaluated, passed_count, blocked_count, avg_latency_ms, updated_at) "
            "VALUES ('probe', '2026-11-28', 2, 1, 1, NULL, now()), "
            "('probe', '2026-11-29', 4, 4, 0, 88.0, now())"
        )
        for _ in range(2):
            with connection.transaction():
                connection.execute(latency.read_bytes())

        assert connection.execute(
            "SELECT date, requests_evaluated, passed_count, blocked_count, avg_latency_ms, "
            'latency_total_ms, latency_samples FROM "LiteLLM_DailyGuardrailMetrics" ORDER BY date'
        ).fetchall() == [
            ("2026-11-28", 2, 1, 1, None, 0, 0),
            ("2026-11-29", 4, 4, 0, 88.0, 0, 0),
        ]
