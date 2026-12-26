from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Final

from integration._support.client import Gateway, string_value
from integration._support.daily_activity import SPEND_LOGS_TABLE, locked_table
from integration._support.database import scratch_database
from integration._support.process import owned_proxy_process
from litellm.constants import SPEND_LOG_READ_STATEMENT_TIMEOUT_SECONDS

DB_READ_TIMEOUT_HEADER: Final = "x-litellm-db-read-timeout"
CLIENT_OUTLASTS_THE_READ_SECONDS: Final = SPEND_LOG_READ_STATEMENT_TIMEOUT_SECONDS * 3
WINDOW: Final = {"start_date": "2026-02-01", "end_date": "2026-02-28"}


def test_spend_read_cancelled_at_the_time_limit_names_the_timeout_in_a_header_and_keeps_its_503_body(
    gateway: Gateway, tmp_path: Path
) -> None:
    with (
        scratch_database() as database_url,
        owned_proxy_process(
            gateway,
            tmp_path,
            {"DATABASE_URL": database_url},
            remove_environment=("DATABASE_URL_READ_REPLICA",),
            client_timeout=CLIENT_OUTLASTS_THE_READ_SECONDS,
        ) as owned,
    ):
        team: Final = string_value(owned.gateway.post("/team/new", {"team_alias": "slow-read"})["team_id"])
        with locked_table(SPEND_LOGS_TABLE, database_url=database_url), ThreadPoolExecutor(2) as pool:
            passed_through: Final = pool.submit(
                owned.gateway.request, "GET", "/team/spend/by_user", params={**WINDOW, "team_ids": team}
            )
            rewrapped: Final = pool.submit(owned.gateway.request, "GET", "/spend/logs/v2", params=WINDOW)
            by_user, logs = passed_through.result(), rewrapped.result()

    limit: Final = SPEND_LOG_READ_STATEMENT_TIMEOUT_SECONDS
    assert (by_user.status_code, by_user.json()) == (
        503,
        {"detail": {"error": f"Spend per user took longer than {limit}s. Pick a shorter date range"}},
    )
    assert (logs.status_code, logs.json()) == (
        503,
        {
            "error": {
                "message": f"{{'error': 'Spend logs took longer than {limit}s. Pick a shorter date range'}}",
                "type": "internal_server_error",
                "param": None,
                "code": "503",
            }
        },
    )
    assert by_user.headers.get(DB_READ_TIMEOUT_HEADER) == str(limit)
    assert logs.headers.get(DB_READ_TIMEOUT_HEADER) == str(limit)
