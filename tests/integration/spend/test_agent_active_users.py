import uuid
from datetime import datetime, timezone
from typing import Final
from urllib.parse import urlencode

import pytest
from integration._support.client import Gateway, list_value, object_value
from integration._support.database import write_rows


@pytest.mark.parametrize("period", ["dau", "wau", "mau"])
def test_claude_cli_counts_each_user_once_across_versions(gateway: Gateway, period: str) -> None:
    first, second = uuid.uuid4().hex, uuid.uuid4().hex
    day: Final = datetime.now(timezone.utc).date().isoformat()
    product: Final = "User-Agent: claude-cli"
    unversioned: Final = f"{product} (external, cli, {first})"
    old: Final = f"{product}/1.0 (external, cli, {first})"
    new: Final = f"{product}/2.0 (external, sdk, {first})"
    other: Final = f"User-Agent: claude-cli-helper/1.0 ({first})"
    try:
        write_rows(
            'INSERT INTO "LiteLLM_VerificationToken" (token, user_id) VALUES (%s, %s), (%s, %s)',
            (first, first, second, second),
        )
        for token, tag in ((first, unversioned), (first, old), (first, new), (second, new), (first, other)):
            write_rows(
                'INSERT INTO "LiteLLM_DailyTagSpend" (id, date, api_key, tag, updated_at) VALUES (%s, %s, %s, %s, NOW())',
                (uuid.uuid4().hex, day, token, tag),
            )

        query: Final = urlencode({"tag_filters": [unversioned, old, new, other]}, doseq=True)
        results: Final = gateway.get(f"/tag/{period}?{query}")["results"]
        rows: Final = [object_value(row) for row in list_value(results)]
        assert [(row["tag"], row["active_users"]) for row in rows] == [(product, 2), (other, 1)]
    finally:
        write_rows('DELETE FROM "LiteLLM_DailyTagSpend" WHERE api_key IN (%s, %s)', (first, second))
        write_rows('DELETE FROM "LiteLLM_VerificationToken" WHERE token IN (%s, %s)', (first, second))
