import os
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from hashlib import sha256
from typing import Final, LiteralString

import httpx
import psycopg
import pytest
from pydantic import JsonValue

from tests.integration._support.client import Gateway, eventually, object_value
from tests.integration._support.database import read_rows


def _status_codes_of_edits_that_all_read_before_any_write(
    row_lock: LiteralString, row_id: str, edits: Sequence[Callable[[], httpx.Response]]
) -> list[int]:
    blocked: Final = (
        "SELECT pid::text AS pid FROM pg_stat_activity"
        " WHERE datname = current_database() AND cardinality(pg_blocking_pids(pid)) > 0"
    )
    with ThreadPoolExecutor(len(edits)) as pool:
        with psycopg.connect(os.environ["DATABASE_URL"]) as holder:
            holder.execute(row_lock, (row_id,))
            pending: Final = [pool.submit(edit) for edit in edits]
            eventually(lambda: read_rows(blocked, ()), lambda rows: len(rows) >= len(edits), seconds=10)
        return [response.result().status_code for response in pending]


@pytest.mark.covers("mgmt.key.update.preserves_independent_fields")
def test_update_preserves_independent_fields_and_serving(gateway: Gateway) -> None:
    with gateway.scenario() as scenario:
        model: Final = scenario.model()
        key: Final = scenario.key(models=[model], key_alias="before", metadata={"retained": "value"})
        gateway.chat(model, key=key)
        gateway.post("/key/update", {"key": key, "key_alias": "after"})
        info: Final = object_value(gateway.get("/key/info", {"key": key})["info"])
        assert info["key_alias"] == "after"
        assert info["models"] == [model]
        assert object_value(info["metadata"])["retained"] == "value"
        response: Final = gateway.chat(model, key=key)
        assert object_value(response["usage"])["total_tokens"] == 40
        replacement: Final = scenario.model()
        gateway.post("/key/update", {"key": key, "models": [replacement]})
        saved: Final = read_rows(
            'SELECT key_alias, models, metadata FROM "LiteLLM_VerificationToken" WHERE token = %s',
            (sha256(key.encode()).hexdigest(),),
        )
        assert len(saved) == 1
        assert saved[0]["models"] == [replacement]
        assert saved[0]["key_alias"] == "after"
        denied: Final = gateway.request(
            "POST",
            "/v1/chat/completions",
            {"model": model, "messages": [{"role": "user", "content": "old grant"}]},
            key=key,
        )
        assert denied.status_code == 403, denied.text
        assert object_value(object_value(denied.json())["error"])["type"] == "key_model_access_denied"
        assert object_value(gateway.chat(replacement, key=key)["usage"])["total_tokens"] == 40


@pytest.mark.parametrize(
    ("other_edit", "metadata", "tpm_limit"),
    [
        ({"model_tpm_limit": {"cheap": 8}}, {"model_tpm_limit": {"cheap": 8}}, None),
        ({"tpm_limit": 9}, {}, 9),
    ],
)
def test_concurrent_key_updates_keep_every_change(
    gateway: Gateway, other_edit: dict[str, JsonValue], metadata: dict[str, JsonValue], tpm_limit: int | None
) -> None:
    with gateway.scenario() as scenario:
        key: Final = scenario.key(metadata={"retained": "value"})
        token: Final = sha256(key.encode()).hexdigest()
        bodies: Final = ({"model_rpm_limit": {"cheap": 7}}, other_edit)
        statuses: Final = _status_codes_of_edits_that_all_read_before_any_write(
            'SELECT 1 FROM "LiteLLM_VerificationToken" WHERE token = %s FOR UPDATE',
            token,
            [partial(gateway.request, "POST", "/key/update", {"key": key, **body}) for body in bodies],
        )
        assert statuses == [200, 200]
        assert read_rows('SELECT metadata, tpm_limit FROM "LiteLLM_VerificationToken" WHERE token = %s', (token,)) == [
            {"metadata": {"retained": "value", "model_rpm_limit": {"cheap": 7}, **metadata}, "tpm_limit": tpm_limit}
        ]
