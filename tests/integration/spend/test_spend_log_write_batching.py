import json
import os
import runpy
import uuid
from collections.abc import Callable, Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import Final, cast

import psycopg
import pytest
import yaml
from integration._support.client import JSON_OBJECT, Gateway, eventually, object_value, string_value
from integration._support.database import read_rows, write_rows
from integration._support.prisma_clients import connected_proxy_database
from integration._support.process import OwnedState, owned_proxy
from integration._support.redis_process import owned_redis
from pydantic import JsonValue, TypeAdapter
from redis import Redis

pytestmark: Final = pytest.mark.shares_worker_state

WRITE_STATEMENT_MAX_BYTES: Final = 200_000
MESSAGES_PER_REQUEST: Final = 60
MESSAGE_CHARACTERS: Final = 2_000
REQUESTS: Final = 4
SPEND_TIMESTAMP: Final = datetime(2026, 1, 2, 3, 4, 5, tzinfo=timezone.utc)


def _config_storing_prompts(tmp_path: Path) -> Path:
    config: Final = yaml.safe_load(Path("tests/integration/proxy_config.yaml").read_text())
    config["general_settings"]["store_prompts_in_spend_logs"] = True
    path: Final = tmp_path / "store-prompts.yaml"
    path.write_text(yaml.safe_dump(config))
    return path


def _prompt_messages(marker: str) -> list[JsonValue]:
    return [
        {"role": "user", "content": f"{marker}-{index}-".ljust(MESSAGE_CHARACTERS, "x")}
        for index in range(MESSAGES_PER_REQUEST)
    ]


def _persisted(request_ids: tuple[str, ...]) -> list[dict[str, JsonValue]]:
    placeholders: Final = ", ".join("%s" for _ in request_ids)
    return read_rows(
        "SELECT request_id, xmin::text AS statement, octet_length(proxy_server_request::text) AS stored_bytes "
        f'FROM "LiteLLM_SpendLogs" WHERE request_id IN ({placeholders}) ORDER BY request_id',
        request_ids,
    )


@pytest.mark.covers("quota_management.spend_tracking.prompt_rows_are_written_in_byte_bounded_statements")
def test_prompt_carrying_spend_rows_flushed_together_are_written_in_byte_bounded_statements(
    gateway: Gateway, tmp_path: Path
) -> None:
    with (
        owned_proxy(
            gateway,
            tmp_path,
            {
                "SPEND_LOG_WRITE_BATCH_MAX_BYTES": str(WRITE_STATEMENT_MAX_BYTES),
                "SPEND_LOG_QUEUE_POLL_INTERVAL": "15",
            },
            config=_config_storing_prompts(tmp_path),
        ) as owned,
        owned.scenario() as scenario,
    ):
        model: Final = scenario.model()
        request_ids: Final = tuple(
            string_value(
                owned.post(
                    "/v1/chat/completions",
                    {"model": model, "messages": _prompt_messages(f"integration-prompt-{uuid.uuid4().hex}")},
                )["id"]
            )
            for _ in range(REQUESTS)
        )
        assert len(set(request_ids)) == REQUESTS, request_ids
        rows: Final = eventually(lambda: _persisted(request_ids), lambda values: len(values) == REQUESTS, seconds=70)
    stored_bytes: Final = tuple(row["stored_bytes"] for row in rows)
    assert all(
        isinstance(size, int) and WRITE_STATEMENT_MAX_BYTES // 2 < size < WRITE_STATEMENT_MAX_BYTES
        for size in stored_bytes
    ), rows
    assert len({row["statement"] for row in rows}) == REQUESTS, rows


def test_chat_spend_rows_persist_with_numeric_agent_id(gateway: Gateway, tmp_path: Path) -> None:
    with (
        owned_proxy(
            gateway, tmp_path, {"LITELLM_RUST": "false", "SPEND_LOG_QUEUE_POLL_INTERVAL": "1"}, state=OwnedState.PRIVATE
        ) as owned,
        owned.scenario() as scenario,
    ):
        model: Final = scenario.model(input_cost_per_token=0.001, output_cost_per_token=0.002)
        responses: Final = [
            owned.post(
                "/v1/chat/completions",
                {
                    "model": model,
                    "messages": [{"role": "user", "content": f"spend log {uuid.uuid4()}"}],
                    "metadata": {"agent_id": value},
                },
            )
            for value in ("agent-example", 123, 1.5, True)
        ]
        request_ids: Final = tuple(string_value(response["id"]) for response in responses)
        assert len(set(request_ids)) == len(responses)
        rows: Final = eventually(
            lambda: read_rows(
                'SELECT request_id, agent_id, total_tokens FROM "LiteLLM_SpendLogs" WHERE request_id IN (%s, %s, %s, %s)',
                request_ids,
                database_url=owned.database_url,
            ),
            lambda values: len(values) == len(request_ids),
            seconds=30,
        )
        assert {string_value(row["request_id"]): (row["agent_id"], row["total_tokens"]) for row in rows} == {
            request_id: (agent_id, object_value(response["usage"])["total_tokens"])
            for request_id, agent_id, response in zip(
                request_ids, ("agent-example", None, None, None), responses, strict=True
            )
        }


def test_proxy_persists_parked_rows_with_mixed_agent_ids(gateway: Gateway, tmp_path: Path) -> None:
    from litellm.constants import REDIS_SPEND_LOGS_BUFFER_KEY

    config: Final = JSON_OBJECT.validate_python(yaml.safe_load(Path("tests/integration/proxy_config.yaml").read_text()))
    config["general_settings"] = {**object_value(config["general_settings"]), "use_redis_transaction_buffer": True}
    path: Final = tmp_path / "replay.yaml"
    path.write_text(yaml.safe_dump(config))
    numeric_id: Final = f"parked-number-{uuid.uuid4()}"
    valid_id: Final = f"parked-string-{uuid.uuid4()}"
    with owned_redis(tmp_path) as cache, Redis(host=cache.host, port=cache.port) as redis:
        redis.rpush(
            REDIS_SPEND_LOGS_BUFFER_KEY,
            *(
                json.dumps(
                    {
                        "request_id": request_id,
                        "call_type": "completion",
                        "startTime": SPEND_TIMESTAMP.isoformat(),
                        "endTime": SPEND_TIMESTAMP.isoformat(),
                        "agent_id": agent_id,
                        "total_tokens": 5,
                    }
                )
                for request_id, agent_id in ((numeric_id, 7), (valid_id, "test-agent"))
            ),
        )
        with owned_proxy(
            gateway,
            tmp_path,
            {
                "LITELLM_RUST": "false",
                "REDIS_HOST": cache.host,
                "REDIS_PORT": str(cache.port),
                "SPEND_LOG_QUEUE_POLL_INTERVAL": "1",
                "PROXY_BATCH_WRITE_AT": "2",
            },
            config=path,
            state=OwnedState.PRIVATE,
        ) as owned:
            rows: Final = eventually(
                lambda: read_rows(
                    'SELECT request_id, agent_id, total_tokens FROM "LiteLLM_SpendLogs" WHERE request_id IN (%s, %s)',
                    (numeric_id, valid_id),
                    database_url=owned.database_url,
                ),
                lambda values: len(values) == 2,
                seconds=15,
            )
    assert {row["request_id"]: (row["agent_id"], row["total_tokens"]) for row in rows} == {
        numeric_id: (None, 5),
        valid_id: ("test-agent", 5),
    }


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "value, text, tokens, duration, spend",
    (
        pytest.param("agent-example", "agent-example", 0, None, 0, id="string"),
        pytest.param(7, None, 7, 7, 7.0, id="int"),
        pytest.param(2147483648, None, 0, None, 2147483648.0, id="large-int"),
        pytest.param(2**63, None, 0, None, 0, id="above-int64"),
        pytest.param(12.0, None, 12, 12, 12.0, id="integral-float"),
        pytest.param(float("nan"), None, 0, None, 0, id="nan"),
        pytest.param(2.5, None, 2, 2, 2.5, id="float"),
        pytest.param(-2.9, None, -2, -2, -2.9, id="negative-float"),
        pytest.param(2147483647.5, None, 2147483647, 2147483647, 2147483647.5, id="int32-ceiling"),
        pytest.param(-2147483648.0, None, -2147483648, -2147483648, -2147483648.0, id="int32-floor"),
        pytest.param(True, None, 0, None, 0, id="bool"),
        pytest.param(["text"], None, 0, None, 0, id="list"),
        pytest.param({"text": "value"}, None, 0, None, 0, id="dict"),
        pytest.param(None, None, 0, None, 0, id="null"),
    ),
)
async def test_spend_writer_persists_rows_with_mixed_scalar_types(
    monkeypatch: pytest.MonkeyPatch,
    value: JsonValue,
    text: str | None,
    tokens: int,
    duration: int | None,
    spend: float,
) -> None:
    from litellm.proxy.utils import ProxyLogging, ProxyUpdateSpend, UserApiKeyCache

    monkeypatch.setenv("LITELLM_RUST", "false")
    request_id: Final = f"spend-scalars-{uuid.uuid4()}"
    row: Final[dict[str, object]] = {
        "request_id": request_id,
        "call_type": "completion",
        "startTime": SPEND_TIMESTAMP.isoformat(),
        "endTime": SPEND_TIMESTAMP,
        "completionStartTime": value,
        "agent_id": value,
        "model_group": value,
        "total_tokens": value,
        "request_duration_ms": value,
        "spend": value,
    }
    proxy_logging: Final = ProxyLogging(UserApiKeyCache())
    try:
        async with connected_proxy_database(os.environ["DATABASE_URL"]) as client:
            await ProxyUpdateSpend.update_spend_logs(0, client, None, proxy_logging, [row])
        assert read_rows(
            "SELECT agent_id, model_group, total_tokens, request_duration_ms, spend, "
            'extract(epoch from "startTime")::float8 AS start_epoch, '
            'extract(epoch from "endTime")::float8 AS end_epoch, '
            'extract(epoch from "completionStartTime")::float8 AS completion_epoch '
            'FROM "LiteLLM_SpendLogs" WHERE request_id=%s',
            (request_id,),
        ) == [
            {
                "agent_id": text,
                "model_group": text,
                "total_tokens": tokens,
                "request_duration_ms": duration,
                "spend": spend,
                "start_epoch": SPEND_TIMESTAMP.timestamp(),
                "end_epoch": SPEND_TIMESTAMP.timestamp(),
                "completion_epoch": None,
            }
        ]
    finally:
        write_rows('DELETE FROM "LiteLLM_SpendLogs" WHERE request_id=%s', (request_id,))


@pytest.mark.asyncio
async def test_spend_writer_keeps_distinct_rows_with_wrong_typed_request_ids(monkeypatch: pytest.MonkeyPatch) -> None:
    from litellm.proxy.utils import ProxyLogging, ProxyUpdateSpend, UserApiKeyCache

    monkeypatch.setenv("LITELLM_RUST", "false")
    call_id: Final = f"spend-request-ids-{uuid.uuid4()}"
    rows: Final[list[dict[str, object]]] = [
        {
            "request_id": number,
            "litellm_call_id": call_id,
            "call_type": "completion",
            "startTime": SPEND_TIMESTAMP.isoformat(),
            "endTime": SPEND_TIMESTAMP.isoformat(),
            "total_tokens": number,
        }
        for number in (7, 8)
    ]
    proxy_logging: Final = ProxyLogging(UserApiKeyCache())
    try:
        async with connected_proxy_database(os.environ["DATABASE_URL"]) as client:
            await ProxyUpdateSpend.update_spend_logs(0, client, None, proxy_logging, rows)
            await ProxyUpdateSpend.update_spend_logs(0, client, None, proxy_logging, rows)
        stored: Final = read_rows(
            'SELECT request_id, total_tokens FROM "LiteLLM_SpendLogs" WHERE litellm_call_id=%s ORDER BY total_tokens',
            (call_id,),
        )
        assert [row["total_tokens"] for row in stored] == [7, 8]
        assert len({string_value(row["request_id"]) for row in stored}) == 2
    finally:
        write_rows('DELETE FROM "LiteLLM_SpendLogs" WHERE litellm_call_id=%s', (call_id,))


@pytest.mark.parametrize(
    "value, expected",
    (
        pytest.param("text", None, id="string"),
        pytest.param(7, None, id="int"),
        pytest.param(2.5, None, id="float"),
        pytest.param(True, True, id="true"),
        pytest.param(False, False, id="false"),
        pytest.param(["text"], None, id="list"),
        pytest.param({"text": "value"}, None, id="dict"),
        pytest.param(None, None, id="null"),
    ),
)
def test_spend_log_boolean_column_round_trips_through_postgres(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, value: JsonValue, expected: bool | None
) -> None:
    from litellm.proxy.db import column_types

    schema: Final = tmp_path / "boolean.prisma"
    schema.write_text("model LiteLLM_SpendLogs {\n  request_id String @id\n  flag Boolean?\n}\n")
    monkeypatch.setenv("PRISMA_SCHEMA_PATH", str(schema))
    monkeypatch.setenv("LITELLM_RUST", "false")
    conform: Final = cast(  # cast-ok: dynamically loaded module attribute
        Callable[[Mapping[str, object]], Mapping[str, object]],
        runpy.run_path(column_types.__file__)["conform_spend_log_columns"],
    )
    flag: Final = TypeAdapter[bool | None](bool | None).validate_python(conform({"flag": value})["flag"], strict=True)
    with psycopg.connect(os.environ["DATABASE_URL"]) as db:
        db.execute('CREATE TEMP TABLE "LiteLLM_SpendLogs" (flag Boolean)')
        inserted: Final = db.execute('INSERT INTO "LiteLLM_SpendLogs" (flag) VALUES (%s) RETURNING flag', (flag,))
        assert inserted.fetchone() == (expected,)
