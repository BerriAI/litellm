from __future__ import annotations

import json
import uuid
from datetime import datetime, timedelta, timezone
from hashlib import sha256
from pathlib import Path
from queue import SimpleQueue
from threading import Event
from typing import Final, LiteralString

import pytest
import yaml
from integration._support.client import JSON_OBJECT, Gateway, eventually, object_value, string_value
from integration._support.database import read_rows, scratch_database
from integration._support.process import owned_proxy
from integration._support.wire import Reply, Request, wire_server
from integration._support.upstream import delete_scenario, register_scenario
from integration.cost_calculation.cost_tracking_case import JsonResponse, RoutedResponse, TextResponse
from pydantic import JsonValue

FIRST_LINE: Final = {"prompt_tokens": 10, "completion_tokens": 7, "reasoning_tokens": 4}
SECOND_LINE: Final = {"prompt_tokens": 5, "completion_tokens": 3, "reasoning_tokens": 2}
ERROR_FILE_LINES: Final = 2


def _succeeded_line(index: int, model: str, prompt_tokens: int, completion_tokens: int, reasoning_tokens: int) -> str:
    return json.dumps(
        {
            "id": f"batch_req_{index}",
            "custom_id": f"r{index}",
            "response": {
                "status_code": 200,
                "request_id": f"$REQUEST_ID-{index}",
                "body": {
                    "id": f"chatcmpl-$REQUEST_ID-{index}",
                    "object": "chat.completion",
                    "model": model,
                    "choices": [
                        {"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}
                    ],
                    "usage": {
                        "prompt_tokens": prompt_tokens,
                        "completion_tokens": completion_tokens,
                        "total_tokens": prompt_tokens + completion_tokens,
                        "completion_tokens_details": {"reasoning_tokens": reasoning_tokens},
                    },
                },
            },
            "error": None,
        },
        separators=(",", ":"),
    )


def _failed_line(index: int) -> str:
    return json.dumps(
        {
            "id": f"batch_req_{index}",
            "custom_id": f"r{index}",
            "response": {
                "status_code": 400,
                "request_id": f"$REQUEST_ID-{index}",
                "body": {"error": {"message": "rejected line", "type": "invalid_request_error", "code": "400"}},
            },
            "error": {"code": "bad_request", "message": "rejected line"},
        },
        separators=(",", ":"),
    )


def batch_routes(model: str) -> RoutedResponse:
    output_lines: Final = (
        _succeeded_line(1, model, **FIRST_LINE),
        _succeeded_line(2, model, **SECOND_LINE),
        _failed_line(3),
    )
    error_lines: Final = tuple(_failed_line(index) for index in range(4, 4 + ERROR_FILE_LINES))
    completed: Final = {
        "id": "batch-$REQUEST_ID",
        "object": "batch",
        "endpoint": "/v1/chat/completions",
        "errors": None,
        "input_file_id": "file-in-$REQUEST_ID",
        "completion_window": "24h",
        "status": "completed",
        "output_file_id": "file-out-$REQUEST_ID",
        "error_file_id": "file-err-$REQUEST_ID",
        "created_at": 1,
        "in_progress_at": 1,
        "completed_at": 1,
        "expires_at": 1,
        "request_counts": {"total": 5, "completed": 2, "failed": 3},
        "metadata": None,
    }
    return RoutedResponse(
        content_type="application/x-routed",
        routes={
            "POST /files": JsonResponse(
                content_type="application/json",
                body={
                    "id": "file-in-$REQUEST_ID",
                    "object": "file",
                    "purpose": "batch",
                    "bytes": 100,
                    "created_at": 1,
                    "filename": "in.jsonl",
                    "status": "processed",
                },
            ),
            "POST /batches": JsonResponse(
                content_type="application/json",
                body={**completed, "status": "validating", "output_file_id": None, "error_file_id": None},
            ),
            "GET /batches/batch-$REQUEST_ID": JsonResponse(content_type="application/json", body=completed),
            "GET /files/file-out-$REQUEST_ID/content": TextResponse(
                content_type="application/jsonl", body="\n".join(output_lines) + "\n"
            ),
            "GET /files/file-err-$REQUEST_ID/content": TextResponse(
                content_type="application/jsonl", body="\n".join(error_lines) + "\n"
            ),
        },
    )


def _team_day_endpoints(gateway: Gateway, team: str, start_date: str, end_date: str) -> dict[str, object] | None:
    response: Final = gateway.request(
        "GET",
        "/team/daily/activity",
        params={"team_ids": team, "start_date": start_date, "end_date": end_date},
    )
    if response.status_code != 200:
        return None
    days: Final = response.json()["results"]
    if not days:
        return None
    return object_value(object_value(object_value(days[0])["breakdown"])["endpoints"])


def _batches_total_tokens(endpoints: dict[str, object] | None) -> int | None:
    if endpoints is None or "/batches" not in endpoints:
        return None
    metrics: Final = object_value(object_value(endpoints["/batches"])["metrics"])
    total_tokens: Final = metrics["total_tokens"]
    return int(total_tokens) if isinstance(total_tokens, (int, float, str)) else None


def batch_input_file(model: str) -> bytes:
    return (
        "\n".join(
            json.dumps(
                {
                    "custom_id": f"r{index}",
                    "method": "POST",
                    "url": "/v1/chat/completions",
                    "body": {"model": model, "messages": [{"role": "user", "content": "batch accounting"}]},
                },
                separators=(",", ":"),
            )
            for index in range(1, 6)
        )
        + "\n"
    ).encode()


def _metadata(value: object) -> dict[str, JsonValue]:
    return JSON_OBJECT.validate_json(value) if isinstance(value, str) else JSON_OBJECT.validate_python(value)


@pytest.mark.covers("quota_management.spend_tracking.batch_costs.reasoning_tokens_and_error_file_failures_recorded")
def test_completed_batch_spend_row_records_reasoning_tokens_and_error_file_failures(gateway: Gateway) -> None:
    with gateway.scenario() as scenario:
        key: Final = scenario.key()
        scenario_id: Final = f"batch-accounting-{uuid.uuid4().hex[:12]}"
        handle: Final = register_scenario(scenario_id, batch_routes("gpt-4o-mini"))
        scenario.cleanups.callback(delete_scenario, handle)
        model: Final = scenario.model(api_base=handle.api_base())
        file_response: Final = gateway.request_multipart(
            "/v1/files",
            {"purpose": "batch", "model": model},
            {"file": ("in.jsonl", batch_input_file(model), "application/jsonl")},
            key=key,
        )
        assert file_response.status_code == 200, file_response.text
        batch_response: Final = gateway.request(
            "POST",
            "/v1/batches",
            {
                "input_file_id": string_value(JSON_OBJECT.validate_json(file_response.content)["id"]),
                "endpoint": "/v1/chat/completions",
                "completion_window": "24h",
                "model": model,
            },
            key=key,
        )
        assert batch_response.status_code == 200, batch_response.text
        batch_id: Final = string_value(JSON_OBJECT.validate_json(batch_response.content)["id"])
        retrieval: Final = gateway.request("GET", f"/v1/batches/{batch_id}", key=key)
        assert retrieval.status_code == 200, retrieval.text
        assert retrieval.json()["status"] == "completed", retrieval.text
        rows: Final = eventually(
            lambda: read_rows(
                'SELECT status, prompt_tokens, completion_tokens, metadata FROM "LiteLLM_SpendLogs" '
                "WHERE api_key=%s AND call_type='aretrieve_batch'",
                (sha256(key.encode()).hexdigest(),),
            ),
            lambda values: len(values) == 1,
            seconds=70,
        )
        row: Final = rows[0]
        metadata: Final = _metadata(row["metadata"])
        prompt_tokens: Final = FIRST_LINE["prompt_tokens"] + SECOND_LINE["prompt_tokens"]
        completion_tokens: Final = FIRST_LINE["completion_tokens"] + SECOND_LINE["completion_tokens"]
        reasoning_tokens: Final = FIRST_LINE["reasoning_tokens"] + SECOND_LINE["reasoning_tokens"]
        assert row["status"] == "success", retrieval.text
        assert (row["prompt_tokens"], row["completion_tokens"]) == (prompt_tokens, completion_tokens), retrieval.text
        assert (metadata["batch_successful_requests"], metadata["batch_failed_requests"]) == (
            2,
            1 + ERROR_FILE_LINES,
        ), json.dumps(metadata)
        usage: Final = JSON_OBJECT.validate_python(metadata["usage_object"])
        details: Final = JSON_OBJECT.validate_python(usage["completion_tokens_details"])
        assert (usage["prompt_tokens"], usage["completion_tokens"], usage["total_tokens"]) == (
            prompt_tokens,
            completion_tokens,
            prompt_tokens + completion_tokens,
        ), json.dumps(metadata)
        assert {name: value for name, value in details.items() if value is not None} == {
            "reasoning_tokens": reasoning_tokens,
            "text_tokens": completion_tokens - reasoning_tokens,
        }, json.dumps(metadata)


INPUT_COST_PER_TOKEN: Final = 0.001
OUTPUT_COST_PER_TOKEN: Final = 0.002
BATCH_PROMPT_TOKENS: Final = FIRST_LINE["prompt_tokens"] + SECOND_LINE["prompt_tokens"]
BATCH_COMPLETION_TOKENS: Final = FIRST_LINE["completion_tokens"] + SECOND_LINE["completion_tokens"]
BATCH_SPEND: Final = (BATCH_PROMPT_TOKENS * INPUT_COST_PER_TOKEN + BATCH_COMPLETION_TOKENS * OUTPUT_COST_PER_TOKEN) / 2
CHAT_USAGE: Final = {"prompt_tokens": 4, "completion_tokens": 3, "total_tokens": 7}
CHAT_SPEND: Final = (
    CHAT_USAGE["prompt_tokens"] * INPUT_COST_PER_TOKEN + CHAT_USAGE["completion_tokens"] * OUTPUT_COST_PER_TOKEN
)
CHAT_COMPLETION: Final[dict[str, JsonValue]] = {
    "id": "chatcmpl-$REQUEST_ID",
    "object": "chat.completion",
    "created": 1,
    "model": "gpt-4o-mini",
    "choices": [{"index": 0, "message": {"role": "assistant", "content": "pong"}, "finish_reason": "stop"}],
    "usage": CHAT_USAGE,
}


def test_completed_batch_spend_lands_under_batches_in_team_endpoint_activity(gateway: Gateway) -> None:
    with gateway.scenario() as scenario:
        scenario_id: Final = f"batch-endpoint-{uuid.uuid4().hex[:12]}"
        handle: Final = register_scenario(scenario_id, batch_routes("gpt-4o-mini"))
        scenario.cleanups.callback(delete_scenario, handle)
        model: Final = scenario.model(
            api_base=handle.api_base(),
            input_cost_per_token=INPUT_COST_PER_TOKEN,
            output_cost_per_token=OUTPUT_COST_PER_TOKEN,
        )
        team: Final = scenario.team(models=[model])
        key: Final = scenario.key(team_id=team, models=[model])
        file_response: Final = gateway.request_multipart(
            "/v1/files",
            {"purpose": "batch", "model": model},
            {"file": ("in.jsonl", batch_input_file(model), "application/jsonl")},
            key=key,
        )
        assert file_response.status_code == 200, file_response.text
        batch_response: Final = gateway.request(
            "POST",
            "/v1/batches",
            {
                "input_file_id": string_value(JSON_OBJECT.validate_json(file_response.content)["id"]),
                "endpoint": "/v1/chat/completions",
                "completion_window": "24h",
                "model": model,
            },
            key=key,
        )
        assert batch_response.status_code == 200, batch_response.text
        batch_id: Final = string_value(JSON_OBJECT.validate_json(batch_response.content)["id"])
        retrieval: Final = gateway.request("GET", f"/v1/batches/{batch_id}", key=key)
        assert retrieval.status_code == 200, retrieval.text
        assert retrieval.json()["status"] == "completed", retrieval.text
        rows: Final = eventually(
            lambda: read_rows(
                'SELECT spend, prompt_tokens, completion_tokens, total_tokens FROM "LiteLLM_SpendLogs" '
                "WHERE api_key=%s AND call_type='aretrieve_batch'",
                (sha256(key.encode()).hexdigest(),),
            ),
            lambda values: len(values) == 1,
            seconds=70,
        )
        row: Final = rows[0]
        assert float(row["spend"]) == pytest.approx(BATCH_SPEND), dict(row)
        assert (row["prompt_tokens"], row["completion_tokens"]) == (
            BATCH_PROMPT_TOKENS,
            BATCH_COMPLETION_TOKENS,
        ), dict(row)
        today: Final = datetime.now(timezone.utc)
        endpoints: Final = eventually(
            lambda: _team_day_endpoints(
                gateway,
                team,
                (today - timedelta(days=1)).strftime("%Y-%m-%d"),
                (today + timedelta(days=1)).strftime("%Y-%m-%d"),
            ),
            lambda value: _batches_total_tokens(value) == BATCH_PROMPT_TOKENS + BATCH_COMPLETION_TOKENS,
            seconds=70,
            return_last_on_timeout=True,
        )
        assert endpoints is not None, "team daily activity returned no endpoint breakdown for the day"
        assert set(endpoints) == {"/batches"}, endpoints
        endpoint_metrics: Final = object_value(object_value(endpoints["/batches"])["metrics"])
        assert float(endpoint_metrics["spend"]) == pytest.approx(BATCH_SPEND), endpoints
        assert endpoint_metrics["total_tokens"] == BATCH_PROMPT_TOKENS + BATCH_COMPLETION_TOKENS, endpoints


def test_a_key_retrieving_a_batch_its_teammate_already_paid_for_keeps_its_model_budget(gateway: Gateway) -> None:
    with gateway.scenario() as scenario:
        scenario_id: Final = f"batch-teammate-{uuid.uuid4().hex[:12]}"
        routes: Final = batch_routes("gpt-4o-mini").routes
        chat_reply: Final = JsonResponse(content_type="application/json", body=CHAT_COMPLETION)
        handle: Final = register_scenario(
            scenario_id,
            RoutedResponse(
                content_type="application/x-routed", routes={**routes, "POST /chat/completions": chat_reply}
            ),
        )
        scenario.cleanups.callback(delete_scenario, handle)
        model: Final = scenario.model(
            api_base=handle.api_base(),
            input_cost_per_token=INPUT_COST_PER_TOKEN,
            output_cost_per_token=OUTPUT_COST_PER_TOKEN,
        )
        chat: Final[dict[str, JsonValue]] = {
            "model": model,
            "messages": [{"role": "user", "content": "after the batch"}],
        }
        team: Final = scenario.team(models=[model])
        payer: Final = scenario.key(team_id=team, models=[model])
        teammate_budget: Final[JsonValue] = {
            model: {"max_budget": CHAT_SPEND + BATCH_SPEND / 2, "budget_duration": "1d"}
        }
        teammate: Final = scenario.key(team_id=team, models=[model], model_max_budget=teammate_budget)
        file_response: Final = gateway.request_multipart(
            "/v1/files",
            {"purpose": "batch", "model": model},
            {"file": ("in.jsonl", batch_input_file(model), "application/jsonl")},
            key=payer,
        )
        assert file_response.status_code == 200, file_response.text
        batch_response: Final = gateway.request(
            "POST",
            "/v1/batches",
            {
                "input_file_id": string_value(JSON_OBJECT.validate_json(file_response.content)["id"]),
                "endpoint": "/v1/chat/completions",
                "completion_window": "24h",
                "model": model,
            },
            key=payer,
        )
        assert batch_response.status_code == 200, batch_response.text
        batch_id: Final = string_value(JSON_OBJECT.validate_json(batch_response.content)["id"])
        paid_retrieval: Final = gateway.request("GET", f"/v1/batches/{batch_id}", key=payer)
        assert paid_retrieval.status_code == 200, paid_retrieval.text
        paid_rows: Final = eventually(
            lambda: read_rows(
                "SELECT spend FROM \"LiteLLM_SpendLogs\" WHERE api_key=%s AND call_type='aretrieve_batch'",
                (sha256(payer.encode()).hexdigest(),),
            ),
            lambda values: len(values) == 1,
            seconds=70,
        )
        assert float(paid_rows[0]["spend"]) == pytest.approx(BATCH_SPEND), dict(paid_rows[0])
        teammate_retrieval: Final = gateway.request("GET", f"/v1/batches/{batch_id}", key=teammate)
        assert teammate_retrieval.status_code == 200, teammate_retrieval.text
        assert JSON_OBJECT.validate_json(teammate_retrieval.content)["status"] == "completed", teammate_retrieval.text
        first_chat: Final = gateway.request("POST", "/v1/chat/completions", chat, key=teammate)
        assert first_chat.status_code == 200, first_chat.text
        eventually(
            lambda: read_rows(
                "SELECT spend FROM \"LiteLLM_SpendLogs\" WHERE api_key=%s AND call_type='acompletion'",
                (sha256(teammate.encode()).hexdigest(),),
            ),
            lambda values: [float(value["spend"]) for value in values] == [pytest.approx(CHAT_SPEND)],
            seconds=70,
        )
        second_chat: Final = gateway.request("POST", "/v1/chat/completions", chat, key=teammate)
        assert second_chat.status_code == 200, second_chat.text


def test_batch_reconciliation_delivers_each_configured_logger_once(gateway: Gateway, tmp_path: Path) -> None:
    events: Final[SimpleQueue[dict[str, JsonValue]]] = SimpleQueue()

    def receive(request: Request) -> Reply:
        payload: Final = JSON_OBJECT.validate_json(request.body)
        standard: Final = object_value(payload.get("standard"))
        if standard.get("call_type") == "aretrieve_batch" and standard.get("response_cost"):
            events.put(payload)
        return Reply()

    config: Final = tmp_path / "batch-callbacks.yaml"
    config.write_text(
        yaml.safe_dump(
            {
                "model_list": [
                    {
                        "model_name": "batch-bootstrap",
                        "litellm_params": {
                            "model": "openai/gpt-6.1-sol",
                            "api_base": gateway.upstream_url + "/v1",
                            "api_key": "integration-provider-key",
                        },
                    }
                ],
                "litellm_settings": {
                    "callbacks": [
                        "integration._support.redaction_probe.sync_probe",
                        "integration._support.redaction_probe.probe",
                        "integration._support.redaction_probe.dual_probe",
                    ],
                },
                "general_settings": {
                    "master_key": "os.environ/LITELLM_MASTER_KEY",
                    "database_url": "os.environ/DATABASE_URL",
                    "disable_model_info_refresh": True,
                    "proxy_batch_polling_interval": 1,
                },
            }
        )
    )
    with scratch_database() as database, wire_server(receive) as sink:
        with (
            owned_proxy(
                gateway,
                tmp_path,
                {"DATABASE_URL": database, "REDACTION_PROBE_URL": sink.url, "PROXY_BATCH_POLLING_ENABLED": "true"},
                config=config,
            ) as proxy,
            proxy.scenario() as scenario,
        ):
            scenario_id: Final = f"batch-callbacks-{uuid.uuid4().hex}"
            routes: Final = batch_routes("gpt-6.1-sol")
            handle: Final = register_scenario(scenario_id, routes)
            scenario.cleanups.callback(delete_scenario, handle)
            model: Final = scenario.model(
                model="openai/gpt-6.1-sol",
                api_base=handle.api_base(),
                input_cost_per_token=INPUT_COST_PER_TOKEN,
                output_cost_per_token=OUTPUT_COST_PER_TOKEN,
            )
            register_scenario(
                scenario_id,
                routes.model_copy(
                    update={
                        "routes": {
                            **routes.routes,
                            "GET /files/file-in-$REQUEST_ID/content": TextResponse(
                                content_type="application/jsonl", body=batch_input_file(model).decode()
                            ),
                        }
                    }
                ),
            )
            key: Final = scenario.key(models=[model])
            uploaded: Final = proxy.request_multipart(
                "/v1/files",
                {"purpose": "batch", "target_model_names": model},
                {"file": ("in.jsonl", batch_input_file(model), "application/jsonl")},
                key=key,
            )
            assert uploaded.status_code == 200, uploaded.text
            created: Final = proxy.request(
                "POST",
                "/v1/batches",
                {
                    "input_file_id": string_value(JSON_OBJECT.validate_json(uploaded.content)["id"]),
                    "endpoint": "/v1/chat/completions",
                    "completion_window": "24h",
                    "model": model,
                },
                key=key,
            )
            assert created.status_code == 200, created.text
            assert eventually(events.qsize, lambda count: count >= 3, seconds=90) == 3
            rows: Final = eventually(
                lambda: read_rows(
                    'SELECT spend, prompt_tokens, completion_tokens FROM "LiteLLM_SpendLogs" '
                    "WHERE api_key=%s AND call_type='aretrieve_batch'",
                    (sha256(key.encode()).hexdigest(),),
                    database_url=database,
                ),
                lambda values: len(values) == 1,
                seconds=70,
            )
            assert float(rows[0]["spend"]) == pytest.approx(BATCH_SPEND)
            assert (rows[0]["prompt_tokens"], rows[0]["completion_tokens"]) == (
                BATCH_PROMPT_TOKENS,
                BATCH_COMPLETION_TOKENS,
            )
        assert events.qsize() == 3
        received: Final = tuple(events.get_nowait() for _ in range(3))
        assert {(event["logger"], event["hook"]) for event in received} == {
            ("SyncRedactionProbe", "sync"),
            ("RedactionProbe", "async"),
            ("DualRedactionProbe", "async"),
        }
        for event in received:
            standard: Final = object_value(event["standard"])
            assert standard["response_cost"] == pytest.approx(BATCH_SPEND)
            usage: Final = object_value(object_value(event["response"])["usage"])
            assert (usage["prompt_tokens"], usage["completion_tokens"]) == (
                BATCH_PROMPT_TOKENS,
                BATCH_COMPLETION_TOKENS,
            )


def _end_user_spend(end_user_id: str) -> float:
    rows: Final = read_rows('SELECT spend FROM "LiteLLM_EndUserTable" WHERE user_id = %s', (end_user_id,))
    return float(str(rows[0]["spend"])) if rows else 0.0


@pytest.mark.timeout(300)
def test_batch_billed_by_the_cost_poller_counts_against_the_end_user_budget(gateway: Gateway) -> None:
    with gateway.scenario() as scenario:
        scenario_id: Final = f"batch-end-user-{uuid.uuid4().hex[:12]}"
        handle: Final = register_scenario(scenario_id, batch_routes("gpt-4o-mini"))
        scenario.cleanups.callback(delete_scenario, handle)
        model: Final = scenario.model(
            api_base=handle.api_base(),
            input_cost_per_token=INPUT_COST_PER_TOKEN,
            output_cost_per_token=OUTPUT_COST_PER_TOKEN,
        )
        key: Final = scenario.key(models=[model])
        end_user_id: Final = f"end-user-{uuid.uuid4().hex}"
        gateway.post("/customer/new", {"user_id": end_user_id, "max_budget": BATCH_SPEND / 2})
        scenario.cleanups.callback(gateway.request, "POST", "/customer/delete", {"user_ids": [end_user_id]})
        end_user_headers: Final = {"x-litellm-end-user-id": end_user_id}
        file_response: Final = gateway.request_multipart(
            "/v1/files",
            {"purpose": "batch", "target_model_names": model},
            {"file": ("in.jsonl", batch_input_file(model), "application/jsonl")},
            key=key,
        )
        assert file_response.status_code == 200, file_response.text
        batch_body: Final[dict[str, JsonValue]] = {
            "input_file_id": string_value(JSON_OBJECT.validate_json(file_response.content)["id"]),
            "endpoint": "/v1/chat/completions",
            "completion_window": "24h",
            "model": model,
        }
        batch_response: Final = gateway.request("POST", "/v1/batches", batch_body, key=key, headers=end_user_headers)
        assert batch_response.status_code == 200, batch_response.text
        rows: Final = eventually(
            lambda: read_rows(
                'SELECT spend, end_user FROM "LiteLLM_SpendLogs" WHERE api_key=%s AND call_type=\'aretrieve_batch\'',
                (sha256(key.encode()).hexdigest(),),
            ),
            lambda values: len(values) == 1,
            seconds=120,
        )
        assert float(rows[0]["spend"]) == pytest.approx(BATCH_SPEND), dict(rows[0])
        assert rows[0]["end_user"] == end_user_id, dict(rows[0])
        end_user_spend: Final = eventually(
            lambda: _end_user_spend(end_user_id),
            lambda spend: spend > 0,
            seconds=120,
            return_last_on_timeout=True,
        )
        assert end_user_spend == pytest.approx(BATCH_SPEND), f"end user {end_user_id} was charged {end_user_spend}"
        refused: Final = gateway.request("POST", "/v1/batches", batch_body, key=key, headers=end_user_headers)
        assert refused.status_code == 422, refused.text
        assert object_value(refused.json()["error"])["type"] == "budget_exceeded", refused.text


PASSTHROUGH_MODEL: Final = "gpt-4o-mini-2024-07-18"
PASSTHROUGH_INPUT_RATE: Final = 7.5e-08
PASSTHROUGH_OUTPUT_RATE: Final = 3e-07
PASSTHROUGH_BATCH_SPEND: Final = (
    BATCH_PROMPT_TOKENS * PASSTHROUGH_INPUT_RATE + BATCH_COMPLETION_TOKENS * PASSTHROUGH_OUTPUT_RATE
)


def _with_openai_ids(text: str) -> str:
    return text.replace("batch-$REQUEST_ID", "batch_1").replace("$REQUEST_ID", "1")


class _BatchProvider:
    """Serves one batch, `in_progress` until `finished` is set. Its output file answers 503 while `unavailable` is."""

    def __init__(self) -> None:
        self.finished: Final = Event()
        self.unavailable: Final = Event()
        self._replies: Final = {
            _with_openai_ids(route): Reply(
                body=_with_openai_ids(reply.body if isinstance(reply, TextResponse) else json.dumps(reply.body)).encode(),
                content_type=reply.content_type,
            )
            for route, reply in batch_routes(PASSTHROUGH_MODEL).routes.items()
            if isinstance(reply, (JsonResponse, TextResponse))
        }

    def respond(self, request: Request) -> Reply:
        path: Final = request.target.split("?", 1)[0].removeprefix("/openai").removeprefix("/v1")
        if path == "/batches/batch_1" and not self.finished.is_set():
            created: Final = JSON_OBJECT.validate_json(self._replies["POST /batches"].body)
            return Reply(body=json.dumps({**created, "status": "in_progress"}).encode())
        if path == "/files/file-out-1/content" and self.unavailable.is_set():
            return Reply(status=503, body=b'{"error":{"message":"try again later"}}')
        return self._replies.get(f"{request.method} {path}", Reply(status=404, body=b'{"error":{"message":"unknown"}}'))


def _batch_spend_rows(database: str) -> list[dict[str, JsonValue]]:
    return read_rows(
        "SELECT request_id, api_key, spend, prompt_tokens, completion_tokens, team_id, end_user, request_tags "
        "FROM \"LiteLLM_SpendLogs\" WHERE call_type='aretrieve_batch'",
        (),
        database_url=database,
    )


def _recorded_spend(database: str, table: LiteralString, column: LiteralString, owner: str) -> float:
    rows: Final = read_rows(
        f'SELECT spend FROM "{table}" WHERE {column}=%s',  # noqa: S608  # both names are literals in this file
        (owner,),
        database_url=database,
    )
    return float(str(rows[0]["spend"]))


@pytest.mark.timeout(300)
@pytest.mark.parametrize(
    ("provider", "files_route", "batches_route"),
    (
        ("openai", "/openai_passthrough/v1/files", "/openai_passthrough/v1/batches"),
        (
            "azure",
            "/azure/openai/files?api-version=2024-10-21",
            "/azure/openai/batches?api-version=2024-10-21",
        ),
    ),
)
def test_a_passthrough_batch_is_charged_once_to_the_key_team_and_user_that_created_it(
    gateway: Gateway, tmp_path: Path, provider: str, files_route: str, batches_route: str
) -> None:
    config: Final = tmp_path / "passthrough-batches.yaml"
    config.write_text(
        yaml.safe_dump(
            {
                "model_list": [],
                "general_settings": {
                    "master_key": "os.environ/LITELLM_MASTER_KEY",
                    "database_url": "os.environ/DATABASE_URL",
                    "disable_model_info_refresh": True,
                    "passthrough_managed_object_ids": True,
                    "proxy_batch_polling_interval": 1,
                },
            }
        )
    )
    batch_provider: Final = _BatchProvider()
    batch_provider.unavailable.set()
    with scratch_database() as database, wire_server(batch_provider.respond) as upstream:
        environment: Final = {
            "DATABASE_URL": database,
            "PROXY_BATCH_POLLING_ENABLED": "true",
            f"{provider.upper()}_API_BASE": upstream.url,
            f"{provider.upper()}_API_KEY": f"{provider}-account",
        }
        with owned_proxy(gateway, tmp_path, environment, config=config, workers=2) as proxy:
            team: Final = string_value(proxy.post("/team/new", {"team_alias": "batch-team"})["team_id"])
            user: Final = string_value(proxy.post("/user/new", {"auto_create_key": False})["user_id"])
            proxy.post("/team/member_add", {"team_id": team, "member": {"role": "user", "user_id": user}})
            key: Final = string_value(
                proxy.post(
                    "/key/generate",
                    {"team_id": team, "user_id": user, "max_budget": PASSTHROUGH_BATCH_SPEND / 2},
                )["key"]
            )
            hashed_key: Final = sha256(key.encode()).hexdigest()
            uploaded: Final = proxy.request_multipart(
                files_route,
                {"purpose": "batch"},
                {"file": ("in.jsonl", batch_input_file(PASSTHROUGH_MODEL), "application/jsonl")},
                key=key,
            )
            assert uploaded.status_code == 200, uploaded.text
            created: Final = proxy.request(
                "POST",
                batches_route,
                {
                    "input_file_id": string_value(JSON_OBJECT.validate_json(uploaded.content)["id"]),
                    "endpoint": "/v1/chat/completions",
                    "completion_window": "24h",
                },
                key=key,
                headers={"x-litellm-tags": "nightly", "x-litellm-end-user-id": "customer-1"},
            )
            assert created.status_code == 200, created.text
            batch_id: Final = string_value(JSON_OBJECT.validate_json(created.content)["id"])

            def output_reads() -> int:
                return sum("/files/file-out-1/content" in request.target for request in upstream.drain())

            batch_provider.finished.set()
            eventually(output_reads, lambda reads: reads > 0, seconds=60)
            assert _batch_spend_rows(database) == []

            batch_provider.unavailable.clear()
            rows: Final = eventually(lambda: _batch_spend_rows(database), lambda values: len(values) >= 1, seconds=90)
            row: Final = rows[0]
            assert row["request_id"] == f"{batch_id}_batch_cost"
            assert (row["api_key"], row["team_id"], row["end_user"]) == (hashed_key, team, "customer-1")
            assert "nightly" in str(row["request_tags"])
            assert (row["prompt_tokens"], row["completion_tokens"]) == (BATCH_PROMPT_TOKENS, BATCH_COMPLETION_TOKENS)
            assert float(str(row["spend"])) == pytest.approx(PASSTHROUGH_BATCH_SPEND)
            owners: Final = (
                ("LiteLLM_VerificationToken", "token", hashed_key),
                ("LiteLLM_TeamTable", "team_id", team),
                ("LiteLLM_UserTable", "user_id", user),
            )

            def charged() -> tuple[float, ...]:
                return tuple(_recorded_spend(database, *owner) for owner in owners)

            eventually(charged, lambda spends: all(spend > 0 for spend in spends), seconds=90)
            refused: Final = eventually(
                lambda: proxy.request("GET", f"{batches_route.split('?')[0]}/{batch_id}", key=key),
                lambda reply: reply.status_code != 200,
                seconds=60,
            )
            assert object_value(refused.json()["error"])["type"] == "budget_exceeded", refused.text

        with owned_proxy(gateway, tmp_path, environment, config=config, workers=2) as restarted:
            listed: Final = restarted.request("GET", batches_route)
            assert listed.status_code == 200, listed.text
            assert [
                (stored["batch_processed"], stored["status"])
                for stored in read_rows(
                    'SELECT batch_processed, status FROM "LiteLLM_ManagedObjectTable"', (), database_url=database
                )
            ] == [(True, "complete")]
        assert len(_batch_spend_rows(database)) == 1
        assert charged() == (pytest.approx(PASSTHROUGH_BATCH_SPEND),) * 3
