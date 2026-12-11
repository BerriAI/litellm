from __future__ import annotations

import json
import uuid
from datetime import datetime, timedelta, timezone
from hashlib import sha256
from pathlib import Path
from queue import SimpleQueue
from typing import Final

import pytest
import yaml
from tests.integration._support.client import JSON_OBJECT, Gateway, eventually, object_value, string_value
from tests.integration._support.database import read_rows, scratch_database
from tests.integration._support.process import owned_proxy
from tests.integration._support.wire import Reply, Request, wire_server
from tests.integration._support.upstream import delete_scenario, register_scenario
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


def test_batch_end_user_budget_enforcement_and_isolation(gateway: Gateway) -> None:
    """
    Regression test for #49202:
    Validates end-to-end attribution, budget enforcement, identity isolation,
    and observation immutability for asynchronous batch operations.

    Verifies:
    1. Positive Attribution & Enforcement: Customer A's batch spend settles to
       LiteLLM_EndUserTable, and subsequent calls for A are denied with budget_exceeded.
    2. Identity Isolation: Customer B on the same API key runs a separate batch;
       its charge settles to B's record without cross-contaminating A, and B remains unblocked.
    3. Creation vs Observation Immutability: Retrieving Customer A's completed batch
       using a different key does not overwrite the stored creator attribution.
    4. Replay Idempotency: Subsequent retrievals / poll cycles do not double-bill Customer A.
    """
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
        viewer_key: Final = scenario.key(models=[model])

        # 1. Setup Customer A (low budget: 0.001) and Customer B (ample budget: 10.0)
        user_a: Final = f"user-a-{uuid.uuid4().hex[:8]}"
        gateway.post("/customer/new", {"user_id": user_a, "max_budget": 0.001})

        user_b: Final = f"user-b-{uuid.uuid4().hex[:8]}"
        gateway.post("/customer/new", {"user_id": user_b, "max_budget": 10.0})

        # 2. Upload batch input file for Customer A
        file_a_resp: Final = gateway.request_multipart(
            "/v1/files",
            {"purpose": "batch", "model": model},
            {"file": ("in.jsonl", batch_input_file(model), "application/jsonl")},
            key=key,
        )
        assert file_a_resp.status_code == 200, file_a_resp.text
        file_a_id: Final = string_value(JSON_OBJECT.validate_json(file_a_resp.content)["id"])

        # 3. Create batch for Customer A
        batch_a_resp: Final = gateway.request(
            "POST",
            "/v1/batches",
            {
                "input_file_id": file_a_id,
                "endpoint": "/v1/chat/completions",
                "completion_window": "24h",
                "model": model,
            },
            key=key,
            headers={"x-litellm-end-user-id": user_a},
        )
        assert batch_a_resp.status_code == 200, batch_a_resp.text
        batch_a_id: Final = string_value(JSON_OBJECT.validate_json(batch_a_resp.content)["id"])

        # 4. Wait for Customer A batch completion
        retrieval_a: Final = gateway.request("GET", f"/v1/batches/{batch_a_id}", key=key)
        assert retrieval_a.status_code == 200, retrieval_a.text
        assert retrieval_a.json()["status"] == "completed", retrieval_a.text

        # 5. Verify CheckBatchCost settlement for Customer A in LiteLLM_EndUserTable
        user_a_spend_rows: Final = eventually(
            lambda: read_rows(
                'SELECT spend FROM "LiteLLM_EndUserTable" WHERE user_id=%s',
                (user_a,),
            ),
            lambda values: len(values) == 1 and float(str(values[0]["spend"])) > 0.001,
            seconds=70,
        )
        spend_a_initial: Final = float(str(user_a_spend_rows[0]["spend"]))
        assert spend_a_initial > 0.001, f"Expected spend for {user_a}"

        # 6. Customer A subsequent request must be denied due to exceeded budget
        denied_a: Final = gateway.request(
            "POST",
            "/chat/completions",
            {
                "model": model,
                "messages": [{"role": "user", "content": "ping"}],
            },
            key=key,
            headers={"x-litellm-end-user-id": user_a},
        )
        assert denied_a.status_code in [400, 422], denied_a.text
        assert "budget" in denied_a.text.lower(), denied_a.text

        # 7. Customer B creates and settles their own batch using the SAME API key
        file_b_resp: Final = gateway.request_multipart(
            "/v1/files",
            {"purpose": "batch", "model": model},
            {"file": ("in.jsonl", batch_input_file(model), "application/jsonl")},
            key=key,
        )
        assert file_b_resp.status_code == 200, file_b_resp.text
        file_b_id: Final = string_value(JSON_OBJECT.validate_json(file_b_resp.content)["id"])

        batch_b_resp: Final = gateway.request(
            "POST",
            "/v1/batches",
            {
                "input_file_id": file_b_id,
                "endpoint": "/v1/chat/completions",
                "completion_window": "24h",
                "model": model,
            },
            key=key,
            headers={"x-litellm-end-user-id": user_b},
        )
        assert batch_b_resp.status_code == 200, batch_b_resp.text
        batch_b_id: Final = string_value(JSON_OBJECT.validate_json(batch_b_resp.content)["id"])

        retrieval_b: Final = gateway.request("GET", f"/v1/batches/{batch_b_id}", key=key)
        assert retrieval_b.status_code == 200, retrieval_b.text
        assert retrieval_b.json()["status"] == "completed", retrieval_b.text

        # 8. Verify Customer B's batch settled to B's record
        user_b_spend_rows: Final = eventually(
            lambda: read_rows(
                'SELECT spend FROM "LiteLLM_EndUserTable" WHERE user_id=%s',
                (user_b,),
            ),
            lambda values: len(values) == 1 and float(str(values[0]["spend"])) > 0,
            seconds=70,
        )
        assert len(user_b_spend_rows) == 1

        # Assert no cross-contamination: Customer A's spend did not absorb B's batch
        spend_a_current: Final = float(str(read_rows('SELECT spend FROM "LiteLLM_EndUserTable" WHERE user_id=%s', (user_a,))[0]["spend"]))
        assert spend_a_current == spend_a_initial, "Customer A spend must not change when Customer B runs a batch"

        # Customer B is NOT budget-denied (has ample budget)
        b_request: Final = gateway.request(
            "POST",
            "/chat/completions",
            {
                "model": model,
                "messages": [{"role": "user", "content": "ping"}],
            },
            key=key,
            headers={"x-litellm-end-user-id": user_b},
        )
        assert b_request.status_code != denied_a.status_code or "budget" not in b_request.text.lower()

        # 9. Creation vs Observation Immutability: Assert stored creator attribution before and after viewer read
        creator_before: Final = read_rows(
            'SELECT end_user_id FROM "LiteLLM_ManagedObjectTable" WHERE unified_object_id=%s',
            (batch_a_id,),
        )[0]["end_user_id"]
        assert creator_before == user_a, f"Expected creator {user_a}, got {creator_before}"

        # Retrieve Customer A's batch using an alternate authorized key
        retrieval_by_viewer: Final = gateway.request("GET", f"/v1/batches/{batch_a_id}", key=viewer_key)
        assert retrieval_by_viewer.status_code == 200, retrieval_by_viewer.text

        # Invariant 3: Unified Object Table creator immutability
        creator_after: Final = read_rows(
            'SELECT end_user_id FROM "LiteLLM_ManagedObjectTable" WHERE unified_object_id=%s',
            (batch_a_id,),
        )[0]["end_user_id"]
        assert creator_after == user_a, "Observation must not overwrite stored creator end_user_id"

        # 10. Replay / Single Billing Control: Scoped to Batch A settlement identity (Exactly-Once)
        a_spend_logs: Final = read_rows(
            'SELECT spend, end_user FROM "LiteLLM_SpendLogs" WHERE api_key=%s AND call_type=\'aretrieve_batch\' AND end_user=%s',
            (sha256(key.encode()).hexdigest(), user_a),
        )
        assert len(a_spend_logs) == 1, f"Expected exactly 1 spend log for Batch A, got {len(a_spend_logs)}"

        # Verify batch_processed is marked True on ManagedObjectTable
        batch_a_processed: Final = read_rows(
            'SELECT batch_processed FROM "LiteLLM_ManagedObjectTable" WHERE unified_object_id=%s',
            (batch_a_id,),
        )[0]["batch_processed"]
        assert bool(batch_a_processed) is True, "batch_processed must be True after completion"

        current_a_spend: Final = float(str(read_rows('SELECT spend FROM "LiteLLM_EndUserTable" WHERE user_id=%s', (user_a,))[0]["spend"]))
        assert current_a_spend == spend_a_initial, "Customer A must be billed exactly once"

        # --- POST-SETTLEMENT OBSERVATION IDEMPOTENCY ---
        # Verify that subsequent read/GET requests on a terminal batch do not trigger billing side effects
        re_retrieve: Final = gateway.request(
            "GET",
            f"/batches/{batch_a_id}",
            key=key,
        )
        assert re_retrieve.status_code == 200, re_retrieve.text

        # Verify spend logs count remains strictly 1 (GET observation does not append spend rows)
        post_observation_spend_logs: Final = read_rows(
            'SELECT spend FROM "LiteLLM_SpendLogs" WHERE api_key=%s AND call_type=\'aretrieve_batch\' AND end_user=%s',
            (sha256(key.encode()).hexdigest(), user_a),
        )
        assert len(post_observation_spend_logs) == 1, "Observation side-effect: duplicate spend row appended on terminal batch GET"

        # Verify EndUserTable spend has not incremented
        post_observation_spend: Final = float(str(read_rows('SELECT spend FROM "LiteLLM_EndUserTable" WHERE user_id=%s', (user_a,))[0]["spend"]))
        assert post_observation_spend == current_a_spend, f"Observation side-effect: spend increased from {current_a_spend} to {post_observation_spend}"

        # Verify Customer A remains strictly budget-denied
        recheck_denied: Final = gateway.request(
            "POST",
            "/chat/completions",
            {
                "model": model,
                "messages": [{"role": "user", "content": "ping"}],
            },
            key=key,
            headers={"x-litellm-end-user-id": user_a},
        )
        assert recheck_denied.status_code in [400, 422], recheck_denied.text
        assert "budget" in recheck_denied.text.lower(), recheck_denied.text