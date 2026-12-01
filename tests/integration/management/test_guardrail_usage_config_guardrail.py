import json
import uuid
from collections.abc import Callable
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Final

import pytest
import yaml
from pydantic import JsonValue

from tests.integration._support.client import Gateway, eventually, object_value, string_value
from tests.integration._support.database import read_rows, scratch_database
from tests.integration._support.process import OwnedState, owned_proxy
from tests.integration._support.wire import Reply, Request, wire_server

WINDOW: Final = {"start_date": "2026-01-01", "end_date": "2026-01-07"}


def listed_guardrail(gateway: Gateway, guardrail_name: str) -> dict[str, JsonValue]:
    listed: Final = gateway.get("/v2/guardrails/list")["guardrails"]
    assert isinstance(listed, list), listed
    matches: Final = tuple(object_value(row) for row in listed if object_value(row)["guardrail_name"] == guardrail_name)
    assert len(matches) == 1, f"{guardrail_name} appears {len(matches)} times in {listed}"
    return matches[0]


@pytest.mark.covers("mgmt.guardrails.usage.config_yaml_guardrail_has_detail_and_overview_row")
def test_config_yaml_guardrail_is_served_by_usage_detail_and_overview(gateway: Gateway, tmp_path: Path) -> None:
    guardrail_name: Final = "tool-permission-" + uuid.uuid4().hex
    config: Final = yaml.safe_load(Path("tests/integration/proxy_config.yaml").read_text())
    config["guardrails"] = [
        {
            "guardrail_name": guardrail_name,
            "litellm_params": {
                "guardrail": "tool_permission",
                "mode": "post_call",
                "default_on": False,
                "rules": [{"id": "deny_delete", "tool_name": "(?i)^.*(delete|drop).*", "decision": "deny"}],
                "default_action": "allow",
                "on_disallowed_action": "block",
            },
            "guardrail_info": {"type": "Tool Permission", "description": "declared in config.yaml"},
        }
    ]
    path: Final = tmp_path / "guardrail.yaml"
    path.write_text(yaml.safe_dump(config))
    with owned_proxy(gateway, tmp_path, {}, config=path) as candidate:
        guardrail_id: Final = string_value(listed_guardrail(candidate, guardrail_name)["guardrail_id"])
        detail: Final = candidate.request("GET", f"/guardrails/usage/detail/{guardrail_id}", params=WINDOW)
        assert detail.status_code == 200, detail.text
        body: Final = object_value(detail.json())
        assert {
            "guardrail_id": body["guardrail_id"],
            "guardrail_name": body["guardrail_name"],
            "provider": body["provider"],
            "type": body["type"],
            "description": body["description"],
            "requestsEvaluated": body["requestsEvaluated"],
            "failRate": body["failRate"],
        } == {
            "guardrail_id": guardrail_id,
            "guardrail_name": guardrail_name,
            "provider": "tool_permission",
            "type": "Tool Permission",
            "description": "declared in config.yaml",
            "requestsEvaluated": 0,
            "failRate": 0.0,
        }, detail.text
        overview: Final = candidate.request("GET", "/guardrails/usage/overview", params=WINDOW)
        assert overview.status_code == 200, overview.text
        rows: Final = object_value(overview.json())["rows"]
        assert isinstance(rows, list), overview.text
        config_rows: Final = tuple(object_value(row) for row in rows if object_value(row)["id"] == guardrail_id)
        assert len(config_rows) == 1, overview.text
        assert (config_rows[0]["name"], config_rows[0]["provider"], config_rows[0]["requestsEvaluated"]) == (
            guardrail_name,
            "tool_permission",
            0,
        ), overview.text
        missing: Final = candidate.request("GET", f"/guardrails/usage/detail/{uuid.uuid4()}", params=WINDOW)
        assert missing.status_code == 404, missing.text


def _config_file(directory: Path, guardrail: dict[str, JsonValue] | None) -> Path:
    config: Final = yaml.safe_load(Path("tests/integration/proxy_config.yaml").read_text())
    if guardrail is not None:
        policy: Final = f"policy-{guardrail['guardrail_name']}"
        config["guardrails"] = [guardrail]
        config["policies"] = {policy: {"guardrails": {"add": [guardrail["guardrail_name"]]}}}
        config["policy_attachments"] = [{"policy": policy, "scope": "*"}]
    directory.mkdir()
    path: Final = directory / "config.yaml"
    path.write_text(yaml.safe_dump(config))
    return path


def _content_filter(guardrail_name: str) -> dict[str, JsonValue]:
    return {
        "guardrail_name": guardrail_name,
        "litellm_params": {
            "guardrail": "litellm_content_filter",
            "mode": "pre_call",
            "patterns": [
                {"pattern_type": "regex", "pattern": "tok_[a-z0-9]{12}", "name": "api_token", "action": "MASK"}
            ],
        },
    }


def _generic_api(guardrail_name: str, api_base: str) -> dict[str, JsonValue]:
    return {
        "guardrail_name": guardrail_name,
        "litellm_params": {
            "guardrail": "generic_guardrail_api",
            "mode": "pre_call",
            "api_base": api_base,
            "api_key": "synthetic-guardrail-key",
        },
    }


def _allows(request: Request) -> Reply:
    return Reply(body=json.dumps({"action": "NONE"}).encode())


def _rows_with_runs(
    gateway: Gateway, window: dict[str, str], ids: tuple[str, ...]
) -> list[tuple[JsonValue, JsonValue]]:
    rows: Final = gateway.get("/guardrails/usage/overview", window)["rows"]
    assert isinstance(rows, list), rows
    return [
        (object_value(row)["id"], object_value(row)["requestsEvaluated"])
        for row in rows
        if object_value(row)["id"] in ids
    ]


@pytest.mark.parametrize(
    ("declared_guardrail", "runs_stored_under"),
    [(lambda name, _vendor: _content_filter(name), "guardrail_id"), (_generic_api, "guardrail_name")],
    ids=["content_filter_stores_runs_under_its_id", "generic_api_stores_runs_under_its_name"],
)
def test_usage_detail_serves_the_stored_runs_of_a_guardrail_removed_from_config(
    gateway: Gateway,
    tmp_path: Path,
    declared_guardrail: Callable[[str, str], dict[str, JsonValue]],
    runs_stored_under: str,
) -> None:
    guardrail_name: Final = "api-token-redact-" + uuid.uuid4().hex
    today: Final = datetime.now(timezone.utc).date()
    window: Final = {
        "start_date": (today - timedelta(days=1)).isoformat(),
        "end_date": (today + timedelta(days=1)).isoformat(),
    }
    runs: Final = 3
    with wire_server(_allows) as vendor, scratch_database("removed_guardrail") as database_url:
        one_database: Final = {"DATABASE_URL": database_url}
        declared: Final = _config_file(tmp_path / "declared", declared_guardrail(guardrail_name, vendor.url))
        with owned_proxy(gateway, declared.parent, one_database, config=declared) as before:
            guardrail_id: Final = string_value(listed_guardrail(before, guardrail_name)["guardrail_id"])
            with before.scenario() as scenario:
                model: Final = scenario.model()
                for _ in range(runs):
                    before.chat(model, text="rotate tok_abcdef123456 today")
                stored: Final = eventually(
                    lambda: before.get(f"/guardrails/usage/detail/{guardrail_id}", window),
                    lambda body: body["requestsEvaluated"] == runs,
                    seconds=70,
                )
                assert before.get(f"/guardrails/usage/detail/{guardrail_name}", window) == stored
                assert before.get("/guardrails/usage/logs", {"guardrail_id": guardrail_name})["total"] == runs
        removed: Final = _config_file(tmp_path / "removed", None)
        with owned_proxy(gateway, removed.parent, one_database, config=removed) as after:
            listed: Final = after.get("/v2/guardrails/list")["guardrails"]
            assert isinstance(listed, list), listed
            assert guardrail_name not in [object_value(row)["guardrail_name"] for row in listed], listed
            stored_under: Final = {"guardrail_id": guardrail_id, "guardrail_name": guardrail_name}[runs_stored_under]
            assert _rows_with_runs(after, window, (guardrail_id, guardrail_name)) == [(stored_under, runs)]
            logs: Final = after.get("/guardrails/usage/logs", {"guardrail_id": stored_under})
            assert logs["total"] == runs, logs
            detail: Final = after.request("GET", f"/guardrails/usage/detail/{stored_under}", params=window)
            assert detail.status_code == 200, detail.text
            assert object_value(detail.json()) == {
                **stored,
                "guardrail_id": stored_under,
                "guardrail_name": stored_under,
                "provider": "Unknown",
                "type": "Guardrail",
                "description": None,
            }, detail.text
            outside_window: Final = after.get(f"/guardrails/usage/detail/{stored_under}", WINDOW)
            assert (outside_window["requestsEvaluated"], outside_window["time_series"]) == (0, []), outside_window
            missing: Final = after.request("GET", f"/guardrails/usage/detail/{uuid.uuid4()}", params=window)
            assert missing.status_code == 404, missing.text


@pytest.mark.parametrize(
    ("disable_error_logs", "raw_input_mode", "error_log_reload"),
    [
        pytest.param(True, None, None, id="no-error-logs"),
        pytest.param(False, None, None, id="error-logs"),
        pytest.param(True, "sequential", None, id="raw-input"),
        pytest.param(True, "parallel", None, id="parallel-raw-input"),
        pytest.param(True, None, "enable", id="enable-error-logs-during-failure"),
        pytest.param(True, None, "rebuild-outcome", id="enable-error-logs-with-rebuilt-outcome"),
        pytest.param(True, None, "mixed-outcome", id="enable-error-logs-with-mixed-rebuilds"),
        pytest.param(True, None, "annotated-outcome", id="enable-error-logs-with-annotated-outcome"),
        pytest.param(True, None, "drop-rebuilt-pass", id="enable-error-logs-with-dropped-pass"),
        pytest.param(True, None, "shared-id", id="enable-error-logs-with-shared-id"),
        pytest.param(True, None, "record-callback-block", id="record-callback-block-with-error-logs-disabled"),
        pytest.param(True, None, "pulse", id="disable-error-logs-again-before-flush"),
    ],
)
@pytest.mark.parametrize("use_spend_logs_ledger", [True, False], ids=["rust-writer", "python-writer"])
def test_blocked_guardrails_are_counted_with_or_without_error_logs(
    gateway: Gateway,
    tmp_path: Path,
    disable_error_logs: bool,
    use_spend_logs_ledger: bool,
    raw_input_mode: str | None,
    error_log_reload: str | None,
) -> None:
    reply: Final = Reply(
        body=json.dumps(
            {
                "id": "chatcmpl-guardrail-usage",
                "object": "chat.completion",
                "model": "gpt-4o-mini",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "rejectoutput"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 7, "completion_tokens": 3, "total_tokens": 10},
            }
        ).encode()
    )
    config: Final = yaml.safe_load(Path("tests/integration/proxy_config.yaml").read_text())
    callback_block: Final = error_log_reload == "record-callback-block"
    if error_log_reload is None or callback_block:
        config["general_settings"]["disable_error_logs"] = disable_error_logs
    config["general_settings"]["use_spend_logs_ledger"] = use_spend_logs_ledger
    config["litellm_settings"]["cache"] = False
    rebuild_outcome: Final = error_log_reload in {
        "rebuild-outcome",
        "mixed-outcome",
        "annotated-outcome",
        "drop-rebuilt-pass",
        "shared-id",
    }
    overlapping_responses: Final = error_log_reload in {"mixed-outcome", "drop-rebuilt-pass", "shared-id"}
    if error_log_reload is not None:
        if error_log_reload == "pulse":
            config["general_settings"]["proxy_batch_write_at"] = 120
        (tmp_path / "reload_logging.py").write_text(
            f"PULSE = {error_log_reload == 'pulse'}\n"
            f"REBUILD_OUTCOME = {rebuild_outcome}\n"
            f"OVERLAPPING_RESPONSES = {overlapping_responses}\n"
            f"RELOAD_MODE = {error_log_reload!r}\n"
            """
import json

from fastapi import HTTPException
from litellm.integrations.custom_guardrail import CustomGuardrail
from litellm.integrations.custom_logger import CustomLogger
from litellm.proxy import proxy_server
from litellm.proxy.utils import request_spend_log_flush


class InputFilter(CustomGuardrail):
    async def async_pre_call_hook(self, user_api_key_dict, cache, data, call_type):
        proxy_server.general_settings.apply_db_row("general_settings", {"disable_error_logs": True})
        blocked = data["messages"][0]["content"] == "rejectinput"
        tracing_detail = {"guardrail_id": "canonical-input-filter"} if RELOAD_MODE == "shared-id" else None
        self.add_standard_logging_guardrail_information_to_request_data(
            guardrail_json_response={"blocked": blocked} if not OVERLAPPING_RESPONSES else (
                {"source": "input-filter", "detail": "block"} if blocked else {"source": "input-filter"}
            ),
            request_data=data,
            guardrail_status="guardrail_intervened" if blocked else "success",
            tracing_detail=tracing_detail,
        )
        if blocked:
            if OVERLAPPING_RESPONSES:
                self.add_standard_logging_guardrail_information_to_request_data(
                    guardrail_json_response={"source": "input-filter"},
                    request_data=data,
                    guardrail_status="success",
                    tracing_detail=tracing_detail,
                )
            raise HTTPException(400, detail="input-filter blocked the request")
        return data


class EnableErrorLogs(CustomLogger):
    async def async_post_call_failure_hook(self, request_data, original_exception, **kwargs):
        if RELOAD_MODE == "record-callback-block":
            if "input-filter" in str(original_exception):
                CustomGuardrail(guardrail_name="callback-filter").add_standard_logging_guardrail_information_to_request_data(
                    guardrail_json_response={"blocked": True},
                    request_data=request_data,
                    guardrail_status="guardrail_intervened",
                    tracing_detail={"guardrail_id": "callback-filter"},
                )
            return
        if "input-filter" in str(original_exception):
            evaluations = request_data["metadata"]["standard_logging_guardrail_information"]
            if not PULSE:
                evaluations[:] = json.loads(json.dumps(evaluations))
            if RELOAD_MODE in {"drop-rebuilt-pass", "shared-id"}:
                evaluations[:] = evaluations[:1]
            for evaluation in evaluations:
                if evaluation["guardrail_name"] == "input-filter":
                    if RELOAD_MODE != "shared-id":
                        assert "guardrail_id" not in evaluation
                        evaluation["guardrail_id"] = "canonical-input-filter"
                    if REBUILD_OUTCOME:
                        evaluation["guardrail_status"] = "success"
            if RELOAD_MODE == "mixed-outcome":
                evaluations[1]["guardrail_response"]["annotation"] = "reviewed"
                request_data["parent_request_id"] = "outer-request"
            if RELOAD_MODE == "annotated-outcome":
                evaluations[0]["guardrail_response"]["annotation"] = "reviewed"
        if not PULSE or "input-filter" in str(original_exception):
            proxy_server.general_settings.apply_db_row("general_settings", {"disable_error_logs": False})
        else:
            request_spend_log_flush(proxy_server.prisma_client)


logger = EnableErrorLogs()
"""
        )
        config["litellm_settings"]["callbacks"] = ["reload_logging.logger"]
    config["guardrails"] = [
        {
            "guardrail_name": name,
            "litellm_params": {
                "guardrail": (
                    "reload_logging.InputFilter"
                    if mode == "pre_call" and error_log_reload is not None and not callback_block
                    else "litellm_content_filter"
                ),
                "mode": mode,
                "default_on": True,
                "blocked_words": [{"keyword": keyword, "action": "BLOCK"}],
                **(
                    {"scan_raw_request": True, "run_in_parallel": raw_input_mode == "parallel"}
                    if mode == "pre_call" and raw_input_mode is not None
                    else {}
                ),
            },
        }
        for name, mode, keyword in (
            ("input-filter", "pre_call", "rejectinput"),
            ("output-filter", "post_call", "rejectoutput"),
        )
    ]
    path: Final = tmp_path / "blocked.yaml"
    today: Final = datetime.now(timezone.utc).date()
    window: Final = {
        "start_date": (today - timedelta(days=1)).isoformat(),
        "end_date": (today + timedelta(days=1)).isoformat(),
    }
    with wire_server(lambda _: reply) as upstream, scratch_database("blocked_guardrails") as database_url:
        model: Final = "guardrail-usage-model"
        config["model_list"] = [
            {
                "model_name": model,
                "litellm_params": {
                    "model": "openai/gpt-4o-mini",
                    "api_base": f"{upstream.url}/v1",
                    "api_key": "synthetic-model-key",
                },
            }
        ]
        path.write_text(yaml.safe_dump(config))
        env: Final = {
            "DATABASE_URL": database_url,
            **({"SPEND_LOG_QUEUE_POLL_INTERVAL": "120"} if error_log_reload == "pulse" else {}),
        }
        with owned_proxy(gateway, tmp_path, env, config=path) as proxy:
            def failure_logs() -> list[dict[str, JsonValue]]:
                return read_rows(
                    'SELECT status FROM "LiteLLM_SpendLogs" WHERE model_group = %s',
                    (model,),
                    database_url=database_url,
                )

            logs_enabled: Final = not disable_error_logs or rebuild_outcome or error_log_reload == "enable"
            for prompt, guardrail in (("rejectinput", "input-filter"), ("hello", "output-filter")):
                response: Final = proxy.request(
                    "POST",
                    "/v1/chat/completions",
                    {"model": model, "messages": [{"role": "user", "content": prompt}]},
                )
                assert response.status_code == 400 and guardrail in response.text, response.text
                if logs_enabled and error_log_reload is not None and guardrail == "input-filter":
                    eventually(failure_logs, lambda rows: rows == [{"status": "failure"}], seconds=35)

            expected: Final = (
                (4, 3, 25.0)
                if callback_block
                else (4, 1, 75.0)
                if overlapping_responses
                else (3, 1, 66.7)
                if rebuild_outcome
                else (3, 2, 33.3)
            )
            overview: Final = eventually(
                lambda: proxy.get("/guardrails/usage/overview", window),
                lambda body: body["totalRequests"] >= expected[0],
                seconds=35,
                return_last_on_timeout=True,
            )
            assert (overview["totalRequests"], overview["totalBlocked"], overview["passRate"]) == expected, overview
            if error_log_reload is not None:
                canonical: Final = read_rows(
                    'SELECT blocked_count AS blocked FROM "LiteLLM_DailyGuardrailMetrics" WHERE guardrail_id = %s',
                    ("callback-filter" if callback_block else "canonical-input-filter",),
                    database_url=database_url,
                )
                assert canonical == [{"blocked": 0 if rebuild_outcome else 1}]
            assert len(upstream.drain()) == 1
            if logs_enabled:
                eventually(failure_logs, lambda rows: rows == [{"status": "failure"}] * 2, seconds=35)
            else:
                assert failure_logs() == []
            output_id: Final = string_value(listed_guardrail(proxy, "output-filter")["guardrail_id"])
            if logs_enabled:
                eventually(
                    lambda: proxy.get("/guardrails/usage/logs", {"guardrail_id": output_id}),
                    lambda body: body["total"] == 1,
                    seconds=35,
                )
            else:
                indexed: Final = proxy.get("/guardrails/usage/logs", {"guardrail_id": output_id})
                assert indexed["total"] == 0, indexed


def test_copied_raw_policy_pipeline_blocks_are_counted_without_failure_logs(gateway: Gateway, tmp_path: Path) -> None:
    (tmp_path / "pipeline_filter.py").write_text(
        """
from fastapi import HTTPException
from litellm.integrations.custom_guardrail import CustomGuardrail


class PipelineFilter(CustomGuardrail):
    async def async_pre_call_hook(self, user_api_key_dict, cache, data, call_type):
        prompt = data["messages"][0]["content"]
        verdict_data = {**data, "metadata": dict(data["metadata"])} if prompt == "copied" else data
        self.add_standard_logging_guardrail_information_to_request_data(
            guardrail_json_response={"action": "BLOCK"},
            request_data=verdict_data,
            guardrail_status="guardrail_intervened",
        )
        raise HTTPException(status_code=400, detail="blocked by pipeline filter")
"""
    )
    model: Final = "raw-pipeline-model"
    guardrail: Final = "raw-pipeline-filter"
    policy: Final = "raw-pipeline-policy"
    today: Final = datetime.now(timezone.utc).date()
    window: Final = {"start_date": today.isoformat(), "end_date": today.isoformat()}
    config: Final = yaml.safe_load(Path("tests/integration/proxy_config.yaml").read_text())
    config["general_settings"]["disable_error_logs"] = True
    config["guardrails"] = [
        {
            "guardrail_name": guardrail,
            "litellm_params": {
                "guardrail": "pipeline_filter.PipelineFilter",
                "mode": "pre_call",
                "scan_raw_request": True,
            },
        }
    ]
    config["policies"] = {
        policy: {
            "guardrails": {"add": [guardrail]},
            "pipeline": {"mode": "pre_call", "steps": [{"guardrail": guardrail}]},
        }
    }
    config["policy_attachments"] = [{"policy": policy, "models": [model]}]
    with wire_server(lambda _: Reply(status=500)) as upstream:
        config["model_list"] = [
            {
                "model_name": model,
                "litellm_params": {
                    "model": "openai/gpt-5.4-mini",
                    "api_base": f"{upstream.url}/v1",
                    "api_key": "synthetic-model-key",
                },
            }
        ]
        path: Final = tmp_path / "pipeline.yaml"
        path.write_text(yaml.safe_dump(config))
        with owned_proxy(gateway, tmp_path, {}, config=path, state=OwnedState.PRIVATE) as proxy:
            for prompt in ("in-place", "copied"):
                result: Final = proxy.request(
                    "POST",
                    "/v1/chat/completions",
                    {"model": model, "messages": [{"role": "user", "content": prompt}]},
                )
                assert result.status_code == 400 and "blocked by pipeline filter" in result.text, result.text
            overview: Final = eventually(
                lambda: proxy.get("/guardrails/usage/overview", window),
                lambda body: body["totalBlocked"] == 2,
                seconds=35,
                return_last_on_timeout=True,
            )
            assert (overview["totalRequests"], overview["totalBlocked"], overview["passRate"]) == (2, 2, 0), overview
            assert upstream.drain() == ()
            assert proxy.rows('SELECT request_id FROM "LiteLLM_SpendLogs" WHERE model_group = %s', (model,)) == []


def test_guardrail_rejections_before_provider_routing_count_without_failure_logs(
    gateway: Gateway, tmp_path: Path
) -> None:
    model: Final = "guardrail-route-model"
    guardrail: Final = "input-filter"
    prompt: Final = "rejectinput"
    today: Final = datetime.now(timezone.utc).date()
    window: Final = {
        "start_date": (today - timedelta(days=1)).isoformat(),
        "end_date": (today + timedelta(days=1)).isoformat(),
    }
    requests: Final[tuple[tuple[str, dict[str, JsonValue]], ...]] = (
        ("/apply_guardrail", {"guardrail_name": guardrail, "text": prompt}),
        ("/v1/chat/completions", {"model": model, "messages": [{"role": "user", "content": prompt}], "stream": True}),
        ("/v1/responses", {"model": model, "input": prompt}),
    )
    with wire_server(lambda _: Reply(status=500)) as upstream:
        path: Final = tmp_path / "blocked-routes.yaml"
        settings: Final = yaml.safe_load(Path("tests/integration/proxy_config.yaml").read_text())
        settings["general_settings"]["disable_error_logs"] = True
        settings["model_list"] = [
            {
                "model_name": model,
                "litellm_params": {
                    "model": "openai/gpt-5.4-mini",
                    "api_base": f"{upstream.url}/v1",
                    "api_key": "synthetic-model-key",
                },
            }
        ]
        settings["guardrails"] = [
            {
                "guardrail_name": guardrail,
                "litellm_params": {
                    "guardrail": "litellm_content_filter",
                    "mode": "pre_call",
                    "default_on": True,
                    "blocked_words": [{"keyword": prompt, "action": "BLOCK"}],
                },
            }
        ]
        path.write_text(yaml.safe_dump(settings))
        with owned_proxy(gateway, tmp_path, {}, config=path, state=OwnedState.PRIVATE) as proxy:
            for count, (route, body) in enumerate(requests, start=1):
                response: Final = proxy.request("POST", route, body)
                assert response.status_code == 400 and "Content blocked" in response.text, (route, response.text)
                overview: Final = eventually(
                    lambda: proxy.get("/guardrails/usage/overview", window),
                    lambda data, expected=count: data["totalBlocked"] == expected,
                    seconds=35,
                    return_last_on_timeout=True,
                )
                assert (overview["totalRequests"], overview["totalBlocked"], overview["passRate"]) == (
                    count,
                    count,
                    0,
                ), (route, overview)
            assert proxy.rows('SELECT request_id FROM "LiteLLM_SpendLogs" WHERE status = %s', ("failure",)) == []
        assert upstream.drain() == ()


@pytest.mark.parametrize(
    ("run_in_parallel", "policy_pipeline"),
    [(False, False), (True, False), (False, True)],
    ids=["sequential", "parallel", "policy-pipeline-tuple"],
)
def test_raw_request_guardrail_does_not_change_request_spend(
    gateway: Gateway, tmp_path: Path, run_in_parallel: bool, policy_pipeline: bool
) -> None:
    (tmp_path / "priced_filter.py").write_text(
        """
from fastapi import HTTPException

from litellm.integrations.custom_guardrail import CustomGuardrail


class PricedFilter(CustomGuardrail):
    async def async_pre_call_hook(self, user_api_key_dict, cache, data, call_type):
        prompt = data["messages"][0]["content"]
        blocked = prompt.endswith("hold for review")
        self.add_standard_logging_guardrail_information_to_request_data(
            guardrail_json_response={"review": blocked},
            request_data=data,
            guardrail_status="guardrail_intervened" if blocked else "success",
            tracing_detail={"guardrail_cost": 0.25},
        )
        if prompt.startswith("pipeline "):
            metadata = data["metadata"]
            key = "standard_logging_guardrail_information"
            metadata[key] = tuple(metadata[key])
        if blocked:
            raise HTTPException(status_code=400, detail="held for review")
        return data
"""
    )
    reply: Final = Reply(
        body=json.dumps(
            {
                "id": "chatcmpl-priced-raw-guardrail",
                "object": "chat.completion",
                "model": "gpt-5.4-mini",
                "choices": [
                    {"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "ready"}}
                ],
                "usage": {"prompt_tokens": 5, "completion_tokens": 1, "total_tokens": 6},
            }
        ).encode()
    )
    model: Final = "priced-raw-guardrail-model"
    input_rate: Final = 0.01
    output_rate: Final = 0.02
    with wire_server(lambda _: reply) as upstream:
        config: Final = yaml.safe_load(Path("tests/integration/proxy_config.yaml").read_text())
        config["general_settings"]["disable_error_logs"] = False
        config["model_list"] = [
            {
                "model_name": model,
                "litellm_params": {
                    "model": "openai/gpt-5.4-mini",
                    "api_base": f"{upstream.url}/v1",
                    "api_key": "synthetic-model-key",
                    "input_cost_per_token": input_rate,
                    "output_cost_per_token": output_rate,
                },
            }
        ]
        config["guardrails"] = [
            {
                "guardrail_name": "priced-raw-filter",
                "litellm_params": {
                    "guardrail": "priced_filter.PricedFilter",
                    "mode": "pre_call",
                    "scan_raw_request": True,
                    "run_in_parallel": run_in_parallel,
                    "default_on": not policy_pipeline,
                },
            }
        ]
        if policy_pipeline:
            config["policies"] = {
                "priced-policy": {
                    "guardrails": {"add": ["priced-raw-filter"]},
                    "pipeline": {"mode": "pre_call", "steps": [{"guardrail": "priced-raw-filter"}]},
                }
            }
            config["policy_attachments"] = [{"policy": "priced-policy", "models": [model]}]
        path: Final = tmp_path / "priced-raw-filter.yaml"
        path.write_text(yaml.safe_dump(config))
        with owned_proxy(gateway, tmp_path, {}, config=path, state=OwnedState.PRIVATE) as proxy:
            prefix: Final = "pipeline " if policy_pipeline else ""
            for prompt, expected_status in (("routine request", 200), ("hold for review", 400)):
                result: Final = proxy.request(
                    "POST",
                    "/v1/chat/completions",
                    {"model": model, "messages": [{"role": "user", "content": prefix + prompt}]},
                )
                assert result.status_code == expected_status, result.text
            spend_rows: Final = eventually(
                lambda: proxy.rows(
                    'SELECT status, spend FROM "LiteLLM_SpendLogs" WHERE model_group = %s ORDER BY status',
                    (model,),
                ),
                lambda rows: len(rows) == 2,
            )
            assert spend_rows == [
                {"status": "failure", "spend": 0.0},
                {"status": "success", "spend": pytest.approx(5 * input_rate + output_rate)},
            ], spend_rows
