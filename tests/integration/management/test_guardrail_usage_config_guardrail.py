import itertools
import json
import time
import uuid
from collections import Counter
from collections.abc import Callable, Sequence
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Final

import pytest
import yaml
from pydantic import JsonValue

from tests.integration._support.client import Gateway, eventually, list_value, object_value, string_value
from tests.integration._support.database import scratch_database, write_rows
from tests.integration._support.process import owned_proxy
from tests.integration._support.wire import Reply, Request, wire_server

WINDOW: Final = {"start_date": "2026-01-01", "end_date": "2026-01-07"}
VENDOR_DELAY_SECONDS: Final = 0.25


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


def _allows_after_vendor_delay(request: Request) -> Reply:
    time.sleep(VENDOR_DELAY_SECONDS)
    return _allows(request)


def test_usage_overview_and_detail_report_the_latency_the_guardrail_added(gateway: Gateway, tmp_path: Path) -> None:
    guardrail_name: Final = "slow-vendor-" + uuid.uuid4().hex
    today: Final = datetime.now(timezone.utc).date()
    window: Final = {
        "start_date": (today - timedelta(days=1)).isoformat(),
        "end_date": (today + timedelta(days=1)).isoformat(),
    }
    runs: Final = 3
    with wire_server(_allows_after_vendor_delay) as vendor, scratch_database("guardrail_latency") as database_url:
        config: Final = _config_file(tmp_path / "declared", _generic_api(guardrail_name, vendor.url))
        with owned_proxy(gateway, config.parent, {"DATABASE_URL": database_url}, config=config) as proxy:
            guardrail_id: Final = string_value(listed_guardrail(proxy, guardrail_name)["guardrail_id"])
            with proxy.scenario() as scenario:
                model: Final = scenario.model()
                for _ in range(runs):
                    proxy.chat(model, text="hello")
                detail: Final = eventually(
                    lambda: proxy.get(f"/guardrails/usage/detail/{guardrail_id}", window),
                    lambda body: body["requestsEvaluated"] == runs,
                    seconds=70,
                )
                logs: Final = list_value(proxy.get("/guardrails/usage/logs", {"guardrail_id": guardrail_name})["logs"])
                rows: Final = list_value(proxy.get("/guardrails/usage/overview", window)["rows"])
    per_request: Final = tuple(object_value(row)["latency_ms"] for row in logs)
    assert len(per_request) == runs and all(
        isinstance(ms, float) and ms >= VENDOR_DELAY_SECONDS * 1000 for ms in per_request
    ), logs
    overview_latency: Final = tuple(
        object_value(row)["avgLatency"] for row in rows if object_value(row)["id"] == guardrail_id
    )
    assert overview_latency == (detail["avgLatency"],), rows
    average: Final = detail["avgLatency"]
    assert isinstance(average, float), detail
    assert average == pytest.approx(sum(ms for ms in per_request if isinstance(ms, float)) / runs, abs=1), (
        detail,
        logs,
    )


SEEDED_RUNS: Final = 350
RUNS_PER_TIMESTAMP: Final = 7
PAGE_SIZES: Final = (10, 50)


def _seed_runs_sharing_timestamps(database_url: str, prefix: str, guardrail_id: str, guardrail_name: str) -> None:
    write_rows(
        'INSERT INTO "LiteLLM_SpendLogGuardrailIndex" (request_id, guardrail_id, start_time) '
        "SELECT %s || lpad(g::text, 4, '0'), CASE WHEN g %% 2 = 0 THEN %s ELSE %s END, "
        "now() - ((g - 1) / %s::int) * interval '1 second' FROM generate_series(1, %s::int) AS g",
        (prefix, guardrail_name, guardrail_id, str(RUNS_PER_TIMESTAMP), str(SEEDED_RUNS)),
        database_url=database_url,
    )
    write_rows(
        'INSERT INTO "LiteLLM_SpendLogs" (request_id, call_type, api_key, spend, "startTime", "endTime") '
        "SELECT request_id, 'acompletion', 'integration-paging', 0, start_time, start_time "
        'FROM "LiteLLM_SpendLogGuardrailIndex" WHERE starts_with(request_id, %s)',
        (prefix,),
        database_url=database_url,
    )
    write_rows('ANALYZE "LiteLLM_SpendLogGuardrailIndex"', (), database_url=database_url)


def _logs_page(
    gateway: Gateway, guardrail_id: str, window: dict[str, str], page_size: int, page: int
) -> dict[str, JsonValue]:
    return gateway.get(
        "/guardrails/usage/logs",
        {**window, "guardrail_id": guardrail_id, "page": str(page), "page_size": str(page_size)},
    )


def _paged_request_ids(gateway: Gateway, guardrail_id: str, window: dict[str, str], page_size: int) -> list[str]:
    total: Final = _logs_page(gateway, guardrail_id, window, page_size, 1)["total"]
    assert isinstance(total, int), total
    pages: Final = (
        list_value(_logs_page(gateway, guardrail_id, window, page_size, page)["logs"])
        for page in range(1, -(-total // page_size) + 1)
    )
    return [string_value(object_value(entry)["id"]) for entry in itertools.chain.from_iterable(pages)]


def _paging_gaps(shown: Sequence[str], seeded: frozenset[str]) -> dict[str, list[str]]:
    counts: Final = Counter(shown)
    return {
        "repeated": sorted(request_id for request_id, times in counts.items() if times > 1),
        "missing": sorted(seeded - counts.keys()),
        "unexpected": sorted(counts.keys() - seeded),
    }


def test_usage_logs_pages_reach_every_run_once_when_runs_share_a_timestamp(gateway: Gateway, tmp_path: Path) -> None:
    guardrail_name: Final = "api-token-redact-" + uuid.uuid4().hex
    prefix: Final = f"paging-{uuid.uuid4().hex}-"
    today: Final = datetime.now(timezone.utc).date()
    window: Final = {
        "start_date": (today - timedelta(days=1)).isoformat(),
        "end_date": (today + timedelta(days=1)).isoformat(),
    }
    seeded: Final = frozenset(f"{prefix}{index:04d}" for index in range(1, SEEDED_RUNS + 1))
    with scratch_database("logs_paging") as database_url:
        declared: Final = _config_file(tmp_path / "declared", _content_filter(guardrail_name))
        with owned_proxy(gateway, declared.parent, {"DATABASE_URL": database_url}, config=declared) as candidate:
            guardrail_id: Final = string_value(listed_guardrail(candidate, guardrail_name)["guardrail_id"])
            _seed_runs_sharing_timestamps(database_url, prefix, guardrail_id, guardrail_name)
            gaps: Final = {
                page_size: _paging_gaps(_paged_request_ids(candidate, guardrail_id, window, page_size), seeded)
                for page_size in PAGE_SIZES
            }
    assert gaps == {page_size: {"repeated": [], "missing": [], "unexpected": []} for page_size in PAGE_SIZES}
