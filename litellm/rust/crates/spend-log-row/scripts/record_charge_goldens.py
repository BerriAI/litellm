"""Records what Python's accounting projection gives for each accounting payload, so
`src/charge.rs` is checked against it without keeping a Python replay in the test.

    .venv/bin/python litellm/rust/crates/spend-log-row/scripts/record_charge_goldens.py

Reads the payloads `record_goldens.py` wrote to `tests/goldens/ledger_rows.jsonl`, adds the
scenarios below, and writes `tests/goldens/charges.json`.
"""

import copy
import json
from pathlib import Path
from types import SimpleNamespace

from litellm.accounting.delivery_projection import project_deliveries
from litellm.accounting.projection import Contribution, project
from litellm.proxy.db.daily_spend_bulk_upsert import DAILY_SPEND_TABLES, conflict_key, hashed_row_id
from litellm.proxy.db.model_insights_tasks import load_model_insight_tasks
from litellm.proxy.route_llm_request import _SPEND_ENDPOINT_BY_CALL_TYPE

GOLDENS = Path(__file__).resolve().parents[1] / "tests" / "goldens"

BASE = {
    "request_id": "req-1",
    "call_type": "anthropic_messages",
    "api_key": "hashed-key",
    "startTime": "2026-03-04T23:30:00.250000+00:00",
    "model": "claude-sonnet",
    "user": "user-1",
    "team_id": "team-1",
    "organization_id": "org-1",
    "spend": 0.25,
    "prompt_tokens": 120,
    "completion_tokens": 30,
    "request_tags": '["blue", "task:debugging", "blue", ""]',
    "end_user": "end-1",
    "model_group": "claude",
    "mcp_namespaced_tool_name": None,
    "agent_id": "agent-1",
    "custom_llm_provider": "anthropic",
    "request_duration_ms": 840,
    "status": "success",
    "metadata": {
        "user_api_key_customer_usage": None,
        "internal_call_origin": None,
        "guardrail_information": None,
        "status": "success",
        "usage_object": {"cache_read_input_tokens": 40, "cache_creation_input_tokens": 12},
        "compression_savings": {"tokens_saved": 9},
        "billed_retry_attempt": False,
        "accounting_entities": {
            "api_key": "hashed-key",
            "user": "user-1",
            "proxy_budget_name": "litellm-proxy-budget",
            "team_id": "team-1",
            "organization_id": "org-1",
            "end_user": "end-1",
            "agent_id": "agent-1",
            "project_id": "project-1",
        },
        "accounting_savings": {
            "compression": 0.01,
            "prompt_caching": 0.02,
            "autorouter": 0.03,
            "gateway_injected_caching": 0.04,
        },
        "accounting_guardrail_spend": 0.05,
        "accounting_customer_margin_spend": 0.06,
        "cache_cost_breakdown": {"cache_read_cost": 0.001, "cache_creation_cost": 0.002},
        "accounting_model_access_groups": ["group-a", "group-b"],
        "accounting_windows": [
            {
                "entity_type": "key",
                "entity_id": "hashed-key",
                "window_duration": "1d",
                "window_start": "2026-03-04T00:00:00+00:00",
            }
        ],
    },
}


def _with(*changes: tuple[str, object]) -> dict:
    payload = copy.deepcopy(BASE)
    for path, value in changes:
        target = payload
        *parents, last = path.split(".")
        for parent in parents:
            target = target[parent]
        if value is ...:
            del target[last]
        else:
            target[last] = value
    return payload


CUSTOMER = {"customer_org_id": "corg-1", "customer_team_id": "cteam-1", "customer_member_id": "cmember-1"}
GUARDRAILS = [
    {
        "guardrail_id": "guard-1",
        "guardrail_name": "bedrock",
        "guardrail_provider": "bedrock",
        "guardrail_usage": {"contentPolicyUnits": 3, "wordPolicyUnits": 2, "zero": 0, "flag": True},
        "guardrail_cost_by_unit": {"contentPolicyUnits": 0.003, "wordPolicyUnits": None},
        "guardrail_cost_in_spend": True,
    },
    {
        "guardrail_name": "headroom-guard",
        "guardrail_provider": "headroom",
        "guardrail_usage": {"units": 4},
        "guardrail_response": {"tokens_saved": 17},
    },
    {
        "guardrail_id": "guard-report-only",
        "guardrail_usage": {"units": 5},
        "guardrail_cost_by_unit": {"units": 0.5},
        "guardrail_cost_in_spend": False,
    },
    {"guardrail_id": "guard-malformed", "guardrail_usage": {"units": 6}, "guardrail_cost_by_unit": {"units": -1}},
    {"guardrail_id": "guard-no-usage"},
]

SCENARIOS = {
    "every_entity": _with(),
    "later_request_same_rows": _with(
        ("request_id", "req-2"),
        ("spend", 0.5),
        ("startTime", "2026-03-04T23:10:00+00:00"),
        ("request_duration_ms", 100),
    ),
    "customer_named_by_the_request": _with(
        *((f"metadata.accounting_entities.{key}", value) for key, value in CUSTOMER.items()),
        ("metadata.accounting_entities.app_id", "app-1"),
        ("metadata.accounting_entities.app_group_id", "group-1"),
    ),
    "customer_from_the_key": _with(("metadata.user_api_key_customer_usage", json.dumps(CUSTOMER))),
    "customer_org_only": _with(("metadata.user_api_key_customer_usage", json.dumps({"customer_org_id": "corg-2"}))),
    "customer_attribution_with_an_unknown_field": _with(
        ("metadata.user_api_key_customer_usage", json.dumps({**CUSTOMER, "extra": 1}))
    ),
    "customer_attribution_not_json": _with(("metadata.user_api_key_customer_usage", "{")),
    "customer_after_utc_midnight": _with(
        ("metadata.user_api_key_customer_usage", json.dumps(CUSTOMER)),
        ("startTime", "2026-03-04T23:30:00-05:00"),
    ),
    "jwt_session_key": _with(("metadata.accounting_entities.api_key", "jwt-session-abc")),
    "no_user": _with(("user", None), ("metadata.accounting_entities.user", None)),
    "no_team_or_org": _with(
        ("team_id", ""),
        ("organization_id", ""),
        ("metadata.accounting_entities.team_id", None),
        ("metadata.accounting_entities.organization_id", None),
    ),
    "failure": _with(("status", "failure"), ("metadata.status", "failure"), ("spend", 0.0)),
    "billed_retry_attempt": _with(("metadata.billed_retry_attempt", True)),
    "internal_call": _with(("metadata.internal_call_origin", "guardrail")),
    "background_cost_poll": _with(("metadata.internal_call_origin", "background_response_cost_poll")),
    "route_call_type": _with(("metadata.route_call_type", "aresponses")),
    "unknown_call_type": _with(("call_type", "not_a_call_type")),
    "mcp_tool_call": _with(("mcp_namespaced_tool_name", "server/tool"), ("call_type", "call_mcp_tool")),
    "openai_cached_tokens": _with(
        ("metadata.usage_object", {"prompt_tokens_details": {"cached_tokens": 7, "cache_creation_tokens": 5}})
    ),
    "usage_object_as_json_text": _with(("metadata.usage_object", '{"cache_read_input_tokens": 3}')),
    "unpriced_cache_cost": _with(("metadata.cache_cost_breakdown", {"cache_read_cost": -1, "cache_creation_cost": True})),
    "guardrails": _with(("metadata.guardrail_information", GUARDRAILS)),
    "standard_logging_guardrails": _with(("metadata.standard_logging_guardrail_information", GUARDRAILS[:1])),
    "windows": _with(
        (
            "metadata.accounting_windows",
            [
                {
                    "entity_type": "key",
                    "entity_id": "hashed-key",
                    "window_duration": "1d",
                    "window_start": "2026-03-04T00:00:00+00:00",
                },
                {
                    "entity_type": "customer",
                    "entity_id": "corg-1",
                    "window_duration": "3d",
                    "window_start": "2026-03-03T00:00:00+00:00",
                    "reset_at": "2026-03-06T00:00:00+00:00",
                    "spend": 0.125,
                },
                {
                    "entity_type": "team",
                    "entity_id": "team-1",
                    "window_duration": "30d",
                    "window_start": "2026-03-01T00:00:00+00:00",
                },
            ],
        )
    ),
    "window_rolled_forward": _with(
        (
            "metadata.accounting_windows",
            [
                {
                    "entity_type": "key",
                    "entity_id": "hashed-key",
                    "window_duration": "1d",
                    "window_start": "2026-03-05T00:00:00+00:00",
                }
            ],
        ),
        ("startTime", "2026-03-05T00:00:01+00:00"),
    ),
    "tags_as_a_list": _with(("request_tags", ["green", 3, "task:nope"])),
    "no_tags": _with(("request_tags", None)),
    "key_too_long_to_index": _with(("metadata.accounting_entities.user", "u" * 2001), ("user", "u" * 2001)),
    "counter_past_the_cap": _with(("prompt_tokens", 2**50), ("completion_tokens", -(2**50))),
    "short_start_time": _with(("startTime", "2026")),
    "no_duration": _with(("request_duration_ms", None)),
    "blank_model_and_provider": _with(("model", ""), ("model_group", ""), ("custom_llm_provider", "")),
    "no_request_id": _with(("request_id", ""), ("metadata.guardrail_information", GUARDRAILS)),
}


def _row_id(contribution: Contribution) -> str | None:
    table = DAILY_SPEND_TABLES["customer_member"]
    if contribution.table != table.name:
        return None
    return hashed_row_id(table, conflict_key(table, dict(contribution.key)))


def _recorded(contribution: Contribution) -> dict:
    return {
        "row_id": _row_id(contribution),
        "table": contribution.table,
        "key": [list(pair) for pair in contribution.key],
        "increments": [list(pair) for pair in contribution.increments],
        "values": [list(pair) for pair in contribution.values],
    }


def main() -> None:
    recorded = [json.loads(line) for line in (GOLDENS / "ledger_rows.jsonl").read_text().splitlines()]
    payloads = {
        **SCENARIOS,
        **{row["case"].rsplit("::", 1)[-1]: json.loads(row["output"])["accounting_payload"] for row in recorded},
    }
    cases = [
        {"case": name, "payload": payload, "contributions": [_recorded(item) for item in project(payload)]}
        for name, payload in sorted(payloads.items())
    ]
    totals = project_deliveries(SimpleNamespace(row=case["payload"]) for case in cases)
    document = {
        "cases": cases,
        "totals": [_recorded(item) for item in totals],
        "spend_endpoints": [list(pair) for pair in _SPEND_ENDPOINT_BY_CALL_TYPE.items()],
        "model_insight_tasks": list(load_model_insight_tasks()),
    }
    (GOLDENS / "charges.json").write_text(json.dumps(document, separators=(",", ":")) + "\n")
    print(f"{len(cases)} cases, {len(totals)} totals")


if __name__ == "__main__":
    main()
