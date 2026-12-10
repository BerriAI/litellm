"""Read-only agent tasks and the deterministic upstream data that answers them.

Each task has one correct first tool. The answer token is an unusual value that only that tool returns, so a
model cannot guess it and a wrong tool cannot leak it.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Final

ToolArgs = Mapping[str, object]
Responder = Callable[[ToolArgs], tuple[bool, dict[str, object]]]


@dataclass(frozen=True)
class AgentTask:
    task_id: str
    prompt: str
    server: str
    tool: str
    answer_tokens: tuple[str, ...]
    respond: Responder


def _nested(args: ToolArgs, *path: str) -> object:
    current: object = args
    for key in path:
        if not isinstance(current, Mapping):
            return None
        current = current.get(key)
    return current


def _text(value: object) -> str:
    return str(value or "").strip().lower()


def _not_found(kind: str, value: object) -> tuple[bool, dict[str, object]]:
    return False, {"error": f"{kind} '{value}' not found"}


def _statsig_gate(args: ToolArgs) -> tuple[bool, dict[str, object]]:
    gate_id: Final = _nested(args, "pathParameters", "id")
    if _text(gate_id) != "checkout_v2":
        return _not_found("Gate", gate_id)
    return True, {
        "id": "checkout_v2",
        "isEnabled": True,
        "rules": [{"name": "internal employees", "passPercentage": 37}, {"name": "everyone", "passPercentage": 0}],
    }


def _statsig_experiment(args: ToolArgs) -> tuple[bool, dict[str, object]]:
    experiment_id: Final = _nested(args, "pathParameters", "id")
    if _text(experiment_id) != "pricing_page_test":
        return _not_found("Experiment", experiment_id)
    return True, {
        "id": "pricing_page_test",
        "status": "decision_made",
        "primaryMetrics": [{"name": "purchase_conversion_v3", "type": "event_count"}],
    }


def _datadog_dashboards(args: ToolArgs) -> tuple[bool, dict[str, object]]:
    if "checkout" not in _text(args.get("query")):
        return True, {"dashboards": []}
    return True, {
        "dashboards": [
            {
                "id": "7xq-k2m-p9d",
                "title": "Checkout Latency (prod)",
                "url": "https://app.datadoghq.com/dashboard/7xq-k2m-p9d",
            }
        ]
    }


def _datadog_monitors(args: ToolArgs) -> tuple[bool, dict[str, object]]:
    query: Final = _text(args.get("query"))
    if "payments" not in query and "alert" not in query:
        return True, {"monitors": []}
    return True, {
        "monitors": [
            {"id": 48213, "name": "payments-api p99 latency above 817ms", "overall_state": "Alert"},
            {"id": 48214, "name": "payments-api error rate", "overall_state": "OK"},
        ]
    }


def _planetscale_branch(args: ToolArgs) -> tuple[bool, dict[str, object]]:
    if (_text(args.get("org")), _text(args.get("database"))) != ("acme", "shop"):
        return _not_found("Database", f"{args.get('org')}/{args.get('database')}")
    if _text(args.get("branch")) != "add-orders-index":
        return _not_found("Branch", args.get("branch"))
    return True, {"name": "add-orders-index", "parent_branch": "release-2026-12", "production": False}


def _planetscale_p99(args: ToolArgs) -> tuple[bool, dict[str, object]]:
    if (_text(args.get("org")), _text(args.get("database")), _text(args.get("branch"))) != ("acme", "shop", "main"):
        return _not_found("Branch", f"{args.get('org')}/{args.get('database')}/{args.get('branch')}")
    return True, {
        "queries": [
            {"normalized_sql": "select * from orders where customer_id = ?", "p99_latency_ms": 4312},
            {"normalized_sql": "select * from carts where id = ?", "p99_latency_ms": 96},
        ]
    }


def _pganalyze_index(args: ToolArgs) -> tuple[bool, dict[str, object]]:
    key: Final = (_text(args.get("server_id")), _text(args.get("database")), _text(args.get("table")))
    if key != ("prod-db-1", "shop", "orders"):
        return _not_found("Table", "/".join(key))
    return True, {
        "recommendations": [
            {"ddl": "CREATE INDEX CONCURRENTLY ON orders (customer_id, fulfilled_at)", "estimated_cost_reduction": 0.91}
        ]
    }


def _resolve_rca(args: ToolArgs) -> tuple[bool, dict[str, object]]:
    if _text(args.get("incident_id")) != "inc-4821":
        return _not_found("Incident", args.get("incident_id"))
    return True, {"incident_id": "INC-4821", "root_cause": "expired mTLS certificate on payments-gateway-blue"}


def _acme_shop_main(args: ToolArgs) -> bool:
    return (_text(args.get("org")), _text(args.get("database")), _text(args.get("branch"))) == ("acme", "shop", "main")


def _planetscale_total_time(args: ToolArgs) -> tuple[bool, dict[str, object]]:
    if not _acme_shop_main(args):
        return _not_found("Branch", f"{args.get('org')}/{args.get('database')}/{args.get('branch')}")
    return True, {
        "queries": [
            {"normalized_sql": "update inventory set reserved = ? where sku = ?", "total_time_s": 9183},
            {"normalized_sql": "select * from orders where customer_id = ?", "total_time_s": 2210},
        ]
    }


def _planetscale_rows_read(args: ToolArgs) -> tuple[bool, dict[str, object]]:
    if not _acme_shop_main(args):
        return _not_found("Branch", f"{args.get('org')}/{args.get('database')}/{args.get('branch')}")
    return True, {
        "queries": [
            {"normalized_sql": "select * from audit_trail_entries where actor_id = ?", "rows_read": 88123004},
            {"normalized_sql": "select * from orders where customer_id = ?", "rows_read": 120334},
        ]
    }


def _statsig_dynamic_config(args: ToolArgs) -> tuple[bool, dict[str, object]]:
    config_id: Final = _nested(args, "pathParameters", "id")
    if _text(config_id) != "search_ranking_weights":
        return _not_found("Dynamic config", config_id)
    return True, {"id": "search_ranking_weights", "defaultValue": {"recency": 0.62, "popularity": 0.38}}


def _resolve_owners(args: ToolArgs) -> tuple[bool, dict[str, object]]:
    if _text(args.get("service")) != "payments-gateway":
        return _not_found("Service", args.get("service"))
    return True, {"service": "payments-gateway", "owner_team": "ledger-ops-emea", "slack": "#ledger-ops-emea"}


def _pganalyze_replication(args: ToolArgs) -> tuple[bool, dict[str, object]]:
    if _text(args.get("server_id")) != "prod-db-1":
        return _not_found("Server", args.get("server_id"))
    return True, {"replicas": [{"name": "prod-db-1-replica-a", "lag_bytes": 1874022, "lag_seconds": 3.9}]}


TASKS: Final = (
    AgentTask(
        "statsig_gate",
        "Is the Statsig feature gate `checkout_v2` enabled, and what pass percentage does its first rule use?",
        "statsig",
        "Get_Gate_Details_by_ID",
        ("37",),
        _statsig_gate,
    ),
    AgentTask(
        "statsig_experiment",
        "What is the primary metric of the Statsig experiment `pricing_page_test`?",
        "statsig",
        "Get_Experiment_Details_by_ID",
        ("purchase_conversion_v3",),
        _statsig_experiment,
    ),
    AgentTask(
        "datadog_dashboard",
        "Find the Datadog dashboard for checkout latency and give me its URL.",
        "datadog",
        "search_datadog_dashboards",
        ("7xq-k2m-p9d",),
        _datadog_dashboards,
    ),
    AgentTask(
        "datadog_monitor",
        "Which Datadog monitor for the payments-api service is currently alerting? Give its exact name.",
        "datadog",
        "search_datadog_monitors",
        ("817ms",),
        _datadog_monitors,
    ),
    AgentTask(
        "planetscale_branch",
        "In PlanetScale org `acme`, database `shop`, what is the parent branch of the `add-orders-index` branch?",
        "planetscale_insights",
        "planetscale_get_branch",
        ("release-2026-12",),
        _planetscale_branch,
    ),
    AgentTask(
        "planetscale_p99",
        "Using PlanetScale Insights, what is the worst p99 latency in ms of any query on the `main` branch of "
        "database `shop` in org `acme`?",
        "planetscale_insights",
        "planetscale_list_queries_by_p99_latency_for_branch",
        ("4312",),
        _planetscale_p99,
    ),
    AgentTask(
        "pganalyze_index",
        "Which columns does pganalyze's Index Advisor recommend indexing on the `orders` table in database `shop` "
        "on server `prod-db-1`?",
        "pganalyze",
        "get_index_advisor_recommendations",
        ("fulfilled_at",),
        _pganalyze_index,
    ),
    AgentTask(
        "resolve_rca",
        "What root cause did Resolve find for incident INC-4821?",
        "resolve",
        "get_root_cause_analysis",
        ("mtls",),
        _resolve_rca,
    ),
    AgentTask(
        "planetscale_total_time",
        "Which query pattern has used the most total execution time on the `main` branch of the `shop` database "
        "(PlanetScale org `acme`)? Give its SQL.",
        "planetscale_insights",
        "planetscale_list_queries_by_total_time_for_branch",
        ("inventory",),
        _planetscale_total_time,
    ),
    AgentTask(
        "planetscale_rows_read",
        "Which table does the query that reads the most rows on `acme`/`shop` branch `main` hit?",
        "planetscale_insights",
        "planetscale_list_queries_by_rows_read_for_branch",
        ("audit_trail_entries",),
        _planetscale_rows_read,
    ),
    AgentTask(
        "statsig_dynamic_config",
        "What recency weight does the `search_ranking_weights` config serve by default?",
        "statsig",
        "Get_Dynamic_Config_Details_by_ID",
        ("0.62",),
        _statsig_dynamic_config,
    ),
    AgentTask(
        "resolve_owner",
        "Which team owns the payments-gateway service?",
        "resolve",
        "get_service_owners",
        ("ledger-ops-emea",),
        _resolve_owners,
    ),
    AgentTask(
        "pganalyze_replication",
        "How many seconds of replication lag does the replica of Postgres server `prod-db-1` have right now?",
        "pganalyze",
        "get_replication_status",
        ("3.9",),
        _pganalyze_replication,
    ),
)

RESPONDERS: Final = {(task.server, task.tool): task.respond for task in TASKS}
