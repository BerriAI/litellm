"""Upstream MCP catalogs modeled on the five servers from the agent usability report.

Each catalog mirrors the naming and schema conventions of the real server it stands in for, because those
conventions (wrapper objects, repeated product names, long names) are part of what the score measures.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Final

JsonSchema = dict[str, object]


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    input_schema: JsonSchema
    read_only: bool = True
    destructive: bool = False
    output_schema: JsonSchema | None = None
    title: str | None = None


@dataclass(frozen=True)
class ServerSpec:
    name: str
    instructions: str
    tools: tuple[ToolSpec, ...] = field(default_factory=tuple)


def _obj(properties: dict[str, JsonSchema], required: tuple[str, ...] = ()) -> JsonSchema:
    return {"type": "object", "properties": properties, "required": list(required)}


def _str(description: str) -> JsonSchema:
    return {"type": "string", "description": description}


def _int(description: str) -> JsonSchema:
    return {"type": "integer", "description": description}


_PAGING: Final = {"limit": _int("Max results per page"), "page": _int("Page number, starting at 1")}

_STATSIG_ENTITIES: Final = (
    ("Gate", "Gates", "feature gate"),
    ("Dynamic_Config", "Dynamic_Configs", "dynamic config"),
    ("Experiment", "Experiments", "experiment"),
    ("Segment", "Segments", "segment"),
    ("Layer", "Layers", "layer"),
    ("Metric", "Metrics", "metric"),
    ("Tag", "Tags", "tag"),
    ("Holdout", "Holdouts", "holdout"),
    ("Event", "Events", "logged event type"),
    ("Autotune", "Autotunes", "autotune experiment"),
)

_GATE_OUTPUT: Final = _obj(
    {
        "id": _str("Gate name"),
        "isEnabled": {"type": "boolean"},
        "rules": {"type": "array", "items": _obj({"name": _str(""), "passPercentage": {"type": "number"}})},
    },
    ("id", "isEnabled", "rules"),
)


def _statsig_tools(singular: str, plural: str, noun: str) -> tuple[ToolSpec, ...]:
    path_id: Final = _obj({"id": _str(f"The {noun} ID (its name)")}, ("id",))
    body: Final = _obj({"name": _str(f"Name of the {noun}"), "description": _str("Free text")}, ("name",))
    return (
        ToolSpec(
            name=f"List_{plural}",
            description=f"List all {noun}s in the Statsig project.",
            input_schema=_obj({"queryParameters": _obj(dict(_PAGING))}),
        ),
        ToolSpec(
            name=f"Get_{singular}_Details_by_ID",
            description=f"Get details of a single {noun}, including its rules and current status.",
            input_schema=_obj({"pathParameters": path_id}, ("pathParameters",)),
            output_schema=_GATE_OUTPUT if singular == "Gate" else None,
        ),
        ToolSpec(
            name=f"Create_{singular}",
            description=f"Create a new {noun}.",
            input_schema=_obj({"body": body}, ("body",)),
            read_only=False,
        ),
        ToolSpec(
            name=f"Partially_Update_{singular}_by_ID",
            description=f"Update selected fields of a {noun}.",
            input_schema=_obj({"pathParameters": path_id, "body": body}, ("pathParameters", "body")),
            read_only=False,
        ),
        ToolSpec(
            name=f"Delete_{singular}_by_ID",
            description=f"Permanently delete a {noun}.",
            input_schema=_obj({"pathParameters": path_id}, ("pathParameters",)),
            read_only=False,
            destructive=True,
        ),
    )


STATSIG: Final = ServerSpec(
    name="statsig",
    instructions=(
        "Statsig Console API. Entity IDs are the entity name in snake_case. "
        "Path IDs go in pathParameters, filters and paging in queryParameters."
    ),
    tools=tuple(tool for entity in _STATSIG_ENTITIES for tool in _statsig_tools(*entity)),
)

_TIME_RANGE: Final = {"from": _str("Start time, e.g. now-1h"), "to": _str("End time, e.g. now")}


def _dd_search(noun: str, extra: dict[str, JsonSchema] | None = None) -> JsonSchema:
    return _obj({"query": _str(f"Datadog search query for {noun}"), **_TIME_RANGE, **(extra or {})}, ("query",))


DATADOG: Final = ServerSpec(
    name="datadog",
    instructions="Datadog MCP server. Use search_* tools to find resources, then get_* tools with the returned ID.",
    tools=(
        ToolSpec("search_datadog_logs", "Search Datadog logs.", _dd_search("logs", {"limit": _int("Max logs")})),
        ToolSpec("search_datadog_metrics", "Search metric names.", _dd_search("metric names")),
        ToolSpec(
            "get_datadog_metric",
            "Query timeseries points for a metric.",
            _obj({"metric_name": _str("Metric name"), **_TIME_RANGE}, ("metric_name",)),
        ),
        ToolSpec(
            "search_datadog_dashboards",
            "Search dashboards by title, description, or tag. Returns ID, title, and URL.",
            _dd_search("dashboards"),
        ),
        ToolSpec(
            "get_datadog_dashboard",
            "Get a dashboard's widgets by dashboard ID.",
            _obj({"dashboard_id": _str("Dashboard ID")}, ("dashboard_id",)),
        ),
        ToolSpec("search_datadog_monitors", "Search monitors and their current status.", _dd_search("monitors")),
        ToolSpec(
            "get_datadog_monitor", "Get a monitor by ID.", _obj({"monitor_id": _int("Monitor ID")}, ("monitor_id",))
        ),
        ToolSpec("search_datadog_incidents", "Search incidents.", _dd_search("incidents")),
        ToolSpec(
            "get_datadog_incident",
            "Get an incident by ID.",
            _obj({"incident_id": _str("Incident ID")}, ("incident_id",)),
        ),
        ToolSpec("search_datadog_spans", "Search APM spans.", _dd_search("spans")),
        ToolSpec("get_datadog_trace", "Get a full APM trace.", _obj({"trace_id": _str("Trace ID")}, ("trace_id",))),
        ToolSpec("search_datadog_services", "Search APM services.", _dd_search("services")),
        ToolSpec(
            "get_datadog_service_dependencies",
            "Get upstream and downstream dependencies of a service.",
            _obj({"service": _str("Service name")}, ("service",)),
        ),
        ToolSpec("search_datadog_hosts", "Search infrastructure hosts.", _dd_search("hosts")),
        ToolSpec("search_datadog_events", "Search the event stream.", _dd_search("events")),
        ToolSpec("search_datadog_rum_events", "Search RUM events.", _dd_search("RUM events")),
        ToolSpec("search_datadog_notebooks", "Search notebooks.", _dd_search("notebooks")),
        ToolSpec(
            "get_datadog_notebook",
            "Get a notebook by ID.",
            _obj({"notebook_id": _int("Notebook ID")}, ("notebook_id",)),
        ),
        ToolSpec("list_datadog_slos", "List service level objectives.", _dd_search("SLOs")),
        ToolSpec("get_datadog_slo", "Get an SLO and its error budget.", _obj({"slo_id": _str("SLO ID")}, ("slo_id",))),
    ),
)

_PG_SERVER: Final = {"server_id": _str("pganalyze server ID")}
_PG_DB: Final = {**_PG_SERVER, "database": _str("Database name")}
_PG_TABLE: Final = {**_PG_DB, "table": _str("Table name")}


def _pg(name: str, description: str, props: dict[str, JsonSchema]) -> ToolSpec:
    return ToolSpec(name, description, _obj(dict(props), tuple(props)))


PGANALYZE: Final = ServerSpec(
    name="pganalyze",
    instructions="pganalyze Postgres monitoring. Most tools need a server_id (see list_servers) and a database name.",
    tools=(
        _pg("list_servers", "List monitored Postgres servers.", {}),
        _pg("get_server_details", "Get configuration and health of a server.", _PG_SERVER),
        _pg("list_databases", "List databases on a server.", _PG_SERVER),
        _pg("list_tables", "List tables in a database.", _PG_DB),
        _pg("get_query_stats", "Get aggregate query statistics for a database.", _PG_DB),
        _pg("get_top_queries", "Get the most expensive queries in a database.", _PG_DB),
        _pg("get_query_details", "Get details for one query fingerprint.", {"query_id": _str("Query ID")}),
        _pg("get_query_samples", "Get sampled executions of a query.", {"query_id": _str("Query ID")}),
        _pg("get_query_explain_plans", "Get collected EXPLAIN plans for a query.", {"query_id": _str("Query ID")}),
        _pg("list_issues", "List open check-up issues for a server.", _PG_SERVER),
        _pg("get_issue", "Get one check-up issue.", {"issue_id": _str("Issue ID")}),
        _pg(
            "get_index_advisor_recommendations",
            "Get Index Advisor recommendations (missing indexes) for a table.",
            _PG_TABLE,
        ),
        _pg("get_table_stats", "Get size, row count, and scan statistics for a table.", _PG_TABLE),
        _pg("get_schema_table", "Get columns, indexes, and constraints of a table.", _PG_TABLE),
        _pg("get_vacuum_stats", "Get autovacuum activity for a database.", _PG_DB),
        _pg("get_connection_stats", "Get connection counts by state.", _PG_SERVER),
        _pg("get_replication_status", "Get replication lag and replica status.", _PG_SERVER),
        _pg("get_wait_events", "Get wait event breakdown.", _PG_DB),
        _pg("get_log_insights", "Get classified Postgres log events.", _PG_SERVER),
        _pg("list_alerts", "List active alerts.", _PG_SERVER),
        _pg("get_checkup_status", "Get status of all check-ups.", _PG_SERVER),
        _pg("get_bloat_estimates", "Get table and index bloat estimates.", _PG_DB),
        _pg("get_config_settings", "Get Postgres configuration settings.", _PG_SERVER),
        _pg("get_backend_counts", "Get backend process counts.", _PG_SERVER),
        _pg("get_buffer_cache_stats", "Get buffer cache hit ratios.", _PG_DB),
    ),
)

_PS_ORG: Final = {"org": _str("PlanetScale organization name")}
_PS_DB: Final = {**_PS_ORG, "database": _str("Database name")}
_PS_BRANCH: Final = {**_PS_DB, "branch": _str("Branch name")}

_PLANETSCALE_TOOLS: Final = (
    ("list_organizations", "List organizations you can access.", {}),
    ("list_databases", "List databases in an organization.", _PS_ORG),
    ("get_database", "Get a database.", _PS_DB),
    ("list_branches", "List branches of a database.", _PS_DB),
    ("get_branch", "Get a branch, including its parent branch and whether it is a production branch.", _PS_BRANCH),
    ("get_branch_schema", "Get the schema of a branch.", _PS_BRANCH),
    ("list_deploy_requests", "List deploy requests.", _PS_DB),
    ("get_deploy_request", "Get a deploy request.", {**_PS_DB, "number": _int("Deploy request number")}),
    ("list_backups", "List backups of a branch.", _PS_BRANCH),
    ("get_backup", "Get a backup.", {**_PS_BRANCH, "backup_id": _str("Backup ID")}),
    ("execute_read_query", "Run a read-only SQL query.", {**_PS_BRANCH, "query": _str("SQL")}),
    ("list_query_insights_for_branch", "List Insights query patterns for a branch.", _PS_BRANCH),
    ("list_queries_by_total_time_for_branch", "Insights queries sorted by total time.", _PS_BRANCH),
    ("list_queries_by_rows_read_for_branch", "Insights queries sorted by rows read.", _PS_BRANCH),
    ("list_queries_by_p99_latency_for_branch", "Insights queries sorted by p99 latency.", _PS_BRANCH),
    (
        "get_query_insight_details",
        "Get details for one Insights query pattern.",
        {**_PS_BRANCH, "fingerprint": _str("")},
    ),
    ("list_slow_query_samples_for_branch", "List slow query samples.", _PS_BRANCH),
    ("list_anomalies_for_database", "List detected anomalies.", _PS_DB),
    ("get_anomaly", "Get an anomaly.", {**_PS_DB, "anomaly_id": _str("Anomaly ID")}),
    ("list_schema_recommendations_for_database", "List schema recommendations.", _PS_DB),
    ("get_schema_recommendation", "Get a schema recommendation.", {**_PS_DB, "number": _int("Recommendation number")}),
    ("list_errors_for_branch", "List query errors on a branch.", _PS_BRANCH),
    ("get_branch_metrics", "Get CPU, memory, and QPS metrics for a branch.", _PS_BRANCH),
    ("list_regions", "List available regions.", {}),
    ("list_keyspaces", "List keyspaces of a branch.", _PS_BRANCH),
    ("get_keyspace", "Get a keyspace.", {**_PS_BRANCH, "keyspace": _str("Keyspace name")}),
    ("list_workflows", "List workflows.", _PS_DB),
    ("get_workflow", "Get a workflow.", {**_PS_DB, "number": _int("Workflow number")}),
    ("list_webhooks", "List webhooks.", _PS_DB),
    ("list_passwords", "List branch passwords (metadata only).", _PS_BRANCH),
)

PLANETSCALE_INSIGHTS: Final = ServerSpec(
    name="planetscale_insights",
    instructions="PlanetScale API and Insights. Every database tool needs org and database; branch tools need branch.",
    tools=tuple(
        ToolSpec(f"planetscale_{name}", description, _obj(dict(props), tuple(props)))
        for name, description, props in _PLANETSCALE_TOOLS
    ),
)

_RESOLVE_TOOLS: Final = (
    ("ask_resolve", "Ask Resolve a free-form production question.", {"question": _str("Question")}),
    ("list_investigations", "List recent investigations.", {}),
    ("get_investigation", "Get an investigation.", {"investigation_id": _str("Investigation ID")}),
    ("start_investigation", "Start an investigation.", {"description": _str("What to investigate")}),
    ("get_root_cause_analysis", "Get the root cause analysis for an incident.", {"incident_id": _str("e.g. INC-1")}),
    ("list_incidents", "List incidents.", {}),
    ("get_incident_summary", "Get an incident summary.", {"incident_id": _str("Incident ID")}),
    ("get_incident_timeline", "Get an incident timeline.", {"incident_id": _str("Incident ID")}),
    ("list_services", "List services in the topology.", {}),
    ("get_service_topology", "Get service topology.", {"service": _str("Service name")}),
    ("get_service_owners", "Get the owning team of a service.", {"service": _str("Service name")}),
    ("list_runbooks", "List runbooks.", {}),
    ("get_runbook", "Get a runbook.", {"runbook_id": _str("Runbook ID")}),
    ("search_knowledge", "Search the knowledge base.", {"query": _str("Query")}),
    ("list_changes", "List recent production changes.", {}),
    ("get_change", "Get a change.", {"change_id": _str("Change ID")}),
    ("list_deployments", "List deployments.", {}),
    ("get_deployment", "Get a deployment.", {"deployment_id": _str("Deployment ID")}),
    ("list_alerts", "List alerts.", {}),
    ("get_alert", "Get an alert.", {"alert_id": _str("Alert ID")}),
    ("list_integrations", "List integrations.", {}),
    ("get_integration_status", "Get integration health.", {"integration": _str("Integration name")}),
    ("list_on_call", "List who is on call.", {}),
    ("get_on_call_schedule", "Get an on-call schedule.", {"team": _str("Team name")}),
    ("list_postmortems", "List postmortems.", {}),
    ("get_postmortem", "Get a postmortem.", {"incident_id": _str("Incident ID")}),
    ("create_postmortem_draft", "Draft a postmortem.", {"incident_id": _str("Incident ID")}),
    ("add_investigation_note", "Add a note to an investigation.", {"investigation_id": _str(""), "note": _str("")}),
)

RESOLVE: Final = ServerSpec(
    name="resolve",
    instructions="Resolve AI SRE. Use get_root_cause_analysis for a finished incident and ask_resolve for open questions.",
    tools=tuple(
        ToolSpec(
            name,
            description,
            _obj(dict(props), tuple(props)),
            read_only=not name.startswith(("start_", "create_", "add_")),
        )
        for name, description, props in _RESOLVE_TOOLS
    ),
)

SERVERS: Final = (STATSIG, DATADOG, PGANALYZE, PLANETSCALE_INSIGHTS, RESOLVE)
SERVERS_BY_NAME: Final = {server.name: server for server in SERVERS}
