from collections.abc import AsyncGenerator, Mapping, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Final

from litellm.repositories import transactions


@dataclass(frozen=True, slots=True)
class DirectClient:
    db: object

    @property
    def writer_db(self) -> object:
        return self.db


@asynccontextmanager
async def transaction(client: object, **options: object) -> AsyncGenerator[DirectClient, None]:
    from prisma.errors import DataError, ForeignKeyViolationError, TransactionExpiredError, UniqueViolationError

    from litellm.proxy.db.exception_handler import PrismaDBExceptionHandler

    owner: Final = client if hasattr(client, "tx") else getattr(client, "db")
    try:
        async with owner.tx(**options) as db:
            yield DirectClient(db)
    except (TransactionExpiredError, DataError) as error:
        expired: Final = isinstance(error, TransactionExpiredError)
        state: Final = (
            "23505"
            if isinstance(error, UniqueViolationError)
            else "23503"
            if isinstance(error, ForeignKeyViolationError)
            else "55P03"
            if PrismaDBExceptionHandler.is_lock_timeout_error(error)
            else None
        )
        if not expired and state is None:
            raise
        failure: Final = transactions.QueryFailure(str(error))
        failure.transaction_expired = expired
        failure.sqlstate = state
        raise failure from error


_SOURCE: Final = Path(__file__).resolve().parents[2] / "litellm/rust/crates/repositories/src"
_IDS: Final = MappingProxyType(
    {
        "litellm_customerorganizationtable": "customer_org_id",
        "litellm_customerteamtable": "customer_team_id",
        "litellm_customermembertable": "customer_member_id",
        "litellm_appgrouptable": "app_group_id",
        "litellm_apptable": "app_id",
        "litellm_budgettable": "budget_id",
    }
)
_RELATIONS: Final = (
    "app_groups",
    "app_group_org_budgets",
    "customer_organization_defaults",
    "customer_organizations",
    "customer_member_overrides",
    "customer_teams",
    "customer_team_overrides",
    "customer_members",
    "organization",
    "projects",
    "keys",
    "end_users",
    "tags",
    "model_access_groups",
    "team_membership",
    "organization_membership",
    "apps",
    "app_default_tiers",
    "app_default_members",
    "app_org_tiers",
    "app_org_budgets",
    "app_member_budgets",
    "app_org_overrides",
    "app_org_members",
    "app_member_overrides",
)
_DOMAINS: Final = MappingProxyType(
    {
        "litellm_customerorganizationtable": "customer_organization",
        "litellm_customerteamtable": "customer_team",
        "litellm_customermembertable": "customer_member",
        "litellm_budgettable": "budget",
        "litellm_appcustomerorgtable": "app_customer_org",
        "litellm_appcustomermembertable": "app_customer_member",
    }
)
_STATEMENTS: Final = MappingProxyType(
    {
        "acquire_roi_sync": ("config", "writer", False),
        "append_models": ("team", "primary", True),
        "beat": ("proxy_worker_heartbeat", "primary", True),
        "branch_spend": ("spend_log", "client", False),
        "cancel_roi_sync": ("config", "writer", True),
        "chat_page": ("chat_ui_conversation", "writer", False),
        "chat_user": ("user", "writer", False),
        "clear_collection_rule": ("config", "client", False),
        "collection_settings": ("config", "client", False),
        "consume_roi_state": ("config", "writer", False),
        "customers_for_key_defaults": ("daily_end_user_spend", "writer", False),
        "delete_chats_for_principals": ("chat_ui_conversation", "writer", True),
        "deregister_worker": ("proxy_worker_heartbeat", "primary", True),
        "existing_groups": ("access_group", "primary", False),
        "expire_stale_responses": ("managed_object", "primary", True),
        "finish_roi_sync": ("config", "writer", False),
        "gateway_activity": ("daily_gateway_failed_requests", "routed", False),
        "gateway_user_page": ("user", "client", False),
        "has_delivery": ("spend_log_delivery", "writer", False),
        "heartbeat_roi_sync": ("config", "writer", False),
        "increment_anonymous_downloads": ("claude_code_plugin", "writer", True),
        "insert_instance_setting": ("config", "client", True),
        "instance_setting": ("config", "client", False),
        "key_default_tiers": ("key_lookup", "writer", False),
        "live_worker_count": ("proxy_worker_heartbeat", "primary", False),
        "merge_collection_settings": ("config", "client", False),
        "open_team_agent_ids": ("agent_revision", "writer", False),
        "plugin_download_counts": ("claude_code_plugin", "routed", False),
        "policy_fingerprint": ("mcp_server", "writer", False),
        "project_model_spend": ("project", "client", False),
        "prune_heartbeats": ("proxy_worker_heartbeat", "primary", True),
        "prune_reports": ("telemetry_report", "client", True),
        "remove_expired_roi_states": ("config", "writer", True),
        "remove_roi_report": ("config", "writer", True),
        "reports_after": ("telemetry_report", "client", False),
        "request_errors_by_date": ("daily_request_errors", "routed", False),
        "request_errors_by_entity": ("daily_request_errors", "routed", False),
        "request_errors_by_status": ("daily_request_errors", "routed", False),
        "reset_member_spend": ("team_membership", "primary", True),
        "roi_sync_status": ("config", "writer", False),
        "roll_window": ("budget_window_spend", "primary", True),
        "save_collection_rule": ("config", "client", False),
        "save_report": ("telemetry_report", "client", True),
        "save_telemetry_settings": ("config", "client", True),
        "scan_result": ("skill_submission", "client", False),
        "store_provider_bill": ("provider_daily_billed_spend", "primary", True),
        "stored_profiles": ("mcp_server", "writer", False),
        "teams_with_member": ("team", "routed", False),
        "telemetry_settings": ("config", "client", False),
    }
)
_PAIRS: Final = MappingProxyType(
    {
        "litellm_appcustomerorgtable": ("app_id", "customer_org_id"),
        "litellm_appcustomermembertable": ("app_id", "customer_member_id"),
        "litellm_appgroupcustomerorgtable": ("app_group_id", "customer_org_id"),
        "litellm_apptable": ("resource_type", "resource_id"),
    }
)


def _identity(table: str, values: Mapping[str, object]) -> Mapping[str, object]:
    fields: Final = _PAIRS[table]
    return {"_".join(fields): {key: values[key] for key in fields}}


def _filter(table: str, args: Sequence[object]) -> Mapping[str, object]:
    if table == "litellm_customerbudgetincreaserequest":
        return {
            key: value for key, value in zip(("status", "customer_member_id"), args, strict=True) if value is not None
        }
    parent, team, pattern = (
        (None, None, args[0])
        if table == "litellm_customerorganizationtable"
        else (args[0], None, "")
        if table == "litellm_customerteamtable"
        else args
    )
    return {
        **({"parent_org_id": parent} if parent is not None else {}),
        **({"parent_team_ids": {"has": team}} if team is not None else {}),
        **(
            {
                "OR": tuple(
                    {key: {"contains": str(pattern)[1:-1], "mode": "insensitive"}} for key in ("alias", _IDS[table])
                )
            }
            if pattern
            else {}
        ),
    }


async def _page(rows: object, table: str, args: Sequence[object]) -> object:
    filters: Final = _filter(table, args[:-2])
    page: Final = {"where": filters, "skip": args[-2], "take": args[-1]}
    if table == "litellm_customerbudgetincreaserequest":
        return await rows.find_many(**page, order=[{"submitted_at": "desc"}])
    joins: Final = (
        {"budget": True} if table == "litellm_customerorganizationtable" else {"budget": True, "budget_override": True}
    )
    return await rows.find_many(**page, order=[{"created_at": "asc"}, {_IDS[table]: "asc"}], include=joins)


async def _statement(db: object, domain: str, name: str, args: Sequence[object], execute: bool) -> object:
    statement: Final = (_SOURCE / domain / "queries" / f"{name}.sql").read_text().strip()
    if execute:
        return await db.execute_raw(statement, *args)
    sql: Final = (
        statement.split("FROM (\n", 1)[1].rsplit("\n) AS result", 1)[0].strip()
        if statement.startswith("SELECT to_jsonb(result)")
        else statement.split("WITH result AS (\n", 1)[1].rsplit("\n)\nSELECT to_jsonb(result)", 1)[0].strip()
        if statement.startswith("WITH result AS (\n")
        else statement
    )
    return await db.query_raw(sql, *args)


def _target(client: object, route: str, use_writer: bool) -> object:
    from litellm.proxy.db.routing_prisma_wrapper import writer_wrapper
    from litellm.repositories.rust_database import read_from_writer

    if route == "client":
        return client.db if isinstance(client, DirectClient) else client
    if route == "primary":
        return writer_wrapper(client.db)
    if route == "writer" or read_from_writer(use_writer):
        return client.writer_db if hasattr(client, "writer_db") else client.db
    return client.db


async def answer(client: object, table: str, name: str, *args: object, use_writer: bool = False) -> object:
    if name == "enroll_interactive_human":
        subject: Final = args[0]
        key: Final = {k: subject[k] for k in ("issuer", "tenant_id", "oid")}
        return await _target(client, "writer", True).litellm_verifiedsubject.upsert(
            where={"issuer_tenant_id_oid": key}, data={"create": subject, "update": {}}
        )
    if raw := _STATEMENTS.get(name):
        domain, route, execute = raw
        return await _statement(_target(client, route, use_writer), domain, name, args, execute)
    db: Final = _target(client, "routed", use_writer)
    if (
        name.startswith("lock_")
        and name != "lock_app_definition"
        or name
        in {
            "limit_capacity_lock_wait",
            "clear_membership_rollover",
            "capacity_counts",
            "member_counts",
            "unsupported_references",
            "sort_candidates",
            "unlink_team_default",
        }
    ):
        return await _statement(
            db, _DOMAINS[table], name, args, name in {"limit_capacity_lock_wait", "clear_membership_rollover"}
        )
    rows: Final = getattr(db, table)
    match name:
        case "insert_values" | "submit":
            return await rows.create(data=args[0])
        case "change_values" | "change_uncapped":
            return await rows.update(
                where={_IDS[table]: args[0], **({"rollover_max_budget": None} if name == "change_uncapped" else {})},
                data=args[1],
            )
        case "delete_ids":
            return await rows.delete_many(where={_IDS[table]: {"in": args[0]}})
        case "delete_by_customer_org_id" | "delete_by_customer_member_id" | "delete_by_customer_team_id":
            return await rows.delete(where={_IDS[table]: args[0]})
        case "insert_default_team":
            return await rows.upsert(
                where={"customer_team_id": args[0]["customer_team_id"]}, data={"create": args[0], "update": {}}
            )
        case "matching_count":
            return await rows.count(where=_filter(table, args))
        case "matching_page":
            return await _page(rows, table, args)
        case "claim_review":
            return await rows.update_many(
                where={"request_id": args[0], "status": "pending_review"},
                data=dict(zip(("status", "reviewed_by", "reviewed_at", "review_notes"), args[1:], strict=True)),
            )
        case "conflicting_alias":
            return await rows.find_many(
                where={"alias": args[0], **({"customer_org_id": {"not": args[1]}} if args[1] else {})}, take=1
            )
        case "members_to_delete":
            criteria: Final = (
                {"parent_org_id": args[0]} if args[0] is not None else {"parent_team_ids": {"has_some": args[1]}}
            )
            return await rows.find_many(where=criteria, take=args[2], include={"apps": True})
        case "affected_by_budget":
            alternatives: Final = ({"budget_id": args[0]}, {"budget_override_id": args[0]})
            return await rows.find_many(
                where={
                    "OR": alternatives
                    + (
                        ({"parent_org": {"is": {"budget_id": args[0]}}},)
                        if table == "litellm_customermembertable"
                        else ()
                    )
                }
            )
        case "delete_unused_budgets" | "delete_unattached_customer_budget" | "count_unused_budgets":
            attached: Final = name == "delete_unattached_customer_budget"
            condition: Final = {
                "budget_id": args[0] if attached else {"in": args[0]},
                **{k: {"none": {}} for k in _RELATIONS if not attached or k.startswith(("app", "customer_"))},
            }
            return (
                await rows.count(where=condition)
                if name == "count_unused_budgets"
                else await rows.delete_many(where=condition)
            )
        case "lock_app_definition":
            return await rows.upsert(
                where={"param_name": args[0]["param_name"]}, data={"create": args[0], "update": args[1]}
            )
        case "assign_missing_key_id":
            return await rows.update_many(where={"token": args[0], "key_id": None}, data={"key_id": args[1]})
        case "bound_count":
            return await rows.count(where={"resource_type": {"not": None}})
        case "bindings":
            return await rows.find_many(where={"resource_type": args[0], "resource_id": {"in": args[1]}})
        case "visible_page":
            return await rows.find_many(
                where={"resource_type": args[0], **({"app_id": {"in": args[1]}} if args[1] is not None else {})},
                skip=args[2],
                take=args[3],
                order={"app_id": "asc"},
            )
        case "binding" | "association" | "change_budget":
            identity: Final = _identity(table, dict(zip(_PAIRS[table], args[:2], strict=True)))
            return (
                await rows.update(where=identity, data=args[2])
                if name == "change_budget"
                else await rows.find_unique(where=identity)
            )
        case "insert_association" | "insert_binding" | "save_association":
            return await rows.upsert(
                where=_identity(table, args[0]), data={"create": args[0], "update": args[1] if len(args) > 1 else {}}
            )
        case _:
            raise AttributeError((name, table))
