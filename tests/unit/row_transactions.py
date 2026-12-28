import json
from collections.abc import AsyncGenerator, Iterator, Mapping, Sequence
from contextlib import asynccontextmanager, contextmanager
from dataclasses import dataclass
from datetime import timedelta
from inspect import getattr_static, isawaitable
from pathlib import Path
from types import MappingProxyType
from typing import Final
from unittest.mock import Mock

from litellm.repositories import transactions


@dataclass(frozen=True, slots=True)
class DirectClient:
    db: object

    @property
    def writer_db(self) -> object:
        return self.db


@contextmanager
def translate_failure() -> Iterator[None]:
    from prisma.errors import DataError, ForeignKeyViolationError, TransactionExpiredError, UniqueViolationError

    from litellm.proxy.db.exception_handler import PrismaDBExceptionHandler

    try:
        yield
    except (TransactionExpiredError, DataError) as error:
        expired: Final = isinstance(error, TransactionExpiredError)
        state: Final = (
            "23505"
            if isinstance(error, UniqueViolationError)
            else "23503"
            if isinstance(error, ForeignKeyViolationError)
            else "55P03"
            if PrismaDBExceptionHandler.is_lock_timeout_error(error)
            else "57014"
            if PrismaDBExceptionHandler.is_statement_timeout_error(error)
            else None
        )
        if not expired and state is None:
            raise
        error_type: Final = (
            transactions.UniqueViolation
            if isinstance(error, UniqueViolationError)
            else transactions.ForeignKeyViolation
            if isinstance(error, ForeignKeyViolationError)
            else transactions.QueryFailure
        )
        failure: Final = error_type(str(error))
        failure.transaction_expired = expired
        failure.statement_timed_out = state == "57014"
        failure.requeue_safe = expired or state in {"55P03", "57014"}
        failure.sqlstate = state
        failure.unavailable = expired
        from litellm.proxy.management_helpers.user_invitation import _INVITER_FOREIGN_KEYS

        failure.constraint = next((key for key in _INVITER_FOREIGN_KEYS if key in str(error)), None)
        raise failure from error


def _owns_transaction(source: object) -> bool:
    return "tx" in dir(source) if isinstance(source, Mock) else getattr_static(source, "tx", None) is not None


@asynccontextmanager
async def transaction(client: object, **options: object) -> AsyncGenerator[DirectClient, None]:
    if isinstance(client, DirectClient):
        yield client
        return
    if options.get("mode") == "snapshot" and getattr_static(getattr(client, "writer_db", None), "snapshot", None):
        yield DirectClient(client.writer_db.snapshot())
        return
    if options.get("mode") == "read" and "statement_timeout_ms" in options:
        with translate_failure():
            async with client.read_db.tx(
                max_wait=timedelta(milliseconds=options["max_wait_ms"]),
                timeout=timedelta(milliseconds=options["timeout_ms"]),
            ) as reader:
                await reader.execute_raw(f"SET LOCAL statement_timeout = {options['statement_timeout_ms']}")
                yield DirectClient(reader)
        return
    if options.get("timeout_ms") == 30000 and getattr_static(getattr(client, "db", None), "batch_", None) is not None:
        batch: Final = client.db.batch_()
        if not isinstance(batch, Mock) and getattr_static(batch, "__aenter__", None) is not None:
            async with batch as queued:
                yield DirectClient(queued)
            return
        yield DirectClient(batch)
        await batch.commit()
        return
    candidate: Final = (
        getattr(client, "writer_db", None) if not isinstance(client, Mock) or "writer_db" in dir(client) else None
    )
    owner: Final = client if _owns_transaction(client) else candidate if _owns_transaction(candidate) else client.db
    with translate_failure():
        converted: Final = {
            **{key: value for key, value in options.items() if not key.endswith("_ms") and key != "mode"},
            **{
                key[:-3]: timedelta(milliseconds=value)
                for key, value in options.items()
                if key in {"max_wait_ms", "timeout_ms"} and isinstance(value, int)
            },
        }
        async with owner.tx(**converted) as db:
            if options.get("mode") == "read_committed":
                await db.execute_raw("SET TRANSACTION ISOLATION LEVEL READ COMMITTED")
            for key in ("statement_timeout", "lock_timeout"):
                if limit := options.get(f"{key}_ms"):
                    await db.execute_raw(
                        f"SET LOCAL {key} = {limit}"
                        if options.get("timeout_ms") == 60000
                        else f"SET LOCAL {key} = '{limit}ms'"
                    )
            yield DirectClient(db)


_SOURCE: Final = Path(__file__).resolve().parents[2] / "litellm/rust/crates/repositories/src"
TEAM_ADVISORY_LOCK_SQL: Final = (_SOURCE / "team_membership/queries/lock_team.sql").read_text().strip()
USER_IDS_ADVISORY_LOCK_SQL: Final = (_SOURCE / "user/queries/lock_new_user_ids.sql").read_text().strip()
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
_WITH_RELATIONS: Final = MappingProxyType(
    {
        "create_end_user": ("litellm_budget_table", "object_permission"),
        "change_end_user": ("litellm_budget_table", "object_permission"),
        "create_team": ("litellm_model_table",),
        "insert_project": ("litellm_budget_table",),
        "change_project": ("litellm_budget_table", "object_permission"),
        "insert_organization": ("litellm_budget_table",),
        "change_organization": ("members", "teams", "litellm_budget_table"),
        "upsert_budget": ("litellm_budget_table",),
    }
)
_CHANGES: Final = MappingProxyType(
    {
        "create_end_user": ("create", (), None),
        "change_end_user": ("update", ("user_id",), None),
        "create_team": ("create", (), None),
        "insert_guardrail": ("create", (), None),
        "save_version": ("update", ("guardrail_id",), None),
        "insert_attachment": ("create", (), None),
        "insert_policy": ("create", (), None),
        "edit_policy": ("update", ("policy_id",), None),
        "insert_prompt": ("create", (), None),
        "edit_prompt": ("update", ("id",), None),
        "note_breach_check": ("update", ("user_id",), None),
        "replace_password": ("update", ("user_id",), None),
        "track_background_response": ("create", (), None),
        "create_skill": ("create", (), "file_content"),
        "record_attempt": ("create", (), None),
        "insert_permission": ("create", (), None),
        "assign_budget": ("update", ("project_id",), None),
        "insert_project": ("create", (), None),
        "change_permission": ("update", ("object_permission_id",), None),
        "change_project": ("update", ("project_id",), None),
        "insert_membership": ("create", (), None),
        "insert_organization": ("create", (), None),
        "change_organization": ("update", ("organization_id",), None),
        "change_parameters": ("update", ("model_id",), None),
        "insert_tag": ("create", (), None),
        "change_tag": ("update", ("tag_name",), None),
        "create_alert": ("create", (), None),
        "insert_inviter": ("create", (), None),
        "insert_invitation": ("create", (), None),
        "snapshot_plugin": ("create", (), "content"),
        "publish_plugin": ("create", (), None),
        "update_publication": ("update", ("id",), None),
        "record_download": ("create", (), None),
        "edit_submission": ("update", ("id",), "archive_content"),
        "submit_plugin": ("create", (), "archive_content"),
        "withdraw_submission": ("update", ("id",), "archive_content"),
        "store_scan": ("update", ("id",), None),
        "review_submission": ("update", ("id",), None),
    }
)

_STATEMENTS: Final = MappingProxyType(
    {
        "lock_org_team_allocation": ("team", "client", False),
        "current_org_allocations": ("team", "client", False),
        "lock_team_access_groups": ("team", "client", False),
        "other_team_allocations": ("team", "client", False),
        "lock_team_window_settings": ("team", "client", False),
        "lock_user_rollover": ("user", "client", False),
        "lock_user_window_settings": ("user", "client", False),
        "lock_key_window_settings": ("key_lookup", "client", False),
        "lock_budget_window_settings": ("budget", "client", False),
        "other_project_allocations": ("project", "client", False),
        "affected_team_groups": ("access_group", "client", False),
        "lock_changed_groups": ("access_group", "client", False),
        "attach_team": ("access_group", "client", False),
        "detach_group_team": ("access_group", "client", False),
        "daily_active_users": ("daily_tag_spend", "routed", False),
        "distinct_user_agent_tags": ("daily_tag_spend", "routed", False),
        "monthly_active_users": ("daily_tag_spend", "routed", False),
        "usage_for_selected_tags": ("daily_tag_spend", "routed", False),
        "usage_with_top_agent": ("daily_user_spend", "routed", False),
        "usage_by_tag": ("daily_tag_spend", "routed", False),
        "weekly_active_users": ("daily_tag_spend", "routed", False),
        "add_counts": ("daily_guardrail_metrics", "routed", True),
        "add_funnel_events": ("shadow_eval_funnel", "routed", True),
        "latest_checks": ("health_check", "routed", False),
        "release_expired_claims": ("shadow_eval_job", "routed", True),
        "funnel_totals": ("shadow_eval_job", "routed", False),
        "attempt_counts": ("shadow_eval_attempt", "routed", False),
        "recorded_router_savings": ("daily_user_spend", "routed", False),
        "attempts_by_tier": ("shadow_eval_attempt", "routed", False),
        "attempts_by_model": ("shadow_eval_attempt", "routed", False),
        "attempts_by_leg": ("shadow_eval_attempt", "routed", False),
        "attempts_by_router": ("shadow_eval_attempt", "routed", False),
        "benchmarks": ("auto_router_session", "routed", False),
        "attempt_totals": ("shadow_eval_attempt", "routed", False),
        "rubric_grade_counts": ("shadow_eval_attempt", "routed", False),
        "jobs_by_target": ("shadow_eval_job", "routed", False),
        "latest_jobs": ("shadow_eval_job", "routed", False),
        "stop_job": ("shadow_eval_job", "routed", True),
        "keys_due_for_alert": ("key_lookup", "routed", False),
        "check_group_membership": ("team", "client", False),
        "conflicting_group_name": ("access_group", "client", False),
        "lock_changed_teams": ("access_group", "client", False),
        "pin_group_assignment": ("access_group", "client", False),
        "assigned_teams": ("team", "client", False),
        "lock_assigned_teams": ("team", "client", False),
        "register_new_key": ("access_group", "client", False),
        "assign_key": ("access_group", "primary", False),
        "unassign_key": ("access_group", "primary", False),
        "repoint_key": ("access_group", "primary", False),
        "repoint_file_owner": ("managed_file", "primary", True),
        "repoint_object_owner": ("managed_object", "primary", True),
        "repoint_store_owner": ("managed_vector_store", "primary", True),
        "write_profile_grants": ("object_permission", "client", True),
        "estimated_rows": ("spend_log", "routed", False),
        "lock_tokens_for_delete": ("key_lookup", "client", False),
        "lock_teams_for_delete": ("team", "client", False),
        "lock_team_keys_for_delete": ("key_lookup", "client", False),
        "users_and_key_aliases": ("user", "routed", False),
        "lock_auth_profiles": ("mcp_server", "client", False),
        "save_auth_profiles": ("mcp_server", "client", True),
        "lock_server": ("mcp_server", "client", True),
        "lock_server_identifier": ("mcp_server", "client", True),
        "granted_identifiers": ("mcp_server", "writer", False),
        "saved_server_names": ("mcp_server", "writer", False),
        "servers_with_accounts": ("mcp_server", "client", False),
        "tool_call_page": ("spend_log", "client", False),
        "lock_toolset": ("mcp_toolset", "client", True),
        "shadowing_placeholders": ("user", "client", False),
        "lock_free_sso_seats": ("user", "client", False),
        "referenced_turns": ("spend_log", "routed", False),
        "owned_session_turns": ("spend_log", "routed", False),
        "owned_turns_on_path": ("spend_log", "routed", False),
        "earlier_owned_turns": ("spend_log", "routed", False),
        "user_alert_totals": ("daily_user_spend", "routed", False),
        "member_addresses": ("user", "routed", False),
        "cloudzero_usage": ("daily_user_spend", "routed", False),
        "focus_usage": ("daily_user_spend", "routed", False),
        "collection_entities": ("key_lookup", "client", False),
        "collection_rules": ("key_lookup", "client", False),
        "owner_collection_keys": ("key_lookup", "client", False),
        "model_key_state": ("key_lookup", "client", False),
        "lock_model_key": ("key_lookup", "client", False),
        "lock_config_param": ("config", "client", False),
        "owners_by_request": ("spend_log", "client", False),
        "payload_by_request": ("spend_log", "client", False),
        "owners_by_call": ("spend_log", "client", False),
        "payload_by_call": ("spend_log", "client", False),
        "tag_breakdown": ("spend_log", "routed", False),
        "session_logs": ("spend_log", "routed", False),
        "daily_summary": ("spend_log", "routed", False),
        "session_totals": ("spend_log", "client", False),
        "cache_activity_groups": ("spend_log", "client", False),
        "cache_activity_errors": ("spend_log", "client", False),
        "cache_key_alias_options": ("spend_log", "client", False),
        "cache_model_options": ("spend_log", "client", False),
        "prompt_caching_requests": ("spend_log", "client", False),
        "team_spend_by_user": ("spend_log", "client", False),
        "alias_history": ("spend_log", "client", False),
        "current_digest_details": ("key_lookup", "routed", False),
        "deleted_digest_details": ("deleted_verification_token", "routed", False),
        "owners_by_key": ("daily_user_spend", "client", False),
        "captured_daily_totals": ("daily_user_spend", "routed", False),
        "stored_billing_totals": ("provider_daily_billed_spend", "routed", False),
        "team_keys_in_window": ("daily_team_spend", "client", False),
        "user_keys_in_window": ("daily_user_spend", "client", False),
        "global_reset_keys": ("key_lookup", "routed", False),
        "global_reset_teams": ("team", "routed", False),
        "global_activity": ("spend_log", "routed", False),
        "latency_per_token": ("spend_log", "routed", False),
        "model_exception_counts": ("error_logs", "routed", False),
        "slow_model_responses": ("spend_log", "routed", False),
        "request_first_token_time": ("spend_log", "routed", False),
        "daily_first_token_time": ("spend_log", "routed", False),
        "activity_exceptions": ("error_logs", "routed", False),
        "deployment_exceptions": ("error_logs", "routed", False),
        "user_activity": ("spend_log", "routed", False),
        "activity_by_model": ("spend_log", "routed", False),
        "user_model_activity": ("spend_log", "routed", False),
        "user_provider_spend": ("spend_log", "routed", False),
        "global_provider_spend": ("spend_log", "routed", False),
        "report_for_key": ("spend_log", "client", False),
        "report_for_user": ("spend_log", "client", False),
        "report_by_customer": ("spend_log", "client", False),
        "report_by_key": ("spend_log", "client", False),
        "key_model_breakdown": ("spend_log", "client", False),
        "organization_model_breakdown": ("spend_log", "client", False),
        "spend_by_team_alias": ("spend_log", "routed", False),
        "tag_totals_in_window": ("spend_log", "routed", False),
        "team_model_breakdown": ("spend_log", "client", False),
        "user_model_breakdown": ("spend_log", "client", False),
        "all_request_tags": ("spend_log", "routed", False),
        "monthly_total": ("spend_log", "routed", False),
        "end_user_totals": ("spend_log", "routed", False),
        "monthly_user_key_spend": ("spend_log", "routed", False),
        "monthly_user_spend": ("spend_log", "routed", False),
        "top_user_keys": ("spend_log", "routed", False),
        "monthly_keys": ("spend_log", "routed", False),
        "top_monthly_keys": ("spend_log", "routed", False),
        "monthly_logs": ("spend_log", "routed", False),
        "monthly_key_logs": ("spend_log", "routed", False),
        "top_monthly_models": ("spend_log", "routed", False),
        "top_user_models": ("spend_log", "routed", False),
        "daily_team_totals": ("spend_log", "routed", False),
        "refresh_monthly_spend": ("spend_log", "routed", True),
        "monthly_spend_view_kind": ("spend_log", "routed", False),
        "lock_teams_for_global_reset": ("team", "client", False),
        "lock_keys_for_global_reset": ("key_lookup", "client", False),
        "all_end_users": ("spend_log", "routed", False),
        "daily_tag_spend": ("spend_log", "routed", False),
        "selected_tag_spend": ("spend_log", "routed", False),
        "team_report": ("spend_log", "client", False),
        "customer_team_report": ("spend_log", "client", False),
        "disable_bitmap_scans": ("spend_log", "client", True),
        "lock_artifact": ("artifact", "client", False),
        "lock_threads": ("artifact_comment", "client", False),
        "lock_artifact_owner": ("user", "client", False),
        "invitable_users": ("user", "client", False),
        "match_invitee": ("user", "client", False),
        "suggest_invitees": ("user", "client", False),
        "lock_budget": ("project", "client", False),
        "external_budget_reference": ("config", "client", False),
        "lock_organization_keys": ("key_lookup", "client", False),
        "lock_organization_teams": ("team", "client", False),
        "lock_organization_members": ("organization_membership", "client", False),
        "lock_model": ("proxy_model", "client", False),
        "lock_capability": ("proxy_model", "client", False),
        "strategy_router_identities": ("proxy_model", "client", False),
        "routers_claiming_capability": ("proxy_model", "client", False),
        "lock_tag_models": ("proxy_model", "client", False),
        "try_lock_access_group": ("proxy_model", "client", False),
        "try_lock_access_group_models": ("proxy_model", "client", False),
        "reclaim_deliveries": ("spend_log_delivery", "client", False),
        "defer_deliveries": ("spend_log_delivery", "client", True),
        "record_failure": ("spend_log_delivery", "client", False),
        "claim_retries": ("spend_log_delivery", "client", False),
        "claim_fresh": ("spend_log_delivery", "client", False),
        "park_undecodable": ("spend_log_delivery", "client", True),
        "backlog": ("spend_log_delivery", "client", False),
        "cleanup_applied": ("spend_log_delivery", "client", True),
        "storage": ("spend_log_delivery", "client", False),
        "mark_applied": ("spend_log_delivery", "client", True),
        "acquire_drain_lock": ("cron_job", "client", False),
        "release_drain_lock": ("cron_job", "client", True),
        "charged_organizations": ("organization_budget_email", "client", False),
        "clear_pending_recipient": ("organization_budget_email", "client", True),
        "record_crossings": ("organization_budget_email", "client", True),
        "renew_recipient": ("organization_budget_email", "client", True),
        "prune_crossings": ("organization_budget_email", "client", True),
        "reserve_crossings": ("organization_budget_email", "client", False),
        "creation_times": ("tag", "client", False),
        "roster_under_advisory_lock": ("team", "client", False),
        "detach_team": ("user", "client", True),
        "lock_deleted_team_members": ("user", "client", False),
        "strip_deleted_teams": ("user", "client", True),
        "apply_member_charges": ("team_membership", "client", True),
        "existing_windows": ("budget_window_spend", "reader", False),
        "write_and_return_window": ("budget_window_spend", "client", False),
        "key_window_seed": ("spend_log", "reader", False),
        "key_window_seed_before_batch": ("spend_log", "reader", False),
        "team_window_seed": ("spend_log", "reader", False),
        "team_window_seed_before_batch": ("spend_log", "reader", False),
        "user_window_seed": ("spend_log", "reader", False),
        "user_window_seed_before_batch": ("spend_log", "reader", False),
        "observation_page": ("auto_router_baseline_observation", "client", False),
        "create_comparison": ("auto_router_baseline_observation", "client", True),
        "lock_comparison": ("auto_router_baseline_observation", "client", False),
        "append_observation": ("auto_router_baseline_observation", "client", True),
        "flag_conflict": ("auto_router_baseline_observation", "client", True),
        "read_conflict": ("auto_router_baseline_observation", "client", False),
        "advance_revision": ("auto_router_baseline_observation", "client", True),
        "unpublished": ("auto_router_baseline_observation", "client", False),
        "changed_since": ("auto_router_baseline_observation", "client", False),
        "publish_revision": ("auto_router_baseline_observation", "client", True),
        "retire_scopes": ("auto_router_baseline_observation", "client", True),
        "remove_observations": ("auto_router_baseline_observation", "client", True),
        "claim_dirty": ("auto_router_baseline_observation", "client", False),
        "publish_logs": ("auto_router_baseline_observation", "client", True),
        "publish_sessions": ("auto_router_baseline_observation", "client", True),
        "publish_user_sessions": ("auto_router_baseline_observation", "client", True),
        "publish_days": ("auto_router_baseline_observation", "client", True),
        "publish_observations": ("auto_router_baseline_observation", "client", True),
        "upsert_daily_customer_member": ("daily_customer_member_spend", "client", True),
        "upsert_daily_user": ("daily_user_spend", "client", True),
        "upsert_daily_team": ("daily_team_spend", "client", True),
        "upsert_daily_team_wide": ("daily_team_spend", "client", True),
        "upsert_daily_org": ("daily_organization_spend", "client", True),
        "upsert_daily_end_user": ("daily_end_user_spend", "client", True),
        "upsert_daily_agent": ("daily_agent_spend", "client", True),
        "upsert_daily_tag": ("daily_tag_spend", "client", True),
        "alert_history": ("alert", "writer", False),
        "latest_alert_id": ("alert", "writer", False),
        "alert_recipients": ("alert", "writer", False),
        "set_open_status": ("alert", "writer", True),
        "alert_summaries": ("alert", "writer", False),
        "record_detections": ("alert", "writer", True),
        "count_new_alerts": ("performance_alert_state", "writer", True),
        "start_monitoring": ("performance_alert_state", "writer", True),
        "initialize_alert_usage": ("performance_alert_state", "writer", True),
        "advance_sweep": ("performance_alert_state", "writer", True),
        "index_ready": ("performance_alert_state", "writer", False),
        "set_monitoring": ("performance_alert_state", "writer", True),
        "claim_sweep": ("performance_alert_state", "writer", False),
        "monitor": ("performance_alert_state", "writer", False),
        "monitor_lock": ("performance_alert_state", "writer", False),
        "gateway_page": ("performance_alert_state", "writer", False),
        "key_page": ("performance_alert_state", "writer", False),
        "key_next": ("performance_alert_state", "writer", False),
        "model_page": ("performance_alert_state", "writer", False),
        "model_next": ("performance_alert_state", "writer", False),
        "team_page": ("performance_alert_state", "writer", False),
        "team_next": ("performance_alert_state", "writer", False),
        "user_page": ("performance_alert_state", "writer", False),
        "user_next": ("performance_alert_state", "writer", False),
        "agent_key": ("memory", "client", False),
        "remove_fact": ("memory", "client", False),
        "visible_fact": ("memory", "client", False),
        "insert_fact": ("memory", "client", False),
        "update_fact": ("memory", "client", False),
        "search_facts": ("memory", "client", False),
        "list_spaces": ("memory", "client", False),
        "chat_for_update": ("chat_ui_conversation", "writer", False),
        "chat_for_share": ("chat_ui_conversation", "writer", False),
        "delete_owned_chat": ("chat_ui_conversation", "writer", True),
        "save_chat": ("chat_ui_conversation", "writer", True),
        "append_messages": ("chat_ui_message", "writer", True),
        "load_messages": ("chat_ui_message", "writer", False),
        "backing_deployments": ("proxy_model", "primary", False),
        "drop_model_name": ("access_group", "primary", False),
        "replace_model_name": ("access_group", "primary", False),
        "add_model_name": ("access_group", "primary", False),
        "teams_listing_model": ("team", "writer", False),
        "lock_team_allowlist": ("team", "writer", False),
        "lock_org_allowlists": ("organization", "writer", False),
        "lock_team_allowlists": ("team", "writer", False),
        "lock_user_allowlists": ("user", "writer", False),
        "lock_key_allowlists": ("key_lookup", "writer", False),
        "lock_project_allowlists": ("project", "writer", False),
        "extend_model_allowlists": ("proxy_model", "writer", False),
        "replace_model_allowlists": ("proxy_model", "writer", False),
        "drop_agent": ("access_group", "client", False),
        "append_agent_version": ("agent_revision", "writer", True),
        "read_agent_version": ("agent", "writer", False),
        "lock_agent_version": ("agent", "writer", False),
        "lock_agent_id": ("agent", "writer", False),
        "version_config": ("agent_revision", "writer", False),
        "set_agent_version": ("agent", "writer", True),
        "deploy_proposal": ("agent_revision", "writer", True),
        "stored_agent_versions": ("agent", "writer", False),
        "close_proposal": ("agent_revision", "writer", False),
        "current_version": ("agent", "writer", False),
        "get_own_change": ("agent_revision", "writer", False),
        "get_admin_change": ("agent_revision", "writer", False),
        "lock_own_change": ("agent_revision", "writer", False),
        "lock_admin_change": ("agent_revision", "writer", False),
        "change_at_version": ("agent_revision", "writer", False),
        "propose_change": ("agent_revision", "writer", False),
        "change_versions": ("agent_revision", "writer", False),
        "recent_changes": ("agent_revision", "writer", False),
        "own_change_versions": ("agent_revision", "writer", False),
        "own_recent_changes": ("agent_revision", "writer", False),
        "lock_for_agent_grant": ("team", "writer", False),
        "lock_permission_for_agent_grant": ("object_permission", "writer", False),
        "create_agent_grant": ("object_permission", "writer", True),
        "link_agent_grant": ("team", "writer", True),
        "append_agent_grant": ("object_permission", "writer", True),
        "finish_run": ("scheduled_job_run", "writer", True),
        "prune_run_history": ("scheduled_job_run", "writer", True),
        "acquire_job_group": ("scheduled_job_run", "writer", False),
        "reap_run_leases": ("scheduled_job_run", "writer", False),
        "job_state": ("scheduled_job_run", "writer", False),
        "pending_runs": ("scheduled_job_run", "writer", False),
        "cancel_run": ("scheduled_job_run", "writer", True),
        "claim_run": ("scheduled_job_run", "writer", False),
        "schedule_run": ("scheduled_job_run", "writer", True),
        "role_by_id": ("role", "writer", False),
        "create_role": ("role", "writer", False),
        "delete_role_if_unassigned": ("role", "writer", False),
        "held_roles": ("role", "writer", False),
        "roles_by_name": ("role", "writer", False),
        "update_role": ("role", "writer", False),
        "user_role": ("role", "writer", False),
        "lock_role_change": ("role", "writer", False),
        "role_assignments": ("role_assignment", "writer", False),
        "unassign_role": ("role_assignment", "writer", False),
        "give_role": ("role_assignment", "writer", False),
        "assignments_installed": ("role_assignment", "writer", False),
        "user_has_assignments": ("role_assignment", "writer", False),
        "lock_publication": ("claude_code_plugin", "writer", False),
        "published_version": ("claude_code_plugin_version", "writer", False),
        "published_versions": ("claude_code_plugin_version", "writer", False),
        "lock_submission_quota": ("skill_submission", "writer", False),
        "pending_usage": ("skill_submission", "writer", False),
        "lock_submission_scan": ("skill_submission", "writer", False),
        "visible_submission": ("skill_submission", "writer", False),
        "visible_submissions": ("skill_submission", "writer", False),
        "lock_submission": ("skill_submission", "writer", False),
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
        "scan_result": ("skill_submission", "writer", False),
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


async def _background(rows: object, name: str, args: Sequence[object]) -> object:
    from prisma import Json

    match name:
        case "claim_response":
            return await rows.create_many([{"response_id": args[0]}], skip_duplicates=True)
        case "release_response" | "forget_creator":
            return await rows.delete_many(where={"response_id": args[0]})
        case "prune_creators":
            return await rows.delete_many(where={"created_at": {"lt": args[0]}})
        case "register_creator":
            return await rows.create(
                data={
                    "response_id": args[0],
                    "upstream_url": args[1],
                    "create_context": Json(json.loads(args[2])),
                    "poll_lease_expires_at": args[3],
                }
            )
        case "response_creator":
            return await rows.find_unique(where={"response_id": args[0]})
        case "unleased_creators" | "take_lease" | "renew_lease":
            expiry: Final = "poll_lease_expires_at"
            open_lease: Final = {"OR": ({expiry: None}, {expiry: {"lt": args[1]}})}
            if name == "unleased_creators":
                return await rows.find_many(where={"created_at": {"gt": args[0]}, **open_lease})
            return await rows.update_many(
                data={expiry: args[-1]}, where={"response_id": args[0], **(open_lease if name == "take_lease" else {})}
            )
        case "interaction_billed":
            return await rows.find_unique(where={"request_id": args[0]}) is not None
        case "register_interaction":
            return await rows.create(
                data={
                    "interaction_id": args[0],
                    "custom_llm_provider": args[1],
                    "create_context": Json(json.loads(args[2])),
                    "created_at": args[3],
                }
            )
        case "interaction_settlement":
            return await rows.find_unique(where={"interaction_id": args[0]})
        case "unsettled_interactions":
            return await rows.find_many(where={"settled_at": None})
        case "settle_interaction":
            return await rows.update_many(
                data={"settled_at": args[1], "outcome": args[2], "create_context": Json({})},
                where={"interaction_id": args[0]},
            )
        case "renew_interaction" | "claim_interaction":
            predicate: Final = (
                {"claimed_by": args[1], "settled_at": None}
                if name == "renew_interaction"
                else {"claimed_at": None}
                if args[3] is None
                else {"settled_at": None, "claimed_at": {"lt": args[3]}}
            )
            return await rows.update_many(
                data={"claimed_at": args[2], "claimed_by": args[1]}, where={"interaction_id": args[0], **predicate}
            )
        case _:
            raise AssertionError(name)


def rollup_lock_timeout_sql() -> str:
    from litellm.constants import SPEND_ROLLUP_LOCK_TIMEOUT_MS

    return f"SET LOCAL lock_timeout = {SPEND_ROLLUP_LOCK_TIMEOUT_MS}"


_RETENTION_TABLES: Final = MappingProxyType(
    {
        "LiteLLM_SpendLogs": "logs",
        "LiteLLM_SpendLogToolIndex": "tool_index",
        "LiteLLM_SpendLogGuardrailIndex": "guardrail_index",
        "LiteLLM_AutoRouterSession": "router_session",
        "LiteLLM_AutoRouterUserSession": "router_user_session",
        "LiteLLM_AutoRouterDailySpend": "router_day",
        "LiteLLM_HealthCheckTable": "health",
        "LiteLLM_DailyTagSpend": "tag_day",
    }
)


async def _retention(db: object, name: str, *args: object) -> object:
    if name in ("delete_expired", "count_expired"):
        table, cutoff, limit = args
        statement: Final = name.replace("expired", _RETENTION_TABLES[table])
        result: Final = await _statement(db, "retention", statement, (cutoff, limit), name == "delete_expired")
        if name == "delete_expired":
            return result if isinstance(result, int) else None
        return result[0]["remaining"] if result else None
    if name in ("analyze", "ensure_partition", "drop_partition", "save_size_state"):
        return await _statement(db, "retention", name, args, True)
    records: Final = await _statement(db, "retention", name, args, False)
    if name == "measure_storage":
        return tuple(
            records[0][key] for key in ("allocated_bytes", "live_rows", "dead_rows", "inserted_total", "deleted_total")
        )
    if name == "is_partitioned":
        return bool(records and records[0]["partitioned"])
    if name == "list_partitions":
        return [(r["name"], r["bound"]) for r in records]
    if name == "load_size_state":
        return records[0]["state_json"] if records else None
    if name == "size_step_cutoff":
        return records[0]["startTime"] if records else None
    raise AssertionError(name)


async def _daily_activity(client: object, name: str, *args: object) -> object:
    from litellm.repositories.daily_activity_sql import ActivityFilters

    filters, *criteria = args
    assert isinstance(filters, ActivityFilters)
    source: Final = client.db
    if name in ("daily_page", "daily_count"):
        actions: Final = getattr(source, filters.table.value)
        scope: Final = filters.scope
        where: Final = {
            "date": {"gte": scope.start_date, "lte": scope.end_date},
            **({scope.entity_id_field: {"in": list(scope.entity_ids)}} if scope.entity_ids is not None else {}),
            **({"api_key": {"in": list(scope.api_keys)}} if scope.api_keys is not None else {}),
            **({"team_id": {"in": list(scope.team_ids)}} if scope.team_ids is not None else {}),
            **({"app_id": scope.app_id} if scope.app_id is not None else {}),
            **({"app_group_id": scope.app_group_id} if scope.app_group_id is not None else {}),
            **({"model": scope.model} if scope.model else {}),
            **(
                {
                    "OR": [
                        {scope.entity_id_field: None},
                        {scope.entity_id_field: {"not": {"in": list(scope.exclude_entity_ids)}}},
                    ]
                }
                if scope.exclude_entity_ids
                else {}
            ),
        }
        if name == "daily_count":
            return await actions.count(where=where)
        return await actions.find_many(
            where=where, take=criteria[0], skip=criteria[1], order=({"date": "desc"}, {"id": "asc"})
        )
    return await source.query_raw(name, filters, *criteria) or ()


async def answer(
    client: object, table: str, name: str, *args: object, use_writer: bool = False, custom_update: bool = False
) -> object:
    from tests.unit import row_managed, row_resets

    if custom_update and name != "upsert_user":
        raise TypeError(f"{name} does not accept custom user updates")
    if table == "retention":
        return await _retention(client.db, name, *args)
    if table == "daily_activity":
        return await _daily_activity(client, name, *args)
    if name in {
        "values_for_rotation",
        "replace_unchanged",
        "readable_history_fields",
        "history_page",
        "replace_history_config",
        "available_columns",
    }:
        source: Final = client.writer_db if hasattr(client, "writer_db") else client
        if name in {"values_for_rotation", "replace_unchanged"}:
            from litellm.proxy.db.master_key_migration import _SECRET_COLUMNS

            destination, field = args[:2]
            definition: Final = next(
                item for item in _SECRET_COLUMNS if (item.table, item.column) == (destination, field)
            )
            key: Final = definition.primary_key
            if name == "values_for_rotation":
                marker: Final = (
                    f""" AND "{field}"::text LIKE '%{args[2]}%'"""
                    if definition.only_rows_with_marked_ciphertexts
                    else ""
                )
                order: Final = f' ORDER BY "{key}" COLLATE "C"' if definition.in_lock_order else ""
                return await source.query_raw(
                    f'SELECT "{key}", "{field}" FROM "{destination}" WHERE "{field}" IS NOT NULL{marker}{order}'
                )
            cast_to: Final = "::jsonb" if definition.is_json else ""
            return await source.execute_raw(
                f'UPDATE "{destination}" SET "{field}" = $1{cast_to} WHERE "{key}" = $2 AND "{field}" = $3{cast_to}',
                *args[2:],
            )
        return await _statement(
            source,
            "stored_secret" if name == "available_columns" else "agent_revision",
            name,
            args,
            name == "replace_history_config",
        )
    if name == "callback_metadata":
        return [vars(item) for item in await getattr(client.db, table).find_many()]
    if table == "litellm_storedsecret":
        delegates: Final = {
            "model_table_values": "litellm_proxymodeltable",
            "credentials_values": "litellm_credentialstable",
            "mcp_server_values": "litellm_mcpservertable",
            "mcp_user_credentials_values": "litellm_mcpusercredentials",
            "mcp_user_env_vars_values": "litellm_mcpuserenvvars",
            "search_tools_values": "litellm_searchtoolstable",
        }
        return [vars(item) for item in await getattr(client.db, delegates[name]).find_many()]
    if (table, name) in (("litellm_teammembership", "lock_team"), ("litellm_usertable", "lock_new_user_ids")):
        sql: Final = TEAM_ADVISORY_LOCK_SQL if name == "lock_team" else USER_IDS_ADVISORY_LOCK_SQL
        return await _target(client, "client", use_writer).query_raw(sql, *args)
    if name in ("remove_keys_for_users", "remove_keys_for_team_users"):
        from prisma.models import LiteLLM_VerificationToken

        from litellm.repositories.jwt_key_mapping_repository import JWTKeyMappingRepository
        from litellm.repositories.rows.key_lookup import RemovedKey

        deletion: Final = (
            (_SOURCE / "key_lookup" / "queries" / f"{name}.sql")
            .read_text()
            .split("AS (", 1)[1]
            .split("RETURNING *", 1)[0]
            .strip()
        )
        removed: Final = await client.db.query_raw(deletion + " RETURNING *", *args, model=LiteLLM_VerificationToken)
        claims: Final = JWTKeyMappingRepository(client)

        async def with_claims(key: object) -> RemovedKey:
            links: Final = await claims.mapped_claims([key.token])
            return RemovedKey(
                key, tuple((link.jwt_claim_name, link.jwt_claim_value, link.jwt_issuer) for link in links)
            )

        return tuple([await with_claims(key) for key in removed])
    if name in ("lock_roster_users", "set_scim_roles", "lock_all_users"):
        return await _statement(_target(client, "client", use_writer), "user", name, args, name == "set_scim_roles")
    if name in ("sorted_user_ids", "sorted_team_ids", "admin_teams_and_keys"):
        return await _statement(client.db, "user" if name == "sorted_user_ids" else "team", name, args, False)
    if name in ("count_listed_budgets", "listed_budgets", "count_roster", "roster_page", "recent_identities"):
        domain_name: Final = (
            "budget" if name.endswith("budgets") else "spend_log" if name == "recent_identities" else "team"
        )
        listed: Final = await _statement(client.db, domain_name, name, args, False)
        if name.startswith("count_"):
            return int(listed[0]["count"]) if listed else 0
        return listed
    if name == "team_deployments":
        return await client.db.litellm_proxymodeltable.find_many(where={"model_name": {"startswith": args[0]}})
    if name == "delete_team_deployments":
        return await client.db.litellm_proxymodeltable.delete_many(where={"model_id": {"in": list(args[0])}})
    if name in ("count_visible_aliases", "visible_aliases"):
        aliases: Final = await _statement(client.db, "key_lookup", name, args, False)
        if name == "count_visible_aliases":
            return int(aliases[0]["count"]) if aliases else 0
        return [row["key_alias"] for row in aliases if row.get("key_alias")]
    if name == "legacy_access_counts":
        return await _statement(client.db, "key_lookup", name, args, False)
    if name == "model_alias_warnings":
        alias_table: Final = getattr(client.db, table)
        found: Final = await alias_table.find_many(where={"models": {"hasSome": list(args[0])}}, take=args[1])
        return [vars(row) for row in found]
    if name == "records_by_sso_user_id_in":
        return await _target(client, "routed", use_writer).litellm_usertable.find_many(
            where={"sso_user_id": {"in": list(args[0])}}
        )
    if table == "litellm_auditlog" and name in ("search_page", "count_search"):
        audit: Final = _target(client, "routed", use_writer).litellm_auditlog
        filters: Final = {k: v for k, v in args[0].items() if v is not None}
        if name == "count_search":
            return await audit.count(where=filters)
        return await audit.find_many(
            where=filters, order={args[2]: "desc" if args[3] else "asc"}, take=args[4], skip=args[5]
        )
    if table == "litellm_dailymodelusage" and name in (
        "task_usage",
        "deployment_usage",
        "selected_daily_usage",
        "daily_totals",
    ):
        dims: Final = ["model_group", "model", "custom_llm_provider"]
        groups: Final = {
            "task_usage": ["task_type", *dims],
            "deployment_usage": dims,
            "selected_daily_usage": ["date", *dims],
            "daily_totals": ["date"],
        }
        window: Final = {"date": {"gte": args[0], "lte": args[1]}, **({"OR": args[2]} if len(args) > 2 else {})}
        sums: Final = dict.fromkeys(
            ("spend", "completion_tokens", "prompt_tokens", "request_count", "successful_requests", "failed_requests"),
            True,
        )
        return await _target(client, "routed", use_writer).litellm_dailymodelusage.group_by(
            by=groups[name], sum=sums, where=window, **({"order": {"date": "asc"}} if "date" in groups[name] else {})
        )
    if name in {"add_request_errors", "record_discoveries"}:
        domain: Final = {
            "add_request_errors": "daily_request_errors",
            "record_discoveries": "tool",
        }[name]
        return await _statement(client.db, domain, name, (json.dumps(args[0]),), True)
    if name == "latest_for_models":
        return await _statement(_target(client, "routed", use_writer), "health_check", name, (list(args[0]),), False)
    if name in {"index_tools", "index_guardrails"}:
        return await getattr(client.db, table).create_many(data=args[0], skip_duplicates=True)
    if name == "add_daily_totals":
        for total in args[0]:
            key: Final = {field: total[field] for field in ("date", "tool_name")}
            changes: Final = {field: {"increment": value} for field, value in total.items() if field not in key}
            client.db.litellm_dailytoolspend.upsert(
                where={"date_tool_name": key}, data={"create": total, "update": changes}
            )
        return len(args[0])
    if name == "add_timed_counts":
        fields: Final = (
            "requests_evaluated",
            "passed_count",
            "blocked_count",
            "flagged_count",
            "total_latency_ms",
            "latency_count",
        )
        increments: Final = dict(zip(fields, args[2:], strict=True))
        keys: Final = {"guardrail_id": args[0], "date": args[1]}
        return await getattr(client.db, table).upsert(
            where={"guardrail_id_date": keys},
            data={"create": {**keys, **increments}, "update": {k: {"increment": v} for k, v in increments.items()}},
        )
    if name == "increment" and table == "litellm_dailygatewayrequests":
        return await _statement(
            client.db, "gateway_request", "increment_gateway_requests", (json.dumps(args[0]),), True
        )
    if name == "window_spend" and table == "litellm_spendlogs":
        owner, owner_id, since = args
        column: Final = {"Key": "api_key", "Team": "team_id", "User": "user"}[owner.value]
        groups: Final = await client.db.litellm_spendlogs.group_by(
            by=[column], where={column: owner_id, "startTime": {"gte": since}}, sum={"spend": True}
        )
        if not groups:
            return 0.0
        sums: Final = groups[0]["_sum"] if isinstance(groups[0], dict) else groups[0]._sum
        return float((sums["spend"] if isinstance(sums, dict) else sums.spend) or 0.0)
    if name == "tools_by_input_policy":
        return await client.db.litellm_tooltable.find_many(
            where={"input_policy": args[0]} if args[0] else {}, order={"created_at": "desc"}
        )
    if name == "set_policies":
        return await client.db.litellm_tooltable.upsert(
            where={"tool_name": args[0]["tool_name"]}, data={"create": args[0], "update": args[1]}
        )
    if name in {"roi_by_user_day", "top_tools", "daily_for_tools"}:
        window: Final = {"date": {"gte": args[0], "lte": args[1]}}
        rows: Final = getattr(client.db, table)
        if name == "roi_by_user_day":
            return await rows.group_by(
                by=["user_id", "date"], sum={"spend": True, "api_requests": True}, where=window, order={"date": "asc"}
            )
        if name == "top_tools":
            return await rows.group_by(
                by=["tool_name"],
                sum={"spend": True, "total_tokens": True, "request_count": True},
                where=window,
                order={"_sum": {"spend": "desc"}},
                take=args[2],
            )
        return await rows.find_many(
            where={**window, "tool_name": {"in": list(args[2])}}, order=[{"date": "asc"}, {"spend": "desc"}]
        )
    if name in ("delete_deployment_day", "insert_deployment_charges", "upsert_deployment_charges"):
        daily: Final = _target(client, "client", True).litellm_dailyteamspend
        day, api_key, model, *batch = args
        if not batch:
            daily.delete_many(where={"date": day, "api_key": api_key, "model": model})
            return 0
        for charge in json.loads(batch[0]):
            dimensions: Final = {
                "team_id": charge["team_id"],
                "date": day,
                "api_key": api_key,
                "model": model,
                "custom_llm_provider": "",
                "mcp_namespaced_tool_name": "",
                "endpoint": "",
            }
            values: Final = {"ptu_flat_cost": charge["flat_cost"], "model_group": charge["model_name"]}
            create: Final = {**dimensions, **values}
            if name == "insert_deployment_charges":
                daily.create(data=create)
            else:
                daily.upsert(where={"_".join(dimensions): dimensions}, data={"create": create, "update": values})
        return 0
    if name == "prune_unpriced_deployments":
        day, api_key, cutoff, model_ids = args
        return await client.db.litellm_dailyteamspend.delete_many(
            where={"date": day, "api_key": api_key, "updated_at": {"lt": cutoff}, "model": {"in": model_ids}}
        )
    if name == "legacy_logs":
        start, end, api_key, request_id, user_id, organizations, take = args
        where: Final = {
            **({"startTime": {"gte": start.isoformat(), "lte": end.isoformat()}} if start is not None else {}),
            **({"api_key": api_key} if api_key is not None else {}),
            **({"OR": ({"request_id": request_id}, {"litellm_call_id": request_id})} if request_id is not None else {}),
            **({"user": user_id} if user_id is not None else {}),
            **({"organization_id": {"in": list(organizations)}} if organizations is not None else {}),
        }
        return await client.db.litellm_spendlogs.find_many(where=where, order={"startTime": "desc"}, take=take)
    if name == "count_session_logs":
        session_id, unrestricted, owner, teams = args
        grants: Final = (({"user": owner},) if owner is not None else ()) + (
            ({"team_id": {"in": list(teams)}},) if teams else ()
        )
        scope: Final = {} if unrestricted else grants[0] if len(grants) == 1 else {"OR": list(grants)}
        return await client.db.litellm_spendlogs.count(where={"session_id": session_id, **scope})
    if name == "count_by_id" and table == "litellm_organizationtable":
        organization: Final = await client.db.litellm_organizationtable.find_unique(where={"organization_id": args[0]})
        return int(organization is not None)
    if name == "delete_stale_params":
        return await client.db.litellm_config.delete_many(
            where={"param_name": {"startswith": args[0]}, "last_run_at": {"lt": args[1]}}
        )
    if name in {"initialize_revision", "change_revision"}:
        statement: Final = (_SOURCE / "config" / "queries" / f"{name}.sql").read_text().strip()
        return len(await client.writer_db.query_raw(statement + " RETURNING param_name", *args))
    if name == "insert_with_budget" and table == "litellm_verificationtoken":
        return await client.db.litellm_verificationtoken.create(data=args[0], include={"litellm_budget_table": True})
    if name in ("create_vector_index", "insert_vector_store", "insert_deployment", "insert_account", "archive_team"):
        return await getattr(client.db, table).create(data=args[0])
    if name in ("change_vector_store", "change_deployment", "change_fee"):
        key_field: Final = {
            "change_vector_store": "vector_store_id",
            "change_deployment": "model_id",
            "change_fee": "subscription_account_id",
        }[name]
        return await getattr(client.db, table).update(where={key_field: args[0]}, data=args[1])
    if name == "remove_account":
        return await client.db.litellm_subscriptionaccounttable.delete(where={"subscription_account_id": args[0]})
    if name == "append_member":
        return await client.db.litellm_teamtable.update(where={"team_id": args[0]}, data={"members": {"push": args[1]}})
    if name == "advance_batch_if_unchanged":
        batch_id, expected_status, before, contents, status, editor = args
        return await client.db.litellm_managedobjecttable.update_many(
            where={
                "unified_object_id": batch_id,
                "status": expected_status,
                **({"updated_at": {"lt": before}} if before else {}),
            },
            data={"file_object": contents, "status": status, "updated_by": editor},
        )
    if name == "replace_contents_if_unchanged":
        file_id, expected, replacement = args
        return await client.db.litellm_managedfiletable.update_many(
            where={
                "unified_file_id": file_id,
                **({"file_object": {"equals": expected}} if expected is not None else {}),
            },
            data={"file_object": replacement},
        )
    if name == "claim_onboarding_link":
        return await client.db.litellm_invitationlink.update_many(
            where={"id": args[0], "is_accepted": False, "expires_at": args[1]},
            data={"is_accepted": True, "updated_at": args[2], "updated_by": args[3]},
        )
    if name == "release_onboarding_claim":
        return await client.db.litellm_invitationlink.update_many(
            where={"id": args[0], "is_accepted": True},
            data={"is_accepted": False, "accepted_at": None, "updated_at": args[1], "updated_by": args[2]},
        )
    if name == "set_onboarding_password":
        return await client.db.litellm_usertable.update(
            where={"user_id": args[0]},
            data={"password": args[1], "password_reset_required": False, "last_breach_check_at": None},
        )
    if name == "complete_onboarding":
        return await client.db.litellm_invitationlink.update(
            where={"id": args[0]},
            data={"accepted_at": args[1], "updated_at": args[1], "updated_by": args[2]},
        )
    if name == "set_invitation_acceptance":
        return await client.db.litellm_invitationlink.update(
            where={"id": args[0]},
            data={
                "id": args[0],
                "is_accepted": args[1],
                "accepted_at": args[2],
                "updated_at": args[2],
                "updated_by": args[3],
            },
        )
    if name == "visible_resources":
        admin, owner_id, team_id, after, more, take = args
        owners: Final = tuple({k: v} for k, v in (("created_by", owner_id), ("team_id", team_id)) if v is not None)
        visible: Final = {} if admin else owners[0] if len(owners) == 1 else {"OR": list(owners)}
        query_filters: Final = {
            **visible,
            **({"id": {"gt": after}} if after else {}),
            **(json.loads(more) if more else {}),
        }
        return await client.db.litellm_managedvectorstoretable.find_many(
            where=query_filters, take=take, order={"created_at": "desc"}
        )
    if name == "store_resource":
        return await client.db.litellm_managedvectorstoretable.create(data=args[0])
    if name == "delete_by_unified_resource_id":
        return await client.db.litellm_managedvectorstoretable.delete(where={"unified_resource_id": args[0]})
    if name == "billable_users":
        from prisma import Json

        people: Final = _target(client, "routed", use_writer).litellm_usertable
        return max(
            0,
            await people.count()
            - await people.count(where={"metadata": {"path": ["scim_active"], "equals": Json(False)}}),
        )
    if name == "records_by_emails":
        return await _target(client, "routed", use_writer).litellm_usertable.find_many(
            where={"user_email": {"in": args[0], "mode": "insensitive"}}
        )
    if name == "create_team_record":
        return await client.db.litellm_teamtable.create(data=dict(args[0]))
    if name == "remove_member":
        team: Final = await client.db.litellm_teamtable.find_unique(where={"team_id": args[0]})
        if team is None:
            return None
        members: Final = [member for member in team.members if member != args[1]]
        return await client.db.litellm_teamtable.update(where={"team_id": args[0]}, data={"members": members})
    if name == "delete_organization":
        return await client.db.litellm_organizationtable.delete(where={"organization_id": args[0]})
    if name == "create_organization":
        return await client.db.litellm_organizationtable.create(data=dict(args[0]))
    if name == "delete_by_user_id":
        return await client.db.litellm_usertable.delete(where={"user_id": args[0]})
    if name in ("update_organization", "update_user", "update_team", "update_project"):
        field: Final = name.removeprefix("update_") + "_id"
        return await getattr(client.db, table).update(where={field: args[0]}, data=args[1])
    if name == "create_user_record":
        return await client.db.litellm_usertable.create(data=dict(args[0]))
    if name == "insert_user_if_new":
        return await client.db.litellm_usertable.upsert(
            where={"user_id": args[0]["user_id"]}, data={"create": dict(args[0]), "update": {}}
        )
    if name == "record_session_counters":
        return await client.db.litellm_adaptiveroutersession.upsert(
            where={
                "session_id_router_name_model_name": {
                    k: args[0][k] for k in ("session_id", "router_name", "model_name")
                }
            },
            data={"create": args[0], "update": args[1]},
        )
    if name == "add_signals":
        location: Final = dict(zip(("router_name", "request_type", "model_name"), args[:3], strict=True))
        amounts: Final = dict(zip(("alpha", "beta", "total_samples"), args[3:], strict=True))
        await client.db.litellm_adaptiverouterstate.upsert(
            where={"router_name_request_type_model_name": location},
            data={"create": {**location, **amounts}, "update": {k: {"increment": v} for k, v in amounts.items()}},
        )
        return 1
    from tests.unit import row_client, row_groups

    if name in row_groups.METHODS:
        return await row_groups.answer(getattr(_target(client, "routed", use_writer), table), name, args)

    if name in row_client.METHODS and (name != "upsert_budget" or table == "litellm_budgettable"):
        return await row_client.answer(getattr(_target(client, "routed", use_writer), table), name, args)
    if name == "drop_mcp_server":
        grants: Final = await _statement(
            _target(client, "client", True), "access_group", name, (json.dumps(args[0]),), False
        )
        return tuple(row["access_group_id"] for row in grants)
    if name in {"account_profile_columns", "stored_server_ids"}:
        accounts: Final = await _statement(_target(client, "writer", True), "mcp_server", name, args, False)
        if name == "stored_server_ids":
            return tuple(row["server_id"] for row in accounts)
        return tuple((row["server_id"], row["stored"]) for row in accounts)
    if table.startswith("litellm_mcp") and name not in _STATEMENTS:
        from tests.unit.row_mcp import answer_mcp

        return await answer_mcp(getattr(_target(client, "routed", use_writer), table), name, args)
    if name in row_resets.METHODS:
        return await row_resets.answer(client, table, name, args, use_writer)
    if table.startswith("litellm_background") or name == "interaction_billed":
        from prisma.errors import TableNotFoundError

        target: Final = client.db if isinstance(client, DirectClient) else getattr(client.db, table)
        try:
            return await _background(target, name, args)
        except TableNotFoundError as exc:
            absent: Final = transactions.QueryFailure(str(exc))
            absent.sqlstate = "42P01"
            raise absent from exc
    if name == "enroll_interactive_human":
        subject: Final = args[0]
        key: Final = {k: subject[k] for k in ("issuer", "tenant_id", "oid")}
        return await _target(client, "writer", True).litellm_verifiedsubject.upsert(
            where={"issuer_tenant_id_oid": key}, data={"create": subject, "update": {}}
        )
    if name == "limit_scan_resources":
        return ()
    if name in {"remove_fact", "visible_fact", "agent_key", "insert_fact", "update_fact"}:
        stmt: Final = (_SOURCE / "memory" / "queries" / f"{name}.sql").read_text().strip()
        return await _target(client, "client", use_writer).query_first(stmt, *args)
    if name == "replace_agent_grants":
        return await client.writer_db.litellm_objectpermissiontable.update_many(
            where={"object_permission_id": args[0], "agents": {"equals": args[1]}}, data={"agents": args[2]}
        )
    if name == "alert_page":
        status, cursor, categories, take = args
        category: Final = ({"in": list(categories)} if len(categories) > 1 else categories[0]) if categories else None
        return await _target(client, "writer", True).litellm_alert.find_many(
            where={
                "status": status,
                **({"id": {"lt": cursor}} if cursor is not None else {}),
                **({"type": category} if category is not None else {}),
            },
            order={"id": "desc"},
            take=take,
        )
    if name in {
        "increment_spend",
        "increment_usage",
        "charge_user",
        "write_window",
        "limit_rollup_lock_wait",
        "insert_spend_log_rows",
        "insert_spend_log_deliveries",
        "delete_spend_log_deliveries",
        "spend_log_jobs_charged_by_legacy",
        "take_over_zero_cost_log",
    }:
        return await _accounting(client, table, name, args)
    if name in {"record_turn", "record_user_turn"}:
        return await _target(client, "client", use_writer).execute_raw(name, *args)
    if table in {"litellm_artifacttable", "litellm_artifactcommenttable"} and name not in _STATEMENTS:
        from tests.unit.proxy.artifacts.fakes import answer_artifact

        return await answer_artifact(getattr(_target(client, "routed", use_writer), table), name, args)
    if name in ("reset_all_team_spend", "reset_all_key_spend"):
        return await getattr(_target(client, "client", use_writer), table).update_many(data={"spend": 0.0}, where={})
    if (
        name in {"assign_key", "unassign_key", "repoint_key"}
        and getattr_static(client.db, "apply_membership", None) is not None
    ):
        return await client.db.apply_membership(name, *args)
    if name == "active_claims":
        requests: Final = tuple(zip(("key", "team", "user"), args[1:]))
        return await client.db.litellm_shadowevaljob.find_many(
            where={
                "OR": [{"target_type": kind, "target_id": {"in": list(ids)}} for kind, ids in requests if ids],
                "direction": args[0],
                "stopped_at": None,
            }
        )
    if name == "claim_legs":
        return await client.db.litellm_shadowevaljob.create_many(data=args[0])
    if name == "seed_funnel":
        return await client.db.litellm_shadowevalfunnel.create_many(
            data=[{"job_id": identity} for identity in args[0]], skip_duplicates=True
        )
    if name == "lock_unassigned_key":
        token, team, models, maximum, permission = args
        match_models: Final = (
            {"models": {"equals": models}}
            if models
            else {"OR": [{"models": {"equals": []}}, {"models": {"equals": None}}]}
        )
        selected: Final = await _target(client, "client", True).litellm_verificationtoken.find_first(
            where={
                "token": token,
                "team_id": team,
                "project_id": None,
                "max_budget": maximum,
                "object_permission_id": permission,
                **match_models,
            }
        )
        return selected is not None
    if name in {
        "filtered_logs",
        "filtered_log_sessions",
        "session_representatives",
        "scan_log_sessions",
        "count_filtered_logs",
    }:
        page_result: Final = await _statement(_target(client, "routed", use_writer), "spend_log", name, args, False)
        return int(page_result[0]["total_count"]) if name == "count_filtered_logs" else page_result
    if raw := _STATEMENTS.get(name):
        domain, route, execute = raw
        return await _statement(_target(client, route, use_writer), domain, name, args, execute)
    routed: Final = name in {
        "create_end_user",
        "change_end_user",
        "create_team",
        "insert_guardrail",
        "save_version",
        "insert_attachment",
        "insert_policy",
        "edit_policy",
        "insert_prompt",
        "edit_prompt",
        "note_breach_check",
        "replace_password",
        "track_background_response",
        "create_skill",
        "record_attempt",
        "insert_permission",
        "insert_membership",
        "insert_project",
        "assign_budget",
        "change_project",
        "change_permission",
        "insert_organization",
        "change_organization",
        "insert_tag",
        "change_tag",
        "change_parameters",
    }
    writer_op: Final = name in ("change_fleet_limits", "release_inactive_alias") or (name in _CHANGES and not routed)
    db: Final = _target(client, "writer" if writer_op else "routed", use_writer)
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
    extras: Final = {"include": dict.fromkeys(_WITH_RELATIONS[name], True)} if name in _WITH_RELATIONS else {}
    if table == "litellm_guardrailstable" and name == "review_submission":
        return await client.db.litellm_guardrailstable.update(where={"guardrail_id": args[0]}, data=args[1])
    if name in ("review_if_pending", "save_if_current", "save_if_older"):
        change_table: Final = (
            rows if name == "save_if_older" else _target(client, "writer", True).litellm_guardrailstable
        )
        return await change_table.update(
            where={
                "guardrail_id": args[0],
                **({"status": "pending_review"} if name == "review_if_pending" else {}),
                "updated_at": {"lt": args[2]} if name == "save_if_older" else args[2],
            },
            data=args[1],
        )
    if name == "team_submissions":
        return await rows.find_many(
            where={"team_id": {"not": None} if args[0] is None else {"in": args[0]}}, order={"created_at": "desc"}
        )
    if name == "policy_versions":
        return await rows.find_many(
            where={"version_status": args[0]} if args[0] is not None else None, order={"created_at": "desc"}
        )
    if name == "matching_aliases":
        exact, patterns, cap = args
        queries: Final = ([{"key_alias": {"in": list(exact)}}] if exact else []) + [
            {"key_alias": {"startsWith": p[:-1]}} for p in patterns
        ]
        return await rows.find_many(
            where={"OR": queries} if len(queries) > 1 else queries[0] if queries else {"key_alias": {"not": None}},
            order={"created_at": "desc"},
            take=cap,
        )
    if name == "remove_versions":
        return await rows.delete_many(where={"prompt_id": args[0], **({"environment": args[1]} if args[1] else {})})
    if name == "replace_stored_params":
        return await rows.update_many(
            where={"search_tool_id": args[0], "litellm_params": {"equals": args[1]}}, data={"litellm_params": args[2]}
        )
    if name == "visible_plugins":
        public: Final = {"enabled": True}
        return await rows.find_many(
            where={} if args[0] else {"OR": [public, {"name": {"in": list(args[1])}}]} if args[1] else public
        )
    if name in ("archive_teams", "archive_keys"):
        return await rows.create_many(data=args[0])
    if name == "organization_allocations":
        return await rows.find_many(where={"organization_id": args[0]})
    if name == "update_team_settings":
        by_id: Final = {"team_id": args[0]}
        include_team: Final = {"litellm_model_table": True, "object_permission": True}
        if not args[2]:
            return await rows.update(where=by_id, data=args[1], include=include_team)
        match_budget: Final = {**by_id, "max_budget": args[3], "organization_id": args[4]}
        if not await rows.update_many(where=match_budget, data=args[1]):
            return None
        return await rows.find_unique(where=by_id, include=include_team)
    if name == "update_uncapped_user":
        return await rows.update(where={"user_id": args[0], "rollover_max_budget": None}, data=args[1])
    if name == "unblock_users":
        return await rows.update_many(where={"user_id": {"in": list(args[0])}}, data={"blocked": False})
    if name == "end_user_page":
        pattern: Final = {"contains": args[0], "mode": "insensitive"}
        return await rows.find_many(
            where={"OR": ({"user_id": pattern}, {"alias": pattern})} if args[0] else None,
            include={"litellm_budget_table": True, "object_permission": True},
            take=args[1],
            skip=args[2],
            order={"user_id": "asc"},
        )
    if name in ("save_batch_response", "retire_completed_batch"):
        update: Final = {
            "file_object": args[2],
            "updated_at": args[3],
            **({"status": args[1]} if args[1] is not None else {}),
            **({"batch_processed": True} if name == "retire_completed_batch" else {}),
        }
        return await rows.update(where={"unified_object_id": args[0]}, data=update)
    if name == "rotate_key":
        return await rows.update(where={"token": args[0]}, data={**args[1], "token": args[2]})
    if name == "save_grace_period":
        grace: Final = {"active_token_id": args[1], "revoke_at": args[2]}
        return await rows.upsert(
            where={"token": args[0]}, data={"create": {"token": args[0], **grace}, "update": grace}
        )
    if name == "change_fleet_limits":
        return await rows.update_many(where={"key_id": args[2], "token": args[0]}, data=args[1])
    if name == "release_inactive_alias":
        return await rows.update_many(
            where={
                "key_alias": args[0],
                "team_id": args[1],
                "user_id": args[2],
                "OR": [{"blocked": True}, {"expires": {"lte": args[3]}}],
            },
            data={"key_alias": None},
        )
    if name in ("active_team_keys", "active_team_user_keys"):
        active_where: Final = {
            "team_id": args[0],
            "AND": [
                {"OR": [{"blocked": False}, {"blocked": None}]},
                {"OR": [{"expires": None}, {"expires": {"gt": args[1]}}]},
            ],
        }
        if name == "active_team_keys":
            return await rows.find_many(where=active_where, order={"token": "asc"}, take=args[2])
        return await rows.find_many(where={**active_where, "user_id": {"in": list(args[2])}})
    if name == "replace_roster":
        return await rows.update(where={"team_id": args[0]}, data={"members_with_roles": args[1]})
    if name in ("missing_team", "append_team_if_missing"):
        users: Final = args[0]
        user_match: Final = users[0] if len(users) == 1 and name == "append_team_if_missing" else {"in": users}
        where: Final = {"user_id": user_match, "NOT": {"teams": {"has": args[1]}}}
        if name == "missing_team":
            return await rows.find_many(where=where)
        return await rows.update_many(where=where, data={"teams": {"push": [args[1]]}})
    if name in ("create_users", "create_member_budgets"):
        return await rows.create_many(data=args[0])
    if name in ("team_user_keys", "delete_team_user_keys", "remove_team_memberships"):
        criteria: Final = {"team_id": args[0], "user_id": {"in": args[1]}}
        return (
            await rows.find_many(where=criteria) if name == "team_user_keys" else await rows.delete_many(where=criteria)
        )
    if name == "remove_user_invitations":
        return await rows.delete_many(
            where={"OR": tuple({field: {"in": args[0]}} for field in ("user_id", "created_by", "updated_by"))}
        )
    if name == "users_by_ids_or_exact_emails":
        return await rows.find_many(where={"OR": ({"user_id": {"in": args[0]}}, {"user_email": {"in": args[1]}})})
    if name == "users_by_exact_emails":
        return await rows.find_many(where={"user_email": {"in": args[0]}})
    if name == "set_teams":
        return await rows.update(
            where={"user_id": args[0]}, data={"teams": args[1] if isinstance(args[1], tuple) else {"set": args[1]}}
        )
    if name == "shared_budget_ids":
        owners: Final = await rows.find_many(where={"budget_id": {"in": args[0]}})
        return tuple(key for key in args[0] if sum(1 for row in owners if row.budget_id == key) > 1)
    if table == "litellm_teammembership" and name in ("link_budget", "unlink_budget", "insert_membership"):
        key: Final = {"user_id": args[0], "team_id": args[1]}
        pair: Final = {"user_id_team_id": key}
        if name == "unlink_budget":
            await rows.update(where=pair, data={"litellm_budget_table": {"disconnect": True}})
            return 1
        if name == "link_budget":
            link: Final = {"litellm_budget_table": {"connect": {"budget_id": args[2]}}}
            await rows.upsert(where=pair, data={"create": {**key, **link}, "update": link})
            return 1
        new_row: Final = {**key, **({"budget_id": args[2]} if args[2] is not None else {})}
        return await rows.upsert(
            where=pair, data={"create": new_row, "update": {}}, include={"litellm_budget_table": True}
        )
    if name == "patch_all_users":
        return await rows.update_many(where={}, data=args[0])
    if name in ("patch_user_windows", "set_member_windows"):
        page_field: Final = "user_id" if name == "patch_user_windows" else "budget_id"
        return await rows.update_many(where={page_field: {"in": list(args[0])}}, data=args[1])
    if name in ("patch_scim_user", "patch_scim_team", "set_blocked"):
        field_name: Final = "user_id" if name == "patch_scim_user" else "team_id"
        include_options: Final = (
            {"include": {"litellm_model_table": True, "object_permission": True}} if name == "set_blocked" else {}
        )
        return await rows.update(where={field_name: args[0]}, data=args[1], **include_options)
    if name == "scim_identities":
        return await rows.find_many(
            where={
                "OR": [
                    {"user_id": {"in": list(args[0])}},
                    {"sso_user_id": {"in": args[1]}},
                    {"user_email": {"in": args[1], "mode": "insensitive"}},
                ]
            }
        )
    if name in ("login_by_email", "scim_member_candidates"):
        from litellm.proxy.auth.auth_checks import escape_ilike

        address: Final = {"user_email": {"equals": escape_ilike(str(args[0])), "mode": "insensitive"}}
        if name == "login_by_email":
            return await rows.find_first(where=address)
        return await rows.find_many(
            where={"OR": [{"sso_user_id": args[0]}, address]},
            take=args[1],
        )
    if name == "add_missing_memberships":
        return await rows.create_many(data=args[0], skip_duplicates=True)
    if name == "permission_page":
        cursor_options: Final = {"cursor": {"team_id": args[0]}, "skip": 1} if args[0] is not None else {}
        return await rows.find_many(take=args[1], order={"team_id": "asc"}, **cursor_options)
    if name == "set_member_permissions":
        for team in args[0]:
            rows.update(where={"team_id": team["team_id"]}, data={"team_member_permissions": team["permissions"]})
        return len(args[0])
    if name == "restore_default_budget":
        link: Final = {"connect": {"budget_id": args[2]}} if args[2] is not None else {"disconnect": True}
        return await rows.update(
            where={"user_id_team_id": {"user_id": args[0], "team_id": args[1]}},
            data={"litellm_budget_table": link, **({"rollover_credit": None} if args[3] else {})},
        )
    if name in ("create_team_aliases", "upsert_team_aliases"):
        aliases_payload: Final = {"model_aliases": args[0], "created_by": args[1], "updated_by": args[1]}
        if name == "create_team_aliases":
            return await rows.create(data=aliases_payload)
        return await rows.upsert(where={"id": args[2]}, data={"create": aliases_payload, "update": aliases_payload})
    if name in ("listed_keys", "listed_deleted_keys"):
        return await rows.find_many(where=args[0], order=args[1], take=args[2], skip=args[3])
    if name in ("count_listed_keys", "count_listed_deleted_keys"):
        return await rows.count(where=args[0])
    if name == "fleet_key_matches":
        return await rows.find_many(where={"key_id": args[1]} if args[0] is None else {"key_alias": args[0]}, take=2)
    if name == "fleet_key_page":
        return await rows.find_many(
            where={"key_id": {"not": None, **({"gt": args[0]} if args[0] is not None else {})}},
            order={"key_id": "asc"},
            take=args[1],
        )
    if name in ("listed_teams", "listed_archives", "listed_users", "team_suggestions"):
        options: Final = {"include": {"litellm_model_table": True}} if name == "listed_teams" else {}
        return await rows.find_many(where=args[0], order=args[1], take=args[2], skip=args[3], **options)
    if name in ("count_listed_users", "count_listed_teams", "count_listed_archives"):
        return await rows.count(where=args[0])
    if name == "team_aliases":
        return await rows.group_by(by=["team_id", "team_alias"])
    if name == "key_counts_by_user_id":
        return await rows.group_by(
            by=["user_id"],
            where={"user_id": {"in": args[0]}, "OR": [{"team_id": None}, {"team_id": {"not": args[1]}}]},
            count={"user_id": True},
        )
    if name == "key_counts_by_team_id":
        return await rows.group_by(by=["team_id"], where={"team_id": {"in": args[0]}}, count={"team_id": True})
    if name == "refresh_sso_profile":
        return await rows.update_many(where={"user_id": args[0]}, data=args[1])
    if name == "refresh_if_subject_matches":
        return await _target(client, "writer", True).litellm_usertable.update_many(
            where={"user_id": args[0], "sso_user_id": args[2]}, data=args[1]
        )
    if change := _CHANGES.get(name):
        method, fields, binary = change
        from prisma import Base64

        payload: Final = args[len(fields)]
        data: Final = (
            {**payload, binary: Base64.encode(args[-1]) if args[-1] is not None else None} if binary else payload
        )
        with translate_failure():
            if method == "create":
                return await rows.create(data=data, **extras)
            return await rows.update(where=dict(zip(fields, args[: len(fields)], strict=True)), data=data, **extras)
    if name in ("passthrough_page", "object_cursor"):
        return await row_managed.passthrough(rows, table, name, args)
    if name in ("file_cursor", "batch_cursor", "visible_file_page", "visible_batch_page", "owned_provider_files"):
        return await row_managed.listing(rows, name, args)
    if name.removeprefix("legacy_") in (
        "polling_batches",
        "expire_unfinished_batch",
        "retire_batch",
        "finalize_unbilled_batch",
    ):
        return await row_managed.poll(rows, name, args)
    match name:
        case "first_by_either_object_id":
            return await rows.find_first(where={"OR": [{"unified_object_id": args[0]}, {"model_object_id": args[0]}]})
        case "by_any_file_id":
            return await rows.find_many(
                where={"OR": [{"unified_file_id": {"in": args[0]}}, {"flat_model_file_ids": {"hasSome": args[0]}}]}
            )
        case "provider_files":
            return await rows.find_many(where={"flat_model_file_ids": {"hasSome": args[0]}})
        case "store_file" | "store_object":
            key_field: Final = "unified_file_id" if name == "store_file" else "unified_object_id"
            return await rows.upsert(where={key_field: args[0][key_field]}, data={"create": args[0], "update": args[1]})
        case "refresh_stored_object":
            return await rows.update_many(where={"unified_object_id": args[0]}, data=args[1])
        case "creator_billing_details":
            return await rows.find_unique(
                where={"token": args[0]},
                include={
                    "litellm_budget_table": True,
                    "litellm_project_table": {"include": {"litellm_budget_table": True}},
                },
            )
        case "budget_metrics_count" | "budget_metrics_page":
            customer_filter: Final = None if args[0] else {"budget_id": {"not": None}}
            if name == "budget_metrics_count":
                return await rows.count(where=customer_filter)
            return await rows.find_many(
                where=customer_filter,
                skip=args[1],
                take=args[2],
                order={"user_id": "asc"},
                include={"litellm_budget_table": True},
            )
        case "keys_using_model":
            return await rows.group_by(
                by=["api_key"],
                where={"model": args[0], "date": {"gte": args[1], "lte": args[2]}, "api_requests": {"gt": 0}},
                sum={"api_requests": True},
                order={"api_key": "asc"},
                skip=args[3],
                take=args[4],
            )
        case "attempts_by_job":
            return await rows.group_by(
                by=["job_id"],
                count=True,
                sum={"judge_cost": True, "shadow_cost": True, "shadow_classifier_cost": True},
                where={"job_id": {"in": args[0]}},
            )
        case "skills_by_creators":
            return await rows.find_many(
                take=args[2],
                skip=args[1],
                order={"created_at": "desc"},
                where={"created_by": {"in": args[0]}} if args[0] else None,
            )
        case "count_exclusive_project_budget":
            from litellm.proxy.management_helpers.customer_hierarchy import BUDGET_REFERENCE_FIELDS

            return await rows.count(
                where={
                    "budget_id": args[0],
                    "projects": {"every": {"project_id": args[1]}},
                    **{key: {"none": {}} for key in BUDGET_REFERENCE_FIELDS if key != "projects"},
                }
            )
        case "count_outside_project_team":
            return await rows.count(
                where={"project_id": args[0], "OR": [{"team_id": {"not": args[1]}}, {"team_id": None}]}
            )
        case "visible_projects":
            member: Final = {"team_id": {"in": args[0]}}
            org: Final = {"litellm_team_table": {"is": {"organization_id": {"in": args[1]}}}}
            return await rows.find_many(
                where={"OR": [member, org]} if args[1] else member,
                include={"litellm_budget_table": True, "object_permission": True},
            )
        case "due_tier_windows":
            return await rows.find_many(
                where={
                    "budget_id": {"in": list(args[0])},
                    "OR": [{"budget_reset_at": None}, {"budget_reset_at": {"lt": args[1]}}],
                }
            )
        case "records_by_email_insensitive":
            return await rows.find_many(where={"user_email": {"equals": args[0], "mode": "insensitive"}})
        case "organization_detail":
            return await rows.find_unique(
                where={"organization_id": args[0]},
                include={
                    "litellm_budget_table": True,
                    "members": {"include": {"user": True}},
                    "teams": True,
                    "object_permission": True,
                },
            )
        case "upsert_permission" | "upsert_budget":
            field: Final = "object_permission_id" if name == "upsert_permission" else "access_group_name"
            return await rows.upsert(
                where={field: args[0][field]}, data={"create": args[0], "update": args[1]}, **extras
            )
        case "delete_by_access_group_name":
            return await rows.delete(where={"access_group_name": args[0]})
        case "delete_for_organization":
            return await rows.delete_many(where={"organization_id": args[0]})
        case "tag_activity":
            window: Final = {"date": {"gte": args[1], "lte": args[2]}} if None not in args[1:] else {}
            scope: Final = {"api_key": {"in": args[0]}} if args[0] is not None else {}
            return await rows.group_by(
                by=["tag"],
                where={"tag": {"not": None}, **window, **scope},
                min={"created_at": True},
                max={"updated_at": True},
            )
        case "tags_with_budgets":
            return await rows.find_many(
                where={"tag_name": {"in": args[0]}} if args[0] is not None else None,
                include={"litellm_budget_table": True},
            )
        case "apply_access_group_changes":
            updates: Final = json.loads(args[0])
            async with db.batch_() as batch:
                for update in updates:
                    batch.litellm_proxymodeltable.update(
                        where={"model_id": update["model_id"]}, data={"model_info": json.dumps(update["model_info"])}
                    )
            return len(updates)
        case "create_memory" | "edit_memory" | "delete_memory":
            with translate_failure():
                if name == "create_memory":
                    return await rows.create(data=args[0])
                if name == "edit_memory":
                    return await rows.update(where={"memory_id": args[0]}, data=args[1])
                return await rows.delete(where={"memory_id": args[0]})
        case "legacy_page" | "count_legacy" | "legacy_by_key":
            admin, user, team = args[:3]
            search, prefix, key = (None, None, args[3]) if name == "legacy_by_key" else args[3:6]
            owners: Final = [{field: value} for field, value in (("user_id", user), ("team_id", team)) if value]
            visible: Final = {
                "scope": None,
                **({} if admin else {"OR": owners} if owners else {"memory_id": "__no_match__"}),
            }
            keys: Final = (
                {"OR": ({"key": {"startsWith": search}}, {"memory_id": search})}
                if search
                else {"key": {"startsWith": prefix}}
                if prefix
                else {"key": key}
                if key
                else None
            )
            filters: Final = visible if keys is None else {"AND": [keys, visible]}
            if name == "count_legacy":
                return await rows.count(where=filters)
            if name == "legacy_by_key":
                return next(iter(await rows.find_many(where=filters, take=1, order={"updated_at": "desc"})), None)
            return await rows.find_many(where=filters, order={"updated_at": "desc"}, take=args[6], skip=args[7])
        case "retire_agent":
            history: Final = {"original_agent_id": args[0]}
            return await rows.upsert(where=history, data={"create": history, "update": {}})
        case "revoke_agent_keys":
            return await rows.delete_many(where={"agent_id": args[0]})
        case "delete_agent":
            return await rows.delete(where={"agent_id": args[0]})
        case "upload_archive" | "replace_archive":
            from prisma import Base64

            identifier: Final = {"plugin_name": args[0]}
            archive: Final = {"content": Base64.encode(args[1])}
            if name == "upload_archive":
                return await rows.create(data={**identifier, **archive})
            return await rows.upsert(where=identifier, data={"create": {**identifier, **archive}, "update": archive})
        case "remove_archive":
            return await rows.delete_many(where={"plugin_name": args[0]})
        case "active_archive":
            return await rows.find_first(
                where={
                    "plugin_name": args[0],
                    "plugin": {"is": {"id": args[1], "manifest_json": args[2], "enabled": args[3]}},
                }
            )
        case "archive_version":
            return await rows.find_first(
                where={"id": args[0], "plugin_id": args[1], "plugin": {"is": {"enabled": args[2]}}}
            )
        case "daily_metrics" | "daily_units":
            from prisma.errors import TableNotFoundError

            identifiers: Final = args[2] if name == "daily_units" else args[3] if len(args) == 4 else None
            through: Final = "lte" if name == "daily_units" or args[2] else "lt"
            filters: Final = {
                "date": {"gte": args[0], through: args[1]},
                **({"guardrail_id": {"in": identifiers}} if identifiers else {}),
            }
            try:
                return await rows.find_many(where=filters)
            except TableNotFoundError as exc:
                missing: Final = transactions.QueryFailure(str(exc))
                missing.sqlstate = "42P01"
                raise missing from exc
        case "usage_logs" | "usage_log_count":
            time_range: Final = {**({"gte": args[2]} if args[2] else {}), **({"lte": args[3]} if args[3] else {})}
            criteria: Final = {
                **({"guardrail_id": {"in": args[0]} if len(args[0]) > 1 else args[0][0]} if args[0] else {}),
                **({"policy_id": args[1]} if args[1] else {}),
                **({"start_time": time_range} if time_range else {}),
            }
            if name == "usage_log_count":
                return await rows.count(where=criteria)
            return await rows.find_many(
                where=criteria,
                order=[{"start_time": "desc"}, {"request_id": "desc"}, {"guardrail_id": "desc"}],
                take=args[4],
                skip=args[5],
            )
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


_SPEND_KEYS: Final = MappingProxyType(
    {
        "litellm_customerorganizationtable": ("customer_org_id",),
        "litellm_customerteamtable": ("customer_team_id",),
        "litellm_customermembertable": ("customer_member_id",),
        "litellm_appgrouptable": ("app_group_id",),
        "litellm_appgroupcustomerorgtable": ("app_group_id", "customer_org_id"),
        "litellm_apptable": ("app_id",),
        "litellm_appcustomerorgtable": ("app_id", "customer_org_id"),
        "litellm_appcustomermembertable": ("app_id", "customer_member_id"),
        "litellm_tagtable": ("tag_name",),
        "litellm_agentstable": ("agent_id",),
        "litellm_modelaccessgroupbudgettable": ("access_group_name",),
        "litellm_projecttable": ("project_id",),
        "litellm_organizationtable": ("organization_id",),
        "litellm_organizationmembership": ("organization_id", "user_id"),
        "litellm_teamtable": ("team_id",),
        "litellm_usertable": ("user_id",),
        "litellm_verificationtoken": ("token",),
    }
)
_USAGE_FIELDS: Final = MappingProxyType(
    {
        "litellm_dailymodelusage": (
            "date",
            "model_group",
            "model",
            "custom_llm_provider",
            "task_type",
            "spend",
            "prompt_tokens",
            "completion_tokens",
            "request_count",
            "successful_requests",
            "failed_requests",
            "total_response_time_ms",
            "timed_requests",
        ),
        "litellm_dailyguardrailusageunits": (
            "guardrail_id",
            "date",
            "team_id",
            "api_key",
            "usage_unit",
            "units",
            "cost",
            "untracked_units",
        ),
    }
)


async def _accounting(client: object, table: str, name: str, args: Sequence[object]) -> object:
    from litellm.repositories.spend_log_insert import encode_spend_logs

    db: Final = _target(client, "client", False)
    if name == "increment_spend":
        keys: Final = _SPEND_KEYS[table]
        cost: Final = {"increment": args[len(keys)]}
        changes: Final = {
            "spend": cost,
            **({"total_spend": cost, "last_active": args[-1]} if table == "litellm_verificationtoken" else {}),
        }
        async with db.batch_() as batch:
            return getattr(batch, table).update_many(
                where=dict(zip(keys, args[: len(keys)], strict=True)), data=changes
            )
    if name == "charge_user":
        async with db.batch_() as charges:
            return charges.litellm_endusertable.upsert(
                where={"user_id": args[0]},
                data={
                    "create": {"user_id": args[0], "spend": args[1], "blocked": False},
                    "update": {"spend": {"increment": args[1]}},
                },
            )
    if name == "increment_usage":
        fields: Final = _USAGE_FIELDS[table]
        values: Final = dict(zip(fields, args, strict=True))
        where: Final = {"_".join(fields[:5]): {key: values[key] for key in fields[:5]}}
        data: Final = {"create": values, "update": {key: {"increment": values[key]} for key in fields[5:]}}
        if table == "litellm_dailymodelusage":
            if getattr_static(db, table, None) is not None:
                return db.litellm_dailymodelusage.upsert(where=where, data=data)
            async with db.batch_() as usage_batch:
                return usage_batch.litellm_dailymodelusage.upsert(where=where, data=data)
        guardrail_db: Final = db if isinstance(client, DirectClient) else client.db
        return await guardrail_db.litellm_dailyguardrailusageunits.upsert(where=where, data=data)
    if name == "limit_rollup_lock_wait":
        result: Final = db.execute_raw(f"SET LOCAL lock_timeout = {args[0]}")
        return await result if isawaitable(result) else result
    if name == "write_window":
        async with db.batch_() as windows:
            return windows.execute_raw(
                (_SOURCE / "budget_window_spend/queries/write_window.sql").read_text().strip(), *args
            )
    if name == "take_over_zero_cost_log":
        return await client.db.litellm_spendlogs.update_many(
            data={k: v for k, v in args[2].items() if k != "request_id"},
            where={"request_id": args[0], "call_type": args[1], "spend": 0.0, "status": "success"},
        )
    if name == "insert_spend_log_rows":
        if len(args) > 1 and args[1]:
            return await client.db.litellm_spendlogs.create_many(data=args[0], skip_duplicates=True)
        await _statement(db, "spend_log", name, (encode_spend_logs(args[0]),), False)
        return len(args[0])
    if name == "delete_spend_log_deliveries":
        return await _statement(db, "spend_log", name, args, True)
    source: Final = "select_" + name if name == "spend_log_jobs_charged_by_legacy" else name
    rows: Final = await _statement(db, "spend_log", source, args, False)
    column: Final = "delivery_id" if name == "insert_spend_log_deliveries" else "request_id"
    return [row[column] for row in rows]
