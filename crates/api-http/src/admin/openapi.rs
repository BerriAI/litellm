//! The OpenAPI 3.1 document of the management API (design §8.11; plan P10 Task 7): the console's
//! source of types. The handlers carry their own `#[utoipa::path]` or, for the older modules, a row
//! of `TABLE_ROUTES`; the reply shapes below document what the handlers build as JSON, and a test
//! keeps the document's paths and the console's committed copy equal.

use serde::Serialize;
use utoipa::{OpenApi, ToSchema};

use crate::data_plane_openapi::{RouteDoc, document_routes};

/// `{"error": {"code", "message", "details"}}`, the one error shape of the API.
#[derive(Serialize, ToSchema)]
pub struct ErrorEnvelope {
    pub error: ErrorBody,
}

#[derive(Serialize, ToSchema)]
pub struct ErrorBody {
    pub code: String,
    pub message: String,
    #[schema(value_type = Object, nullable)]
    pub details: Option<serde_json::Value>,
}

/// A key issued by this call; `secret` is shown here and never again.
#[derive(Serialize, ToSchema)]
pub struct IssuedSecret {
    pub key_id: String,
    pub secret: String,
}

#[derive(Serialize, ToSchema)]
pub struct PlaygroundKeyReply {
    pub key_id: String,
    pub secret: String,
    pub expires_at: String,
}

/// A key as listed and shown: never its hash or secret.
#[derive(Serialize, ToSchema)]
pub struct KeyView {
    pub id: String,
    pub team_id: String,
    pub project_id: Option<String>,
    pub owner_user_id: Option<String>,
    pub owner_service_account_id: Option<String>,
    pub name: Option<String>,
    pub state: String,
    pub prefix: Option<String>,
    pub scopes: Vec<String>,
    pub allowed_models: Vec<String>,
    pub allowed_tags: Vec<String>,
    pub default_tags: Vec<String>,
    pub expires_at: Option<String>,
    pub origin: String,
    pub version: u64,
    pub deleted: bool,
}

#[derive(Serialize, ToSchema)]
pub struct KeyPage {
    pub items: Vec<KeyView>,
    pub next_cursor: Option<String>,
}

#[derive(Serialize, ToSchema)]
pub struct VersionReply {
    pub version: u64,
}

#[derive(Serialize, ToSchema)]
pub struct BulkResult {
    pub id: String,
    pub ok: bool,
    pub version: Option<u64>,
    pub code: Option<String>,
}

#[derive(Serialize, ToSchema)]
pub struct BulkReply {
    pub results: Vec<BulkResult>,
}

/// A budget account of the current period; amounts are decimal strings.
#[derive(Serialize, ToSchema)]
pub struct BalanceView {
    pub scope_type: String,
    pub scope_id: String,
    pub resource_kind: Option<String>,
    pub resource_id: Option<String>,
    pub period: String,
    pub period_start: String,
    pub hard_limit: Option<String>,
    pub soft_limit: Option<String>,
    pub settled: String,
    pub reserved: String,
    pub adjustments: String,
}

#[derive(Serialize, ToSchema)]
pub struct BalancePage {
    pub items: Vec<BalanceView>,
}

#[derive(Serialize, ToSchema)]
pub struct AdjustReply {
    pub adjustment_id: Option<String>,
    pub replayed: Option<bool>,
}

/// One record of a ledger import: `imported`, `already_imported`, `conflict` or `refused`.
#[derive(Serialize, ToSchema)]
pub struct ImportResultView {
    pub index: u64,
    pub operation_id: String,
    pub status: String,
    pub reason: Option<String>,
}

#[derive(Serialize, ToSchema)]
pub struct ImportReply {
    pub results: Vec<ImportResultView>,
}

#[derive(Serialize, ToSchema)]
pub struct SettingReply {
    pub namespace: String,
    #[schema(value_type = Object)]
    pub value: serde_json::Value,
    pub version: u64,
}

#[derive(Serialize, ToSchema)]
pub struct TeamView {
    pub id: String,
    pub org_id: String,
    pub name: String,
    pub version: u64,
    pub blocked: bool,
    pub deleted: bool,
}

#[derive(Serialize, ToSchema)]
pub struct TeamPage {
    pub items: Vec<TeamView>,
    pub next_cursor: Option<String>,
}

#[derive(Serialize, ToSchema)]
pub struct JoinReply {
    pub membership_id: String,
    pub team_id: String,
}

#[derive(Serialize, ToSchema)]
pub struct UiConfigReply {
    #[schema(value_type = Object)]
    pub brand: serde_json::Value,
    pub default_language: String,
    #[schema(value_type = Object)]
    pub login: serde_json::Value,
    #[schema(value_type = Object)]
    pub bootstrap: serde_json::Value,
    pub public_catalog: bool,
    #[schema(value_type = Object)]
    pub features: serde_json::Value,
    pub data_plane_base_url: String,
}

#[derive(Serialize, ToSchema)]
pub struct MeReply {
    pub caller: String,
    pub user_id: Option<String>,
    #[schema(value_type = Vec<Object>)]
    pub grants: Vec<serde_json::Value>,
    pub permissions: Vec<String>,
    pub features: std::collections::BTreeMap<String, bool>,
    pub orgs: Vec<String>,
    pub teams: Vec<String>,
    #[schema(value_type = Vec<Object>)]
    pub roles: Vec<serde_json::Value>,
}

#[derive(OpenApi)]
#[openapi(
    info(
        title = "LiteLLM gateway management API",
        version = "1",
        description = "The /admin/v1 resources and the public /ui/v1 routes of the console."
    ),
    paths(
        super::keys::create,
        super::keys::rotate,
        super::keys::claim,
        super::keys::revoke,
        super::keys::block,
        super::keys::unblock,
        super::keys::list,
        super::keys::read,
        super::keys::update,
        super::keys::bulk_update,
        super::budgets::balances,
        super::budgets::adjust,
        super::settings::read,
        super::settings::write,
        super::settings::upload_logo,
        super::settings::upload_favicon,
        super::settings::public_logo,
        super::settings::public_favicon,
        super::teams::list,
        super::teams::join,
        super::me::me,
        super::me::playground_key,
        crate::ui_config::config,
        super::request_logs::list,
        super::request_logs::detail,
        super::request_logs::body,
        super::request_logs::session,
        super::request_logs::erase,
        super::analytics::overview,
        super::analytics::requests,
        super::analytics::errors,
        super::analytics::cache,
        super::analytics::insights,
        super::analytics::user_agents,
        super::analytics::tools,
        super::analytics::guardrails,
        super::analytics::guardrail,
        super::analytics::prompt_caching,
        super::analytics::leaky_keys,
        super::analytics::tags,
        super::billing_import::import,
        super::pricing::list_overrides,
        super::pricing::create_override,
        super::pricing::update_override,
        super::pricing::delete_override,
        super::pricing::list_adjustments,
        super::pricing::read_adjustment,
        super::pricing::create_adjustment,
        super::pricing::update_adjustment,
        super::pricing::delete_adjustment,
        super::pricing::estimate,
        super::catalog::list,
        super::catalog::read,
        super::catalog::activate,
        super::catalog::rollback,
        super::catalog::refresh,
        super::passthrough::list,
        super::passthrough::read,
        super::passthrough::create,
        super::passthrough::update,
        super::passthrough::remove,
        super::provider_specs::list,
        super::provider_specs::attest,
        super::plugins::list,
        super::plugins::read,
        super::plugins::create,
        super::plugins::update,
        super::plugins::remove,
    ),
    components(schemas(
        ErrorEnvelope, ErrorBody, IssuedSecret, PlaygroundKeyReply, KeyView, KeyPage, VersionReply,
        BulkResult, BulkReply, BalanceView, BalancePage, AdjustReply, SettingReply, TeamView,
        TeamPage, JoinReply, UiConfigReply, MeReply, super::request_logs::ErasureBody,
        ImportResultView, ImportReply
    )),
    tags(
        (name = "keys"), (name = "budgets"), (name = "settings"), (name = "teams"),
        (name = "me"), (name = "console"), (name = "request-logs"), (name = "analytics"),
        (name = "billing"),
        (name = "pricing"), (name = "catalog"),
        (name = "passthrough"), (name = "provider-specs"), (name = "plugins")
    )
)]
pub struct AdminApi;

/// The admin routes whose handlers carry no `#[utoipa::path]` of their own: `(method, path, tag,
/// handler)`. A route test keeps this table and the routers equal.
const TABLE_ROUTES: &[(&str, &str, &str, &str)] = &[
    ("GET", "/admin/v1/organizations", "organizations", "list"),
    ("POST", "/admin/v1/organizations", "organizations", "create"),
    ("GET", "/admin/v1/organizations/{id}", "organizations", "read"),
    ("PATCH", "/admin/v1/organizations/{id}", "organizations", "update"),
    ("DELETE", "/admin/v1/organizations/{id}", "organizations", "remove"),
    ("PUT", "/admin/v1/organizations/{id}/limit-policy", "organizations", "put_policy"),
    ("GET", "/admin/v1/organizations/{id}/members", "memberships", "list_org"),
    ("POST", "/admin/v1/organizations/{id}/members", "memberships", "add_org"),
    ("PATCH", "/admin/v1/organizations/{id}/members/{membership_id}", "memberships", "update"),
    ("DELETE", "/admin/v1/organizations/{id}/members/{membership_id}", "memberships", "remove"),
    ("GET", "/admin/v1/memberships", "memberships", "list_all"),
    ("POST", "/admin/v1/teams", "teams", "create"),
    ("GET", "/admin/v1/teams/{id}", "teams", "read"),
    ("PATCH", "/admin/v1/teams/{id}", "teams", "update"),
    ("DELETE", "/admin/v1/teams/{id}", "teams", "remove"),
    ("POST", "/admin/v1/teams/{id}/block", "teams", "block"),
    ("POST", "/admin/v1/teams/{id}/unblock", "teams", "unblock"),
    ("GET", "/admin/v1/teams/{id}/member-permissions", "teams", "member_permissions"),
    ("PUT", "/admin/v1/teams/{id}/limit-policy", "teams", "put_policy"),
    ("GET", "/admin/v1/teams/{id}/members", "memberships", "list_team"),
    ("POST", "/admin/v1/teams/{id}/members", "memberships", "add_team"),
    ("PATCH", "/admin/v1/teams/{id}/members/{membership_id}", "memberships", "update"),
    ("DELETE", "/admin/v1/teams/{id}/members/{membership_id}", "memberships", "remove"),
    ("GET", "/admin/v1/projects", "projects", "list"),
    ("POST", "/admin/v1/projects", "projects", "create"),
    ("GET", "/admin/v1/projects/{id}", "projects", "read"),
    ("PATCH", "/admin/v1/projects/{id}", "projects", "update"),
    ("DELETE", "/admin/v1/projects/{id}", "projects", "remove"),
    ("PUT", "/admin/v1/projects/{id}/limit-policy", "projects", "put_policy"),
    ("GET", "/admin/v1/users", "users", "list"),
    ("POST", "/admin/v1/users", "users", "create"),
    ("GET", "/admin/v1/users/{id}", "users", "read"),
    ("PATCH", "/admin/v1/users/{id}", "users", "update"),
    ("DELETE", "/admin/v1/users/{id}", "users", "remove"),
    ("POST", "/admin/v1/users/bulk-create", "users", "bulk_create"),
    ("POST", "/admin/v1/users/bulk-update", "users", "bulk_update"),
    ("POST", "/admin/v1/users/{id}/block", "users", "block"),
    ("POST", "/admin/v1/users/{id}/unblock", "users", "unblock"),
    ("GET", "/admin/v1/service-accounts", "service-accounts", "list"),
    ("POST", "/admin/v1/service-accounts", "service-accounts", "create"),
    ("GET", "/admin/v1/service-accounts/{id}", "service-accounts", "read"),
    ("PATCH", "/admin/v1/service-accounts/{id}", "service-accounts", "update"),
    ("DELETE", "/admin/v1/service-accounts/{id}", "service-accounts", "remove"),
    ("GET", "/admin/v1/tags", "tags", "list"),
    ("POST", "/admin/v1/tags", "tags", "create"),
    ("GET", "/admin/v1/tags/{id}", "tags", "read"),
    ("PATCH", "/admin/v1/tags/{id}", "tags", "update"),
    ("DELETE", "/admin/v1/tags/{id}", "tags", "remove"),
    ("GET", "/admin/v1/end-users", "end-users", "list"),
    ("POST", "/admin/v1/end-users", "end-users", "create"),
    ("GET", "/admin/v1/end-users/{id}", "end-users", "read"),
    ("DELETE", "/admin/v1/end-users/{id}", "end-users", "remove"),
    ("PUT", "/admin/v1/end-users/{id}/limit-policy", "end-users", "put_policy"),
    ("POST", "/admin/v1/end-users/{id}/block", "end-users", "block"),
    ("POST", "/admin/v1/end-users/{id}/unblock", "end-users", "unblock"),
    ("GET", "/admin/v1/limit-policy-templates", "limit-policy-templates", "list"),
    ("POST", "/admin/v1/limit-policy-templates", "limit-policy-templates", "create"),
    ("GET", "/admin/v1/limit-policy-templates/{id}", "limit-policy-templates", "read"),
    ("PATCH", "/admin/v1/limit-policy-templates/{id}", "limit-policy-templates", "update"),
    ("DELETE", "/admin/v1/limit-policy-templates/{id}", "limit-policy-templates", "remove"),
    ("GET", "/admin/v1/access-groups", "access-groups", "list"),
    ("POST", "/admin/v1/access-groups", "access-groups", "create"),
    ("GET", "/admin/v1/access-groups/{id}", "access-groups", "read"),
    ("PATCH", "/admin/v1/access-groups/{id}", "access-groups", "update"),
    ("DELETE", "/admin/v1/access-groups/{id}", "access-groups", "remove"),
    ("PUT", "/admin/v1/access-groups/{id}/members", "access-groups", "set_members"),
    ("GET", "/admin/v1/grants", "grants", "list"),
    ("POST", "/admin/v1/grants", "grants", "create"),
    ("GET", "/admin/v1/grants/{id}", "grants", "read"),
    ("DELETE", "/admin/v1/grants/{id}", "grants", "revoke"),
    ("GET", "/admin/v1/meta/roles", "meta", "roles"),
    ("GET", "/admin/v1/audit-logs", "audit-logs", "list"),
    ("GET", "/admin/v1/audit-logs/{id}", "audit-logs", "read"),
    ("GET", "/admin/v1/agents", "agents", "list"),
    ("POST", "/admin/v1/agents", "agents", "create"),
    ("POST", "/admin/v1/agents/discover", "agents", "discover"),
    ("DELETE", "/admin/v1/agents/{id}", "agents", "remove"),
    ("GET", "/admin/v1/agents/{id}", "agents", "read"),
    ("PUT", "/admin/v1/agents/{id}", "agents", "update"),
    ("GET", "/admin/v1/agents/{id}/grants", "agents", "grants"),
    ("POST", "/admin/v1/agents/{id}/grants", "agents", "grant"),
    (
        "DELETE",
        "/admin/v1/agents/{id}/grants/{grant_id}",
        "agents",
        "revoke",
    ),
    (
        "POST",
        "/admin/v1/agents/{id}/kill-switch",
        "agents",
        "kill_switch",
    ),
    (
        "POST",
        "/admin/v1/agents/{id}/make-public",
        "agents",
        "make_public",
    ),
    (
        "GET",
        "/admin/v1/alert-channels",
        "alert-channels",
        "list_channels",
    ),
    (
        "POST",
        "/admin/v1/alert-channels",
        "alert-channels",
        "create_channel",
    ),
    (
        "DELETE",
        "/admin/v1/alert-channels/{id}",
        "alert-channels",
        "delete_channel",
    ),
    (
        "GET",
        "/admin/v1/alert-channels/{id}",
        "alert-channels",
        "get_channel",
    ),
    (
        "PATCH",
        "/admin/v1/alert-channels/{id}",
        "alert-channels",
        "patch_channel",
    ),
    (
        "POST",
        "/admin/v1/alert-channels/{id}/test",
        "alert-channels",
        "test_channel",
    ),
    (
        "GET",
        "/admin/v1/alert-detectors",
        "alert-detectors",
        "list_detectors",
    ),
    (
        "PATCH",
        "/admin/v1/alert-detectors/{name}",
        "alert-detectors",
        "patch_detector",
    ),
    (
        "GET",
        "/admin/v1/alert-routes",
        "alert-routes",
        "list_routes",
    ),
    (
        "POST",
        "/admin/v1/alert-routes",
        "alert-routes",
        "create_route",
    ),
    (
        "DELETE",
        "/admin/v1/alert-routes/{id}",
        "alert-routes",
        "delete_route",
    ),
    (
        "GET",
        "/admin/v1/alert-silences",
        "alert-silences",
        "list_silences",
    ),
    (
        "POST",
        "/admin/v1/alert-silences",
        "alert-silences",
        "create_silence",
    ),
    (
        "DELETE",
        "/admin/v1/alert-silences/{id}",
        "alert-silences",
        "delete_silence",
    ),
    ("GET", "/admin/v1/alerts", "alerts", "alert_history"),
    ("POST", "/admin/v1/bootstrap", "bootstrap", "bootstrap"),
    (
        "GET",
        "/admin/v1/content-filter-lists",
        "content-filter-lists",
        "list_lists",
    ),
    (
        "POST",
        "/admin/v1/content-filter-lists",
        "content-filter-lists",
        "create_list",
    ),
    (
        "GET",
        "/admin/v1/content-filter-lists/builtin/categories",
        "content-filter-lists",
        "builtin_categories",
    ),
    (
        "GET",
        "/admin/v1/content-filter-lists/builtin/categories/{name}",
        "content-filter-lists",
        "builtin_category",
    ),
    (
        "GET",
        "/admin/v1/content-filter-lists/builtin/major-airlines",
        "content-filter-lists",
        "builtin_airlines",
    ),
    (
        "GET",
        "/admin/v1/content-filter-lists/builtin/templates",
        "content-filter-lists",
        "builtin_templates",
    ),
    (
        "GET",
        "/admin/v1/content-filter-lists/builtin/templates/{name}",
        "content-filter-lists",
        "builtin_template",
    ),
    (
        "POST",
        "/admin/v1/content-filter-lists/validate",
        "content-filter-lists",
        "validate_list",
    ),
    (
        "DELETE",
        "/admin/v1/content-filter-lists/{id}",
        "content-filter-lists",
        "delete_list",
    ),
    (
        "GET",
        "/admin/v1/content-filter-lists/{id}",
        "content-filter-lists",
        "get_list",
    ),
    (
        "GET",
        "/admin/v1/deployment-identity",
        "deployment-identity",
        "deployment_identity",
    ),
    (
        "GET",
        "/admin/v1/email-event-settings",
        "email-event-settings",
        "list_email_events",
    ),
    (
        "PATCH",
        "/admin/v1/email-event-settings",
        "email-event-settings",
        "patch_email_event",
    ),
    (
        "POST",
        "/admin/v1/email-event-settings/reset",
        "email-event-settings",
        "reset_email_events",
    ),
    ("GET", "/admin/v1/exports", "exports", "list_exports"),
    (
        "POST",
        "/admin/v1/exports/{integration_id}/run",
        "exports",
        "run_export",
    ),
    (
        "GET",
        "/admin/v1/guardrail-drivers",
        "guardrail-drivers",
        "list_drivers",
    ),
    (
        "GET",
        "/admin/v1/guardrail-usage/logs",
        "guardrail-usage",
        "usage_logs",
    ),
    (
        "GET",
        "/admin/v1/guardrail-usage/overview",
        "guardrail-usage",
        "usage_overview",
    ),
    (
        "GET",
        "/admin/v1/guardrail-usage/{id}",
        "guardrail-usage",
        "usage_detail",
    ),
    (
        "GET",
        "/admin/v1/guardrails",
        "guardrails",
        "list_guardrails",
    ),
    (
        "POST",
        "/admin/v1/guardrails",
        "guardrails",
        "create_guardrail",
    ),
    (
        "POST",
        "/admin/v1/guardrails/test",
        "guardrails",
        "trial_guardrail",
    ),
    (
        "DELETE",
        "/admin/v1/guardrails/{id}",
        "guardrails",
        "delete_guardrail",
    ),
    (
        "GET",
        "/admin/v1/guardrails/{id}",
        "guardrails",
        "get_guardrail",
    ),
    (
        "PATCH",
        "/admin/v1/guardrails/{id}",
        "guardrails",
        "patch_guardrail",
    ),
    (
        "POST",
        "/admin/v1/guardrails/{id}/approve",
        "guardrails",
        "approve_guardrail",
    ),
    (
        "GET",
        "/admin/v1/guardrails/{id}/mounts",
        "guardrails",
        "get_mounts",
    ),
    (
        "PUT",
        "/admin/v1/guardrails/{id}/mounts",
        "guardrails",
        "put_mounts",
    ),
    (
        "POST",
        "/admin/v1/guardrails/{id}/reject",
        "guardrails",
        "reject_guardrail",
    ),
    (
        "GET",
        "/admin/v1/hub-settings",
        "hub-settings",
        "read_fixed",
    ),
    (
        "PUT",
        "/admin/v1/hub-settings",
        "hub-settings",
        "write_fixed",
    ),
    (
        "GET",
        "/admin/v1/identity-providers",
        "identity-providers",
        "list_providers",
    ),
    (
        "POST",
        "/admin/v1/identity-providers",
        "identity-providers",
        "create_provider",
    ),
    (
        "DELETE",
        "/admin/v1/identity-providers/{id}",
        "identity-providers",
        "delete_provider",
    ),
    (
        "GET",
        "/admin/v1/identity-providers/{id}",
        "identity-providers",
        "get_provider",
    ),
    (
        "PATCH",
        "/admin/v1/identity-providers/{id}",
        "identity-providers",
        "update_provider",
    ),
    (
        "GET",
        "/admin/v1/identity-providers/{id}/debug-login",
        "identity-providers",
        "debug_login",
    ),
    (
        "POST",
        "/admin/v1/identity-providers/{id}/jwks/refresh",
        "identity-providers",
        "refresh",
    ),
    (
        "GET",
        "/admin/v1/identity-providers/{id}/role-mappings",
        "identity-providers",
        "list_mappings",
    ),
    (
        "POST",
        "/admin/v1/identity-providers/{id}/role-mappings",
        "identity-providers",
        "create_mapping",
    ),
    (
        "DELETE",
        "/admin/v1/identity-providers/{id}/role-mappings/{mapping_id}",
        "identity-providers",
        "delete_mapping",
    ),
    (
        "GET",
        "/admin/v1/identity-providers/{id}/scim-group-links",
        "identity-providers",
        "list_group_links",
    ),
    (
        "POST",
        "/admin/v1/identity-providers/{id}/scim-group-links",
        "identity-providers",
        "create_group_link",
    ),
    (
        "DELETE",
        "/admin/v1/identity-providers/{id}/scim-group-links/{external_group}",
        "identity-providers",
        "delete_group_link",
    ),
    (
        "GET",
        "/admin/v1/identity-providers/{id}/scim-group-links/{external_group}",
        "identity-providers",
        "get_group_link",
    ),
    (
        "PUT",
        "/admin/v1/identity-providers/{id}/scim-group-links/{external_group}",
        "identity-providers",
        "update_group_link",
    ),
    (
        "GET",
        "/admin/v1/identity-providers/{id}/scim-guard",
        "identity-providers",
        "scim_guard",
    ),
    (
        "POST",
        "/admin/v1/identity-providers/{id}/scim-guard/approve",
        "identity-providers",
        "approve_scim_guard",
    ),
    (
        "POST",
        "/admin/v1/identity-providers/{id}/scim-guard/reset",
        "identity-providers",
        "reset_scim_guard",
    ),
    (
        "GET",
        "/admin/v1/identity-providers/{id}/scim-tokens",
        "identity-providers",
        "list_scim_tokens",
    ),
    (
        "POST",
        "/admin/v1/identity-providers/{id}/scim-tokens",
        "identity-providers",
        "create_scim_token",
    ),
    (
        "DELETE",
        "/admin/v1/identity-providers/{id}/scim-tokens/{token_id}",
        "identity-providers",
        "revoke_scim_token",
    ),
    (
        "POST",
        "/admin/v1/identity-providers/{id}/scim-tokens/{token_id}/rotate",
        "identity-providers",
        "rotate_scim_token",
    ),
    (
        "POST",
        "/admin/v1/identity-providers/{id}/test",
        "identity-providers",
        "test",
    ),
    (
        "GET",
        "/admin/v1/integration-kinds",
        "integration-kinds",
        "integration_kinds",
    ),
    (
        "GET",
        "/admin/v1/integrations",
        "integrations",
        "list_integrations",
    ),
    (
        "POST",
        "/admin/v1/integrations",
        "integrations",
        "create_integration",
    ),
    (
        "DELETE",
        "/admin/v1/integrations/{id}",
        "integrations",
        "delete_integration",
    ),
    (
        "GET",
        "/admin/v1/integrations/{id}",
        "integrations",
        "get_integration",
    ),
    (
        "PATCH",
        "/admin/v1/integrations/{id}",
        "integrations",
        "patch_integration",
    ),
    (
        "GET",
        "/admin/v1/integrations/{id}/dlq",
        "integrations",
        "list_dead_letters",
    ),
    (
        "POST",
        "/admin/v1/integrations/{id}/dlq/{seq}/discard",
        "integrations",
        "discard_dead_letter",
    ),
    (
        "POST",
        "/admin/v1/integrations/{id}/dlq/{seq}/replay",
        "integrations",
        "replay_dead_letter",
    ),
    (
        "POST",
        "/admin/v1/integrations/{id}/pause",
        "integrations",
        "pause_integration",
    ),
    (
        "POST",
        "/admin/v1/integrations/{id}/resume",
        "integrations",
        "resume_integration",
    ),
    (
        "POST",
        "/admin/v1/integrations/{id}/rewind",
        "integrations",
        "rewind_integration",
    ),
    (
        "GET",
        "/admin/v1/integrations/{id}/status",
        "integrations",
        "integration_status",
    ),
    (
        "POST",
        "/admin/v1/integrations/{id}/test",
        "integrations",
        "test_integration",
    ),
    ("GET", "/admin/v1/invitations", "invitations", "list"),
    ("POST", "/admin/v1/invitations", "invitations", "create"),
    (
        "DELETE",
        "/admin/v1/invitations/{id}",
        "invitations",
        "revoke",
    ),
    (
        "PATCH",
        "/admin/v1/invitations/{id}",
        "invitations",
        "update",
    ),
    (
        "GET",
        "/admin/v1/jwt-key-mappings",
        "jwt-key-mappings",
        "list_jwt_mappings",
    ),
    (
        "POST",
        "/admin/v1/jwt-key-mappings",
        "jwt-key-mappings",
        "create_jwt_mapping",
    ),
    (
        "DELETE",
        "/admin/v1/jwt-key-mappings/{id}",
        "jwt-key-mappings",
        "delete_jwt_mapping",
    ),
    (
        "PATCH",
        "/admin/v1/jwt-key-mappings/{id}",
        "jwt-key-mappings",
        "update_jwt_mapping",
    ),
    (
        "GET",
        "/admin/v1/keys/{id}/logging-policy",
        "keys",
        "get_policy",
    ),
    (
        "PUT",
        "/admin/v1/keys/{id}/logging-policy",
        "keys",
        "put_policy",
    ),
    ("GET", "/admin/v1/license", "license", "view"),
    (
        "GET",
        "/admin/v1/license-revocations",
        "license-revocations",
        "revocations",
    ),
    (
        "POST",
        "/admin/v1/license-revocations",
        "license-revocations",
        "import_revocation",
    ),
    (
        "GET",
        "/admin/v1/license/entitlements",
        "license",
        "entitlements",
    ),
    (
        "GET",
        "/admin/v1/license/gated-configs",
        "license",
        "gated_configs",
    ),
    ("GET", "/admin/v1/licenses", "licenses", "list_licenses"),
    ("POST", "/admin/v1/licenses", "licenses", "import_licenses"),
    (
        "DELETE",
        "/admin/v1/licenses/{id}",
        "licenses",
        "remove_license",
    ),
    ("GET", "/admin/v1/licenses/{id}", "licenses", "get_license"),
    (
        "GET",
        "/admin/v1/mcp-settings/semantic-filter",
        "mcp-settings",
        "read_platform",
    ),
    (
        "PUT",
        "/admin/v1/mcp-settings/semantic-filter",
        "mcp-settings",
        "write_platform",
    ),
    (
        "GET",
        "/admin/v1/mcp-stdio-specs",
        "mcp-stdio-specs",
        "list_specs",
    ),
    (
        "POST",
        "/admin/v1/mcp-stdio-specs",
        "mcp-stdio-specs",
        "create_spec",
    ),
    (
        "GET",
        "/admin/v1/mcp-stdio-specs/{id}",
        "mcp-stdio-specs",
        "read_spec",
    ),
    (
        "POST",
        "/admin/v1/mcp-stdio-specs/{id}/deprecate",
        "mcp-stdio-specs",
        "deprecate_spec",
    ),
    ("POST", "/admin/v1/me/password", "me", "change_password"),
    (
        "GET",
        "/admin/v1/org-email-domains",
        "org-email-domains",
        "list_claims",
    ),
    (
        "POST",
        "/admin/v1/org-email-domains",
        "org-email-domains",
        "open_claim",
    ),
    (
        "POST",
        "/admin/v1/org-email-domains/{id}/approve",
        "org-email-domains",
        "approve_claim",
    ),
    (
        "POST",
        "/admin/v1/org-email-domains/{id}/revoke",
        "org-email-domains",
        "revoke_claim",
    ),
    (
        "POST",
        "/admin/v1/org-email-domains/{id}/verify",
        "org-email-domains",
        "verify_claim",
    ),
    (
        "GET",
        "/admin/v1/organizations/{id}/auth-policy",
        "organizations",
        "get_auth_policy",
    ),
    (
        "PUT",
        "/admin/v1/organizations/{id}/auth-policy",
        "organizations",
        "put_auth_policy",
    ),
    (
        "GET",
        "/admin/v1/organizations/{id}/mcp-settings/semantic-filter",
        "organizations",
        "read_org",
    ),
    (
        "PUT",
        "/admin/v1/organizations/{id}/mcp-settings/semantic-filter",
        "organizations",
        "write_org",
    ),
    (
        "GET",
        "/admin/v1/organizations/{id}/search-tool-deny-by-default",
        "organizations",
        "read_deny",
    ),
    (
        "PUT",
        "/admin/v1/organizations/{id}/search-tool-deny-by-default",
        "organizations",
        "set_deny",
    ),
    (
        "GET",
        "/admin/v1/orgs/{id}/logging-policy",
        "orgs",
        "get_policy",
    ),
    (
        "PUT",
        "/admin/v1/orgs/{id}/logging-policy",
        "orgs",
        "put_policy",
    ),
    (
        "GET",
        "/admin/v1/platform-settings/auth",
        "platform-settings",
        "get_auth_settings",
    ),
    (
        "PATCH",
        "/admin/v1/platform-settings/auth",
        "platform-settings",
        "patch_auth_settings",
    ),
    (
        "GET",
        "/admin/v1/plugin-consents",
        "plugin-consents",
        "list_consents",
    ),
    (
        "PUT",
        "/admin/v1/plugin-consents",
        "plugin-consents",
        "put_consent",
    ),
    (
        "DELETE",
        "/admin/v1/plugin-consents/{org_id}/{target_kind}/{target_id}",
        "plugin-consents",
        "delete_consent",
    ),
    ("GET", "/admin/v1/policies", "policies", "list"),
    ("POST", "/admin/v1/policies", "policies", "create"),
    ("GET", "/admin/v1/policies/compare", "policies", "compare"),
    ("POST", "/admin/v1/policies/resolve", "policies", "resolve"),
    (
        "POST",
        "/admin/v1/policies/test-pipeline",
        "policies",
        "test_pipeline",
    ),
    (
        "GET",
        "/admin/v1/policies/usage/overview",
        "policies",
        "overview",
    ),
    ("DELETE", "/admin/v1/policies/{id}", "policies", "remove"),
    ("GET", "/admin/v1/policies/{id}", "policies", "read"),
    ("PATCH", "/admin/v1/policies/{id}", "policies", "patch"),
    (
        "GET",
        "/admin/v1/policies/{id}/resolved-guardrails",
        "policies",
        "resolved",
    ),
    (
        "PUT",
        "/admin/v1/policies/{id}/status",
        "policies",
        "status",
    ),
    (
        "GET",
        "/admin/v1/policies/{id}/versions",
        "policies",
        "versions",
    ),
    (
        "GET",
        "/admin/v1/policy-attachments",
        "policy-attachments",
        "list_attachments",
    ),
    (
        "POST",
        "/admin/v1/policy-attachments",
        "policy-attachments",
        "create_attachment",
    ),
    (
        "POST",
        "/admin/v1/policy-attachments/estimate-impact",
        "policy-attachments",
        "estimate",
    ),
    (
        "DELETE",
        "/admin/v1/policy-attachments/{id}",
        "policy-attachments",
        "remove_attachment",
    ),
    (
        "GET",
        "/admin/v1/policy-attachments/{id}",
        "policy-attachments",
        "read_attachment",
    ),
    (
        "PUT",
        "/admin/v1/policy-attachments/{id}",
        "policy-attachments",
        "update_attachment",
    ),
    (
        "GET",
        "/admin/v1/policy-templates",
        "policy-templates",
        "list",
    ),
    (
        "POST",
        "/admin/v1/policy-templates/enrich",
        "policy-templates",
        "enrich",
    ),
    (
        "POST",
        "/admin/v1/policy-templates/suggest",
        "policy-templates",
        "suggest",
    ),
    (
        "POST",
        "/admin/v1/policy-templates/test",
        "policy-templates",
        "test",
    ),
    (
        "GET",
        "/admin/v1/policy-templates/{id}",
        "policy-templates",
        "read",
    ),
    (
        "GET",
        "/admin/v1/projects/{id}/policies",
        "projects",
        "read_binding",
    ),
    (
        "PUT",
        "/admin/v1/projects/{id}/policies",
        "projects",
        "set_binding",
    ),
    (
        "GET",
        "/admin/v1/projects/{id}/search-tools",
        "projects",
        "read_allowance",
    ),
    (
        "PUT",
        "/admin/v1/projects/{id}/search-tools",
        "projects",
        "set_allowance",
    ),
    ("GET", "/admin/v1/prompts", "prompts", "list"),
    ("POST", "/admin/v1/prompts", "prompts", "create"),
    (
        "POST",
        "/admin/v1/prompts/convert-dotprompt",
        "prompts",
        "convert",
    ),
    ("POST", "/admin/v1/prompts/test", "prompts", "test"),
    ("DELETE", "/admin/v1/prompts/{id}", "prompts", "remove"),
    ("GET", "/admin/v1/prompts/{id}", "prompts", "read"),
    ("PATCH", "/admin/v1/prompts/{id}", "prompts", "patch"),
    ("PUT", "/admin/v1/prompts/{id}", "prompts", "put"),
    (
        "GET",
        "/admin/v1/prompts/{id}/versions",
        "prompts",
        "versions",
    ),
    (
        "GET",
        "/admin/v1/sandbox-instances",
        "sandbox-instances",
        "list_instances",
    ),
    (
        "DELETE",
        "/admin/v1/sandbox-instances/{id}",
        "sandbox-instances",
        "recycle_instance",
    ),
    (
        "GET",
        "/admin/v1/sandbox-profiles",
        "sandbox-profiles",
        "list_profiles",
    ),
    (
        "POST",
        "/admin/v1/sandbox-profiles",
        "sandbox-profiles",
        "create_profile",
    ),
    (
        "DELETE",
        "/admin/v1/sandbox-profiles/{id}",
        "sandbox-profiles",
        "remove_profile",
    ),
    (
        "GET",
        "/admin/v1/sandbox-profiles/{id}",
        "sandbox-profiles",
        "read_profile",
    ),
    (
        "PUT",
        "/admin/v1/sandbox-profiles/{id}",
        "sandbox-profiles",
        "put_profile",
    ),
    (
        "GET",
        "/admin/v1/sandbox-profiles/{id}/grants",
        "sandbox-profiles",
        "grants",
    ),
    (
        "POST",
        "/admin/v1/sandbox-profiles/{id}/grants",
        "sandbox-profiles",
        "grant",
    ),
    (
        "DELETE",
        "/admin/v1/sandbox-profiles/{id}/grants/{grant_id}",
        "sandbox-profiles",
        "revoke",
    ),
    (
        "GET",
        "/admin/v1/sandbox-tools",
        "sandbox-tools",
        "list_tools",
    ),
    (
        "POST",
        "/admin/v1/sandbox-tools",
        "sandbox-tools",
        "create_tool",
    ),
    (
        "DELETE",
        "/admin/v1/sandbox-tools/{id}",
        "sandbox-tools",
        "remove_tool",
    ),
    (
        "GET",
        "/admin/v1/sandbox-tools/{id}",
        "sandbox-tools",
        "read_tool",
    ),
    (
        "PUT",
        "/admin/v1/sandbox-tools/{id}",
        "sandbox-tools",
        "put_tool",
    ),
    ("GET", "/admin/v1/search-tools", "search-tools", "list"),
    (
        "POST",
        "/admin/v1/search-tools",
        "search-tools",
        "create_tool",
    ),
    (
        "GET",
        "/admin/v1/search-tools/providers",
        "search-tools",
        "providers",
    ),
    (
        "DELETE",
        "/admin/v1/search-tools/{id}",
        "search-tools",
        "remove",
    ),
    ("GET", "/admin/v1/search-tools/{id}", "search-tools", "read"),
    ("PUT", "/admin/v1/search-tools/{id}", "search-tools", "put"),
    (
        "GET",
        "/admin/v1/search-tools/{id}/grants",
        "search-tools",
        "grants",
    ),
    (
        "POST",
        "/admin/v1/search-tools/{id}/grants",
        "search-tools",
        "grant",
    ),
    (
        "DELETE",
        "/admin/v1/search-tools/{id}/grants/{grant_id}",
        "search-tools",
        "revoke",
    ),
    (
        "POST",
        "/admin/v1/search-tools/{id}/test-connection",
        "search-tools",
        "test_connection",
    ),
    ("GET", "/admin/v1/sessions", "sessions", "list_sessions"),
    (
        "DELETE",
        "/admin/v1/sessions/{id}",
        "sessions",
        "revoke_session",
    ),
    (
        "GET",
        "/admin/v1/teams/{id}/logging-policy",
        "teams",
        "get_policy",
    ),
    (
        "PUT",
        "/admin/v1/teams/{id}/logging-policy",
        "teams",
        "put_policy",
    ),
    (
        "GET",
        "/admin/v1/teams/{id}/policies",
        "teams",
        "read_binding",
    ),
    (
        "PUT",
        "/admin/v1/teams/{id}/policies",
        "teams",
        "set_binding",
    ),
    (
        "GET",
        "/admin/v1/teams/{id}/search-tools",
        "teams",
        "read_allowance",
    ),
    (
        "PUT",
        "/admin/v1/teams/{id}/search-tools",
        "teams",
        "set_allowance",
    ),
    ("GET", "/admin/v1/ui-settings", "ui-settings", "read_fixed"),
    ("PUT", "/admin/v1/ui-settings", "ui-settings", "write_fixed"),
    (
        "GET",
        "/admin/v1/user-identities",
        "user-identities",
        "list_links",
    ),
    (
        "POST",
        "/admin/v1/user-identities/merge",
        "user-identities",
        "merge_users",
    ),
    (
        "DELETE",
        "/admin/v1/user-identities/{id}",
        "user-identities",
        "unlink",
    ),
    (
        "GET",
        "/admin/v1/users/{id}/policies",
        "users",
        "read_binding",
    ),
    (
        "PUT",
        "/admin/v1/users/{id}/policies",
        "users",
        "set_binding",
    ),
    (
        "GET",
        "/admin/v1/users/{id}/search-tools",
        "users",
        "read_allowance",
    ),
    (
        "PUT",
        "/admin/v1/users/{id}/search-tools",
        "users",
        "set_allowance",
    ),
    ("GET", "/admin/v1/tenant-defaults/{kind}", "tenant-defaults", "read"),
    ("PUT", "/admin/v1/tenant-defaults/{kind}", "tenant-defaults", "write"),
    ("POST", "/admin/v1/teams/{id}/members/bulk", "memberships", "bulk_add_team"),

    ("GET", "/admin/v1/spend", "spend", "query"),
    ("GET", "/admin/v1/spend/events", "spend", "events"),
    ("GET", "/admin/v1/spend/capture-rate", "spend", "capture_rate"),
    ("POST", "/admin/v1/spend/exports", "spend-exports", "create_export"),
    ("GET", "/admin/v1/spend/exports/{id}", "spend-exports", "read_export"),
    (
        "GET",
        "/admin/v1/spend/exports/{id}/download",
        "spend-exports",
        "download_export",
    ),
    ("GET", "/admin/v1/billing-operations", "billing-operations", "list_operations"),
    (
        "GET",
        "/admin/v1/billing-operations/{id}",
        "billing-operations",
        "read_operation",
    ),
    (
        "POST",
        "/admin/v1/billing-operations/{id}/resolve",
        "billing-operations",
        "resolve_operation",
    ),
    ("POST", "/admin/v1/invitations/{id}/resend", "invitations", "resend"),
    ("POST", "/admin/v1/me/invitations/accept", "me", "accept_invitation"),
    ("GET", "/admin/v1/deployments/{id}/health-checks", "health", "history"),
    ("POST", "/admin/v1/deployments/{id}/health-checks", "health", "manual_check"),
    ("GET", "/admin/v1/health/latest", "health", "latest"),
    ("GET", "/admin/v1/deployments/{id}/contract-pause", "health", "contract_pause"),
    (
        "POST",
        "/admin/v1/deployments/{id}/clear-contract-pause",
        "health",
        "clear_contract_pause",
    ),
    ("GET", "/admin/v1/deployments/{id}/k8s-pods", "health", "k8s_pods"),
    ("GET", "/admin/v1/system/warnings", "system", "warnings"),
    ("PATCH", "/admin/v1/system/warnings/{id}", "system", "acknowledge"),
    ("GET", "/admin/v1/system/instances", "system", "instances"),
    ("GET", "/admin/v1/system/dependencies", "system", "dependencies"),
    ("POST", "/admin/v1/system/dependencies:test", "system", "dependencies_test"),
    ("GET", "/admin/v1/system/secret-backends", "system", "secret_backends"),
    (
        "POST",
        "/admin/v1/system/secret-backends:test",
        "system",
        "secret_backends_test",
    ),
    ("GET", "/admin/v1/system/egress-ips", "system", "egress_ips"),
    ("GET", "/admin/v1/system/kek", "system", "kek"),
    ("POST", "/admin/v1/system/kek", "system", "rotate_kek"),
    ("GET", "/admin/v1/job-runs", "system", "job_runs"),
    ("GET", "/admin/v1/cache/ping", "cache", "ping"),
    ("GET", "/admin/v1/cache/info", "cache", "info"),
    ("POST", "/admin/v1/cache/keys:delete", "cache", "delete_key"),
    ("POST", "/admin/v1/cache/flush", "cache", "flush"),
    ("GET", "/admin/v1/me/provider-connections", "me", "provider_connections"),
    (
        "POST",
        "/admin/v1/me/provider-connections/{credential_name}/start",
        "me",
        "provider_connection_start",
    ),
    (
        "POST",
        "/admin/v1/me/provider-connections/{credential_name}/poll",
        "me",
        "provider_connection_poll",
    ),
    (
        "DELETE",
        "/admin/v1/me/provider-connections/{credential_name}",
        "me",
        "provider_connection_delete",
    ),

    ("GET", "/admin/v1/model-groups", "model-groups", "list"),
    ("POST", "/admin/v1/model-groups", "model-groups", "create"),
    ("GET", "/admin/v1/model-groups/{id}", "model-groups", "read"),
    ("PATCH", "/admin/v1/model-groups/{id}", "model-groups", "update"),
    ("DELETE", "/admin/v1/model-groups/{id}", "model-groups", "remove"),
    ("PUT", "/admin/v1/model-groups/{id}/visibility", "model-groups", "set_visibility"),
    ("PUT", "/admin/v1/model-groups/{id}/aliases", "model-groups", "set_aliases"),
    ("GET", "/admin/v1/model-groups/{id}/fallbacks", "model-groups", "read_fallbacks"),
    ("PUT", "/admin/v1/model-groups/{id}/fallbacks", "model-groups", "write_fallbacks"),
    ("GET", "/admin/v1/model-groups/{id}/routing-policy", "model-groups", "read_routing"),
    ("PUT", "/admin/v1/model-groups/{id}/routing-policy", "model-groups", "write_routing"),
    ("GET", "/admin/v1/model-groups/{id}/cache-policy", "model-groups", "read_cache"),
    ("PUT", "/admin/v1/model-groups/{id}/cache-policy", "model-groups", "write_cache"),
    ("GET", "/admin/v1/routing-defaults", "routing", "read_defaults"),
    ("PUT", "/admin/v1/routing-defaults", "routing", "write_defaults"),
    ("GET", "/admin/v1/meta/routing-fields", "meta", "routing_fields"),
    ("GET", "/admin/v1/meta/providers", "meta", "providers"),
    ("GET", "/admin/v1/deployments", "deployments", "list"),
    ("POST", "/admin/v1/deployments", "deployments", "create"),
    ("GET", "/admin/v1/deployments/{id}", "deployments", "read"),
    ("PATCH", "/admin/v1/deployments/{id}", "deployments", "update"),
    ("DELETE", "/admin/v1/deployments/{id}", "deployments", "remove"),
    ("POST", "/admin/v1/deployments/{id}/enable", "deployments", "enable"),
    ("POST", "/admin/v1/deployments/{id}/disable", "deployments", "disable"),
    ("POST", "/admin/v1/deployments/{id}/test-connection", "deployments", "test_saved"),
    ("POST", "/admin/v1/deployments:test-connection", "deployments", "test_draft"),
    ("GET", "/admin/v1/credentials", "credentials", "list"),
    ("POST", "/admin/v1/credentials", "credentials", "create"),
    ("GET", "/admin/v1/credentials/{id}", "credentials", "read"),
    ("PATCH", "/admin/v1/credentials/{id}", "credentials", "update"),
    ("DELETE", "/admin/v1/credentials/{id}", "credentials", "remove"),
    ("GET", "/admin/v1/credentials/{id}/usage", "credentials", "usage"),
];

/// The document, as pretty JSON with a trailing newline (the committed file's exact form).
pub fn admin_document() -> Result<String, serde_json::Error> {
    let mut api = AdminApi::openapi();
    let summaries: Vec<String> = TABLE_ROUTES
        .iter()
        .map(|(_, _, tag, handler)| format!("{tag}: {}", handler.replace('_', " ")))
        .collect();
    document_routes(
        &mut api,
        TABLE_ROUTES
            .iter()
            .zip(&summaries)
            .map(|((method, path, tag, _), summary)| RouteDoc {
                method,
                path,
                tag,
                summary,
            }),
        Some("ErrorEnvelope"),
    );
    let mut text = api.to_pretty_json()?;
    text.push('\n');
    Ok(text)
}
