//! The OpenAPI 3.1 document of the management API (design §8.11; plan P10 Task 7): the console's
//! source of types. The handlers carry their own `#[utoipa::path]`; the reply shapes below
//! document what the handlers build as JSON, and a test keeps the document's paths and the
//! console's committed copy equal.

use serde::Serialize;
use utoipa::{OpenApi, ToSchema};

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
    ),
    components(schemas(
        ErrorEnvelope, ErrorBody, IssuedSecret, PlaygroundKeyReply, KeyView, KeyPage, VersionReply,
        BulkResult, BulkReply, BalanceView, BalancePage, AdjustReply, SettingReply, TeamView,
        TeamPage, JoinReply, UiConfigReply, MeReply
    )),
    tags(
        (name = "keys"), (name = "budgets"), (name = "settings"), (name = "teams"),
        (name = "me"), (name = "console")
    )
)]
pub struct AdminApi;

/// The document, as pretty JSON with a trailing newline (the committed file's exact form).
pub fn admin_document() -> Result<String, serde_json::Error> {
    let mut text = AdminApi::openapi().to_pretty_json()?;
    text.push('\n');
    Ok(text)
}
