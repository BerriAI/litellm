//! Configuration revision vector and change notifications (design §8.12, plan D14).

use std::collections::{BTreeMap, BTreeSet};
use std::future::Future;
use std::time::Duration;

use crate::mcp_catalog::ToolPolicy;
use litellm_domain::admission::end_user::EndUserSource;
use litellm_domain::admission::models::{ModelGroupKind, WildcardPolicy};
use litellm_domain::admission::priority::{DeploymentCapacity, GroupAdmission};
use litellm_domain::cache::CachePolicy;
use litellm_domain::credential::CredentialKind;
use litellm_domain::guardrails::Mode;
use litellm_domain::guardrails::failure::OnFail;
use litellm_domain::guardrails::mounts::InstanceStatus;
use litellm_domain::ids::{
    ApiKeyId, CredentialId, DeploymentId, GrantId, GuardrailId, InstanceId, McpServerId,
    McpToolsetId, ModelGroupId, OrgId, PolicyId, ProjectId, RouterProfileId, SubscriptionAccountId,
    TagId, TeamId, UserId,
};
use litellm_domain::integrations::consent::DataCategory;
use litellm_domain::integrations::policy::LoggingPolicy;
use litellm_domain::limits::LimitPolicy;
use litellm_domain::mcp::filter::ServerFilter;
use litellm_domain::mcp::permission::{McpPermissionSet, ToolsetDef};
use litellm_domain::mcp::price::ToolPrice;
use litellm_domain::mcp::server::McpServerDef;
use litellm_domain::mcp::variable::McpVariable;
use litellm_domain::platform::policy::condition::Condition;
use litellm_domain::platform::policy::pipeline::Pipeline;
use litellm_domain::platform::policy::state::PolicyStatus;
use litellm_domain::responses::StorePolicy;
use litellm_domain::router::policy::{DeploymentParams, Endpoint, RoutingPolicy};
use litellm_domain::smart_routing::profile::{RouterKind, RouterProfileConfig};
use rust_decimal::Decimal;
use serde::{Deserialize, Serialize};

pub use litellm_domain::scope::ConfigScope;

use crate::catalog::{CatalogStoreError, CatalogVersionMeta};
use crate::credentials::NewCredential;
use crate::end_users::EndUserNotification;
use crate::secrets::{KekState, SealedRecord};

/// PostgreSQL `LISTEN`/`NOTIFY` channel carrying [`ConfigNotification`] payloads.
pub const NOTIFY_CHANNEL: &str = "litellm_config";

/// Revision of every configuration scope; `orgs` is keyed by the organization's ULID string.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct RevisionVector {
    pub global: u64,
    pub orgs: BTreeMap<OrgId, u64>,
}

impl RevisionVector {
    /// The revision of `scope`, if the vector knows it.
    pub fn get(&self, s: &ConfigScope) -> Option<u64> {
        match s {
            ConfigScope::Global => Some(self.global),
            ConfigScope::Org(id) => self.orgs.get(id).copied(),
        }
    }
}

/// A committed configuration change: the scope that changed and its new revision.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ConfigNotification {
    pub scope: ConfigScope,
    pub revision: u64,
}

/// A `NOTIFY` payload that is not a valid [`ConfigNotification`].
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum NotificationError {
    #[error("notification payload is not valid JSON: {0}")]
    Json(String),
    #[error("unknown notification scope `{0}`")]
    UnknownScope(String),
    #[error("invalid organization id in notification: {0}")]
    InvalidOrgId(String),
    #[error("invalid end-user identity in notification: {0}")]
    InvalidExternalId(String),
}

impl NotificationError {
    /// The variant name, for logs that must not carry the payload's content.
    pub fn kind(&self) -> &'static str {
        match self {
            NotificationError::Json(_) => "json",
            NotificationError::UnknownScope(_) => "unknown_scope",
            NotificationError::InvalidOrgId(_) => "invalid_org_id",
            NotificationError::InvalidExternalId(_) => "invalid_external_id",
        }
    }
}

#[derive(Deserialize)]
struct WireIncoming {
    scope: String,
    org_id: Option<String>,
    revision: u64,
}

impl ConfigNotification {
    /// JSON payload: `{"scope":"global","revision":N}` or `{"scope":"org","org_id":"<ulid>","revision":N}`.
    pub fn to_payload(&self) -> String {
        match self.scope {
            ConfigScope::Global => format!(r#"{{"scope":"global","revision":{}}}"#, self.revision),
            ConfigScope::Org(id) => format!(
                r#"{{"scope":"org","org_id":"{id}","revision":{}}}"#,
                self.revision
            ),
        }
    }

    pub fn from_payload(s: &str) -> Result<ConfigNotification, NotificationError> {
        let wire: WireIncoming =
            serde_json::from_str(s).map_err(|e| NotificationError::Json(e.to_string()))?;
        let scope = match (wire.scope.as_str(), wire.org_id) {
            ("global", _) => ConfigScope::Global,
            ("org", Some(raw)) => {
                let id = raw
                    .parse::<OrgId>()
                    .map_err(|e| NotificationError::InvalidOrgId(format!("{raw}: {e}")))?;
                ConfigScope::Org(id)
            }
            ("org", None) => {
                return Err(NotificationError::InvalidOrgId("missing org_id".to_owned()));
            }
            (other, _) => return Err(NotificationError::UnknownScope(other.to_owned())),
        };
        Ok(ConfigNotification {
            scope,
            revision: wire.revision,
        })
    }
}

/// A stored organization.
#[derive(Debug, Clone, PartialEq)]
pub struct OrgRow {
    pub id: OrgId,
    pub name: String,
    pub limit_policy: Option<LimitPolicy>,
    pub version: u64,
    /// Model group names the organization may use; empty = not restricted (D20).
    pub allowed_models: Vec<String>,
    pub end_user_auto_create: bool,
    pub end_user_cap: u32,
    /// Policy of auto-created end users.
    pub end_user_default_policy: Option<LimitPolicy>,
    /// External end-user ids refused at admission whatever their own `blocked` flag says.
    pub blocked_end_users: BTreeSet<String>,
    /// The organization's logging policy (§8.19.8); `None` leaves the defaults.
    pub logging_policy: Option<LoggingPolicy>,
    /// How long request logs may be kept, in days; `None` takes the platform default and `0`
    /// keeps nothing (§8.26.4).
    pub request_log_retention_days: Option<u32>,
    /// With this on, a search tool is allowed only when its key, project, team and user each list it
    /// (§8.23.9).
    pub search_tool_deny_by_default: bool,
    /// The platform system organization (D30).
    pub is_system: bool,
}

/// A stored, non-deleted team.
#[derive(Debug, Clone, PartialEq)]
pub struct TeamRow {
    pub id: TeamId,
    pub org_id: OrgId,
    pub name: String,
    pub limit_policy: Option<LimitPolicy>,
    pub version: u64,
    /// Model group names the team may use; empty = inherit from the organization (D20).
    pub allowed_models: Vec<String>,
    /// Prompt names the team may reference; empty = none (fail closed).
    pub allowed_prompts: Vec<String>,
    /// Search tool names the team lists; empty = the team lists none (§8.23.9).
    pub allowed_search_tools: Vec<String>,
    /// Policy names attached directly to the team (§8.23.2).
    pub policies: Vec<String>,
    /// Requested model name to model group name (§6.3 resolution step 1).
    pub model_aliases: BTreeMap<String, String>,
    pub blocked: bool,
    pub allowed_tags: Vec<String>,
    pub default_tags: Vec<String>,
    pub end_user_sources: Vec<EndUserSource>,
    pub priority_class: Option<String>,
    /// Share of the PTU capacity one request may estimate, in (0, 1].
    pub ptu_share: Option<Decimal>,
    /// The team's logging policy (§8.19.8); `None` adds nothing to the organization's.
    pub logging_policy: Option<LoggingPolicy>,
    /// The team's retention control for stored Responses (§8.15); `honor` when none is set.
    pub store_policy: StorePolicy,
    /// How long request and response bodies may be kept, in days; `None` takes the platform
    /// default and `0` keeps nothing (§8.26.4).
    pub body_retention_days: Option<u32>,
    /// The organization's `org-system` team (D30).
    pub is_system: bool,
    /// A request of this team may carry `guardrails`, `policies` and the opt-out fields (§8.20.3);
    /// `false` refuses them.
    pub allow_request_modification: bool,
    /// The team opts out of every `default_on` global guardrail (license `guardrail_opt_out`).
    pub disable_global_guardrails: bool,
    /// The global guardrails the team opts out of by id (license `guardrail_opt_out`).
    pub opted_out_global_guardrails: BTreeSet<GuardrailId>,
}

/// A stored, non-deleted model group; `owner_org = None` means gateway-wide.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelGroupRow {
    pub id: ModelGroupId,
    pub owner_org: Option<OrgId>,
    pub name: String,
    pub version: u64,
    /// Further names the group answers to (§6.3 resolution steps 2 and 3).
    pub aliases: Vec<String>,
    pub kind: ModelGroupKind,
    /// Set exactly for a smart router group (§8.24.1).
    pub router_profile_id: Option<RouterProfileId>,
    /// What the group declares for the quality and adaptive routers; `None` when it declares
    /// nothing or the stored document does not decode.
    pub routing_preferences: Option<litellm_domain::smart_routing::quality::GroupPreferences>,
    /// `None`: the stored settings do not decode, and the group is an unavailable placeholder
    /// that still owns its name, so resolution answers 503 instead of falling through (E-T9-1).
    pub settings: Option<GroupSettings>,
}

/// The decoded settings of an available model group.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GroupSettings {
    pub admission: GroupAdmission,
    pub routing: RoutingPolicy,
    pub cache: CachePolicy,
    /// `Some` exactly for a wildcard group.
    pub wildcard: Option<WildcardPolicy>,
}

/// A stored, non-deleted router profile (§8.24.1). `config` is `None` when the stored document does
/// not load, so a group that points at it is unavailable instead of falling back to a default.
#[derive(Debug, Clone, PartialEq)]
pub struct RouterProfileRow {
    pub id: RouterProfileId,
    pub owner_org: Option<OrgId>,
    pub name: String,
    pub kind: RouterKind,
    pub config: Option<RouterProfileConfig>,
    pub default_target: Option<String>,
    pub tags: Vec<String>,
    pub version: u64,
}

/// A stored, non-deleted deployment of a model group.
#[derive(Debug, Clone, PartialEq)]
pub struct DeploymentRow {
    pub id: DeploymentId,
    pub model_group_id: ModelGroupId,
    pub owner_org: Option<OrgId>,
    pub provider: String,
    pub endpoint: Endpoint,
    /// The upstream model id; in a wildcard group a template around `{capture}` (§8.4.2.2).
    pub upstream_model: String,
    /// The adapter's native protocol or variant to use (§7.3.4); `None` = the adapter default.
    pub protocol: Option<String>,
    pub weight: u32,
    pub region: Option<String>,
    pub tags: Vec<String>,
    pub params: DeploymentParams,
    pub credential_id: Option<CredentialId>,
    pub enabled: bool,
    pub version: u64,
    /// Capacity in requests per minute; `None` = unknown (D14).
    pub rpm: Option<u64>,
    /// Capacity in tokens per minute; `None` = unknown (D14).
    pub tpm: Option<u64>,
    /// Provisioned throughput units of a fixed-cost deployment (D30).
    pub ptu_count: Option<u32>,
    pub cost_per_ptu_per_hour: Option<Decimal>,
    /// The subscription account whose flat fee covers the calls this deployment serves
    /// (§8.23.20): they settle as `MeteredOnly`.
    pub subscription_account: Option<SubscriptionAccountId>,

    /// The deployment type the `lar1` strategy matches (§8.24.6).
    pub lar1_type: Option<String>,
}

impl DeploymentRow {
    /// The capacity facts the admission rules read (D14).
    pub fn capacity(&self) -> DeploymentCapacity {
        DeploymentCapacity {
            enabled: self.enabled,
            rpm: self.rpm,
            tpm: self.tpm,
            ptu_count: self.ptu_count,
        }
    }
}

/// A stored credential with its sealed payload.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CredentialRow {
    pub id: CredentialId,
    pub owner_org: Option<OrgId>,
    pub owner_user_id: Option<UserId>,
    pub name: String,
    pub kind: CredentialKind,
    pub allowed_provider: Option<String>,
    pub allowed_origins: Vec<String>,
    pub sealed: SealedRecord,
    pub version: u64,
}

/// A stored, non-deleted project of a team.
#[derive(Debug, Clone, PartialEq)]
pub struct ProjectRow {
    pub id: ProjectId,
    pub team_id: TeamId,
    pub name: String,
    pub limit_policy: Option<LimitPolicy>,
    /// Model group names the project may use; empty = inherit from the team (D20).
    pub allowed_models: Vec<String>,
    /// Prompt names the project may reference; empty = none (fail closed).
    pub allowed_prompts: Vec<String>,
    /// Search tool names the project lists; empty = the project lists none (§8.23.9).
    pub allowed_search_tools: Vec<String>,
    /// Policy names attached directly to the project (§8.23.2).
    pub policies: Vec<String>,
    pub priority_class: Option<String>,
    pub version: u64,
}

/// A stored, non-deleted tag of an organization.
#[derive(Debug, Clone, PartialEq)]
pub struct TagRow {
    pub id: TagId,
    pub name: String,
    pub limit_policy: Option<LimitPolicy>,
    pub version: u64,
}

/// Who a grant authorizes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Grantee {
    Org(OrgId),
    Team(TeamId),
    Project(ProjectId),
}

/// Access to a model group granted to an organization, team or project (§6.3, D19).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GrantRow {
    pub id: GrantId,
    pub model_group_id: ModelGroupId,
    pub grantee: Grantee,
}

/// What a server may ask of the gateway beyond tool calls (design 8.10.10) and whether a read only
/// tool may retry a failed connect (8.10.8). Everything is off unless an administrator turned it on.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct ServerFeatures {
    pub allow_sampling: bool,
    pub allow_elicitation: bool,
    pub sampling_default_model_group: Option<ModelGroupId>,
    pub retry_read_only: bool,
}

/// What an administrator may tune on a server beyond its definition: the features, the call timeout
/// and the server's own limits. A write replaces all of it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ServerSettings {
    pub features: ServerFeatures,
    pub timeout: Duration,
    pub rpm: Option<u64>,
    pub max_concurrent_requests: Option<u32>,
}

/// The upstream OAuth client a server is linked to: its id, how it authenticates at the token
/// endpoint and the credential holding its secret or key.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LinkedOAuthClient {
    pub client_id: String,
    pub auth_method: litellm_domain::mcp::auth::ClientAuthMethod,
    pub credential_id: Option<CredentialId>,
}

/// A live MCP server as the snapshot carries it. Secrets never live in this table, so the row
/// holds no credential material.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct McpServerRow {
    pub id: McpServerId,
    pub def: McpServerDef,
    pub credential_id: Option<CredentialId>,
    pub variables: Vec<McpVariable>,
    /// The `integration_secret` credential whose encrypted key/value map holds the values of the
    /// global variables (separate from `credential_id`, bound to the same owner).
    pub variables_credential_id: Option<CredentialId>,
    /// The upstream OAuth client linked to the server (`mcp_servers.oauth_client_id`).
    pub oauth_client: Option<LinkedOAuthClient>,
    pub allow_caller_credential_override: bool,
    pub filter: ServerFilter,
    pub prompts_enabled: bool,
    pub resources_enabled: bool,
    pub timeout: Duration,
    pub rpm: Option<u64>,
    pub max_concurrent_requests: Option<u32>,
    pub features: ServerFeatures,
    pub version: u64,
    /// The server's default per-call price (its `*` row in `mcp_tool_prices`); `None` for a
    /// server stored before every server had to state one (ruling 108, `price_unstated`): its
    /// calls without a tool price row are refused with `price_missing`.
    pub default_price: Option<litellm_domain::money::Money>,
}

impl McpServerRow {
    pub fn settings(&self) -> ServerSettings {
        ServerSettings {
            features: self.features.clone(),
            timeout: self.timeout,
            rpm: self.rpm,
            max_concurrent_requests: self.max_concurrent_requests,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct McpToolsetRow {
    pub id: McpToolsetId,
    pub owner_org: Option<OrgId>,
    pub name: String,
    pub tools: ToolsetDef,
    pub version: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum McpGrantTarget {
    Server(McpServerId),
    Toolset(McpToolsetId),
}

/// Access to an MCP server or toolset granted to an organization, team or project.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct McpGrantRow {
    pub id: GrantId,
    pub target: McpGrantTarget,
    pub grantee: Grantee,
}

/// A permission layer of an organization, team or project. Layers of keys, users and end users
/// are not configuration snapshot data.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct McpPermissionRow {
    pub grantee: Grantee,
    pub permissions: McpPermissionSet,
    pub version: u64,
}

/// The key and team overrides of one tool's policy. They sit in the scope of the key's or team's
/// organization, so a write bumps the revision of the scope that carries them.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct McpToolOverrides {
    pub keys: BTreeMap<ApiKeyId, ToolPolicy>,
    pub teams: BTreeMap<TeamId, ToolPolicy>,
}

/// The MCP part of one scope: servers and toolsets the scope owns, prices of those servers, and
/// (organization scopes only) the grants and permission layers of the organization's grantees.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct McpConfig {
    pub servers: Vec<McpServerRow>,
    pub toolsets: Vec<McpToolsetRow>,
    pub prices: Vec<ToolPrice>,
    /// The policy of each tool of a server this scope owns, by (server, original tool name); a tool
    /// with no row has no policy.
    pub tool_policies: BTreeMap<(McpServerId, String), ToolPolicy>,
    /// (Organization scopes only) the overrides of the organization's keys and teams.
    pub tool_overrides: BTreeMap<(McpServerId, String), McpToolOverrides>,
    pub grants: Vec<McpGrantRow>,
    pub permissions: Vec<McpPermissionRow>,
}

/// A stored guardrail instance (§8.20.1) with the columns the resolver and the binder read.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GuardrailConfigRow {
    pub id: GuardrailId,
    pub name: String,
    pub driver: String,
    pub group_name: Option<String>,
    pub modes: Vec<Mode>,
    pub params: serde_json::Value,
    pub credential_id: Option<CredentialId>,
    pub default_on: bool,
    pub enforced: bool,
    pub priority: i32,
    pub weight: u32,
    pub run_in_parallel: bool,
    pub scan_raw_request: bool,
    pub stream_policy: Option<String>,
    pub on_unreachable: Option<OnFail>,
    pub on_error: Option<OnFail>,
    pub timeout_ms: Option<u32>,
    pub num_retries: Option<u8>,
    /// Whether the instance's fees count toward spend. `None` takes the driver's own default.
    pub in_spend: Option<bool>,
    /// The instance runs only after the request, on its logged content, and never in the request
    /// path (§8.20.2 `logging_only`).
    pub logging_only: bool,
    /// `None`: a gateway-wide instance, which applies only to consenting organizations.
    pub owner_org: Option<OrgId>,
    pub status: InstanceStatus,
    pub version: u64,
}

/// The entity a guardrail is attached to.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum MountScope {
    Org(OrgId),
    Team(TeamId),
    Project(ProjectId),
    Key(ApiKeyId),
    ModelGroup(ModelGroupId),
    Deployment(DeploymentId),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GuardrailMountRow {
    pub scope: MountScope,
    pub guardrail: GuardrailId,
}

/// An organization's consent (`plugin_consents`, target `guardrail`) to a gateway-wide
/// instance receiving the data classes in `categories`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GuardrailConsentRow {
    pub guardrail: GuardrailId,
    pub categories: BTreeSet<DataCategory>,
}

/// The guardrail rows of one configuration scope. A mount lives in the scope of the entity it
/// is attached to (the key's, team's or project's organization, or the owner of a model group
/// or deployment), whoever owns the instance. Consents live in the consenting organization's.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct GuardrailConfigs {
    pub instances: Vec<GuardrailConfigRow>,
    pub mounts: Vec<GuardrailMountRow>,
    pub consents: Vec<GuardrailConsentRow>,
}

/// A stored policy version (§8.23.2) with its condition and pipeline decoded.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PolicyRow {
    pub id: PolicyId,
    /// `None`: a gateway-wide policy.
    pub owner_org: Option<OrgId>,
    pub name: String,
    pub version_no: u32,
    pub status: PolicyStatus,
    pub inherit: Option<String>,
    pub add: Vec<String>,
    pub remove: Vec<String>,
    pub condition: Option<Condition>,
    pub pipeline: Option<Pipeline>,
    pub version: u64,
}

/// Where a policy applies (`policy_attachments`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PolicyAttachmentRow {
    /// `None`: a gateway-wide attachment, limited to `scope_orgs` when that is not empty.
    pub owner_org: Option<OrgId>,
    pub policy: String,
    pub global: bool,
    pub teams: Vec<String>,
    pub keys: Vec<String>,
    pub models: Vec<String>,
    pub tags: Vec<String>,
    pub priority: Option<i32>,
    pub is_default: bool,
    pub scope_orgs: Vec<OrgId>,
}

/// The policy rows of one configuration scope: the production version of each policy and the
/// attachments, which the request path reads without a database round trip.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct PolicyConfigs {
    pub production: Vec<PolicyRow>,
    pub attachments: Vec<PolicyAttachmentRow>,
}

/// Gateway-wide configuration.
#[derive(Debug, Clone, PartialEq)]
pub struct GlobalConfig {
    pub model_groups: Vec<ModelGroupRow>,
    pub deployments: Vec<DeploymentRow>,
    pub credentials: Vec<CredentialRow>,
    pub active_catalog: Option<CatalogVersionMeta>,
    /// The active Anthropic beta header catalog version (design §8.23.19).
    pub active_beta_headers: Option<CatalogVersionMeta>,
    pub kek: Option<KekState>,
    /// The newest price-override revision; an operation is priced under it (§8.8).
    pub overrides_revision: u64,
    /// The content of that revision (`None` only when the table is empty), read in the same snapshot, which the
    /// reloader lays over the catalog so that admission prices under the overrides too (§8.8).
    pub price_overrides: Option<serde_json::Value>,
    pub mcp: McpConfig,
    pub guardrails: GuardrailConfigs,
    pub policies: PolicyConfigs,
    pub router_profiles: Vec<RouterProfileRow>,
}

/// Configuration of one organization.
#[derive(Debug, Clone, PartialEq)]
pub struct OrgConfig {
    pub org: OrgRow,
    pub teams: Vec<TeamRow>,
    pub model_groups: Vec<ModelGroupRow>,
    pub deployments: Vec<DeploymentRow>,
    pub credentials: Vec<CredentialRow>,
    pub projects: Vec<ProjectRow>,
    pub tags: Vec<TagRow>,
    /// Grants whose grantee belongs to this organization, including grants of gateway-wide
    /// model groups (§6.3 "已授权给调用方").
    pub grants: Vec<GrantRow>,
    pub mcp: McpConfig,
    pub guardrails: GuardrailConfigs,
    pub policies: PolicyConfigs,
    pub router_profiles: Vec<RouterProfileRow>,
}

/// Every scope, read in one consistent snapshot together with its revision vector.
#[derive(Debug, Clone, PartialEq)]
pub struct ConfigSnapshotData {
    pub revisions: RevisionVector,
    pub global: GlobalConfig,
    pub orgs: BTreeMap<OrgId, OrgConfig>,
}

/// The requested scopes of one consistent snapshot; `revisions` always covers every scope.
/// An organization mapped to `None` no longer exists (deleted).
#[derive(Debug, Clone, PartialEq)]
pub struct PartialSnapshotData {
    pub revisions: RevisionVector,
    pub global: Option<GlobalConfig>,
    pub orgs: BTreeMap<OrgId, Option<OrgConfig>>,
}

/// What a subscription yields: a committed change, or the loss of the subscription.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SubscriptionEvent {
    Notification(ConfigNotification),
    /// A committed end-user change (`litellm_end_users`, R5): evicts one EndUser cache entry and
    /// never reloads the configuration.
    EndUser(EndUserNotification),
    /// The subscription is dead (connection lost or an unreadable payload arrived); the caller
    /// must reload everything and subscribe again.
    Lost,
}

/// Failure to subscribe to or read a configuration snapshot.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum SnapshotError {
    #[error("database error: {0}")]
    Db(String),
    /// A stored row cannot be turned into its domain type.
    #[error("cannot decode {table} row {id}: {reason}")]
    Decode {
        table: &'static str,
        id: String,
        reason: String,
    },
    #[error("cannot subscribe to configuration changes: {0}")]
    Subscribe(String),
}

impl From<CatalogStoreError> for SnapshotError {
    fn from(e: CatalogStoreError) -> SnapshotError {
        match e {
            CatalogStoreError::Db(m) => SnapshotError::Db(m),
            other => SnapshotError::Decode {
                table: "catalog_versions",
                id: "active".to_owned(),
                reason: other.to_string(),
            },
        }
    }
}

/// A live stream of configuration change notifications.
pub trait ConfigSubscription: Send {
    /// The next event; after `Lost` the subscription is dead and keeps returning `Lost`.
    ///
    /// Cancel-safe: callers poll it inside `select!`, so dropping the future must not lose or
    /// corrupt an event.
    fn next(&mut self) -> impl Future<Output = SubscriptionEvent> + Send;
}

/// Consistent reads of persisted configuration plus change subscription.
pub trait SnapshotSource: Send + Sync {
    type Subscription: ConfigSubscription;

    /// Starts listening; changes committed after this returns are delivered.
    fn subscribe(&self) -> impl Future<Output = Result<Self::Subscription, SnapshotError>> + Send;

    /// Reads every scope and the revision vector in one snapshot.
    fn load_full(&self) -> impl Future<Output = Result<ConfigSnapshotData, SnapshotError>> + Send;

    /// Reads the given scopes and the full revision vector in one snapshot.
    fn load_scopes(
        &self,
        scopes: &BTreeSet<ConfigScope>,
    ) -> impl Future<Output = Result<PartialSnapshotData, SnapshotError>> + Send;

    /// Reads only the revision vector.
    fn read_revisions(&self) -> impl Future<Output = Result<RevisionVector, SnapshotError>> + Send;
}

/// Everything a seed file declares, already validated and sealed. Every entity is
/// gateway-wide: credentials carry `ConfigScope::Global` and no owner user, model groups and
/// deployments have no `owner_org`.
#[derive(Debug, Clone, PartialEq)]
pub struct SeedRows {
    pub credentials: Vec<NewCredential>,
    pub model_groups: Vec<ModelGroupRow>,
    pub deployments: Vec<DeploymentRow>,
}

/// What [`SeedRepo::import_once`] did.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SeedOutcome {
    /// The database was empty of imports; every row was written.
    Imported,
    /// A seed with the same hash was imported before; nothing was written.
    AlreadyImported,
    /// A seed with a different hash was imported before (`existing`); the database is the
    /// source of truth and nothing was written.
    IgnoredDbInitialized { existing: String },
}

/// Why a seed import failed; nothing was written. No variant carries payload bytes.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum SeedRepoError {
    /// A credential is not sealed under the active KEK of `kek_state` (D42).
    #[error("seed credential is not sealed under the active kek")]
    StaleKek,
    /// A row of the same owner and name already exists although no seed was imported.
    #[error("seed {kind} `{name}` already exists in the database")]
    NameConflict { kind: &'static str, name: String },
    #[error("database error: {0}")]
    Db(String),
}

/// One-time import of a seed file.
pub trait SeedRepo: Send + Sync {
    /// In one transaction under the `seed_import` advisory lock: returns `AlreadyImported` or
    /// `IgnoredDbInitialized` when `seed_imports` has a row, otherwise writes every row of
    /// `rows`, records `sha256` and `instance`, and bumps the global revision once. Credentials
    /// are accepted under the same active-KEK rule as [`CredentialRepo::insert`] (D42).
    ///
    /// [`CredentialRepo::insert`]: crate::credentials::CredentialRepo::insert
    fn import_once(
        &self,
        sha256: &str,
        instance: InstanceId,
        rows: &SeedRows,
    ) -> impl Future<Output = Result<SeedOutcome, SeedRepoError>> + Send;
}
