//! Contracts of the model, deployment, credential and routing management use cases (design
//! §8.11.4, §8.23.18; plan P10 Tasks 16 and 18).

use std::future::Future;

use futures_util::future::BoxFuture;
use litellm_domain::admission::models::ModelGroupKind;
use litellm_domain::admission::models::WildcardPolicy;
use litellm_domain::admission::priority::GroupAdmission;
use litellm_domain::cache::CachePolicy;
use litellm_domain::credential::CredentialKind;
use litellm_domain::ids::{
    CredentialId, DeploymentId, ModelGroupId, OrgId, RouterProfileId, SubscriptionAccountId,
};
use litellm_domain::router::fallback::FallbackPolicy;
use litellm_domain::router::policy::RoutingPolicy;
use litellm_domain::usage::detail::EndpointFamily;
use litellm_util::secret::SecretValue;

use crate::config::DeploymentRow;
use crate::tenancy::AuditEntry;

/// A stored, non-deleted model group with every setting decoded into its domain type.
#[derive(Debug, Clone, PartialEq)]
pub struct GroupRecord {
    pub id: ModelGroupId,
    /// `None`: a global group, the platform's.
    pub owner_org: Option<OrgId>,
    pub name: String,
    pub aliases: Vec<String>,
    pub kind: ModelGroupKind,
    /// Set exactly for a smart router group; owned by the router profile resource, never changed
    /// here.
    pub router_profile_id: Option<RouterProfileId>,
    pub admission: GroupAdmission,
    pub routing: RoutingPolicy,
    pub cache: CachePolicy,
    /// `Some` exactly for a wildcard group.
    pub wildcard: Option<WildcardPolicy>,
    /// Whether the group is listed in the public hub.
    pub public: bool,
    pub version: u64,
}

/// A credential as an administrator sees it: no payload, no ciphertext, no key material.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CredentialMeta {
    pub id: CredentialId,
    pub owner_org: Option<OrgId>,
    pub name: String,
    pub kind: CredentialKind,
    pub allowed_provider: Option<String>,
    pub allowed_origins: Vec<String>,
    pub version: u64,
    pub created_at: jiff::Timestamp,
    pub updated_at: jiff::Timestamp,
}

/// What a credential permits a deployment that references it to do.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CredentialBinding {
    pub owner_org: Option<OrgId>,
    pub allowed_provider: Option<String>,
    pub allowed_origins: Vec<String>,
}

/// A live deployment that references a credential.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeploymentRef {
    pub deployment: DeploymentId,
    pub group: ModelGroupId,
    pub owner_org: Option<OrgId>,
}

/// The rows a list may return, decided by the caller's grants and applied in SQL.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ListScope {
    /// Every row, global ones included.
    All,
    /// The private rows of these organizations.
    Orgs(Vec<OrgId>),
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum ModelRepoError {
    #[error("not found")]
    NotFound,
    /// The row is no longer at the version the caller read.
    #[error("version conflict")]
    VersionConflict,
    /// Another group of the same owner already uses the name.
    #[error("the name is already used")]
    NameTaken,
    /// A stored value violates a constraint of the table.
    #[error("the value violates a constraint")]
    Invalid,
    /// A stored document does not decode into its domain type.
    #[error("a stored document is not valid: {0}")]
    Corrupt(String),
    #[error("database error: {0}")]
    Persistence(String),
}

/// Model groups and deployments. Every write bumps the configuration revision of the owning scope
/// and records its audit row in the same transaction.
pub trait ModelAdminRepo: Send + Sync {
    fn group(
        &self,
        id: ModelGroupId,
    ) -> impl Future<Output = Result<Option<GroupRecord>, ModelRepoError>> + Send;

    /// Live groups of `scope` ordered by id, after `after`.
    fn groups(
        &self,
        scope: &ListScope,
        after: Option<ModelGroupId>,
        limit: u32,
    ) -> impl Future<Output = Result<Vec<GroupRecord>, ModelRepoError>> + Send;

    /// The live group of `owner` whose name or alias is `name`.
    fn group_by_name(
        &self,
        owner: Option<OrgId>,
        name: &str,
    ) -> impl Future<Output = Result<Option<ModelGroupId>, ModelRepoError>> + Send;

    /// The live wildcard groups of `owner`: id and pattern.
    fn wildcard_names(
        &self,
        owner: Option<OrgId>,
    ) -> impl Future<Output = Result<Vec<(ModelGroupId, String)>, ModelRepoError>> + Send;

    /// The chains of every live group with its owner: the fallback graph as stored.
    fn fallback_chains(
        &self,
    ) -> impl Future<
        Output = Result<Vec<(ModelGroupId, Option<OrgId>, FallbackPolicy)>, ModelRepoError>,
    > + Send;

    /// Whether a live group of `owner` other than `except` already has one of `names` as its name
    /// or alias, or one of its aliases equals one of `names`.
    fn name_taken(
        &self,
        owner: Option<OrgId>,
        names: &[String],
        except: Option<ModelGroupId>,
    ) -> impl Future<Output = Result<bool, ModelRepoError>> + Send;

    /// Live groups whose fallback chains name `group`.
    fn fallback_referrers(
        &self,
        group: ModelGroupId,
    ) -> impl Future<Output = Result<Vec<ModelGroupId>, ModelRepoError>> + Send;

    /// Whether the global `group` is granted to `org`, to the organization itself or to one of its
    /// teams or projects.
    fn granted_to(
        &self,
        group: ModelGroupId,
        org: OrgId,
    ) -> impl Future<Output = Result<bool, ModelRepoError>> + Send;

    fn insert_group(
        &self,
        audit: &AuditEntry,
        group: &GroupRecord,
    ) -> impl Future<Output = Result<(), ModelRepoError>> + Send;

    /// Replaces the settings of `group.id` if it is still at `expected_version`; `action` is the
    /// audit action. Returns the new version.
    fn update_group(
        &self,
        audit: &AuditEntry,
        group: &GroupRecord,
        expected_version: u64,
        action: &'static str,
    ) -> impl Future<Output = Result<u64, ModelRepoError>> + Send;

    fn deployment(
        &self,
        id: DeploymentId,
    ) -> impl Future<Output = Result<Option<DeploymentRow>, ModelRepoError>> + Send;

    fn deployments(
        &self,
        scope: &ListScope,
        group: Option<ModelGroupId>,
        after: Option<DeploymentId>,
        limit: u32,
    ) -> impl Future<Output = Result<Vec<DeploymentRow>, ModelRepoError>> + Send;

    fn insert_deployment(
        &self,
        audit: &AuditEntry,
        deployment: &DeploymentRow,
    ) -> impl Future<Output = Result<(), ModelRepoError>> + Send;

    fn update_deployment(
        &self,
        audit: &AuditEntry,
        deployment: &DeploymentRow,
        expected_version: u64,
        action: &'static str,
    ) -> impl Future<Output = Result<u64, ModelRepoError>> + Send;

    /// Soft-deletes the deployment if it is still at `expected_version`.
    fn delete_deployment(
        &self,
        audit: &AuditEntry,
        id: DeploymentId,
        expected_version: u64,
    ) -> impl Future<Output = Result<(), ModelRepoError>> + Send;

    fn credential_binding(
        &self,
        id: CredentialId,
    ) -> impl Future<Output = Result<Option<CredentialBinding>, ModelRepoError>> + Send;

    /// The owner of a live subscription account: `None` when there is no such account,
    /// `Some(None)` for a gateway-wide one.
    fn subscription_account_owner(
        &self,
        id: SubscriptionAccountId,
    ) -> impl Future<Output = Result<Option<Option<OrgId>>, ModelRepoError>> + Send;
}

/// Credential metadata for the management API; the payload is never read here.
pub trait CredentialAdminRepo: Send + Sync {
    fn credential(
        &self,
        id: CredentialId,
    ) -> impl Future<Output = Result<Option<CredentialMeta>, ModelRepoError>> + Send;

    fn credentials(
        &self,
        scope: &ListScope,
        after: Option<CredentialId>,
        limit: u32,
    ) -> impl Future<Output = Result<Vec<CredentialMeta>, ModelRepoError>> + Send;

    /// Renames the credential if it is still at `expected_version`; returns the new version.
    fn rename(
        &self,
        audit: &AuditEntry,
        id: CredentialId,
        expected_version: u64,
        name: &str,
    ) -> impl Future<Output = Result<u64, ModelRepoError>> + Send;

    /// The live deployments that reference `id`, of the organizations in `scope`.
    fn usage(
        &self,
        id: CredentialId,
        scope: &ListScope,
    ) -> impl Future<Output = Result<Vec<DeploymentRef>, ModelRepoError>> + Send;
}

/// Whether the price catalog, with the price overrides laid over it, prices the metered units a
/// model has on an endpoint family: the admission rule that every extra endpoint of a deployment
/// is priced reads it. `owner` is the organization a private deployment belongs to, whose own
/// overrides count for it; `None` for a gateway-wide deployment.
pub trait ModelPrices: Send + Sync {
    fn priced(
        &self,
        owner: Option<OrgId>,
        provider: &str,
        model: &str,
        family: EndpointFamily,
    ) -> bool;
}

impl<F: Fn(Option<OrgId>, &str, &str, EndpointFamily) -> bool + Send + Sync> ModelPrices for F {
    fn priced(
        &self,
        owner: Option<OrgId>,
        provider: &str,
        model: &str,
        family: EndpointFamily,
    ) -> bool {
        self(owner, provider, model, family)
    }
}

/// The result of one connection check.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProbeSummary {
    /// The destination answered; a redirect or an error status is an answer and not followed.
    pub reachable: bool,
    pub status: Option<u16>,
    pub latency_ms: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum ProbeError {
    /// The destination is refused by the outbound policy.
    #[error("the destination is refused by the outbound policy")]
    Refused,
    #[error("the destination could not be reached")]
    Unreachable,
    #[error("the destination did not answer in time")]
    Timeout,
    #[error("the deployment has no address to check")]
    NoAddress,
}

/// Checks that a deployment can be reached. `draft_credential` is the secret of a deployment that
/// is not saved yet; a saved deployment's own credential is resolved by the implementation.
pub trait DeploymentProbe: Send + Sync {
    fn probe(
        &self,
        deployment: &DeploymentRow,
        draft_credential: Option<&SecretValue>,
    ) -> BoxFuture<'_, Result<ProbeSummary, ProbeError>>;
}

/// One provider the gateway serves, with the names that stand for it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProviderEntry {
    pub id: String,
    pub aliases: Vec<String>,
}

/// What the management API knows of the adapters: which provider a name stands for, how many
/// embedding inputs one call takes and whether it serves video jobs.
pub trait ProviderDirectory: Send + Sync {
    /// The provider id `name` is, or is an alias of; `None` for a name no adapter answers to.
    fn canonical(&self, name: &str) -> Option<String>;

    /// The most embedding inputs the adapter takes in one call to `deployment`.
    fn adapter_max_batch(&self, deployment: &DeploymentRow) -> Option<u32>;

    /// Whether the adapter of `deployment` serves video jobs.
    fn serves_video(&self, deployment: &DeploymentRow) -> bool;

    /// Every provider with its aliases, ordered by id.
    fn providers(&self) -> Vec<ProviderEntry>;
}

/// The live global model groups: what the global routing defaults may name.
pub trait GlobalGroups: Send + Sync {
    fn ids(
        &self,
    ) -> BoxFuture<'_, Result<std::collections::BTreeSet<ModelGroupId>, ModelRepoError>>;
}

/// What the price catalog says of a model, as the legacy `/v2/model/info` listed it: the text
/// token rates (decimal strings, per token) and the capabilities.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ModelInfo {
    pub mode: Option<String>,
    pub input_cost_per_token: Option<String>,
    pub output_cost_per_token: Option<String>,
    pub max_input_tokens: Option<u64>,
    pub max_output_tokens: Option<u64>,
    pub supports: Vec<String>,
    pub deprecation_date: Option<String>,
}

/// The catalog entry of an upstream model, with the price overrides laid over it: those of the
/// gateway, and those of `owner` for an organization's private deployment.
pub trait ModelInfoSource: Send + Sync {
    fn info(&self, owner: Option<OrgId>, provider: &str, model: &str) -> Option<ModelInfo>;
}

impl<F: Fn(Option<OrgId>, &str, &str) -> Option<ModelInfo> + Send + Sync> ModelInfoSource for F {
    fn info(&self, owner: Option<OrgId>, provider: &str, model: &str) -> Option<ModelInfo> {
        self(owner, provider, model)
    }
}

/// The latest health probe of a public model group.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PublicGroupHealth {
    pub status: String,
    pub checked_at: jiff::Timestamp,
}

/// A global model group an administrator marked public: its name, the providers of its enabled
/// deployments and the latest probe result of any of them. Nothing of a deployment's endpoint,
/// credential, price or limits is part of it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PublicModelGroup {
    pub name: String,
    pub providers: Vec<String>,
    /// `(provider, upstream model)` of the enabled deployments, distinct: what the catalog is asked
    /// about to derive a group's modes and features. Never part of a reply.
    pub upstream: Vec<(String, String)>,
    pub health: Option<PublicGroupHealth>,
}

/// The public catalog's source: only live, global (no owner organization) groups with the public
/// flag, ordered by name.
pub trait PublicModelGroups: Send + Sync {
    fn list(&self) -> impl Future<Output = Result<Vec<PublicModelGroup>, ModelRepoError>> + Send;
}

/// A global agent an administrator marked public: its id, its stored card and the card's version.
/// The backend address, credential, headers and price are not part of it.
#[derive(Debug, Clone, PartialEq)]
pub struct PublicAgent {
    pub id: litellm_domain::ids::AgentId,
    pub card: serde_json::Value,
    pub card_version: litellm_domain::platform::agent::record::CardVersion,
}

/// The public agent catalog's source: live, enabled, global (no owner organization) agents with
/// the public flag that are not identity managed, ordered by name.
pub trait PublicAgents: Send + Sync {
    fn list(&self) -> impl Future<Output = Result<Vec<PublicAgent>, ModelRepoError>> + Send;
}

/// The versions the public cost map is built from: the active price catalog version and the
/// revision of the newest override version. The table only changes when one of them does.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CostMapVersions {
    pub catalog: String,
    pub overrides: i64,
}

/// The documents the versions name, read together.
#[derive(Debug, Clone)]
pub struct CostMapDocuments {
    pub versions: CostMapVersions,
    pub catalog: serde_json::Value,
    /// The gateway-wide entries (`model -> price fields`) only.
    pub global_overrides: serde_json::Map<String, serde_json::Value>,
}

/// What the public cost map is made of: the active price catalog document and the gateway-wide
/// price overrides. An organization's own overrides are not readable through it.
pub trait PublicCostMapSource: Send + Sync {
    /// The versions in force, read without the documents; `None` while no catalog is active.
    fn versions(
        &self,
    ) -> impl Future<Output = Result<Option<CostMapVersions>, ModelRepoError>> + Send;

    /// The active price catalog and the newest global overrides, with the versions each was read
    /// at; `None` while no catalog is active.
    fn documents(
        &self,
    ) -> impl Future<Output = Result<Option<CostMapDocuments>, ModelRepoError>> + Send;
}

/// A remote document that could not be fetched.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("remote document: {0}")]
pub struct RemoteDocumentError(pub String);

/// One configured remote document (an RSS feed, a preset catalog), fetched through the outbound
/// URL policy with a time and size bound.
pub trait RemoteDocument: Send + Sync {
    fn fetch(&self) -> impl Future<Output = Result<Vec<u8>, RemoteDocumentError>> + Send;
}
