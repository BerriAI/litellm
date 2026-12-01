//! Pipeline plugin contract (design §8.6, §6.6).
//!
//! Plugins only see the views defined here and never the live call state. `pre_call` receives a
//! working copy of the context, so the chain, not the plugin, decides whether a change is
//! acceptable.

use std::collections::BTreeMap;

use bytes::Bytes;
use futures_util::FutureExt;
use futures_util::future::BoxFuture;
use litellm_domain::guardrails::block::GuardrailBlocked;
use litellm_domain::guardrails::failure::GuardrailUnavailable;
use litellm_domain::ids::{ApiKeyId, GuardrailId, OrgId, TeamId};
use litellm_domain::platform::policy::block::PipelineBlocked;
use litellm_domain::usage::GuardrailUnitName;

/// Which pipeline hooks a plugin subscribes to.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct HookSet {
    pub pre_call: bool,
    pub during_call: bool,
    pub post_call: bool,
    pub on_stream_chunk: bool,
}

/// Authenticated caller as visible to plugins.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PrincipalSummary {
    pub key_id: ApiKeyId,
    pub team_id: Option<TeamId>,
    pub org_id: Option<OrgId>,
}

/// The call as visible to plugins. `principal`, `group`, `model` and `tags` determine
/// authorization, so a plugin cannot change them without a new authorization round. A change
/// to `request` (history, parameters) is reported to the caller, which recomputes the
/// admission bound before the call continues.
#[derive(Debug, Clone, PartialEq)]
pub struct CallContextView {
    pub principal: PrincipalSummary,
    pub group: String,
    pub model: String,
    pub tags: Vec<String>,
    pub request: serde_json::Value,
}

impl CallContextView {
    /// Whether `other` differs in any field that authorization or admission depends on.
    pub fn authorization_differs(&self, other: &CallContextView) -> bool {
        self.principal != other.principal
            || self.group != other.group
            || self.model != other.model
            || self.tags != other.tags
    }
}

/// A complete (non-streaming) response about to be sent.
#[derive(Debug, Clone, PartialEq)]
pub struct ResponseView {
    pub status: u16,
    pub body: serde_json::Value,
}

/// One stream chunk about to be sent.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChunkView {
    pub index: u64,
    pub data: Bytes,
}

/// A fail-closed guardrail that could not give a verdict.
#[derive(Debug, Clone, PartialEq)]
pub struct UnavailableDetail {
    pub guardrail: GuardrailId,
    pub cause: GuardrailUnavailable,
    pub retry_after: Option<std::time::Duration>,
}

/// A typed refusal the pipeline turns into its own error instead of a plain plugin rejection.
/// The payloads are boxed so a rejection stays small inside `AppError`.
#[derive(Debug, Clone, PartialEq)]
pub enum RejectDetail {
    GuardrailBlocked(Box<GuardrailBlocked>),
    GuardrailUnavailable(Box<UnavailableDetail>),
    /// A guardrail pipeline stopped the call without a refusal of a guardrail of its own.
    PipelineBlocked(Box<PipelineBlocked>),
}

/// What a plugin decided about the call.
#[derive(Debug, Clone, PartialEq)]
pub enum PluginAction {
    Continue,
    Reject {
        status: u16,
        code: String,
        message: String,
        detail: Option<RejectDetail>,
    },
    /// The plugin changed the view it was given.
    Modify,
}

/// How far a paid plugin's vendor got in one hook.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum VendorCall {
    NotCalled,
    Completed,
    Failed,
}

impl VendorCall {
    pub fn called(self) -> bool {
        !matches!(self, VendorCall::NotCalled)
    }
}

/// What a paid plugin's hook cost: the units the vendor reported and whether it was called.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PluginSettlement {
    pub units: BTreeMap<GuardrailUnitName, u64>,
    pub vendor: VendorCall,
}

/// What a plugin decided about the call and what it cost. `settlement` is `None` for a plugin
/// that costs nothing and `Some` from every hook of a paid one.
#[derive(Debug, Clone, PartialEq)]
pub struct PluginOutcome {
    pub action: PluginAction,
    pub settlement: Option<PluginSettlement>,
}

impl PluginOutcome {
    pub const CONTINUE: PluginOutcome = PluginOutcome {
        action: PluginAction::Continue,
        settlement: None,
    };

    pub const MODIFY: PluginOutcome = PluginOutcome {
        action: PluginAction::Modify,
        settlement: None,
    };

    pub fn reject(
        status: u16,
        code: String,
        message: String,
        detail: Option<RejectDetail>,
    ) -> PluginOutcome {
        PluginOutcome {
            action: PluginAction::Reject {
                status,
                code,
                message,
                detail,
            },
            settlement: None,
        }
    }

    pub fn settled(self, settlement: Option<PluginSettlement>) -> PluginOutcome {
        PluginOutcome { settlement, ..self }
    }
}

/// A plugin's own failure. Carries no detail, so nothing from the request can leak through it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum PluginError {
    #[error("plugin dependency unavailable")]
    Unavailable,
    #[error("plugin failed")]
    Internal,
}

pub type PluginResult = Result<PluginOutcome, PluginError>;

fn proceed<'a>() -> BoxFuture<'a, PluginResult> {
    std::future::ready(Ok(PluginOutcome::CONTINUE)).boxed()
}

/// A pipeline plugin. Every hook defaults to `Continue`; `hooks` declares which ones run.
pub trait Plugin: Send + Sync {
    fn id(&self) -> &str;

    fn hooks(&self) -> HookSet;

    fn pre_call<'a>(&'a self, _ctx: &'a mut CallContextView) -> BoxFuture<'a, PluginResult> {
        proceed()
    }

    /// Runs concurrently with the upstream request.
    fn during_call<'a>(&'a self, _ctx: &'a CallContextView) -> BoxFuture<'a, PluginResult> {
        proceed()
    }

    fn post_call<'a>(
        &'a self,
        _ctx: &'a CallContextView,
        _out: &'a mut ResponseView,
    ) -> BoxFuture<'a, PluginResult> {
        proceed()
    }

    fn on_stream_chunk<'a>(
        &'a self,
        _ctx: &'a CallContextView,
        _chunk: &'a mut ChunkView,
    ) -> BoxFuture<'a, PluginResult> {
        proceed()
    }
}

/// One configured plugin instance (the `plugins` table): which plugin runs, for whom, in which
/// order, with which parameters. Secrets are never parameters: a plugin that needs one names a
/// credential.
#[derive(Debug, Clone, PartialEq)]
pub struct PluginDraft {
    /// `None`: a gateway-wide plugin.
    pub owner_org: Option<litellm_domain::ids::OrgId>,
    pub kind: String,
    pub enabled: bool,
    pub position: u32,
    /// A JSON object.
    pub params: serde_json::Value,
    pub credential: Option<litellm_domain::ids::CredentialId>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct PluginRow {
    pub id: litellm_domain::ids::PluginId,
    pub version: u64,
    pub draft: PluginDraft,
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum PluginStoreError {
    /// No live plugin of that id.
    #[error("no such plugin")]
    NotFound,
    /// The plugin is at another version than the write expected.
    #[error("the plugin changed since it was read")]
    Conflict,
    /// The database refused the values (a check or foreign key).
    #[error("the plugin is not valid")]
    Invalid,
    #[error("plugin storage failed: {0}")]
    Db(String),
}

/// Which plugin instances a listing may return: every one, or those of these organizations.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PluginVisibility {
    All,
    Orgs(Vec<litellm_domain::ids::OrgId>),
}

/// Management reads and writes of plugin instances. Every write records its audit row and bumps
/// the owner scope's configuration revision in the same transaction.
pub trait PluginAdminRepo: Send + Sync {
    fn get(
        &self,
        id: litellm_domain::ids::PluginId,
    ) -> impl std::future::Future<Output = Result<PluginRow, PluginStoreError>> + Send;

    fn list(
        &self,
        visible: &PluginVisibility,
        after: Option<litellm_domain::ids::PluginId>,
        limit: u32,
    ) -> impl std::future::Future<Output = Result<Vec<PluginRow>, PluginStoreError>> + Send;

    fn create(
        &self,
        audit: &crate::tenancy::AuditEntry,
        id: litellm_domain::ids::PluginId,
        draft: &PluginDraft,
    ) -> impl std::future::Future<Output = Result<PluginRow, PluginStoreError>> + Send;

    /// Replaces the plugin while it is at `expected_version`; the owner never changes.
    fn update(
        &self,
        audit: &crate::tenancy::AuditEntry,
        id: litellm_domain::ids::PluginId,
        expected_version: u64,
        draft: &PluginDraft,
    ) -> impl std::future::Future<Output = Result<PluginRow, PluginStoreError>> + Send;

    /// Deletes the plugin and the consents given for it.
    fn delete(
        &self,
        audit: &crate::tenancy::AuditEntry,
        id: litellm_domain::ids::PluginId,
        expected_version: u64,
    ) -> impl std::future::Future<Output = Result<(), PluginStoreError>> + Send;

    /// The owner of a credential: `None` when there is no such credential, `Some(None)` for a
    /// gateway-wide one.
    fn credential_owner(
        &self,
        id: litellm_domain::ids::CredentialId,
    ) -> impl std::future::Future<
        Output = Result<Option<Option<litellm_domain::ids::OrgId>>, PluginStoreError>,
    > + Send;
}
