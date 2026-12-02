//! Managed resources (design §8.18.7): rows, bindings and the repository both the services and
//! the compensation task go through. Provider resource ids cross this port only as bytes the
//! application layer sealed under the team data key.

use futures_util::future::BoxFuture;
use jiff::Timestamp;
use litellm_domain::admin::VisibleScope;
use litellm_domain::ids::{ApiKeyId, DeploymentId, ModelGroupId, TeamId};
use litellm_domain::jobs::bounds::GroupBound;
use litellm_domain::managed::ManagedId;
use litellm_domain::responses::Owner;
use litellm_domain::state::managed_resource::{BindingState, MinBindings, ResourceState};
use serde_json::Value;
use ulid::Ulid;

use crate::responses::SealedBytes;

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum ResourceStoreError {
    #[error("resource storage failed: {0}")]
    Db(String),
    #[error("stored resource data is unreadable: {0}")]
    Corrupt(String),
    /// A vector store file of the same file is already attached to the store.
    #[error("the file is already attached to the vector store")]
    Duplicate,
}

/// A resource as it is created: `creating`, version 1, no bindings yet.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NewResource {
    pub id: ManagedId,
    pub internal_id: Ulid,
    pub kind: String,
    pub parent: Option<ManagedId>,
    pub owner: Owner,
    pub key: ApiKeyId,
    pub placement: Vec<ModelGroupId>,
    pub min: MinBindings,
    pub required: u32,
    pub purpose: Option<String>,
    pub metadata: Value,
    pub bytes: Option<u64>,
    pub expires_at: Option<Timestamp>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResourceRow {
    pub id: ManagedId,
    pub internal_id: Ulid,
    pub kind: String,
    pub parent: Option<ManagedId>,
    pub owner: Owner,
    pub key: ApiKeyId,
    pub state: ResourceState,
    pub placement: Vec<ModelGroupId>,
    pub min: MinBindings,
    pub required: u32,
    pub purpose: Option<String>,
    pub metadata: Value,
    pub bytes: Option<u64>,
    pub created_at: Timestamp,
    pub expires_at: Option<Timestamp>,
    pub deleted_at: Option<Timestamp>,
    pub version: u64,
}

/// One provider copy of a resource, written once the provider answered (or failed).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NewBinding {
    pub resource: ManagedId,
    pub deployment: DeploymentId,
    pub provider_ref: SealedBytes,
    pub state: BindingState,
    pub last_error: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BindingRow {
    pub resource: ManagedId,
    pub deployment: DeploymentId,
    pub provider_ref: SealedBytes,
    pub state: BindingState,
    pub attempts: u32,
    pub last_error: Option<String>,
    pub updated_at: Timestamp,
}

/// The gateway-side fields a client may change.
#[derive(Debug, Clone, PartialEq)]
pub struct MetadataPatch {
    pub metadata: Option<Value>,
    pub expires_at: Option<Option<Timestamp>>,
}

/// What an upload turned out to be, committed with the activation of its resource: the bytes the
/// file really has and, for a batch input file, the bounds of its lines.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Finish {
    pub bytes: u64,
    pub bounds: Vec<GroupBound>,
}

pub trait ResourceRepo: Send + Sync {
    fn insert(&self, resource: NewResource) -> BoxFuture<'_, Result<(), ResourceStoreError>>;

    fn get<'a>(
        &'a self,
        id: &'a ManagedId,
    ) -> BoxFuture<'a, Result<Option<ResourceRow>, ResourceStoreError>>;

    /// The `creating` and `active` resources of `team` and `kind` after the cursor, oldest id
    /// first. The caller applies the visibility rule.
    fn list<'a>(
        &'a self,
        team: TeamId,
        kind: &'a str,
        after: Option<&'a ManagedId>,
        limit: u32,
    ) -> BoxFuture<'a, Result<Vec<ResourceRow>, ResourceStoreError>>;

    /// The `creating` and `active` resources of `kind` after the cursor, oldest id first, whose
    /// organization or team `scope` names (an administrator's listing). Only the platform,
    /// organization and team parts of the scope reach the SQL; a project or an own-objects part
    /// matches nothing here, so the result never exceeds the scope.
    fn list_in_scope<'a>(
        &'a self,
        scope: &'a VisibleScope,
        kind: &'a str,
        after: Option<&'a ManagedId>,
        limit: u32,
    ) -> BoxFuture<'a, Result<Vec<ResourceRow>, ResourceStoreError>>;

    /// The `creating` and `active` children of `parent` after the cursor, oldest id first.
    fn children<'a>(
        &'a self,
        parent: &'a ManagedId,
        after: Option<&'a ManagedId>,
        limit: u32,
    ) -> BoxFuture<'a, Result<Vec<ResourceRow>, ResourceStoreError>>;

    /// The `creating` or `active` child of `parent` whose metadata `file_id` is `file`.
    fn child_by_file<'a>(
        &'a self,
        parent: &'a ManagedId,
        file: &'a str,
    ) -> BoxFuture<'a, Result<Option<ResourceRow>, ResourceStoreError>>;

    /// The `active` resources of `kind` after the cursor, oldest id first, whatever their team.
    fn active_by_kind<'a>(
        &'a self,
        kind: &'a str,
        after: Option<&'a ManagedId>,
        limit: u32,
    ) -> BoxFuture<'a, Result<Vec<ResourceRow>, ResourceStoreError>>;

    /// Records the binding, replacing the one of the same deployment; the attempt counter of an
    /// existing binding is kept.
    fn put_binding(&self, binding: NewBinding) -> BoxFuture<'_, Result<(), ResourceStoreError>>;

    /// Records the binding of a provider copy made after the resource became `active`. It is
    /// written only while the resource is `active` and the deployment has no binding or a
    /// `failed` one; false when the resource moved on or another writer bound the deployment
    /// first, in which case the caller owns a copy no binding names.
    fn adopt_binding(&self, binding: NewBinding)
    -> BoxFuture<'_, Result<bool, ResourceStoreError>>;

    fn bindings<'a>(
        &'a self,
        id: &'a ManagedId,
    ) -> BoxFuture<'a, Result<Vec<BindingRow>, ResourceStoreError>>;

    fn bindings_of<'a>(
        &'a self,
        ids: &'a [ManagedId],
    ) -> BoxFuture<'a, Result<Vec<BindingRow>, ResourceStoreError>>;

    /// Moves `id` from `from` to `to` when its version is `version`, false otherwise. Entering
    /// `deleting` stamps `deleted_at`, turns the active bindings into `deleting` ones and drops
    /// the bindings that never held a provider copy; entering `deleted` stamps `deleted_at` when
    /// it is not set.
    fn transition<'a>(
        &'a self,
        id: &'a ManagedId,
        from: ResourceState,
        to: ResourceState,
        version: u64,
    ) -> BoxFuture<'a, Result<bool, ResourceStoreError>>;

    /// Applies the patch when the version still is `version`, false otherwise.
    fn patch<'a>(
        &'a self,
        id: &'a ManagedId,
        version: u64,
        patch: &'a MetadataPatch,
    ) -> BoxFuture<'a, Result<bool, ResourceStoreError>>;

    /// Takes the next deletion attempt of a binding that has made `seen` attempts: the
    /// attempt count it returns is the claim every later write of that attempt carries. `None`
    /// when another instance took it first.
    fn claim_binding<'a>(
        &'a self,
        id: &'a ManagedId,
        deployment: DeploymentId,
        seen: u32,
    ) -> BoxFuture<'a, Result<Option<u32>, ResourceStoreError>>;

    /// Ends the attempt `claimed` of a `deleting` binding: false when a newer attempt took over.
    fn finish_binding<'a>(
        &'a self,
        id: &'a ManagedId,
        deployment: DeploymentId,
        claimed: u32,
        to: BindingState,
        last_error: Option<&'a str>,
    ) -> BoxFuture<'a, Result<bool, ResourceStoreError>>;

    /// `creating` resources created before `before`.
    fn stale_creating(
        &self,
        before: Timestamp,
        limit: u32,
    ) -> BoxFuture<'_, Result<Vec<ResourceRow>, ResourceStoreError>>;

    /// `active` resources whose `expires_at` is not after `now`.
    fn expired_active(
        &self,
        now: Timestamp,
        limit: u32,
    ) -> BoxFuture<'_, Result<Vec<ResourceRow>, ResourceStoreError>>;

    /// `deleting` and `orphaned` resources.
    fn pending_delete(
        &self,
        limit: u32,
    ) -> BoxFuture<'_, Result<Vec<ResourceRow>, ResourceStoreError>>;

    /// Inserts `resource` as `creating` when the owner's `creating` and `active` resources of
    /// the same kind, with `resource.bytes`, stay within `quota` bytes; false when they would
    /// not. The owner's inserts take one lock, so concurrent uploads cannot overshoot, and a
    /// resource that leaves `creating` or `active` stops counting at once.
    fn insert_metered(
        &self,
        resource: NewResource,
        quota: u64,
    ) -> BoxFuture<'_, Result<bool, ResourceStoreError>>;

    /// As `transition`, and in the same transaction records the bytes the upload turned out to
    /// have and the batch input bounds it computed.
    fn transition_finished<'a>(
        &'a self,
        id: &'a ManagedId,
        from: ResourceState,
        to: ResourceState,
        version: u64,
        finish: &'a Finish,
    ) -> BoxFuture<'a, Result<bool, ResourceStoreError>>;

    /// The batch input bounds stored with the file `id`.
    fn bounds_of<'a>(
        &'a self,
        id: &'a ManagedId,
    ) -> BoxFuture<'a, Result<Vec<GroupBound>, ResourceStoreError>>;

    /// Keeps the sealed lines of the batch input file `id`, once.
    fn put_batch_input<'a>(
        &'a self,
        id: &'a ManagedId,
        lines: SealedBytes,
    ) -> BoxFuture<'a, Result<(), ResourceStoreError>>;

    /// The sealed lines kept for the batch input file `id`; `None` when none were kept or the
    /// file is being deleted.
    fn batch_input_of<'a>(
        &'a self,
        id: &'a ManagedId,
    ) -> BoxFuture<'a, Result<Option<SealedBytes>, ResourceStoreError>>;

    /// The bytes the owner's `creating` and `active` resources of `kind` hold.
    fn stored_bytes<'a>(
        &'a self,
        owner: &'a Owner,
        kind: &'a str,
    ) -> BoxFuture<'a, Result<u64, ResourceStoreError>>;
}
