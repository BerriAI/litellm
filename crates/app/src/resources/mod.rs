//! Managed resources (design §8.18.7): files, vector stores, containers and the rest that the
//! gateway keeps one id for while a provider holds one copy per target deployment.
//!
//! Ownership is judged on the row read from the database, never on what the request says. The
//! provider ids stay sealed under the team data key and are opened only into the
//! [`ResourceRefSet`] of a request that was authorized to use them.

pub mod files;
pub mod misc;
pub mod reconcile;
mod rewrite;
mod service;
pub mod storage_meter;
pub mod vector_store_admin;
pub mod vector_store_api;
pub mod vector_stores;

use std::sync::Arc;
use std::time::Duration;

use futures_util::future::BoxFuture;
use litellm_domain::ids::{DeploymentId, OrgId, TeamId};
use litellm_domain::managed::ManagedId;
use litellm_domain::managed::placement::binding_allows;
use litellm_domain::state::managed_resource::BindingState;
use litellm_ports::config::DeploymentRow;
use litellm_ports::provider::{Created, DeleteOutcome, ProviderResourceRef, UpstreamError};
use litellm_ports::resources::{Finish, ResourceStoreError};
use litellm_ports::secrets::{Envelope, TeamDekRepo};
use ulid::Ulid;
use zeroize::Zeroizing;

use crate::error::AppError;
use crate::secrets::{SealError, TeamSealer};
pub use reconcile::{DeletionProgress, ManagedResourceReconcile, ReconcileReport};
pub use rewrite::{IdRewriter, RewriteError};
pub(crate) use service::owner_of;
pub use service::{Activation, CreateSpec, ManagedResourceService, Provisioned};

/// Settings of the managed-resource feature.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ResourcesConfig {
    /// How long a resolved reference is cached per `(team, id)` (design §8.18.7.1).
    pub cache_ttl: Duration,
    /// Time between compensation passes.
    pub reconcile_interval: Duration,
    /// How long a resource may stay `creating` before the compensation takes it over.
    pub creating_timeout: Duration,
    /// How long a `deleting` resource of a kind with no deleter on this instance waits before it
    /// is orphaned with an alert.
    pub no_deleter_timeout: Duration,
    /// Resources one compensation step reads.
    pub batch: u32,
}

impl Default for ResourcesConfig {
    fn default() -> ResourcesConfig {
        ResourcesConfig {
            cache_ttl: Duration::from_secs(30),
            reconcile_interval: Duration::from_secs(300),
            creating_timeout: Duration::from_secs(3600),
            no_deleter_timeout: Duration::from_secs(900),
            batch: 100,
        }
    }
}

/// The deployment a provider call of a managed resource is made on.
#[derive(Debug, Clone, Copy)]
pub struct BindingTarget<'a> {
    pub deployment: &'a DeploymentRow,
    /// The organization the resource belongs to; the deployment's credentials resolve for it.
    pub org: OrgId,
}

/// The provider calls of one kind of managed resource (files, vector stores, ...), per
/// deployment. An implementation holds the adapters and the credentials it needs.
pub trait ResourceEndpoint: Send + Sync {
    type Create: Send + Sync;
    type Update: Send + Sync;
    type View: Send + Sync;

    /// The persisted `kind`.
    const KIND: &'static str;
    /// The lower-case prefix of the gateway ids of the kind (`file` in `file-lgw_<ULID>`).
    const PREFIX: &'static str;

    /// The deployments of the placement a creation goes to. The default is all of them; a kind
    /// that lives on one deployment narrows the list.
    fn select_targets(
        &self,
        targets: Vec<DeploymentRow>,
        _req: &Self::Create,
    ) -> Vec<DeploymentRow> {
        targets
    }

    /// The bytes the owner of the creation may hold in resources of this kind, the new one
    /// included (`CreateSpec.bytes` is what the creation reserves); `None` for a kind without a
    /// quota.
    fn byte_quota(&self, _req: &Self::Create) -> Option<u64> {
        None
    }

    /// What the creation turned out to be once every provider call has ended, committed with the
    /// activation; `None` for a kind that records nothing of the sort, an error when the
    /// creation cannot be taken as complete.
    fn finish(&self, _req: &Self::Create) -> Result<Option<Finish>, AppError> {
        Ok(None)
    }

    fn create_on<'a>(
        &'a self,
        target: &'a BindingTarget<'a>,
        req: &'a Self::Create,
    ) -> BoxFuture<'a, Result<Created<Self::View>, UpstreamError>>;

    fn get_on<'a>(
        &'a self,
        target: &'a BindingTarget<'a>,
        provider: &'a ProviderResourceRef,
    ) -> BoxFuture<'a, Result<Self::View, UpstreamError>>;

    fn update_on<'a>(
        &'a self,
        target: &'a BindingTarget<'a>,
        provider: &'a ProviderResourceRef,
        req: &'a Self::Update,
    ) -> BoxFuture<'a, Result<Self::View, UpstreamError>>;

    fn delete_on<'a>(
        &'a self,
        target: &'a BindingTarget<'a>,
        provider: &'a ProviderResourceRef,
    ) -> BoxFuture<'a, Result<DeleteOutcome, UpstreamError>>;
}

/// The deletion of a binding with the kind left out, what the compensation holds per kind.
pub trait BindingDeleter: Send + Sync {
    fn delete_binding<'a>(
        &'a self,
        target: &'a BindingTarget<'a>,
        provider: &'a ProviderResourceRef,
    ) -> BoxFuture<'a, Result<DeleteOutcome, UpstreamError>>;
}

impl<E: ResourceEndpoint> BindingDeleter for E {
    fn delete_binding<'a>(
        &'a self,
        target: &'a BindingTarget<'a>,
        provider: &'a ProviderResourceRef,
    ) -> BoxFuture<'a, Result<DeleteOutcome, UpstreamError>> {
        self.delete_on(target, provider)
    }
}

/// The deleters of the kinds this instance serves.
#[derive(Clone, Default)]
pub struct Deleters(Vec<(&'static str, Arc<dyn BindingDeleter>)>);

impl Deleters {
    pub fn with<E: ResourceEndpoint + 'static>(mut self, endpoint: Arc<E>) -> Deleters {
        let deleter: Arc<dyn BindingDeleter> = endpoint;
        self.0.push((E::KIND, deleter));
        self
    }

    fn of(&self, kind: &str) -> Option<&Arc<dyn BindingDeleter>> {
        self.0
            .iter()
            .find(|(name, _)| *name == kind)
            .map(|(_, deleter)| deleter)
    }
}

/// Seals and opens the provider ids of bindings under the team data key.
pub trait BindingSealer: Send + Sync {
    fn seal<'a>(
        &'a self,
        team: TeamId,
        aad: &'a [u8],
        plain: &'a [u8],
    ) -> BoxFuture<'a, Result<Vec<u8>, SealError>>;

    fn open<'a>(
        &'a self,
        team: TeamId,
        aad: &'a [u8],
        sealed: &'a [u8],
    ) -> BoxFuture<'a, Result<Zeroizing<Vec<u8>>, SealError>>;
}

impl<E: Envelope, D: TeamDekRepo> BindingSealer for TeamSealer<E, D> {
    fn seal<'a>(
        &'a self,
        team: TeamId,
        aad: &'a [u8],
        plain: &'a [u8],
    ) -> BoxFuture<'a, Result<Vec<u8>, SealError>> {
        Box::pin(TeamSealer::seal(self, team, aad, plain))
    }

    fn open<'a>(
        &'a self,
        team: TeamId,
        aad: &'a [u8],
        sealed: &'a [u8],
    ) -> BoxFuture<'a, Result<Zeroizing<Vec<u8>>, SealError>> {
        Box::pin(TeamSealer::open(self, team, aad, sealed))
    }
}

/// One provider copy of a resource a request is authorized to use.
#[derive(Debug, Clone)]
pub struct ResolvedBinding {
    pub deployment: DeploymentId,
    pub state: BindingState,
    pub provider: Option<ProviderResourceRef>,
}

/// A resource the request references, with its bindings.
#[derive(Debug, Clone)]
pub struct ResolvedRef {
    pub id: ManagedId,
    /// The id the billing ledger knows the resource by.
    pub internal_id: Ulid,
    pub kind: String,
    pub bindings: Vec<ResolvedBinding>,
}

/// The resources a request references, all authorized for its caller (§8.18.7.3). It rides with
/// the frozen request, so every attempt and fallback judges deployments against the same set.
#[derive(Debug, Clone, Default)]
pub struct ResourceRefSet {
    refs: Vec<ResolvedRef>,
}

impl ResourceRefSet {
    pub fn new(refs: Vec<ResolvedRef>) -> ResourceRefSet {
        ResourceRefSet { refs }
    }

    pub fn is_empty(&self) -> bool {
        self.refs.is_empty()
    }

    pub fn refs(&self) -> &[ResolvedRef] {
        &self.refs
    }

    /// Router filter ④: whether every referenced resource has an `active` binding on
    /// `deployment`. A deployment without a binding row, or with any other state, is refused.
    pub fn allows(&self, deployment: DeploymentId) -> bool {
        self.refs.iter().all(|resource| {
            let states: Vec<(DeploymentId, BindingState)> = resource
                .bindings
                .iter()
                .map(|binding| (binding.deployment, binding.state))
                .collect();
            binding_allows(&states, deployment)
        })
    }

    /// The id translation of a request served by `deployment`.
    pub fn rewriter_for(&self, deployment: DeploymentId) -> IdRewriter {
        IdRewriter::new(self.refs.iter().filter_map(|resource| {
            let binding = resource
                .bindings
                .iter()
                .find(|b| b.deployment == deployment && b.state == BindingState::Active)?;
            let provider = binding.provider.clone()?;
            Some((resource.id.clone(), provider))
        }))
    }
}

/// What a failed store call becomes.
pub(crate) fn store_error(error: ResourceStoreError) -> AppError {
    match error {
        ResourceStoreError::Db(detail) => {
            tracing::error!(event = "resource_store_unavailable", %detail);
            AppError::Admission(crate::admission::AdmissionFailure::PersistenceUnavailable)
        }
        ResourceStoreError::Duplicate => AppError::InvalidRequest {
            reason: "the file is already attached to the vector store".to_owned(),
        },
        ResourceStoreError::Corrupt(detail) => {
            tracing::error!(event = "resource_data_unreadable", %detail);
            AppError::Internal("stored resource data is unreadable")
        }
    }
}

pub(crate) fn seal_error(error: SealError) -> AppError {
    tracing::error!(event = "resource_seal_failed", %error);
    AppError::Internal("a resource reference could not be sealed")
}

/// The data the kept lines of a batch input file are sealed to: the file alone.
pub(crate) fn batch_input_aad(id: &ManagedId) -> Vec<u8> {
    format!("{id}:batch-input").into_bytes()
}

/// The data a provider id is sealed to: the resource and the deployment it lives on.
pub(crate) fn binding_aad(id: &ManagedId, deployment: DeploymentId) -> Vec<u8> {
    format!("{id}:{deployment}").into_bytes()
}

/// The data the provider id of a lost copy is sealed to: distinct from a binding's, so neither
/// ciphertext opens as the other.
pub(crate) fn lost_copy_aad(id: &ManagedId, deployment: DeploymentId) -> Vec<u8> {
    format!("{id}:{deployment}:lost-copy").into_bytes()
}
