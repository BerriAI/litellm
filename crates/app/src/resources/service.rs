//! The managed-resource service: create with one binding per target deployment, ownership-checked
//! reads, delete that hides at once and compensates what fails, and the resolution of the
//! resources a request references.

use std::sync::Arc;

use futures_util::future::join_all;
use jiff::{SignedDuration, Timestamp};
use litellm_domain::authz::{Action, Decision, Subject, Target, authorize};
use litellm_domain::ids::{DeploymentId, ModelGroupId, TeamId};
use litellm_domain::managed::ManagedId;
use litellm_domain::managed::binding::backoff;
use litellm_domain::managed::ownership::{Reach, client_visible, reference_reach, visible};
use litellm_domain::managed::placement::{creation_event, required_bindings};
use litellm_domain::responses::{Access, Owner, Viewer};
use litellm_domain::state::managed_resource::{
    BindingState, MinBindings, ResourceEvent, ResourceState, transition,
};
use litellm_ports::clock::{Clock, IdGen};
use litellm_ports::config::DeploymentRow;
use litellm_ports::provider::{ProviderResourceRef, UpstreamError};
use litellm_ports::resources::{
    BindingRow, MetadataPatch, NewBinding, NewLostCopy, NewResource, ResourceRepo, ResourceRow,
};
use litellm_ports::responses::SealedBytes;
use moka::future::Cache;
use serde_json::Value;

use super::{
    BindingDeleter, BindingSealer, BindingTarget, Deleters, ResolvedBinding, ResolvedRef,
    ResourceEndpoint, ResourceRefSet, ResourcesConfig, batch_input_aad, binding_aad, lost_copy_aad,
    seal_error, store_error,
};
use crate::auth::Principal;
use crate::config::SnapshotHandle;
use crate::error::AppError;
use crate::responses::expand::viewer_of;
use crate::router::group_deployments;

/// When a created resource becomes usable.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Activation {
    /// As soon as enough bindings are active.
    Now,
    /// When the operation that prices the creation settles (`SettleEffect::ActivateResource`).
    OnSettle,
}

/// What a client chooses when it creates a resource.
#[derive(Debug, Clone)]
pub struct CreateSpec {
    pub groups: Vec<ModelGroupId>,
    pub min: MinBindings,
    pub purpose: Option<String>,
    pub metadata: Value,
    pub bytes: Option<u64>,
    pub expires_at: Option<Timestamp>,
    /// The gateway id of the parent resource (a vector store file's vector store).
    pub parent: Option<String>,
    pub activation: Activation,
}

/// A created resource with the view of the first provider that answered.
#[derive(Debug)]
pub struct Provisioned<V> {
    pub record: ResourceRow,
    pub view: V,
}

#[derive(Clone)]
struct Resolved {
    row: ResourceRow,
    bindings: Vec<ResolvedBinding>,
}

pub struct ManagedResourceService {
    pub(super) repo: Arc<dyn ResourceRepo>,
    pub(super) sealer: Arc<dyn BindingSealer>,
    pub(super) snapshot: SnapshotHandle,
    pub(super) clock: Arc<dyn Clock>,
    ids: Arc<dyn IdGen>,
    pub(super) deleters: Deleters,
    pub(super) cfg: ResourcesConfig,
    cache: Cache<(TeamId, ManagedId), Arc<Resolved>>,
}

impl ManagedResourceService {
    pub fn new(
        repo: Arc<dyn ResourceRepo>,
        sealer: Arc<dyn BindingSealer>,
        snapshot: SnapshotHandle,
        clock: Arc<dyn Clock>,
        ids: Arc<dyn IdGen>,
        deleters: Deleters,
        cfg: ResourcesConfig,
    ) -> ManagedResourceService {
        ManagedResourceService {
            repo,
            sealer,
            snapshot,
            clock,
            ids,
            deleters,
            cfg,
            cache: Cache::builder()
                .time_to_live(cfg.cache_ttl)
                .max_capacity(10_000)
                .build(),
        }
    }

    /// Drops the cached resolution of `id`, after a state change or its notification (§8.12).
    pub async fn evict(&self, team: TeamId, id: &ManagedId) {
        self.cache.invalidate(&(team, id.clone())).await;
    }

    /// Creates a resource of kind `E`: the row first, `creating`, then one provider copy per
    /// target deployment of the placement, then the state the bindings lead to. Below the minimum
    /// of bindings the resource goes to `deleting` and the copies that exist are deleted.
    pub async fn create<E: ResourceEndpoint>(
        &self,
        endpoint: &E,
        principal: &Principal,
        spec: CreateSpec,
        req: &E::Create,
    ) -> Result<Provisioned<E::View>, AppError> {
        let (owner, key) = owner_of(principal)?;
        let targets = endpoint.select_targets(self.targets(principal, &spec.groups)?, req);
        if targets.is_empty() {
            return Err(AppError::ModelNotFound);
        }
        let parent = match &spec.parent {
            Some(raw) => Some(
                self.usable(raw, &viewer_of(principal))
                    .await?
                    .row
                    .id
                    .clone(),
            ),
            None => None,
        };
        let required = required_bindings(targets.len(), spec.min);
        let id = ManagedId::generate(E::PREFIX, self.ids.ulid())
            .map_err(|_| AppError::Internal("a resource id could not be generated"))?;
        let new = NewResource {
            id: id.clone(),
            internal_id: self.ids.ulid(),
            kind: E::KIND.to_owned(),
            parent,
            owner,
            key,
            placement: spec.groups.clone(),
            min: spec.min,
            required: u32::try_from(required)
                .map_err(|_| AppError::Internal("too many deployments"))?,
            purpose: spec.purpose.clone(),
            metadata: spec.metadata.clone(),
            bytes: spec.bytes,
            expires_at: spec.expires_at,
        };
        self.insert_new(endpoint.byte_quota(req), new).await?;
        let outcomes = join_all(
            targets
                .iter()
                .map(|target| self.bind(endpoint, &id, &owner, target, req)),
        )
        .await;
        let mut views = Vec::new();
        let mut failures = Vec::new();
        for outcome in outcomes {
            match outcome? {
                Ok(view) => views.push(view),
                Err(error) => failures.push(error),
            }
        }
        let event = creation_event(views.len(), targets.len(), spec.min);
        let created = self.row(&id).await?;
        let event = match (event, spec.activation) {
            (ResourceEvent::BindingsSatisfied, Activation::OnSettle) => event,
            (ResourceEvent::BindingsSatisfied, Activation::Now) => {
                self.activate(endpoint, &created, req).await?
            }
            (event, _) => {
                self.move_or_conflict(&created, event).await?;
                event
            }
        };
        if event == ResourceEvent::BindingsInsufficient {
            let deleting = self.row(&id).await?;
            self.drive_deletion(endpoint, &deleting, false).await?;
            return Err(failures.into_iter().next().map_or(
                AppError::Internal("no deployment accepted the resource"),
                AppError::Upstream,
            ));
        }
        let view = views
            .into_iter()
            .next()
            .ok_or(AppError::Internal("no deployment accepted the resource"))?;
        Ok(Provisioned {
            record: self.row(&id).await?,
            view,
        })
    }

    /// Writes the `creating` row; within `quota` bytes of the owner's when the kind has a quota.
    async fn insert_new(&self, quota: Option<u64>, new: NewResource) -> Result<(), AppError> {
        let Some(quota) = quota else {
            return self.repo.insert(new).await.map_err(store_error);
        };
        if self
            .repo
            .insert_metered(new, quota)
            .await
            .map_err(store_error)?
        {
            return Ok(());
        }
        Err(AppError::PayloadTooLarge {
            limit_bytes: usize::try_from(quota).unwrap_or(usize::MAX),
        })
    }

    /// Moves a resource whose bindings are enough to `active`, with what the endpoint learned of
    /// the upload in the same transaction. A write that fails sends the resource to deletion,
    /// since its provider copies exist.
    async fn activate<E: ResourceEndpoint>(
        &self,
        endpoint: &E,
        created: &ResourceRow,
        req: &E::Create,
    ) -> Result<ResourceEvent, AppError> {
        let finish = match endpoint.finish(req) {
            Ok(Some(finish)) => finish,
            Ok(None) => {
                self.move_or_conflict(created, ResourceEvent::BindingsSatisfied)
                    .await?;
                return Ok(ResourceEvent::BindingsSatisfied);
            }
            Err(refused) => {
                tracing::error!(event = "resource_finish_refused", resource = %created.id,
                    error = %refused);
                self.move_or_conflict(created, ResourceEvent::BindingsInsufficient)
                    .await?;
                return Ok(ResourceEvent::BindingsInsufficient);
            }
        };
        let to = transition(created.state, ResourceEvent::BindingsSatisfied)
            .map_err(|_| AppError::Internal("a resource event does not apply to its state"))?;
        let written = self
            .repo
            .transition_finished(&created.id, created.state, to, created.version, &finish)
            .await;
        self.evict(created.owner.team, &created.id).await;
        match written {
            Ok(true) => Ok(ResourceEvent::BindingsSatisfied),
            Ok(false) => self.lost_activation(created).await,
            Err(error) => {
                let refused = store_error(error);
                tracing::error!(event = "resource_activation_failed", resource = %created.id,
                    error = %refused);
                self.move_or_conflict(created, ResourceEvent::BindingsInsufficient)
                    .await?;
                Ok(ResourceEvent::BindingsInsufficient)
            }
        }
    }

    /// The activation write did not take because the row version moved: what the row is now
    /// decides. Already active is the same outcome, still creating goes to deletion at its new
    /// version, and a row someone else is already deleting stays failed. A lost write is never
    /// reported as satisfied.
    async fn lost_activation(&self, created: &ResourceRow) -> Result<ResourceEvent, AppError> {
        let fresh = self.row(&created.id).await?;
        tracing::warn!(event = "resource_activation_lost", resource = %created.id,
            now = fresh.state.name());
        match fresh.state {
            ResourceState::Active => Ok(ResourceEvent::BindingsSatisfied),
            ResourceState::Creating => {
                self.move_or_conflict(&fresh, ResourceEvent::BindingsInsufficient)
                    .await?;
                Ok(ResourceEvent::BindingsInsufficient)
            }
            _ => Ok(ResourceEvent::BindingsInsufficient),
        }
    }

    async fn bind<E: ResourceEndpoint>(
        &self,
        endpoint: &E,
        id: &ManagedId,
        owner: &Owner,
        deployment: &DeploymentRow,
        req: &E::Create,
    ) -> Result<Result<E::View, UpstreamError>, AppError> {
        let target = BindingTarget {
            deployment,
            org: owner.org,
        };
        match endpoint.create_on(&target, req).await {
            Ok(created) => {
                let provider_ref = self
                    .seal_ref(owner.team, id, deployment, created.reference.expose())
                    .await?;
                self.repo
                    .put_binding(NewBinding {
                        resource: id.clone(),
                        deployment: deployment.id,
                        provider_ref,
                        state: BindingState::Active,
                        last_error: None,
                    })
                    .await
                    .map_err(store_error)?;
                Ok(Ok(created.view))
            }
            Err(error) => {
                tracing::warn!(event = "binding_create_failed", resource = %id,
                    deployment = %deployment.id, class = ?error.class, status = ?error.status);
                let provider_ref = self.seal_ref(owner.team, id, deployment, "").await?;
                let last_error = AppError::Upstream(error.clone()).client_message();
                self.repo
                    .put_binding(NewBinding {
                        resource: id.clone(),
                        deployment: deployment.id,
                        provider_ref,
                        state: BindingState::Failed,
                        last_error: Some(last_error),
                    })
                    .await
                    .map_err(store_error)?;
                Ok(Err(error))
            }
        }
    }

    /// Binds a provider copy of the active resource `row` made on `deployment` after its creation.
    /// False when the resource is no longer active or the deployment was bound meanwhile; the
    /// copy is then the caller's to delete.
    pub(super) async fn adopt_copy(
        &self,
        row: &ResourceRow,
        deployment: DeploymentId,
        copy: &ProviderResourceRef,
    ) -> Result<bool, AppError> {
        let sealed = self
            .sealer
            .seal(
                row.owner.team,
                &binding_aad(&row.id, deployment),
                copy.expose().as_bytes(),
            )
            .await
            .map_err(seal_error)?;
        let adopted = self
            .repo
            .adopt_binding(NewBinding {
                resource: row.id.clone(),
                deployment,
                provider_ref: SealedBytes::new(sealed),
                state: BindingState::Active,
                last_error: None,
            })
            .await
            .map_err(store_error);
        self.evict(row.owner.team, &row.id).await;
        adopted
    }

    /// Records a copy of `row` on `onto` that no binding names and whose deletion failed with
    /// `error` (user ruling 80): `pending`, its provider id sealed under the team data key, first
    /// retried by the compensation after the first backoff step.
    pub async fn record_lost_copy(
        &self,
        row: &ResourceRow,
        onto: &DeploymentRow,
        copy: &ProviderResourceRef,
        error: &str,
    ) -> Result<(), AppError> {
        let sealed = self
            .sealer
            .seal(
                row.owner.team,
                &lost_copy_aad(&row.id, onto.id),
                copy.expose().as_bytes(),
            )
            .await
            .map_err(seal_error)?;
        let wait = SignedDuration::try_from(backoff(0))
            .map_err(|_| AppError::Internal("the lost copy backoff is out of range"))?;
        let next_attempt_at = self
            .clock
            .now()
            .checked_add(wait)
            .map_err(|_| AppError::Internal("the lost copy backoff is out of range"))?;
        self.repo
            .put_lost_copy(NewLostCopy {
                id: self.ids.ulid(),
                resource: row.id.clone(),
                kind: row.kind.clone(),
                team: row.owner.team,
                credential_owner: onto.owner_org,
                deployment: onto.id,
                provider: onto.provider.clone(),
                provider_ref: SealedBytes::new(sealed),
                last_error: error.to_owned(),
                next_attempt_at,
            })
            .await
            .map_err(store_error)?;
        tracing::warn!(event = "lost_provider_copy_recorded", resource = %row.id,
            deployment = %onto.id, team = %row.owner.team);
        Ok(())
    }

    /// The enabled deployments of every group the caller may use; a group the caller may not use,
    /// or one without a deployment, fails the creation.
    pub fn candidates(
        &self,
        principal: &Principal,
        groups: &[ModelGroupId],
    ) -> Result<Vec<DeploymentRow>, AppError> {
        self.targets(principal, groups)
    }

    fn targets(
        &self,
        principal: &Principal,
        groups: &[ModelGroupId],
    ) -> Result<Vec<DeploymentRow>, AppError> {
        let snapshot = self.snapshot.load();
        let mut targets: Vec<DeploymentRow> = Vec::new();
        for group in groups {
            let rows = group_deployments(&snapshot, principal, *group);
            if rows.is_empty() {
                return Err(AppError::ModelNotFound);
            }
            for row in rows {
                if !targets.iter().any(|known| known.id == row.id) {
                    targets.push(row);
                }
            }
        }
        if targets.is_empty() {
            return Err(AppError::ModelNotFound);
        }
        Ok(targets)
    }

    /// The resource `raw` names when `viewer` may see it. Every refusal is one `NotFound`.
    pub async fn get(&self, raw: &str, principal: &Principal) -> Result<ResourceRow, AppError> {
        self.get_as(raw, &viewer_of(principal)).await
    }

    /// [`get`](Self::get) for a caller already reduced to a viewer.
    pub async fn get_as(&self, raw: &str, viewer: &Viewer) -> Result<ResourceRow, AppError> {
        let row = self.visible_row(raw, viewer).await?;
        if !client_visible(row.state) {
            return Err(AppError::NotFound);
        }
        Ok(row)
    }

    /// The resources of `kind` the caller may see, from the cursor, at most `limit`.
    pub async fn list(
        &self,
        principal: &Principal,
        kind: &str,
        after: Option<&str>,
        limit: u32,
    ) -> Result<Vec<ResourceRow>, AppError> {
        let viewer = viewer_of(principal);
        let now = self.clock.now();
        let mut cursor = match after {
            Some(raw) => Some(ManagedId::parse(raw).map_err(|_| AppError::NotFound)?),
            None => None,
        };
        let mut found: Vec<ResourceRow> = Vec::new();
        let page = limit.max(1);
        loop {
            let rows = self
                .repo
                .list(viewer.team, kind, cursor.as_ref(), page)
                .await
                .map_err(store_error)?;
            let exhausted = rows.len() < usize::try_from(page).unwrap_or(usize::MAX);
            cursor = rows.last().map(|row| row.id.clone());
            for row in rows {
                if listed(&viewer, &row, now) {
                    found.push(row);
                }
            }
            if exhausted || found.len() >= usize::try_from(limit).unwrap_or(usize::MAX) {
                break;
            }
        }
        found.truncate(usize::try_from(limit).unwrap_or(usize::MAX));
        Ok(found)
    }

    /// Changes the gateway-side fields and applies `req` to every active binding. The first
    /// provider that refuses ends the update before the gateway row changes.
    pub async fn update<E: ResourceEndpoint>(
        &self,
        endpoint: &E,
        raw: &str,
        principal: &Principal,
        patch: MetadataPatch,
        req: Option<&E::Update>,
    ) -> Result<ResourceRow, AppError> {
        let resolved = self.usable(raw, &viewer_of(principal)).await?;
        if let Some(req) = req {
            for binding in &resolved.bindings {
                let Some(provider) = binding.provider.as_ref() else {
                    continue;
                };
                let snapshot = self.snapshot.load();
                let Some(deployment) = crate::router::deployment_row(
                    &snapshot,
                    resolved.row.owner.org,
                    binding.deployment,
                ) else {
                    return Err(AppError::Internal("a bound deployment is not configured"));
                };
                let target = BindingTarget {
                    deployment,
                    org: resolved.row.owner.org,
                };
                endpoint.update_on(&target, provider, req).await?;
            }
        }
        let current = self.row(&resolved.row.id).await?;
        let patched = self
            .repo
            .patch(&current.id, current.version, &patch)
            .await
            .map_err(store_error)?;
        self.evict(current.owner.team, &current.id).await;
        if !patched {
            return Err(AppError::NotFound);
        }
        self.row(&current.id).await
    }

    /// The resource a delete by `principal` would act on, with every check a delete makes before it
    /// changes anything: visibility, not hidden, not `creating`. A caller that has side effects of
    /// its own runs this first.
    pub async fn authorize_delete(
        &self,
        raw: &str,
        principal: &Principal,
    ) -> Result<ResourceRow, AppError> {
        self.authorize_delete_as(raw, &viewer_of(principal)).await
    }

    /// [`authorize_delete`](Self::authorize_delete) for a caller already reduced to a viewer.
    pub async fn authorize_delete_as(
        &self,
        raw: &str,
        viewer: &Viewer,
    ) -> Result<ResourceRow, AppError> {
        let row = self.visible_row(raw, viewer).await?;
        if !client_visible(row.state) {
            return Err(AppError::NotFound);
        }
        if row.state == ResourceState::Creating {
            return Err(AppError::ResourceNotReady);
        }
        Ok(row)
    }

    /// Deletes the resource: it is hidden at once, then every binding is deleted on its provider.
    /// A binding that fails is retried by the compensation.
    pub async fn delete(&self, raw: &str, principal: &Principal) -> Result<(), AppError> {
        self.delete_as(raw, &viewer_of(principal)).await
    }

    /// [`delete`](Self::delete) for a caller already reduced to a viewer.
    pub async fn delete_as(&self, raw: &str, viewer: &Viewer) -> Result<(), AppError> {
        let row = self.authorize_delete_as(raw, viewer).await?;
        if !self.move_to(&row, ResourceEvent::Delete).await? {
            return Err(AppError::NotFound);
        }
        let deleting = self.row(&row.id).await?;
        match self.deleters.of(&deleting.kind) {
            Some(deleter) => {
                self.drive_deletion(deleter.as_ref(), &deleting, false)
                    .await?;
            }
            None => {
                tracing::warn!(event = "no_deleter_for_kind", kind = %deleting.kind);
            }
        }
        Ok(())
    }

    /// The children of `parent` the caller may see, from the cursor, at most `limit`.
    pub async fn list_children(
        &self,
        principal: &Principal,
        parent: &ManagedId,
        after: Option<&str>,
        limit: u32,
    ) -> Result<Vec<ResourceRow>, AppError> {
        let viewer = viewer_of(principal);
        let now = self.clock.now();
        let cursor = after
            .map(ManagedId::parse)
            .transpose()
            .map_err(|_| AppError::NotFound)?;
        let rows = self
            .repo
            .children(parent, cursor.as_ref(), limit)
            .await
            .map_err(store_error)?;
        Ok(rows
            .into_iter()
            .filter(|row| listed(&viewer, row, now))
            .collect())
    }

    /// Hides the active children of a resource that was deleted. Their provider copies go with
    /// the parent's, so the compensation finds them already gone.
    pub async fn cascade(&self, parent: &ResourceRow) -> Result<(), AppError> {
        let mut cursor: Option<ManagedId> = None;
        loop {
            let page = self
                .repo
                .children(&parent.id, cursor.as_ref(), self.cfg.batch)
                .await
                .map_err(store_error)?;
            let last = page.len() < usize::try_from(self.cfg.batch).unwrap_or(usize::MAX);
            cursor = page.last().map(|child| child.id.clone());
            for child in page
                .iter()
                .filter(|child| child.state == ResourceState::Active)
            {
                self.move_or_conflict(child, ResourceEvent::Delete).await?;
            }
            if last {
                return Ok(());
            }
        }
    }

    /// Gives up the provider copies of an orphaned resource on the word of an operator holding
    /// `billing:resolve`, and records what was left behind.
    pub async fn abandon(&self, actor: &Subject, raw: &str) -> Result<(), AppError> {
        let id = ManagedId::parse(raw).map_err(|_| AppError::NotFound)?;
        let row = self
            .repo
            .get(&id)
            .await
            .map_err(store_error)?
            .ok_or(AppError::NotFound)?;
        let target = Target {
            org: Some(row.owner.org),
            team: Some(row.owner.team),
            ..Target::default()
        };
        if let Decision::Deny(_) = authorize(actor, &Action::ResolveBilling, &target) {
            return Err(AppError::NotFound);
        }
        if row.state != ResourceState::Orphaned {
            return Err(AppError::NotFound);
        }
        let left = self
            .repo
            .bindings(&id)
            .await
            .map_err(store_error)?
            .iter()
            .filter(|binding| binding.state == BindingState::Deleting)
            .count();
        self.move_or_conflict(&row, ResourceEvent::AdminAbandon)
            .await?;
        tracing::warn!(event = "managed_resource_abandoned", resource = %id, kind = %row.kind,
            team = %row.owner.team, provider_copies_left = left);
        Ok(())
    }

    /// The resources a request references, each judged for its caller (§8.18.7.3, §8.18.7.4).
    pub async fn resolve_refs(
        &self,
        raw: &[String],
        principal: &Principal,
    ) -> Result<ResourceRefSet, AppError> {
        let viewer = viewer_of(principal);
        let mut refs: Vec<ResolvedRef> = Vec::with_capacity(raw.len());
        for text in raw {
            let resolved = self.usable(text, &viewer).await?;
            if refs.iter().any(|known| known.id == resolved.row.id) {
                continue;
            }
            refs.push(ResolvedRef {
                id: resolved.row.id.clone(),
                internal_id: resolved.row.internal_id,
                kind: resolved.row.kind.clone(),
                bindings: resolved.bindings.clone(),
            });
        }
        Ok(ResourceRefSet::new(refs))
    }

    /// The resource `raw` names when it may be referenced by `viewer`: judged on the row read
    /// from the database, `Usable` only when active, `ResourceNotReady` while creating or
    /// deleting, `NotFound` otherwise and for every resource the viewer must not know of.
    async fn usable(&self, raw: &str, viewer: &Viewer) -> Result<Arc<Resolved>, AppError> {
        let id = ManagedId::parse(raw).map_err(|_| AppError::NotFound)?;
        let key = (viewer.team, id.clone());
        let now = self.clock.now();
        if let Some(hit) = self.cache.get(&key).await {
            judge_reference(&hit.row, viewer, now)?;
            return Ok(hit);
        }
        let row = self
            .repo
            .get(&id)
            .await
            .map_err(store_error)?
            .ok_or(AppError::NotFound)?;
        judge_reference(&row, viewer, now)?;
        let bindings = self.open_bindings(&row).await?;
        let resolved = Arc::new(Resolved { row, bindings });
        if resolved.row.state == ResourceState::Active {
            self.cache.insert(key, Arc::clone(&resolved)).await;
        }
        Ok(resolved)
    }

    async fn open_bindings(&self, row: &ResourceRow) -> Result<Vec<ResolvedBinding>, AppError> {
        let rows = self.repo.bindings(&row.id).await.map_err(store_error)?;
        let mut opened = Vec::with_capacity(rows.len());
        for binding in rows {
            let provider = match binding.state {
                BindingState::Active => Some(self.open_ref(row, &binding).await?),
                _ => None,
            };
            opened.push(ResolvedBinding {
                deployment: binding.deployment,
                state: binding.state,
                provider,
            });
        }
        Ok(opened)
    }

    pub(super) async fn open_ref(
        &self,
        row: &ResourceRow,
        binding: &BindingRow,
    ) -> Result<ProviderResourceRef, AppError> {
        let plain = self
            .sealer
            .open(
                row.owner.team,
                &binding_aad(&row.id, binding.deployment),
                binding.provider_ref.as_slice(),
            )
            .await
            .map_err(seal_error)?;
        let text = String::from_utf8(plain.to_vec())
            .map_err(|_| AppError::Internal("a resource reference is not text"))?;
        Ok(ProviderResourceRef::new(text))
    }

    /// Keeps the lines of the batch input file `file`, sealed under its team's data key.
    pub(crate) async fn put_batch_input(
        &self,
        file: &ResourceRow,
        lines: &[u8],
    ) -> Result<(), AppError> {
        let sealed = self
            .sealer
            .seal(file.owner.team, &batch_input_aad(&file.id), lines)
            .await
            .map_err(seal_error)?;
        self.repo
            .put_batch_input(&file.id, SealedBytes::new(sealed))
            .await
            .map_err(store_error)
    }

    /// The lines kept for the batch input file `file`; `NotFound` when none are kept.
    pub(crate) async fn batch_input(&self, file: &ResourceRow) -> Result<Vec<u8>, AppError> {
        let sealed = self
            .repo
            .batch_input_of(&file.id)
            .await
            .map_err(store_error)?
            .ok_or(AppError::NotFound)?;
        let mut plain = self
            .sealer
            .open(
                file.owner.team,
                &batch_input_aad(&file.id),
                sealed.as_slice(),
            )
            .await
            .map_err(seal_error)?;
        Ok(std::mem::take(&mut *plain))
    }

    async fn seal_ref(
        &self,
        team: TeamId,
        id: &ManagedId,
        deployment: &DeploymentRow,
        plain: &str,
    ) -> Result<SealedBytes, AppError> {
        self.sealer
            .seal(team, &binding_aad(id, deployment.id), plain.as_bytes())
            .await
            .map(SealedBytes::new)
            .map_err(seal_error)
    }

    /// The row of `raw` when `viewer` owns or administers it, whatever its state short of gone.
    async fn visible_row(&self, raw: &str, viewer: &Viewer) -> Result<ResourceRow, AppError> {
        let id = ManagedId::parse(raw).map_err(|_| AppError::NotFound)?;
        let row = self
            .repo
            .get(&id)
            .await
            .map_err(store_error)?
            .ok_or(AppError::NotFound)?;
        let expired = row.expires_at.is_some_and(|at| at <= self.clock.now());
        match visible(viewer, &row.owner, row.state, expired) {
            Access::Granted => Ok(row),
            Access::NotFound => Err(AppError::NotFound),
        }
    }

    pub(super) async fn row(&self, id: &ManagedId) -> Result<ResourceRow, AppError> {
        self.repo
            .get(id)
            .await
            .map_err(store_error)?
            .ok_or(AppError::Internal("a resource row vanished"))
    }

    /// Applies `event` to `row` at its version; false when another writer moved it first.
    pub(super) async fn move_to(
        &self,
        row: &ResourceRow,
        event: ResourceEvent,
    ) -> Result<bool, AppError> {
        let to = transition(row.state, event)
            .map_err(|_| AppError::Internal("a resource event does not apply to its state"))?;
        let moved = self
            .repo
            .transition(&row.id, row.state, to, row.version)
            .await
            .map_err(store_error)?;
        self.evict(row.owner.team, &row.id).await;
        Ok(moved)
    }

    /// Applies `event` to `row`; a lost version race is judged on the row as it is now: the
    /// target state already reached is the same outcome, anything else is a conflict.
    pub(super) async fn move_or_conflict(
        &self,
        row: &ResourceRow,
        event: ResourceEvent,
    ) -> Result<(), AppError> {
        if self.move_to(row, event).await? {
            return Ok(());
        }
        let to = transition(row.state, event)
            .map_err(|_| AppError::Internal("a resource event does not apply to its state"))?;
        if self.row(&row.id).await?.state == to {
            return Ok(());
        }
        Err(AppError::Internal("a resource changed state concurrently"))
    }

    pub(super) fn deleter_of(&self, kind: &str) -> Option<&dyn BindingDeleter> {
        self.deleters.of(kind).map(|deleter| deleter.as_ref())
    }
}

pub(crate) fn owner_of(
    principal: &Principal,
) -> Result<(Owner, litellm_domain::ids::ApiKeyId), AppError> {
    let owned = principal.user.is_some() != principal.service_account.is_some();
    let key = principal
        .key
        .filter(|_| owned)
        .ok_or_else(|| AppError::InvalidRequest {
            reason: "managed resources need a key with an owner".to_owned(),
        })?;
    Ok((
        Owner {
            org: principal.org,
            team: principal.team,
            user: principal.user,
            service_account: principal.service_account,
        },
        key,
    ))
}

fn judge_reference(row: &ResourceRow, viewer: &Viewer, now: Timestamp) -> Result<(), AppError> {
    let expired = row.expires_at.is_some_and(|at| at <= now);
    if visible(viewer, &row.owner, row.state, expired) == Access::NotFound {
        return Err(AppError::NotFound);
    }
    match reference_reach(row.state) {
        Reach::Usable => Ok(()),
        Reach::NotReady => Err(AppError::ResourceNotReady),
        Reach::Gone => Err(AppError::NotFound),
    }
}

fn listed(viewer: &Viewer, row: &ResourceRow, now: Timestamp) -> bool {
    let expired = row.expires_at.is_some_and(|at| at <= now);
    client_visible(row.state) && visible(viewer, &row.owner, row.state, expired) == Access::Granted
}
