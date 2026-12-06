//! Managed resources over the real ledger-side stack, PostgreSQL and the team data key (plan P4
//! Task 12; design §8.18.7).
//!
//! D2 exception (plan Global Constraints): the provider side is the typed `ResourceEndpoint` stub
//! `Kind`. It returns ids and failures the tests choose and imitates no provider's bytes. The
//! ownership, state machines, sealing, id translation and compensation run for real.

mod files;
mod misc;
mod pipeline;
mod reconcile;
mod rewrite;
mod router_filter;
mod service;
mod vector_stores;

use std::collections::BTreeSet;
use std::sync::{Arc, Mutex};

use futures_util::future::BoxFuture;
use litellm_app::UlidGen;
use litellm_app::auth::Principal;
use litellm_app::resources::{
    Activation, BindingTarget, CreateSpec, Deleters, ManagedResourceService, Provisioned,
    ResourceEndpoint, ResourcesConfig,
};
use litellm_domain::admission::models::ModelGroupKind;
use litellm_domain::ids::{DeploymentId, ModelGroupId};
use litellm_domain::managed::ManagedId;
use litellm_domain::router::UpstreamErrorClass;
use litellm_domain::state::managed_resource::MinBindings;
use litellm_ports::provider::{Created, DeleteOutcome, ProviderResourceRef, UpstreamError};
use litellm_ports::resources::{BindingRow, ResourceRepo, ResourceRow};
use litellm_test_suite::tenant::GroupPolicy;
use serde_json::json;
use ulid::Ulid;

use super::inference::rig::{Rig, STUB_RESPONSES, closed_base};
use crate::app::admission::e2e::Setup;

pub(super) const MODEL: &str = "res-model";
const PRICED_MODEL: &str = "gpt-4o";
pub(super) const LEAK: &str = "internal-db-host-10.0.0.7";

pub(super) fn leaky() -> UpstreamError {
    UpstreamError {
        class: UpstreamErrorClass::Server,
        status: Some(503),
        provider_code: Some(LEAK.to_owned()),
        retry_after: None,
        sent: true,
    }
}

/// The typed stub of one resource kind: what each deployment answers is the test's choice.
#[derive(Default)]
pub(super) struct Kind {
    pub(super) fail_create: Mutex<BTreeSet<DeploymentId>>,
    pub(super) fail_delete: Mutex<BTreeSet<DeploymentId>>,
    pub(super) gone_on_delete: Mutex<BTreeSet<DeploymentId>>,
    pub(super) creates: Mutex<Vec<DeploymentId>>,
    pub(super) deletes: Mutex<Vec<(DeploymentId, String)>>,
    pub(super) updates: Mutex<Vec<(DeploymentId, String)>>,
}

pub(super) fn provider_id(deployment: DeploymentId, payload: &str) -> String {
    format!("prov-{payload}-{}", deployment.ulid())
}

fn locked<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
}

impl Kind {
    pub(super) fn fail_create_on(&self, d: DeploymentId) {
        locked(&self.fail_create).insert(d);
    }

    pub(super) fn fail_delete_on(&self, d: DeploymentId) {
        locked(&self.fail_delete).insert(d);
    }

    pub(super) fn heal_delete_on(&self, d: DeploymentId) {
        locked(&self.fail_delete).remove(&d);
    }

    pub(super) fn deleted(&self) -> Vec<(DeploymentId, String)> {
        locked(&self.deletes).clone()
    }
}

impl ResourceEndpoint for Kind {
    type Create = String;
    type Update = String;
    type View = String;
    const KIND: &'static str = "file";
    const PREFIX: &'static str = "file";

    fn create_on<'a>(
        &'a self,
        target: &'a BindingTarget<'a>,
        req: &'a String,
    ) -> BoxFuture<'a, Result<Created<String>, UpstreamError>> {
        Box::pin(async move {
            let d = target.deployment.id;
            locked(&self.creates).push(d);
            if locked(&self.fail_create).contains(&d) {
                return Err(leaky());
            }
            Ok(Created {
                reference: ProviderResourceRef::new(provider_id(d, req)),
                view: format!("view-{}", d.ulid()),
            })
        })
    }

    fn get_on<'a>(
        &'a self,
        target: &'a BindingTarget<'a>,
        _: &'a ProviderResourceRef,
    ) -> BoxFuture<'a, Result<String, UpstreamError>> {
        Box::pin(async move { Ok(format!("view-{}", target.deployment.id.ulid())) })
    }

    fn update_on<'a>(
        &'a self,
        target: &'a BindingTarget<'a>,
        provider: &'a ProviderResourceRef,
        req: &'a String,
    ) -> BoxFuture<'a, Result<String, UpstreamError>> {
        Box::pin(async move {
            locked(&self.updates).push((target.deployment.id, provider.expose().to_owned()));
            Ok(req.clone())
        })
    }

    fn delete_on<'a>(
        &'a self,
        target: &'a BindingTarget<'a>,
        provider: &'a ProviderResourceRef,
    ) -> BoxFuture<'a, Result<DeleteOutcome, UpstreamError>> {
        Box::pin(async move {
            let d = target.deployment.id;
            locked(&self.deletes).push((d, provider.expose().to_owned()));
            if locked(&self.fail_delete).contains(&d) {
                return Err(leaky());
            }
            if locked(&self.gone_on_delete).contains(&d) {
                return Ok(DeleteOutcome::AlreadyGone);
            }
            Ok(DeleteOutcome::Deleted)
        })
    }
}

pub(super) struct World {
    pub(super) rig: Rig,
    pub(super) group: ModelGroupId,
    pub(super) deployments: Vec<DeploymentId>,
    pub(super) kind: Arc<Kind>,
    pub(super) svc: ManagedResourceService,
}

pub(super) async fn world(case: &str, deployments: usize) -> World {
    world_with(case, deployments, ResourcesConfig::default()).await
}

pub(super) async fn world_with(case: &str, deployments: usize, cfg: ResourcesConfig) -> World {
    world_with_plugins(case, deployments, cfg, Vec::new()).await
}

pub(super) async fn world_with_plugins(
    case: &str,
    deployments: usize,
    cfg: ResourcesConfig,
    plugins: Vec<litellm_app::plugins::PluginBinding>,
) -> World {
    world_on(case, deployments, cfg, plugins, Setup::default()).await
}

/// [`world_with_plugins`] for a tenant set up by `setup` (its budgets and limits).
pub(super) async fn world_on(
    case: &str,
    deployments: usize,
    cfg: ResourcesConfig,
    plugins: Vec<litellm_app::plugins::PluginBinding>,
    setup: Setup,
) -> World {
    let mut rig = Rig::open_full(case, setup, false, plugins).await;
    let group = rig
        .group(MODEL, ModelGroupKind::Exact, GroupPolicy::default())
        .await;
    let mut ids = Vec::new();
    for _ in 0..deployments {
        ids.push(
            rig.deployment(group, STUB_RESPONSES, closed_base(), PRICED_MODEL)
                .await,
        );
    }
    rig.publish().await;
    let kind = Arc::new(Kind::default());
    let svc = service_of(&rig, Deleters::default().with(Arc::clone(&kind)), cfg);
    World {
        rig,
        group,
        deployments: ids,
        kind,
        svc,
    }
}

pub(super) fn service_of(
    rig: &Rig,
    deleters: Deleters,
    cfg: ResourcesConfig,
) -> ManagedResourceService {
    ManagedResourceService::new(
        Arc::clone(&rig.resources_repo) as Arc<dyn ResourceRepo>,
        Arc::clone(&rig.bindings_sealer),
        rig.svc.snapshot.clone(),
        Arc::clone(&rig.svc.clock),
        Arc::new(UlidGen),
        deleters,
        cfg,
    )
}

impl World {
    pub(super) fn spec(&self, min: MinBindings) -> CreateSpec {
        CreateSpec {
            groups: vec![self.group],
            min,
            purpose: Some("assistants".to_owned()),
            metadata: json!({}),
            bytes: Some(10),
            expires_at: None,
            parent: None,
            activation: Activation::Now,
        }
    }

    pub(super) async fn owner(&self) -> Arc<Principal> {
        crate::app::responses::principal(&self.rig, &self.rig.stack.key.secret).await
    }

    pub(super) async fn peer(&self) -> Arc<Principal> {
        let secret = crate::app::responses::member_key(&self.rig, "peer@example.test").await;
        crate::app::responses::principal(&self.rig, &secret).await
    }

    pub(super) async fn other_team(&mut self) -> Arc<Principal> {
        let secret = crate::app::responses::other_team_key(&mut self.rig, "other-team").await;
        crate::app::responses::principal(&self.rig, &secret).await
    }

    pub(super) async fn create(
        &self,
        p: &Principal,
        min: MinBindings,
        payload: &str,
    ) -> Result<Provisioned<String>, litellm_app::error::AppError> {
        self.svc
            .create(&*self.kind, p, self.spec(min), &payload.to_owned())
            .await
    }

    pub(super) async fn row(&self, id: &ManagedId) -> ResourceRow {
        self.rig.resources_repo.get(id).await.unwrap().unwrap()
    }

    pub(super) async fn bindings(&self, id: &ManagedId) -> Vec<BindingRow> {
        self.rig.resources_repo.bindings(id).await.unwrap()
    }

    pub(super) async fn close(self) {
        self.rig.close().await;
    }
}

pub(super) fn unknown_id() -> ManagedId {
    ManagedId::generate("file", Ulid::new()).unwrap()
}
