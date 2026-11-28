//! Instance lifecycle (design §8.10.13): ensure by key, recycle on idle, lifetime and spec
//! version change, failure marking, lease renewal and reconciliation after a restart.

use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::{Duration, Instant};

use litellm_domain::ids::{InstanceId, OrgId, UserId};
use litellm_domain::sandbox::instance::{InstanceEvent, InstanceState, transition};
use litellm_domain::sandbox::quota::{QuotaExceeded, Quotas};
use litellm_domain::sandbox::spec::InstanceKey;
use tokio_util::sync::CancellationToken;

use crate::backend::{BackendError, EnvMap, ResolvedSpec, SandboxBackend};
use crate::bridge::StdioBridge;
use crate::registry::{EnsureOutcome, InstanceRegistry, InstanceRow, RegistryError};

const TICK: Duration = Duration::from_millis(500);
const LEASE_EVERY: Duration = Duration::from_secs(5);
const LEASE_TTL_SECS: i64 = 30;
const START_WAIT: Duration = Duration::from_secs(30);
const START_POLL: Duration = Duration::from_millis(25);

#[derive(Debug, thiserror::Error)]
pub enum EnsureError {
    #[error(transparent)]
    Quota(#[from] QuotaExceeded),
    #[error(transparent)]
    Backend(#[from] BackendError),
    #[error(transparent)]
    Registry(#[from] RegistryError),
    #[error("the instance is held by another runner")]
    HeldElsewhere,
    #[error("the instance did not become ready")]
    NotReady,
}

#[derive(Debug, Clone, Copy)]
pub struct LifecycleConfig {
    pub quotas: Quotas,
    pub max_frame: usize,
    pub stop_grace: Duration,
}

pub struct Live {
    pub id: InstanceId,
    pub key: InstanceKey,
    pub org: OrgId,
    pub backend_ref: String,
    pub bridge: Arc<StdioBridge>,
    started: Instant,
    last_used: Mutex<Instant>,
    idle_ttl: Duration,
    max_lifetime: Duration,
}

impl Live {
    pub fn touch(&self) {
        *self
            .last_used
            .lock()
            .unwrap_or_else(PoisonError::into_inner) = Instant::now();
    }

    fn due(&self, now: Instant) -> Option<&'static str> {
        if now.duration_since(self.started) >= self.max_lifetime {
            return Some("max_lifetime");
        }
        let idle = now.duration_since(
            *self
                .last_used
                .lock()
                .unwrap_or_else(PoisonError::into_inner),
        );
        (idle >= self.idle_ttl && self.bridge.inflight() == 0).then_some("idle_ttl")
    }
}

pub struct InstanceManager {
    registry: InstanceRegistry,
    backend: Arc<dyn SandboxBackend>,
    cfg: LifecycleConfig,
    live: Mutex<HashMap<InstanceId, Arc<Live>>>,
    starting: Mutex<HashSet<InstanceId>>,
}

fn registry_failure(error: RegistryError) -> EnsureError {
    match error {
        RegistryError::Quota(quota) => EnsureError::Quota(quota),
        other => EnsureError::Registry(other),
    }
}

fn user_of(isolation_key: &str) -> Option<UserId> {
    isolation_key.strip_prefix("user:")?.parse().ok()
}

fn now_micros() -> i64 {
    jiff::Timestamp::now().as_microsecond()
}

impl InstanceManager {
    pub fn new(
        registry: InstanceRegistry,
        backend: Arc<dyn SandboxBackend>,
        cfg: LifecycleConfig,
    ) -> Arc<InstanceManager> {
        Arc::new(InstanceManager {
            registry,
            backend,
            cfg,
            live: Mutex::new(HashMap::new()),
            starting: Mutex::new(HashSet::new()),
        })
    }

    pub fn registry(&self) -> &InstanceRegistry {
        &self.registry
    }

    pub fn live(&self, id: InstanceId) -> Option<Arc<Live>> {
        self.live
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .get(&id)
            .cloned()
    }

    fn live_all(&self) -> Vec<Arc<Live>> {
        self.live
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .values()
            .cloned()
            .collect()
    }

    fn is_starting(&self, id: InstanceId) -> bool {
        self.starting
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .contains(&id)
    }

    pub async fn ensure(
        self: &Arc<Self>,
        key: &InstanceKey,
        org: OrgId,
        resolved: ResolvedSpec,
        env: EnvMap,
    ) -> Result<InstanceId, EnsureError> {
        let expires = now_micros()
            + i64::try_from(resolved.spec.resources.max_lifetime.as_micros())
                .unwrap_or(i64::MAX / 2);
        let user = user_of(&key.isolation_key);
        for _ in 0..2 {
            match self
                .registry
                .ensure_row(key, org, user, &self.cfg.quotas, expires)
                .await
                .map_err(registry_failure)?
            {
                EnsureOutcome::Created(row) => return self.launch(row, resolved, env).await,
                EnsureOutcome::Existing(row) => {
                    if self.await_ready(&row).await? {
                        return Ok(row.id);
                    }
                    self.retire(&row).await?;
                }
            }
        }
        Err(EnsureError::NotReady)
    }

    async fn await_ready(&self, row: &InstanceRow) -> Result<bool, EnsureError> {
        let deadline = Instant::now() + START_WAIT;
        while self.is_starting(row.id) && Instant::now() < deadline {
            tokio::time::sleep(START_POLL).await;
        }
        if let Some(live) = self.live(row.id) {
            live.touch();
            self.registry.touch(row.id).await?;
            return Ok(true);
        }
        match self.registry.lease_state(row.id).await? {
            Some((holder, false)) if holder != self.registry.holder() => {
                Err(EnsureError::HeldElsewhere)
            }
            _ => Ok(false),
        }
    }

    async fn retire(&self, row: &InstanceRow) -> Result<(), EnsureError> {
        if let Some(backend_ref) = &row.backend_ref {
            self.backend
                .stop(row.id, backend_ref, self.cfg.stop_grace)
                .await?;
        }
        self.finish(row.id, row.state).await?;
        Ok(())
    }

    async fn finish(&self, id: InstanceId, from: InstanceState) -> Result<(), RegistryError> {
        let mut state = from;
        if let Ok(next) = transition(state, InstanceEvent::Recycle) {
            self.registry.set_state(id, next, None).await?;
            state = next;
        }
        if transition(state, InstanceEvent::Reaped).is_ok() {
            self.registry
                .set_state(id, InstanceState::Gone, None)
                .await?;
        }
        Ok(())
    }

    async fn launch(
        self: &Arc<Self>,
        row: InstanceRow,
        resolved: ResolvedSpec,
        env: EnvMap,
    ) -> Result<InstanceId, EnsureError> {
        let id = row.id;
        self.starting
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .insert(id);
        let outcome = self.start_process(&row, &resolved, env).await;
        self.starting
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .remove(&id);
        outcome?;
        self.recycle_superseded(&row.key).await;
        Ok(id)
    }

    async fn start_process(
        self: &Arc<Self>,
        row: &InstanceRow,
        resolved: &ResolvedSpec,
        env: EnvMap,
    ) -> Result<(), EnsureError> {
        let started = match self.backend.start(row.id, resolved, env).await {
            Ok(started) => started,
            Err(e) => {
                self.registry
                    .set_state(row.id, InstanceState::Failed, None)
                    .await?;
                return Err(e.into());
            }
        };
        self.registry
            .set_state(row.id, InstanceState::Running, Some(&started.backend_ref))
            .await?;
        let bridge = StdioBridge::start(started.stdin, started.stdout, self.cfg.max_frame);
        let live = Arc::new(Live {
            id: row.id,
            key: row.key.clone(),
            org: row.org.ok_or(RegistryError::Corrupt("org"))?,
            backend_ref: started.backend_ref,
            bridge,
            started: Instant::now(),
            last_used: Mutex::new(Instant::now()),
            idle_ttl: resolved.spec.resources.idle_ttl,
            max_lifetime: resolved.spec.resources.max_lifetime,
        });
        self.live
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .insert(row.id, Arc::clone(&live));
        self.registry.renew_lease(row.id, LEASE_TTL_SECS).await?;
        tokio::spawn(Arc::clone(self).watch(live, started.exited));
        Ok(())
    }

    async fn watch(
        self: Arc<Self>,
        live: Arc<Live>,
        exited: tokio::sync::oneshot::Receiver<Option<i32>>,
    ) {
        let mut closed = live.bridge.closed_signal();
        tokio::select! {
            _ = exited => {}
            _ = closed.wait_for(|closed| *closed) => {}
        }
        if live.bridge.was_oversized() {
            self.recycle(live.id, "oversized_frame").await;
            return;
        }
        let removed = self
            .live
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .remove(&live.id);
        if removed.is_none() {
            return;
        }
        live.bridge.close();
        tracing::warn!(instance = %live.id, "the stdio process exited");
        if let Err(e) = self
            .backend
            .stop(live.id, &live.backend_ref, self.cfg.stop_grace)
            .await
        {
            tracing::warn!(instance = %live.id, error = %e, "cleanup after exit failed");
        }
        if let Err(e) = self
            .registry
            .set_state(live.id, InstanceState::Failed, None)
            .await
        {
            tracing::error!(instance = %live.id, error = %e, "could not mark the instance failed");
        }
    }

    pub async fn recycle(&self, id: InstanceId, reason: &'static str) {
        let removed = self
            .live
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .remove(&id);
        let Some(live) = removed else {
            return;
        };
        live.bridge.close();
        tracing::info!(instance = %id, reason, "recycling the instance");
        if let Err(e) = self
            .backend
            .stop(id, &live.backend_ref, self.cfg.stop_grace)
            .await
        {
            tracing::warn!(instance = %id, error = %e, "stopping the instance failed");
        }
        if let Err(e) = self.finish(id, InstanceState::Running).await {
            tracing::error!(instance = %id, error = %e, "could not record the recycle");
        }
    }

    async fn recycle_superseded(&self, key: &InstanceKey) {
        match self.registry.superseded(key).await {
            Ok(rows) => {
                for (id, _) in rows {
                    self.recycle(id, "spec_version_changed").await;
                }
            }
            Err(e) => tracing::warn!(error = %e, "could not look up superseded instances"),
        }
    }

    pub async fn reap_expired(&self) {
        let now = Instant::now();
        for live in self.live_all() {
            if let Some(reason) = live.due(now) {
                self.recycle(live.id, reason).await;
            }
        }
    }

    async fn renew_leases(&self) {
        for live in self.live_all() {
            if let Err(e) = self.registry.renew_lease(live.id, LEASE_TTL_SECS).await {
                tracing::warn!(instance = %live.id, error = %e, "lease renewal failed");
            }
        }
    }

    /// Reaps what an earlier run of this runner left behind, at startup.
    pub async fn reconcile(&self) -> Result<usize, EnsureError> {
        let candidates = self.registry.orphan_candidates().await?;
        let with_ref: Vec<(InstanceId, String)> = candidates
            .iter()
            .filter_map(|(id, backend_ref)| backend_ref.clone().map(|r| (*id, r)))
            .collect();
        let reaped = self
            .backend
            .reap_orphans(&with_ref, self.cfg.stop_grace)
            .await?;
        let mut total = 0;
        for (id, backend_ref) in candidates {
            if backend_ref.is_none() || reaped.contains(&id) {
                self.registry
                    .set_state(id, InstanceState::Gone, None)
                    .await?;
                total += 1;
            }
        }
        Ok(total)
    }

    pub async fn run_maintenance(self: Arc<Self>, stop: CancellationToken) {
        let mut last_lease = Instant::now();
        loop {
            tokio::select! {
                () = stop.cancelled() => return,
                () = tokio::time::sleep(TICK) => {}
            }
            self.reap_expired().await;
            if last_lease.elapsed() >= LEASE_EVERY {
                self.renew_leases().await;
                last_lease = Instant::now();
            }
        }
    }

    pub async fn shutdown(&self) {
        for live in self.live_all() {
            self.recycle(live.id, "shutdown").await;
        }
    }
}

impl InstanceManager {
    /// Recycles a live instance, or retires a row that has no process here. False when the
    /// instance is unknown.
    pub async fn remove(&self, id: InstanceId) -> Result<bool, EnsureError> {
        if self.live(id).is_some() {
            self.recycle(id, "deleted").await;
            return Ok(true);
        }
        match self.registry.get(id).await? {
            Some(row) if row.state != InstanceState::Gone => {
                self.retire(&row).await?;
                Ok(true)
            }
            _ => Ok(false),
        }
    }
}
