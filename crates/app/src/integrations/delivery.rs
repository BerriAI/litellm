//! The per-destination delivery worker (design §8.19.3): every data-plane instance leases the
//! destinations that are due, reads `(cursor, watermark]` of the event log, batches it as the
//! driver declares, sends it through a policy-bound egress and moves the cursor in the same
//! step the send succeeded. A destination occupies at most one slot, its lease is renewed while
//! a send is in flight (D25) and a round is bounded by [`ROUND_BUDGET`], so a slow or dead
//! destination never delays another and never touches the request path.

use std::collections::BTreeSet;
use std::future::Future;
use std::sync::Arc;
use std::time::Duration;

use futures_util::future::BoxFuture;
use jiff::Timestamp;
use litellm_domain::alerting::AlertType;
use litellm_domain::ids::{InstanceId, IntegrationId, OrgId};
use litellm_domain::integrations::binding::{endpoint_of, scope_owner};
use litellm_domain::integrations::policy::ContentMode;
use litellm_domain::integrations::{
    BatchPolicy, DeliveryError, EventBody, EventKind, IntegrationEvent, IntegrationKind,
    IntegrationScope, RETRY_AFTER_CAP, backoff, delivers_to,
};
use litellm_domain::resilience::{
    Admit, BreakerSnapshot, BreakerState, INTEGRATION_BREAKER, admit, begin_probe, record,
};
use litellm_ports::alerting::{OpsAlert, OpsAlertWriter};
use litellm_ports::clock::Clock;
use litellm_ports::egress::{DriverRegistry, EgressError, EgressProvider};
use litellm_ports::integration::{
    ClaimedCursor, CursorError, CursorRepo, DeliveryCx, DeliveryEntitlement, DlqEntry, DlqRepo,
    EventLogRepo, FailureRecord, IntegrationDriver, IntegrationRecord, IntegrationRepo, LEASE_TTL,
    RangeQuery, RepoError, ResolvedConfig,
};
use litellm_ports::telemetry::{DeliveryOutcome, ServiceMetrics};
use rand::RngCore;
use serde_json::json;
use sha1::{Digest, Sha1};
use tokio::task::JoinSet;
use tokio::time::Instant;
use tokio_util::sync::CancellationToken;
use ulid::Ulid;
use uuid::Uuid;

use super::bisect::{BisectOutcome, Probe, bisect};
use super::entitlement::{permits, recheck_at, scope_key};
use super::secret_opener::{IntegrationSecrets, SecretOpenError};

/// The longest one destination keeps a slot in one round, bisection included (D25).
pub const ROUND_BUDGET: Duration = Duration::from_secs(300);

/// Destinations processed at once per instance when `[integrations] delivery_slots` is unset.
pub const DEFAULT_SLOTS: u32 = 64;

/// How often a lease is extended while its holder works: a third of the lease (D25).
pub const LEASE_RENEW_EVERY: Duration = Duration::from_secs(LEASE_TTL.as_secs() / 3);

/// How often the watermark is checked for new events while every slot idles.
pub const POLL_INTERVAL: Duration = Duration::from_millis(250);

/// The longest an idle worker goes without leasing, so a destination whose backoff ended is
/// picked up although the watermark did not move.
pub const IDLE_RECLAIM: Duration = Duration::from_secs(1);

const MAX_JITTER_PERMILLE: u32 = 200;

#[derive(Debug, Clone, Copy)]
pub struct DeliveryConfig {
    pub instance: InstanceId,
    pub slots: u32,
    pub lease_renew_every: Duration,
    pub round_budget: Duration,
    pub poll_interval: Duration,
    pub idle_reclaim: Duration,
}

impl DeliveryConfig {
    pub fn new(instance: InstanceId) -> Self {
        Self {
            instance,
            slots: DEFAULT_SLOTS,
            lease_renew_every: LEASE_RENEW_EVERY,
            round_budget: ROUND_BUDGET,
            poll_interval: POLL_INTERVAL,
            idle_reclaim: IDLE_RECLAIM,
        }
    }
}

/// The collaborators that are not repositories.
pub struct DeliveryServices {
    pub drivers: Arc<dyn DriverRegistry>,
    pub internal: Vec<Arc<dyn InternalConsumer>>,
    pub egress: Arc<dyn EgressProvider>,
    pub secrets: Arc<dyn IntegrationSecrets>,
    pub entitlement: Arc<dyn DeliveryEntitlement>,
    pub ops: Arc<dyn OpsAlertWriter>,
    pub metrics: Arc<dyn ServiceMetrics>,
    pub clock: Arc<dyn Clock>,
}

/// How a dead letter replay ended: the event reached the destination and left the dead letter
/// queue. `content_expired` says the event had content that the metadata copy no longer carries,
/// so it was sent without it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ReplayOutcome {
    pub content_expired: bool,
}

/// Why a replay did not deliver; the dead letter stays parked in every case.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum ReplayError {
    #[error("destination or dead letter not found")]
    NotFound,
    #[error("no driver serves the destination")]
    NoDriver,
    #[error("the license does not cover the destination")]
    Unlicensed,
    #[error("the destination did not take the event: {0}")]
    Delivery(DeliveryError),
    #[error("the dead letter store is unavailable")]
    Unavailable,
}

/// A consumer inside the gateway that reads the event log through the same cursor, lease and retry
/// rules as a destination (design §8.22.1). It is never disabled by a request, never gated by a
/// license or a consent, and sees content only after the request's masks were applied.
pub trait InternalConsumer: Send + Sync {
    fn name(&self) -> &'static str;

    fn consumes(&self) -> &'static [EventKind];

    fn handle<'a>(
        &'a self,
        batch: &'a [IntegrationEvent],
    ) -> BoxFuture<'a, Result<(), DeliveryError>>;
}

const INTERNAL_BATCH: BatchPolicy = BatchPolicy {
    max_events: 256,
    max_bytes: 4 * 1024 * 1024,
    max_linger: Duration::ZERO,
};

const INTERNAL_CONSUMER_KEY: &str = "consumer";

/// What a round delivers to.
enum Target {
    Destination(Arc<dyn IntegrationDriver>),
    Internal(Arc<dyn InternalConsumer>),
}

impl Target {
    fn batch_policy(&self) -> BatchPolicy {
        match self {
            Target::Destination(driver) => driver.batch_policy(),
            Target::Internal(_) => INTERNAL_BATCH,
        }
    }

    fn is_internal(&self) -> bool {
        matches!(self, Target::Internal(_))
    }
}

/// The row of an internal consumer: its id is the UUIDv5 of its name, so every instance names the
/// same row and the same cursor.
pub fn internal_consumer_id(name: &str) -> IntegrationId {
    let mut hasher = Sha1::new();
    hasher.update(Uuid::NAMESPACE_URL.as_bytes());
    hasher.update(format!("litellm://internal-consumer/{name}").as_bytes());
    let digest = hasher.finalize();
    let mut bytes = [0u8; 16];
    for (slot, byte) in bytes.iter_mut().zip(digest.iter()) {
        *slot = *byte;
    }
    let id = uuid::Builder::from_bytes(bytes)
        .with_version(uuid::Version::Sha1)
        .with_variant(uuid::Variant::RFC4122)
        .into_uuid();
    IntegrationId::new(Ulid::from(id))
}

/// Makes sure the row of `consumer` exists, starting its cursor at the current watermark when it
/// is new. Safe to call from every instance at once: a row another instance just wrote is the
/// same row.
pub async fn ensure_internal_consumer<R: IntegrationRepo>(
    repo: &R,
    consumer: &dyn InternalConsumer,
) -> Result<IntegrationId, RepoError> {
    let id = internal_consumer_id(consumer.name());
    if repo.by_id(id).await?.is_some() {
        return Ok(id);
    }
    let rec = IntegrationRecord {
        id,
        kind: IntegrationKind::Internal,
        scope: IntegrationScope::Global,
        name: format!("internal:{}", consumer.name()),
        enabled: true,
        config: json!({ INTERNAL_CONSUMER_KEY: consumer.name() }),
        credential_id: None,
        event_kinds: consumer.consumes().to_vec(),
        suppress_inherited: false,
        content: ContentMode::None,
        version: 1,
        created_by: "system".to_owned(),
    };
    match repo.create(&rec).await {
        Ok(()) | Err(RepoError::Conflict) => Ok(id),
        Err(error) => Err(error),
    }
}

pub struct DeliveryWorker<E, C, D, R> {
    events: E,
    cursors: C,
    dlq: D,
    integrations: R,
    svc: DeliveryServices,
    cfg: DeliveryConfig,
}

/// Why a lease holder has to stop working on its destination.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Interrupt {
    LeaseLost,
    Budget,
    Shutdown,
}

/// How a round ends. `LeaseLost` skips the release: the lease is no longer ours.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Stop {
    Yield,
    LeaseLost,
}

impl From<Interrupt> for Stop {
    fn from(interrupt: Interrupt) -> Self {
        match interrupt {
            Interrupt::LeaseLost => Stop::LeaseLost,
            Interrupt::Budget | Interrupt::Shutdown => Stop::Yield,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Flow {
    Continue,
    CaughtUp,
}

/// A cursor lease with its renewal schedule, the round deadline and the shutdown signal.
struct Lease<'a, C> {
    cursors: &'a C,
    clock: &'a dyn Clock,
    cursor: ClaimedCursor,
    renew_every: Duration,
    next_renew: Instant,
    deadline: Instant,
    shutdown: &'a CancellationToken,
}

impl<C: CursorRepo> Lease<'_, C> {
    async fn renew(&mut self) -> Result<(), Interrupt> {
        self.next_renew = Instant::now() + self.renew_every;
        match self.cursors.renew(&self.cursor, self.clock.now()).await {
            Ok(()) => Ok(()),
            Err(CursorError::LeaseLost) => Err(Interrupt::LeaseLost),
            Err(error) => {
                tracing::warn!(integration = %self.cursor.integration_id, %error, "lease renewal failed");
                Ok(())
            }
        }
    }

    async fn checkpoint(&mut self) -> Result<(), Interrupt> {
        if self.shutdown.is_cancelled() {
            return Err(Interrupt::Shutdown);
        }
        if Instant::now() >= self.deadline {
            return Err(Interrupt::Budget);
        }
        if Instant::now() >= self.next_renew {
            self.renew().await?;
        }
        Ok(())
    }

    /// Runs `work`, renewing the lease on schedule, and gives up at the deadline, on shutdown
    /// or as soon as a renewal finds the lease taken over.
    async fn guard<F: Future>(&mut self, work: F) -> Result<F::Output, Interrupt> {
        tokio::pin!(work);
        loop {
            tokio::select! {
                output = &mut work => return Ok(output),
                () = tokio::time::sleep_until(self.next_renew) => self.renew().await?,
                () = tokio::time::sleep_until(self.deadline) => return Err(Interrupt::Budget),
                () = self.shutdown.cancelled() => return Err(Interrupt::Shutdown),
            }
        }
    }
}

struct Round<'a, C> {
    lease: Lease<'a, C>,
    rec: IntegrationRecord,
    target: Target,
    consented: BTreeSet<OrgId>,
    cursor: u64,
    breaker: BreakerSnapshot,
    worked: bool,
}

/// The next batch and where the cursor stands once it is delivered.
struct Plan {
    batch: Vec<IntegrationEvent>,
    to: u64,
    /// Fewer events than the driver would take: worth waiting `max_linger` for more.
    partial: bool,
}

impl<E, C, D, R> DeliveryWorker<E, C, D, R>
where
    E: EventLogRepo + 'static,
    C: CursorRepo + 'static,
    D: DlqRepo + 'static,
    R: IntegrationRepo + 'static,
{
    pub fn new(
        events: E,
        cursors: C,
        dlq: D,
        integrations: R,
        svc: DeliveryServices,
        cfg: DeliveryConfig,
    ) -> Self {
        Self {
            events,
            cursors,
            dlq,
            integrations,
            svc,
            cfg,
        }
    }

    /// Serves destinations until `shutdown`, then lets every round release its lease. Each
    /// destination runs as its own task, so a round waiting for a database connection never
    /// holds up the others or the leasing loop.
    pub fn run(self: Arc<Self>, shutdown: CancellationToken) -> BoxFuture<'static, ()> {
        Box::pin(async move { self.run_loop(shutdown).await })
    }

    /// Sends the dead letter `seq` of `integration` to its destination once, from the stored
    /// metadata copy, and removes it from the queue when the destination takes it. The event log
    /// row is not consulted: it may be gone by retention.
    pub async fn replay(
        &self,
        integration: IntegrationId,
        seq: u64,
    ) -> Result<ReplayOutcome, ReplayError> {
        let rec = self
            .integrations
            .by_id(integration)
            .await
            .map_err(store_failure)?
            .ok_or(ReplayError::NotFound)?;
        if !permits(
            self.svc.entitlement.as_ref(),
            rec.kind,
            &scope_key(&rec.scope),
        ) {
            return Err(ReplayError::Unlicensed);
        }
        let target = self.target_of(&rec).ok_or(ReplayError::NoDriver)?;
        let entry = self
            .dlq
            .replay(integration, seq)
            .await
            .map_err(store_failure)?;
        let sent = tokio::time::timeout(
            self.cfg.round_budget,
            self.attempt(&rec, &target, std::slice::from_ref(&entry.event)),
        )
        .await
        .unwrap_or(Err(DeliveryError::Retryable { retry_after: None }));
        sent.map_err(ReplayError::Delivery)?;
        self.svc
            .metrics
            .integration_delivery(rec.kind.id(), DeliveryOutcome::Delivered);
        match self.dlq.discard(integration, seq).await {
            Ok(()) | Err(RepoError::NotFound) => {}
            Err(error) => {
                tracing::warn!(integration = %integration, seq, %error, "replayed dead letter was not removed");
            }
        }
        Ok(ReplayOutcome {
            content_expired: entry.had_content,
        })
    }

    async fn run_loop(self: &Arc<Self>, shutdown: CancellationToken) {
        let mut rounds: JoinSet<bool> = JoinSet::new();
        let mut dirty = true;
        let mut last_claim = Instant::now();
        let mut seen_watermark = None;
        while !shutdown.is_cancelled() {
            let free = self.free_slots(rounds.len());
            if free > 0 && (dirty || last_claim.elapsed() >= self.cfg.idle_reclaim) {
                dirty = false;
                last_claim = Instant::now();
                for claimed in self.claim(free).await {
                    let worker = Arc::clone(self);
                    let token = shutdown.clone();
                    rounds.spawn(async move { worker.serve(claimed, &token).await });
                }
            }
            tokio::select! {
                () = shutdown.cancelled() => break,
                Some(done) = rounds.join_next(), if !rounds.is_empty() => {
                    dirty |= Self::round_worked(done);
                }
                () = tokio::time::sleep(self.cfg.poll_interval) => {
                    dirty |= self.watermark_moved(&mut seen_watermark).await;
                }
            }
        }
        while rounds.join_next().await.is_some() {}
    }

    fn round_worked(done: Result<bool, tokio::task::JoinError>) -> bool {
        done.unwrap_or_else(|error| {
            tracing::error!(%error, "a delivery round panicked");
            false
        })
    }

    fn free_slots(&self, busy: usize) -> u32 {
        let slots = usize::try_from(self.cfg.slots).unwrap_or(usize::MAX);
        u32::try_from(slots.saturating_sub(busy)).unwrap_or(u32::MAX)
    }

    async fn claim(&self, slots: u32) -> Vec<ClaimedCursor> {
        match self
            .cursors
            .claim(self.cfg.instance, slots, self.svc.clock.now())
            .await
        {
            Ok(claimed) => claimed,
            Err(error) => {
                tracing::warn!(%error, "destination claim failed");
                Vec::new()
            }
        }
    }

    async fn watermark_moved(&self, seen: &mut Option<u64>) -> bool {
        match self.events.watermark().await {
            Ok(now) if *seen != Some(now) => {
                *seen = Some(now);
                true
            }
            Ok(_) => false,
            Err(error) => {
                tracing::warn!(%error, "event log watermark unavailable");
                false
            }
        }
    }

    /// One round on one destination. Returns whether the cursor moved.
    async fn serve(&self, claimed: ClaimedCursor, shutdown: &CancellationToken) -> bool {
        let (stop, worked) = match self.prepare(claimed, shutdown).await {
            Ok(mut round) => {
                let stop = self.drive(&mut round).await;
                (stop, round.worked)
            }
            Err(stop) => (stop, false),
        };
        if stop != Stop::LeaseLost {
            self.release(&claimed).await;
        }
        worked
    }

    fn target_of(&self, rec: &IntegrationRecord) -> Option<Target> {
        if rec.kind != IntegrationKind::Internal {
            return self
                .svc
                .drivers
                .integration(rec.kind)
                .map(Target::Destination);
        }
        let name = rec.config.get(INTERNAL_CONSUMER_KEY)?.as_str()?;
        self.svc
            .internal
            .iter()
            .find(|consumer| consumer.name() == name)
            .map(|consumer| Target::Internal(Arc::clone(consumer)))
    }

    async fn release(&self, claimed: &ClaimedCursor) {
        match self.cursors.release(claimed).await {
            Ok(()) | Err(CursorError::LeaseLost) => {}
            Err(error) => {
                tracing::warn!(integration = %claimed.integration_id, %error, "lease release failed");
            }
        }
    }

    async fn prepare<'a>(
        &'a self,
        claimed: ClaimedCursor,
        shutdown: &'a CancellationToken,
    ) -> Result<Round<'a, C>, Stop> {
        let rec = match self.integrations.by_id(claimed.integration_id).await {
            Ok(Some(rec)) if rec.enabled => rec,
            Ok(_) => return Err(Stop::Yield),
            Err(error) => {
                tracing::warn!(integration = %claimed.integration_id, %error, "destination unreadable");
                return Err(Stop::Yield);
            }
        };
        if !permits(
            self.svc.entitlement.as_ref(),
            rec.kind,
            &scope_key(&rec.scope),
        ) {
            return Err(self.defer(&claimed, &rec).await);
        }
        let Some(target) = self.target_of(&rec) else {
            return Err(self
                .pause(&claimed, claimed.breaker, &rec, "no_driver")
                .await);
        };
        let consented = self.consented(&rec).await?;
        Ok(Round {
            lease: Lease {
                cursors: &self.cursors,
                clock: self.svc.clock.as_ref(),
                cursor: claimed,
                renew_every: self.cfg.lease_renew_every,
                next_renew: Instant::now() + self.cfg.lease_renew_every,
                deadline: Instant::now() + self.cfg.round_budget,
                shutdown,
            },
            rec,
            target,
            consented,
            cursor: claimed.cursor_seq,
            breaker: claimed.breaker,
            worked: false,
        })
    }

    /// Parks a destination the license does not cover: no failure, no dead letter, the cursor
    /// stays and the destination is looked at again shortly.
    async fn defer(&self, claimed: &ClaimedCursor, rec: &IntegrationRecord) -> Stop {
        let retry_at = recheck_at(self.svc.clock.now());
        match self.cursors.defer_unlicensed(claimed, retry_at).await {
            Ok(()) => Stop::Yield,
            Err(error) => self.cursor_stop(rec, &error),
        }
    }

    async fn consented(&self, rec: &IntegrationRecord) -> Result<BTreeSet<OrgId>, Stop> {
        if rec.scope != IntegrationScope::Global || rec.kind == IntegrationKind::Internal {
            return Ok(BTreeSet::new());
        }
        self.integrations
            .consenting_orgs(rec.id)
            .await
            .map_err(|error| {
                tracing::warn!(integration = %rec.id, %error, "consents unreadable");
                Stop::Yield
            })
    }

    async fn drive(&self, round: &mut Round<'_, C>) -> Stop {
        loop {
            match self.step(round).await {
                Ok(Flow::Continue) => {}
                Ok(Flow::CaughtUp) => return Stop::Yield,
                Err(stop) => return stop,
            }
        }
    }

    async fn step(&self, round: &mut Round<'_, C>) -> Result<Flow, Stop> {
        round.lease.checkpoint().await?;
        let watermark = self.watermark().await?;
        if round.cursor >= watermark {
            self.rotate_if_idle(round).await?;
            return Ok(Flow::CaughtUp);
        }
        let policy = round.target.batch_policy();
        let mut plan = self.plan(round, watermark, policy).await?;
        if plan.partial && !policy.max_linger.is_zero() {
            round
                .lease
                .guard(tokio::time::sleep(policy.max_linger))
                .await?;
            let watermark = self.watermark().await?;
            plan = self.plan(round, watermark, policy).await?;
        }
        if plan.batch.is_empty() {
            self.move_cursor(round, plan.to, round.breaker).await?;
        } else {
            self.deliver(round, plan).await?;
        }
        Ok(Flow::Continue)
    }

    async fn watermark(&self) -> Result<u64, Stop> {
        self.events.watermark().await.map_err(|error| {
            tracing::warn!(%error, "event log watermark unavailable");
            Stop::Yield
        })
    }

    async fn plan(
        &self,
        round: &Round<'_, C>,
        watermark: u64,
        policy: BatchPolicy,
    ) -> Result<Plan, Stop> {
        let limit = u32::try_from(policy.max_events.max(1)).unwrap_or(u32::MAX);
        let query = RangeQuery {
            scope: round.rec.scope,
            kinds: round.rec.event_kinds.clone(),
            after_seq: round.cursor,
            up_to_seq: watermark,
            limit,
        };
        let read = self.events.read_range(&query).await.map_err(|error| {
            tracing::warn!(integration = %round.rec.id, %error, "event log range unreadable");
            Stop::Yield
        })?;
        Ok(assemble(
            read,
            limit,
            watermark,
            &Reach {
                scope: &round.rec.scope,
                id: round.rec.id,
                consented: &round.consented,
                internal: round.target.is_internal(),
            },
            policy,
        ))
    }

    /// A destination with nothing to send still goes behind the others in the claim order.
    async fn rotate_if_idle(&self, round: &Round<'_, C>) -> Result<(), Stop> {
        if round.worked {
            return Ok(());
        }
        match self
            .cursors
            .advance(&round.lease.cursor, round.cursor, round.breaker)
            .await
        {
            Ok(()) => Ok(()),
            Err(error) => Err(self.cursor_stop(&round.rec, &error)),
        }
    }

    async fn move_cursor(
        &self,
        round: &mut Round<'_, C>,
        to: u64,
        breaker: BreakerSnapshot,
    ) -> Result<(), Stop> {
        match self.cursors.advance(&round.lease.cursor, to, breaker).await {
            Ok(()) => {
                round.cursor = to;
                round.breaker = breaker;
                round.worked = true;
                Ok(())
            }
            Err(error) => Err(self.cursor_stop(&round.rec, &error)),
        }
    }

    fn cursor_stop(&self, rec: &IntegrationRecord, error: &CursorError) -> Stop {
        match error {
            CursorError::LeaseLost => Stop::LeaseLost,
            other => {
                tracing::warn!(integration = %rec.id, error = %other, "cursor write failed");
                Stop::Yield
            }
        }
    }

    async fn deliver(&self, round: &mut Round<'_, C>, plan: Plan) -> Result<(), Stop> {
        let now = self.svc.clock.now();
        match admit(&round.breaker, now, &INTEGRATION_BREAKER) {
            Admit::Yes => {}
            Admit::Probe => round.breaker = begin_probe(round.breaker, now, &INTEGRATION_BREAKER),
            Admit::No { .. } => {
                self.svc
                    .metrics
                    .integration_delivery(round.rec.kind.id(), DeliveryOutcome::CircuitOpen);
                return Err(Stop::Yield);
            }
        }
        let mut batch = plan.batch;
        loop {
            let sent = match round
                .lease
                .guard(self.attempt(&round.rec, &round.target, &batch))
                .await
            {
                Ok(result) => result,
                Err(Interrupt::Budget) => Err(DeliveryError::Retryable { retry_after: None }),
                Err(other) => return Err(other.into()),
            };
            match sent {
                Ok(()) => return self.succeed(round, &batch, plan.to).await,
                Err(DeliveryError::PermanentEvent { index }) => {
                    let Some(rejected) = rejected_index(index, batch.len()) else {
                        return self.isolate(round, &batch, plan.to).await;
                    };
                    self.park(round, &batch.remove(rejected)).await?;
                    if batch.is_empty() {
                        return self.move_cursor(round, plan.to, round.breaker).await;
                    }
                }
                Err(error) => return Err(self.fail(round, error).await),
            }
        }
    }

    async fn attempt(
        &self,
        rec: &IntegrationRecord,
        target: &Target,
        batch: &[IntegrationEvent],
    ) -> Result<(), DeliveryError> {
        let driver = match target {
            Target::Internal(consumer) => return consumer.handle(batch).await,
            Target::Destination(driver) => driver.as_ref(),
        };
        let endpoint = endpoint_of(&rec.config).ok_or(DeliveryError::PermanentBatch {
            reason: "endpoint_missing",
        })?;
        let secrets = self.svc.secrets.open(rec).await.map_err(secret_failure)?;
        let egress = self
            .svc
            .egress
            .egress_for(&rec.scope, &endpoint, rec.credential_id)
            .map_err(EgressError::delivery_error)?;
        let cfg = ResolvedConfig {
            id: rec.id,
            kind: rec.kind,
            scope: rec.scope,
            config: rec.config.clone(),
            secrets,
        };
        let cx = DeliveryCx {
            cfg: &cfg,
            egress: egress.as_ref(),
            now: self.svc.clock.now(),
        };
        driver.send(&cx, batch).await
    }

    async fn succeed(
        &self,
        round: &mut Round<'_, C>,
        batch: &[IntegrationEvent],
        to: u64,
    ) -> Result<(), Stop> {
        let now = self.svc.clock.now();
        let breaker = record(round.breaker, now, true, &INTEGRATION_BREAKER);
        self.move_cursor(round, to, breaker).await?;
        let kind = round.rec.kind.id();
        self.svc
            .metrics
            .integration_delivery(kind, DeliveryOutcome::Delivered);
        if let Some(lag) = batch.last().and_then(|event| lag_of(event, now)) {
            self.svc.metrics.integration_lag(kind, lag);
        }
        Ok(())
    }

    async fn park(&self, round: &Round<'_, C>, event: &IntegrationEvent) -> Result<(), Stop> {
        let entry = DlqEntry {
            event: event.clone(),
            reason: "rejected by the destination".to_owned(),
            attempts: 1,
            parked_at: self.svc.clock.now(),
            had_content: event.content.is_some(),
        };
        self.dlq.push(round.rec.id, &entry).await.map_err(|error| {
            tracing::error!(integration = %round.rec.id, seq = event.seq, %error, "dead letter write failed");
            Stop::Yield
        })?;
        self.svc.metrics.integration_dlq(round.rec.kind.id());
        self.svc
            .metrics
            .integration_delivery(round.rec.kind.id(), DeliveryOutcome::PermanentEvent);
        Ok(())
    }

    /// The destination refused the batch without naming an event: halves it until the bad
    /// events are known, parks them and moves the cursor over everything that was resolved. A
    /// search that has to stop leaves the cursor behind the first unresolved event and backs
    /// off, or pauses the destination when it is misconfigured.
    async fn isolate(
        &self,
        round: &mut Round<'_, C>,
        batch: &[IntegrationEvent],
        to: u64,
    ) -> Result<(), Stop> {
        let mut probe = RoundProbe {
            worker: self,
            round: &mut *round,
            interrupt: None,
        };
        let outcome = bisect(batch, &mut probe).await;
        let interrupt = probe.interrupt;
        for event in batch
            .iter()
            .filter(|event| outcome.poisoned.contains(&event.seq))
        {
            self.park(round, event).await?;
        }
        if let Some(interrupt) = interrupt {
            return Err(interrupt.into());
        }
        if !outcome.stopped() {
            return if outcome.delivered.is_empty() {
                self.move_cursor(round, to, round.breaker).await
            } else {
                self.succeed(round, batch, to).await
            };
        }
        if let Some(resolved) = resolved_through(batch, &outcome) {
            self.move_cursor(round, resolved, round.breaker).await?;
        }
        Err(match outcome.refused {
            Some(reason) => {
                self.pause(&round.lease.cursor, round.breaker, &round.rec, reason)
                    .await
            }
            None => {
                let error = DeliveryError::Retryable {
                    retry_after: outcome.retry_after,
                };
                self.retry(round, error, outcome.retry_after).await
            }
        })
    }

    async fn fail(&self, round: &mut Round<'_, C>, error: DeliveryError) -> Stop {
        match error {
            DeliveryError::PermanentBatch { reason } => {
                self.pause(&round.lease.cursor, round.breaker, &round.rec, reason)
                    .await
            }
            DeliveryError::Retryable { retry_after } => self.retry(round, error, retry_after).await,
            DeliveryError::PermanentEvent { .. } => self.retry(round, error, None).await,
        }
    }

    async fn retry(
        &self,
        round: &mut Round<'_, C>,
        error: DeliveryError,
        retry_after: Option<Duration>,
    ) -> Stop {
        let now = self.svc.clock.now();
        let breaker = record(round.breaker, now, false, &INTEGRATION_BREAKER);
        round.breaker = breaker;
        self.svc
            .metrics
            .integration_delivery(round.rec.kind.id(), DeliveryOutcome::Retryable);
        let outcome = FailureRecord {
            next_attempt_at: next_attempt(&breaker, now, retry_after),
            breaker,
            error: error.to_string(),
            pause: false,
        };
        match self.cursors.fail(&round.lease.cursor, outcome).await {
            Ok(()) => Stop::Yield,
            Err(failure) => self.cursor_stop(&round.rec, &failure),
        }
    }

    /// Stops delivering to a destination the operator has to fix and raises the alert.
    async fn pause(
        &self,
        claimed: &ClaimedCursor,
        breaker: BreakerSnapshot,
        rec: &IntegrationRecord,
        reason: &'static str,
    ) -> Stop {
        let kind = rec.kind.id();
        self.svc
            .metrics
            .integration_delivery(kind, DeliveryOutcome::PermanentBatch);
        let outcome = FailureRecord {
            next_attempt_at: self.svc.clock.now(),
            breaker,
            error: format!("permanent batch failure: {reason}"),
            pause: true,
        };
        if let Err(failure) = self.cursors.fail(claimed, outcome).await {
            return self.cursor_stop(rec, &failure);
        }
        let alert = OpsAlert {
            alert_type: AlertType::IntegrationMisconfigured,
            level: AlertType::IntegrationMisconfigured.default_level(),
            org: scope_owner(&rec.scope),
            summary: format!("integration {} ({kind}) is misconfigured: {reason}", rec.id),
            detail: json!({ "integration_id": rec.id.to_string(), "kind": kind, "reason": reason }),
        };
        if let Err(error) = self.svc.ops.emit(&alert).await {
            tracing::warn!(integration = %rec.id, %error, "misconfigured alert was not written");
        }
        Stop::Yield
    }
}

/// The batch's sends during a bisection: each probe renews the lease on schedule and gives up at
/// the round deadline like any other send. A lost lease or a shutdown ends the search as a
/// failed probe and is reported through `interrupt`.
struct RoundProbe<'a, 'r, E, C, D, R> {
    worker: &'a DeliveryWorker<E, C, D, R>,
    round: &'a mut Round<'r, C>,
    interrupt: Option<Interrupt>,
}

impl<E, C, D, R> Probe for RoundProbe<'_, '_, E, C, D, R>
where
    E: EventLogRepo + 'static,
    C: CursorRepo + 'static,
    D: DlqRepo + 'static,
    R: IntegrationRepo + 'static,
{
    fn send<'a>(
        &'a mut self,
        events: &'a [IntegrationEvent],
    ) -> BoxFuture<'a, Result<(), DeliveryError>> {
        Box::pin(async move {
            let round = &mut *self.round;
            let sent = round
                .lease
                .guard(self.worker.attempt(&round.rec, &round.target, events))
                .await;
            match sent {
                Ok(result) => result,
                Err(Interrupt::Budget) => Err(DeliveryError::Retryable { retry_after: None }),
                Err(other) => {
                    self.interrupt = Some(other);
                    Err(DeliveryError::Retryable { retry_after: None })
                }
            }
        })
    }
}

/// The seq of the last event of the longest leading run of `batch` the search resolved.
fn resolved_through(batch: &[IntegrationEvent], outcome: &BisectOutcome) -> Option<u64> {
    batch
        .iter()
        .take_while(|event| {
            outcome.delivered.contains(&event.seq) || outcome.poisoned.contains(&event.seq)
        })
        .last()
        .map(|event| event.seq)
}

fn store_failure(error: RepoError) -> ReplayError {
    match error {
        RepoError::NotFound => ReplayError::NotFound,
        other => {
            tracing::warn!(error = %other, "dead letter store failed");
            ReplayError::Unavailable
        }
    }
}

/// The event of a `PermanentEvent` the batch can name; `None` when the driver cannot tell which
/// event was rejected and the batch holds more than one.
fn rejected_index(index: Option<usize>, len: usize) -> Option<usize> {
    match index {
        Some(i) if i < len => Some(i),
        None if len == 1 => Some(0),
        _ => None,
    }
}

fn secret_failure(error: SecretOpenError) -> DeliveryError {
    match error {
        SecretOpenError::Unavailable => DeliveryError::Retryable { retry_after: None },
        SecretOpenError::OriginNotAllowed => DeliveryError::PermanentBatch {
            reason: "credential_origin_refused",
        },
        SecretOpenError::NotFound
        | SecretOpenError::Invalid
        | SecretOpenError::ReferenceNotAllowed => DeliveryError::PermanentBatch {
            reason: "credential_unusable",
        },
    }
}

fn after(t: Timestamp, d: Duration) -> Timestamp {
    t.checked_add(d).unwrap_or(Timestamp::MAX)
}

/// While the breaker is open the destination is not tried before the open period ends (the
/// cursor's `next_attempt_at` is where a claim rebuilds `open_until` from); a server
/// `Retry-After` can only push that later. Otherwise exponential backoff with jitter.
fn next_attempt(
    breaker: &BreakerSnapshot,
    now: Timestamp,
    retry_after: Option<Duration>,
) -> Timestamp {
    if breaker.state == BreakerState::Closed {
        let attempt = breaker.consecutive_failures.saturating_sub(1);
        return after(now, backoff(attempt, retry_after, jitter_permille()));
    }
    let open_until = breaker.open_until.unwrap_or(now);
    match retry_after {
        Some(server) => open_until.max(after(now, server.min(RETRY_AFTER_CAP))),
        None => open_until,
    }
}

fn jitter_permille() -> u16 {
    let draw = rand::rngs::OsRng.next_u32() % (MAX_JITTER_PERMILLE + 1);
    u16::try_from(draw).unwrap_or(0)
}

fn lag_of(event: &IntegrationEvent, now: Timestamp) -> Option<Duration> {
    match &event.body {
        EventBody::Usage(usage) => Duration::try_from(usage.event_at.duration_until(now)).ok(),
        EventBody::Other(_) => None,
    }
}

/// Who the batch is for: a destination only gets what its scope, the consents and the request's
/// controls allow, an internal consumer gets every event a request did not mask (§8.19.5).
struct Reach<'a> {
    scope: &'a IntegrationScope,
    id: IntegrationId,
    consented: &'a BTreeSet<OrgId>,
    internal: bool,
}

impl Reach<'_> {
    fn admits(&self, event: &IntegrationEvent) -> bool {
        self.internal
            || (delivers_to(self.scope, event, &|org| self.consented.contains(&org))
                && !event.left_out_of(self.id))
    }

    fn masked(&self, event: IntegrationEvent) -> IntegrationEvent {
        if self.internal {
            event.masked_or_withheld()
        } else {
            event.masked()
        }
    }
}

/// Cuts the next batch out of what a range read returned. `to` is where the cursor stands once
/// the batch is delivered: the last event taken while more deliverable events wait, otherwise
/// the end of what was read (the watermark when the read found the end of the range).
fn assemble(
    read: Vec<IntegrationEvent>,
    limit: u32,
    watermark: u64,
    reach: &Reach<'_>,
    policy: BatchPolicy,
) -> Plan {
    let exhausted = read.len() < usize::try_from(limit).unwrap_or(usize::MAX);
    let read_end = read.last().map_or(watermark, |event| event.seq);
    let mut deliverable: Vec<IntegrationEvent> = read
        .into_iter()
        .filter(|event| reach.admits(event))
        .map(|event| reach.masked(event))
        .collect();
    let (taken, bytes) = fit(&deliverable, policy);
    let rest = deliverable.split_off(taken);
    let to = match deliverable.last() {
        Some(last) if !rest.is_empty() => last.seq,
        _ if exhausted => watermark,
        _ => read_end,
    };
    let partial = exhausted
        && !deliverable.is_empty()
        && rest.is_empty()
        && deliverable.len() < policy.max_events
        && bytes < policy.max_bytes;
    Plan {
        batch: deliverable,
        to,
        partial,
    }
}

/// How many leading events fit the policy (at least one) and their serialized size.
fn fit(events: &[IntegrationEvent], policy: BatchPolicy) -> (usize, usize) {
    let mut bytes = 0usize;
    let mut taken = 0usize;
    for event in events {
        let size = serde_json::to_vec(event).map_or(0, |encoded| encoded.len());
        if taken > 0
            && (taken >= policy.max_events || bytes.saturating_add(size) > policy.max_bytes)
        {
            break;
        }
        bytes = bytes.saturating_add(size);
        taken += 1;
    }
    (taken, bytes)
}
