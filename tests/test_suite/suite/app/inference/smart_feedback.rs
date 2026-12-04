//! What the adaptive router learns from the calls it routed (design §8.24.4), through the call
//! pipeline. The session context store is an in-memory implementation of the `AdaptiveSessions`
//! port (its Redis form is covered in `infra_redis::smart_adaptive_session`), and the sealer binds
//! its output to the team and the AAD the way the team data key does without a key store: what
//! these cases pin is that the context is sealed before it is stored, opened only by its own team,
//! kept for the shortest lifetime, and that nothing of it can fail the call.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use futures_util::future::BoxFuture;
use litellm_app::router::smart::adaptive::{
    AdaptiveAccumulator, AdaptiveFlusher, AdaptiveStrategy, MIN_TIER_HEADER,
};
use litellm_app::router::smart::feedback::AdaptiveFeedback;
use litellm_app::router::smart::hook::{SmartRuntime, SmartStrategy};
use litellm_domain::admission::models::ModelGroupKind;
use litellm_domain::cache::RetentionLimits;
use litellm_domain::ids::{OrgId, RouterProfileId, TeamId};
use litellm_domain::router::UpstreamErrorClass;
use litellm_domain::smart_routing::adaptive::signals::{Signals, increments};
use litellm_domain::smart_routing::profile::RouterKind;
use litellm_infra_postgres::ids::to_uuid;
use litellm_ports::adaptive::{
    AdaptiveStore, AdaptiveStoreError, CellDelta, FlushReport, SessionTotals, SessionWrite,
    StoredCell,
};
use litellm_ports::blob::{ChunkSealer, SealFailure};
use litellm_ports::cache::{RetentionError, RetentionSource};
use litellm_ports::provider::UpstreamError;
use litellm_ports::smart_state::{AdaptiveSessions, SmartStateError};
use litellm_test_suite::tenant::GroupPolicy;
use serde_json::{Value, json};

use super::rig::{Rig, STUB, closed_base};
use super::success::PRICED_MODEL;
use crate::app::admission::e2e::Setup;
use crate::support::bounded;

const SESSION: (&str, &str) = ("x-litellm-session-id", "feedback-session");
const FLOOR: (&str, &str) = (MIN_TIER_HEADER, "3");
const DAY: Duration = Duration::from_secs(24 * 3600);

#[derive(Default)]
struct Recorded {
    cells: Mutex<Vec<CellDelta>>,
    sessions: Mutex<Vec<SessionWrite>>,
}

#[derive(Clone, Default)]
struct Recording(Arc<Recorded>);

impl Recording {
    fn sessions(&self) -> Vec<SessionWrite> {
        self.0
            .sessions
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }

    fn cells(&self) -> Vec<CellDelta> {
        self.0
            .cells
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }
}

impl AdaptiveStore for Recording {
    async fn flush_cells(&self, deltas: &[CellDelta]) -> Result<FlushReport, AdaptiveStoreError> {
        self.0
            .cells
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .extend(deltas.iter().cloned());
        Ok(FlushReport {
            applied: deltas.len() as u64,
            ..FlushReport::default()
        })
    }

    async fn cells(&self, _: RouterProfileId) -> Result<Vec<StoredCell>, AdaptiveStoreError> {
        Ok(Vec::new())
    }

    async fn session_totals(
        &self,
        _: RouterProfileId,
    ) -> Result<Vec<SessionTotals>, AdaptiveStoreError> {
        Ok(Vec::new())
    }

    async fn record_session(&self, write: &SessionWrite) -> Result<bool, AdaptiveStoreError> {
        self.0
            .sessions
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push(write.clone());
        Ok(true)
    }
}

/// The sealed bytes and the lifetime of each stored session, by owner and key.
type SessionEntries = BTreeMap<(String, String), (Vec<u8>, Duration)>;

#[derive(Default)]
struct MemSessions {
    entries: Mutex<SessionEntries>,
    failing: AtomicBool,
}

impl MemSessions {
    fn key(org: OrgId, session: &str) -> (String, String) {
        (org.to_string(), session.to_owned())
    }

    fn stored(&self, org: OrgId) -> Option<(Vec<u8>, Duration)> {
        self.entries
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .get(&Self::key(org, SESSION.1))
            .cloned()
    }

    fn put(&self, org: OrgId, bytes: Vec<u8>) {
        self.entries
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .insert(Self::key(org, SESSION.1), (bytes, DAY));
    }
}

impl AdaptiveSessions for MemSessions {
    fn get<'a>(
        &'a self,
        _: RouterProfileId,
        org: OrgId,
        session: &'a str,
    ) -> BoxFuture<'a, Result<Option<Vec<u8>>, SmartStateError>> {
        Box::pin(async move {
            if self.failing.load(Ordering::SeqCst) {
                return Err(SmartStateError::Unavailable);
            }
            Ok(self
                .entries
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .get(&Self::key(org, session))
                .map(|(bytes, _)| bytes.clone()))
        })
    }

    fn set<'a>(
        &'a self,
        _: RouterProfileId,
        org: OrgId,
        session: &'a str,
        sealed: &'a [u8],
        ttl: Duration,
    ) -> BoxFuture<'a, Result<(), SmartStateError>> {
        Box::pin(async move {
            if self.failing.load(Ordering::SeqCst) {
                return Err(SmartStateError::Unavailable);
            }
            self.entries
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .insert(Self::key(org, session), (sealed.to_vec(), ttl));
            Ok(())
        })
    }
}

/// Seals the way the team data key does as far as these cases can see: the output is not the
/// plaintext, and it opens only for the team and the AAD it was sealed with.
struct BoundSealer;

impl BoundSealer {
    fn prefix(team: TeamId, aad: &[u8]) -> Vec<u8> {
        format!("sealed|{team}|{}|", hex::encode(aad)).into_bytes()
    }
}

impl ChunkSealer for BoundSealer {
    fn seal<'a>(
        &'a self,
        team: TeamId,
        aad: &'a [u8],
        plain: &'a [u8],
    ) -> BoxFuture<'a, Result<Vec<u8>, SealFailure>> {
        Box::pin(async move {
            let mut out = Self::prefix(team, aad);
            out.extend(plain.iter().rev());
            Ok(out)
        })
    }

    fn open<'a>(
        &'a self,
        team: TeamId,
        aad: &'a [u8],
        sealed: &'a [u8],
    ) -> BoxFuture<'a, Result<Vec<u8>, SealFailure>> {
        Box::pin(async move {
            let prefix = Self::prefix(team, aad);
            let body = sealed
                .strip_prefix(prefix.as_slice())
                .ok_or(SealFailure::Failed)?;
            Ok(body.iter().rev().copied().collect())
        })
    }
}

struct Limits(RetentionLimits);

impl RetentionSource for Limits {
    fn limits<'a>(
        &'a self,
        _: OrgId,
        _: TeamId,
    ) -> BoxFuture<'a, Result<RetentionLimits, RetentionError>> {
        Box::pin(async move { Ok(self.0) })
    }
}

struct World {
    rig: Rig,
    store: Recording,
    sessions: Arc<MemSessions>,
    accumulator: Arc<AdaptiveAccumulator>,
}

async fn open(case: &str, limits: RetentionLimits) -> World {
    let mut rig = Rig::open(case, Setup::default()).await;
    for (name, tier) in [("weak", 1), ("strong", 3)] {
        let group = rig
            .group_granted(name, ModelGroupKind::Exact, GroupPolicy::default(), true)
            .await;
        rig.deployment(group, STUB, closed_base(), PRICED_MODEL)
            .await;
        sqlx::query!(
            "UPDATE model_groups SET routing_preferences = $2 WHERE id = $1",
            to_uuid(group.ulid()),
            json!({ "quality_tier": tier })
        )
        .execute(&rig.stack.fx.h.pool)
        .await
        .unwrap();
    }
    rig.smart_router_group_of(
        "auto",
        "adaptive",
        json!({"available_models": ["weak", "strong"]}),
    )
    .await;
    rig.publish().await;
    let store = Recording::default();
    let sessions = Arc::new(MemSessions::default());
    let accumulator = Arc::new(AdaptiveAccumulator::default());
    let feedback = AdaptiveFeedback::new(
        store.clone(),
        Arc::clone(&sessions) as Arc<dyn AdaptiveSessions>,
        Arc::new(BoundSealer),
        Arc::new(Limits(limits)),
        Arc::clone(&accumulator),
    );
    rig.smart.set(Arc::new(
        SmartRuntime::new(BTreeMap::from([(
            RouterKind::Adaptive,
            Arc::new(AdaptiveStrategy::new(
                store.clone(),
                Duration::from_secs(60),
            )) as Arc<dyn SmartStrategy>,
        )]))
        .with_feedback(RouterKind::Adaptive, Arc::new(feedback)),
    ));
    World {
        rig,
        store,
        sessions,
        accumulator,
    }
}

fn no_limits() -> RetentionLimits {
    RetentionLimits {
        org: None,
        team: None,
    }
}

/// A conversation of `turns` user messages answered in between, ending with `last`.
fn conversation(turns: usize, last: &str) -> Value {
    let mut messages = Vec::new();
    for turn in 0..turns {
        messages.push(
            json!({"role": "user", "content": format!("write a python script, part {turn}")}),
        );
        messages.push(json!({"role": "assistant", "content": format!("part {turn} done")}));
    }
    messages.push(json!({"role": "user", "content": last}));
    json!({ "model": "auto", "messages": messages })
}

/// Waits for the task a finished call hands its learning to.
async fn until(what: &str, mut done: impl FnMut() -> bool) {
    for _ in 0..200 {
        if done() {
            return;
        }
        tokio::time::sleep(Duration::from_millis(25)).await;
    }
    panic!("{what}");
}

async fn flushed(world: &World) -> Vec<CellDelta> {
    AdaptiveFlusher::new(Arc::clone(&world.accumulator), world.store.clone())
        .flush_once()
        .await;
    world.store.cells()
}

#[tokio::test]
async fn a_disengaged_follow_up_teaches_the_model_that_answered_the_turn_before() {
    bounded(async {
        let w = open("inf_feedback_disengaged", no_limits()).await;

        let org = w.rig.principal().await.org;
        w.rig
            .call(conversation(2, "now make it faster"), &[FLOOR, SESSION])
            .await
            .unwrap();
        until("the first turn is remembered", || {
            w.sessions.stored(org).is_some()
        })
        .await;
        w.rig
            .call(conversation(3, "never mind, forget it"), &[FLOOR, SESSION])
            .await
            .unwrap();
        // Every learned turn writes its snapshot (design 8.24.4: the counters add up), the first
        // one with no signal: the second turn is the second write.
        until("the second turn is learned from", || {
            w.store.sessions().len() == 2
        })
        .await;

        let deltas = flushed(&w).await;
        assert_eq!(deltas.len(), 1, "{deltas:?}");
        assert_eq!(deltas[0].model, "strong");
        let writes = w.store.sessions();
        assert_eq!(writes.len(), 2, "{writes:?}");
        assert_eq!(writes[0].signals, Signals::default());
        assert_eq!(writes[1].model, "strong");
        assert_eq!(writes[1].signals.disengagement, 1);
        assert_eq!(deltas[0].alpha, 0.0);
        assert_eq!(
            deltas[0].beta,
            increments(&writes[1].signals).1,
            "the cell and the session snapshot count the same signals"
        );
        assert_eq!(writes[1].turns, 1);
        assert_eq!(writes[1].turn, 2);
        assert_eq!(writes[1].terminal_status, None);
        w.rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_conversation_shorter_than_four_messages_records_no_signal_but_is_remembered() {
    bounded(async {
        let w = open("inf_feedback_short", no_limits()).await;
        let body = json!({"model": "auto", "messages": [
            {"role": "user", "content": "write a python script"},
            {"role": "assistant", "content": "done"},
            {"role": "user", "content": "never mind, forget it"},
        ]});

        w.rig.call(body, &[FLOOR, SESSION]).await.unwrap();
        let org = w.rig.principal().await.org;
        until("the turn is remembered", || {
            w.sessions.stored(org).is_some()
        })
        .await;

        assert!(flushed(&w).await.is_empty());
        assert!(w.store.sessions().is_empty());
        w.rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn the_remembered_context_is_sealed_for_the_team_and_lives_a_day_by_default() {
    bounded(async {
        let w = open("inf_feedback_sealed", no_limits()).await;
        let principal = w.rig.principal().await;

        w.rig
            .call(conversation(2, "now make it faster"), &[FLOOR, SESSION])
            .await
            .unwrap();
        until("the turn is remembered", || {
            w.sessions.stored(principal.org).is_some()
        })
        .await;

        let (bytes, ttl) = w.sessions.stored(principal.org).unwrap();
        assert!(
            bytes.starts_with(format!("sealed|{}|", principal.team).as_bytes()),
            "the context was stored without being sealed for the team"
        );
        assert_eq!(ttl, DAY);
        w.rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn the_lifetime_is_the_shortest_retention_and_a_zero_retention_keeps_nothing() {
    bounded(async {
        let short = open(
            "inf_feedback_ttl_short",
            RetentionLimits {
                org: Some(Duration::from_secs(7200)),
                team: Some(Duration::from_secs(3600)),
            },
        )
        .await;
        let principal = short.rig.principal().await;
        short
            .rig
            .call(conversation(2, "now make it faster"), &[FLOOR, SESSION])
            .await
            .unwrap();
        until("the turn is remembered", || {
            short.sessions.stored(principal.org).is_some()
        })
        .await;
        assert_eq!(
            short.sessions.stored(principal.org).unwrap().1,
            Duration::from_secs(3600)
        );
        short.rig.close().await;

        let zero = open(
            "inf_feedback_ttl_zero",
            RetentionLimits {
                org: None,
                team: Some(Duration::ZERO),
            },
        )
        .await;
        let call = zero
            .rig
            .call(conversation(2, "now make it faster"), &[FLOOR, SESSION])
            .await;
        assert!(
            call.is_ok(),
            "zero retention degrades, it does not fail the call"
        );
        tokio::time::sleep(Duration::from_millis(300)).await;
        assert!(zero.sessions.entries.lock().unwrap().is_empty());
        zero.rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_context_another_team_left_under_the_same_session_id_is_no_context_and_is_replaced() {
    bounded(async {
        let w = open("inf_feedback_other_team", no_limits()).await;
        let principal = w.rig.principal().await;
        let stranger = TeamId::new(ulid::Ulid::new());
        let planted = BoundSealer
            .seal(stranger, b"another-aad", br#"{"context":{}}"#)
            .await
            .unwrap();
        w.sessions.put(principal.org, planted.clone());

        let call = w
            .rig
            .call(conversation(3, "never mind, forget it"), &[FLOOR, SESSION])
            .await;
        assert!(call.is_ok());
        until("the context is replaced", || {
            w.sessions
                .stored(principal.org)
                .is_some_and(|(bytes, _)| bytes != planted)
        })
        .await;

        assert!(
            flushed(&w).await.is_empty(),
            "a context of another team teaches nothing"
        );
        let (bytes, _) = w.sessions.stored(principal.org).unwrap();
        assert!(bytes.starts_with(format!("sealed|{}|", principal.team).as_bytes()));
        w.rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_context_store_that_fails_skips_the_learning_and_never_fails_the_call() {
    bounded(async {
        let w = open("inf_feedback_store_down", no_limits()).await;
        w.sessions.failing.store(true, Ordering::SeqCst);

        let response = w
            .rig
            .call(conversation(3, "never mind, forget it"), &[FLOOR, SESSION])
            .await
            .unwrap();
        tokio::time::sleep(Duration::from_millis(300)).await;

        assert_eq!(response.headers.model_group, "strong");
        assert!(flushed(&w).await.is_empty());
        assert!(w.store.sessions().is_empty());
        w.rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn an_exhausted_upstream_is_counted_against_the_model_without_teaching_the_bandit() {
    bounded(async {
        let w = open("inf_feedback_exhausted", no_limits()).await;
        *w.rig
            .stub
            .fail
            .lock()
            .unwrap_or_else(PoisonError::into_inner) = Some(UpstreamError {
            class: UpstreamErrorClass::Server,
            status: Some(503),
            provider_code: None,
            retry_after: None,
            sent: true,
        });

        let outcome = w
            .rig
            .call(conversation(3, "write a python script"), &[FLOOR, SESSION])
            .await;
        assert!(outcome.is_err());
        until("the failure is counted", || !w.store.sessions().is_empty()).await;

        let writes = w.store.sessions();
        assert_eq!(writes.len(), 1, "{writes:?}");
        assert_eq!(writes[0].model, "strong");
        assert_eq!(writes[0].signals.exhaustion, 1);
        assert_eq!(writes[0].terminal_status, Some(503));
        assert_eq!(writes[0].turns, 0, "no reply was produced");
        assert!(
            flushed(&w).await.is_empty(),
            "exhaustion teaches no quality"
        );
        assert!(
            w.sessions.entries.lock().unwrap().is_empty(),
            "a failed call leaves no context"
        );
        w.rig.close().await;
    })
    .await;
}
