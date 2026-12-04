//! Session affinity of a smart router group in the call pipeline (design §8.24.1): a session keeps
//! its group, the pinned group is authorized again on every reuse, and a pin store that fails is
//! a session without a pin. The store is an in-memory implementation of the `SmartAffinity` port;
//! its Redis form is covered in `infra_redis::smart_affinity`.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use futures_util::future::BoxFuture;
use litellm_app::router::smart::complexity::ComplexityStrategy;
use litellm_app::router::smart::hook::{
    SmartCtx, SmartError, SmartRuntime, SmartStrategy, StrategyDecision,
};
use litellm_domain::admission::models::ModelGroupKind;
use litellm_domain::ids::{ModelGroupId, OrgId};
use litellm_domain::smart_routing::decision::Cause;
use litellm_domain::smart_routing::profile::RouterKind;
use litellm_ports::config::RouterProfileRow;
use litellm_ports::smart_state::{AffinityEntry, SmartAffinity, SmartStateError};
use litellm_test_suite::tenant::GroupPolicy;

use super::rig::{Rig, STUB, chat, closed_base};
use super::success::PRICED_MODEL;
use crate::app::admission::e2e::Setup;
use crate::support::bounded;

const SESSION: (&str, &str) = ("x-litellm-session-id", "session-1");
const PROFILE_TTL: Duration = Duration::from_secs(600);

#[derive(Default)]
struct MemAffinity {
    pins: Mutex<BTreeMap<(String, String, String), AffinityEntry>>,
    reads: Mutex<Vec<Duration>>,
    writes: AtomicUsize,
    failing: Mutex<bool>,
}

impl MemAffinity {
    fn key(router: ModelGroupId, org: OrgId, session: &str) -> (String, String, String) {
        (router.to_string(), org.to_string(), session.to_owned())
    }

    fn fail(&self) {
        *self.failing.lock().unwrap_or_else(PoisonError::into_inner) = true;
    }

    fn failing(&self) -> bool {
        *self.failing.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn pin(&self, router: ModelGroupId, org: OrgId, session: &str, entry: AffinityEntry) {
        self.pins
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .insert(Self::key(router, org, session), entry);
    }
}

impl SmartAffinity for MemAffinity {
    fn get<'a>(
        &'a self,
        router: ModelGroupId,
        org: OrgId,
        session: &'a str,
        ttl: Duration,
    ) -> BoxFuture<'a, Result<Option<AffinityEntry>, SmartStateError>> {
        Box::pin(async move {
            if self.failing() {
                return Err(SmartStateError::Unavailable);
            }
            self.reads
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .push(ttl);
            Ok(self
                .pins
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .get(&Self::key(router, org, session))
                .cloned())
        })
    }

    fn set<'a>(
        &'a self,
        router: ModelGroupId,
        org: OrgId,
        session: &'a str,
        entry: &'a AffinityEntry,
        _: Duration,
    ) -> BoxFuture<'a, Result<(), SmartStateError>> {
        Box::pin(async move {
            if self.failing() {
                return Err(SmartStateError::Unavailable);
            }
            self.writes.fetch_add(1, Ordering::SeqCst);
            self.pin(router, org, session, entry.clone());
            Ok(())
        })
    }
}

/// Routes every call to `target` as `cause` and counts how often it was asked.
struct Counting {
    candidates: Vec<String>,
    target: String,
    cause: Cause,
    asked: Arc<AtomicUsize>,
}

impl SmartStrategy for Counting {
    fn candidate_groups(&self, _: &RouterProfileRow) -> Vec<String> {
        self.candidates.clone()
    }

    fn route<'a>(
        &'a self,
        _: &'a SmartCtx<'a>,
    ) -> BoxFuture<'a, Result<StrategyDecision, SmartError>> {
        Box::pin(async move {
            self.asked.fetch_add(1, Ordering::SeqCst);
            let mut decision = StrategyDecision::to(self.target.clone(), self.cause);
            decision.tier = Some("SIMPLE".to_owned());
            Ok(decision)
        })
    }
}

fn complexity_profile() -> serde_json::Value {
    serde_json::json!({
        "tiers": {
            "SIMPLE": "stubbed", "MEDIUM": "stubbed", "COMPLEX": "stubbed", "REASONING": "stubbed"
        },
        "session_affinity": true,
        "session_affinity_ttl_seconds": PROFILE_TTL.as_secs(),
    })
}

struct World {
    rig: Rig,
    store: Arc<MemAffinity>,
    asked: Arc<AtomicUsize>,
    router: ModelGroupId,
    revoked: ModelGroupId,
}

async fn world(case: &str, cause: Cause) -> World {
    let mut rig = Rig::open(case, Setup::default()).await;
    let mut revoked = None;
    for (name, granted) in [("stubbed", true), ("revoked", false)] {
        let group = rig
            .group_granted(name, ModelGroupKind::Exact, GroupPolicy::default(), granted)
            .await;
        rig.deployment(group, STUB, closed_base(), PRICED_MODEL)
            .await;
        if !granted {
            revoked = Some(group);
        }
    }
    let router = rig
        .smart_router_group_of("auto", "complexity", complexity_profile())
        .await;
    rig.publish().await;
    let store = Arc::new(MemAffinity::default());
    let asked = Arc::new(AtomicUsize::new(0));
    let strategy = Counting {
        candidates: vec!["stubbed".to_owned(), "revoked".to_owned()],
        target: "stubbed".to_owned(),
        cause,
        asked: Arc::clone(&asked),
    };
    rig.smart.set(Arc::new(
        SmartRuntime::new(BTreeMap::from([(
            RouterKind::Complexity,
            Arc::new(strategy) as Arc<dyn SmartStrategy>,
        )]))
        .with_affinity(Arc::clone(&store) as Arc<dyn SmartAffinity>),
    ));
    World {
        rig,
        store,
        asked,
        router,
        revoked: revoked.expect("the revoked group is created"),
    }
}

async fn causes(rig: &Rig) -> Vec<String> {
    let rows = sqlx::query!(
        r#"SELECT routing_decision AS "decision!" FROM spend_events
           WHERE kind = 'usage' AND origin = 'user' ORDER BY event_at"#
    )
    .fetch_all(&rig.stack.fx.h.pool)
    .await
    .unwrap();
    rows.iter()
        .map(|row| {
            row.decision["cause"]
                .as_str()
                .unwrap_or_default()
                .to_owned()
        })
        .collect()
}

#[tokio::test]
async fn session_affinity_reuses_the_target_and_refreshes_the_lifetime_by_the_profile_ttl() {
    bounded(async {
        let w = world("inf_saff_reuse", Cause::HeuristicScorer).await;

        w.rig.call(chat("auto"), &[SESSION]).await.unwrap();
        w.rig.call(chat("auto"), &[SESSION]).await.unwrap();

        assert_eq!(
            w.asked.load(Ordering::SeqCst),
            1,
            "the second turn is pinned"
        );
        assert_eq!(w.store.writes.load(Ordering::SeqCst), 1);
        assert_eq!(
            *w.store.reads.lock().unwrap_or_else(PoisonError::into_inner),
            vec![PROFILE_TTL, PROFILE_TTL]
        );
        assert_eq!(
            causes(&w.rig).await,
            vec![
                "heuristic_scorer".to_owned(),
                "session_affinity_pin".to_owned()
            ]
        );
        w.rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_call_without_a_session_id_is_never_pinned_or_remembered() {
    bounded(async {
        let w = world("inf_saff_no_session", Cause::HeuristicScorer).await;

        w.rig.call(chat("auto"), &[]).await.unwrap();
        w.rig.call(chat("auto"), &[]).await.unwrap();

        assert_eq!(w.asked.load(Ordering::SeqCst), 2);
        assert_eq!(w.store.writes.load(Ordering::SeqCst), 0);
        w.rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_pinned_group_the_caller_may_no_longer_use_breaks_the_affinity() {
    bounded(async {
        let w = world("inf_saff_revoked", Cause::HeuristicScorer).await;
        let org = w.rig.principal().await.org;
        w.store.pin(
            w.router,
            org,
            SESSION.1,
            AffinityEntry {
                target: w.revoked,
                tier: Some("COMPLEX".to_owned()),
            },
        );

        let response = w.rig.call(chat("auto"), &[SESSION]).await.unwrap();

        assert_eq!(response.headers.model_group, "stubbed");
        assert_eq!(
            w.asked.load(Ordering::SeqCst),
            1,
            "the pin was not honoured"
        );
        assert_eq!(causes(&w.rig).await, vec!["heuristic_scorer".to_owned()]);
        w.rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_pin_store_that_fails_degrades_to_classification_and_the_call_succeeds() {
    bounded(async {
        let w = world("inf_saff_store_down", Cause::HeuristicScorer).await;
        w.store.fail();

        let response = w.rig.call(chat("auto"), &[SESSION]).await.unwrap();

        assert_eq!(response.headers.model_group, "stubbed");
        assert_eq!(w.asked.load(Ordering::SeqCst), 1);
        assert_eq!(causes(&w.rig).await, vec!["heuristic_scorer".to_owned()]);
        w.rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_stand_in_decision_is_not_remembered_so_the_next_turn_classifies_again() {
    bounded(async {
        let w = world("inf_saff_stand_in", Cause::ClassifierFallback).await;

        w.rig.call(chat("auto"), &[SESSION]).await.unwrap();
        w.rig.call(chat("auto"), &[SESSION]).await.unwrap();

        assert_eq!(w.asked.load(Ordering::SeqCst), 2);
        assert_eq!(w.store.writes.load(Ordering::SeqCst), 0);
        w.rig.close().await;
    })
    .await;
}

const TEXT_ONLY_MODEL: &str = "gpt-3.5-turbo";

struct ImageWorld {
    rig: Rig,
    store: Arc<MemAffinity>,
    router: ModelGroupId,
    text_only: ModelGroupId,
}

/// A complexity router whose SIMPLE tier is a model without vision and whose other tiers see; the
/// session is already pinned to the SIMPLE group.
async fn image_world(case: &str, pin_override: bool) -> ImageWorld {
    let mut rig = Rig::open(case, Setup::default()).await;
    let mut text_only = None;
    for (name, model) in [("textonly", TEXT_ONLY_MODEL), ("seeing", PRICED_MODEL)] {
        let group = rig
            .group_granted(name, ModelGroupKind::Exact, GroupPolicy::default(), true)
            .await;
        rig.deployment(group, STUB, closed_base(), model).await;
        if name == "textonly" {
            text_only = Some(group);
        }
    }
    let router = rig
        .smart_router_group_of(
            "auto",
            "complexity",
            serde_json::json!({
                "tiers": {
                    "SIMPLE": "textonly", "MEDIUM": "seeing",
                    "COMPLEX": "seeing", "REASONING": "seeing"
                },
                "session_affinity": true,
                "session_affinity_ttl_seconds": PROFILE_TTL.as_secs(),
                "modality_routing": true,
                "modality_pin_override": pin_override,
            }),
        )
        .await;
    rig.publish().await;
    let store = Arc::new(MemAffinity::default());
    rig.smart.set(Arc::new(
        SmartRuntime::new(BTreeMap::from([(
            RouterKind::Complexity,
            Arc::new(ComplexityStrategy::new()) as Arc<dyn SmartStrategy>,
        )]))
        .with_affinity(Arc::clone(&store) as Arc<dyn SmartAffinity>),
    ));
    let text_only = text_only.expect("the text-only group is created");
    let org = rig.principal().await.org;
    store.pin(
        router,
        org,
        SESSION.1,
        AffinityEntry {
            target: text_only,
            tier: Some("SIMPLE".to_owned()),
        },
    );
    ImageWorld {
        rig,
        store,
        router,
        text_only,
    }
}

fn image_turn() -> serde_json::Value {
    serde_json::json!({
        "model": "auto",
        "messages": [{ "role": "user", "content": [
            { "type": "text", "text": "what is in this picture" },
            { "type": "image_url", "image_url": { "url": "data:image/png;base64,AAAA" } }
        ] }]
    })
}

#[tokio::test]
async fn an_image_turn_keeps_a_pinned_group_without_vision_when_modality_pin_override_is_off() {
    bounded(async {
        let w = image_world("inf_saff_image_pin_kept", false).await;

        let response = w.rig.call(image_turn(), &[SESSION]).await.unwrap();

        assert_eq!(response.headers.model_group, "textonly");
        assert_eq!(
            causes(&w.rig).await,
            vec!["session_affinity_pin".to_owned()]
        );
        w.rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn an_image_turn_displaces_a_pinned_group_without_vision_and_leaves_the_stored_pin() {
    bounded(async {
        let w = image_world("inf_saff_image_pin_override", true).await;

        let response = w.rig.call(image_turn(), &[SESSION]).await.unwrap();

        assert_eq!(response.headers.model_group, "seeing");
        assert_eq!(
            causes(&w.rig).await,
            vec!["modality_pin_override".to_owned()]
        );
        assert_eq!(
            w.store.writes.load(Ordering::SeqCst),
            0,
            "the pin of the session is left for the next text turn"
        );
        let text = w.rig.call(chat("auto"), &[SESSION]).await.unwrap();
        assert_eq!(text.headers.model_group, "textonly");
        let org = w.rig.principal().await.org;
        let kept = w
            .store
            .get(w.router, org, SESSION.1, PROFILE_TTL)
            .await
            .unwrap()
            .expect("the pin is still there");
        assert_eq!(kept.target, w.text_only);
        w.rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_text_turn_keeps_the_pin_when_modality_pin_override_is_on() {
    bounded(async {
        let w = image_world("inf_saff_text_pin_override_on", true).await;

        let response = w.rig.call(chat("auto"), &[SESSION]).await.unwrap();

        assert_eq!(response.headers.model_group, "textonly");
        assert_eq!(
            causes(&w.rig).await,
            vec!["session_affinity_pin".to_owned()]
        );
        w.rig.close().await;
    })
    .await;
}
