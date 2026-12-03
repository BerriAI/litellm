//! The `lgw:cxs` session state of the complexity router in the call pipeline (design §8.24.3):
//! `classification_mode = user_turn` keeps the tier a session was classified to and replays it on
//! the turns that only continue an agent loop. The store is the real Redis one and the sealer the
//! rig's team sealer; only a failing store is a stand-in. Another team or organization reads no
//! state, the stored value is sealed, its life is the shortest of the configured TTL and the
//! retention, and nothing is stored for a dry run, a stand-in decision or a zero retention.

use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use futures_util::future::BoxFuture;
use litellm_app::auth::Credentials;
use litellm_app::error::AppError;
use litellm_app::inference::{CallResponse, ChatEndpoint};
use litellm_app::router::smart::complexity::ComplexityStrategy;
use litellm_app::router::smart::complexity::classifier::{
    ClassifierCaller, ClassifierReply, ClassifierRequest, Classifiers,
};
use litellm_app::router::smart::complexity::session::SessionStates;
use litellm_app::router::smart::hook::{
    SmartFailure, SmartOutcome, SmartRequest, SmartRouting, SmartRuntime, SmartStrategy,
};
use litellm_app::subcall::{SubCallError, SubCallParent};
use litellm_domain::admission::models::ModelGroupKind;
use litellm_domain::cache::RetentionLimits;
use litellm_domain::ids::{ModelGroupId, OrgId, RouterProfileId, TeamId};
use litellm_domain::smart_routing::profile::RouterKind;
use litellm_infra_postgres::ids::to_uuid;
use litellm_infra_redis::{KeySpace, RedisSmartBreaker, RedisSmartSession};
use litellm_ports::blob::ChunkSealer;
use litellm_ports::cache::{RetentionError, RetentionSource};
use litellm_ports::smart_state::{SmartSession, SmartStateError};
use litellm_test_suite::redis::TestRedis;
use litellm_test_suite::tenant::GroupPolicy;
use litellm_util::secret::SecretValue;
use serde_json::{Value, json};
use ulid::Ulid;

use super::rig::{Rig, STUB, closed_base};
use super::success::PRICED_MODEL;
use crate::app::admission::e2e::Setup;
use crate::infra_redis::limiter::connect;
use crate::support::bounded;

const SESSION: (&str, &str) = ("x-litellm-session-id", "session-1");
const FIRST_ASK: &str = "audit-trail hello";
const LATER_ASK: &str = "hello";

/// The real Redis session store that a test can take down.
struct Flaky {
    inner: RedisSmartSession,
    down: AtomicBool,
}

impl Flaky {
    fn is_down(&self) -> bool {
        self.down.load(Ordering::SeqCst)
    }
}

impl SmartSession for Flaky {
    fn get<'a>(
        &'a self,
        profile: RouterProfileId,
        org: OrgId,
        session: &'a str,
    ) -> BoxFuture<'a, Result<Option<Vec<u8>>, SmartStateError>> {
        if self.is_down() {
            return Box::pin(std::future::ready(Err(SmartStateError::Unavailable)));
        }
        self.inner.get(profile, org, session)
    }

    fn put<'a>(
        &'a self,
        profile: RouterProfileId,
        org: OrgId,
        session: &'a str,
        sealed: &'a [u8],
        ttl: Duration,
    ) -> BoxFuture<'a, Result<(), SmartStateError>> {
        if self.is_down() {
            return Box::pin(std::future::ready(Err(SmartStateError::Unavailable)));
        }
        self.inner.put(profile, org, session, sealed, ttl)
    }
}

struct Retention(RetentionLimits);

impl RetentionSource for Retention {
    fn limits<'a>(
        &'a self,
        _: OrgId,
        _: TeamId,
    ) -> BoxFuture<'a, Result<RetentionLimits, RetentionError>> {
        Box::pin(std::future::ready(Ok(self.0)))
    }
}

/// A classifier model that never answers in time.
struct TimesOut;

impl ClassifierCaller for TimesOut {
    fn call<'a>(
        &'a self,
        _: &'a SubCallParent,
        _: &'a ClassifierRequest,
    ) -> BoxFuture<'a, Result<ClassifierReply, SubCallError>> {
        Box::pin(std::future::ready(Err(SubCallError::Timeout)))
    }
}

/// The real smart routing with every request marked as a dry run (`test-routing`).
struct DryRun(SmartRuntime);

impl SmartRouting for DryRun {
    fn candidates(
        &self,
        snapshot: &litellm_app::config::Snapshot,
        principal: &litellm_app::auth::Principal,
        router: &litellm_ports::config::ModelGroupRow,
    ) -> Result<Vec<ModelGroupId>, SmartFailure> {
        self.0.candidates(snapshot, principal, router)
    }

    fn route<'a>(
        &'a self,
        mut request: SmartRequest<'a>,
    ) -> BoxFuture<'a, Result<SmartOutcome, SmartFailure>> {
        request.dry_run = true;
        self.0.route(request)
    }
}

struct World {
    rig: Rig,
    store: Arc<Flaky>,
    groups: Vec<ModelGroupId>,
    _breaker_redis: Option<TestRedis>,
}

#[derive(Default)]
struct Options {
    profile: Value,
    retention: RetentionLimits,
    failing_classifier: bool,
    dry_run: bool,
}

fn profile(extra: &Value) -> Value {
    let mut profile = json!({
        "tiers": {
            "SIMPLE": "cheap", "MEDIUM": "cheap", "COMPLEX": "strong", "REASONING": "strong"
        },
        "classification_mode": "user_turn",
        "keyword_tier_rules": [{ "keywords": ["audit-trail"], "tier": "REASONING" }]
    });
    if let (Some(base), Some(extra)) = (profile.as_object_mut(), extra.as_object()) {
        base.extend(extra.clone());
    }
    profile
}

async fn open(case: &str, options: Options) -> World {
    let mut rig = Rig::open(case, Setup::default()).await;
    let mut groups = Vec::new();
    for name in ["cheap", "strong"] {
        let group = rig
            .group_granted(name, ModelGroupKind::Exact, GroupPolicy::default(), true)
            .await;
        rig.deployment(group, STUB, closed_base(), PRICED_MODEL)
            .await;
        groups.push(group);
    }
    groups.push(
        rig.smart_router_group_of("auto", "complexity", profile(&options.profile))
            .await,
    );
    rig.publish().await;
    let store = Arc::new(Flaky {
        inner: RedisSmartSession::new(
            connect(&rig._health).await,
            KeySpace::new(rig._health.prefix()),
        ),
        down: AtomicBool::new(false),
    });
    let sessions = SessionStates::new(
        Arc::clone(&store) as Arc<dyn SmartSession>,
        Arc::clone(&rig.semantic_sealer) as Arc<dyn ChunkSealer>,
        Arc::new(Retention(options.retention)),
    );
    let mut strategy = ComplexityStrategy::new().with_sessions(sessions);
    let mut breaker_redis = None;
    if options.failing_classifier {
        let redis = TestRedis::new(&format!("{case}-breaker")).unwrap();
        let breaker = RedisSmartBreaker::new(connect(&redis).await, KeySpace::new(redis.prefix()));
        strategy = strategy.with_classifiers(Classifiers::new(
            Arc::new(TimesOut) as Arc<dyn ClassifierCaller>,
            Arc::new(breaker),
        ));
        breaker_redis = Some(redis);
    }
    let runtime = SmartRuntime::new(BTreeMap::from([(
        RouterKind::Complexity,
        Arc::new(strategy) as Arc<dyn SmartStrategy>,
    )]));
    if options.dry_run {
        rig.smart.set(Arc::new(DryRun(runtime)));
    } else {
        rig.smart.set(Arc::new(runtime));
    }
    World {
        rig,
        store,
        groups,
        _breaker_redis: breaker_redis,
    }
}

fn human(text: &str) -> Value {
    json!({ "role": "user", "content": text })
}

/// What an agent loop adds between two human asks: a tool call and its result.
fn tool_round() -> Vec<Value> {
    vec![
        json!({
            "role": "assistant", "content": null,
            "tool_calls": [{
                "id": "call-1", "type": "function",
                "function": { "name": "lookup", "arguments": "{}" }
            }]
        }),
        json!({ "role": "tool", "tool_call_id": "call-1", "content": "found" }),
    ]
}

fn conversation(messages: Vec<Value>) -> Value {
    json!({ "model": "auto", "messages": messages })
}

fn first_turn(ask: &str) -> Value {
    conversation(vec![human(ask)])
}

/// One human ask followed by a tool round: the newest turn is not a human ask.
fn continuation(ask: &str) -> Value {
    let mut messages = vec![human(ask)];
    messages.extend(tool_round());
    conversation(messages)
}

async fn call_as(
    rig: &Rig,
    secret: &SecretValue,
    body: Value,
) -> Result<CallResponse<ChatEndpoint>, AppError> {
    let mut inbound = rig.inbound(body, &[SESSION]);
    inbound.creds = Some(Credentials::Bearer(secret.clone()));
    rig.pipe.run(inbound).await
}

/// The routing decisions of the calls so far, oldest first.
async fn decisions(rig: &Rig) -> Vec<Value> {
    sqlx::query!(
        r#"SELECT routing_decision AS "decision!" FROM spend_events
           WHERE kind = 'usage' AND origin = 'user' ORDER BY event_at"#
    )
    .fetch_all(rig.pg())
    .await
    .unwrap()
    .into_iter()
    .map(|row| row.decision)
    .collect()
}

async fn last_cause(rig: &Rig) -> String {
    decisions(rig)
        .await
        .last()
        .and_then(|decision| decision["cause"].as_str())
        .unwrap()
        .to_owned()
}

/// Every `lgw:cxs` key of the case.
async fn state_keys(rig: &Rig) -> Vec<String> {
    let prefix: String = rig
        ._health
        .prefix()
        .chars()
        .flat_map(|c| {
            if matches!(c, '\\' | '*' | '?' | '[' | ']') {
                vec!['\\', c]
            } else {
                vec![c]
            }
        })
        .collect();
    let mut conn = rig._health.connection().await.unwrap();
    redis::cmd("KEYS")
        .arg(format!("{prefix}cxs:*"))
        .query_async(&mut conn)
        .await
        .unwrap()
}

async fn pttl_ms(rig: &Rig, key: &str) -> i64 {
    let mut conn = rig._health.connection().await.unwrap();
    redis::cmd("PTTL")
        .arg(key)
        .query_async(&mut conn)
        .await
        .unwrap()
}

async fn stored(rig: &Rig, key: &str) -> Vec<u8> {
    let mut conn = rig._health.connection().await.unwrap();
    redis::cmd("GET")
        .arg(key)
        .query_async(&mut conn)
        .await
        .unwrap()
}

/// The secret of a key of another team of the caller's organization, or of another organization
/// that is granted the same groups.
async fn foreign_key(world: &mut World, other_org: bool) -> SecretValue {
    use litellm_app::admin::keys::OwnerRef;
    use litellm_domain::authz::Role;

    use crate::app::keys::{body, request};

    let fx = &world.rig.stack.fx;
    let org = if other_org {
        fx.h.org("other-org").await
    } else {
        fx.org
    };
    let team = fx.h.team(org, "other-team").await;
    let user = fx.h.user("other-holder@example.test", None).await;
    let actor = fx.h.member(user, org, Some(team), Role::Member).await;
    let issued = fx
        .keys
        .create(
            &actor,
            request(team, OwnerRef::User(user)),
            "other-key",
            &body("other-key"),
        )
        .await
        .unwrap();
    if other_org {
        for group in &world.groups {
            sqlx::query!(
                "INSERT INTO grants (id, model_group_id, org_id, team_id, project_id, created_by_user_id) \
             VALUES ($1, $2, $3, $4, $5, $6)",
                to_uuid(Ulid::new()),
                to_uuid(group.ulid()),
                Some(to_uuid(org.ulid())),
                None::<uuid::Uuid>,
                None::<uuid::Uuid>,
                to_uuid(fx.owner.ulid())
            )
            .execute(&fx.h.pool)
            .await
            .unwrap();
        }
    }
    world.rig.publish().await;
    issued.secret
}

#[tokio::test]
async fn a_continuation_turn_replays_the_held_tier_and_a_human_ask_classifies_again() {
    bounded(async {
        let world = open("inf_cxs_replay", Options::default()).await;
        let rig = &world.rig;

        let ask = rig.call(first_turn(FIRST_ASK), &[SESSION]).await.unwrap();
        assert_eq!(ask.headers.model_group, "strong");
        assert_eq!(last_cause(rig).await, "literal_keyword_match");

        let replayed = rig.call(continuation(FIRST_ASK), &[SESSION]).await.unwrap();
        assert_eq!(replayed.headers.model_group, "strong");
        assert_eq!(last_cause(rig).await, "user_turn_continuation");

        let mut history = vec![human(FIRST_ASK)];
        history.extend(tool_round());
        history.extend([
            json!({ "role": "assistant", "content": "done" }),
            human(LATER_ASK),
        ]);
        let reclassified = rig
            .call(conversation(history.clone()), &[SESSION])
            .await
            .unwrap();
        assert_eq!(reclassified.headers.model_group, "cheap");
        assert_eq!(last_cause(rig).await, "heuristic_scorer");

        history.extend(tool_round());
        let held_again = rig.call(conversation(history), &[SESSION]).await.unwrap();
        assert_eq!(
            held_again.headers.model_group, "cheap",
            "the tier of the newest human ask is the one held now"
        );
        assert_eq!(last_cause(rig).await, "user_turn_continuation");
        world.rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_continuation_turn_without_a_session_id_classifies_normally() {
    bounded(async {
        let world = open("inf_cxs_no_session", Options::default()).await;
        let rig = &world.rig;

        rig.call(first_turn(FIRST_ASK), &[]).await.unwrap();
        rig.call(continuation(FIRST_ASK), &[]).await.unwrap();

        assert_eq!(last_cause(rig).await, "literal_keyword_match");
        assert!(state_keys(rig).await.is_empty());
        world.rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn another_team_of_the_organization_sees_no_state_and_is_not_refused() {
    bounded(async {
        let mut world = open("inf_cxs_other_team", Options::default()).await;
        let other = foreign_key(&mut world, false).await;
        let rig = &world.rig;
        rig.call(first_turn(FIRST_ASK), &[SESSION]).await.unwrap();
        assert_eq!(state_keys(rig).await.len(), 1);

        let routed = call_as(rig, &other, continuation(LATER_ASK))
            .await
            .expect("an unopenable state is no state, never an error");

        assert_eq!(
            routed.headers.model_group, "cheap",
            "the other team's turn is classified, not given the held REASONING tier"
        );
        assert_ne!(last_cause(rig).await, "user_turn_continuation");
        world.rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn another_organization_with_the_same_session_id_neither_reads_nor_overwrites_the_state() {
    bounded(async {
        let mut world = open("inf_cxs_other_org", Options::default()).await;
        let other = foreign_key(&mut world, true).await;
        let rig = &world.rig;
        rig.call(first_turn(FIRST_ASK), &[SESSION]).await.unwrap();

        let foreign = call_as(rig, &other, continuation(LATER_ASK)).await.unwrap();
        assert_eq!(foreign.headers.model_group, "cheap");
        assert_ne!(last_cause(rig).await, "user_turn_continuation");
        assert_eq!(
            state_keys(rig).await.len(),
            2,
            "each organization keeps its own key"
        );

        let own = rig.call(continuation(FIRST_ASK), &[SESSION]).await.unwrap();
        assert_eq!(own.headers.model_group, "strong");
        assert_eq!(last_cause(rig).await, "user_turn_continuation");
        world.rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn the_stored_state_is_sealed_under_the_team_key_with_the_session_as_associated_data() {
    bounded(async {
        let world = open("inf_cxs_sealed", Options::default()).await;
        let rig = &world.rig;
        rig.call(first_turn(FIRST_ASK), &[SESSION]).await.unwrap();

        let keys = state_keys(rig).await;
        assert_eq!(keys.len(), 1, "{keys:?}");
        let blob = stored(rig, &keys[0]).await;
        let contains = |needle: &[u8]| blob.windows(needle.len()).any(|window| window == needle);
        assert!(!contains(b"REASONING"), "the tier is not in the clear");
        assert!(!contains(b"tier"), "no field name is in the clear");

        let profile = keys[0]
            .split_once("{profile:")
            .and_then(|(_, rest)| rest.split_once('}'))
            .map(|(id, _)| id.to_owned())
            .unwrap();
        let aad = |session: &str| {
            format!(
                "lgw:cxs:{}:{profile}:{}:{session}",
                rig.stack.fx.team,
                rig.org()
            )
        };
        let opened = rig
            .semantic_sealer
            .open(rig.stack.fx.team, aad(SESSION.1).as_bytes(), &blob)
            .await
            .unwrap();
        assert_eq!(
            serde_json::from_slice::<Value>(&opened).unwrap(),
            json!({ "tier": "REASONING" })
        );
        assert!(
            rig.semantic_sealer
                .open(rig.stack.fx.team, aad("another-session").as_bytes(), &blob)
                .await
                .is_err(),
            "the session is part of the associated data"
        );
        world.rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn the_state_lives_for_the_shortest_of_the_configured_ttl_and_the_retention() {
    bounded(async {
        let minutes = |m: u64| Duration::from_secs(60 * m);
        let rows = [
            (
                "configured_longer_than_org",
                3600,
                Some(minutes(2)),
                None,
                120,
            ),
            (
                "configured_longer_than_team",
                3600,
                None,
                Some(minutes(1)),
                60,
            ),
            (
                "configured_shorter_than_both",
                45,
                Some(minutes(10)),
                Some(minutes(10)),
                45,
            ),
        ];
        for (name, configured, org, team, expected_s) in rows {
            let world = open(
                &format!("inf_cxs_ttl_{name}"),
                Options {
                    profile: json!({ "session_affinity_ttl_seconds": configured }),
                    retention: RetentionLimits { org, team },
                    ..Options::default()
                },
            )
            .await;
            let rig = &world.rig;

            rig.call(first_turn(FIRST_ASK), &[SESSION]).await.unwrap();

            let keys = state_keys(rig).await;
            assert_eq!(keys.len(), 1, "{name}");
            let left = pttl_ms(rig, &keys[0]).await;
            let expected_ms = expected_s * 1000;
            assert!(
                left > expected_ms - 10_000 && left <= expected_ms,
                "{name}: {left} ms left, expected up to {expected_ms}"
            );
            world.rig.close().await;
        }
    })
    .await;
}

#[tokio::test]
async fn a_zero_retention_stores_nothing_and_the_next_turn_classifies_again() {
    bounded(async {
        let world = open(
            "inf_cxs_zero_retention",
            Options {
                retention: RetentionLimits {
                    org: Some(Duration::ZERO),
                    team: None,
                },
                ..Options::default()
            },
        )
        .await;
        let rig = &world.rig;

        rig.call(first_turn(FIRST_ASK), &[SESSION]).await.unwrap();
        rig.call(continuation(FIRST_ASK), &[SESSION]).await.unwrap();

        assert!(state_keys(rig).await.is_empty());
        assert_eq!(last_cause(rig).await, "literal_keyword_match");
        world.rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_redis_failure_degrades_to_classifying_and_never_fails_the_call() {
    bounded(async {
        let world = open("inf_cxs_redis_down", Options::default()).await;
        let rig = &world.rig;
        rig.call(first_turn(FIRST_ASK), &[SESSION]).await.unwrap();
        assert_eq!(state_keys(rig).await.len(), 1);

        world.store.down.store(true, Ordering::SeqCst);

        let unreadable = rig
            .call(continuation(FIRST_ASK), &[SESSION])
            .await
            .expect("an unreadable state is no state");
        assert_eq!(unreadable.headers.model_group, "strong");
        assert_eq!(last_cause(rig).await, "literal_keyword_match");
        let unwritable = rig
            .call(first_turn(LATER_ASK), &[SESSION])
            .await
            .expect("an unwritable state does not fail the call");
        assert_eq!(unwritable.headers.model_group, "cheap");
        world.rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_dry_run_routing_saves_no_state() {
    bounded(async {
        let world = open(
            "inf_cxs_dry_run",
            Options {
                dry_run: true,
                ..Options::default()
            },
        )
        .await;
        let rig = &world.rig;

        let routed = rig.call(first_turn(FIRST_ASK), &[SESSION]).await.unwrap();

        assert_eq!(routed.headers.model_group, "strong");
        assert!(state_keys(rig).await.is_empty());
        world.rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_stand_in_decision_of_a_failed_classifier_saves_no_state() {
    bounded(async {
        let world = open(
            "inf_cxs_stand_in",
            Options {
                profile: json!({
                    "classifier_type": "llm",
                    "classifier_fallback": "heuristic",
                    "classifier_llm_config": { "model": "cls" },
                    "keyword_tier_rules": []
                }),
                failing_classifier: true,
                ..Options::default()
            },
        )
        .await;
        let rig = &world.rig;

        rig.call(first_turn(LATER_ASK), &[SESSION]).await.unwrap();

        assert_eq!(last_cause(rig).await, "classifier_fallback");
        assert!(
            state_keys(rig).await.is_empty(),
            "the next turn must classify again, not replay a stand-in"
        );
        world.rig.close().await;
    })
    .await;
}
