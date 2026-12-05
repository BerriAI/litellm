//! The controlled channels and the event mail settings (plan Task 64, design §8.22.3, §8.22.5):
//! PagerDuty, SendGrid and Resend request shapes, the reroute of an alert whose channel the
//! license does not cover, and the per-event mail switches.

use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use futures_util::future::BoxFuture;
use litellm_app::alerting::{
    ChannelEnv, ChannelResources, ChannelSender, DELIVERED, EMAIL_EVENT_DISABLED,
    REROUTED_UNLICENSED, RetryPolicy, channel_feature,
};
use litellm_app::license::{RuntimeDecision, RuntimeGate};
use litellm_domain::alerting::{AlertType, Level, PagerDutyArgs, pagerduty_presets, preset_fires};
use litellm_domain::ids::{ChannelId, OrgId};
use litellm_domain::integrations::DeliveryError;
use litellm_domain::license::feature::FeatureId;
use litellm_infra_alerting::{
    PagerDutyChannel, ResendChannel, SendGridChannel, SlackChannel, WebhookChannel,
};
use litellm_infra_postgres::ids::to_uuid;
use litellm_infra_postgres::integrations::PgOpsAlertWriter;
use litellm_ports::alerting::{
    AlertChannel, ChannelKind, ChannelRow, EmailEventSettings, EmailEventSettingsStore,
};
use litellm_ports::clock::Clock;
use litellm_test_suite::tenant::TenantFixture;
use litellm_util::secret::SecretValue;
use serde_json::{Value, json};
use ulid::Ulid;

use super::basic::{Capture, Db, HOOK, Now, cx, message};
use crate::support::bounded;

fn secrets(entries: &[(&str, &str)]) -> BTreeMap<String, SecretValue> {
    entries
        .iter()
        .map(|(name, value)| ((*name).to_owned(), SecretValue::new(*value)))
        .collect()
}

#[tokio::test]
async fn pagerduty_trigger_and_resolve_use_the_same_dedup_key() {
    let egress = Capture::answering(202);
    let config = json!({ "endpoint": "https://events.example.com/v2/enqueue" });
    let secrets = secrets(&[("routing_key", "rk-123")]);
    let mut msg = message(AlertType::OutageAlerts);
    msg.level = Level::Medium;
    msg.dedup_key = "outage:dep1".to_owned();
    let call = cx(&config, &secrets, egress.as_ref());
    PagerDutyChannel.send(&call, &msg).await.unwrap();
    msg.resolved = true;
    PagerDutyChannel.send(&call, &msg).await.unwrap();
    let bodies: Vec<Value> = egress
        .requests()
        .iter()
        .map(|req| serde_json::from_slice(req.body()).unwrap())
        .collect();
    assert_eq!(bodies.len(), 2);
    assert_eq!(bodies[0]["event_action"], "trigger");
    assert_eq!(bodies[1]["event_action"], "resolve");
    assert_eq!(bodies[0]["dedup_key"], "outage:dep1");
    assert_eq!(bodies[1]["dedup_key"], "outage:dep1");
    assert_eq!(bodies[0]["routing_key"], "rk-123");
    assert_eq!(bodies[0]["payload"]["severity"], "warning");
    assert_eq!(bodies[0]["payload"]["source"], "litellm-gateway");
}

#[tokio::test]
async fn pagerduty_without_routing_key_sends_nothing() {
    let egress = Capture::answering(202);
    let config = json!({ "endpoint": "https://events.example.com/v2/enqueue" });
    let none = BTreeMap::new();
    let outcome = PagerDutyChannel
        .send(
            &cx(&config, &none, egress.as_ref()),
            &message(AlertType::OutageAlerts),
        )
        .await;
    assert_eq!(
        outcome,
        Err(DeliveryError::PermanentBatch {
            reason: "missing_secret"
        })
    );
    assert!(egress.requests().is_empty());
}

#[test]
fn pagerduty_presets_encode_the_two_legacy_rules() {
    let args = PagerDutyArgs {
        failure_threshold: 7,
        failure_window: std::time::Duration::from_secs(11),
        hanging_after: std::time::Duration::from_secs(13),
        hanging_threshold: 17,
        hanging_window: std::time::Duration::from_secs(19),
    };
    let [failure, hanging] = pagerduty_presets(&args);
    assert_eq!(failure.name, "pagerduty_failure_rate");
    assert_eq!(failure.min_count, 7);
    assert_eq!(failure.window, args.failure_window);
    assert_eq!(failure.item_age, None);
    assert_eq!(hanging.name, "pagerduty_hanging");
    assert_eq!(hanging.min_count, 17);
    assert_eq!(hanging.window, args.hanging_window);
    assert_eq!(hanging.item_age, Some(args.hanging_after));
    assert!(preset_fires(&failure, 7));
    assert!(!preset_fires(&failure, 6));
}

#[tokio::test]
async fn sendgrid_and_resend_request_shapes() {
    let config = json!({
        "endpoint": "https://api.mail.example.com/send",
        "from": "alerts@example.com",
        "to": ["a@example.com", "b@example.com"],
    });
    let secrets = secrets(&[("api_key", "key-abc")]);
    let msg = message(AlertType::BudgetAlerts);

    let sendgrid = Capture::answering(202);
    SendGridChannel
        .send(&cx(&config, &secrets, sendgrid.as_ref()), &msg)
        .await
        .unwrap();
    let requests = sendgrid.requests();
    assert_eq!(requests[0].headers()["authorization"], "Bearer key-abc");
    assert!(requests[0].headers()["authorization"].is_sensitive());
    let body: Value = serde_json::from_slice(requests[0].body()).unwrap();
    assert_eq!(body["from"]["email"], "alerts@example.com");
    assert_eq!(
        body["personalizations"][1]["to"][0]["email"],
        "b@example.com"
    );
    assert_eq!(body["content"][0]["type"], "text/plain");
    assert!(body["subject"].as_str().unwrap().contains("budget_alerts"));

    let resend = Capture::answering(200);
    ResendChannel
        .send(&cx(&config, &secrets, resend.as_ref()), &msg)
        .await
        .unwrap();
    let requests = resend.requests();
    assert_eq!(requests[0].headers()["authorization"], "Bearer key-abc");
    let body: Value = serde_json::from_slice(requests[0].body()).unwrap();
    assert_eq!(body["from"], "alerts@example.com");
    assert_eq!(body["to"], json!(["a@example.com", "b@example.com"]));
    assert!(body["text"].as_str().unwrap().contains("scope=org/team"));

    let empty = json!({ "endpoint": "https://api.mail.example.com/send", "from": "a@example.com", "to": [] });
    let outcome = ResendChannel
        .send(&cx(&empty, &secrets, resend.as_ref()), &msg)
        .await;
    assert_eq!(
        outcome,
        Err(DeliveryError::PermanentBatch {
            reason: "no_recipients"
        })
    );
}

#[test]
fn only_the_controlled_kinds_need_a_license_feature() {
    assert_eq!(
        channel_feature(ChannelKind::PagerDuty),
        Some(FeatureId::AlertPagerduty)
    );
    assert_eq!(
        channel_feature(ChannelKind::SendGrid),
        Some(FeatureId::AlertEmailSendgrid)
    );
    assert_eq!(
        channel_feature(ChannelKind::Resend),
        Some(FeatureId::AlertEmailResend)
    );
    for kind in [
        ChannelKind::Slack,
        ChannelKind::Teams,
        ChannelKind::Webhook,
        ChannelKind::Smtp,
    ] {
        assert_eq!(channel_feature(kind), None);
    }
}

struct StubGate {
    decision: RuntimeDecision,
    calls: AtomicUsize,
}

impl StubGate {
    fn new(decision: RuntimeDecision) -> Arc<StubGate> {
        Arc::new(StubGate {
            decision,
            calls: AtomicUsize::new(0),
        })
    }
}

impl RuntimeGate for StubGate {
    fn runtime(&self, _f: FeatureId, _scope_key: &str) -> RuntimeDecision {
        self.calls.fetch_add(1, Ordering::SeqCst);
        self.decision
    }
}

struct PerChannel(HashMap<ChannelId, Arc<Capture>>);

impl ChannelEnv for PerChannel {
    fn open<'a>(
        &'a self,
        row: &'a ChannelRow,
    ) -> BoxFuture<'a, Result<ChannelResources, DeliveryError>> {
        Box::pin(async move {
            let egress = self.0.get(&row.id).cloned();
            match egress {
                Some(egress) => Ok(ChannelResources {
                    egress,
                    secrets: secrets(&[("routing_key", "rk"), ("api_key", "ak")]),
                }),
                None => Err(DeliveryError::PermanentBatch { reason: "unknown" }),
            }
        })
    }
}

struct Rig {
    db: Db,
    sender: ChannelSender,
    captures: HashMap<ChannelId, Arc<Capture>>,
}

async fn add_channel(db: &Db, kind: &str, config: Value, route_min: Option<&str>) -> ChannelId {
    let id = ChannelId::new(Ulid::new());
    sqlx::query!(
        "INSERT INTO alert_channels (id, kind, config) VALUES ($1, $2, $3)",
        to_uuid(id.ulid()),
        kind,
        config
    )
    .execute(&db.pool)
    .await
    .unwrap();
    if let Some(min) = route_min {
        sqlx::query!(
            "INSERT INTO alert_routes (id, alert_type, scope_type, min_level, channel_id)
             VALUES (gen_random_uuid(), '*', 'global', $1, $2)",
            min,
            to_uuid(id.ulid())
        )
        .execute(&db.pool)
        .await
        .unwrap();
    }
    id
}

fn mail_config() -> Value {
    json!({ "endpoint": HOOK, "from": "a@example.com", "to": ["x@example.com"] })
}

async fn rig(
    case: &str,
    decision: RuntimeDecision,
    kinds: &[(&str, Value, Option<&str>)],
) -> (Rig, Vec<ChannelId>, Arc<StubGate>) {
    let gate = StubGate::new(decision);
    let (rig, ids) = rig_with_gate(case, gate.clone(), kinds).await;
    (rig, ids, gate)
}

async fn rig_with_gate(
    case: &str,
    gate: Arc<dyn RuntimeGate>,
    kinds: &[(&str, Value, Option<&str>)],
) -> (Rig, Vec<ChannelId>) {
    let db = Db::open(case).await;
    let mut ids = Vec::new();
    let mut captures = HashMap::new();
    for (kind, config, route) in kinds {
        let id = add_channel(&db, kind, config.clone(), *route).await;
        captures.insert(id, Capture::answering(200));
        ids.push(id);
    }
    let clock: Arc<dyn Clock> = Arc::new(Now);
    let sender = ChannelSender::new(
        db.repo.clone(),
        vec![
            Arc::new(PagerDutyChannel),
            Arc::new(SendGridChannel),
            Arc::new(ResendChannel),
            Arc::new(WebhookChannel),
            Arc::new(SlackChannel),
        ],
        Arc::new(PerChannel(captures.clone())),
        Arc::new(PgOpsAlertWriter::new(&db.pools, clock.clone())),
        clock,
        RetryPolicy {
            retries: 0,
            wait_scale: 0.0,
        },
    )
    .with_license(gate, db.repo.clone())
    .with_email_events(db.repo.clone());
    (
        Rig {
            db,
            sender,
            captures,
        },
        ids,
    )
}

fn pd_config() -> Value {
    json!({ "endpoint": "https://events.example.com/v2/enqueue" })
}

fn hook_config() -> Value {
    json!({ "endpoint": HOOK })
}

async fn results(db: &Db, channel: ChannelId) -> Vec<String> {
    sqlx::query_scalar!(
        "SELECT result FROM alert_deliveries WHERE channel_id = $1 ORDER BY attempted_at, id",
        to_uuid(channel.ulid())
    )
    .fetch_all(&db.pool)
    .await
    .unwrap()
}

#[tokio::test]
async fn unlicensed_gated_route_also_reaches_core_channel() {
    bounded(async {
        let (rig, ids, _gate) = rig(
            "alert_reroute",
            RuntimeDecision::Skip,
            &[
                ("pagerduty", pd_config(), Some("low")),
                ("webhook", hook_config(), Some("low")),
            ],
        )
        .await;
        let (pd, core) = (ids[0], ids[1]);
        let outcome = rig
            .sender
            .send(pd, &message(AlertType::OutageAlerts))
            .await
            .unwrap();
        assert_eq!(outcome, REROUTED_UNLICENSED);
        assert!(rig.captures[&pd].requests().is_empty());
        assert_eq!(rig.captures[&core].requests().len(), 1);
        assert_eq!(results(&rig.db, pd).await, [REROUTED_UNLICENSED]);
        assert_eq!(results(&rig.db, core).await, [DELIVERED]);
        rig.db.close().await;
    })
    .await;
}

#[tokio::test]
async fn rerouted_alert_is_delivered_once_per_core_channel() {
    bounded(async {
        let (rig, ids, _gate) = rig(
            "alert_reroute_once",
            RuntimeDecision::Skip,
            &[
                ("pagerduty", pd_config(), Some("low")),
                ("sendgrid", mail_config(), Some("low")),
                ("webhook", hook_config(), Some("low")),
                ("slack", hook_config(), None),
            ],
        )
        .await;
        let msg = message(AlertType::OutageAlerts);
        rig.sender.send(ids[0], &msg).await.unwrap();
        rig.sender.send(ids[1], &msg).await.unwrap();
        assert_eq!(rig.captures[&ids[2]].requests().len(), 1);
        assert!(rig.captures[&ids[3]].requests().is_empty());
        assert!(rig.captures[&ids[0]].requests().is_empty());
        assert!(rig.captures[&ids[1]].requests().is_empty());
        rig.db.close().await;
    })
    .await;
}

#[tokio::test]
async fn reroute_uses_every_core_channel_when_no_route_reaches_the_level() {
    bounded(async {
        let (rig, ids, _gate) = rig(
            "alert_reroute_fallback",
            RuntimeDecision::Skip,
            &[
                ("pagerduty", pd_config(), Some("low")),
                ("webhook", hook_config(), Some("high")),
                ("slack", hook_config(), None),
            ],
        )
        .await;
        let mut msg = message(AlertType::LlmTooSlow);
        msg.level = Level::Low;
        rig.sender.send(ids[0], &msg).await.unwrap();
        assert_eq!(rig.captures[&ids[1]].requests().len(), 1);
        assert_eq!(rig.captures[&ids[2]].requests().len(), 1);
        rig.db.close().await;
    })
    .await;
}

#[tokio::test]
async fn licensed_gated_route_delivers_to_the_gated_channel_and_not_also_to_core_twice() {
    bounded(async {
        let (rig, ids, _gate) = rig(
            "alert_licensed",
            RuntimeDecision::Allowed,
            &[
                ("pagerduty", pd_config(), Some("low")),
                ("webhook", hook_config(), Some("low")),
            ],
        )
        .await;
        let outcome = rig
            .sender
            .send(ids[0], &message(AlertType::OutageAlerts))
            .await
            .unwrap();
        assert_eq!(outcome, DELIVERED);
        assert_eq!(rig.captures[&ids[0]].requests().len(), 1);
        assert!(rig.captures[&ids[1]].requests().is_empty());
        rig.db.close().await;
    })
    .await;
}

#[tokio::test]
async fn basic_channels_are_unaffected_by_license_state() {
    bounded(async {
        let (rig, ids, gate) = rig(
            "alert_basic_unlicensed",
            RuntimeDecision::Block,
            &[
                ("webhook", hook_config(), Some("low")),
                ("slack", hook_config(), Some("low")),
            ],
        )
        .await;
        for id in &ids {
            let outcome = rig
                .sender
                .send(*id, &message(AlertType::BudgetAlerts))
                .await
                .unwrap();
            assert_eq!(outcome, DELIVERED);
        }
        assert_eq!(gate.calls.load(Ordering::SeqCst), 0);
        rig.db.close().await;
    })
    .await;
}

#[tokio::test]
async fn event_email_settings_default_on_and_reset() {
    bounded(async {
        let db = Db::open("alert_email_settings").await;
        let org = OrgId::new(
            TenantFixture::insert_org_team_key(&db.pool)
                .await
                .unwrap()
                .org,
        );
        let repo = &db.repo;
        assert!(repo.enabled(None, "key_created").await.unwrap());
        assert!(repo.enabled(Some(org), "key_created").await.unwrap());
        repo.set(None, "key_created", false, None).await.unwrap();
        assert!(!repo.enabled(None, "key_created").await.unwrap());
        assert!(!repo.enabled(Some(org), "key_created").await.unwrap());
        repo.set(Some(org), "key_created", true, Some("custom"))
            .await
            .unwrap();
        assert!(repo.enabled(Some(org), "key_created").await.unwrap());
        assert!(!repo.enabled(None, "key_created").await.unwrap());
        repo.set(Some(org), "key_created", false, None)
            .await
            .unwrap();
        assert!(!repo.enabled(Some(org), "key_created").await.unwrap());
        repo.reset(Some(org)).await.unwrap();
        assert!(!repo.enabled(Some(org), "key_created").await.unwrap());
        repo.reset(None).await.unwrap();
        assert!(repo.enabled(None, "key_created").await.unwrap());
        assert!(repo.enabled(Some(org), "key_created").await.unwrap());
        db.close().await;
    })
    .await;
}

#[tokio::test]
async fn disabled_event_email_is_not_sent_and_budget_alerts_still_route() {
    bounded(async {
        let (rig, ids, _gate) = rig(
            "alert_email_event_off",
            RuntimeDecision::Allowed,
            &[
                ("sendgrid", mail_config(), Some("low")),
                ("webhook", hook_config(), Some("low")),
            ],
        )
        .await;
        rig.db
            .repo
            .set(None, "budget_alerts", false, None)
            .await
            .unwrap();
        let budget = message(AlertType::BudgetAlerts);
        let mail = rig.sender.send(ids[0], &budget).await.unwrap();
        let hook = rig.sender.send(ids[1], &budget).await.unwrap();
        assert_eq!(mail, EMAIL_EVENT_DISABLED);
        assert_eq!(hook, DELIVERED);
        assert!(rig.captures[&ids[0]].requests().is_empty());
        assert_eq!(rig.captures[&ids[1]].requests().len(), 1);
        let mut other = message(AlertType::OutageAlerts);
        other.dedup_key = "other".to_owned();
        assert_eq!(rig.sender.send(ids[0], &other).await.unwrap(), DELIVERED);
        assert_eq!(
            results(&rig.db, ids[0]).await,
            [EMAIL_EVENT_DISABLED, DELIVERED]
        );
        rig.db.close().await;
    })
    .await;
}

#[tokio::test]
async fn the_key_rotated_mail_is_off_until_switched_on_and_off_again_sends_none() {
    bounded(async {
        let (rig, ids, _gate) = rig(
            "alert_key_rotated_setting",
            RuntimeDecision::Allowed,
            &[("sendgrid", mail_config(), Some("low"))],
        )
        .await;
        let repo = &rig.db.repo;
        assert!(!repo.enabled(None, "key_rotated").await.unwrap());
        assert!(
            repo.enabled(None, "key_created").await.unwrap(),
            "the other event mails stay on by default"
        );
        let mut rotated = message(AlertType::KeyRotated);
        rotated.dedup_key = "rotated-default".to_owned();
        assert_eq!(
            rig.sender.send(ids[0], &rotated).await.unwrap(),
            EMAIL_EVENT_DISABLED
        );
        repo.set(None, "key_rotated", true, None).await.unwrap();
        rotated.dedup_key = "rotated-on".to_owned();
        assert_eq!(rig.sender.send(ids[0], &rotated).await.unwrap(), DELIVERED);
        repo.set(None, "key_rotated", false, None).await.unwrap();
        rotated.dedup_key = "rotated-off".to_owned();
        assert_eq!(
            rig.sender.send(ids[0], &rotated).await.unwrap(),
            EMAIL_EVENT_DISABLED
        );
        assert_eq!(rig.captures[&ids[0]].requests().len(), 1);
        rig.db.close().await;
    })
    .await;
}

struct OnlyFeature(FeatureId);

impl RuntimeGate for OnlyFeature {
    fn runtime(&self, feature: FeatureId, _scope_key: &str) -> RuntimeDecision {
        if feature == self.0 {
            RuntimeDecision::Allowed
        } else {
            RuntimeDecision::Skip
        }
    }
}

#[tokio::test]
async fn each_controlled_channel_is_delivered_only_under_its_own_license_feature() {
    bounded(async {
        let cases = [
            ("pagerduty", FeatureId::AlertPagerduty, pd_config()),
            ("sendgrid", FeatureId::AlertEmailSendgrid, mail_config()),
            ("resend", FeatureId::AlertEmailResend, mail_config()),
        ];
        let all = [
            FeatureId::AlertPagerduty,
            FeatureId::AlertEmailSendgrid,
            FeatureId::AlertEmailResend,
        ];
        for (kind, own, config) in cases {
            for licensed in all {
                let (rig, ids) = rig_with_gate(
                    "alert_own_feature",
                    Arc::new(OnlyFeature(licensed)),
                    &[
                        (kind, config.clone(), Some("low")),
                        ("webhook", hook_config(), Some("low")),
                    ],
                )
                .await;
                let outcome = rig
                    .sender
                    .send(ids[0], &message(AlertType::OutageAlerts))
                    .await
                    .unwrap();
                let (gated, core) = (
                    rig.captures[&ids[0]].requests(),
                    rig.captures[&ids[1]].requests(),
                );
                if licensed == own {
                    assert_eq!(outcome, DELIVERED, "{kind} licensed");
                    assert_eq!((gated.len(), core.len()), (1, 0), "{kind} licensed");
                } else {
                    assert_eq!(outcome, REROUTED_UNLICENSED, "{kind} under {licensed:?}");
                    assert_eq!(
                        (gated.len(), core.len()),
                        (0, 1),
                        "{kind} under {licensed:?}"
                    );
                }
                rig.db.close().await;
            }
        }
    })
    .await;
}
