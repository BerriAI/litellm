//! The key rotated mail (user ruling 61, 2026-12-05): a real rotation on PostgreSQL writes its
//! `key_lifecycle` events, the events become alerts as the router reads them, and the SMTP channel
//! mails a local TLS receiver.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use futures_util::future::BoxFuture;
use jiff::Timestamp;
use litellm_app::alerting::{
    ChannelEnv, ChannelResources, ChannelSender, DELIVERED, EMAIL_EVENTS_UNLICENSED, RetryPolicy,
    event_mail_feature,
};
use litellm_app::license::{RuntimeDecision, RuntimeGate};
use litellm_domain::alerting::{AlertEvent, AlertType, alert_of};
use litellm_domain::ids::{ApiKeyId, ChannelId, EventId, OrgId, TeamId};
use litellm_domain::integrations::{DeliveryError, EventBody, EventKind, IntegrationEvent};
use litellm_domain::license::feature::FeatureId;
use litellm_infra_alerting::SmtpChannel;
use litellm_infra_postgres::alerting::PgAlerts;
use litellm_infra_postgres::ids::{from_uuid, to_uuid};
use litellm_infra_postgres::integrations::PgOpsAlertWriter;
use litellm_ports::alerting::{
    AlertChannel, ChannelCx, ChannelKind, ChannelRow, RenderedAlert, address_sha256,
};
use litellm_ports::egress::{Egress, EgressError, EgressResponse};
use litellm_test_suite::fake_smtp::{FakeSmtp, TlsKind};
use litellm_util::secret::SecretValue;
use serde_json::json;

use crate::app::keys::{Fx, fixture};
use crate::support::{bounded, capture_logs};

const OWNER: &str = "rotated-owner@example.com";

/// The SMTP channel sends no HTTP request; an attempt would be a defect.
struct NoEgress;

impl Egress for NoEgress {
    fn send<'a>(
        &'a self,
        _req: http::Request<bytes::Bytes>,
    ) -> BoxFuture<'a, Result<EgressResponse, EgressError>> {
        panic!("the SMTP channel sent an HTTP request")
    }
}

/// The alerts the `key_lifecycle` rows of `key` stand for, in write order, with the `event` each
/// row names.
async fn key_alerts(fx: &Fx, key: ApiKeyId) -> Vec<(String, AlertEvent)> {
    let rows = sqlx::query!(
        r#"SELECT event_id, org_id, team_id, metadata FROM event_outbox
            WHERE kind = 'key_lifecycle' AND metadata->>'key_id' = $1 ORDER BY created_seq"#,
        key.to_string()
    )
    .fetch_all(&fx.h.pool)
    .await
    .unwrap();
    rows.into_iter()
        .map(|row| {
            let event = row.metadata["event"].as_str().unwrap().to_owned();
            let integration = IntegrationEvent {
                schema_version: 1,
                seq: 1,
                event_id: EventId::new(from_uuid(row.event_id)),
                kind: EventKind::KeyLifecycle,
                org: row.org_id.map(|id| OrgId::new(from_uuid(id))),
                team: row.team_id.map(|id| TeamId::new(from_uuid(id))),
                key: None,
                body: EventBody::Other(row.metadata),
                content: None,
            };
            (event, alert_of(&integration).unwrap())
        })
        .collect()
}

fn rendered(alert: &AlertEvent) -> RenderedAlert {
    RenderedAlert {
        alert_type: alert.alert.alert_type,
        level: alert.alert.level,
        title: alert.alert.alert_type.name().to_owned(),
        body: String::new(),
        dedup_key: alert.dedup_key.clone(),
        count: 1,
        resolved: false,
        budget_scope: None,
        key: alert.key,
    }
}

#[tokio::test]
async fn a_claim_sends_one_rotated_mail_to_the_active_owner_and_rotation_pending_sends_none() {
    bounded(async {
        let fx = fixture("key_rotated_mail").await;
        sqlx::query!(
            "UPDATE users SET email = $2 WHERE id = $1",
            to_uuid(fx.owner.ulid()),
            OWNER
        )
        .execute(&fx.h.pool)
        .await
        .unwrap();
        let issued = fx.issue("rotated-1").await;
        let (lock, lease) = fx.lease().await;
        let pending = fx.pending(&lease, issued.key).await;
        lock.close().await;

        let before_claim = key_alerts(&fx, pending).await;
        assert_eq!(before_claim.len(), 1);
        assert_eq!(before_claim[0].0, "rotation_pending");
        assert_ne!(before_claim[0].1.alert.alert_type, AlertType::KeyRotated);

        fx.keys
            .claim(&fx.admin, pending, "rotated-claim-1", &json!({}))
            .await
            .unwrap();
        let alerts = key_alerts(&fx, pending).await;
        let rotated: Vec<&(String, AlertEvent)> = alerts
            .iter()
            .filter(|(_, alert)| alert.alert.alert_type == AlertType::KeyRotated)
            .collect();
        assert_eq!(rotated.len(), 1, "one rotated alert, from the claim");
        assert_eq!(rotated[0].0, "claim");
        assert_eq!(rotated[0].1.key, Some(pending));

        let alerts_repo = Arc::new(PgAlerts::new(&fx.h.pools));
        let channel = SmtpChannel::new(alerts_repo.clone(), alerts_repo);
        let smtp = FakeSmtp::start(TlsKind::Starttls).await.unwrap();
        let config = json!({
            "host": "localhost",
            "port": smtp.port(),
            "sender": "alerts@example.com",
            "tls_ca_pem": smtp.ca_pem(),
        });
        let secrets: BTreeMap<String, SecretValue> = BTreeMap::new();
        let cx = ChannelCx {
            channel: ChannelId::new(ulid::Ulid::new()),
            config: &config,
            secrets: &secrets,
            egress: &NoEgress,
            now: Timestamp::now(),
        };
        for (event, alert) in &alerts {
            let outcome = channel.send(&cx, &rendered(alert)).await;
            if event == "claim" {
                assert_eq!(outcome, Ok(()));
            } else {
                assert_eq!(
                    outcome,
                    Err(DeliveryError::PermanentBatch {
                        reason: "smtp_event_not_mailed"
                    }),
                    "{event} is not mailed"
                );
            }
        }
        let sent = smtp.messages();
        assert_eq!(sent.len(), 1);
        assert_eq!(sent[0].to, [OWNER]);
        assert!(sent[0].data.contains(&pending.to_string()));
        let row = sqlx::query!(
            "SELECT recipient_sha256, template, result FROM alert_deliveries WHERE channel_id = $1",
            to_uuid(cx.channel.ulid())
        )
        .fetch_one(&fx.h.pool)
        .await
        .unwrap();
        assert_eq!(row.recipient_sha256, Some(address_sha256(OWNER)));
        assert_eq!(row.template.as_deref(), Some("key_rotated"));
        assert_eq!(row.result, "delivered");

        sqlx::query!(
            "UPDATE users SET status = 'disabled' WHERE id = $1",
            to_uuid(fx.owner.ulid())
        )
        .execute(&fx.h.pool)
        .await
        .unwrap();
        assert_eq!(
            channel.send(&cx, &rendered(&rotated[0].1)).await,
            Err(DeliveryError::PermanentBatch {
                reason: "no_recipients"
            }),
            "a disabled owner gets no mail"
        );
        assert_eq!(smtp.messages().len(), 1);
    })
    .await;
}

/// A license whose `email_events` grant can be withdrawn while the gateway runs, as an expiry or
/// a replaced license does at the next evaluation; it records the features it was asked about.
struct EventMailLicense {
    granted: AtomicBool,
    asked: Mutex<Vec<FeatureId>>,
}

impl RuntimeGate for EventMailLicense {
    fn runtime(&self, feature: FeatureId, _scope_key: &str) -> RuntimeDecision {
        self.asked
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .push(feature);
        if feature == FeatureId::EmailEvents && self.granted.load(Ordering::SeqCst) {
            RuntimeDecision::Allowed
        } else {
            RuntimeDecision::Skip
        }
    }
}

struct NoEgressEnv;

impl ChannelEnv for NoEgressEnv {
    fn open<'a>(
        &'a self,
        _row: &'a ChannelRow,
    ) -> BoxFuture<'a, Result<ChannelResources, DeliveryError>> {
        Box::pin(async {
            Ok(ChannelResources {
                egress: Arc::new(NoEgress),
                secrets: BTreeMap::new(),
            })
        })
    }
}

/// A platform SMTP channel to `smtp`, stored, and the alert that a new key of the owner raises.
async fn smtp_channel(fx: &Fx, smtp: &FakeSmtp) -> ChannelId {
    let id = ChannelId::new(ulid::Ulid::new());
    sqlx::query!(
        "INSERT INTO alert_channels (id, kind, config) VALUES ($1, 'smtp', $2)",
        to_uuid(id.ulid()),
        json!({
            "host": "localhost",
            "port": smtp.port(),
            "sender": "alerts@example.com",
            "tls_ca_pem": smtp.ca_pem(),
        })
    )
    .execute(&fx.h.pool)
    .await
    .unwrap();
    id
}

fn key_created(key: ApiKeyId, dedup: &str) -> RenderedAlert {
    RenderedAlert {
        alert_type: AlertType::NewVirtualKeyCreated,
        level: litellm_domain::alerting::Level::High,
        title: AlertType::NewVirtualKeyCreated.name().to_owned(),
        body: String::new(),
        dedup_key: dedup.to_owned(),
        count: 1,
        resolved: false,
        budget_scope: None,
        key: Some(key),
    }
}

fn sender(fx: &Fx) -> ChannelSender {
    let alerts = Arc::new(PgAlerts::new(&fx.h.pools));
    let clock: Arc<dyn litellm_ports::clock::Clock> = Arc::new(litellm_app::SystemClock);
    ChannelSender::new(
        alerts.clone(),
        vec![Arc::new(SmtpChannel::new(alerts.clone(), alerts.clone()))],
        Arc::new(NoEgressEnv),
        Arc::new(PgOpsAlertWriter::new(&fx.h.pools, clock.clone())),
        clock,
        RetryPolicy {
            retries: 0,
            wait_scale: 0.0,
        },
    )
    .with_email_events(alerts)
}

async fn results(fx: &Fx, channel: ChannelId) -> Vec<String> {
    sqlx::query_scalar!(
        "SELECT result FROM alert_deliveries WHERE channel_id = $1 ORDER BY attempted_at, id",
        to_uuid(channel.ulid())
    )
    .fetch_all(&fx.h.pool)
    .await
    .unwrap()
}

/// Ruling 74: the SMTP event mail needs `email_events`. Unlicensed, nothing is sent and the
/// delivery history and the log give the reason; licensed, the mail goes as before; a license
/// that lapses while the gateway runs stops the next mail.
#[tokio::test]
async fn the_smtp_event_mail_is_sent_only_while_the_license_grants_email_events() {
    bounded(async {
        let fx = fixture("key_mail_email_events").await;
        sqlx::query!(
            "UPDATE users SET email = $2 WHERE id = $1",
            to_uuid(fx.owner.ulid()),
            OWNER
        )
        .execute(&fx.h.pool)
        .await
        .unwrap();
        let issued = fx.issue("email-events-1").await;
        let smtp = FakeSmtp::start(TlsKind::Starttls).await.unwrap();
        let channel = smtp_channel(&fx, &smtp).await;
        let license = Arc::new(EventMailLicense {
            granted: AtomicBool::new(false),
            asked: Mutex::new(Vec::new()),
        });
        let alerts = Arc::new(PgAlerts::new(&fx.h.pools));
        let sender = sender(&fx).with_license(license.clone(), alerts);
        let (logs, _guard) = capture_logs();

        let unlicensed = sender
            .send(channel, &key_created(issued.key, "unlicensed"))
            .await
            .unwrap();
        assert_eq!(unlicensed, EMAIL_EVENTS_UNLICENSED);
        assert!(smtp.messages().is_empty(), "no mail without the feature");
        let log = logs.text();
        assert!(log.contains(EMAIL_EVENTS_UNLICENSED), "{log}");
        assert!(log.contains("email_events"), "{log}");

        license.granted.store(true, Ordering::SeqCst);
        let licensed = sender
            .send(channel, &key_created(issued.key, "licensed"))
            .await
            .unwrap();
        assert_eq!(licensed, DELIVERED);
        assert_eq!(smtp.messages().len(), 1);
        assert_eq!(smtp.messages()[0].to, [OWNER]);

        license.granted.store(false, Ordering::SeqCst);
        let lapsed = sender
            .send(channel, &key_created(issued.key, "lapsed"))
            .await
            .unwrap();
        assert_eq!(lapsed, EMAIL_EVENTS_UNLICENSED);
        assert_eq!(smtp.messages().len(), 1, "the lapsed license sends nothing");

        // The SMTP channel also writes one row per recipient of the mail it sent.
        let history = results(&fx, channel).await;
        assert_eq!(
            history.first().map(String::as_str),
            Some(EMAIL_EVENTS_UNLICENSED)
        );
        assert_eq!(
            history.last().map(String::as_str),
            Some(EMAIL_EVENTS_UNLICENSED)
        );
        assert_eq!(
            history
                .iter()
                .filter(|result| result.as_str() == EMAIL_EVENTS_UNLICENSED)
                .count(),
            2,
            "the channel's delivery history says why: {history:?}"
        );
        assert!(history.iter().any(|result| result.as_str() == DELIVERED));
        assert!(
            license
                .asked
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .contains(&FeatureId::EmailEvents)
        );
    })
    .await;
}

/// A sender built without a license gate never sends an SMTP event mail (fail closed).
#[tokio::test]
async fn an_smtp_event_mail_without_a_license_gate_is_not_sent() {
    bounded(async {
        let fx = fixture("key_mail_email_events_no_gate").await;
        let issued = fx.issue("email-events-2").await;
        let smtp = FakeSmtp::start(TlsKind::Starttls).await.unwrap();
        let channel = smtp_channel(&fx, &smtp).await;
        let outcome = sender(&fx)
            .send(channel, &key_created(issued.key, "no-gate"))
            .await
            .unwrap();
        assert_eq!(outcome, EMAIL_EVENTS_UNLICENSED);
        assert!(smtp.messages().is_empty());
    })
    .await;
}

#[test]
fn only_the_smtp_event_mails_need_email_events_and_the_budget_mail_stays_core() {
    for alert_type in [AlertType::NewVirtualKeyCreated, AlertType::KeyRotated] {
        assert_eq!(
            event_mail_feature(ChannelKind::Smtp, alert_type),
            Some(FeatureId::EmailEvents)
        );
    }
    assert_eq!(
        event_mail_feature(ChannelKind::Smtp, AlertType::BudgetAlerts),
        None
    );
    for kind in [
        ChannelKind::Webhook,
        ChannelKind::Slack,
        ChannelKind::SendGrid,
        ChannelKind::Resend,
    ] {
        assert_eq!(event_mail_feature(kind, AlertType::KeyRotated), None);
    }
}
