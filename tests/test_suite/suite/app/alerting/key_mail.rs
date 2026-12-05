//! The key rotated mail (user ruling 61, 2026-12-05): a real rotation on PostgreSQL writes its
//! `key_lifecycle` events, the events become alerts as the router reads them, and the SMTP channel
//! mails a local TLS receiver.

use std::collections::BTreeMap;
use std::sync::Arc;

use futures_util::future::BoxFuture;
use jiff::Timestamp;
use litellm_domain::alerting::{AlertEvent, AlertType, alert_of};
use litellm_domain::ids::{ApiKeyId, ChannelId, EventId, OrgId, TeamId};
use litellm_domain::integrations::{DeliveryError, EventBody, EventKind, IntegrationEvent};
use litellm_infra_alerting::SmtpChannel;
use litellm_infra_postgres::alerting::PgAlerts;
use litellm_infra_postgres::ids::{from_uuid, to_uuid};
use litellm_ports::alerting::{AlertChannel, ChannelCx, RenderedAlert, address_sha256};
use litellm_ports::egress::{Egress, EgressError, EgressResponse};
use litellm_test_suite::fake_smtp::{FakeSmtp, TlsKind};
use litellm_util::secret::SecretValue;
use serde_json::json;

use crate::app::keys::{Fx, fixture};
use crate::support::bounded;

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
