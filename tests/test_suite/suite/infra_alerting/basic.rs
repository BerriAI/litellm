//! The channels that need no license (plan Task 63, design §8.22.3): request shapes, answer
//! classification, the signed webhook, the URL policy of org channels and SMTP over TLS against a
//! real local receiver.

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use bytes::Bytes;
use futures_util::future::BoxFuture;
use http::header::{CONTENT_TYPE, RETRY_AFTER};
use http::{HeaderMap, HeaderValue};
use jiff::Timestamp;
use litellm_app::alerting::{
    ChannelEnv, ChannelResources, ChannelSender, ChannelTester, DELIVERED, EgressChannelEnv,
    RetryPolicy,
};
use litellm_app::integrations::{IntegrationSecrets, SecretOpenError};
use litellm_domain::alerting::{AlertType, BudgetScope, Level};
use litellm_domain::identity::webhook::verify_signature;
use litellm_domain::ids::{ApiKeyId, ChannelId, CredentialId, OrgId};
use litellm_domain::integrations::{DeliveryError, IntegrationScope};
use litellm_infra_alerting::smtp::{SmtpConfig, SmtpSettings};
use litellm_infra_alerting::{
    SlackChannel, SmtpChannel, SmtpSender, TeamsChannel, TlsMode, WebhookChannel,
};
use litellm_infra_http::{HttpClients, HttpConfig};
use litellm_infra_integrations_core::{EgressConfig, EgressFactory};
use litellm_infra_postgres::alerting::PgAlerts;
use litellm_infra_postgres::ids::to_uuid;
use litellm_infra_postgres::integrations::PgOpsAlertWriter;
use litellm_infra_postgres::pools::{PgPools, PoolSizes, PoolsConfig};
use litellm_ports::alerting::{
    AlertChannel, ChannelCx, ChannelKind, ChannelRow, EmailError, EmailSender, Mail, RenderedAlert,
    address_sha256,
};
use litellm_ports::clock::Clock;
use litellm_ports::egress::{Egress, EgressError, EgressResponse};
use litellm_ports::integration::IntegrationRecord;
use litellm_test_suite::fake_smtp::{FakeSmtp, Fault, Stage, TlsKind};
use litellm_test_suite::http_fixture::StaticResolver;
use litellm_test_suite::pg::TestDb;
use litellm_test_suite::tenant::TenantFixture;
use litellm_util::secret::SecretValue;
use serde_json::{Value, json};
use ulid::Ulid;

use crate::support::bounded;

pub(super) struct Capture {
    requests: Mutex<Vec<http::Request<Bytes>>>,
    status: u16,
    headers: HeaderMap,
}

impl Capture {
    pub(super) fn answering(status: u16) -> Arc<Capture> {
        Arc::new(Capture {
            requests: Mutex::new(Vec::new()),
            status,
            headers: HeaderMap::new(),
        })
    }

    pub(super) fn requests(&self) -> Vec<http::Request<Bytes>> {
        self.requests
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .iter()
            .map(|req| {
                let mut copy = http::Request::new(req.body().clone());
                *copy.uri_mut() = req.uri().clone();
                *copy.method_mut() = req.method().clone();
                *copy.headers_mut() = req.headers().clone();
                copy
            })
            .collect()
    }
}

impl Egress for Capture {
    fn send<'a>(
        &'a self,
        req: http::Request<Bytes>,
    ) -> BoxFuture<'a, Result<EgressResponse, EgressError>> {
        Box::pin(async move {
            self.requests
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .push(req);
            Ok(EgressResponse {
                status: self.status,
                headers: self.headers.clone(),
                body: Bytes::new(),
            })
        })
    }
}

pub(super) fn message(alert_type: AlertType) -> RenderedAlert {
    RenderedAlert {
        alert_type,
        level: Level::High,
        title: "budget_alerts (High)".to_owned(),
        body: "scope=org/team <b>x</b> & more".to_owned(),
        dedup_key: "k1".to_owned(),
        count: 1,
        resolved: false,
        budget_scope: None,
        key: None,
    }
}

pub(super) fn cx<'a>(
    config: &'a Value,
    secrets: &'a BTreeMap<String, SecretValue>,
    egress: &'a dyn Egress,
) -> ChannelCx<'a> {
    ChannelCx {
        channel: ChannelId::new(Ulid::new()),
        config,
        secrets,
        egress,
        now: Timestamp::now(),
    }
}

pub(super) const HOOK: &str = "https://hooks.example.com/services/T0/B0/XYZ";

#[tokio::test]
async fn slack_merges_identical_messages_in_one_batch_with_count() {
    let egress = Capture::answering(200);
    let config = json!({ "endpoint": HOOK });
    let secrets = BTreeMap::new();
    let mut msg = message(AlertType::BudgetAlerts);
    msg.count = 3;
    SlackChannel
        .send(&cx(&config, &secrets, egress.as_ref()), &msg)
        .await
        .unwrap();
    let requests = egress.requests();
    assert_eq!(requests.len(), 1);
    let request = &requests[0];
    assert_eq!(request.uri(), HOOK);
    assert_eq!(request.method(), http::Method::POST);
    assert_eq!(request.headers()[CONTENT_TYPE], "application/json");
    let body: Value = serde_json::from_slice(request.body()).unwrap();
    assert_eq!(body["blocks"][0]["type"], "header");
    assert!(
        body["blocks"][0]["text"]["text"]
            .as_str()
            .unwrap()
            .ends_with(" x3")
    );
    assert_eq!(
        body["blocks"][1]["text"]["text"],
        "scope=org/team &lt;b&gt;x&lt;/b&gt; &amp; more"
    );
}

#[tokio::test]
async fn slack_single_alert_has_no_count_suffix() {
    let egress = Capture::answering(200);
    let config = json!({ "endpoint": HOOK });
    let secrets = BTreeMap::new();
    SlackChannel
        .send(
            &cx(&config, &secrets, egress.as_ref()),
            &message(AlertType::BudgetAlerts),
        )
        .await
        .unwrap();
    let body: Value = serde_json::from_slice(egress.requests()[0].body()).unwrap();
    assert_eq!(body["text"], "budget_alerts (High)");
}

#[tokio::test]
async fn teams_adaptive_card_shape() {
    let egress = Capture::answering(202);
    let config = json!({ "endpoint": HOOK });
    let secrets = BTreeMap::new();
    TeamsChannel
        .send(
            &cx(&config, &secrets, egress.as_ref()),
            &message(AlertType::OutageAlerts),
        )
        .await
        .unwrap();
    let requests = egress.requests();
    assert_eq!(requests.len(), 1);
    let body: Value = serde_json::from_slice(requests[0].body()).unwrap();
    assert_eq!(body["type"], "message");
    let attachment = &body["attachments"][0];
    assert_eq!(
        attachment["contentType"],
        "application/vnd.microsoft.card.adaptive"
    );
    let card = &attachment["content"];
    assert_eq!(card["type"], "AdaptiveCard");
    assert_eq!(card["body"][0]["text"], "budget_alerts (High)");
    assert_eq!(card["body"][0]["color"], "Attention");
    assert_eq!(card["body"][1]["text"], "scope=org/team <b>x</b> & more");
}

#[tokio::test]
async fn channel_answers_are_classified_without_the_body() {
    let config = json!({ "endpoint": HOOK });
    let secrets = BTreeMap::new();
    let msg = message(AlertType::BudgetAlerts);
    let limited = Arc::new(Capture {
        requests: Mutex::new(Vec::new()),
        status: 429,
        headers: {
            let mut headers = HeaderMap::new();
            headers.insert(RETRY_AFTER, HeaderValue::from_static("7"));
            headers
        },
    });
    let outcome = SlackChannel
        .send(&cx(&config, &secrets, limited.as_ref()), &msg)
        .await;
    assert_eq!(
        outcome,
        Err(DeliveryError::Retryable {
            retry_after: Some(Duration::from_secs(7))
        })
    );
    let gone = Capture::answering(404);
    let outcome = TeamsChannel
        .send(&cx(&config, &secrets, gone.as_ref()), &msg)
        .await;
    assert_eq!(
        outcome,
        Err(DeliveryError::PermanentBatch {
            reason: "destination_not_found"
        })
    );
}

#[tokio::test]
async fn channel_with_unknown_config_key_is_refused_before_any_request() {
    let egress = Capture::answering(200);
    let config = json!({ "endpoint": HOOK, "extra": 1 });
    let secrets = BTreeMap::new();
    let outcome = SlackChannel
        .send(
            &cx(&config, &secrets, egress.as_ref()),
            &message(AlertType::BudgetAlerts),
        )
        .await;
    assert_eq!(
        outcome,
        Err(DeliveryError::PermanentBatch {
            reason: "config_invalid"
        })
    );
    assert!(egress.requests().is_empty());
}

fn signing_config() -> Value {
    json!({ "endpoint": HOOK, "signing": { "secret_ref": "sig", "secret_next_ref": "sig_next" } })
}

#[tokio::test]
async fn webhook_payload_is_signed_and_contains_legacy_webhookevent_fields() {
    let egress = Capture::answering(200);
    let config = signing_config();
    let secrets = BTreeMap::from([
        ("sig".to_owned(), SecretValue::new("current-secret")),
        ("sig_next".to_owned(), SecretValue::new("next-secret")),
    ]);
    let call = cx(&config, &secrets, egress.as_ref());
    WebhookChannel
        .send(&call, &message(AlertType::NewTeamCreated))
        .await
        .unwrap();
    let requests = egress.requests();
    let request = &requests[0];
    let body: Value = serde_json::from_slice(request.body()).unwrap();
    assert_eq!(body["event"], "new_team_created");
    assert_eq!(body["event_group"], "team");
    assert_eq!(body["event_message"], "scope=org/team <b>x</b> & more");
    assert_eq!(body["alert_type"], "new_team_created");
    assert_eq!(body["level"], "high");
    assert_eq!(body["dedup_key"], "k1");
    let signatures: Vec<&str> = request
        .headers()
        .get_all("x-litellm-signature")
        .iter()
        .map(|value| value.to_str().unwrap())
        .collect();
    assert_eq!(signatures.len(), 2);
    let now = Timestamp::now().as_second();
    assert!(
        signatures.iter().any(|sig| verify_signature(
            b"current-secret",
            sig,
            request.body(),
            now,
            300
        )
        .is_ok())
    );
    assert!(
        signatures.iter().any(|sig| verify_signature(
            b"next-secret",
            sig,
            request.body(),
            now,
            300
        )
        .is_ok())
    );
    assert!(
        signatures.iter().all(|sig| verify_signature(
            b"other-secret",
            sig,
            request.body(),
            now,
            300
        )
        .is_err())
    );
}

#[tokio::test]
async fn webhook_without_its_secret_sends_nothing() {
    let egress = Capture::answering(200);
    let config = signing_config();
    let secrets = BTreeMap::new();
    let outcome = WebhookChannel
        .send(
            &cx(&config, &secrets, egress.as_ref()),
            &message(AlertType::BudgetAlerts),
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

struct NoSecrets;

impl IntegrationSecrets for NoSecrets {
    fn authorize<'a>(
        &'a self,
        _rec: &'a IntegrationRecord,
    ) -> BoxFuture<'a, Result<(), SecretOpenError>> {
        Box::pin(async { Ok(()) })
    }

    fn open<'a>(
        &'a self,
        _rec: &'a IntegrationRecord,
    ) -> BoxFuture<'a, Result<BTreeMap<String, SecretValue>, SecretOpenError>> {
        Box::pin(async { Ok(BTreeMap::new()) })
    }
}

fn factory(allow: &[&str]) -> Arc<EgressFactory> {
    Arc::new(EgressFactory::new(
        Arc::new(
            HttpClients::with_resolver(HttpConfig::default(), Arc::new(StaticResolver::default()))
                .unwrap(),
        ),
        EgressConfig {
            allow_private: allow.iter().map(|net| net.parse().unwrap()).collect(),
            request_timeout: Duration::from_secs(10),
        },
    ))
}

fn row(kind: ChannelKind, owner: Option<OrgId>, config: Value) -> ChannelRow {
    ChannelRow {
        id: ChannelId::new(Ulid::new()),
        kind,
        owner_org: owner,
        config,
        credential: None,
        active: true,
    }
}

async fn opened(env: &EgressChannelEnv, row: &ChannelRow) -> Result<(), DeliveryError> {
    env.open(row).await.map(|_| ())
}

#[tokio::test]
async fn webhook_url_to_private_range_is_refused_for_org_channels() {
    let refused = Err(DeliveryError::PermanentBatch {
        reason: "destination_refused",
    });
    let private = json!({ "endpoint": "https://10.0.0.5/hook" });
    let org = OrgId::new(Ulid::new());
    let env = EgressChannelEnv::new(factory(&["10.0.0.0/8"]), Arc::new(NoSecrets));
    assert_eq!(
        opened(&env, &row(ChannelKind::Webhook, Some(org), private.clone())).await,
        refused
    );
    assert_eq!(
        opened(&env, &row(ChannelKind::Webhook, None, private.clone())).await,
        Ok(())
    );
    let strict = EgressChannelEnv::new(factory(&[]), Arc::new(NoSecrets));
    assert_eq!(
        opened(&strict, &row(ChannelKind::Webhook, None, private)).await,
        refused
    );
}

#[tokio::test]
async fn smtp_channel_of_an_org_is_refused() {
    let env = EgressChannelEnv::new(factory(&[]), Arc::new(NoSecrets));
    let config = json!({ "host": "mail.example.com", "port": 587, "sender": "a@example.com" });
    let org = OrgId::new(Ulid::new());
    assert_eq!(
        opened(&env, &row(ChannelKind::Smtp, Some(org), config.clone())).await,
        Err(DeliveryError::PermanentBatch {
            reason: "smtp_channel_must_be_platform_level"
        })
    );
    assert_eq!(
        opened(&env, &row(ChannelKind::Smtp, None, config)).await,
        Ok(())
    );
}

fn settings(smtp: &FakeSmtp, tls: TlsMode) -> SmtpSettings {
    SmtpSettings {
        host: "localhost".to_owned(),
        port: smtp.port(),
        tls,
        credentials: Some(("mailer".to_owned(), SecretValue::new("mail-pass"))),
        sender: "alerts@example.com".to_owned(),
        root_ca_pem: Some(smtp.ca_pem().to_owned()),
    }
}

fn mail(to: &str) -> Mail {
    Mail {
        to: vec![to.to_owned()],
        subject: "Budget".to_owned(),
        body: "body text".to_owned(),
    }
}

#[test]
fn tls_mode_follows_the_port() {
    let config = |port: u16| SmtpConfig {
        host: "mail.example.com".to_owned(),
        port,
        username: None,
        sender: "a@example.com".to_owned(),
        tls_ca_pem: None,
        max_budget_alert_emails: None,
    };
    let mode = |port: u16| {
        SmtpSettings::from_config(&config(port), &BTreeMap::new())
            .unwrap()
            .tls
    };
    assert_eq!(mode(465), TlsMode::Implicit);
    assert_eq!(mode(587), TlsMode::Starttls);
    assert_eq!(mode(25), TlsMode::Starttls);
    assert_eq!(mode(2525), TlsMode::Starttls);
}

#[tokio::test]
async fn smtp_implicit_tls_on_465_and_starttls_otherwise() {
    bounded(async {
        let starttls = FakeSmtp::start(TlsKind::Starttls).await.unwrap();
        let sender = SmtpSender::new(&settings(&starttls, TlsMode::Starttls)).unwrap();
        sender.send(mail("rcpt@example.com")).await.unwrap();
        let sent = starttls.messages();
        assert_eq!(sent.len(), 1);
        assert_eq!(sent[0].from, "alerts@example.com");
        assert_eq!(sent[0].to, ["rcpt@example.com"]);
        assert!(sent[0].data.contains("Subject: Budget"));
        assert!(sent[0].data.contains("body text"));
        assert_eq!(
            starttls.credentials(),
            [("mailer".to_owned(), "mail-pass".to_owned())]
        );
        assert!(starttls.plaintext_commands().is_empty());

        let implicit = FakeSmtp::start(TlsKind::Implicit).await.unwrap();
        let sender = SmtpSender::new(&settings(&implicit, TlsMode::Implicit)).unwrap();
        sender.send(mail("rcpt@example.com")).await.unwrap();
        assert_eq!(implicit.messages().len(), 1);
        assert_eq!(
            implicit.credentials(),
            [("mailer".to_owned(), "mail-pass".to_owned())]
        );

        let mismatched = SmtpSender::new(&settings(&starttls, TlsMode::Implicit)).unwrap();
        assert!(mismatched.send(mail("late@example.com")).await.is_err());
        assert_eq!(starttls.messages().len(), 1);
    })
    .await;
}

#[tokio::test]
async fn smtp_refuses_a_server_whose_certificate_is_not_trusted() {
    bounded(async {
        let untrusted = FakeSmtp::start(TlsKind::Starttls).await.unwrap();
        let mut wrong = settings(&untrusted, TlsMode::Starttls);
        let other = FakeSmtp::start(TlsKind::Starttls).await.unwrap();
        wrong.root_ca_pem = Some(other.ca_pem().to_owned());
        let sender = SmtpSender::new(&wrong).unwrap();
        assert!(sender.send(mail("rcpt@example.com")).await.is_err());
        assert!(untrusted.credentials().is_empty());
        assert!(untrusted.messages().is_empty());
    })
    .await;
}

#[tokio::test]
async fn smtp_answers_map_to_retryable_and_permanent() {
    bounded(async {
        let smtp = FakeSmtp::start(TlsKind::Starttls).await.unwrap();
        let sender = SmtpSender::new(&settings(&smtp, TlsMode::Starttls)).unwrap();
        smtp.set_fault(Some(Fault::Reply(
            Stage::RcptTo,
            "451 try again later".to_owned(),
        )));
        assert_eq!(
            sender.send(mail("a@example.com")).await,
            Err(EmailError::Retryable)
        );
        smtp.set_fault(Some(Fault::Reply(
            Stage::RcptTo,
            "550 no such user".to_owned(),
        )));
        assert_eq!(
            sender.send(mail("a@example.com")).await,
            Err(EmailError::Permanent)
        );
        smtp.set_fault(Some(Fault::Disconnect(Stage::MailFrom)));
        assert_eq!(
            sender.send(mail("a@example.com")).await,
            Err(EmailError::Retryable)
        );
        assert!(smtp.messages().is_empty());
    })
    .await;
}

pub(crate) struct Db {
    _db: TestDb,
    pub(crate) pools: PgPools,
    pub(crate) pool: sqlx::PgPool,
    pub(crate) repo: Arc<PgAlerts>,
}

impl Db {
    pub(crate) async fn open(case: &str) -> Db {
        let db = TestDb::fresh(case).unwrap();
        let pool = db.pool().await.unwrap();
        let pools = PgPools::connect(&PoolsConfig {
            url: SecretValue::new(db.url()),
            read_replica_url: None,
            sizes: PoolSizes {
                auth: 1,
                admission: 2,
                admin: 4,
                jobs: 4,
                analytics: 2,
                logging: 1,
            },
            acquire_timeout: Duration::from_secs(10),
            analytics_statement_timeout: Duration::from_secs(30),
            admission_statement_timeout: Duration::from_secs(30),
            application_name: "litellm-test-alert-channels".to_owned(),
            close_timeout: Duration::from_secs(30),
        })
        .await
        .unwrap();
        let repo = Arc::new(PgAlerts::new(&pools));
        Db {
            _db: db,
            pools,
            pool,
            repo,
        }
    }

    pub(crate) async fn close(self) {
        self.pool.close().await;
        self.pools.close().await.unwrap();
    }

    async fn recipient(&self, kind: &str, id: &str, email: &str) {
        sqlx::query!(
            "INSERT INTO alert_recipients (scope_kind, scope_id, email) VALUES ($1, $2, $3)",
            kind,
            id,
            email
        )
        .execute(&self.pool)
        .await
        .unwrap();
    }
}

fn budget(scope_id: &str) -> RenderedAlert {
    let mut msg = message(AlertType::BudgetAlerts);
    msg.budget_scope = Some(BudgetScope {
        kind: "team".to_owned(),
        id: scope_id.to_owned(),
    });
    msg
}

fn smtp_config(smtp: &FakeSmtp, cap: Option<usize>) -> Value {
    let mut config = json!({
        "host": "localhost",
        "port": smtp.port(),
        "sender": "alerts@example.com",
        "tls_ca_pem": smtp.ca_pem(),
    });
    if let Some(cap) = cap {
        config["max_budget_alert_emails"] = json!(cap);
    }
    config
}

#[tokio::test]
async fn budget_email_goes_only_to_configured_recipients_up_to_the_cap() {
    bounded(async {
        let db = Db::open("alert_budget_mail").await;
        for email in ["c@example.com", "a@example.com", "b@example.com"] {
            db.recipient("team", "t1", email).await;
        }
        db.recipient("team", "t2", "other@example.com").await;
        let smtp = FakeSmtp::start(TlsKind::Starttls).await.unwrap();
        let channel = SmtpChannel::new(db.repo.clone(), db.repo.clone());
        let config = smtp_config(&smtp, Some(2));
        let secrets = BTreeMap::new();
        let egress = Capture::answering(200);
        let call = cx(&config, &secrets, egress.as_ref());
        channel.send(&call, &budget("t1")).await.unwrap();
        let sent = smtp.messages();
        let recipients: Vec<Vec<String>> = sent.iter().map(|m| m.to.clone()).collect();
        assert_eq!(recipients, [["a@example.com"], ["b@example.com"]]);
        assert!(egress.requests().is_empty());
        let rows = sqlx::query!(
            "SELECT recipient_sha256, template, result FROM alert_deliveries
              WHERE channel_id = $1 ORDER BY recipient_sha256",
            to_uuid(call.channel.ulid())
        )
        .fetch_all(&db.pool)
        .await
        .unwrap();
        let mut expected = [
            address_sha256("a@example.com"),
            address_sha256("b@example.com"),
        ];
        expected.sort();
        let hashes: Vec<Option<String>> = rows.iter().map(|r| r.recipient_sha256.clone()).collect();
        assert_eq!(hashes, expected.map(Some));
        assert!(
            rows.iter()
                .all(|r| r.template.as_deref() == Some("budget_alert"))
        );
        assert!(rows.iter().all(|r| r.result == "delivered"));
        db.close().await;
    })
    .await;
}

#[tokio::test]
async fn smtp_channel_sends_nothing_without_recipients_or_for_other_alert_types() {
    bounded(async {
        let db = Db::open("alert_budget_mail_refusals").await;
        db.recipient("team", "t1", "a@example.com").await;
        let smtp = FakeSmtp::start(TlsKind::Starttls).await.unwrap();
        let channel = SmtpChannel::new(db.repo.clone(), db.repo.clone());
        let config = smtp_config(&smtp, None);
        let secrets = BTreeMap::new();
        let egress = Capture::answering(200);
        let call = cx(&config, &secrets, egress.as_ref());
        assert_eq!(
            channel.send(&call, &budget("nobody")).await,
            Err(DeliveryError::PermanentBatch {
                reason: "no_recipients"
            })
        );
        let mut other = budget("t1");
        other.alert_type = AlertType::OutageAlerts;
        assert_eq!(
            channel.send(&call, &other).await,
            Err(DeliveryError::PermanentBatch {
                reason: "smtp_event_not_mailed"
            })
        );
        let mut unscoped = budget("t1");
        unscoped.budget_scope = None;
        assert_eq!(
            channel.send(&call, &unscoped).await,
            Err(DeliveryError::PermanentBatch {
                reason: "no_recipients"
            })
        );
        assert!(smtp.messages().is_empty());
        db.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_new_key_mail_goes_only_to_the_active_owner_and_names_the_key_by_id() {
    bounded(async {
        let db = Db::open("alert_key_created_mail").await;
        let ids = TenantFixture::insert_org_team_key(&db.pool).await.unwrap();
        sqlx::query!(
            "UPDATE users SET email = 'owner@example.com' WHERE id = $1",
            to_uuid(ids.user)
        )
        .execute(&db.pool)
        .await
        .unwrap();
        db.recipient("key", &ids.key.to_string(), "budget-reader@example.com")
            .await;
        let smtp = FakeSmtp::start(TlsKind::Starttls).await.unwrap();
        let channel = SmtpChannel::new(db.repo.clone(), db.repo.clone());
        let config = smtp_config(&smtp, None);
        let secrets = BTreeMap::new();
        let egress = Capture::answering(200);
        let call = cx(&config, &secrets, egress.as_ref());
        let key = ApiKeyId::new(ids.key);
        let mut created = message(AlertType::NewVirtualKeyCreated);
        created.key = Some(key);
        channel.send(&call, &created).await.unwrap();
        let sent = smtp.messages();
        assert_eq!(sent.len(), 1);
        assert_eq!(sent[0].to, ["owner@example.com"]);
        assert!(sent[0].data.contains(&key.to_string()));
        assert!(egress.requests().is_empty());
        let row = sqlx::query!(
            "SELECT recipient_sha256, template, result FROM alert_deliveries WHERE channel_id = $1",
            to_uuid(call.channel.ulid())
        )
        .fetch_one(&db.pool)
        .await
        .unwrap();
        assert_eq!(
            row.recipient_sha256,
            Some(address_sha256("owner@example.com"))
        );
        assert_eq!(row.template.as_deref(), Some("key_created"));
        assert_eq!(row.result, "delivered");

        let no_recipients = Err(DeliveryError::PermanentBatch {
            reason: "no_recipients",
        });
        let mut unknown = created.clone();
        unknown.key = Some(ApiKeyId::new(Ulid::new()));
        assert_eq!(channel.send(&call, &unknown).await, no_recipients);
        let mut unnamed = created.clone();
        unnamed.key = None;
        assert_eq!(channel.send(&call, &unnamed).await, no_recipients);
        sqlx::query!(
            "UPDATE users SET status = 'disabled' WHERE id = $1",
            to_uuid(ids.user)
        )
        .execute(&db.pool)
        .await
        .unwrap();
        assert_eq!(
            channel.send(&call, &created).await,
            no_recipients,
            "a disabled owner gets no mail"
        );
        assert_eq!(smtp.messages().len(), 1);
        db.close().await;
    })
    .await;
}

#[tokio::test]
async fn smtp_partial_failure_is_not_retried_into_duplicates() {
    bounded(async {
        let db = Db::open("alert_budget_mail_partial").await;
        db.recipient("team", "t1", "a@example.com").await;
        db.recipient("team", "t1", "b@example.com").await;
        let smtp = FakeSmtp::start(TlsKind::Starttls).await.unwrap();
        let channel = SmtpChannel::new(db.repo.clone(), db.repo.clone());
        let config = smtp_config(&smtp, None);
        let secrets = BTreeMap::new();
        let egress = Capture::answering(200);
        let call = cx(&config, &secrets, egress.as_ref());
        smtp.set_fault(Some(Fault::Reply(Stage::Data, "451 try later".to_owned())));
        assert_eq!(
            channel.send(&call, &budget("t1")).await,
            Err(DeliveryError::Retryable { retry_after: None })
        );
        assert!(smtp.messages().is_empty());
        smtp.set_fault(Some(Fault::ReplyAfter(
            Stage::Data,
            1,
            "451 try later".to_owned(),
        )));
        assert_eq!(
            channel.send(&call, &budget("t1")).await,
            Err(DeliveryError::PermanentBatch {
                reason: "partial_delivery"
            })
        );
        assert_eq!(smtp.messages().len(), 1);
        let results = sqlx::query_scalar!(
            "SELECT result FROM alert_deliveries WHERE channel_id = $1 ORDER BY result",
            to_uuid(call.channel.ulid())
        )
        .fetch_all(&db.pool)
        .await
        .unwrap();
        assert_eq!(results, ["delivered", "failed", "failed", "failed"]);
        db.close().await;
    })
    .await;
}

struct FixedEnv(Arc<Capture>);

impl ChannelEnv for FixedEnv {
    fn open<'a>(
        &'a self,
        _row: &'a ChannelRow,
    ) -> BoxFuture<'a, Result<ChannelResources, DeliveryError>> {
        Box::pin(async move {
            Ok(ChannelResources {
                egress: self.0.clone(),
                secrets: BTreeMap::new(),
            })
        })
    }
}

pub(super) struct Now;

impl Clock for Now {
    fn now(&self) -> Timestamp {
        Timestamp::now()
    }
}

/// Each designed alert type that is not an `ops_*` one reaches a webhook channel of a database
/// without a license: the 27 legacy types and `key_rotated` ([用户裁定 2026-12-05：ruling 61]).
pub(crate) async fn every_designed_alert_type_reaches_a_webhook_without_a_license() {
    let db = Db::open("alert_no_license").await;
    let channel = ChannelId::new(Ulid::new());
    sqlx::query!(
        "INSERT INTO alert_channels (id, kind, config) VALUES ($1, 'webhook', $2)",
        to_uuid(channel.ulid()),
        json!({ "endpoint": HOOK })
    )
    .execute(&db.pool)
    .await
    .unwrap();
    let egress = Capture::answering(200);
    let clock: Arc<dyn Clock> = Arc::new(Now);
    let sender = ChannelSender::new(
        db.repo.clone(),
        vec![Arc::new(WebhookChannel)],
        Arc::new(FixedEnv(egress.clone())),
        Arc::new(PgOpsAlertWriter::new(&db.pools, clock.clone())),
        clock,
        RetryPolicy::default(),
    );
    let designed: Vec<AlertType> = AlertType::ALL
        .into_iter()
        .filter(|alert_type| !alert_type.is_ops())
        .collect();
    assert_eq!(designed.len(), 28);
    assert!(designed.contains(&AlertType::KeyRotated));
    for alert_type in &designed {
        let outcome = sender.send(channel, &message(*alert_type)).await.unwrap();
        assert_eq!(outcome, DELIVERED, "{alert_type:?}");
    }
    let events: Vec<String> = egress
        .requests()
        .iter()
        .map(|req| {
            let body: Value = serde_json::from_slice(req.body()).unwrap();
            body["event"].as_str().unwrap().to_owned()
        })
        .collect();
    let expected: Vec<String> = designed.iter().map(|t| t.name().to_owned()).collect();
    assert_eq!(events, expected);
    db.close().await;
}

#[tokio::test]
async fn all_twenty_seven_types_deliver_with_no_license() {
    bounded(every_designed_alert_type_reaches_a_webhook_without_a_license()).await;
}

struct ScopeSecrets(Mutex<Vec<IntegrationScope>>);

impl IntegrationSecrets for ScopeSecrets {
    fn authorize<'a>(
        &'a self,
        _rec: &'a IntegrationRecord,
    ) -> BoxFuture<'a, Result<(), SecretOpenError>> {
        Box::pin(async { Ok(()) })
    }

    fn open<'a>(
        &'a self,
        rec: &'a IntegrationRecord,
    ) -> BoxFuture<'a, Result<BTreeMap<String, SecretValue>, SecretOpenError>> {
        Box::pin(async move {
            self.0
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .push(rec.scope);
            Ok(BTreeMap::new())
        })
    }
}

fn test_message() -> RenderedAlert {
    message(AlertType::OpsAlertChannelDown)
}

#[tokio::test]
async fn a_channel_test_opens_the_channel_with_its_owner_scope_and_keeps_the_private_range_closed()
{
    bounded(async {
        let db = Db::open("alert_channel_test_scope").await;
        let clock: Arc<dyn Clock> = Arc::new(Now);
        let secrets = Arc::new(ScopeSecrets(Mutex::new(Vec::new())));
        let env = Arc::new(EgressChannelEnv::new(
            factory(&["10.0.0.0/8"]),
            secrets.clone(),
        ));
        let sender = ChannelSender::new(
            db.repo.clone(),
            vec![Arc::new(WebhookChannel)],
            env,
            Arc::new(PgOpsAlertWriter::new(&db.pools, clock.clone())),
            clock,
            RetryPolicy::default(),
        );
        let org = OrgId::new(Ulid::new());
        let private = json!({ "endpoint": "https://10.0.0.5/hook" });
        assert_eq!(
            sender
                .send_test(&row(ChannelKind::Webhook, Some(org), private), &test_message())
                .await,
            Err(DeliveryError::PermanentBatch {
                reason: "destination_refused"
            }),
            "an organization's channel cannot reach the private range, test or not"
        );

        let mut owned = row(ChannelKind::Webhook, Some(org), json!({}));
        owned.credential = Some(CredentialId::new(Ulid::new()));
        assert!(sender.send_test(&owned, &test_message()).await.is_err());
        let mut platform_row = row(ChannelKind::Webhook, None, json!({}));
        platform_row.credential = Some(CredentialId::new(Ulid::new()));
        assert!(sender.send_test(&platform_row, &test_message()).await.is_err());
        let scopes = secrets
            .0
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone();
        assert_eq!(
            scopes,
            [IntegrationScope::Org(org), IntegrationScope::Global],
            "secrets are opened for the owner of the channel, never the platform's for an organization"
        );
        db.close().await;
    })
    .await;
}
