//! Invitation mail over the platform mail sender (plan Task 63, design §8.23.23): the link goes
//! to the invited address alone, is stored nowhere, and a mail that cannot be sent fails the
//! invitation instead of leaving a link nobody received.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use futures_util::future::BoxFuture;
use litellm_app::UlidGen;
use litellm_app::alerting::EmailInvitationDelivery;
use litellm_app::identity::onboarding::{InviteRequest, Onboarding, OnboardingError};
use litellm_app::license::{RuntimeDecision, RuntimeGate};
use litellm_domain::authz::Role;
use litellm_domain::ids::OrgId;
use litellm_domain::license::feature::FeatureId;
use litellm_infra_alerting::{SmtpSender, SmtpSettings, TlsMode};
use litellm_infra_identity::{Argon2Hasher, HibpClient};
use litellm_infra_postgres::invitations::PgInvitationRepo;
use litellm_infra_postgres::tenancy::PgTenancyRepo;
use litellm_ports::alerting::{EmailError, EmailEventSettings, EmailSender, Mail, address_sha256};
use litellm_ports::integration::RepoError;
use litellm_ports::secrets::RewrapPhase;
use litellm_test_suite::fake_smtp::{FakeSmtp, Fault, Stage, TlsKind};
use url::Url;

use crate::app::identity::onboarding::{BASE, Rig, kek_state, subkeys};
use crate::support::{bounded, capture_logs};

struct Switch(AtomicBool);

impl EmailEventSettings for Switch {
    fn enabled<'a>(
        &'a self,
        _org: Option<OrgId>,
        _event: &'a str,
    ) -> BoxFuture<'a, Result<bool, RepoError>> {
        Box::pin(async move { Ok(self.0.load(Ordering::SeqCst)) })
    }
}

/// The license as far as the invitation mail asks it: `email_events` granted or not (ruling 74).
struct EventMailLicense(AtomicBool);

impl RuntimeGate for EventMailLicense {
    fn runtime(&self, feature: FeatureId, _scope_key: &str) -> RuntimeDecision {
        if feature == FeatureId::EmailEvents && self.0.load(Ordering::SeqCst) {
            RuntimeDecision::Allowed
        } else {
            RuntimeDecision::Skip
        }
    }
}

fn licensed() -> Arc<EventMailLicense> {
    Arc::new(EventMailLicense(AtomicBool::new(true)))
}

struct NoMail;

impl EmailSender for NoMail {
    fn send<'a>(&'a self, _mail: Mail) -> BoxFuture<'a, Result<(), EmailError>> {
        Box::pin(async { Err(EmailError::NotConfigured) })
    }
}

fn sender(smtp: &FakeSmtp) -> SmtpSender {
    SmtpSender::new(&SmtpSettings {
        host: "localhost".to_owned(),
        port: smtp.port(),
        tls: TlsMode::Starttls,
        credentials: None,
        sender: "gateway@example.com".to_owned(),
        root_ca_pem: Some(smtp.ca_pem().to_owned()),
    })
    .unwrap()
}

fn qp_decode(raw: &str) -> String {
    let joined = raw.replace("=\r\n", "");
    let bytes = joined.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        let hex = bytes
            .get(i + 1..i + 3)
            .and_then(|pair| std::str::from_utf8(pair).ok())
            .and_then(|pair| u8::from_str_radix(pair, 16).ok());
        match (bytes[i], hex) {
            (b'=', Some(byte)) => {
                out.push(byte);
                i += 3;
            }
            (byte, _) => {
                out.push(byte);
                i += 1;
            }
        }
    }
    String::from_utf8(out).unwrap()
}

fn link_of(smtp: &FakeSmtp) -> String {
    let sent = smtp.messages();
    let body = qp_decode(&sent[0].data);
    body.split_whitespace()
        .find(|word| word.starts_with("https://"))
        .unwrap()
        .to_owned()
}

async fn invite(
    rig: &Rig,
    delivery: impl litellm_ports::identity::InvitationDelivery,
    email: &str,
) -> Result<litellm_app::identity::onboarding::InvitationCreated, OnboardingError> {
    let onboarding = Onboarding {
        invitations: PgInvitationRepo::new(&rig.fx.h.pools),
        delivery,
        tenancy: PgTenancyRepo::new(&rig.fx.h.pools),
        hasher: Argon2Hasher::new(),
        breached: HibpClient::new(&rig.http),
        sessions: Arc::clone(&rig.sessions),
        subkeys: subkeys(&rig.keys, &kek_state("kek-a", None, RewrapPhase::Idle)),
        clock: rig.fx.clock.clone(),
        ids: UlidGen,
        license: rig.license.clone(),
        invite_throttle: Arc::clone(&rig.invite_throttle),
        public_base_url: Url::parse(BASE).unwrap(),
    };
    onboarding
        .invite(
            rig.root(),
            InviteRequest {
                org: rig.org(),
                team: Some(rig.team()),
                email: email.to_owned(),
                role: Role::Member,
            },
        )
        .await
}

async fn invitation_rows(rig: &Rig, email: &str) -> i64 {
    sqlx::query_scalar!(
        r#"SELECT count(*) AS "n!" FROM invitations WHERE email = $1"#,
        email
    )
    .fetch_one(&rig.fx.h.pool)
    .await
    .unwrap()
}

async fn rows_holding(rig: &Rig, needle: &str) -> i64 {
    let pattern = format!("%{needle}%");
    let mut total = 0;
    total += sqlx::query_scalar!(
        r#"SELECT count(*) AS "n!" FROM event_outbox o WHERE o::text LIKE $1"#,
        pattern
    )
    .fetch_one(&rig.fx.h.pool)
    .await
    .unwrap();
    total += sqlx::query_scalar!(
        r#"SELECT count(*) AS "n!" FROM event_log o WHERE o::text LIKE $1"#,
        pattern
    )
    .fetch_one(&rig.fx.h.pool)
    .await
    .unwrap();
    total += sqlx::query_scalar!(
        r#"SELECT count(*) AS "n!" FROM alert_deliveries o WHERE o::text LIKE $1"#,
        pattern
    )
    .fetch_one(&rig.fx.h.pool)
    .await
    .unwrap();
    total += sqlx::query_scalar!(
        r#"SELECT count(*) AS "n!" FROM audit_log o WHERE o::text LIKE $1"#,
        pattern
    )
    .fetch_one(&rig.fx.h.pool)
    .await
    .unwrap();
    total
}

#[tokio::test]
async fn invitation_link_is_never_stored_or_returned() {
    bounded(async {
        let rig = Rig::new("invitation_mail_link").await;
        let smtp = FakeSmtp::start(TlsKind::Starttls).await.unwrap();
        let (logs, _guard) = capture_logs();
        let delivery = EmailInvitationDelivery::new(
            sender(&smtp),
            Arc::new(Switch(AtomicBool::new(true))),
            licensed(),
        );
        let created = invite(&rig, delivery, "new.hire@example.com")
            .await
            .unwrap();
        let link = link_of(&smtp);
        let token = link.split("invite=").nth(1).unwrap().to_owned();
        assert!(!token.is_empty());
        assert!(!format!("{created:?}").contains(&token));
        assert_eq!(rows_holding(&rig, &token).await, 0);
        assert_eq!(rows_holding(&rig, "invite=").await, 0);
        let log = logs.text();
        assert!(!log.contains(&token), "{log}");
        assert!(log.contains(&address_sha256("new.hire@example.com")));
        assert!(!log.contains("new.hire@example.com"), "{log}");
        assert_eq!(invitation_rows(&rig, "new.hire@example.com").await, 1);
    })
    .await;
}

#[tokio::test]
async fn smtp_failure_rolls_back_the_invitation() {
    bounded(async {
        let rig = Rig::new("invitation_mail_smtp_down").await;
        let smtp = FakeSmtp::start(TlsKind::Starttls).await.unwrap();
        smtp.set_fault(Some(Fault::Reply(
            Stage::RcptTo,
            "550 no such user".to_owned(),
        )));
        let delivery = EmailInvitationDelivery::new(
            sender(&smtp),
            Arc::new(Switch(AtomicBool::new(true))),
            licensed(),
        );
        let outcome = invite(&rig, delivery, "lost@example.com").await;
        assert_eq!(outcome.unwrap_err(), OnboardingError::DeliveryFailed);
        assert_eq!(invitation_rows(&rig, "lost@example.com").await, 0);
        assert!(smtp.messages().is_empty());
    })
    .await;
}

#[tokio::test]
async fn no_email_channel_means_invite_fails_closed() {
    bounded(async {
        let rig = Rig::new("invitation_mail_no_channel").await;
        let delivery = EmailInvitationDelivery::new(
            NoMail,
            Arc::new(Switch(AtomicBool::new(true))),
            licensed(),
        );
        let outcome = invite(&rig, delivery, "nobody@example.com").await;
        assert_eq!(outcome.unwrap_err(), OnboardingError::DeliveryFailed);
        assert_eq!(invitation_rows(&rig, "nobody@example.com").await, 0);
    })
    .await;
}

#[tokio::test]
async fn link_goes_only_to_the_invited_address() {
    bounded(async {
        let rig = Rig::new("invitation_mail_recipient").await;
        let smtp = FakeSmtp::start(TlsKind::Starttls).await.unwrap();
        let delivery = EmailInvitationDelivery::new(
            sender(&smtp),
            Arc::new(Switch(AtomicBool::new(true))),
            licensed(),
        );
        invite(&rig, delivery, "Alice@Example.com").await.unwrap();
        let sent = smtp.messages();
        assert_eq!(sent.len(), 1);
        assert_eq!(sent[0].to, ["alice@example.com"]);
        assert_eq!(sent[0].from, "gateway@example.com");
    })
    .await;
}

#[tokio::test]
async fn disabled_user_invited_setting_fails_the_invite_instead_of_dropping_it() {
    bounded(async {
        let rig = Rig::new("invitation_mail_switched_off").await;
        let smtp = FakeSmtp::start(TlsKind::Starttls).await.unwrap();
        let switch = Arc::new(Switch(AtomicBool::new(false)));
        let delivery = EmailInvitationDelivery::new(sender(&smtp), switch.clone(), licensed());
        let outcome = invite(&rig, delivery, "quiet@example.com").await;
        assert_eq!(outcome.unwrap_err(), OnboardingError::DeliveryFailed);
        assert_eq!(invitation_rows(&rig, "quiet@example.com").await, 0);
        assert!(smtp.messages().is_empty());
        switch.0.store(true, Ordering::SeqCst);
        let delivery = EmailInvitationDelivery::new(sender(&smtp), switch, licensed());
        invite(&rig, delivery, "quiet@example.com").await.unwrap();
        assert_eq!(smtp.messages().len(), 1);
    })
    .await;
}

/// Ruling 74: the invitation mail is an event mail. Without `email_events` no mail is sent and the
/// invitation fails with the reason logged; with it the mail goes; a license that lapses while the
/// gateway runs stops the next invitation mail.
#[tokio::test]
async fn the_invitation_mail_is_sent_only_while_the_license_grants_email_events() {
    bounded(async {
        let rig = Rig::new("invitation_mail_email_events").await;
        let smtp = FakeSmtp::start(TlsKind::Starttls).await.unwrap();
        let license = Arc::new(EventMailLicense(AtomicBool::new(false)));
        let delivery = || {
            EmailInvitationDelivery::new(
                sender(&smtp),
                Arc::new(Switch(AtomicBool::new(true))),
                license.clone(),
            )
        };
        let (logs, _guard) = capture_logs();

        let unlicensed = invite(&rig, delivery(), "first@example.com").await;
        assert_eq!(unlicensed.unwrap_err(), OnboardingError::DeliveryFailed);
        assert!(smtp.messages().is_empty(), "no mail without the feature");
        assert_eq!(invitation_rows(&rig, "first@example.com").await, 0);
        let log = logs.text();
        assert!(log.contains("email_events_unlicensed"), "{log}");

        license.0.store(true, Ordering::SeqCst);
        invite(&rig, delivery(), "first@example.com").await.unwrap();
        assert_eq!(smtp.messages().len(), 1);

        license.0.store(false, Ordering::SeqCst);
        let lapsed = invite(&rig, delivery(), "second@example.com").await;
        assert_eq!(lapsed.unwrap_err(), OnboardingError::DeliveryFailed);
        assert_eq!(smtp.messages().len(), 1, "the lapsed license sends nothing");
        assert_eq!(invitation_rows(&rig, "second@example.com").await, 0);
    })
    .await;
}
