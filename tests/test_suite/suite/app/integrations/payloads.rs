//! Retention and redaction of event bodies (§8.19.4, §8.19.8, D28): redaction before sealing,
//! the content gates, the seal and its binding, expiry, and the write inside the settlement
//! transaction.

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use base64::Engine;
use base64::engine::general_purpose::STANDARD;
use futures_util::future::BoxFuture;
use litellm_app::UlidGen;
use litellm_app::auth::Principal;
use litellm_app::integrations::{
    CallContent, ContentCapture, ContentRecorder, LoggingPolicySource, PayloadError, PayloadStore,
    REDACTION_VERSION,
};
use litellm_app::secrets::TeamSealer;
use litellm_domain::ids::{InstanceId, OrgId, TeamId};
use litellm_domain::integrations::policy::{
    ContentMode, LoggingPolicy, RedactionRule, RequestOverride, effective_content,
};
use litellm_infra_postgres::event_log::{PgEventLogRetention, PgEventPayloads};
use litellm_infra_postgres::ids::to_uuid;
use litellm_infra_postgres::kek::PgKekStore;
use litellm_infra_postgres::team_deks::PgTeamDekRepo;
use litellm_infra_secrets::KeyRing;
use litellm_ports::clock::Clock;
use litellm_ports::event_payloads::{
    PayloadRef, PayloadRepo, PayloadRepoError, SealedPayload, StoredPayload,
};
use litellm_ports::integration::EventLogRetentionRepo;
use litellm_ports::jobs::{JobName, LeaderEpoch, LeaderLease};
use litellm_ports::secrets::{KekId, KekState, KekStore, RewrapPhase};
use litellm_util::secret::SecretValue;
use rand::RngCore;
use rand::rngs::OsRng;
use serde_json::{Value, json};
use ulid::Ulid;

use crate::app::router::fixture::{FixedClock, World};
use crate::infra_postgres::billing::Ledger;
use crate::infra_postgres::billing::payload_txn::{dispatched, settle_with};
use crate::support::bounded;

const KEK: &str = "payload-kek";
const T0_MS: i64 = 1_800_000_000_000;
const DAY_MS: i64 = 86_400_000;

fn aws_key() -> String {
    format!("{}{}", "AKIA", "ABCDEFGH12345678")
}

fn policy(content: ContentMode) -> LoggingPolicy {
    LoggingPolicy {
        content,
        ..LoggingPolicy::default()
    }
}

struct Fixed(Arc<LoggingPolicy>);

impl LoggingPolicySource for Fixed {
    fn policy(&self, _: &Principal) -> Arc<LoggingPolicy> {
        Arc::clone(&self.0)
    }
}

struct CountingRepo {
    inner: PgEventPayloads,
    reads: Arc<AtomicUsize>,
}

impl PayloadRepo for CountingRepo {
    fn get<'a>(
        &'a self,
        team: TeamId,
        payload_ref: PayloadRef,
    ) -> BoxFuture<'a, Result<Option<StoredPayload>, PayloadRepoError>> {
        self.reads.fetch_add(1, Ordering::SeqCst);
        self.inner.get(team, payload_ref)
    }
}

type Store = PayloadStore<KeyRing, PgTeamDekRepo, CountingRepo>;

struct Rig {
    l: Ledger,
    world: World,
    sealer: Arc<TeamSealer<KeyRing, PgTeamDekRepo>>,
    clock: Arc<FixedClock>,
    reads: Arc<AtomicUsize>,
}

impl Rig {
    async fn open(case: &str) -> Rig {
        Rig::open_with(case, true).await
    }

    async fn open_with(case: &str, active_kek: bool) -> Rig {
        let l = Ledger::open(case, 2).await;
        let kek = KekId(KEK.to_owned());
        PgKekStore::new(&l.pools).initialize(&kek).await.unwrap();
        let mut world = World::new();
        world.org = OrgId::new(l.tenant.org);
        world.team = TeamId::new(l.tenant.team);
        world.kek = active_kek.then(|| KekState {
            active: kek.clone(),
            target: None,
            phase: RewrapPhase::Idle,
        });
        let mut material = [0u8; 32];
        OsRng.fill_bytes(&mut material);
        let ring =
            KeyRing::from_material(kek, SecretValue::new(STANDARD.encode(material))).unwrap();
        let sealer = Arc::new(TeamSealer::new(
            ring,
            PgTeamDekRepo::new(&l.pools),
            world.publish().await,
            Duration::from_secs(60),
            16,
        ));
        Rig {
            l,
            world,
            sealer,
            clock: FixedClock::at_ms(T0_MS),
            reads: Arc::new(AtomicUsize::new(0)),
        }
    }

    fn team(&self) -> TeamId {
        self.world.team
    }

    fn store(&self) -> Store {
        PayloadStore::new(
            Arc::clone(&self.sealer),
            CountingRepo {
                inner: PgEventPayloads::new(&self.l.pools),
                reads: Arc::clone(&self.reads),
            },
            Arc::new(UlidGen),
            Arc::clone(&self.clock) as Arc<dyn Clock>,
        )
    }

    fn recorder(
        &self,
        policy: LoggingPolicy,
    ) -> ContentRecorder<KeyRing, PgTeamDekRepo, CountingRepo> {
        ContentRecorder::new(
            Arc::new(Fixed(Arc::new(policy))),
            self.store(),
            Arc::clone(&self.clock) as Arc<dyn Clock>,
        )
    }

    async fn seal(
        &self,
        policy: LoggingPolicy,
        request: &Value,
        response: &Value,
    ) -> Option<SealedPayload> {
        let recorder = self.recorder(policy);
        let plan = recorder.plan(&self.world.principal(), None)?;
        recorder.seal(&plan, request, response).await
    }

    async fn settle(&self, payload: Option<SealedPayload>) {
        let (ops, lease) = dispatched(&self.l, 1).await;
        settle_with(&self.l, &ops, lease, vec![payload])
            .await
            .unwrap();
    }

    async fn payload_rows(&self) -> i64 {
        sqlx::query_scalar!(r#"SELECT count(*) AS "n!" FROM event_payloads"#)
            .fetch_one(&self.l.pool)
            .await
            .unwrap()
    }

    async fn close(self) {
        self.l.close().await;
    }
}

fn request_with(text: &str) -> Value {
    json!({ "messages": [{ "role": "user", "content": text }], "model": "gpt-4o" })
}

fn response_with(text: &str) -> Value {
    json!({ "choices": [{ "message": { "role": "assistant", "content": text } }] })
}

#[tokio::test]
async fn unredacted_content_never_reaches_event_payloads() {
    bounded(async {
        let rig = Rig::open("payloads_never_unredacted").await;
        let key = aws_key();
        let payload = rig
            .seal(
                policy(ContentMode::Full),
                &request_with(&format!("my access key is {key} please keep it")),
                &response_with(&format!("you shared {key}")),
            )
            .await
            .unwrap();
        let payload_ref = payload.payload_ref;
        rig.settle(Some(payload)).await;

        assert_eq!(rig.payload_rows().await, 1);
        let in_sealed = sqlx::query_scalar!(
            r#"SELECT count(*) AS "n!" FROM event_payloads WHERE position($1::bytea in sealed) > 0"#,
            key.as_bytes()
        )
        .fetch_one(&rig.l.pool)
        .await
        .unwrap();
        let in_outbox = sqlx::query_scalar!(
            r#"SELECT count(*) AS "n!" FROM event_outbox WHERE position($1 in metadata::text) > 0"#,
            key
        )
        .fetch_one(&rig.l.pool)
        .await
        .unwrap();
        assert_eq!((in_sealed, in_outbox), (0, 0));

        let content = rig
            .store()
            .read(rig.team(), payload_ref, ContentMode::Full)
            .await
            .unwrap()
            .unwrap();
        let text = serde_json::to_string(&content).unwrap();
        assert!(!text.contains(&key), "{text}");
        assert!(text.contains("[REDACTED]"), "{text}");
        assert_eq!(content.redaction_version, REDACTION_VERSION);
        rig.close().await;
    })
    .await;
}

#[test]
fn secrets_are_masked_in_every_content_mode() {
    let key = aws_key();
    for mode in [ContentMode::Redacted, ContentMode::Full] {
        let content = ContentCapture::prepare(
            &policy(mode),
            &json!({ "messages": [{ "content": format!("k={key}") }], "tools": [{ "arguments": format!("{{\"k\":\"{key}\"}}") }] }),
            &response_with(&format!("again {key}")),
            mode,
        )
        .unwrap();
        let text = serde_json::to_string(&content).unwrap();
        assert!(!text.contains(&key), "{mode:?}: {text}");
        assert!(text.contains("[REDACTED]"), "{mode:?}: {text}");
    }
}

#[test]
fn pii_rules_apply_only_when_the_mode_is_redacted() {
    let mail = "john.doe@example.com";
    let mut p = policy(ContentMode::Redacted);
    p.redaction = vec![
        RedactionRule::Secrets,
        RedactionRule::Pii {
            entities: vec!["email".to_owned()],
        },
    ];
    let request = request_with(&format!("write to {mail}"));
    let redacted =
        ContentCapture::prepare(&p, &request, &json!({}), ContentMode::Redacted).unwrap();
    assert!(!serde_json::to_string(&redacted).unwrap().contains(mail));
    let full = ContentCapture::prepare(&p, &request, &json!({}), ContentMode::Full).unwrap();
    assert!(serde_json::to_string(&full).unwrap().contains(mail));
}

#[test]
fn a_rule_that_cannot_be_applied_keeps_the_whole_body_out() {
    let request = request_with("hello");
    let response = response_with("world");
    let cases = [
        RedactionRule::Cel {
            expr: "true".to_owned(),
        },
        RedactionRule::Pii {
            entities: vec!["passport".to_owned()],
        },
    ];
    for rule in cases {
        let mut p = policy(ContentMode::Redacted);
        p.redaction = vec![RedactionRule::Secrets, rule.clone()];
        assert!(
            ContentCapture::prepare(&p, &request, &response, ContentMode::Redacted).is_none(),
            "{rule:?}"
        );
    }
}

#[test]
fn content_mode_none_and_zero_byte_limit_keep_nothing() {
    let request = request_with("hello");
    let response = response_with("world");
    assert!(
        ContentCapture::prepare(
            &policy(ContentMode::Full),
            &request,
            &response,
            ContentMode::None
        )
        .is_none()
    );
    let mut p = policy(ContentMode::Full);
    p.max_content_bytes = 0;
    assert!(ContentCapture::prepare(&p, &request, &response, ContentMode::Full).is_none());
}

#[tokio::test]
async fn default_policy_writes_no_payload_row() {
    bounded(async {
        let rig = Rig::open("payloads_default_none").await;
        let default = LoggingPolicy::default();
        assert_eq!(effective_content(&default, None, None), ContentMode::None);
        let recorder = rig.recorder(default);
        assert!(recorder.plan(&rig.world.principal(), None).is_none());

        let mut zero_retention = policy(ContentMode::Full);
        zero_retention.retention_days = 0;
        assert!(
            rig.recorder(zero_retention)
                .plan(&rig.world.principal(), None)
                .is_none()
        );

        rig.settle(None).await;
        assert_eq!(rig.payload_rows().await, 0);
        let referenced = sqlx::query_scalar!(
            r#"SELECT count(*) AS "n!" FROM event_outbox WHERE payload_ref IS NOT NULL"#
        )
        .fetch_one(&rig.l.pool)
        .await
        .unwrap();
        assert_eq!(referenced, 0);
        rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn request_override_relaxes_only_up_to_redacted() {
    bounded(async {
        let rig = Rig::open("payloads_request_override").await;
        let principal = rig.world.principal();
        let relax = |content| Some(RequestOverride { content });
        let mode_of =
            |p: LoggingPolicy, over| rig.recorder(p).plan(&principal, over).map(|plan| plan.mode);
        let mut allowing = policy(ContentMode::None);
        allowing.allow_request_override = true;
        assert_eq!(
            mode_of(allowing.clone(), relax(ContentMode::Full)),
            Some(ContentMode::Redacted)
        );
        assert_eq!(
            mode_of(allowing.clone(), relax(ContentMode::Redacted)),
            Some(ContentMode::Redacted)
        );
        assert_eq!(mode_of(allowing.clone(), None), None);
        assert_eq!(
            mode_of(policy(ContentMode::None), relax(ContentMode::Full)),
            None
        );
        let mut full = policy(ContentMode::Full);
        full.allow_request_override = true;
        assert_eq!(
            mode_of(full, relax(ContentMode::None)),
            Some(ContentMode::Full)
        );
        rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn destination_content_none_overrides_policy_full() {
    bounded(async {
        let rig = Rig::open("payloads_destination_none").await;
        let payload = rig
            .seal(
                policy(ContentMode::Full),
                &request_with("hi"),
                &response_with("yo"),
            )
            .await
            .unwrap();
        let payload_ref = payload.payload_ref;
        rig.settle(Some(payload)).await;
        let store = rig.store();

        let table = [
            (ContentMode::None, false),
            (ContentMode::Redacted, false),
            (ContentMode::Full, true),
        ];
        for (destination, readable) in table {
            let before = rig.reads.load(Ordering::SeqCst);
            let got = store
                .read(rig.team(), payload_ref, destination)
                .await
                .unwrap();
            assert_eq!(got.is_some(), readable, "{destination:?}");
            if destination == ContentMode::None {
                assert_eq!(
                    rig.reads.load(Ordering::SeqCst),
                    before,
                    "a destination without content never reads the store"
                );
            }
        }
        rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_redacted_body_is_readable_by_redacted_and_full_destinations() {
    bounded(async {
        let rig = Rig::open("payloads_redacted_readers").await;
        let payload = rig
            .seal(
                policy(ContentMode::Redacted),
                &request_with("hi"),
                &response_with("yo"),
            )
            .await
            .unwrap();
        let payload_ref = payload.payload_ref;
        rig.settle(Some(payload)).await;
        let store = rig.store();
        for (destination, readable) in [
            (ContentMode::None, false),
            (ContentMode::Redacted, true),
            (ContentMode::Full, true),
        ] {
            let got = store
                .read(rig.team(), payload_ref, destination)
                .await
                .unwrap();
            assert_eq!(got.is_some(), readable, "{destination:?}");
        }
        rig.close().await;
    })
    .await;
}

#[test]
fn content_truncated_at_max_bytes_and_excluded_fields_removed() {
    let mut p = policy(ContentMode::Full);
    p.max_content_bytes = 200;
    p.exclude_fields = vec![
        "messages.metadata.internal".to_owned(),
        "messages.messages.1".to_owned(),
        "response.usage".to_owned(),
        "messages.metadata..bad".to_owned(),
        "headers.authorization".to_owned(),
    ];
    let request = json!({
        "messages": [{ "content": "a" }, { "content": "drop me" }],
        "metadata": { "internal": "x", "keep": "y" },
    });
    let response = json!({ "usage": { "total_tokens": 9 }, "text": "ok" });
    let content = ContentCapture::prepare(&p, &request, &response, ContentMode::Full).unwrap();
    assert_eq!(content.messages["metadata"], json!({ "keep": "y" }));
    assert_eq!(content.messages["messages"][1], Value::Null);
    assert_eq!(content.messages["messages"][0]["content"], json!("a"));
    assert_eq!(content.response, json!({ "text": "ok" }));

    p.exclude_fields = vec!["response".to_owned()];
    let content = ContentCapture::prepare(&p, &request, &response, ContentMode::Full).unwrap();
    assert_eq!(content.response, Value::Null);

    p.exclude_fields = Vec::new();
    let big = "x".repeat(10_000);
    let content = ContentCapture::prepare(
        &p,
        &request_with(&big),
        &response_with(&big),
        ContentMode::Full,
    )
    .unwrap();
    for part in [&content.messages, &content.response] {
        assert_eq!(part["_truncated"], json!(true));
    }
    let kept = |part: &Value| part["text"].as_str().unwrap().len();
    assert!(kept(&content.messages) + kept(&content.response) <= 200);
    assert!(kept(&content.messages) >= 100, "the request keeps its half");
    assert!(
        kept(&content.response) >= 100,
        "the response keeps its half"
    );
}

#[test]
fn truncation_boundary_is_exact_and_respects_character_boundaries() {
    let request = json!("é".repeat(50));
    let response = json!(null);
    let exact = serde_json::to_string(&request).unwrap().len() + "null".len();
    let mut p = policy(ContentMode::Full);
    p.max_content_bytes = u32::try_from(exact).unwrap();
    let whole = ContentCapture::prepare(&p, &request, &response, ContentMode::Full).unwrap();
    assert_eq!(whole.messages, request);
    p.max_content_bytes -= 2;
    let cut = ContentCapture::prepare(&p, &request, &response, ContentMode::Full).unwrap();
    let text = cut.messages["text"].as_str().unwrap();
    assert!(text.len() < exact && !text.is_empty());
    assert!(text.chars().all(|c| c == '"' || c == 'é'));
}

#[test]
fn headers_outside_the_allowlist_and_credentials_never_enter_the_body() {
    let headers = json!({
        "Authorization": "Bearer abc",
        "x-api-key": "k",
        "Cookie": "s=1",
        "user-agent": "curl/8",
        "x-litellm-team": "t1",
        "x-custom": "v",
    });
    let mut request = request_with("hi");
    request["headers"] = headers;
    let content = ContentCapture::prepare(
        &policy(ContentMode::Full),
        &request,
        &json!({}),
        ContentMode::Full,
    )
    .unwrap();
    assert_eq!(
        content.messages["headers"],
        json!({ "user-agent": "curl/8", "x-litellm-team": "t1" })
    );

    let mut wide = policy(ContentMode::Full);
    wide.header_allowlist = vec!["*".to_owned()];
    let content = ContentCapture::prepare(&wide, &request, &json!({}), ContentMode::Full).unwrap();
    let kept: Vec<&str> = content.messages["headers"]
        .as_object()
        .unwrap()
        .keys()
        .map(String::as_str)
        .collect();
    assert!(
        !kept.contains(&"Authorization")
            && !kept.contains(&"x-api-key")
            && !kept.contains(&"Cookie"),
        "{kept:?}"
    );

    request["headers"] = json!("not an object");
    let content = ContentCapture::prepare(
        &policy(ContentMode::Full),
        &request,
        &json!({}),
        ContentMode::Full,
    )
    .unwrap();
    assert!(content.messages.get("headers").is_none());
}

#[test]
fn redact_identity_strips_identity_fields_only_when_asked() {
    let mut request = request_with("hi");
    request["user"] = json!("alice");
    request["metadata"] = json!({ "user_api_key_alias": "prod-key", "trace": "t" });
    let kept = ContentCapture::prepare(
        &policy(ContentMode::Full),
        &request,
        &json!({}),
        ContentMode::Full,
    )
    .unwrap();
    assert_eq!(kept.messages["user"], json!("alice"));
    let mut p = policy(ContentMode::Full);
    p.redact_identity = true;
    let stripped = ContentCapture::prepare(&p, &request, &json!({}), ContentMode::Full).unwrap();
    assert!(stripped.messages.get("user").is_none());
    assert_eq!(stripped.messages["metadata"], json!({ "trace": "t" }));
    assert_eq!(stripped.messages["model"], json!("gpt-4o"));
}

#[tokio::test]
async fn payload_is_sealed_with_the_teams_dek_and_aad_bound() {
    bounded(async {
        let rig = Rig::open("payloads_sealed_aad").await;
        let first = rig
            .seal(policy(ContentMode::Full), &request_with("first body"), &response_with("r1"))
            .await
            .unwrap();
        let second = rig
            .seal(policy(ContentMode::Full), &request_with("second body"), &response_with("r2"))
            .await
            .unwrap();
        assert!(!first.sealed.windows(10).any(|w| w == b"first body"));
        let (a, b) = (first.payload_ref, second.payload_ref);
        rig.settle(Some(first)).await;
        rig.settle(Some(second)).await;
        let store = rig.store();
        assert!(store.read(rig.team(), a, ContentMode::Full).await.unwrap().is_some());

        sqlx::query!(
            "UPDATE event_payloads SET sealed = (SELECT sealed FROM event_payloads WHERE payload_ref = $2)
              WHERE payload_ref = $1",
            to_uuid(a.ulid()),
            to_uuid(b.ulid())
        )
        .execute(&rig.l.pool)
        .await
        .unwrap();
        let swapped = store.read(rig.team(), a, ContentMode::Full).await;
        assert!(matches!(swapped, Err(PayloadError::Open)), "{swapped:?}");
        assert!(store.read(rig.team(), b, ContentMode::Full).await.unwrap().is_some());

        let other_team = TeamId::new(Ulid::new());
        assert!(store.read(other_team, b, ContentMode::Full).await.unwrap().is_none());
        rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn expired_payload_is_unreadable_and_deleted() {
    bounded(async {
        let rig = Rig::open("payloads_expiry").await;
        let mut p = policy(ContentMode::Full);
        p.retention_days = 1;
        let payload = rig
            .seal(p, &request_with("short lived"), &response_with("ok"))
            .await
            .unwrap();
        assert_eq!(
            payload.expires_at.as_millisecond(),
            T0_MS + DAY_MS,
            "retention_days sets the expiry"
        );
        let payload_ref = payload.payload_ref;
        rig.settle(Some(payload)).await;
        let store = rig.store();
        assert!(
            store
                .read(rig.team(), payload_ref, ContentMode::Full)
                .await
                .unwrap()
                .is_some()
        );

        rig.clock.set_ms(T0_MS + DAY_MS);
        assert!(
            store
                .read(rig.team(), payload_ref, ContentMode::Full)
                .await
                .unwrap()
                .is_none()
        );
        assert_eq!(
            rig.payload_rows().await,
            1,
            "expired rows stay until retention runs"
        );
        rig.clock.set_ms(T0_MS + DAY_MS + 1);

        sqlx::query!(
            "INSERT INTO job_runs (job_name, leader_epoch) VALUES ('event_log_retention', 1)
             ON CONFLICT (job_name) DO UPDATE SET leader_epoch = EXCLUDED.leader_epoch"
        )
        .execute(&rig.l.pool)
        .await
        .unwrap();
        let lease = LeaderLease {
            job: JobName("event_log_retention"),
            epoch: LeaderEpoch(1),
            instance: InstanceId::new(Ulid::new()),
            last_started: None,
        };
        let purged = PgEventLogRetention::new(&rig.l.pools, Duration::from_millis(500))
            .purge_payloads(&lease, rig.clock.now(), 100)
            .await
            .unwrap();
        assert_eq!(purged, 1);
        assert_eq!(rig.payload_rows().await, 0);
        rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn payload_write_is_inside_the_settlement_transaction() {
    bounded(async {
        let rig = Rig::open("payloads_in_transaction").await;
        let payload = rig
            .seal(
                policy(ContentMode::Full),
                &request_with("hi"),
                &response_with("yo"),
            )
            .await
            .unwrap();
        let (ops, lease) = dispatched(&rig.l, 1).await;
        let event_id = sqlx::query_scalar!(
            "SELECT event_id FROM billing_operations WHERE id = $1",
            to_uuid(ops[0].ulid())
        )
        .fetch_one(&rig.l.pool)
        .await
        .unwrap();
        sqlx::query!(
            "INSERT INTO event_outbox (event_id, kind, metadata) VALUES ($1, 'ops', '{}')",
            event_id
        )
        .execute(&rig.l.pool)
        .await
        .unwrap();

        let outcome = settle_with(&rig.l, &ops, lease, vec![Some(payload)]).await;
        assert!(outcome.is_err(), "the outbox write must collide and fail");
        assert_eq!(
            rig.payload_rows().await,
            0,
            "the payload rolled back with the settlement"
        );
        assert_ne!(rig.l.state(ops[0]).await, "settled");
        rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_sealing_failure_keeps_the_body_out_and_never_fails_the_call() {
    bounded(async {
        let rig = Rig::open_with("payloads_seal_failure", false).await;
        let sealed = rig
            .seal(
                policy(ContentMode::Full),
                &request_with("hi"),
                &response_with("yo"),
            )
            .await;
        assert!(sealed.is_none());
        rig.settle(None).await;
        assert_eq!(rig.payload_rows().await, 0);
        rig.close().await;
    })
    .await;
}
