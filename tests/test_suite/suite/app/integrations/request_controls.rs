//! Request-level integration controls (plan Task 16b, design §8.19.5, §8.19.8): the controls a
//! request carries are honored only under the key or team policy and the licence, ride in the usage
//! event written with the settlement, and the delivery worker leaves the named destinations out.

use std::collections::BTreeSet;
use std::sync::{Arc, Mutex, PoisonError};

use litellm_app::auth::Principal;
use litellm_app::integrations::{LoggingPolicySource, LoggingSettings, PolicyEventControls};
use litellm_app::license::{RuntimeDecision, RuntimeGate};
use litellm_domain::admission::models::ModelGroupKind;
use litellm_domain::ids::IntegrationId;
use litellm_domain::integrations::policy::LoggingPolicy;
use litellm_domain::integrations::{EventBody, EventContent, EventKind, IntegrationEvent};
use litellm_domain::license::feature::FeatureId;
use litellm_domain::usage::event::EventControls;
use litellm_infra_postgres::ids::to_uuid;
use litellm_test_suite::fake_destination::FakeDestination;
use litellm_test_suite::tenant::{FixtureIds, GroupPolicy};
use serde_json::{Value, json};
use ulid::Ulid;

use super::delivery::{Rig as DeliveryRig, WIDE, org_scope, setup, start};
use crate::app::admission::e2e::Setup;
use crate::app::inference::rig::{Rig, STUB, closed_base};
use crate::infra_postgres::event_log::usage_event;
use crate::support::bounded;

struct Allowing(bool);

impl LoggingPolicySource for Allowing {
    fn policy(&self, _: &Principal) -> Arc<LoggingPolicy> {
        Arc::new(LoggingPolicy {
            allow_request_disable: self.0,
            ..LoggingPolicy::default()
        })
    }
}

struct Licence {
    decision: RuntimeDecision,
    asked: Mutex<Vec<FeatureId>>,
}

impl Licence {
    fn new(decision: RuntimeDecision) -> Arc<Licence> {
        Arc::new(Licence {
            decision,
            asked: Mutex::new(Vec::new()),
        })
    }

    fn asked(&self) -> Vec<FeatureId> {
        self.asked
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }
}

impl RuntimeGate for Licence {
    fn runtime(&self, f: FeatureId, _: &str) -> RuntimeDecision {
        self.asked
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push(f);
        self.decision
    }
}

fn id(n: u64) -> IntegrationId {
    IntegrationId::new(Ulid::from_parts(n, u128::from(n)))
}

async fn rig(name: &str) -> Rig {
    let mut rig = Rig::open(name, Setup::default()).await;
    let group = rig
        .group("main", ModelGroupKind::Exact, GroupPolicy::default())
        .await;
    rig.deployment(group, STUB, closed_base(), "gpt-4o").await;
    rig.publish().await;
    rig
}

fn install(rig: &Rig, allow: bool, decision: RuntimeDecision, ignore_no_log: bool) -> Arc<Licence> {
    let licence = Licence::new(decision);
    rig.event_controls
        .install(Arc::new(PolicyEventControls::from_logging(
            Arc::new(Allowing(allow)),
            licence.clone(),
            &LoggingSettings {
                global_disable_no_log_param: ignore_no_log,
            },
        )));
    licence
}

fn chat(litellm: Value) -> Value {
    json!({
        "model": "main",
        "messages": [{ "role": "user", "content": "hi" }],
        "litellm": litellm,
    })
}

async fn settled_controls(rig: &Rig, body: Value, headers: &[(&str, &str)]) -> Option<Value> {
    let inbound = rig.inbound(body, headers);
    let request = inbound.request_id;
    rig.pipe.run(inbound).await.unwrap();
    let rows = sqlx::query_scalar!(
        r#"SELECT metadata AS "metadata!" FROM event_outbox
            WHERE kind = 'usage' AND metadata->>'request_id' = $1"#,
        request.to_string()
    )
    .fetch_all(rig.pg())
    .await
    .unwrap();
    assert_eq!(rows.len(), 1, "one usage event for the request");
    rows[0].get("controls").cloned()
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn disable_header_needs_policy_and_feature() {
    bounded(async {
        let rig = rig("req_ctl_policy_feature").await;
        let value = format!("{},no-log", id(1));
        let header = [("x-litellm-disable-integrations", value.as_str())];

        install(&rig, false, RuntimeDecision::Allowed, false);
        assert_eq!(
            settled_controls(&rig, chat(json!({})), &header).await,
            None,
            "the policy does not allow it"
        );

        install(&rig, true, RuntimeDecision::Allowed, false);
        assert_eq!(
            settled_controls(&rig, chat(json!({})), &header).await,
            Some(json!({ "no_log": true, "disabled": [id(1).to_string()] })),
        );
        rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn unlicensed_override_is_ignored_with_an_alert() {
    bounded(async {
        let rig = rig("req_ctl_unlicensed").await;
        let value = id(1).to_string();
        let header = [("x-litellm-disable-integrations", value.as_str())];

        let licence = install(&rig, true, RuntimeDecision::Skip, false);
        assert_eq!(
            settled_controls(&rig, chat(json!({})), &header).await,
            None,
            "without the licence the request is ignored and the call still logs"
        );
        assert_eq!(
            licence.asked(),
            vec![FeatureId::RequestCallbackOverride],
            "the gate is asked, which is where the alert is raised"
        );

        let licence = install(&rig, false, RuntimeDecision::Skip, false);
        settled_controls(&rig, chat(json!({})), &header).await;
        assert!(licence.asked().is_empty(), "no policy, no licence check");
        rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn the_global_switch_turns_the_no_log_shorthand_off() {
    bounded(async {
        let rig = rig("req_ctl_global_switch").await;
        let value = format!("no-log,{}", id(2));
        let header = [("x-litellm-disable-integrations", value.as_str())];
        install(&rig, true, RuntimeDecision::Allowed, true);
        assert_eq!(
            settled_controls(&rig, chat(json!({})), &header).await,
            Some(json!({ "disabled": [id(2).to_string()] })),
            "named destinations are still honored, the shorthand is not"
        );
        rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn the_masks_travel_with_the_event_without_any_policy() {
    bounded(async {
        let rig = rig("req_ctl_masks").await;
        install(&rig, false, RuntimeDecision::Allowed, false);
        let body = chat(json!({ "trace": { "mask_input": true, "mask_output": true } }));
        assert_eq!(
            settled_controls(&rig, body, &[]).await,
            Some(json!({ "mask_input": true, "mask_output": true })),
        );
        let plain = settled_controls(&rig, chat(json!({})), &[]).await;
        assert_eq!(plain, None, "a request that asks nothing leaves no trace");
        rig.close().await;
    })
    .await;
}

fn usage_with(n: u64, controls: Option<EventControls>) -> IntegrationEvent {
    let mut usage = usage_event(n, Ulid::from_parts(n, 1), Ulid::from_parts(n, 2), None);
    usage.controls = controls;
    IntegrationEvent {
        schema_version: 1,
        seq: n,
        event_id: usage.event_id,
        kind: EventKind::Usage,
        org: Some(usage.org),
        team: Some(usage.team),
        key: None,
        body: EventBody::Usage(Box::new(usage)),
        content: Some(EventContent {
            messages: json!([{ "role": "user", "content": "secret question" }]),
            response: json!({ "text": "secret answer" }),
            redaction_version: 1,
        }),
    }
}

#[test]
fn mask_input_and_mask_output_replace_only_what_the_request_masks() {
    let masked = |input, output| {
        usage_with(
            1,
            Some(EventControls {
                mask_input: input,
                mask_output: output,
                ..EventControls::default()
            }),
        )
        .masked()
        .content
        .unwrap()
    };
    let both = masked(true, true);
    assert_eq!(both.messages, json!("[REDACTED]"));
    assert_eq!(both.response, json!("[REDACTED]"));
    let input_only = masked(true, false);
    assert_eq!(input_only.messages, json!("[REDACTED]"));
    assert_eq!(input_only.response, json!({ "text": "secret answer" }));
    let output_only = masked(false, true);
    assert_eq!(output_only.response, json!("[REDACTED]"));
    assert_eq!(
        output_only.messages,
        json!([{ "role": "user", "content": "secret question" }])
    );
    let untouched = usage_with(2, None).masked().content.unwrap();
    assert_eq!(untouched.response, json!({ "text": "secret answer" }));
}

#[test]
fn only_the_named_destinations_and_no_log_leave_a_usage_event_out() {
    let named = usage_with(
        1,
        Some(EventControls {
            disabled: BTreeSet::from([id(1)]),
            ..EventControls::default()
        }),
    );
    assert!(named.left_out_of(id(1)));
    assert!(!named.left_out_of(id(2)));
    let no_log = usage_with(
        2,
        Some(EventControls {
            no_log: true,
            ..EventControls::default()
        }),
    );
    assert!(no_log.left_out_of(id(1)) && no_log.left_out_of(id(9)));
    assert!(!usage_with(3, None).left_out_of(id(1)));
    let mut audit = usage_with(
        4,
        Some(EventControls {
            no_log: true,
            ..EventControls::default()
        }),
    );
    audit.kind = EventKind::AdminAudit;
    audit.body = EventBody::Other(json!({ "action": "key.create" }));
    assert!(
        !audit.left_out_of(id(1)),
        "audit and alert events carry no request controls and are never left out"
    );
}

pub(super) async fn log_usage(
    env: &super::delivery::Env,
    seq: i64,
    ids: &FixtureIds,
    controls: Option<EventControls>,
) {
    let mut usage = usage_event(
        u64::try_from(seq).unwrap(),
        ids.org,
        ids.team,
        Some(ids.key),
    );
    usage.controls = controls;
    sqlx::query!(
        "INSERT INTO event_log (seq, event_day, event_id, kind, org_id, team_id, key_id, metadata)
         VALUES ($1, current_date, $2, 'usage', $3, $4, $5, $6)",
        seq,
        to_uuid(usage.event_id.ulid()),
        to_uuid(ids.org),
        to_uuid(ids.team),
        to_uuid(ids.key),
        serde_json::to_value(&usage).unwrap()
    )
    .execute(&env.pool)
    .await
    .unwrap();
}

pub(super) async fn log_audit(env: &super::delivery::Env, seq: i64, ids: &FixtureIds) {
    sqlx::query!(
        "INSERT INTO event_log (seq, event_day, event_id, kind, org_id, team_id, key_id, metadata)
         VALUES ($1, current_date, gen_random_uuid(), 'admin_audit', $2, $3, $4, $5)",
        seq,
        to_uuid(ids.org),
        to_uuid(ids.team),
        to_uuid(ids.key),
        json!({ "action": "key.create" })
    )
    .execute(&env.pool)
    .await
    .unwrap();
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn the_delivery_worker_leaves_out_what_the_request_names_and_keeps_audit_and_billing() {
    bounded(async {
        let env = setup("req_ctl_delivery").await;
        let ids = env.tenant().await;
        let first = FakeDestination::start().await.unwrap();
        let second = FakeDestination::start().await.unwrap();
        let a = env.add("first", org_scope(&ids), &first.endpoint()).await;
        let b = env.add("second", org_scope(&ids), &second.endpoint()).await;
        log_usage(
            &env,
            1,
            &ids,
            Some(EventControls {
                disabled: BTreeSet::from([a]),
                ..EventControls::default()
            }),
        )
        .await;
        log_usage(
            &env,
            2,
            &ids,
            Some(EventControls {
                no_log: true,
                ..EventControls::default()
            }),
        )
        .await;
        log_usage(&env, 3, &ids, None).await;
        log_audit(&env, 4, &ids).await;
        sqlx::query!("UPDATE event_log_watermark SET high = 4")
            .execute(&env.pool)
            .await
            .unwrap();
        let running = start(env.worker(DeliveryRig::new(WIDE).loopback_for_every_scope()));
        env.wait_cursor(a, 4).await;
        env.wait_cursor(b, 4).await;
        running.stop().await;

        let log = env.event_ids().await;
        let seqs = |fake: &FakeDestination| -> BTreeSet<i64> {
            let delivered: BTreeSet<String> = fake.delivered_ids().into_iter().collect();
            log.iter()
                .filter(|(_, id)| delivered.contains(*id))
                .map(|(seq, _)| *seq)
                .collect()
        };
        assert_eq!(
            seqs(&first),
            BTreeSet::from([3, 4]),
            "named out of the first event, no-log out of the second, the audit event still arrives"
        );
        assert_eq!(seqs(&second), BTreeSet::from([1, 3, 4]));
        env.close().await;
    })
    .await;
}

async fn log_request_end(
    env: &super::delivery::Env,
    seq: i64,
    ids: &FixtureIds,
    controls: Option<EventControls>,
) {
    use litellm_domain::ids::{ApiKeyId, OrgId, RequestId, TeamId};
    use litellm_domain::router::UpstreamErrorClass;
    use litellm_domain::usage::event::{ErrorClass, RequestEnd};
    let end = RequestEnd {
        request_id: RequestId::from_ulid(Ulid::new()),
        parent_request_id: None,
        org: OrgId::new(ids.org),
        team: TeamId::new(ids.team),
        key: Some(ApiKeyId::new(ids.key)),
        controls,
        trace: None,
        received: "2026-11-01T00:00:00Z".parse().unwrap(),
        completed: "2026-11-01T00:00:09Z".parse().unwrap(),
        error: ErrorClass::Upstream(UpstreamErrorClass::Overloaded),
    };
    sqlx::query!(
        "INSERT INTO event_log (seq, event_day, event_id, kind, org_id, team_id, key_id, metadata)
         VALUES ($1, current_date, gen_random_uuid(), 'request_end', $2, $3, $4, $5)",
        seq,
        to_uuid(ids.org),
        to_uuid(ids.team),
        to_uuid(ids.key),
        serde_json::to_value(&end).unwrap()
    )
    .execute(&env.pool)
    .await
    .unwrap();
}

#[test]
fn a_request_end_event_is_left_out_like_the_usage_events_of_its_request() {
    use litellm_domain::usage::event::RequestEnd;
    let end = |controls: Option<EventControls>| IntegrationEvent {
        schema_version: 1,
        seq: 1,
        event_id: litellm_domain::ids::EventId::new(Ulid::new()),
        kind: EventKind::RequestEnd,
        org: None,
        team: None,
        key: None,
        body: EventBody::Other(
            serde_json::to_value(RequestEnd {
                request_id: litellm_domain::ids::RequestId::from_ulid(Ulid::new()),
                parent_request_id: None,
                org: litellm_domain::ids::OrgId::new(Ulid::new()),
                team: litellm_domain::ids::TeamId::new(Ulid::new()),
                key: None,
                controls,
                trace: None,
                received: "2026-11-01T00:00:00Z".parse().unwrap(),
                completed: "2026-11-01T00:00:09Z".parse().unwrap(),
                error: litellm_domain::usage::event::ErrorClass::Cancelled,
            })
            .unwrap(),
        ),
        content: None,
    };
    let named = end(Some(EventControls {
        disabled: BTreeSet::from([id(1)]),
        ..EventControls::default()
    }));
    assert!(named.left_out_of(id(1)) && !named.left_out_of(id(2)));
    let no_log = end(Some(EventControls {
        no_log: true,
        ..EventControls::default()
    }));
    assert!(no_log.left_out_of(id(1)) && no_log.left_out_of(id(9)));
    assert!(!end(None).left_out_of(id(1)));
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn a_key_scoped_destination_gets_the_request_end_unless_the_request_disabled_it() {
    bounded(async {
        let env = setup("req_ctl_request_end").await;
        let ids = env.tenant().await;
        let first = FakeDestination::start().await.unwrap();
        let second = FakeDestination::start().await.unwrap();
        let a = env
            .add("first", super::delivery::key_scope(&ids), &first.endpoint())
            .await;
        let b = env
            .add(
                "second",
                super::delivery::key_scope(&ids),
                &second.endpoint(),
            )
            .await;
        log_request_end(
            &env,
            1,
            &ids,
            Some(EventControls {
                disabled: BTreeSet::from([a]),
                ..EventControls::default()
            }),
        )
        .await;
        log_request_end(
            &env,
            2,
            &ids,
            Some(EventControls {
                no_log: true,
                ..EventControls::default()
            }),
        )
        .await;
        log_request_end(&env, 3, &ids, None).await;
        sqlx::query!("UPDATE event_log_watermark SET high = 3")
            .execute(&env.pool)
            .await
            .unwrap();
        let running = start(env.worker(DeliveryRig::new(WIDE).loopback_for_every_scope()));
        env.wait_cursor(a, 3).await;
        env.wait_cursor(b, 3).await;
        running.stop().await;

        let log = env.event_ids().await;
        let seqs = |fake: &FakeDestination| -> BTreeSet<i64> {
            let delivered: BTreeSet<String> = fake.delivered_ids().into_iter().collect();
            log.iter()
                .filter(|(_, id)| delivered.contains(*id))
                .map(|(seq, _)| *seq)
                .collect()
        };
        assert_eq!(
            seqs(&first),
            BTreeSet::from([3]),
            "a key-scoped destination gets its key's request end; named out and no-log are left out"
        );
        assert_eq!(seqs(&second), BTreeSet::from([1, 3]));
        env.close().await;
    })
    .await;
}

async fn request_ends(rig: &Rig) -> Vec<litellm_domain::usage::event::RequestEnd> {
    sqlx::query_scalar!(
        r#"SELECT metadata AS "metadata!" FROM event_outbox WHERE kind = 'request_end'
            ORDER BY created_seq"#
    )
    .fetch_all(rig.pg())
    .await
    .unwrap()
    .into_iter()
    .map(|metadata| serde_json::from_value(metadata).unwrap())
    .collect()
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn the_request_end_carries_the_key_and_the_controls_and_no_log_writes_none() {
    bounded(async {
        let rig = rig("req_ctl_request_end").await;
        install(&rig, true, RuntimeDecision::Allowed, false);
        *rig.stub.fail.lock().unwrap() = Some(litellm_ports::provider::UpstreamError {
            class: litellm_domain::router::UpstreamErrorClass::Overloaded,
            status: None,
            provider_code: None,
            retry_after: None,
            sent: false,
        });
        let named = id(1).to_string();
        rig.pipe
            .run(rig.inbound(
                chat(json!({})),
                &[("x-litellm-disable-integrations", named.as_str())],
            ))
            .await
            .unwrap_err();
        let ends = request_ends(&rig).await;
        let [end] = ends.as_slice() else {
            panic!("one end event: {ends:?}");
        };
        assert!(end.key.is_some(), "a key-scoped destination can receive it");
        assert_eq!(
            end.controls,
            Some(EventControls {
                disabled: BTreeSet::from([id(1)]),
                ..EventControls::default()
            }),
            "the controls its usage events carry"
        );

        rig.pipe
            .run(rig.inbound(
                chat(json!({})),
                &[("x-litellm-disable-integrations", "no-log")],
            ))
            .await
            .unwrap_err();
        assert_eq!(
            request_ends(&rig).await.len(),
            1,
            "a no-log request writes no end event"
        );
        rig.close().await;
    })
    .await;
}
