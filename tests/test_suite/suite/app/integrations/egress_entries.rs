//! Every entry point that reaches the outbound network goes through the same egress policy
//! (design §8.19.5, plan D4): integration delivery, the test send, the guardrail vendor call and
//! the alert channel. Each row drives the real entry point with a tenant destination that names
//! an address the platform itself may reach, and asserts that nothing arrived there.

use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::Duration;

use futures_util::future::BoxFuture;
use litellm_app::guardrails::runner::{GuardrailInstance, GuardrailRunner, RequestModels, RunCtx};
use litellm_app::integrations::{ConnectionTester, TestSendError, TestSendServices};
use litellm_app::{SystemClock, UlidGen};
use litellm_domain::guardrails::Mode;
use litellm_domain::guardrails::failure::{FailurePolicy, GuardrailStatus, OnFail};
use litellm_domain::guardrails::input::{
    Direction, GuardrailInput, RequestFacts, ScanScope, TextPath, TextRef,
};
use litellm_domain::guardrails::mounts::{
    MountCandidate, MountCandidates, MountSource, ResolveOptions, resolve,
};
use litellm_domain::ids::{GuardrailId, ModelGroupId};
use litellm_domain::integrations::IntegrationScope;
use litellm_infra_guardrails_core::StaticGuardrailRegistry;
use litellm_ports::alerting::{AlertWriteError, OpsAlert, OpsAlertWriter};
use litellm_ports::egress::{EgressError, EgressProvider};
use litellm_ports::guardrail::{
    GuardrailDriver, ModelCallError, ModelCallReply, ModelCallRequest, ModelCaller,
    ResolvedGuardrail,
};
use litellm_test_suite::fake_destination::{FakeDestination, FakeDestinationDriver, FakeRegistry};
use litellm_test_suite::fake_guardrail_vendor::{
    Behavior as VendorBehavior, FakeGuardrailVendor, VendorEnvelopeDriver,
};
use litellm_util::redaction::{DEFAULT_MINIMUM_CUSTOM_KEY_LENGTH, SecretRedactor};
use litellm_util::secret::SecretValue;
use serde_json::json;
use ulid::Ulid;

use super::delivery::{
    AllEntitled, NoSecrets, Recorder, Rig, WIDE, eventually, key_scope, org_scope, setup, start,
    team_scope,
};
use crate::support::bounded;

struct NoModels;

impl ModelCaller for NoModels {
    fn call<'a>(
        &'a self,
        _group: &'a str,
        _req: ModelCallRequest,
    ) -> BoxFuture<'a, Result<ModelCallReply, ModelCallError>> {
        Box::pin(async { Err(ModelCallError::Unavailable) })
    }
}

struct DropAlerts;

impl OpsAlertWriter for DropAlerts {
    fn emit<'a>(&'a self, _a: &'a OpsAlert) -> BoxFuture<'a, Result<(), AlertWriteError>> {
        Box::pin(async { Ok(()) })
    }
}

fn runner(egress: Arc<dyn EgressProvider>) -> GuardrailRunner {
    let registry = StaticGuardrailRegistry::new()
        .register(
            &[VendorEnvelopeDriver.name()],
            Arc::new(VendorEnvelopeDriver),
        )
        .unwrap();
    GuardrailRunner::new(
        Arc::new(registry),
        egress,
        Arc::new(DropAlerts),
        Arc::new(Recorder::default()),
        Arc::new(SystemClock),
    )
}

fn guardrail_input() -> GuardrailInput {
    GuardrailInput {
        direction: Direction::Request,
        texts: vec![TextRef {
            path: TextPath::new("/p".to_owned()),
            text: "hello".to_owned(),
        }],
        images: Vec::new(),
        unscannable: Vec::new(),
        tools: Vec::new(),
        tool_calls: Vec::new(),
        structured_messages: None,
        mcp: None,
        model: ModelGroupId::new(Ulid::from_parts(1, 1)),
        stream_holdback_chars: None,
    }
}

async fn call_vendor(
    runner: &GuardrailRunner,
    vendor: &FakeGuardrailVendor,
    scope: IntegrationScope,
    retries: u8,
) -> Vec<GuardrailStatus> {
    let id = GuardrailId::new(Ulid::new());
    let base = vendor.base().unwrap();
    let instance = GuardrailInstance {
        cfg: ResolvedGuardrail {
            id,
            driver: VendorEnvelopeDriver.name().to_owned(),
            config: json!({ "api_base": base.as_str() }),
            secrets: BTreeMap::from([("api_key".to_owned(), SecretValue::new("vk-0123456789"))]),
        },
        scope,
        endpoint: Some(base),
        credential: None,
        failure: FailurePolicy::new(
            OnFail::Closed,
            OnFail::Closed,
            Duration::from_secs(10),
            retries,
        )
        .unwrap(),
        scan: ScanScope::default(),
        models: RequestModels(Arc::new(NoModels)),
        request: RequestFacts::default(),
        vault: litellm_ports::guardrail::PiiVault::default(),
    };
    let set = resolve(
        &MountCandidates {
            items: vec![MountCandidate {
                guardrail: id,
                source: MountSource::Org,
                priority: 0,
                run_in_parallel: false,
                scan_raw_request: false,
            }],
        },
        &ResolveOptions::default(),
    );
    let instances = BTreeMap::from([(id, instance)]);
    let outcome = runner
        .run(
            &set,
            Mode::PreCall,
            &guardrail_input(),
            &RunCtx {
                instances: &instances,
                streaming: false,
            },
        )
        .await;
    outcome.results.iter().map(|r| r.status).collect()
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn every_outbound_entry_point_refuses_a_tenant_destination_on_the_platform_network() {
    bounded(async {
        let env = setup("egress_entries").await;
        let ids = env.tenant().await;
        let scopes = [
            ("org", org_scope(&ids)),
            ("team", team_scope(&ids)),
            ("key", key_scope(&ids)),
        ];

        let destination = FakeDestination::start().await.unwrap();
        let mut destinations = Vec::new();
        for (name, scope) in &scopes {
            destinations.push((*name, env.add(name, *scope, &destination.endpoint()).await));
        }

        env.log_events(1, 2, Some(&ids), true, true).await;
        let running = start(env.worker(Rig::new(WIDE)));
        for (name, id) in &destinations {
            eventually("a refused destination to be paused", || async {
                env.cursor(*id).await.state == "misconfigured"
            })
            .await;
            assert_eq!(env.cursor(*id).await.cursor_seq, 0, "delivery to {name}");
        }
        running.stop().await;
        assert!(destination.received().is_empty(), "integration delivery");

        let tester = ConnectionTester::new(
            env.repo(),
            TestSendServices {
                drivers: Arc::new(FakeRegistry::new(FakeDestinationDriver::new(WIDE))),
                egress: env.egress.clone(),
                secrets: Arc::new(NoSecrets),
                entitlement: Arc::new(AllEntitled),
                clock: Arc::new(SystemClock),
                ids: Arc::new(UlidGen),
                redactor: SecretRedactor::new(DEFAULT_MINIMUM_CUSTOM_KEY_LENGTH).unwrap(),
            },
        );
        for (name, id) in &destinations {
            assert_eq!(
                tester.test_connection(*id).await,
                Err(TestSendError::DestinationRefused),
                "test send to {name}"
            );
        }
        assert!(destination.received().is_empty(), "test send");

        let vendor = FakeGuardrailVendor::start().await.unwrap();
        vendor.always(VendorBehavior::Json(json!({"action": "NONE"})));
        let guardrails = runner(env.egress.clone());
        for (name, scope) in &scopes {
            assert_eq!(
                call_vendor(&guardrails, &vendor, *scope, 2).await,
                vec![GuardrailStatus::FailedClosed],
                "guardrail vendor call from {name}"
            );
        }
        assert_eq!(
            (vendor.requests().len(), vendor.connections()),
            (0, 0),
            "guardrail vendor call"
        );

        let endpoint = url::Url::parse(&destination.endpoint()).unwrap();
        for (name, scope) in &scopes {
            assert_eq!(
                env.egress.egress_for(scope, &endpoint, None).err(),
                Some(EgressError::Policy),
                "alert channel of {name}"
            );
        }
        env.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn guardrail_retries_never_share_a_connection() {
    bounded(async {
        let env = setup("egress_guardrail_retries").await;
        let vendor = FakeGuardrailVendor::start().await.unwrap();
        vendor.always(VendorBehavior::Status(503));
        let guardrails = runner(env.egress.clone());

        let statuses = call_vendor(&guardrails, &vendor, IntegrationScope::Global, 2).await;

        assert_eq!(statuses, vec![GuardrailStatus::FailedClosed]);
        assert_eq!(vendor.requests().len(), 3, "the call and both retries");
        assert_eq!(
            vendor.connections(),
            3,
            "every attempt resolved, checked and connected afresh"
        );
        env.close().await;
    })
    .await;
}
