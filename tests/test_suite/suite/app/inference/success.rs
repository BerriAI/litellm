//! The success path of the pipeline: settlement arithmetic, response headers, the cache write
//! after commit, a cache hit, `post_call` plugins and the settlement retry loop.
//!
//! D2 exception (plan E-T21-1, control-side ruling): the upstream here is a typed `ChatProvider`
//! stub (`rig::StubChat`) injected through the provider port. Its usage numbers are chosen by the
//! tests and serve only to check this repository's arithmetic and control flow; the stub imitates
//! no provider's bytes. Real-byte success replays arrive with Task 33.

use std::sync::atomic::Ordering;
use std::time::Duration;

use litellm_app::error::AppError;
use litellm_app::inference::ResponseBody;
use litellm_domain::admission::models::ModelGroupKind;
use litellm_domain::cost::apply::{PricingContext, apply};
use litellm_domain::cost::version::{OverridesRevision, PriceVersion};
use litellm_domain::money::Money;
use litellm_domain::router::policy::RoutingPolicy;
use litellm_test_suite::tenant::GroupPolicy;
use serde_json::Value;

use super::rig::{Edit, Rig, STUB, base_of, binding, chat, closed_base};
use crate::app::admission::e2e::Setup;
use crate::support::bounded;

pub(crate) const PRICED_MODEL: &str = "gpt-4o";

fn quick(edit: impl FnOnce(&mut RoutingPolicy)) -> GroupPolicy {
    let mut routing = RoutingPolicy::default();
    routing.retry.base_ms = 1;
    routing.retry.max_ms = 1;
    edit(&mut routing);
    GroupPolicy {
        routing,
        ..GroupPolicy::default()
    }
}

/// What the stub's usage costs under the catalog row of the priced model.
pub(crate) fn expected_cost(rig: &Rig) -> Money {
    let snapshot = rig.stack.running.handle.load();
    let entry = snapshot
        .catalog
        .as_deref()
        .unwrap()
        .entry(PRICED_MODEL)
        .unwrap();
    let version = PriceVersion {
        catalog: snapshot.global.active_catalog.as_ref().unwrap().id,
        overrides: OverridesRevision(0),
    };
    apply(
        &entry.lowered.prices,
        &entry.lowered.adjustments,
        &rig.stub.usage,
        &PricingContext {
            at: jiff::Timestamp::now(),
            explicit_cache: false,
            price_version: version,
        },
    )
    .unwrap()
    .total
}

fn answer(body: &ResponseBody<litellm_app::inference::ChatEndpoint>) -> Value {
    let ResponseBody::Complete(response) = body else {
        panic!("a complete response was expected");
    };
    serde_json::to_value(response).unwrap()["choices"][0]["message"]["content"].clone()
}

async fn stubbed(rig: &mut Rig, name: &str) -> litellm_domain::ids::DeploymentId {
    let group = rig.group(name, ModelGroupKind::Exact, quick(|_| {})).await;
    let deployment = rig
        .deployment(group, STUB, closed_base(), PRICED_MODEL)
        .await;
    rig.publish().await;
    deployment
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn success_settles_at_the_priced_amount_and_sets_the_headers() {
    bounded(async {
        let mut rig = Rig::open("inf_ok", Setup::default()).await;
        let deployment = stubbed(&mut rig, "stubbed").await;
        let response = rig.call(chat("stubbed"), &[]).await.unwrap();
        let cost = expected_cost(&rig);
        assert!(cost > Money::ZERO);
        assert_eq!(response.status, 200);
        assert_eq!(response.headers.response_cost, Some(cost));
        assert_eq!(response.headers.model_group, "stubbed");
        assert_eq!(response.headers.deployment, Some(deployment));
        assert!(!response.headers.fallback);
        assert_eq!(answer(&response.body), "original");
        assert_eq!(rig.stub.calls.load(Ordering::SeqCst), 1);
        assert_eq!(rig.stack.in_state("settled").await, 1);
        assert_eq!(rig.stack.in_state("dispatched").await, 0);
        let text = rig.metrics.render();
        assert!(
            text.contains(r#"provider="stubchat",status_class="2xx"} 1"#),
            "{text}"
        );
        rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn a_fallback_success_is_marked_and_names_the_serving_group() {
    bounded(async {
        let mut rig = Rig::open("inf_ok_fallback", Setup::default()).await;
        let backup = rig
            .group("backup", ModelGroupKind::Exact, quick(|_| {}))
            .await;
        rig.deployment(backup, STUB, closed_base(), PRICED_MODEL)
            .await;
        let primary = rig
            .group(
                "primary",
                ModelGroupKind::Exact,
                quick(|r| r.fallbacks.generic = vec![backup]),
            )
            .await;
        rig.deployment(
            primary,
            "mistral",
            base_of("127.0.0.1:1".parse().unwrap()),
            "mistral-small-latest",
        )
        .await;
        rig.publish().await;
        let response = rig.call(chat("primary"), &[]).await.unwrap();
        assert!(response.headers.fallback);
        assert_eq!(response.headers.model_group, "backup");
        assert_eq!(response.headers.response_cost, Some(expected_cost(&rig)));
        assert_eq!(
            rig.stack.in_state("settled").await,
            2,
            "the failed attempt and the served one"
        );
        rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn a_cache_hit_settles_at_zero_without_calling_the_provider() {
    bounded(async {
        let mut rig = Rig::open("inf_ok_cache", Setup::default()).await;
        stubbed(&mut rig, "cached").await;
        rig.call(chat("cached"), &[]).await.unwrap();
        assert!(
            rig.cache_slot.lock().unwrap().is_some(),
            "written after the commit"
        );
        rig.cache_reuse.store(true, Ordering::SeqCst);
        let hit = rig.call(chat("cached"), &[]).await.unwrap();
        assert_eq!(rig.stub.calls.load(Ordering::SeqCst), 1);
        assert_eq!(hit.headers.response_cost, Some(Money::ZERO));
        assert_eq!(answer(&hit.body), "original");
        assert_eq!(rig.stack.in_state("settled").await, 2);
        let events = sqlx::query_scalar!(r#"SELECT count(*) AS "n!" FROM spend_events"#)
            .fetch_one(&rig.stack.fx.h.pool)
            .await
            .unwrap();
        assert_eq!(events, 2);
        rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn post_call_plugins_rewrite_the_answer_but_not_the_cached_result() {
    bounded(async {
        let mut rig = Rig::open_full(
            "inf_ok_post",
            Setup::default(),
            false,
            vec![binding(Edit::RewriteAnswer)],
        )
        .await;
        stubbed(&mut rig, "plugged").await;
        let response = rig.call(chat("plugged"), &[]).await.unwrap();
        assert_eq!(answer(&response.body), "rewritten");
        let stored = rig.cache_slot.lock().unwrap().clone().unwrap();
        assert_eq!(stored.body["choices"][0]["message"]["content"], "original");
        assert!(stored.complete);
        rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn unconfirmed_settlements_are_retried_three_times_then_refused() {
    bounded(async {
        let mut rig = Rig::open("inf_ok_retry", Setup::default()).await;
        stubbed(&mut rig, "retried").await;
        rig.settle_retries.store(3, Ordering::SeqCst);
        let settled = rig.call(chat("retried"), &[]).await;
        assert!(
            settled.is_ok(),
            "the third retry reaches the ledger: {settled:?}"
        );
        assert_eq!(rig.stack.in_state("settled").await, 1);
        rig.settle_retries.store(4, Ordering::SeqCst);
        let refused = rig.call(chat("retried"), &[]).await;
        assert!(
            matches!(refused, Err(AppError::SettlementUnavailable)),
            "{refused:?}"
        );
        rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn an_unauthorized_fallback_target_is_skipped() {
    bounded(async {
        let mut rig = Rig::open("inf_ok_skip", Setup::default()).await;
        let backup = rig
            .group("backup", ModelGroupKind::Exact, quick(|_| {}))
            .await;
        rig.deployment(backup, STUB, closed_base(), PRICED_MODEL)
            .await;
        let forbidden = rig
            .group_granted("forbidden", ModelGroupKind::Exact, quick(|_| {}), false)
            .await;
        rig.deployment(forbidden, STUB, closed_base(), PRICED_MODEL)
            .await;
        let primary = rig
            .group(
                "primary",
                ModelGroupKind::Exact,
                quick(|r| r.fallbacks.generic = vec![forbidden, backup]),
            )
            .await;
        rig.deployment(
            primary,
            "mistral",
            base_of("127.0.0.1:1".parse().unwrap()),
            "mistral-small-latest",
        )
        .await;
        rig.publish().await;
        let response = rig.call(chat("primary"), &[]).await.unwrap();
        assert_eq!(response.headers.model_group, "backup");
        assert!(
            rig.plans
                .lock()
                .unwrap()
                .iter()
                .all(|plan| plan.served_group != forbidden),
            "the caller may not use that group, so no attempt was admitted on it"
        );
        rig.close().await;
    })
    .await;
}

fn upstream_failure(status: u16) -> litellm_ports::provider::UpstreamError {
    litellm_ports::provider::UpstreamError {
        class: litellm_domain::router::UpstreamErrorClass::BadRequest,
        status: Some(status),
        provider_code: None,
        retry_after: None,
        sent: true,
    }
}

fn opt_in() -> litellm_domain::router::policy::DeploymentParams {
    litellm_domain::router::policy::DeploymentParams {
        clientside_credentials: Some(litellm_domain::router::policy::ClientCredentials {
            mode: litellm_domain::router::policy::ClientCredentialsMode::ApiKey,
            allowed_origins: Vec::new(),
        }),
        ..Default::default()
    }
}

fn byok_capability(rig: &Rig) {
    rig.caps
        .0
        .lock()
        .unwrap()
        .insert(litellm_domain::controls::rules::Capability::ByokRequest);
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn usage_events_record_mock_controls_credential_source_and_routing() {
    bounded(async {
        let mut rig = Rig::open("inf_events", Setup::default()).await;
        byok_capability(&rig);
        let group = rig
            .group("evented", ModelGroupKind::Exact, quick(|_| {}))
            .await;
        let deployment = rig
            .deployment_with(group, STUB, closed_base(), PRICED_MODEL, &opt_in())
            .await;
        rig.publish().await;
        rig.call(chat("evented"), &[]).await.unwrap();
        rig.call(
            serde_json::json!({"model": "evented", "messages": [{"role": "user", "content": "hi"}],
                               "litellm": {"credentials": {"api_key": "caller-key"}}}),
            &[],
        )
        .await
        .unwrap();
        let events = rig.events().await;
        assert_eq!(events.len(), 2);
        assert!(events.iter().all(|e| !e.mock));
        assert_eq!(events[0].credential_source.as_deref(), Some("deployment"));
        assert_eq!(events[1].credential_source.as_deref(), Some("request"));
        assert_eq!(events[1].controls_used, serde_json::json!(["credentials"]));
        let routing = events[0].routing_decision.clone().unwrap();
        assert_eq!(routing["deployment"], deployment.to_string());
        assert_eq!(routing["served_group"], group.to_string());
        assert_eq!(routing["fallback"], false);
        rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn only_statuses_the_adapter_declares_settle_as_proven_zero() {
    bounded(async {
        let mut rig = Rig::open("inf_proven", Setup::default()).await;
        stubbed(&mut rig, "declared").await;
        *rig.stub.fail.lock().unwrap() = Some(upstream_failure(422));
        let declared = rig.call(chat("declared"), &[]).await;
        assert!(
            matches!(declared, Err(AppError::Upstream(_))),
            "{declared:?}"
        );
        assert_eq!(
            rig.stack.in_state("settled").await,
            1,
            "422 is declared unbilled"
        );
        assert_eq!(rig.stack.in_state("uncertain").await, 0);
        *rig.stub.fail.lock().unwrap() = Some(upstream_failure(500));
        let undeclared = rig.call(chat("declared"), &[]).await;
        assert!(matches!(undeclared, Err(AppError::Upstream(_))));
        assert_eq!(
            rig.stack.in_state("uncertain").await,
            1,
            "a 500 cannot prove zero"
        );
        assert_eq!(rig.stack.in_state("settled").await, 1);
        rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn request_credential_failures_do_not_cool_down_the_shared_deployment() {
    bounded(async {
        use litellm_domain::router::health::HealthState;
        use litellm_ports::health::HealthKey;
        let mut rig = Rig::open("inf_byok_health", Setup::default()).await;
        byok_capability(&rig);
        let own = rig.group("own", ModelGroupKind::Exact, quick(|_| {})).await;
        let byok_deployment = rig
            .deployment_with(own, STUB, closed_base(), PRICED_MODEL, &opt_in())
            .await;
        let plain = rig.group("plain", ModelGroupKind::Exact, quick(|_| {})).await;
        let plain_deployment = rig
            .deployment(plain, STUB, closed_base(), PRICED_MODEL)
            .await;
        let other_plain = rig
            .deployment(plain, STUB, closed_base(), PRICED_MODEL)
            .await;
        let other_byok = rig
            .deployment_with(own, STUB, closed_base(), PRICED_MODEL, &opt_in())
            .await;
        rig.publish().await;
        let mut limited = upstream_failure(429);
        limited.class = litellm_domain::router::UpstreamErrorClass::RateLimited;
        *rig.stub.fail.lock().unwrap() = Some(limited);
        let byok = serde_json::json!({"model": "own", "messages": [{"role": "user", "content": "hi"}],
                                      "litellm": {"credentials": {"api_key": "theirs"}, "num_retries": 0}});
        assert!(matches!(rig.call(byok, &[]).await, Err(AppError::Upstream(_))));
        let plain_call = serde_json::json!({"model": "plain", "messages": [{"role": "user", "content": "hi"}],
                                            "litellm": {"num_retries": 0}});
        assert!(matches!(rig.call(plain_call, &[]).await, Err(AppError::Upstream(_))));
        rig.health.flush().await;
        tokio::time::sleep(Duration::from_millis(1_200)).await;
        let state = |deployment| HealthKey {
            deployment,
            captured: None,
            org: Some(rig.stack.fx.org),
        };
        let mut cooling = 0;
        for deployment in [plain_deployment, other_plain] {
            let cools = matches!(
                rig.health.state(&state(deployment)).await,
                HealthState::CoolingDown { .. }
            );
            cooling += usize::from(cools);
        }
        assert_eq!(
            cooling, 1,
            "the control: a failure with the platform credential cools the deployment that served it"
        );
        for deployment in [byok_deployment, other_byok] {
            assert_eq!(
                rig.health.state(&state(deployment)).await,
                HealthState::Healthy,
                "the caller's own key must not cool the shared deployment"
            );
        }
        rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn both_output_caps_are_tightened() {
    bounded(async {
        let mut rig = Rig::open("inf_both_caps", Setup::default()).await;
        stubbed(&mut rig, "capped").await;
        let capacity = rig
            .stack
            .running
            .handle
            .load()
            .catalog
            .as_deref()
            .and_then(|catalog| catalog.entry(PRICED_MODEL))
            .and_then(|entry| entry.capabilities.max_output_tokens)
            .unwrap();
        rig.call(
            serde_json::json!({"model": "capped", "max_tokens": 100_000_000u64,
                               "max_completion_tokens": 90_000_000u64,
                               "messages": [{"role": "user", "content": "hi"}]}),
            &[],
        )
        .await
        .unwrap();
        let (plain, completion) = {
            let seen = rig.stub.seen.lock().unwrap();
            (seen[0].max_tokens, seen[0].max_completion_tokens)
        };
        assert_eq!(plain, Some(capacity));
        assert_eq!(completion, Some(capacity));
        rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn a_rejected_answer_is_still_settled() {
    bounded(async {
        let mut rig = Rig::open_full(
            "inf_ok_reject",
            Setup::default(),
            false,
            vec![binding(Edit::RejectAnswer)],
        )
        .await;
        stubbed(&mut rig, "judged").await;
        let outcome = rig.call(chat("judged"), &[]).await;
        assert!(matches!(outcome, Err(AppError::Plugin(_))), "{outcome:?}");
        assert_eq!(
            rig.stack.in_state("settled").await,
            1,
            "the provider answered and is paid"
        );
        assert_eq!(rig.stack.in_state("dispatched").await, 0);
        assert!(
            rig.cache_slot.lock().unwrap().is_none(),
            "a rejected answer is not cached"
        );
        rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn a_guardrail_post_call_block_is_a_typed_error_still_settled_and_not_cached() {
    bounded(async {
        let mut rig = Rig::open_full(
            "inf_ok_guardrail_post",
            Setup::default(),
            false,
            vec![crate::app::guardrails::plugin::post_call_block_binding()],
        )
        .await;
        stubbed(&mut rig, "judged").await;
        let outcome = rig.call(chat("judged"), &[]).await;
        assert!(
            matches!(outcome, Err(AppError::GuardrailBlocked(_))),
            "{outcome:?}"
        );
        assert_eq!(rig.stack.in_state("settled").await, 1);
        assert_eq!(rig.stack.in_state("dispatched").await, 0);
        assert!(rig.cache_slot.lock().unwrap().is_none());
        rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn a_fail_open_guardrail_whose_edit_cannot_be_applied_never_reaches_upstream() {
    bounded(async {
        let mut rig = Rig::open_full(
            "inf_ok_guardrail_unapplied",
            Setup::default(),
            false,
            vec![crate::app::guardrails::plugin::unapplicable_edit_binding()],
        )
        .await;
        stubbed(&mut rig, "judged").await;
        let outcome = rig.call(serde_json::json!({"model": "judged", "messages": [{"role": "user", "content": "my secret-token here"}]}), &[]).await;
        assert!(matches!(outcome, Err(AppError::GuardrailUnavailable { .. })), "{outcome:?}");
        assert!(
            rig.stub.seen.lock().unwrap().is_empty(),
            "the original body was not sent upstream"
        );
        rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn the_price_version_carries_the_snapshots_override_revision() {
    bounded(async {
        let mut rig = Rig::open("inf_overrides", Setup::default()).await;
        rig.add_overrides_revision(5).await;
        stubbed(&mut rig, "versioned").await;
        rig.call(chat("versioned"), &[]).await.unwrap();
        let overrides = rig.plans.lock().unwrap()[0].ops[0]
            .bound
            .price_version
            .overrides
            .0;
        assert_eq!(overrides, 5);
        rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn byok_bases_are_held_to_the_allowed_origins_and_cache_controls_pass() {
    bounded(async {
        use litellm_domain::router::policy::{ClientCredentials, ClientCredentialsMode, DeploymentParams};
        let mut rig = Rig::open("inf_byok_base", Setup::default()).await;
        byok_capability(&rig);
        let group = rig.group("based", ModelGroupKind::Exact, quick(|_| {})).await;
        rig.deployment_with(
            group,
            STUB,
            closed_base(),
            PRICED_MODEL,
            &DeploymentParams {
                clientside_credentials: Some(ClientCredentials {
                    mode: ClientCredentialsMode::ApiKeyAndBase,
                    allowed_origins: vec!["http://127.0.0.1:9".to_owned(), ".allowed.test".to_owned()],
                }),
                ..Default::default()
            },
        )
        .await;
        let keyed = rig.group("keyed", ModelGroupKind::Exact, quick(|_| {})).await;
        rig.deployment_with(keyed, STUB, closed_base(), PRICED_MODEL, &opt_in()).await;
        rig.publish().await;
        let with_base = |model: &str, base: &str| {
            serde_json::json!({"model": model, "messages": [{"role": "user", "content": "hi"}],
                "litellm": {"credentials": {"api_key": "k", "api_base": base}}})
        };
        for base in ["http://127.0.0.1:9/v1", "https://eu.allowed.test/v1"] {
            assert!(rig.call(with_base("based", base), &[]).await.is_ok(), "{base}");
        }
        let elsewhere = rig.call(with_base("based", "https://evil.example/v1"), &[]).await;
        assert!(matches!(elsewhere, Err(AppError::InvalidRequest { .. })), "{elsewhere:?}");
        let key_only = rig.call(with_base("keyed", "http://127.0.0.1:9/v1"), &[]).await;
        assert!(matches!(key_only, Err(AppError::InvalidRequest { .. })), "{key_only:?}");
        let controlled = rig
            .call(
                serde_json::json!({"model": "based", "messages": [{"role": "user", "content": "hi"}],
                    "litellm": {"timeout": 30, "cache": {"no_store": true, "ttl": 60, "max_age": 30}}}),
                &[],
            )
            .await;
        assert!(controlled.is_ok(), "{controlled:?}");
        rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn a_reload_mid_call_does_not_change_the_pricing_snapshot() {
    bounded(async {
        let mut rig = Rig::open("inf_reload_price", Setup::default()).await;
        stubbed(&mut rig, "frozen").await;
        let cost = expected_cost(&rig);
        assert!(cost > Money::ZERO);
        rig.stub.pause.store(true, Ordering::SeqCst);
        let call = rig.call(chat("frozen"), &[]);
        let reload = async {
            rig.stub.entered.notified().await;
            // the live snapshot no longer prices the model at all
            rig.swap_catalog_without(PRICED_MODEL).await;
            rig.stub.release.notify_one();
        };
        let (response, ()) = tokio::join!(call, reload);
        let response = response.unwrap();
        assert_eq!(
            response.headers.response_cost,
            Some(cost),
            "priced under the snapshot the call froze, not the one loaded since"
        );
        rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn a_call_that_cannot_be_priced_is_settled_uncertain_not_left_dispatched() {
    bounded(async {
        let mut rig = Rig::open("inf_unpriceable", Setup::default()).await;
        stubbed(&mut rig, "extreme").await;
        rig.stub.overflow.store(true, Ordering::SeqCst);
        let outcome = rig.call(chat("extreme"), &[]).await;
        assert!(matches!(outcome, Err(AppError::Internal(_))), "{outcome:?}");
        assert_eq!(
            rig.stack.in_state("dispatched").await,
            0,
            "not left to lease recovery"
        );
        assert_eq!(
            rig.stack.in_state("uncertain").await,
            1,
            "paid for, amount unknown"
        );
        rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn the_frozen_request_keeps_no_litellm_object_or_request_key() {
    bounded(async {
        let mut rig = Rig::open("inf_raw", Setup::default()).await;
        byok_capability(&rig);
        let group = rig
            .group("clean", ModelGroupKind::Exact, quick(|_| {}))
            .await;
        rig.deployment_with(group, STUB, closed_base(), PRICED_MODEL, &opt_in())
            .await;
        rig.publish().await;
        rig.call(
            serde_json::json!({"model": "clean", "max_tokens": 77_000_000u64,
                               "messages": [{"role": "user", "content": "hi"}],
                               "litellm": {"credentials": {"api_key": "caller-secret-key"},
                                           "spend_metadata": {"a": 1}}}),
            &[],
        )
        .await
        .unwrap();
        let raws = rig.stub.raws.lock().unwrap().clone();
        assert!(!raws.is_empty());
        for raw in raws {
            let text = String::from_utf8_lossy(&raw).to_string();
            assert!(
                !text.contains("litellm") && !text.contains("caller-secret-key"),
                "{text}"
            );
            assert!(
                !text.contains("77000000"),
                "the loose cap must not survive: {text}"
            );
        }
        rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn a_blocking_plugin_that_stops_the_upstream_settles_the_attempt_uncertain() {
    bounded(async {
        use litellm_test_suite::faults::{Fault, FaultProxy};
        use litellm_test_suite::http_fixture::HttpFixture;
        let mut rig = Rig::open_full(
            "inf_cancelled",
            Setup::default(),
            false,
            vec![binding(Edit::RejectDuring)],
        )
        .await;
        let group = rig
            .group("halted", ModelGroupKind::Exact, quick(|_| {}))
            .await;
        let upstream = HttpFixture::start(None).await.unwrap();
        let slow = FaultProxy::start(
            format!("127.0.0.1:{}", upstream.port()).parse().unwrap(),
            Fault::DelayFirstByte(Duration::from_millis(1_500)),
        )
        .await
        .unwrap();
        rig.deployment(
            group,
            "mistral",
            base_of(slow.addr()),
            "mistral-small-latest",
        )
        .await;
        rig.publish().await;
        let outcome = rig
            .call(
                serde_json::json!({"model": "halted", "max_tokens": 5,
                    "messages": [{"role": "user", "content": "hi"}],
                    "litellm": {"num_retries": 0, "disable_fallbacks": true}}),
                &[],
            )
            .await;
        assert!(
            matches!(
                &outcome,
                Err(AppError::Plugin(
                    litellm_app::plugins::PluginRejection::Rejected { status: 451, .. }
                ))
            ),
            "{outcome:?}"
        );
        assert_eq!(rig.stack.in_state("dispatched").await, 0);
        assert_eq!(
            rig.stack.in_state("uncertain").await,
            1,
            "a stopped call proves nothing"
        );
        assert!(
            rig.events().await.is_empty(),
            "an uncertain operation has no usage event yet"
        );
        rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn a_wildcard_deployment_event_records_the_model_it_served() {
    bounded(async {
        use litellm_domain::admission::models::WildcardPolicy;
        use litellm_domain::usage::detail::UsageDetail;
        let mut rig = Rig::open("inf_captured", Setup::default()).await;
        let wild = rig.wildcard("wild/*", WildcardPolicy::default()).await;
        rig.deployment(wild, STUB, closed_base(), "{capture}").await;
        stubbed(&mut rig, "exact").await;
        rig.publish().await;
        let served = rig
            .call(chat(&format!("wild/{PRICED_MODEL}")), &[])
            .await
            .unwrap();
        assert_eq!(served.status, 200);
        rig.call(chat("exact"), &[]).await.unwrap();
        let captured: Vec<Option<String>> = rig
            .settled
            .lock()
            .unwrap()
            .iter()
            .map(|item| match &item.usage_detail {
                UsageDetail::Llm { captured_model, .. } => captured_model.clone(),
                other => panic!("not a model call: {other:?}"),
            })
            .collect();
        assert_eq!(captured, [Some(PRICED_MODEL.to_owned()), None]);
        rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn the_clients_api_version_and_betas_reach_the_provider_call() {
    bounded(async {
        let mut rig = Rig::open("inf_client_headers", Setup::default()).await;
        stubbed(&mut rig, "stubbed").await;
        let mut inbound = rig.inbound(
            chat("stubbed"),
            &[
                ("anthropic-beta", "a-1"),
                ("Anthropic-Beta", "b-2"),
                ("x-unrelated", "ignored"),
            ],
        );
        inbound.api_version = Some("2024-10-21".to_owned());
        rig.pipe.run(inbound).await.unwrap();
        rig.call(chat("stubbed"), &[]).await.unwrap();
        let seen = rig
            .stub
            .client_headers
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone();
        assert_eq!(
            seen,
            vec![
                litellm_ports::provider::ClientHeaders {
                    api_version: Some("2024-10-21".to_owned()),
                    anthropic_beta: Some("a-1,b-2".to_owned()),
                },
                litellm_ports::provider::ClientHeaders::default(),
            ]
        );
        rig.close().await;
    })
    .await;
}
