//! Hedged execution (plan Task 22c; design §8.3, D39): a group with `fastest_response` runs
//! several attempts at once, serves the first one to pass its commit point and cancels and
//! settles the others before the call goes on.
//!
//! D2 exception (plan E-T21-1 ruling, extended to streams by the control side): the upstream is
//! the typed `StubChat` of `rig`, whose scripted chunks and waits only drive this repository's
//! hedging, settlement and control flow. They imitate no provider's bytes.

use std::sync::atomic::Ordering;
use std::time::Duration;

use litellm_app::error::AppError;
use litellm_domain::admission::models::ModelGroupKind;
use litellm_domain::billing::{PartialReason, SettlementBasis};
use litellm_domain::ids::ModelGroupId;
use litellm_domain::router::UpstreamErrorClass;
use litellm_domain::router::policy::Hedge;
use litellm_test_suite::spans::SpanCapture;
use litellm_test_suite::tenant::GroupPolicy;
use serde_json::json;

use super::metrics::{group_labels, has_series, input_of, tokens_series, value_of};
use super::rig::{Edit, Rig, STUB, Scripted, binding, closed_base, default_script, delta, finish};
use super::stream::{
    DONE, all_frames, basis_of, body_of, evidence_of, overloaded, quick, settled_operations,
    streamed, written,
};
use super::success::PRICED_MODEL;
use crate::app::admission::e2e::{Setup, policy, rates};
use crate::support::bounded;

fn hedged(max_parallel: u32, hedge_delay_ms: u64) -> GroupPolicy {
    quick(|routing| {
        routing.fastest_response = Some(Hedge {
            max_parallel,
            hedge_delay_ms,
        });
    })
}

async fn stub_group(rig: &mut Rig, name: &str, policy: GroupPolicy, count: usize) -> ModelGroupId {
    let group = rig.group(name, ModelGroupKind::Exact, policy).await;
    for _ in 0..count {
        rig.deployment(group, STUB, closed_base(), PRICED_MODEL)
            .await;
    }
    rig.publish().await;
    group
}

fn silent_for(wait: Duration) -> Vec<Scripted> {
    let mut script = vec![Scripted::Pause(wait)];
    script.extend(default_script(&litellm_domain::usage::Usage::default()));
    script
}

fn failing_after(wait: Duration) -> Vec<Scripted> {
    vec![
        Scripted::Pause(wait),
        delta(json!({"role": "assistant", "content": ""})),
        Scripted::Fail(overloaded()),
    ]
}

fn slow_then_cut() -> Vec<Scripted> {
    vec![
        Scripted::Pause(Duration::from_secs(60)),
        delta(json!({"content": "never"})),
        finish(),
    ]
}

async fn open_state(rig: &Rig) -> (i64, i64) {
    (
        rig.stack.in_state("reserved").await,
        rig.stack.in_state("dispatched").await,
    )
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn later_attempt_that_commits_first_wins_and_the_loser_is_dropped_then_settled() {
    bounded(async {
        let mut rig = Rig::open("hedge_wins", Setup::default()).await;
        stub_group(&mut rig, "fast", hedged(2, 50), 2).await;
        rig.stub
            .scripts
            .lock()
            .unwrap()
            .extend([slow_then_cut(), default_script(&rig.stub.usage)]);
        let response = rig.call(streamed("fast"), &[]).await.unwrap();
        assert_eq!(
            basis_of(&written(&rig)[0]),
            SettlementBasis::PartialEvidence,
            "the loser is settled before the call answers"
        );
        assert_eq!(rig.stub.dropped.load(Ordering::SeqCst), 1);
        assert_eq!(
            rig.dropped_at_settle.lock().unwrap().first().copied(),
            Some(1),
            "the loser's upstream was dropped before its settlement began"
        );
        let served = response.headers.deployment.map(|d| d.to_string());
        let frames = all_frames(body_of(response)).await;
        assert!(
            frames.iter().any(|frame| frame.contains("hello")),
            "{frames:?}"
        );
        assert!(
            !frames.iter().any(|frame| frame.contains("never")),
            "{frames:?}"
        );
        assert_eq!(frames.last().map(String::as_str), Some(DONE));
        settled_operations(&rig, 2).await;
        let events = rig.events().await;
        let winner = events
            .iter()
            .find(|event| event.routing_decision.as_ref().unwrap()["attempt"] == 1)
            .expect("the hedge attempt has a usage event");
        assert_eq!(
            served,
            winner.routing_decision.as_ref().unwrap()["deployment"]
                .as_str()
                .map(str::to_owned),
            "the served deployment is the attempt that committed first"
        );
        let items = written(&rig);
        assert_eq!(items.len(), 2);
        assert_eq!(basis_of(&items[0]), SettlementBasis::PartialEvidence);
        assert_eq!(evidence_of(&items[0]).reason, PartialReason::HedgeLost);
        assert_eq!(evidence_of(&items[0]).forwarded_output, 0);
        assert_eq!(basis_of(&items[1]), SettlementBasis::Authoritative);
        assert_eq!(open_state(&rig).await, (0, 0));
        rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn a_loser_that_fails_first_does_not_fail_the_call() {
    bounded(async {
        let mut rig = Rig::open("hedge_loser_fails", Setup::default()).await;
        stub_group(&mut rig, "steady", hedged(3, 50), 2).await;
        rig.stub.scripts.lock().unwrap().extend([
            failing_after(Duration::from_millis(300)),
            silent_for(Duration::from_millis(900)),
        ]);
        let response = rig.call(streamed("steady"), &[]).await.unwrap();
        let frames = all_frames(body_of(response)).await;
        assert!(
            frames.iter().any(|frame| frame.contains("hello")),
            "{frames:?}"
        );
        assert_eq!(frames.last().map(String::as_str), Some(DONE));
        assert_eq!(rig.stub.calls.load(Ordering::SeqCst), 2);
        settled_operations(&rig, 1).await;
        assert_eq!(open_state(&rig).await, (0, 0));
        assert_eq!(
            rig.stack.in_state("uncertain").await,
            1,
            "the failed attempt cannot prove zero"
        );
        rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn all_attempts_failing_end_the_call_with_one_error() {
    bounded(async {
        let mut rig = Rig::open("hedge_all_fail", Setup::default()).await;
        stub_group(&mut rig, "doomed", hedged(2, 50), 2).await;
        rig.stub.scripts.lock().unwrap().extend([
            failing_after(Duration::from_millis(300)),
            failing_after(Duration::ZERO),
        ]);
        let outcome = rig.call(streamed("doomed"), &[]).await;
        assert!(
            matches!(&outcome, Err(AppError::Upstream(e)) if e.class == UpstreamErrorClass::Overloaded),
            "{outcome:?}"
        );
        assert_eq!(rig.stub.calls.load(Ordering::SeqCst), 2, "each deployment once");
        assert_eq!(open_state(&rig).await, (0, 0));
        assert_eq!(rig.stack.in_state("uncertain").await, 2);
        rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn no_second_attempt_starts_when_the_first_commits_within_the_delay() {
    bounded(async {
        let mut rig = Rig::open("hedge_delay", Setup::default()).await;
        stub_group(&mut rig, "prompt", hedged(2, 20_000), 2).await;
        let response = rig.call(streamed("prompt"), &[]).await.unwrap();
        let frames = all_frames(body_of(response)).await;
        assert_eq!(frames.last().map(String::as_str), Some(DONE));
        assert_eq!(rig.stub.calls.load(Ordering::SeqCst), 1);
        assert_eq!(rig.plans.lock().unwrap().len(), 1);
        settled_operations(&rig, 1).await;
        rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn an_attempt_the_admission_refuses_is_not_started() {
    bounded(async {
        let mut rig = Rig::open(
            "hedge_budget",
            Setup {
                team_policy: Some(policy(None, Some(rates(Some(1), None, None)))),
                ..Setup::default()
            },
        )
        .await;
        stub_group(&mut rig, "scarce", hedged(2, 50), 2).await;
        rig.stub
            .scripts
            .lock()
            .unwrap()
            .push_back(silent_for(Duration::from_millis(400)));
        let response = rig.call(streamed("scarce"), &[]).await.unwrap();
        let frames = all_frames(body_of(response)).await;
        assert!(
            frames.iter().any(|frame| frame.contains("hello")),
            "{frames:?}"
        );
        assert_eq!(
            rig.stub.calls.load(Ordering::SeqCst),
            1,
            "only one attempt fits the limit"
        );
        assert_eq!(
            rig.plans.lock().unwrap().len(),
            2,
            "the second admission was asked and refused"
        );
        settled_operations(&rig, 1).await;
        rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn a_request_that_turns_hedging_off_runs_one_attempt() {
    bounded(async {
        let mut rig = Rig::open("hedge_off", Setup::default()).await;
        stub_group(&mut rig, "optout", hedged(2, 50), 2).await;
        let slow_first = || silent_for(Duration::from_millis(600));
        rig.stub.scripts.lock().unwrap().push_back(slow_first());
        let mut off = streamed("optout");
        off["litellm"] = json!({"fastest_response": false});
        all_frames(body_of(rig.call(off, &[]).await.unwrap())).await;
        assert_eq!(rig.stub.calls.load(Ordering::SeqCst), 1);
        assert_eq!(
            rig.plans.lock().unwrap().len(),
            1,
            "no second admission was asked"
        );
        rig.stub.scripts.lock().unwrap().push_back(slow_first());
        all_frames(body_of(rig.call(streamed("optout"), &[]).await.unwrap())).await;
        assert_eq!(
            rig.stub.calls.load(Ordering::SeqCst),
            3,
            "without the control the slow first attempt is hedged"
        );
        assert_eq!(rig.plans.lock().unwrap().len(), 3);
        rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn a_client_that_leaves_cancels_and_settles_every_attempt() {
    bounded(async {
        let mut rig = Rig::open("hedge_client_leaves", Setup::default()).await;
        stub_group(&mut rig, "abandoned", hedged(2, 50), 2).await;
        rig.stub
            .scripts
            .lock()
            .unwrap()
            .extend([slow_then_cut(), slow_then_cut()]);
        let inbound = rig.inbound(streamed("abandoned"), &[]);
        let cancel = inbound.cancel.clone();
        let call = rig.pipe.run(inbound);
        let leave = async {
            for _ in 0..500 {
                if rig.stub.calls.load(Ordering::SeqCst) == 2 {
                    break;
                }
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
            cancel.cancel();
        };
        let (outcome, ()) = tokio::join!(call, leave);
        assert!(matches!(outcome, Err(AppError::Cancelled)), "{outcome:?}");
        assert_eq!(rig.stub.calls.load(Ordering::SeqCst), 2);
        assert_eq!(rig.stub.dropped.load(Ordering::SeqCst), 2);
        assert!(
            written(&rig)
                .iter()
                .all(|item| evidence_of(item).reason == PartialReason::ClientCancelled),
            "the client left, no attempt lost a race"
        );
        assert_eq!(rig.stack.in_state("settled").await, 2);
        assert_eq!(open_state(&rig).await, (0, 0));
        rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn plain_hedged_call_serves_the_first_response_and_abandons_the_other() {
    bounded(async {
        let mut rig = Rig::open("hedge_plain", Setup::default()).await;
        stub_group(&mut rig, "plain", hedged(2, 50), 2).await;
        rig.stub.pause.store(true, Ordering::SeqCst);
        let response = rig.call(super::rig::chat("plain"), &[]).await.unwrap();
        assert_eq!(response.status, 200);
        assert_eq!(rig.stub.calls.load(Ordering::SeqCst), 2);
        assert_eq!(rig.stack.in_state("settled").await, 1);
        assert_eq!(
            rig.stack.in_state("uncertain").await,
            1,
            "the abandoned attempt is settled without evidence"
        );
        assert_eq!(open_state(&rig).await, (0, 0));
        rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn no_attempt_starts_after_the_request_budget_is_spent() {
    bounded(async {
        let mut rig = Rig::open("hedge_deadline", Setup::default()).await;
        stub_group(&mut rig, "late", hedged(2, 1_500), 2).await;
        rig.stub
            .scripts
            .lock()
            .unwrap()
            .push_back(silent_for(Duration::from_millis(2_000)));
        let mut body = streamed("late");
        body["litellm"] = json!({"timeout": 1, "num_retries": 0});
        let response = rig.call(body, &[]).await.unwrap();
        let frames = all_frames(body_of(response)).await;
        assert!(
            frames.iter().any(|frame| frame.contains("hello")),
            "{frames:?}"
        );
        assert_eq!(rig.stub.calls.load(Ordering::SeqCst), 1);
        assert_eq!(rig.plans.lock().unwrap().len(), 1, "no admission was asked");
        settled_operations(&rig, 1).await;
        rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn a_blocking_during_call_rejection_cancels_every_attempt_in_flight() {
    bounded(async {
        let mut rig = Rig::open_full(
            "hedge_during",
            Setup::default(),
            false,
            vec![binding(Edit::RejectDuringLate)],
        )
        .await;
        stub_group(&mut rig, "guarded", hedged(2, 50), 2).await;
        rig.stub
            .scripts
            .lock()
            .unwrap()
            .extend([slow_then_cut(), slow_then_cut()]);
        let outcome = rig.call(streamed("guarded"), &[]).await;
        assert!(matches!(outcome, Err(AppError::Plugin(_))), "{outcome:?}");
        assert_eq!(rig.stub.calls.load(Ordering::SeqCst), 2);
        assert_eq!(rig.stub.dropped.load(Ordering::SeqCst), 2);
        assert_eq!(rig.stack.in_state("settled").await, 2);
        assert_eq!(open_state(&rig).await, (0, 0));
        rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn a_pinned_deployment_is_never_hedged_onto_another() {
    bounded(async {
        let mut rig = Rig::open("hedge_pin", Setup::default()).await;
        rig.caps
            .0
            .lock()
            .unwrap()
            .insert(litellm_domain::controls::rules::Capability::DeploymentPin);
        let group = rig
            .group("pinned", ModelGroupKind::Exact, hedged(2, 50))
            .await;
        let pinned = rig
            .deployment(group, STUB, closed_base(), PRICED_MODEL)
            .await;
        rig.deployment(group, STUB, closed_base(), PRICED_MODEL)
            .await;
        rig.publish().await;
        rig.stub
            .scripts
            .lock()
            .unwrap()
            .push_back(silent_for(Duration::from_millis(400)));
        let mut body = streamed("pinned");
        body["litellm"] = json!({"deployment_id": pinned.to_string()});
        let response = rig.call(body, &[]).await.unwrap();
        assert_eq!(response.headers.deployment, Some(pinned));
        all_frames(body_of(response)).await;
        assert_eq!(rig.stub.calls.load(Ordering::SeqCst), 1);
        assert_eq!(
            rig.plans.lock().unwrap().len(),
            1,
            "no second attempt was admitted"
        );
        rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn a_group_the_key_may_not_use_is_not_hedged() {
    bounded(async {
        let mut rig = Rig::open(
            "hedge_allowed",
            Setup {
                key_models: vec!["allowed".to_owned()],
                ..Setup::default()
            },
        )
        .await;
        stub_group(&mut rig, "allowed", hedged(2, 50), 2).await;
        stub_group(&mut rig, "forbidden", hedged(2, 50), 2).await;
        let refused = rig.call(streamed("forbidden"), &[]).await;
        assert!(refused.is_err(), "{refused:?}");
        assert_eq!(rig.stub.calls.load(Ordering::SeqCst), 0);
        assert!(rig.plans.lock().unwrap().is_empty(), "nothing was admitted");
        rig.stub
            .scripts
            .lock()
            .unwrap()
            .push_back(silent_for(Duration::from_millis(400)));
        all_frames(body_of(rig.call(streamed("allowed"), &[]).await.unwrap())).await;
        assert_eq!(
            rig.plans.lock().unwrap().len(),
            2,
            "the allowed group is hedged"
        );
        rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn a_slow_admission_of_the_next_attempt_does_not_hold_up_the_running_ones() {
    bounded(async {
        let mut rig = Rig::open("hedge_slow_admit", Setup::default()).await;
        stub_group(&mut rig, "crowded", hedged(2, 100), 2).await;
        rig.stub.scripts.lock().unwrap().push_back(slow_then_cut());
        let inbound = rig.inbound(streamed("crowded"), &[]);
        let cancel = inbound.cancel.clone();
        let call = rig.pipe.run(inbound);
        let leave = async {
            while rig.stub.calls.load(Ordering::SeqCst) < 1 {
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
            rig.admit_delay.store(2_000, Ordering::SeqCst);
            tokio::time::sleep(Duration::from_millis(300)).await;
            cancel.cancel();
            let left = std::time::Instant::now();
            while rig.stack.in_state("settled").await < 1 {
                assert!(
                    left.elapsed() < Duration::from_millis(1_000),
                    "the running attempt waited for the admission"
                );
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
        };
        let (outcome, ()) = tokio::join!(call, leave);
        assert!(matches!(outcome, Err(AppError::Cancelled)), "{outcome:?}");
        assert_eq!(rig.plans.lock().unwrap().len(), 2);
        assert_eq!(rig.stub.calls.load(Ordering::SeqCst), 1);
        assert_eq!(
            rig.stack.in_state("cancelled").await,
            1,
            "the late admission is given up"
        );
        assert_eq!(open_state(&rig).await, (0, 0));
        rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn a_streamed_hedge_loser_is_neither_a_request_nor_a_failure() {
    bounded(async {
        let mut rig = Rig::open("hedge_metrics_stream", Setup::default()).await;
        stub_group(&mut rig, "fast", hedged(2, 50), 2).await;
        rig.stub
            .scripts
            .lock()
            .unwrap()
            .extend([slow_then_cut(), default_script(&rig.stub.usage)]);
        let response = rig.call(streamed("fast"), &[]).await.unwrap();
        all_frames(body_of(response)).await;
        settled_operations(&rig, 2).await;
        let usage = rig.stub.usage.clone();
        let text = rig.metrics.render();
        let group = group_labels("fast");
        assert_eq!(
            value_of(
                &text,
                &format!("litellm_requests_total{{{group},status_class=\"2xx\"}}")
            ),
            1.0,
            "{text}"
        );
        assert!(
            !has_series(&text, "litellm_request_failures_total{"),
            "{text}"
        );
        assert_eq!(
            value_of(&text, &tokens_series("input", "fast", "chat", "stubchat")),
            input_of(&usage),
            "only the served attempt's tokens: {text}"
        );
        assert!(!has_series(&text, "litellm_fallbacks_total{"), "{text}");
        rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn a_plain_hedge_loser_is_neither_a_request_nor_a_failure() {
    bounded(async {
        let mut rig = Rig::open("hedge_metrics_plain", Setup::default()).await;
        stub_group(&mut rig, "plain", hedged(2, 50), 2).await;
        rig.stub.pause.store(true, Ordering::SeqCst);
        rig.call(super::rig::chat("plain"), &[]).await.unwrap();
        assert_eq!(rig.stack.in_state("uncertain").await, 1);
        let text = rig.metrics.render();
        let group = group_labels("plain");
        assert_eq!(
            value_of(
                &text,
                &format!("litellm_requests_total{{{group},status_class=\"2xx\"}}")
            ),
            1.0,
            "{text}"
        );
        assert!(
            !has_series(&text, "litellm_request_failures_total{"),
            "{text}"
        );
        rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn every_hedged_attempt_has_its_own_span_under_the_request() {
    bounded(async {
        let mut rig = Rig::open("hedge_spans", Setup::default()).await;
        stub_group(&mut rig, "fast", hedged(2, 50), 2).await;
        rig.stub
            .scripts
            .lock()
            .unwrap()
            .extend([slow_then_cut(), default_script(&rig.stub.usage)]);
        let cap = SpanCapture::install();
        let response = rig.call(streamed("fast"), &[]).await.unwrap();
        all_frames(body_of(response)).await;
        let mut attempts: Vec<String> = cap
            .closed("router.attempt")
            .iter()
            .map(|fields| fields["attempt_index"].clone())
            .collect();
        attempts.sort();
        assert_eq!(attempts, vec!["0", "1"]);
        assert!(
            cap.parents_of("router.attempt")
                .iter()
                .all(|parent| parent.as_deref() == Some("request"))
        );
        rig.close().await;
    })
    .await;
}
