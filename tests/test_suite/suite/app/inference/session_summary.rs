//! The session summary written after a served call (plan P8 Task 17b, design §8.26.3): one
//! request, its cost and the served model group per call with a session id, off the request's
//! path, and never a reason to fail a call or its settlement.
//!
//! D2 exception as in `success`: the upstream is the typed `ChatProvider` stub of `rig`.

use std::sync::atomic::Ordering;
use std::time::Duration;

use litellm_domain::admission::models::ModelGroupKind;
use litellm_domain::controls::rules::Capability;
use litellm_domain::router::UpstreamErrorClass;
use litellm_ports::provider::UpstreamError;
use litellm_ports::session_summary::{
    SessionKey, SessionOwner, SessionSummary, SessionSummaryStore,
};
use rust_decimal::Decimal;
use serde_json::json;
use tracing_subscriber::fmt::format::FmtSpan;

use super::rig::{Rig, Scripted, chat, closed_base, delta};
use super::stream::{
    all_frames, body_of, frame, quick, settled_operations, streamed, stubbed, written,
};
use super::success::expected_cost;
use crate::app::admission::e2e::Setup;
use crate::support::{LogBuf, bounded};

const SESSION_HEADER: &str = "x-litellm-session-id";

fn unsent() -> UpstreamError {
    UpstreamError {
        class: UpstreamErrorClass::Overloaded,
        status: None,
        provider_code: None,
        retry_after: None,
        sent: false,
    }
}

fn key_of(rig: &Rig, session: &str) -> SessionKey {
    let fx = &rig.stack.fx;
    SessionKey::new(fx.team, SessionOwner::User(fx.owner), session).unwrap()
}

async fn summary(rig: &Rig, session: &str, requests: u64) -> SessionSummary {
    let key = key_of(rig, session);
    for _ in 0..200 {
        if let Some(found) = rig.sessions_store.get(&key).await.unwrap()
            && found.requests >= requests
        {
            return found;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    panic!("session {session} never reached {requests} requests");
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn every_served_call_adds_one_request_and_its_cost_under_the_group_name() {
    bounded(async {
        let mut rig = Rig::open("sess_sum_served", Setup::default()).await;
        stubbed(&mut rig, "alpha").await;
        for _ in 0..3 {
            rig.call(chat("alpha"), &[(SESSION_HEADER, "sess-a")])
                .await
                .unwrap();
        }
        let found = summary(&rig, "sess-a", 3).await;
        assert_eq!(found.requests, 3);
        assert_eq!(
            found.last_served_model, "alpha",
            "the group name, not the captured upstream model"
        );
        let per_call = expected_cost(&rig).amount();
        assert!(per_call > Decimal::ZERO);
        assert_eq!(
            found.cost_display.parse::<Decimal>().unwrap(),
            (per_call * Decimal::from(3)).round_dp(12)
        );
        rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn a_completed_stream_is_counted_once_and_a_failed_call_not_at_all() {
    bounded(async {
        let mut rig = Rig::open("sess_sum_stream", Setup::default()).await;
        stubbed(&mut rig, "alpha").await;
        let streaming = rig.inbound(streamed("alpha"), &[(SESSION_HEADER, "sess-s")]);
        let response = rig.pipe.run(streaming).await.unwrap();
        all_frames(body_of(response)).await;
        settled_operations(&rig, 1).await;
        let found = summary(&rig, "sess-s", 1).await;
        assert_eq!(found.requests, 1);
        assert_eq!(found.last_served_model, "alpha");
        assert!(found.cost_display.parse::<Decimal>().unwrap() > Decimal::ZERO);

        *rig.stub.fail.lock().unwrap() = Some(unsent());
        rig.call(chat("alpha"), &[(SESSION_HEADER, "sess-f")])
            .await
            .unwrap_err();
        settled_operations(&rig, 2).await;
        tokio::time::sleep(Duration::from_millis(200)).await;
        let missed = rig
            .sessions_store
            .get(&key_of(&rig, "sess-f"))
            .await
            .unwrap();
        assert_eq!(missed, None);
        assert_eq!(
            rig.sessions_store.writes.load(Ordering::SeqCst),
            1,
            "only the completed stream wrote"
        );
        rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn a_mock_response_counts_at_zero_cost() {
    bounded(async {
        let mut rig = Rig::open("sess_sum_mock", Setup::default()).await;
        rig.caps.0.lock().unwrap().insert(Capability::Mock);
        let group = rig
            .group("mocked", ModelGroupKind::Exact, quick(|_| {}))
            .await;
        rig.deployment(group, "mistral", closed_base(), "mistral-small-latest")
            .await;
        rig.publish().await;
        let body = json!({"model": "mocked", "max_tokens": 5,
            "messages": [{"role": "user", "content": "hi"}],
            "litellm": {"mock": {"response": "canned"}}});
        rig.call(body, &[(SESSION_HEADER, "sess-m")]).await.unwrap();
        let found = summary(&rig, "sess-m", 1).await;
        assert_eq!(found.cost_display, "0");
        assert_eq!(found.last_served_model, "mocked");
        rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn calls_without_a_usable_session_id_write_nothing() {
    bounded(async {
        let mut rig = Rig::open("sess_sum_none", Setup::default()).await;
        stubbed(&mut rig, "alpha").await;
        rig.call(chat("alpha"), &[]).await.unwrap();
        let too_long = "a".repeat(300);
        assert!(
            rig.call(chat("alpha"), &[(SESSION_HEADER, &too_long)])
                .await
                .is_err()
        );
        settled_operations(&rig, 1).await;
        tokio::time::sleep(Duration::from_millis(200)).await;
        assert_eq!(rig.sessions_store.writes.load(Ordering::SeqCst), 0);
        rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn write_failure_never_fails_the_request_or_settlement() {
    bounded(async {
        let logs = LogBuf::default();
        let subscriber = tracing_subscriber::fmt()
            .with_writer(logs.clone())
            .with_ansi(false)
            .with_max_level(tracing::Level::WARN)
            .with_span_events(FmtSpan::NONE)
            .finish();
        let _guard = litellm_test_suite::spans::set_thread_default(subscriber);

        let mut rig = Rig::open("sess_sum_down", Setup::default()).await;
        stubbed(&mut rig, "alpha").await;
        rig.sessions_store.down.store(true, Ordering::SeqCst);
        rig.call(chat("alpha"), &[(SESSION_HEADER, "sess-d")])
            .await
            .unwrap();
        settled_operations(&rig, 1).await;
        assert_eq!(written(&rig).len(), 1, "the settlement went through");

        let mut failures = 0.0;
        for _ in 0..100 {
            let text = rig.metrics.render();
            failures =
                super::metrics::value_of(&text, "litellm_session_summary_write_failures_total ");
            if failures >= 1.0 {
                break;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        assert_eq!(failures, 1.0);
        let logged = logs.text();
        assert_eq!(logged.matches("session_summary_write_failed").count(), 1);
        assert!(!logged.contains("sess-d"), "the session id is not logged");
        rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn a_stream_the_client_left_writes_no_summary() {
    bounded(async {
        let mut rig = Rig::open("sess_sum_left", Setup::default()).await;
        stubbed(&mut rig, "gone").await;
        rig.stub.scripts.lock().unwrap().push_back(vec![
            delta(json!({"role": "assistant", "content": ""})),
            delta(json!({"content": "Hello world"})),
            Scripted::Stall,
        ]);
        let inbound = rig.inbound(streamed("gone"), &[(SESSION_HEADER, "sess-left")]);
        let cancel = inbound.cancel.clone();
        let response = rig.pipe.run(inbound).await.unwrap();
        let mut body = body_of(response);
        frame(&mut body).await.unwrap();
        assert!(frame(&mut body).await.unwrap().contains("Hello world"));
        cancel.cancel();
        assert_eq!(frame(&mut body).await, None);
        settled_operations(&rig, 1).await;
        tokio::time::sleep(Duration::from_millis(200)).await;
        let missed = rig
            .sessions_store
            .get(&key_of(&rig, "sess-left"))
            .await
            .unwrap();
        assert_eq!(
            missed, None,
            "a stream the client left is not a served call"
        );
        assert_eq!(rig.sessions_store.writes.load(Ordering::SeqCst), 0);
        rig.close().await;
    })
    .await;
}
