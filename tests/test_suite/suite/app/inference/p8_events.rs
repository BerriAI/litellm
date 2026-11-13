//! What the pipeline hands the ledger for the usage event of an attempt (plan P8 Task 17,
//! OD-9; design §8.19.4): the client's trace context, the instants of the attempt (the first
//! token only for a stream) and the error class of a failed attempt.
//!
//! D2 exception as in `success` and `stream`: the upstream is the typed `ChatProvider` stub of
//! `rig`. The W3C trace ids are the examples of the Trace Context specification
//! (https://www.w3.org/TR/trace-context/, checked 2026-11-07), "doc example, not recorded".

use litellm_domain::router::UpstreamErrorClass;
use litellm_domain::usage::event::{ErrorClass, TraceRef};
use litellm_ports::provider::UpstreamError;

use super::rig::{Rig, chat};
use super::stream::{all_frames, body_of, settled_operations, streamed, stubbed, written};
use crate::app::admission::e2e::Setup;
use crate::support::bounded;

const TRACEPARENT: &str = "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01";

/// An attempt that never left the gateway: settled at zero, so its event is exported at once (an
/// error after the send leaves the operation uncertain, with no event until it is resolved).
fn unsent() -> UpstreamError {
    UpstreamError {
        class: UpstreamErrorClass::Overloaded,
        status: None,
        provider_code: None,
        retry_after: None,
        sent: false,
    }
}

fn client_trace() -> TraceRef {
    TraceRef::from_traceparent(TRACEPARENT).unwrap()
}

fn traced(rig: &Rig, body: serde_json::Value) -> litellm_app::inference::Inbound {
    let mut inbound = rig.inbound(body, &[]);
    inbound.trace = Some(client_trace());
    inbound
}

async fn kinds(rig: &Rig) -> Vec<String> {
    sqlx::query_scalar!(
        r#"SELECT kind AS "kind!" FROM event_outbox
            WHERE kind IN ('usage', 'usage_failed') ORDER BY created_seq"#
    )
    .fetch_all(&rig.stack.fx.h.pool)
    .await
    .unwrap()
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn timeline_and_trace_are_recorded_for_a_served_request() {
    bounded(async {
        let mut rig = Rig::open("p8_events_served", Setup::default()).await;
        stubbed(&mut rig, "served").await;

        rig.pipe.run(traced(&rig, chat("served"))).await.unwrap();
        let items = written(&rig);
        assert_eq!(items.len(), 1);
        let meta = &items[0].meta;
        assert_eq!(meta.trace, Some(client_trace()));
        assert_eq!(meta.error, None);
        let timeline = meta.timeline.expect("a dispatched attempt has a timeline");
        assert_eq!(
            timeline.first_token, None,
            "only a stream has a first token"
        );
        assert!(timeline.received <= timeline.dispatched);
        assert!(timeline.dispatched <= timeline.completed);

        let response = rig
            .pipe
            .run(traced(&rig, streamed("served")))
            .await
            .unwrap();
        all_frames(body_of(response)).await;
        settled_operations(&rig, 2).await;
        let items = written(&rig);
        assert_eq!(items.len(), 2);
        let meta = &items[1].meta;
        assert_eq!(meta.trace, Some(client_trace()));
        let timeline = meta.timeline.expect("a dispatched attempt has a timeline");
        let first_token = timeline.first_token.expect("a stream has a first token");
        assert!(timeline.dispatched <= first_token);
        assert!(first_token <= timeline.completed);
        assert_eq!(kinds(&rig).await, ["usage", "usage"]);

        rig.call(chat("served"), &[]).await.unwrap();
        assert_eq!(
            written(&rig)[2].meta.trace,
            None,
            "no trace context, none invented"
        );
        rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn a_failed_attempt_carries_its_error_class_and_exports_usage_failed() {
    bounded(async {
        let mut rig = Rig::open("p8_events_failed", Setup::default()).await;
        stubbed(&mut rig, "failing").await;
        *rig.stub.fail.lock().unwrap() = Some(unsent());
        rig.pipe
            .run(traced(&rig, chat("failing")))
            .await
            .unwrap_err();
        settled_operations(&rig, 1).await;

        let items = written(&rig);
        assert_eq!(items.len(), 1);
        assert_eq!(
            items[0].meta.error,
            Some(ErrorClass::Upstream(UpstreamErrorClass::Overloaded))
        );
        assert_eq!(items[0].meta.trace, Some(client_trace()));
        assert_eq!(kinds(&rig).await, ["usage_failed"]);

        *rig.stub.fail.lock().unwrap() = None;
        rig.call(chat("failing"), &[]).await.unwrap();
        settled_operations(&rig, 2).await;
        assert_eq!(written(&rig)[1].meta.error, None);
        assert_eq!(kinds(&rig).await, ["usage_failed", "usage"]);
        rig.close().await;
    })
    .await;
}
