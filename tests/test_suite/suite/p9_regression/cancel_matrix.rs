//! Cancellation and disconnect across the long operations of the platform features (design §8.23
//! common conventions, plan Task 54 shutdown list): when the parent request, the client, the
//! runner or the process goes away, the long operation is cancelled and settled on the evidence it
//! has, and no reservation is left behind.
//!
//! The sub-call kinds are driven here over the real ledger of the pipeline rig: a parent cancel
//! while the upstream call is in flight, for every kind of sub-call. The operations owned by one
//! feature service (harness turn, A2A stream, priority queue wait, RAG query permit, lost runner,
//! SIGTERM of a call and of a background response) are cited with the test that drives them.
//!
//! SIGTERM during a harness turn, an A2A stream and a RAG ingest whose client has left run on the
//! process rig of `e2e/drills/shutdown_platform.rs` (the sandbox runner behind the server
//! process).

use std::time::Duration;

use litellm_app::subcall::{SubCallError, SubCallOpts, SubCallShape};
use litellm_domain::billing::UsageOrigin;
use litellm_infra_postgres::ids::to_uuid;

use super::{Cited, assert_cited};
use crate::app::admission::e2e::Setup;
use crate::app::subcall::{drained, parent_of, request, runner, stocked};
use crate::support::bounded;

const KINDS: [UsageOrigin; 6] = [
    UsageOrigin::RouterClassifier,
    UsageOrigin::Compaction,
    UsageOrigin::ShadowEval,
    UsageOrigin::Judge,
    UsageOrigin::Harness,
    UsageOrigin::RagSubcall,
];

fn opts() -> SubCallOpts {
    SubCallOpts {
        timeout: Duration::from_secs(30),
        shape: SubCallShape::Independent,
    }
}

#[tokio::test]
async fn every_subcall_kind_settles_partial_evidence_when_its_parent_is_cancelled() {
    bounded(async {
        let rig = stocked("p9_cancel_kinds", Setup::default()).await;
        for origin in KINDS {
            let parent = parent_of(&rig, origin).await;
            rig.pause_next_call();
            let subcalls = runner(&rig);
            let call = subcalls.chat(&parent, request("chat"), opts());
            tokio::pin!(call);
            tokio::select! {
                _ = &mut call => panic!("{origin:?}: the paused call cannot finish"),
                () = rig.call_entered() => {}
            }
            parent.cancel.cancel();
            let outcome = call.await;
            assert!(
                matches!(outcome, Err(SubCallError::Cancelled)),
                "{origin:?}: {outcome:?}"
            );
            rig.release_call();
            // nothing stays reserved or dispatched once the cancelled call has settled
            drained(&rig).await;
            let rows = sqlx::query!(
                "SELECT role, attached_role, origin, request_id, operation_id FROM spend_events WHERE parent_request_id = $1",
                to_uuid(parent.request_id.unwrap().ulid())
            )
            .fetch_all(rig.pg())
            .await
            .unwrap();
            assert!(rows.len() <= 1, "{origin:?}: at most one event");
            assert!(
                rows.iter().all(|row| row.origin == origin.name()),
                "{origin:?}: a settled partial is booked to the kind that asked"
            );
        }
        rig.close().await;
    })
    .await;
}

#[test]
fn the_operations_a_feature_service_owns_are_pinned_by_that_features_test() {
    assert_cited(&[
        Cited {
            family: "harness turn: client disconnect",
            file: "app/sandbox/turns.rs",
            test: "a_client_that_disconnects_mid_turn_interrupts_it_and_settles_partial_evidence",
        },
        Cited {
            family: "harness turn: runner lost",
            file: "app/sandbox/billing.rs",
            test: "lost_runner_settles_partial_evidence_up_to_the_last_heartbeat",
        },
        Cited {
            family: "A2A stream: client leaves",
            file: "app/agents/call.rs",
            test: "a_client_that_leaves_mid_stream_settles_partial_evidence",
        },
        Cited {
            family: "A2A stream: client leaves while it opens",
            file: "app/agents/call.rs",
            test: "a_client_that_leaves_while_the_stream_opens_settles_partial_evidence_not_unsent",
        },
        Cited {
            family: "priority queue wait: client cancel",
            file: "app/router/priority_queue.rs",
            test: "client_cancel_removes_the_member_from_the_queue",
        },
        Cited {
            family: "RAG query: cancel and drop release the permit",
            file: "app/resources/vector_stores/rag_retrieval.rs",
            test: "the_concurrency_permit_of_a_rag_query_is_released_on_success_cancel_and_drop",
        },
        Cited {
            family: "sub-call: parent cancel",
            file: "app/subcall.rs",
            test: "parent_cancel_cancels_the_in_flight_subcall_and_settles_partial_evidence",
        },
        Cited {
            family: "sub-call: parent deadline",
            file: "app/subcall.rs",
            test: "a_parent_deadline_shorter_than_the_timeout_bounds_the_call",
        },
        Cited {
            family: "SIGTERM: a call in flight is drained and settled",
            file: "server/p3_wiring.rs",
            test: "sigterm_drains_a_call_in_flight_and_settles_it",
        },
        Cited {
            family: "SIGTERM: a call past the grace is left to recovery",
            file: "server/p3_wiring.rs",
            test: "sigterm_past_the_grace_period_leaves_unfinished_calls_to_recovery",
        },
        Cited {
            family: "SIGTERM: a background response is cancelled and settled partial",
            file: "server/p4_wiring.rs",
            test: "sigterm_cancels_background_after_grace_and_settles_partial",
        },
        Cited {
            family: "SIGTERM: a harness turn is interrupted and settled partial",
            file: "e2e/drills/shutdown_platform.rs",
            test: "sigterm_interrupts_a_harness_turn_and_settles_partial_evidence",
        },
        Cited {
            family: "SIGTERM: an A2A stream is cancelled and settled partial",
            file: "e2e/drills/shutdown_platform.rs",
            test: "sigterm_cancels_an_a2a_stream_and_settles_partial_evidence",
        },
        Cited {
            family: "SIGTERM: a RAG ingest whose client left leaves no worker and no file",
            file: "e2e/drills/shutdown_platform.rs",
            test: "sigterm_during_a_rag_pdf_ingest_with_the_client_gone_leaves_no_worker_and_nothing_stored",
        },
    ]);
}
