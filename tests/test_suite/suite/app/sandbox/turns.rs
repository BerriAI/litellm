//! The turns of a harness session (plan P9 Task 25, design §8.23.6, OD-13) on real PostgreSQL: the
//! events of a turn, what a client that leaves leaves behind, and who may drive or read a session.
//! The runner and the ledger are the typed stand-ins of the session cases (D2 exception).

use std::sync::PoisonError;
use std::sync::atomic::Ordering;
use std::time::Duration;

use futures_util::StreamExt;
use litellm_app::sandbox::{HarnessFlows, HarnessTurns, SessionCaller, SessionError, TurnInput};
use litellm_domain::ids::HarnessSessionId;
use litellm_domain::sandbox::harness::Harness;
use litellm_domain::sandbox::harness_wire::{HarnessEventWire, StopReason, TURN_LIMITS_REFUSED};
use litellm_domain::sandbox::session::HarnessSessionState;
use litellm_test_suite::tenant::TenantFixture;
use std::sync::Arc;
use tokio_util::task::TaskTracker;

use super::session::{Env, Script, caller_of, env, session_config, session_service};
use crate::support::bounded;

fn turns(env: &Env) -> impl HarnessFlows + use<> {
    HarnessTurns::new(
        Arc::new(session_service(
            &env.pools,
            &env.runner,
            &env.billing,
            session_config(),
        )),
        TaskTracker::new(),
    )
}

fn text(delta: &str) -> HarnessEventWire {
    HarnessEventWire::Text {
        delta: delta.to_owned(),
    }
}

fn done(elapsed_ms: u64) -> HarnessEventWire {
    HarnessEventWire::Done {
        stop_reason: StopReason::Done,
        text: "ok".to_owned(),
        native_session_id: None,
        elapsed_ms,
    }
}

fn input() -> TurnInput {
    TurnInput {
        prompt: "hello".to_owned(),
        max_turns: None,
        timeout_secs: None,
    }
}

fn script(env: &Env, events: Vec<HarnessEventWire>, hang: bool) {
    *env.runner
        .script
        .lock()
        .unwrap_or_else(PoisonError::into_inner) = Some(Script { events, hang });
}

fn reports(env: &Env) -> Vec<litellm_app::sandbox::TurnReport> {
    env.billing
        .reports
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .clone()
}

async fn status(env: &Env, id: HarnessSessionId) -> HarnessSessionState {
    env.svc.get(&env.caller, id).await.unwrap().status
}

async fn settled(env: &Env, id: HarnessSessionId) {
    for _ in 0..200 {
        if status(env, id).await == HarnessSessionState::Idle {
            return;
        }
        tokio::time::sleep(Duration::from_millis(25)).await;
    }
    panic!("the turn was not settled within 5 seconds");
}

#[tokio::test]
async fn a_turn_streams_the_runner_events_in_order_and_is_settled_within_the_time_the_session_saw()
{
    bounded(async {
        let env = env("harness_turn_events", session_config()).await;
        let flows = turns(&env);
        let session = flows
            .create(&env.caller, env.request(Harness::ClaudeCode, &[]))
            .await
            .unwrap();
        let events = vec![text("a"), text("b"), done(3_600_000)];
        script(&env, events.clone(), false);

        let seen: Vec<_> = flows
            .turn(&env.caller, session.id, input())
            .await
            .unwrap()
            .collect()
            .await;

        assert_eq!(seen, events);
        settled(&env, session.id).await;
        let reported = reports(&env);
        assert_eq!(reported.len(), 1);
        assert_eq!(reported[0].turn, 0);
        assert!(
            reported[0].seconds <= 1,
            "the runner claimed an hour of a turn the gateway saw run for moments: {}",
            reported[0].seconds
        );
        assert!(!reported[0].interrupted);
        env.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_client_that_disconnects_mid_turn_interrupts_it_and_settles_partial_evidence() {
    bounded(async {
        let env = env("harness_turn_disconnect", session_config()).await;
        let flows = turns(&env);
        let session = flows
            .create(&env.caller, env.request(Harness::ClaudeCode, &[]))
            .await
            .unwrap();
        script(&env, vec![text("a")], true);
        let mut events = flows.turn(&env.caller, session.id, input()).await.unwrap();
        assert_eq!(events.next().await, Some(text("a")));
        assert_eq!(status(&env, session.id).await, HarnessSessionState::Running);

        drop(events);

        settled(&env, session.id).await;
        assert_eq!(
            *env.runner
                .interrupts
                .lock()
                .unwrap_or_else(PoisonError::into_inner),
            vec![session.id.ulid()]
        );
        assert!(env.runner.stream_dropped.load(Ordering::SeqCst));
        let reported = reports(&env);
        assert_eq!(reported.len(), 1);
        assert!(reported[0].interrupted);
        env.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_runner_that_cannot_start_the_turn_fails_it_unbilled_and_leaves_the_session_usable() {
    bounded(async {
        let env = env("harness_turn_runner_down", session_config()).await;
        let flows = turns(&env);
        let session = flows
            .create(&env.caller, env.request(Harness::ClaudeCode, &[]))
            .await
            .unwrap();

        let refused = flows
            .turn(&env.caller, session.id, input())
            .await
            .err()
            .unwrap();

        assert_eq!(refused, SessionError::SandboxUnavailable);
        assert_eq!(status(&env, session.id).await, HarnessSessionState::Idle);
        let reported = reports(&env);
        assert_eq!(reported.len(), 1);
        assert_eq!(reported[0].seconds, 0);
        script(&env, vec![done(10)], false);
        let again: Vec<_> = flows
            .turn(&env.caller, session.id, input())
            .await
            .unwrap()
            .collect()
            .await;
        assert_eq!(again, vec![done(10)]);
        env.close().await;
    })
    .await;
}

#[tokio::test]
async fn harness_turn_timeout_above_max_turn_seconds_is_refused_before_the_runner_is_called() {
    bounded(async {
        let env = env("harness_turn_timeout_cap", session_config()).await;
        let flows = turns(&env);
        let session = flows
            .create(&env.caller, env.request(Harness::ClaudeCode, &[]))
            .await
            .unwrap();
        script(&env, vec![done(10)], false);

        let refused = flows
            .turn(
                &env.caller,
                session.id,
                TurnInput {
                    timeout_secs: Some(601),
                    ..input()
                },
            )
            .await
            .err()
            .unwrap();

        assert_eq!(
            refused,
            SessionError::Invalid(
                "timeout_s 601 is above the session's max turn seconds 600".to_owned()
            )
        );
        assert!(
            env.runner.script.lock().unwrap().is_some(),
            "the runner was asked to run a turn the gateway refuses"
        );
        assert_eq!(status(&env, session.id).await, HarnessSessionState::Ready);
        assert!(reports(&env).is_empty());
        let at_cap: Vec<_> = flows
            .turn(
                &env.caller,
                session.id,
                TurnInput {
                    timeout_secs: Some(600),
                    ..input()
                },
            )
            .await
            .unwrap()
            .collect()
            .await;
        assert_eq!(at_cap, vec![done(10)]);
        settled(&env, session.id).await;
        env.close().await;
    })
    .await;
}

#[tokio::test]
async fn harness_turn_max_turns_above_the_session_cap_refused_by_the_runner_is_invalid_and_unbilled()
{
    bounded(async {
        let env = env("harness_turn_max_turns_cap", session_config()).await;
        let flows = turns(&env);
        let session = flows
            .create(&env.caller, env.request(Harness::ClaudeCode, &[]))
            .await
            .unwrap();
        *env.runner.turn_refusal.lock().unwrap() = Some(TURN_LIMITS_REFUSED.to_owned());

        let refused = flows
            .turn(
                &env.caller,
                session.id,
                TurnInput {
                    max_turns: Some(50),
                    ..input()
                },
            )
            .await
            .err()
            .unwrap();

        assert!(
            matches!(refused, SessionError::Invalid(_)),
            "a turn the runner refuses for its limits is the client's error, not an outage: {refused:?}"
        );
        assert_eq!(status(&env, session.id).await, HarnessSessionState::Idle);
        let reported = reports(&env);
        assert_eq!(reported.len(), 1);
        assert_eq!(reported[0].seconds, 0);
        *env.runner.turn_refusal.lock().unwrap() = Some("body_invalid".to_owned());
        assert_eq!(
            flows.turn(&env.caller, session.id, input()).await.err(),
            Some(SessionError::SandboxUnavailable),
            "any other runner refusal stays an unavailable sandbox"
        );
        env.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_stream_that_ends_without_done_ends_the_turn_with_a_runtime_error() {
    bounded(async {
        let env = env("harness_turn_no_done", session_config()).await;
        let flows = turns(&env);
        let session = flows
            .create(&env.caller, env.request(Harness::ClaudeCode, &[]))
            .await
            .unwrap();
        script(&env, vec![text("a")], false);

        let seen: Vec<_> = flows
            .turn(&env.caller, session.id, input())
            .await
            .unwrap()
            .collect()
            .await;

        assert_eq!(seen.len(), 2);
        assert!(matches!(
            seen[1],
            HarnessEventWire::Done {
                stop_reason: StopReason::RuntimeError,
                ..
            }
        ));
        settled(&env, session.id).await;
        assert_eq!(reports(&env).len(), 1);
        env.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_second_turn_while_one_runs_is_refused() {
    bounded(async {
        let env = env("harness_turn_overlap", session_config()).await;
        let flows = turns(&env);
        let session = flows
            .create(&env.caller, env.request(Harness::ClaudeCode, &[]))
            .await
            .unwrap();
        script(&env, vec![text("a")], true);
        let running = flows.turn(&env.caller, session.id, input()).await.unwrap();

        let second = flows
            .turn(&env.caller, session.id, input())
            .await
            .err()
            .unwrap();

        assert_eq!(second, SessionError::TurnInProgress);
        drop(running);
        settled(&env, session.id).await;
        env.close().await;
    })
    .await;
}

#[tokio::test]
async fn interrupt_reaches_the_runner_only_while_a_turn_runs() {
    bounded(async {
        let env = env("harness_turn_interrupt", session_config()).await;
        let flows = turns(&env);
        let session = flows
            .create(&env.caller, env.request(Harness::ClaudeCode, &[]))
            .await
            .unwrap();

        let idle = flows.interrupt(&env.caller, session.id).await.unwrap();
        assert_eq!(idle.status, HarnessSessionState::Ready);
        assert!(env.runner.interrupts.lock().unwrap().is_empty());

        script(&env, vec![text("a")], true);
        let running = flows.turn(&env.caller, session.id, input()).await.unwrap();
        flows.interrupt(&env.caller, session.id).await.unwrap();
        assert_eq!(env.runner.interrupts.lock().unwrap().len(), 1);
        drop(running);
        settled(&env, session.id).await;
        env.close().await;
    })
    .await;
}

#[tokio::test]
async fn workspace_files_are_read_only_by_a_plain_relative_path() {
    bounded(async {
        let env = env("harness_turn_files", session_config()).await;
        let flows = turns(&env);
        let session = flows
            .create(&env.caller, env.request(Harness::ClaudeCode, &[]))
            .await
            .unwrap();

        for path in [
            "",
            "/etc/passwd",
            "../secret",
            "a/../../secret",
            "a/./b",
            "a//b",
            "a\\b",
            "a/b/",
            "a?x=1",
            "a\0b",
        ] {
            assert_eq!(
                flows.read_file(&env.caller, session.id, path).await,
                Err(SessionError::NotFound),
                "{path:?}"
            );
        }
        assert!(env.runner.files.lock().unwrap().is_empty());
        let bytes = flows
            .read_file(&env.caller, session.id, "src/main.rs")
            .await
            .unwrap();
        assert_eq!(bytes, b"src/main.rs");
        assert_eq!(*env.runner.files.lock().unwrap(), ["src/main.rs"]);
        env.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_session_of_another_team_answers_not_found_on_every_endpoint_and_reaches_no_runner() {
    bounded(async {
        let env = env("harness_turn_foreign", session_config()).await;
        let flows = turns(&env);
        let session = flows
            .create(&env.caller, env.request(Harness::ClaudeCode, &[]))
            .await
            .unwrap();
        let other = TenantFixture::insert_org_team_key(&env.pool).await.unwrap();
        let stranger = caller_of(&other, other.key, false);
        script(&env, vec![done(1)], false);

        assert_eq!(
            flows.get(&stranger, session.id).await.err(),
            Some(SessionError::NotFound)
        );
        assert_eq!(
            flows.turn(&stranger, session.id, input()).await.err(),
            Some(SessionError::NotFound)
        );
        assert_eq!(
            flows.interrupt(&stranger, session.id).await.err(),
            Some(SessionError::NotFound)
        );
        assert_eq!(
            flows
                .answer_approval(&stranger, session.id, "ap-1", true, None)
                .await,
            Err(SessionError::NotFound)
        );
        assert_eq!(
            flows.read_file(&stranger, session.id, "a.txt").await,
            Err(SessionError::NotFound)
        );
        assert_eq!(
            flows.delete(&stranger, session.id).await,
            Err(SessionError::NotFound)
        );
        assert!(env.runner.script.lock().unwrap().is_some());
        assert!(env.runner.interrupts.lock().unwrap().is_empty());
        assert!(env.runner.approvals.lock().unwrap().is_empty());
        assert!(env.runner.files.lock().unwrap().is_empty());
        assert_eq!(status(&env, session.id).await, HarnessSessionState::Ready);
        env.close().await;
    })
    .await;
}

#[tokio::test]
async fn an_approval_is_answered_by_the_creator_during_a_running_turn_only() {
    bounded(async {
        let env = env("harness_turn_approval", session_config()).await;
        let flows = turns(&env);
        let session = flows
            .create(&env.caller, env.request(Harness::ClaudeCode, &[]))
            .await
            .unwrap();
        let lead = SessionCaller {
            identity: "user:lead".to_owned(),
            ..caller_of(&env.ids, env.ids.key, true)
        };

        assert_eq!(
            flows
                .answer_approval(&env.caller, session.id, "ap-1", true, None)
                .await,
            Err(SessionError::NotFound),
            "no turn runs, so no approval is pending"
        );
        script(&env, vec![text("a")], true);
        let running = flows.turn(&env.caller, session.id, input()).await.unwrap();
        assert_eq!(
            flows
                .answer_approval(&lead, session.id, "ap-1", true, None)
                .await,
            Err(SessionError::Forbidden),
            "a team admin sees the session and does not answer for its creator"
        );
        assert!(env.runner.approvals.lock().unwrap().is_empty());
        flows
            .answer_approval(&env.caller, session.id, "ap-1", false, None)
            .await
            .unwrap();
        assert_eq!(
            *env.runner.approvals.lock().unwrap(),
            [("ap-1".to_owned(), false)]
        );
        drop(running);
        settled(&env, session.id).await;
        env.close().await;
    })
    .await;
}

#[tokio::test]
async fn the_harness_listing_holds_only_what_the_key_may_start() {
    bounded(async {
        let env = env("harness_turn_listing", session_config()).await;
        let flows = turns(&env);

        let all = flows.harnesses(&env.caller).await.unwrap();
        assert_eq!(all, Harness::ALL);
        sqlx::query!(
            "UPDATE api_keys SET allowed_harnesses = '{tool_loop,pi}' WHERE id = $1",
            litellm_infra_postgres::ids::to_uuid(env.ids.key)
        )
        .execute(&env.pool)
        .await
        .unwrap();

        let narrowed = flows.harnesses(&env.caller).await.unwrap();

        assert_eq!(narrowed, [Harness::Pi, Harness::ToolLoop]);
        env.close().await;
    })
    .await;
}
