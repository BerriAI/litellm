//! The limits that end a session or a window, and the concurrency permit a session holds (plan
//! P4 Task 10; design §8.18.5.1, §8.18.5.2 window limit, §8.18.5.4 last row). Same D2 exception
//! as `realtime.rs`: the upstream is the typed stub.

use std::sync::atomic::Ordering;
use std::time::Duration;

use litellm_app::session::{RealtimeEndpoint, SessionConfig, SessionEnd};
use litellm_domain::session::limits::{LimitHit, SessionLimits};

use super::{MODEL, World, audio, response_created, response_done, text_usage};
use crate::app::admission::e2e::{Setup, policy, rates};
use crate::support::bounded;

fn config(edit: impl FnOnce(&mut SessionLimits)) -> SessionConfig {
    let mut cfg = SessionConfig::default();
    edit(&mut cfg.limits);
    cfg
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn limit_hit_sends_error_event_then_settles_as_disconnect() {
    bounded(async {
        let w = World::open("rt_limits", Setup::default(), MODEL, Some(512)).await;
        let cases: [(&str, LimitHit, SessionConfig); 3] = [
            (
                "max_duration",
                LimitHit::MaxDuration,
                config(|l| l.max_total = Duration::from_millis(400)),
            ),
            (
                "idle",
                LimitHit::Idle,
                config(|l| l.idle = Duration::from_millis(400)),
            ),
            (
                "max_turns",
                LimitHit::MaxTurns,
                config(|l| l.max_turns = Some(1)),
            ),
        ];
        for (code, hit, cfg) in cases {
            w.stub().closed.store(false, Ordering::SeqCst);
            let mut run = w.start::<RealtimeEndpoint>(cfg, &[]);
            w.until(run.request, "window 0 armed", |r| r.len() == 1)
                .await;
            if hit == LimitHit::MaxTurns {
                w.stub().push_json(response_created());
                w.stub().push_json(response_done(text_usage(10, 5)));
                assert_eq!(run.client.next().await["type"], "response.created");
                assert_eq!(run.client.next().await["type"], "response.done");
            }
            let error = run.client.next().await;
            assert_eq!(error["type"], "error", "{code}");
            assert_eq!(error["error"]["code"], "session_limit_reached", "{code}");
            assert_eq!(error["error"]["message"], hit.message(), "{code}");
            let summary = run.finished().await.unwrap();
            assert_eq!(summary.end, SessionEnd::Limit(hit), "{code}");
            assert!(
                w.stub().closed.load(Ordering::SeqCst),
                "{code}: the upstream was closed"
            );
            let rows = w.ops(run.request).await;
            let last = rows.last().unwrap();
            assert!(last.settled_as("proven_zero"), "{code}: {rows:?}");
            assert_eq!(last.evidence.clone().unwrap()["limit"], code);
            if hit == LimitHit::MaxTurns {
                assert!(rows[0].settled_as("authoritative"), "{rows:?}");
            }
        }
        w.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn window_over_max_turn_window_settles_estimated_and_rearms() {
    bounded(async {
        let w = World::open("rt_window", Setup::default(), MODEL, Some(512)).await;
        let cfg = config(|l| l.max_turn_window = Duration::from_millis(300));
        let mut run = w.start::<RealtimeEndpoint>(cfg, &[]);
        w.until(run.request, "window 0 armed", |r| r.len() == 1)
            .await;
        run.client.send(audio(1)).await;
        let rows = w
            .until(run.request, "window 0 settled and window 1 armed", |r| {
                r.len() >= 2 && r[0].state == "settled"
            })
            .await;
        assert!(rows[0].settled_as("contract_estimated"), "{rows:?}");
        assert_eq!(
            rows[0].evidence.clone().unwrap()["ending"],
            "window_expired"
        );
        assert_eq!(rows[1].part, 1);
        run.client.disconnect();
        run.finished().await.unwrap();
        w.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn a_turn_in_flight_is_not_cut_by_the_window_limit() {
    bounded(async {
        let w = World::open("rt_window_flight", Setup::default(), MODEL, Some(512)).await;
        let cfg = config(|l| l.max_turn_window = Duration::from_millis(200));
        let mut run = w.start::<RealtimeEndpoint>(cfg, &[]);
        w.until(run.request, "window 0 armed", |r| r.len() == 1)
            .await;
        w.stub().push_json(response_created());
        assert_eq!(run.client.next().await["type"], "response.created");
        tokio::time::sleep(Duration::from_millis(800)).await;
        let rows = w.ops(run.request).await;
        assert_eq!(
            rows.len(),
            1,
            "the window of a turn in flight stays open: {rows:?}"
        );
        assert_eq!(rows[0].state, "dispatched");
        run.client.disconnect();
        run.finished().await.unwrap();
        w.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn concurrency_permit_renewed_every_ttl_third_and_released_on_all_exits() {
    bounded(async {
        let setup = Setup {
            team_policy: Some(policy(None, Some(rates(None, None, Some(5))))),
            permit_ttl: Duration::from_secs(1),
            ..Setup::default()
        };
        let w = World::open("rt_permit", setup, MODEL, Some(512)).await;
        let scope = w.rig.stack.team_scope();
        let exits = ["client gone", "upstream gone", "shutdown", "limit"];
        for exit in exits {
            let cfg = if exit == "limit" {
                config(|l| l.max_total = Duration::from_millis(2_500))
            } else {
                SessionConfig::default()
            };
            let mut run = w.start::<RealtimeEndpoint>(cfg, &[]);
            w.until(run.request, "window 0 armed", |r| r.len() == 1)
                .await;
            let first = w.rig.stack.permits(&scope).await;
            assert_eq!(first.len(), 1, "{exit}: {first:?}");
            tokio::time::sleep(Duration::from_millis(1_500)).await;
            let later = w.rig.stack.permits(&scope).await;
            assert_eq!(
                later.len(),
                1,
                "{exit}: the permit outlived its TTL: {later:?}"
            );
            assert!(
                later[0].1 > first[0].1,
                "{exit}: the expiry moved: {first:?} {later:?}"
            );
            match exit {
                "client gone" => run.client.disconnect(),
                "upstream gone" => w.stub().hang_up(),
                "shutdown" => run.cancel.cancel(),
                _ => {}
            }
            run.finished().await.unwrap();
            let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
            while !w.rig.stack.permits(&scope).await.is_empty() {
                assert!(
                    tokio::time::Instant::now() < deadline,
                    "{exit}: the permit was not released"
                );
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
        }
        w.close().await;
    })
    .await;
}
