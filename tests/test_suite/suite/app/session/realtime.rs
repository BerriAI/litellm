//! Turn billing of realtime sessions (plan P4 Task 10; design §8.18.5.2 to §8.18.5.4). D2
//! exception: the upstream is the typed stub `StubRealtimeProvider`, whose events and usage
//! numbers the cases choose to check this repository's settlement arithmetic and control flow; it
//! imitates no provider's bytes. The Gemini Live events are built from the documented message
//! shape (https://ai.google.dev/api/live, doc example, not recorded) and are replaced by
//! recordings in the live case `e2e::p4_realtime_live`.

use std::sync::atomic::{AtomicI64, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use bytes::Bytes;
use futures_util::FutureExt;
use futures_util::future::BoxFuture;
use litellm_app::error::AppError;
use litellm_app::session::{
    ClientFrameKind, GeminiLiveEndpoint, RealtimeEndpoint, SessionConfig, SessionEnd,
    SessionEndpoint, SessionOverrides, TranscriptionCheck, TranscriptionCx, TurnObservation,
    UpstreamEventKind,
};
use litellm_domain::cost::apply::{PricingContext, apply};
use litellm_domain::cost::catalog::parse_document;
use litellm_domain::cost::version::{OverridesRevision, PriceVersion};
use litellm_domain::ids::{CatalogVersionId, DeploymentId, InstanceId, ModelGroupId};
use litellm_domain::limits::{Budget, BudgetPeriod};
use litellm_domain::money::{Money, Quantity};
use litellm_domain::router::policy::{DeploymentParams, Endpoint};
use litellm_domain::session::turn_bound::{TurnCtx, bound, window_seconds};
use litellm_domain::usage::detail::EndpointFamily;
use litellm_domain::usage::{ServiceUnit, Usage};
use litellm_infra_catalog::embedded::EMBEDDED_PRICE_CATALOG;
use litellm_ports::billing::BillingRepo;
use litellm_ports::config::DeploymentRow;
use litellm_ports::session::UpstreamEvent;
use rust_decimal::Decimal;
use serde_json::{Value, json};
use ulid::Ulid;

use super::StubRealtimeProvider;
use super::{
    MODEL, World, response_created, response_done, response_done_without_usage, text_usage,
    user_text,
};
use crate::app::admission::e2e::{Setup, policy};
use crate::app::inference::rig::price_content;
use crate::support::bounded;

const CAP: u32 = 512;

/// A real catalog row billed by the second on the realtime wire (`input_cost_per_second`).
const TRANSCRIBE_MODEL: &str = "gpt-realtime-whisper";

/// The real catalog row of the Soniox realtime model (`input_cost_per_second`).
const SONIOX_MODEL: &str = "soniox/stt-rt-v5";

fn cfg() -> SessionConfig {
    SessionConfig::default()
}

async fn open(case: &str) -> World {
    World::open(case, Setup::default(), MODEL, Some(CAP)).await
}

/// The bound of one window of `MODEL` under `cfg`, from the real catalog row, with
/// `injected_audio_seconds` of audio the provider sends itself.
fn window_bound(cfg: &SessionConfig, transcription: bool, injected_audio_seconds: u64) -> Money {
    let doc = parse_document(EMBEDDED_PRICE_CATALOG).unwrap();
    let entry = doc.entry(MODEL).unwrap();
    let price = PriceVersion {
        catalog: CatalogVersionId::new(Ulid::new()),
        overrides: OverridesRevision(0),
    };
    bound(
        &TurnCtx {
            prices: &entry.lowered.prices,
            adjustments: &entry.lowered.adjustments,
            at: jiff::Timestamp::now(),
            context_tokens: entry.capabilities.max_input_tokens,
            max_turn_window: cfg.limits.max_turn_window,
            audio_tokens_per_second: cfg.audio_tokens_per_second,
            max_output_tokens: Some(u64::from(CAP)),
            transcription,
            injected_audio_seconds,
        },
        &price,
    )
    .unwrap()
    .amount
}

fn hard(amount: Money) -> Budget {
    Budget {
        hard_limit: Some(amount),
        soft_limit: None,
        period: BudgetPeriod::Month,
    }
}

#[tokio::test]
async fn next_turn_is_admitted_before_settle_commits() {
    bounded(async {
        let w = open("rt_boundary").await;
        let mut run = w.start::<RealtimeEndpoint>(cfg(), &[]);
        w.until(run.request, "window 0 armed", |r| {
            r.len() == 1 && r[0].state == "dispatched"
        })
        .await;
        w.stub().push_json(response_created());
        w.stub().push_json(response_done(text_usage(100, 20)));
        let rows = w
            .until(run.request, "window 0 settled and window 1 armed", |r| {
                r.len() == 2 && r[0].settled_as("authoritative") && r[1].state == "dispatched"
            })
            .await;
        assert_eq!(
            rows[0].writer, rows[1].writer,
            "window 0 settles and window 1 is armed by one transaction"
        );
        assert_eq!(run.client.next().await["type"], "response.created");
        assert_eq!(run.client.next().await["type"], "response.done");
        run.client.disconnect();
        let summary = run.finished().await.unwrap();
        assert_eq!((summary.turns, summary.end), (1, SessionEnd::ClientClosed));
        w.close().await;
    })
    .await;
}

/// The dispatched operations the stub's connect hook counted. Window 0 is visible before the
/// gateway connects, so this waits for the hook to have stored its count (`-1` until then).
async fn armed_at_connect(seen: &AtomicI64) -> i64 {
    loop {
        let armed = seen.load(Ordering::SeqCst);
        if armed >= 0 {
            return armed;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
}

#[tokio::test]
async fn server_vad_auto_reply_turn_already_has_committed_intent() {
    bounded(async {
        let w = open("rt_vad").await;
        let seen = Arc::new(AtomicI64::new(-1));
        let pool = w.rig.pg().clone();
        let at_connect = Arc::clone(&seen);
        w.stub().on_connect(Box::new(move || {
            let (pool, at_connect) = (pool.clone(), Arc::clone(&at_connect));
            async move {
                let armed = sqlx::query_scalar!(
                    r#"SELECT count(*) AS "n!" FROM billing_operations WHERE state = 'dispatched'"#
                )
                .fetch_one(&pool)
                .await
                .unwrap();
                at_connect.store(armed, Ordering::SeqCst);
            }
            .boxed()
        }));
        let mut run = w.start::<RealtimeEndpoint>(cfg(), &[]);
        w.until(run.request, "window 0 armed", |r| r.len() == 1)
            .await;
        assert_eq!(
            armed_at_connect(&seen).await,
            1,
            "the window was armed and dispatched before the upstream was connected"
        );
        w.stub().push_json(response_created());
        w.stub().push_json(response_done(text_usage(10, 5)));
        let rows = w
            .until(run.request, "the self-started turn settled", |r| {
                r.first().is_some_and(|row| row.settled_as("authoritative"))
            })
            .await;
        assert_eq!(rows[0].part, 0);
        run.client.disconnect();
        run.finished().await.unwrap();
        w.close().await;
    })
    .await;
}

#[tokio::test]
async fn budget_exhaustion_closes_upstream_before_client_error() {
    bounded(async {
        let one_window = window_bound(&cfg(), false, 0);
        let budget = one_window
            .checked_add(Money::new(one_window.amount() / Decimal::from(100)))
            .unwrap();
        let setup = Setup {
            team_policy: Some(policy(Some(hard(budget)), None)),
            ..Setup::default()
        };
        let w = World::open("rt_budget", setup, MODEL, Some(CAP)).await;
        w.stub().close_delay_ms.store(300, Ordering::SeqCst);
        let mut run = w.start::<RealtimeEndpoint>(cfg(), &[]);
        w.until(run.request, "window 0 armed", |r| r.len() == 1)
            .await;
        w.stub().push_json(response_created());
        w.stub().push_json(response_done(text_usage(60_000, 10)));
        assert_eq!(run.client.next().await["type"], "response.created");
        assert_eq!(run.client.next().await["type"], "response.done");
        let error = run.client.next().await;
        assert!(
            w.stub().closed.load(Ordering::SeqCst),
            "the upstream was closed before the client was told"
        );
        assert_eq!(error["type"], "error");
        assert_eq!(error["error"]["code"], "insufficient_quota");
        let summary = run.finished().await.unwrap();
        assert_eq!(summary.end, SessionEnd::NextTurnRefused);
        let rows = w.ops(run.request).await;
        assert_eq!(rows.len(), 1, "no window was armed after the refusal");
        assert!(rows[0].settled_as("authoritative"));
        w.close().await;
    })
    .await;
}

#[tokio::test]
async fn crash_leaves_armed_window_uncertain() {
    bounded(async {
        let setup = Setup {
            team_policy: Some(policy(
                Some(hard(Money::new(Decimal::from(1_000_000)))),
                None,
            )),
            ..Setup::default()
        };
        let w = World::open("rt_crash", setup, MODEL, Some(CAP)).await;
        let run = w.start::<RealtimeEndpoint>(cfg(), &[]);
        w.until(run.request, "window 0 armed", |r| {
            r.len() == 1 && r[0].state == "dispatched"
        })
        .await;
        w.stub().push_json(response_created());
        run.task.abort();
        assert!(run.task.await.unwrap_err().is_cancelled());
        sqlx::query!(
            "UPDATE billing_operations SET lease_until = now() - interval '1 minute'
              WHERE request_id = $1",
            litellm_infra_postgres::ids::to_uuid(run.request.ulid())
        )
        .execute(w.rig.pg())
        .await
        .unwrap();
        let repo = &w.rig.stack.repo;
        let claimed = repo
            .claim_expired(10, false, Duration::from_secs(60))
            .await
            .unwrap();
        assert_eq!(claimed.len(), 1, "{claimed:?}");
        repo.expire(
            claimed[0].id,
            claimed[0].generation,
            InstanceId::new(Ulid::new()),
        )
        .await
        .unwrap();
        let rows = w.ops(run.request).await;
        assert_eq!(rows[0].state, "uncertain", "{rows:?}");
        let reserved = sqlx::query_scalar!(
            r#"SELECT COALESCE(sum(reserved), 0) AS "r!" FROM budget_accounts"#
        )
        .fetch_one(w.rig.pg())
        .await
        .unwrap();
        assert!(reserved > Decimal::ZERO, "the reservation is kept");
        w.close().await;
    })
    .await;
}

#[tokio::test]
async fn client_disconnect_mid_turn_settles_partial_and_cancels_upstream() {
    bounded(async {
        use base64::Engine;
        let w = open("rt_partial").await;
        let mut run = w.start::<RealtimeEndpoint>(cfg(), &[]);
        w.until(run.request, "window 0 armed", |r| r.len() == 1)
            .await;
        w.stub().push_json(response_created());
        let pcm = base64::engine::general_purpose::STANDARD.encode(vec![0u8; 24_000]);
        w.stub()
            .push_json(json!({"type": "response.audio.delta", "delta": pcm}));
        assert_eq!(run.client.next().await["type"], "response.created");
        assert_eq!(run.client.next().await["type"], "response.audio.delta");
        run.client.disconnect();
        let summary = run.finished().await.unwrap();
        assert_eq!(summary.end, SessionEnd::ClientClosed);
        assert!(
            w.stub().closed.load(Ordering::SeqCst),
            "the upstream was cancelled"
        );
        let rows = w.ops(run.request).await;
        assert_eq!(rows.len(), 1, "no further window is armed");
        assert!(rows[0].settled_as("partial_evidence"), "{rows:?}");
        let evidence = rows[0].evidence.clone().unwrap();
        assert_eq!(evidence["partial"]["forwarded_output"], 24_000 / 2_400);
        assert_eq!(evidence["session"]["finding"], "turn_in_flight");
        w.close().await;
    })
    .await;
}

#[tokio::test]
async fn client_disconnect_idle_window_settles_zero_with_evidence() {
    bounded(async {
        let w = open("rt_zero").await;
        let mut run = w.start::<RealtimeEndpoint>(cfg(), &[]);
        w.until(run.request, "window 0 armed", |r| r.len() == 1)
            .await;
        run.client.disconnect();
        run.finished().await.unwrap();
        let rows = w.ops(run.request).await;
        assert!(rows[0].settled_as("proven_zero"), "{rows:?}");
        assert_eq!(rows[0].amount, Some(Decimal::ZERO));
        assert_eq!(
            rows[0].evidence.clone().unwrap()["finding"],
            "no_billing_event"
        );
        assert!(w.stub().closed.load(Ordering::SeqCst));
        w.close().await;
    })
    .await;
}

#[tokio::test]
async fn upstream_error_selects_row_by_observed_events() {
    bounded(async {
        let w = open("rt_upstream_end").await;
        let cases: [(&str, Vec<Value>, &str, &str); 3] = [
            ("mid turn", vec![response_created()], "settled", "partial_evidence"),
            ("nothing observed", vec![], "uncertain", "unknown"),
            (
                "a transcription with usage",
                vec![json!({
                    "type": "conversation.item.input_audio_transcription.completed",
                    "item_id": "i1", "transcript": "hello",
                    "usage": {"type": "tokens", "input_tokens": 12, "output_tokens": 3, "total_tokens": 15},
                })],
                "settled",
                "authoritative",
            ),
        ];
        for (name, events, state, basis) in cases {
            let mut run = w.start::<RealtimeEndpoint>(cfg(), &[]);
            w.until(run.request, "window 0 armed", |r| r.len() == 1).await;
            for event in events {
                w.stub().push_json(event);
            }
            w.stub().hang_up();
            let summary = run.finished().await;
            assert_eq!(summary.unwrap().end, SessionEnd::UpstreamEnded, "{name}");
            let rows = w.ops(run.request).await;
            assert_eq!(rows[0].state, state, "{name}: {rows:?}");
            if state == "settled" {
                assert!(rows[0].settled_as(basis), "{name}: {rows:?}");
            }
        }
        w.close().await;
    })
    .await;
}

#[tokio::test]
async fn gemini_live_turn_settles_usage_metadata_at_turn_complete() {
    bounded(async {
        let w = open("rt_gemini").await;
        let mut run = w.start::<GeminiLiveEndpoint>(cfg(), &[]);
        w.until(run.request, "window 0 armed", |r| r.len() == 1)
            .await;
        w.stub()
            .push_json(json!({"serverContent": {"modelTurn": {"parts": [{"text": "hi"}]}}}));
        w.stub().push_json(json!({
            "serverContent": {"turnComplete": true},
            "usageMetadata": {
                "promptTokenCount": 30, "responseTokenCount": 12, "totalTokenCount": 42,
                "promptTokensDetails": [
                    {"modality": "AUDIO", "tokenCount": 20}, {"modality": "TEXT", "tokenCount": 10}
                ],
                "responseTokensDetails": [{"modality": "AUDIO", "tokenCount": 12}],
            },
        }));
        let rows = w
            .until(run.request, "the turn settled", |r| {
                r.first().is_some_and(|row| row.settled_as("authoritative"))
            })
            .await;
        assert_eq!(rows.len(), 2, "the next window is armed");
        let usage = sqlx::query!(
            r#"SELECT detail #>> '{llm,usage,audio_in}' AS "audio_in", 
                      detail #>> '{llm,usage,input_uncached}' AS "text_in",
                      detail #>> '{llm,usage,audio_out}' AS "audio_out"
                 FROM spend_events WHERE operation_id = $1"#,
            litellm_infra_postgres::ids::to_uuid(rows[0].id.ulid())
        )
        .fetch_one(w.rig.pg())
        .await
        .unwrap();
        assert_eq!(
            (
                usage.audio_in.as_deref(),
                usage.text_in.as_deref(),
                usage.audio_out.as_deref()
            ),
            (Some("20"), Some("10"), Some("12"))
        );
        run.client.disconnect();
        run.finished().await.unwrap();
        w.close().await;
    })
    .await;
}

#[tokio::test]
async fn xai_per_message_pricing_settles_text_message_unit() {
    bounded(async {
        let w = World::open("rt_xai", Setup::default(), "xai/grok-voice-3.0", Some(CAP)).await;
        let mut run = w.start::<RealtimeEndpoint>(cfg(), &[]);
        w.until(run.request, "window 0 armed", |r| r.len() == 1)
            .await;
        run.client.send(user_text("one")).await;
        run.client.send(user_text("two")).await;
        w.stub().push_json(response_created());
        w.stub().push_json(response_done_without_usage());
        let rows = w
            .until(run.request, "the turn settled", |r| {
                r.first().is_some_and(|row| row.settled_as("authoritative"))
            })
            .await;
        let doc = parse_document(EMBEDDED_PRICE_CATALOG).unwrap();
        let entry = doc.entry("xai/grok-voice-3.0").unwrap();
        let mut counted = Usage::estimated();
        counted
            .service
            .insert(ServiceUnit::TextMessages, Quantity::from_u64(2));
        let expected = apply(
            &entry.lowered.prices,
            &entry.lowered.adjustments,
            &counted,
            &PricingContext {
                at: jiff::Timestamp::now(),
                explicit_cache: false,
                price_version: PriceVersion {
                    catalog: CatalogVersionId::new(Ulid::new()),
                    overrides: OverridesRevision(0),
                },
            },
        )
        .unwrap()
        .total;
        assert!(expected > Money::ZERO);
        assert_eq!(rows[0].amount, Some(expected.amount()));
        run.client.disconnect();
        run.finished().await.unwrap();
        w.close().await;
    })
    .await;
}

#[tokio::test]
async fn transcription_session_window_ends_on_each_completion() {
    bounded(async {
        let w = World::open(
            "rt_transcription",
            Setup::default(),
            TRANSCRIBE_MODEL,
            Some(CAP),
        )
        .await;
        let mut run = w.start::<RealtimeEndpoint>(cfg(), &[("intent", "transcription")]);
        w.until(run.request, "window 0 armed", |r| r.len() == 1)
            .await;
        for n in 0..2 {
            w.stub().push_json(json!({
                "type": "conversation.item.input_audio_transcription.completed",
                "item_id": format!("i{n}"), "transcript": "hello",
                "usage": {"type": "duration", "seconds": 3},
            }));
        }
        let rows = w
            .until(run.request, "two windows settled, the third armed", |r| {
                r.len() == 3
                    && r[0].settled_as("authoritative")
                    && r[1].settled_as("authoritative")
                    && r[2].state == "dispatched"
            })
            .await;
        assert_eq!(
            rows.iter().map(|row| row.part).collect::<Vec<_>>(),
            [0, 1, 2]
        );
        run.client.disconnect();
        run.finished().await.unwrap();
        w.close().await;
    })
    .await;
}

#[tokio::test]
async fn part_index_is_monotonic_per_session() {
    bounded(async {
        let w = open("rt_parts").await;
        let mut run = w.start::<RealtimeEndpoint>(cfg(), &[]);
        for turn in 1..=3usize {
            w.until(run.request, "the window armed", |r| {
                r.len() == turn && r[turn - 1].state == "dispatched"
            })
            .await;
            w.stub().push_json(response_created());
            w.stub().push_json(response_done(text_usage(5, 5)));
            w.until(run.request, "the window settled", |r| r.len() == turn + 1)
                .await;
        }
        let rows = w.ops(run.request).await;
        assert_eq!(
            rows.iter().map(|row| row.part).collect::<Vec<_>>(),
            [0, 1, 2, 3]
        );
        run.client.disconnect();
        run.finished().await.unwrap();
        w.close().await;
    })
    .await;
}

/// Every entry point that reaches the session engine arms window 0 before it connects the
/// upstream, and the gateway's cap on output stands whatever the client's `session.update` says:
/// a cap within it goes as asked, a missing one is the cap, and one above it (or not a number of
/// tokens) is refused with an error event and never forwarded (user ruling 2026-12-06, ruling 100),
/// so the session keeps the cap its opening frame set.
#[tokio::test]
async fn every_entry_point_arms_before_connect_and_keeps_the_cap() {
    bounded(async {
        let w = open("rt_entries").await;
        let seen = Arc::new(AtomicI64::new(-1));
        let pool = w.rig.pg().clone();
        let at_connect = Arc::clone(&seen);
        w.stub().on_connect(Box::new(move || {
            let (pool, at_connect) = (pool.clone(), Arc::clone(&at_connect));
            async move {
                let armed = sqlx::query_scalar!(
                    r#"SELECT count(*) AS "n!" FROM billing_operations WHERE state = 'dispatched'"#
                )
                .fetch_one(&pool)
                .await
                .unwrap();
                at_connect.store(armed, Ordering::SeqCst);
            }
            .boxed()
        }));
        let lowered = json!(10);
        let asks = [json!(null), json!("inf"), json!(1_000_000), json!(0), lowered];
        for ask in asks {
            seen.store(-1, Ordering::SeqCst);
            let mut run = w.start::<RealtimeEndpoint>(cfg(), &[]);
            w.until(run.request, "armed", |r| r.len() == 1).await;
            assert_eq!(armed_at_connect(&seen).await, 1, "{ask}");
            let opened = w.stub().opened.lock().unwrap().clone().unwrap();
            assert_eq!(opened.cap, Some(CAP));
            assert!(opened.query.contains(&("model".to_owned(), "realtime".to_owned())));
            run.client
                .send(json!({"type": "session.update", "session": {"max_response_output_tokens": ask}}))
                .await;
            let refused = ask.is_string() || ask.as_u64().is_some_and(|a| a > u64::from(CAP));
            if refused {
                let error = run.client.next().await;
                assert_eq!(error["error"]["code"], "max_output_tokens_above_limit", "{ask}");
            }
            run.client.send(user_text("x")).await;
            tokio::time::timeout(Duration::from_secs(10), async {
                while w.stub().frames().iter().all(|f| f["type"] != "conversation.item.create") {
                    tokio::time::sleep(Duration::from_millis(10)).await;
                }
            })
            .await
            .unwrap();
            let update = w
                .stub()
                .frames()
                .into_iter()
                .rfind(|f| f["type"] == "session.update")
                .unwrap();
            let sent = update["session"]["max_response_output_tokens"].as_u64().unwrap();
            let wanted = ask.as_u64().filter(|_| !refused).unwrap_or(u64::from(CAP));
            assert_eq!(sent, wanted, "the client asked for {ask}");
            run.client.disconnect();
            run.finished().await.unwrap();
            w.stub().sent.lock().unwrap().clear();
        }
        w.close().await;
    })
    .await;
}

#[tokio::test]
async fn invalid_client_frames_are_not_forwarded() {
    bounded(async {
        let w = open("rt_invalid").await;
        let mut run = w.start::<RealtimeEndpoint>(cfg(), &[]);
        w.until(run.request, "armed", |r| r.len() == 1).await;
        let before = w.stub().frames().len();
        for frame in ["not json", "[1,2]", "{\"no_type\":1}", "{\"type\":7}"] {
            run.client.send_raw(frame).await;
            let error = run.client.next().await;
            assert_eq!(error["error"]["code"], "invalid_event", "{frame}");
        }
        assert_eq!(
            w.stub().frames().len(),
            before,
            "nothing reached the upstream"
        );
        run.client.disconnect();
        run.finished().await.unwrap();
        w.close().await;
    })
    .await;
}

/// User ruling 2026-12-06 (ruling 100): a `session.update` asking for more output tokens than the
/// deployment allows (or a value that is not a token count) is refused with an
/// `invalid_request_error` event naming the limit; it never reaches the upstream, the session stays
/// open, and a later update within the limit goes as asked.
#[tokio::test]
async fn a_session_update_above_the_output_cap_is_refused_and_the_session_stays_open() {
    bounded(async {
        let w = open("rt_update_cap").await;
        let mut run = w.start::<RealtimeEndpoint>(cfg(), &[]);
        w.until(run.request, "armed", |r| r.len() == 1).await;
        let before = w.stub().frames().len();
        for asked in [json!(CAP + 1), json!("inf")] {
            run.client
                .send(json!({"type": "session.update",
                             "session": {"max_response_output_tokens": asked}}))
                .await;
            let error = run.client.next().await;
            assert_eq!(error["type"], "error", "{asked}");
            assert_eq!(error["error"]["type"], "invalid_request_error", "{asked}");
            assert_eq!(
                error["error"]["code"], "max_output_tokens_above_limit",
                "{asked}"
            );
            let message = error["error"]["message"].as_str().unwrap();
            assert!(message.contains(&CAP.to_string()), "{message}");
        }
        assert_eq!(
            w.stub().frames().len(),
            before,
            "nothing reached the upstream"
        );
        run.client
            .send(json!({"type": "session.update",
                         "session": {"max_response_output_tokens": CAP - 12}}))
            .await;
        let deadline = tokio::time::Instant::now() + Duration::from_secs(10);
        let forwarded = loop {
            let frames = w.stub().frames();
            if frames.len() > before {
                break frames[before].clone();
            }
            assert!(
                tokio::time::Instant::now() < deadline,
                "the update was not forwarded"
            );
            tokio::time::sleep(Duration::from_millis(25)).await;
        };
        assert_eq!(
            forwarded["session"]["max_response_output_tokens"],
            CAP - 12,
            "a cap within the limit goes as asked"
        );
        let rows = w.ops(run.request).await;
        assert_eq!(
            rows.len(),
            1,
            "a refused frame opens no window and bills nothing"
        );
        run.client.disconnect();
        run.finished().await.unwrap();
        w.close().await;
    })
    .await;
}

/// The first frame the upstream received after its first `before` frames.
async fn forwarded_after(w: &World, before: usize) -> Value {
    let deadline = tokio::time::Instant::now() + Duration::from_secs(10);
    loop {
        let frames = w.stub().frames();
        if frames.len() > before {
            return frames[before].clone();
        }
        assert!(
            tokio::time::Instant::now() < deadline,
            "nothing was forwarded"
        );
        tokio::time::sleep(Duration::from_millis(25)).await;
    }
}

/// User ruling 2026-12-06 (ruling 100, reaudit I7): a Gemini Live `setup` whose
/// `generationConfig.maxOutputTokens` is above the deployment's cap (or not a token count) is
/// refused with an error naming the limit and never forwarded, never lowered; a cap within it goes
/// as asked and a missing or null one is the cap.
#[tokio::test]
async fn gemini_live_setup_above_the_output_cap_is_refused_and_not_forwarded() {
    bounded(async {
        let w = open("rt_gemini_cap").await;
        let mut run = w.start::<GeminiLiveEndpoint>(cfg(), &[]);
        w.until(run.request, "armed", |r| r.len() == 1).await;
        let before = w.stub().frames().len();
        for asked in [json!(CAP + 1), json!(1_000_000), json!("inf"), json!(-1)] {
            run.client
                .send(json!({"setup": {"generationConfig": {"maxOutputTokens": asked}}}))
                .await;
            let error = run.client.next().await;
            assert_eq!(
                error["error"]["code"], "max_output_tokens_above_limit",
                "{asked}"
            );
            let message = error["error"]["message"].as_str().unwrap();
            assert!(message.contains(&CAP.to_string()), "{message}");
        }
        assert_eq!(
            w.stub().frames().len(),
            before,
            "nothing reached the upstream"
        );
        let cases = [
            (json!({"generationConfig": {"maxOutputTokens": CAP - 12}}), CAP - 12),
            (json!({"generationConfig": {"maxOutputTokens": null}}), CAP),
            (json!({"generationConfig": null}), CAP),
            (json!({}), CAP),
        ];
        for (at, (setup, wanted)) in cases.into_iter().enumerate() {
            run.client.send(json!({"setup": setup})).await;
            let forwarded = forwarded_after(&w, before + at).await;
            assert_eq!(
                forwarded["setup"]["generationConfig"]["maxOutputTokens"], wanted,
                "{setup}"
            );
        }
        let rows = w.ops(run.request).await;
        assert_eq!(rows.len(), 1, "a refused setup opens no window");
        run.client.disconnect();
        run.finished().await.unwrap();
        w.close().await;
    })
    .await;
}

/// The transcription models the overrides of the unit cases declare.
const DECLARED_TRANSCRIPTION: [&str; 2] = ["gpt-4o-transcribe", "whisper-1"];

fn capped() -> SessionOverrides {
    SessionOverrides {
        max_response_output_tokens: Some(u64::from(CAP)),
        can_disable_auto_reply: false,
        transcription_only: false,
        transcription_models: DECLARED_TRANSCRIPTION
            .iter()
            .map(|model| (*model).to_owned())
            .collect(),
    }
}

/// Ruling 132: a `session.update` whose input transcription names a model the deployment does not
/// declare, or names none, is refused naming the field and not forwarded; a declared one goes, and
/// is the model the window's transcription is priced under.
#[test]
fn a_transcription_model_the_deployment_does_not_declare_is_refused() {
    let declared = [
        json!({"type": "session.update", "session": {
            "audio": {"input": {"transcription": {"model": "gpt-4o-transcribe"}}}}}),
        json!({"type": "session.update", "session": {
            "input_audio_transcription": {"model": "whisper-1"}}}),
        json!({"type": "session.update", "session": {"input_audio_transcription": null}}),
    ];
    for frame in &declared {
        assert_eq!(refusal::<RealtimeEndpoint>(frame), None, "{frame}");
    }
    let refused = [
        (json!({"type": "session.update", "session": {
            "audio": {"input": {"transcription": {"model": "gpt-4o-mini-transcribe"}}}}}),
            "session.audio.input.transcription.model"),
        (json!({"type": "session.update", "session": {
            "audio": {"input": {"transcription": {"language": "en"}}}}}),
            "session.audio.input.transcription.model"),
        (json!({"type": "transcription_session.update", "session": {
            "input_audio_transcription": {"model": "gpt-4o-transcribe-diarize"}}}),
            "session.input_audio_transcription.model"),
    ];
    for (frame, field) in &refused {
        let bytes = frame.to_string();
        let kind = RealtimeEndpoint::classify_client(bytes.as_bytes());
        let error = RealtimeEndpoint::refuse_client(bytes.as_bytes(), kind, &capped())
            .unwrap_or_else(|| panic!("{frame} was forwarded"));
        let error: Value = serde_json::from_slice(&error).unwrap();
        assert_eq!(error["error"]["code"], "transcription_model_not_allowed", "{frame}");
        let message = error["error"]["message"].as_str().unwrap();
        assert!(message.contains(field), "{frame}: {message}");
    }
    let undeclared = SessionOverrides {
        transcription_models: std::collections::BTreeSet::new(),
        ..capped()
    };
    let frame = declared[0].to_string();
    assert!(
        RealtimeEndpoint::refuse_client(
            frame.as_bytes(),
            ClientFrameKind::SessionUpdate,
            &undeclared
        )
        .is_some(),
        "a deployment that declares none takes no transcription model"
    );
    assert_eq!(
        RealtimeEndpoint::transcription_model(frame.as_bytes()).as_deref(),
        Some("gpt-4o-transcribe")
    );
    assert_eq!(
        RealtimeEndpoint::transcription_model(declared[1].to_string().as_bytes()).as_deref(),
        Some("whisper-1")
    );
}

/// Ruling 132: a Gemini Live `thinkingConfig` goes only with an explicit `thinkingBudget` that,
/// with `maxOutputTokens` (the cap when unset), stays within the deployment cap; otherwise the
/// setup is refused.
#[test]
fn gemini_live_thinking_goes_only_within_the_output_cap() {
    let setup = |config: Value| json!({"setup": {"generationConfig": config}});
    let forwarded = [
        json!({"maxOutputTokens": CAP - 100, "thinkingConfig": {"thinkingBudget": 100}}),
        json!({"thinkingConfig": {"thinkingBudget": 0, "includeThoughts": false}}),
        json!({"maxOutputTokens": 10, "thinkingConfig": {"thinkingBudget": 20}}),
        json!({"thinkingConfig": null}),
    ];
    for config in forwarded {
        assert_eq!(refusal::<GeminiLiveEndpoint>(&setup(config.clone())), None, "{config}");
    }
    let refused = [
        json!({"thinkingConfig": {}}),
        json!({"thinkingConfig": {"includeThoughts": true}}),
        json!({"thinkingConfig": {"thinkingBudget": 1}}),
        json!({"maxOutputTokens": CAP - 100, "thinkingConfig": {"thinkingBudget": 101}}),
        json!({"maxOutputTokens": 10, "thinkingConfig": {"thinkingBudget": -1}}),
        json!({"maxOutputTokens": 10, "thinkingConfig": {"thinkingBudget": "auto"}}),
    ];
    for config in refused {
        assert_eq!(
            refusal::<GeminiLiveEndpoint>(&setup(config.clone())).as_deref(),
            Some("thinking_budget_above_limit"),
            "{config}"
        );
    }
    assert_eq!(
        refusal::<GeminiLiveEndpoint>(&setup(json!({"thinkingConfig": {"thinkingBudget": 1, "level": "x"}}))).as_deref(),
        Some("unknown_parameter")
    );
    let uncapped = SessionOverrides {
        max_response_output_tokens: None,
        ..capped()
    };
    let frame = setup(json!({"maxOutputTokens": 10, "thinkingConfig": {"thinkingBudget": 1}}))
        .to_string();
    assert!(
        GeminiLiveEndpoint::refuse_client(
            frame.as_bytes(),
            ClientFrameKind::SessionUpdate,
            &uncapped
        )
        .is_some(),
        "no cap counts no thinking"
    );
}

fn declaring(models: &[&str]) -> DeploymentParams {
    DeploymentParams {
        max_response_output_tokens: std::num::NonZeroU32::new(CAP),
        realtime_transcription_models: models.iter().map(|m| (*m).to_owned()).collect(),
        ..DeploymentParams::default()
    }
}

/// `usage` priced under the real catalog row of `model`.
fn catalog_cost(model: &str, usage: &Usage) -> Decimal {
    let doc = parse_document(EMBEDDED_PRICE_CATALOG).unwrap();
    let entry = doc.entry(model).unwrap();
    apply(
        &entry.lowered.prices,
        &entry.lowered.adjustments,
        usage,
        &PricingContext {
            at: jiff::Timestamp::now(),
            explicit_cache: false,
            price_version: PriceVersion {
                catalog: CatalogVersionId::new(Ulid::new()),
                overrides: OverridesRevision(0),
            },
        },
    )
    .unwrap()
    .total
    .amount()
}

/// Ruling 132 (and ruling 71): a declared transcription model the catalog does not know refuses
/// the session before anything is connected or armed.
#[tokio::test]
async fn a_declared_transcription_model_without_a_price_refuses_the_session() {
    bounded(async {
        let w = World::open_with(
            "rt_transcription_unpriced",
            Setup::default(),
            MODEL,
            &declaring(&["no-such-transcription-model"]),
        )
        .await;
        let mut run = w.start::<RealtimeEndpoint>(cfg(), &[]);
        let error = run.client.next().await;
        assert_eq!(error["type"], "error", "{error}");
        assert!(run.finished().await.is_err());
        assert_eq!(w.stub().connects.load(Ordering::SeqCst), 0, "nothing was connected");
        assert!(w.ops(run.request).await.is_empty(), "no window was armed");
        w.close().await;
    })
    .await;
}

/// Ruling 132: a conversation window reserves the dearest declared transcription model on top of
/// its own bound, and settles the transcription it reports under the catalog row of the model the
/// session named, beside the turn's own usage under the session model's row.
#[tokio::test]
async fn a_conversation_window_bills_its_transcription_under_the_declared_model() {
    bounded(async {
        let transcriber = DECLARED_TRANSCRIPTION[0];
        let w = World::open_with(
            "rt_transcription_priced",
            Setup::default(),
            MODEL,
            &declaring(&[transcriber]),
        )
        .await;
        let mut run = w.start::<RealtimeEndpoint>(cfg(), &[]);
        w.until(run.request, "armed", |r| r.len() == 1).await;
        let reserved = upper_bound(&w, run.request, 0).await;
        assert!(
            reserved > window_bound(&cfg(), false, 0).amount(),
            "the window reserves the transcription too"
        );
        let before = w.stub().frames().len();
        run.client
            .send(json!({"type": "session.update", "session": {
                "audio": {"input": {"transcription": {"model": transcriber}}}}}))
            .await;
        forwarded_after(&w, before).await;
        w.stub().push_json(json!({
            "type": "conversation.item.input_audio_transcription.completed",
            "item_id": "i1", "transcript": "hello",
            "usage": {"type": "tokens", "input_tokens": 12, "output_tokens": 3, "total_tokens": 15},
        }));
        w.stub().push_json(response_created());
        w.stub().push_json(response_done(text_usage(100, 20)));
        let rows = w
            .until(run.request, "the turn settled", |r| {
                r.first().is_some_and(|row| row.settled_as("authoritative"))
            })
            .await;
        let mut turn = Usage::default();
        turn.input_uncached = 100;
        turn.output_text = 20;
        let mut transcription = Usage::default();
        transcription.audio_in = 12;
        transcription.output_text = 3;
        let expected = catalog_cost(MODEL, &turn) + catalog_cost(transcriber, &transcription);
        assert_eq!(rows[0].amount, Some(expected), "{rows:?}");
        assert_eq!(
            rows[0].evidence.as_ref().unwrap()["transcription"]["model"],
            transcriber
        );
        run.client.disconnect();
        run.finished().await.unwrap();
        w.close().await;
    })
    .await;
}

/// The error code `S` refuses `frame` with, or `None` when the frame goes upstream.
fn refusal<S: SessionEndpoint>(frame: &Value) -> Option<String> {
    let bytes = frame.to_string();
    let kind = S::classify_client(bytes.as_bytes());
    assert_ne!(kind, ClientFrameKind::Invalid, "{frame}");
    S::refuse_client(bytes.as_bytes(), kind, &capped()).map(|error| {
        let error: Value = serde_json::from_slice(&error).unwrap();
        error["error"]["code"].as_str().unwrap().to_owned()
    })
}

/// User ruling 2026-12-06 (ruling 123): the OpenAI Realtime client events, GA and beta, go
/// upstream with their documented fields; any other event type, any field outside the allowlist,
/// a hosted tool, a stored prompt, a custom voice object or an image by URL is refused; and a
/// `response.create` output cap above the deployment's is refused like a `session.update` one.
#[test]
fn realtime_client_events_go_upstream_only_inside_the_allowlist() {
    let image = "data:image/png;base64,AAAA";
    let forwarded = [
        json!({"type": "session.update", "event_id": "e1", "session": {
            "type": "realtime", "model": "gpt-realtime", "instructions": "be brief",
            "audio": {
                "input": {"format": {"type": "audio/pcm", "rate": 24000},
                          "noise_reduction": {"type": "near_field"},
                          "transcription": {"model": "gpt-4o-transcribe", "language": "en"},
                          "turn_detection": {"type": "semantic_vad", "eagerness": "low"}},
                "output": {"format": {"type": "audio/pcm"}, "voice": "marin", "speed": 1.0},
            },
            "output_modalities": ["audio"], "tool_choice": "auto", "max_output_tokens": CAP,
            "tools": [{"type": "function", "name": "f", "description": "d",
                       "parameters": {"type": "object", "properties": {"url": {"type": "string"}}}}],
        }}),
        json!({"type": "session.update", "session": {
            "modalities": ["text", "audio"], "voice": "alloy", "input_audio_format": "pcm16",
            "input_audio_transcription": {"model": "whisper-1"}, "temperature": 0.8,
            "turn_detection": {"type": "server_vad", "threshold": 0.5},
            "max_response_output_tokens": null,
        }}),
        json!({"type": "transcription_session.update", "session": {
            "input_audio_format": "pcm16", "include": ["item.input_audio_transcription.logprobs"],
            "input_audio_transcription": {"model": "gpt-4o-transcribe", "prompt": "names"},
        }}),
        json!({"type": "input_audio_buffer.append", "event_id": "e2", "audio": "AAAA"}),
        json!({"type": "input_audio_buffer.commit"}),
        json!({"type": "input_audio_buffer.clear"}),
        json!({"type": "input_audio_buffer.end"}),
        json!({"type": "output_audio_buffer.clear"}),
        user_text("hi"),
        json!({"type": "conversation.item.create", "previous_item_id": "root", "item": {
            "type": "message", "role": "user",
            "content": [{"type": "input_image", "image_url": image, "detail": "low"}]}}),
        json!({"type": "conversation.item.create", "item": {
            "type": "function_call_output", "call_id": "c1", "output": "https://example.com/a"}}),
        json!({"type": "conversation.item.retrieve", "item_id": "i1"}),
        json!({"type": "conversation.item.delete", "item_id": "i1"}),
        json!({"type": "conversation.item.truncate", "item_id": "i1", "content_index": 0,
               "audio_end_ms": 100}),
        json!({"type": "response.create", "response": {
            "instructions": "x", "output_modalities": ["text"], "max_output_tokens": CAP,
            "conversation": "none", "metadata": {"topic": "t"}, "input": [{
                "type": "message", "role": "user",
                "content": [{"type": "input_text", "text": "hi"}]}]}}),
        json!({"type": "response.cancel", "response_id": "r1"}),
    ];
    for frame in &forwarded {
        assert_eq!(refusal::<RealtimeEndpoint>(frame), None, "{frame}");
    }
    let mcp = json!([{"type": "mcp", "server_label": "x", "server_url": "https://example.com"}]);
    let refused = [
        (json!({"type": "session.close"}), "unknown_event_type"),
        (json!({"type": "transcription_session.close"}), "unknown_event_type"),
        (json!({"type": "session.update", "session": {}, "extra": 1}), "unknown_parameter"),
        (json!({"type": "session.update", "session": {"prompt": {"id": "pmpt_1"}}}), "unknown_parameter"),
        (json!({"type": "session.update", "session": {"tools": mcp}}), "unknown_parameter"),
        (json!({"type": "session.update", "session": {"client_secret": {}}}), "unknown_parameter"),
        (json!({"type": "session.update", "session": {"audio": {"output": {"voice": {"id": "voice_1"}}}}}), "unknown_parameter"),
        (json!({"type": "session.update", "session": {"audio": {"input": {"unknown": 1}}}}), "unknown_parameter"),
        (json!({"type": "input_audio_buffer.append", "audio": "AAAA", "extra": 1}), "unknown_parameter"),
        (json!({"type": "conversation.item.create", "item": {"type": "message", "role": "user",
            "content": [{"type": "input_image", "image_url": "https://example.com/a.png"}]}}), "unknown_parameter"),
        (json!({"type": "conversation.item.create", "item": {"type": "mcp_approval_response",
            "approval_request_id": "a", "approve": true}}), "unknown_parameter"),
        (json!({"type": "response.create", "response": {"prompt": {"id": "pmpt_1"}}}), "unknown_parameter"),
        (json!({"type": "response.create", "response": {"tools": mcp}}), "unknown_parameter"),
        (json!({"type": "response.create", "response": {"max_output_tokens": CAP + 1}}), "max_output_tokens_above_limit"),
        (json!({"type": "response.create", "response": {"max_output_tokens": "inf"}}), "max_output_tokens_above_limit"),
    ];
    for (frame, code) in &refused {
        assert_eq!(refusal::<RealtimeEndpoint>(frame).as_deref(), Some(*code), "{frame}");
    }
}

/// User ruling 2026-12-06 (ruling 123): a Gemini Live frame carries exactly one known message
/// whose fields are allowlisted and whose contents and tools pass the generateContent gate; a
/// cached content, a resumption handle, more than one candidate, a `fileData` URI or a tool the
/// gate does not know is refused.
#[test]
fn gemini_live_messages_go_upstream_only_inside_the_allowlist() {
    let forwarded = [
        json!({"setup": {
            "model": "models/gemini-live-2.5-flash",
            "generationConfig": {"maxOutputTokens": CAP, "responseModalities": ["AUDIO"],
                "speechConfig": {"voiceConfig": {"prebuiltVoiceConfig": {"voiceName": "Puck"}}}},
            "systemInstruction": {"parts": [{"text": "see https://example.com"}]},
            "tools": [{"functionDeclarations": [{"name": "f"}]}, {"googleSearch": {}}],
            "realtimeInputConfig": {"automaticActivityDetection": {"disabled": true}},
            "sessionResumption": {}, "contextWindowCompression": {"slidingWindow": {}},
            "inputAudioTranscription": {}, "outputAudioTranscription": {},
        }}),
        json!({"clientContent": {"turns": [{"role": "user", "parts": [{"text": "hi"}]}],
                                 "turnComplete": true}}),
        json!({"realtimeInput": {"audio": {"mimeType": "audio/pcm;rate=16000", "data": "AAAA"}}}),
        json!({"realtimeInput": {"text": "hi"}}),
        json!({"realtimeInput": {"activityStart": {}}}),
        json!({"realtimeInput": {"audioStreamEnd": true}}),
        json!({"toolResponse": {"functionResponses": [
            {"id": "1", "name": "f", "response": {"result": "https://example.com"}}]}}),
    ];
    for frame in &forwarded {
        assert_eq!(refusal::<GeminiLiveEndpoint>(frame), None, "{frame}");
    }
    let file = json!({"fileData": {"fileUri": "gs://bucket/object", "mimeType": "audio/wav"}});
    let refused = [
        (json!({}), "unknown_event_type"),
        (json!({"unknownMessage": {}}), "unknown_event_type"),
        (json!({"setup": {}, "clientContent": {}}), "unknown_event_type"),
        (json!({"setup": {"cachedContent": "cachedContents/abc"}}), "unknown_parameter"),
        (json!({"setup": {"sessionResumption": {"handle": "h"}}}), "unknown_parameter"),
        (json!({"setup": {"generationConfig": {"candidateCount": 2}}}), "unknown_parameter"),
        (json!({"setup": {"tools": [{"retrieval": {"vertexRagStore": {}}}]}}), "unknown_parameter"),
        (json!({"setup": {"systemInstruction": {"parts": [file.clone()]}}}), "unknown_parameter"),
        (json!({"clientContent": {"turns": [{"role": "user", "parts": [file]}]}}), "unknown_parameter"),
        (json!({"realtimeInput": {"mediaChunks": [{"mimeType": "audio/pcm", "data": "AAAA"}]}}), "unknown_parameter"),
        (json!({"realtimeInput": {"audio": {"fileUri": "gs://bucket/object"}}}), "unknown_parameter"),
        (json!({"toolResponse": {"functionResponses": [{"name": "f", "extra": 1}]}}), "unknown_parameter"),
        (json!({"setup": {"generationConfig": {"maxOutputTokens": CAP + 1}}}), "max_output_tokens_above_limit"),
    ];
    for (frame, code) in &refused {
        assert_eq!(refusal::<GeminiLiveEndpoint>(frame).as_deref(), Some(*code), "{frame}");
    }
}

/// User ruling 2026-12-06 (ruling 123): refused frames never reach the upstream, the session stays
/// open, and a refused audio frame counts toward nothing the window bills.
#[tokio::test]
async fn realtime_unknown_client_event_or_session_key_is_refused_unsent() {
    bounded(async {
        let w = open("rt_frame_allowlist").await;
        let mut run = w.start::<RealtimeEndpoint>(cfg(), &[]);
        w.until(run.request, "armed", |r| r.len() == 1).await;
        let before = w.stub().frames().len();
        let mut greedy_audio = super::audio(1);
        greedy_audio["extra"] = json!(1);
        let refused = [
            json!({"type": "session.close"}),
            json!({"type": "session.update", "session": {"tools": [
                {"type": "mcp", "server_label": "x", "server_url": "https://example.com"}]}}),
            greedy_audio,
        ];
        for frame in &refused {
            run.client.send(frame.clone()).await;
            let error = run.client.next().await;
            assert_eq!(error["type"], "error", "{frame}");
            assert_eq!(error["error"]["type"], "invalid_request_error", "{frame}");
        }
        assert_eq!(w.stub().frames().len(), before, "nothing reached the upstream");
        run.client.send(json!({"type": "input_audio_buffer.commit"})).await;
        assert_eq!(
            forwarded_after(&w, before).await["type"],
            "input_audio_buffer.commit",
            "the session stays open"
        );
        run.client.disconnect();
        run.finished().await.unwrap();
        let rows = w.ops(run.request).await;
        assert!(rows[0].settled_as("proven_zero"), "{rows:?}");
        assert_eq!(rows[0].amount, Some(Decimal::ZERO), "the refused audio billed nothing");
        w.close().await;
    })
    .await;
}

/// User ruling 2026-12-06 (ruling 123): a Gemini Live message outside the allowlist or pointing at
/// stored content is refused with an error and never forwarded; the session stays open.
#[tokio::test]
async fn gemini_live_unknown_frame_or_setup_key_is_refused_unsent() {
    bounded(async {
        let w = open("rt_gemini_allowlist").await;
        let mut run = w.start::<GeminiLiveEndpoint>(cfg(), &[]);
        w.until(run.request, "armed", |r| r.len() == 1).await;
        let before = w.stub().frames().len();
        let refused = [
            json!({"unknownMessage": {}}),
            json!({"setup": {"cachedContent": "cachedContents/abc"}}),
            json!({"clientContent": {"turns": [{"role": "user", "parts": [
                {"fileData": {"fileUri": "gs://bucket/object"}}]}]}}),
        ];
        for frame in &refused {
            run.client.send(frame.clone()).await;
            let error = run.client.next().await;
            assert!(error["error"]["code"].is_string(), "{frame}: {error}");
        }
        assert_eq!(w.stub().frames().len(), before, "nothing reached the upstream");
        run.client.send(json!({"realtimeInput": {"text": "hi"}})).await;
        assert_eq!(forwarded_after(&w, before).await["realtimeInput"]["text"], "hi");
        run.client.disconnect();
        run.finished().await.unwrap();
        w.close().await;
    })
    .await;
}

/// The gateway starts responses itself whichever `turn_detection` a `session.update` sets: the
/// beta top level and the GA `audio.input` both go with `create_response = false`.
#[test]
fn a_ga_turn_detection_in_a_session_update_still_leaves_responses_to_the_gateway() {
    let frame = json!({"type": "session.update", "session": {
        "turn_detection": {"type": "server_vad", "create_response": true},
        "audio": {"input": {"turn_detection": {"type": "semantic_vad", "create_response": true}}},
    }});
    let overrides = SessionOverrides {
        can_disable_auto_reply: true,
        ..capped()
    };
    let sent = RealtimeEndpoint::rewrite_client(
        Bytes::from(frame.to_string()),
        ClientFrameKind::SessionUpdate,
        &overrides,
    );
    let sent: Value = serde_json::from_slice(&sent).unwrap();
    assert_eq!(sent["session"]["turn_detection"]["create_response"], false);
    assert_eq!(
        sent["session"]["audio"]["input"]["turn_detection"]["create_response"],
        false
    );
}

#[tokio::test]
async fn unbounded_window_is_refused_under_a_hard_budget() {
    bounded(async {
        let setup = Setup {
            team_policy: Some(policy(
                Some(hard(Money::new(Decimal::from(1_000_000)))),
                None,
            )),
            ..Setup::default()
        };
        let w = World::open("rt_unbounded", setup, MODEL, None).await;
        let mut run = w.start::<RealtimeEndpoint>(cfg(), &[]);
        let error = run.client.next().await;
        assert_eq!(error["error"]["code"], "cost_unbounded");
        let ended = run.finished().await;
        assert!(ended.is_err());
        assert_eq!(
            w.stub().connects.load(Ordering::SeqCst),
            0,
            "nothing was connected"
        );
        w.close().await;
    })
    .await;
}

/// User rulings 2026-12-05 (39, 42) and 2026-12-06: a window whose answered usage cannot be priced
/// (its input token counts overflow) settles at its reservation through the one reservation path,
/// never at 0 and never left to lease recovery.
#[tokio::test]
async fn a_window_whose_usage_cannot_be_priced_settles_at_its_reservation() {
    bounded(async {
        let w = open("rt_unpriceable").await;
        let mut run = w.start::<RealtimeEndpoint>(cfg(), &[]);
        w.until(run.request, "window 0 armed", |r| r.len() == 1)
            .await;
        w.stub().push_json(response_created());
        w.stub().push_json(response_done(json!({
            "total_tokens": u64::MAX, "input_tokens": u64::MAX, "output_tokens": 1,
            "input_token_details": {"text_tokens": u64::MAX, "audio_tokens": 1},
            "output_token_details": {"text_tokens": 1, "audio_tokens": 0},
        })));
        let rows = w
            .until(run.request, "window 0 settled", |r| {
                r.first().is_some_and(|row| row.state == "settled")
            })
            .await;
        let reserved = upper_bound(&w, run.request, 0).await;
        assert!(reserved > Decimal::ZERO, "the window reserved its bound");
        assert_eq!(
            rows[0].amount,
            Some(reserved),
            "settled at the reservation, never at 0"
        );
        assert_eq!(
            rows[0]
                .evidence
                .as_ref()
                .map(|evidence| evidence["settled_by"].clone()),
            Some(json!("unreadable_usage_reserved"))
        );
        run.client.disconnect();
        run.finished().await.unwrap();
        w.close().await;
    })
    .await;
}

#[tokio::test]
async fn connect_failure_settles_the_armed_window_as_not_invoked() {
    bounded(async {
        let w = open("rt_connect_fail").await;
        w.stub().refuse.store(true, Ordering::SeqCst);
        let mut run = w.start::<RealtimeEndpoint>(cfg(), &[]);
        let error = run.client.next().await;
        assert_eq!(error["type"], "error");
        let text = error["error"]["message"].as_str().unwrap();
        assert!(!text.contains("127.0.0.1"), "no internal detail reaches the client: {text}");
        assert!(run.finished().await.is_err());
        let all = sqlx::query_scalar!(
            r#"SELECT count(*) AS "n!" FROM billing_operations WHERE settlement_basis = 'proven_zero'"#
        )
        .fetch_one(w.rig.pg())
        .await
        .unwrap();
        assert_eq!(all, 1, "the armed window settled as not invoked");
        w.close().await;
    })
    .await;
}

/// The client-facing end of a window is the table row, not the endpoint: both endpoints answer
/// the same classification of an unparseable event.
#[test]
fn endpoints_classify_a_binary_upstream_event_as_other() {
    let event = litellm_ports::session::UpstreamEvent::Binary(bytes::Bytes::from_static(b"\x00"));
    assert_eq!(
        RealtimeEndpoint::classify_upstream(&event),
        vec![litellm_app::session::UpstreamEventKind::Other]
    );
    assert_eq!(
        GeminiLiveEndpoint::classify_upstream(&event),
        vec![litellm_app::session::UpstreamEventKind::Other]
    );
}

struct AutoReplyEndpoint;

impl SessionEndpoint for AutoReplyEndpoint {
    const FAMILY: EndpointFamily = RealtimeEndpoint::FAMILY;

    fn model(query: &[(String, String)]) -> Option<&str> {
        RealtimeEndpoint::model(query)
    }

    fn session_overrides(d: &DeploymentRow, query: &[(String, String)]) -> SessionOverrides {
        SessionOverrides {
            can_disable_auto_reply: true,
            ..RealtimeEndpoint::session_overrides(d, query)
        }
    }

    fn session_setup(o: &SessionOverrides) -> Option<Bytes> {
        RealtimeEndpoint::session_setup(o)
    }

    fn classify_client(frame: &[u8]) -> ClientFrameKind {
        RealtimeEndpoint::classify_client(frame)
    }

    fn rewrite_client(frame: Bytes, kind: ClientFrameKind, o: &SessionOverrides) -> Bytes {
        RealtimeEndpoint::rewrite_client(frame, kind, o)
    }

    fn classify_upstream(e: &UpstreamEvent) -> Vec<UpstreamEventKind> {
        RealtimeEndpoint::classify_upstream(e)
    }

    fn create_response() -> Bytes {
        RealtimeEndpoint::create_response()
    }

    fn error_frame(code: &str, message: &str) -> Bytes {
        RealtimeEndpoint::error_frame(code, message)
    }
}

struct ScriptedCheck {
    inspects: bool,
    allow: bool,
    seen: Mutex<Vec<String>>,
}

impl ScriptedCheck {
    fn new(inspects: bool, allow: bool) -> Arc<ScriptedCheck> {
        Arc::new(ScriptedCheck {
            inspects,
            allow,
            seen: Mutex::new(Vec::new()),
        })
    }
}

impl TranscriptionCheck for ScriptedCheck {
    fn inspects<'a>(&'a self, _: &'a TranscriptionCx<'a>) -> BoxFuture<'a, bool> {
        Box::pin(std::future::ready(self.inspects))
    }

    fn allow<'a>(&'a self, _: &'a TranscriptionCx<'a>, transcript: &'a str) -> BoxFuture<'a, bool> {
        self.seen
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push(transcript.to_owned());
        Box::pin(std::future::ready(self.allow))
    }
}

fn committed() -> Value {
    json!({"type": "input_audio_buffer.committed", "item_id": "item_1"})
}

fn transcribed(transcript: Option<&str>) -> Value {
    let mut event = json!({
        "type": "conversation.item.input_audio_transcription.completed",
        "item_id": "item_1",
        "content_index": 0,
    });
    if let Some(text) = transcript {
        event["transcript"] = json!(text);
    }
    event
}

fn response_creates(stub: &StubRealtimeProvider) -> usize {
    stub.frames()
        .iter()
        .filter(|frame| frame["type"] == "response.create")
        .count()
}

async fn settle_events() {
    tokio::time::sleep(Duration::from_millis(300)).await;
}

#[tokio::test]
async fn a_response_waits_for_the_transcription_and_starts_when_the_check_allows_it() {
    bounded(async {
        let w = open("rt_transcript_allow").await;
        let check = ScriptedCheck::new(true, true);
        let mut run = w.start_with::<AutoReplyEndpoint>(check.clone(), cfg(), &[]);
        w.until(run.request, "window 0 armed", |r| r.len() == 1)
            .await;
        w.stub().push_json(committed());
        settle_events().await;
        assert_eq!(
            response_creates(w.stub()),
            0,
            "no response before the transcription"
        );
        w.stub().push_json(transcribed(Some("hello there")));
        for _ in 0..200 {
            if response_creates(w.stub()) == 1 {
                break;
            }
            tokio::time::sleep(Duration::from_millis(25)).await;
        }
        assert_eq!(response_creates(w.stub()), 1);
        assert_eq!(
            *check.seen.lock().unwrap_or_else(PoisonError::into_inner),
            ["hello there"]
        );
        run.client.disconnect();
        run.finished().await.unwrap();
        w.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_refused_or_missing_transcription_never_starts_a_response() {
    bounded(async {
        for (name, transcript, allow) in [
            ("rt_transcript_refused", Some("bad words"), false),
            ("rt_transcript_missing", None, true),
        ] {
            let w = open(name).await;
            let mut run =
                w.start_with::<AutoReplyEndpoint>(ScriptedCheck::new(true, allow), cfg(), &[]);
            w.until(run.request, "window 0 armed", |r| r.len() == 1)
                .await;
            w.stub().push_json(committed());
            w.stub().push_json(transcribed(transcript));
            let mut codes = Vec::new();
            for _ in 0..2 {
                let event = run.client.next().await;
                codes.push(event["error"]["code"].as_str().map(str::to_owned));
            }
            assert!(
                codes.contains(&Some("content_policy_violation".to_owned())),
                "{name}: {codes:?}"
            );
            settle_events().await;
            assert_eq!(response_creates(w.stub()), 0, "{name}");
            run.client.disconnect();
            run.finished().await.unwrap();
            w.close().await;
        }
    })
    .await;
}

#[tokio::test]
async fn without_an_inspecting_check_the_response_starts_at_the_commit() {
    bounded(async {
        let w = open("rt_transcript_none").await;
        let mut run =
            w.start_with::<AutoReplyEndpoint>(ScriptedCheck::new(false, false), cfg(), &[]);
        w.until(run.request, "window 0 armed", |r| r.len() == 1)
            .await;
        w.stub().push_json(committed());
        for _ in 0..200 {
            if response_creates(w.stub()) == 1 {
                break;
            }
            tokio::time::sleep(Duration::from_millis(25)).await;
        }
        assert_eq!(response_creates(w.stub()), 1);
        run.client.disconnect();
        run.finished().await.unwrap();
        w.close().await;
    })
    .await;
}

/// The settlement of window 0 of a session in which one turn of 100 text tokens in and 20 out is
/// answered, and the bound the window was armed at.
async fn first_window(w: &World, run: &mut super::Running) -> (Decimal, Decimal) {
    w.stub().push_json(response_created());
    w.stub().push_json(response_done(text_usage(100, 20)));
    let rows = w
        .until(run.request, "window 0 settled", |r| {
            !r.is_empty() && r[0].settled_as("authoritative")
        })
        .await;
    let bound = sqlx::query_scalar!(
        "SELECT upper_bound FROM billing_operations WHERE request_id = $1 AND part_index = 0",
        litellm_infra_postgres::ids::to_uuid(run.request.ulid())
    )
    .fetch_one(w.rig.pg())
    .await
    .unwrap();
    run.client.disconnect();
    run.finished().await.unwrap();
    (rows[0].amount.unwrap(), bound)
}

#[tokio::test]
async fn a_session_prices_under_the_margin_in_force_when_it_connected() {
    bounded(async {
        let w = open("rt_margin_anchor").await;
        // This session connects before any margin exists.
        let mut early = w.start::<RealtimeEndpoint>(cfg(), &[]);
        w.until(early.request, "window 0 armed", |r| {
            r.len() == 1 && r[0].state == "dispatched"
        })
        .await;
        w.rig
            .publish_price_content(price_content(
                Some((
                    super::stub::STUB_REALTIME,
                    "1",
                    (jiff::Timestamp::now(), None),
                )),
                None,
            ))
            .await;
        let (plain, plain_bound) = first_window(&w, &mut early).await;
        assert!(plain > Decimal::ZERO);
        assert!(plain <= plain_bound);

        // This one connects under the margin: its bound and its settlement carry it.
        let mut late = w.start::<RealtimeEndpoint>(cfg(), &[]);
        w.until(late.request, "window 0 armed", |r| {
            r.len() == 1 && r[0].state == "dispatched"
        })
        .await;
        let (marked, marked_bound) = first_window(&w, &mut late).await;
        assert_eq!(
            marked,
            plain * Decimal::TWO,
            "the first session settled without the margin that started after it connected"
        );
        assert_eq!(marked_bound, plain_bound * Decimal::TWO);
        assert!(marked <= marked_bound);
        w.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_window_on_a_covered_deployment_is_admitted_metered_only() {
    bounded(async {
        let mut w = open("rt_covered").await;
        crate::app::inference::subscription_coverage::cover(&w.rig, w.deployment).await;
        w.rig.publish().await;
        let mut run = w.start::<RealtimeEndpoint>(cfg(), &[]);
        w.until(run.request, "window 0 armed", |r| {
            r.len() == 1 && r[0].state == "dispatched"
        })
        .await;
        let policy = sqlx::query_scalar!(
            r#"SELECT charge_policy FROM billing_operations
               WHERE request_id = $1 AND state = 'dispatched' LIMIT 1"#,
            litellm_infra_postgres::ids::to_uuid(run.request.ulid())
        )
        .fetch_one(w.rig.pg())
        .await
        .unwrap();
        assert_eq!(policy, "metered_only");
        run.client.disconnect();
        run.finished().await.unwrap();
        w.close().await;
    })
    .await;
}

/// The cost of `seconds` of input audio on `model`'s real catalog row.
fn seconds_cost(model: &str, seconds: u64) -> Money {
    let doc = parse_document(EMBEDDED_PRICE_CATALOG).unwrap();
    let entry = doc.entry(model).unwrap();
    let mut usage = Usage::estimated();
    usage
        .service
        .insert(ServiceUnit::AudioInSeconds, Quantity::from_u64(seconds));
    apply(
        &entry.lowered.prices,
        &entry.lowered.adjustments,
        &usage,
        &PricingContext {
            at: jiff::Timestamp::now(),
            explicit_cache: false,
            price_version: PriceVersion {
                catalog: CatalogVersionId::new(Ulid::new()),
                overrides: OverridesRevision(0),
            },
        },
    )
    .unwrap()
    .total
}

/// The reserved upper bound of window `part` of `request`.
async fn upper_bound(w: &World, request: litellm_domain::ids::RequestId, part: i64) -> Decimal {
    sqlx::query_scalar!(
        "SELECT upper_bound FROM billing_operations WHERE request_id = $1 AND part_index = $2",
        litellm_infra_postgres::ids::to_uuid(request.ulid()),
        part
    )
    .fetch_one(w.rig.pg())
    .await
    .unwrap()
}

fn deployment_row(provider: &str) -> DeploymentRow {
    DeploymentRow {
        id: DeploymentId::new(Ulid::new()),
        model_group_id: ModelGroupId::new(Ulid::new()),
        owner_org: None,
        provider: provider.to_owned(),
        endpoint: Endpoint::Url {
            base_url: url::Url::parse("http://127.0.0.1:1/").unwrap(),
        },
        upstream_model: "stt-rt-v5".to_owned(),
        protocol: None,
        weight: 1,
        region: None,
        tags: Vec::new(),
        params: DeploymentParams::default(),
        credential_id: None,
        enabled: true,
        version: 1,
        rpm: None,
        tpm: None,
        ptu_count: None,
        cost_per_ptu_per_hour: None,
        subscription_account: None,

        lar1_type: None,
    }
}

/// `d` as a deployment of the `soniox` provider.
fn as_soniox(d: &DeploymentRow) -> DeploymentRow {
    DeploymentRow {
        provider: "soniox".to_owned(),
        ..d.clone()
    }
}

/// The realtime wire on a deployment the session engine reads as a `soniox` one: the overrides
/// are the realtime endpoint's for a Soniox row, the upstream is the stub.
struct SonioxWire;

impl SessionEndpoint for SonioxWire {
    const FAMILY: EndpointFamily = RealtimeEndpoint::FAMILY;
    const SERVES_TRANSCRIPTION: bool = RealtimeEndpoint::SERVES_TRANSCRIPTION;

    fn model(query: &[(String, String)]) -> Option<&str> {
        RealtimeEndpoint::model(query)
    }

    fn session_overrides(d: &DeploymentRow, query: &[(String, String)]) -> SessionOverrides {
        RealtimeEndpoint::session_overrides(&as_soniox(d), query)
    }

    fn session_setup(o: &SessionOverrides) -> Option<Bytes> {
        RealtimeEndpoint::session_setup(o)
    }

    fn classify_client(frame: &[u8]) -> ClientFrameKind {
        RealtimeEndpoint::classify_client(frame)
    }

    fn rewrite_client(frame: Bytes, kind: ClientFrameKind, o: &SessionOverrides) -> Bytes {
        RealtimeEndpoint::rewrite_client(frame, kind, o)
    }

    fn classify_upstream(e: &UpstreamEvent) -> Vec<UpstreamEventKind> {
        RealtimeEndpoint::classify_upstream(e)
    }

    fn create_response() -> Bytes {
        RealtimeEndpoint::create_response()
    }

    fn error_frame(code: &str, message: &str) -> Bytes {
        RealtimeEndpoint::error_frame(code, message)
    }
}

/// The Gemini Live wire on a deployment read as a `soniox` one.
struct SonioxOnGeminiWire;

impl SessionEndpoint for SonioxOnGeminiWire {
    const FAMILY: EndpointFamily = GeminiLiveEndpoint::FAMILY;

    fn model(query: &[(String, String)]) -> Option<&str> {
        GeminiLiveEndpoint::model(query)
    }

    fn session_overrides(d: &DeploymentRow, query: &[(String, String)]) -> SessionOverrides {
        GeminiLiveEndpoint::session_overrides(&as_soniox(d), query)
    }

    fn session_setup(o: &SessionOverrides) -> Option<Bytes> {
        GeminiLiveEndpoint::session_setup(o)
    }

    fn classify_client(frame: &[u8]) -> ClientFrameKind {
        GeminiLiveEndpoint::classify_client(frame)
    }

    fn rewrite_client(frame: Bytes, kind: ClientFrameKind, o: &SessionOverrides) -> Bytes {
        GeminiLiveEndpoint::rewrite_client(frame, kind, o)
    }

    fn classify_upstream(e: &UpstreamEvent) -> Vec<UpstreamEventKind> {
        GeminiLiveEndpoint::classify_upstream(e)
    }

    fn create_response() -> Bytes {
        GeminiLiveEndpoint::create_response()
    }

    fn error_frame(code: &str, message: &str) -> Bytes {
        GeminiLiveEndpoint::error_frame(code, message)
    }
}

#[test]
fn soniox_session_shape_is_transcription_only_whatever_the_query_says() {
    let soniox = deployment_row("soniox");
    for query in [
        vec![],
        vec![("intent".to_owned(), "conversation".to_owned())],
        vec![("intent".to_owned(), "transcription".to_owned())],
        vec![("intent".to_owned(), String::new())],
    ] {
        assert!(
            RealtimeEndpoint::session_overrides(&soniox, &query).transcription_only,
            "{query:?}"
        );
        assert!(
            GeminiLiveEndpoint::session_overrides(&soniox, &query).transcription_only,
            "{query:?}"
        );
    }
    let openai = deployment_row("openai");
    assert!(!RealtimeEndpoint::session_overrides(&openai, &[]).transcription_only);
    assert!(
        RealtimeEndpoint::session_overrides(
            &openai,
            &[("intent".to_owned(), "transcription".to_owned())]
        )
        .transcription_only
    );
    assert!(!GeminiLiveEndpoint::session_overrides(&openai, &[]).transcription_only);
}

#[test]
fn meta_muse_session_shape_is_transcription_only_whatever_the_query_says() {
    let meta = deployment_row("meta_llama");
    for query in [
        vec![],
        vec![("intent".to_owned(), "conversation".to_owned())],
        vec![("intent".to_owned(), "transcription".to_owned())],
    ] {
        assert!(
            RealtimeEndpoint::session_overrides(&meta, &query).transcription_only,
            "{query:?}"
        );
    }
}

#[tokio::test]
async fn unpriced_transcription_session_is_refused_without_a_hard_budget() {
    bounded(async {
        let w = open("rt_transcription_unpriced").await;
        let mut run = w.start::<RealtimeEndpoint>(cfg(), &[("intent", "transcription")]);
        let error = run.client.next().await;
        assert_eq!(error["error"]["code"], "cost_unbounded");
        assert!(run.finished().await.is_err());
        assert_eq!(
            w.stub().connects.load(Ordering::SeqCst),
            0,
            "nothing was connected"
        );
        w.close().await;
    })
    .await;
}

#[tokio::test]
async fn soniox_session_bound_is_window_seconds_at_the_price_per_second() {
    bounded(async {
        let w = World::open("rt_soniox_shape", Setup::default(), SONIOX_MODEL, Some(CAP)).await;
        let mut run = w.start::<SonioxWire>(cfg(), &[("intent", "conversation")]);
        w.until(run.request, "window 0 armed", |r| r.len() == 1)
            .await;
        let seconds = window_seconds(cfg().limits.max_turn_window);
        let expected = seconds_cost(SONIOX_MODEL, seconds);
        assert!(expected > Money::ZERO);
        assert_eq!(upper_bound(&w, run.request, 0).await, expected.amount());
        w.stub().push_json(json!({
            "type": "conversation.item.input_audio_transcription.completed",
            "item_id": "i0", "transcript": "hello",
            "usage": {"type": "duration", "seconds": 2},
        }));
        let rows = w
            .until(run.request, "the completion ended window 0", |r| {
                r.len() == 2 && r[0].settled_as("authoritative") && r[1].state == "dispatched"
            })
            .await;
        assert_eq!(rows[0].amount, Some(seconds_cost(SONIOX_MODEL, 2).amount()));
        assert!(
            w.stub()
                .frames()
                .iter()
                .all(|frame| frame["type"] != "session.update"),
            "a transcription-only session gets no conversation setup"
        );
        run.client.disconnect();
        run.finished().await.unwrap();
        w.close().await;
    })
    .await;
}

#[tokio::test]
async fn transcription_only_provider_is_refused_on_a_wire_without_transcription_events() {
    bounded(async {
        let w = World::open(
            "rt_soniox_gemini",
            Setup::default(),
            SONIOX_MODEL,
            Some(CAP),
        )
        .await;
        let mut run = w.start::<SonioxOnGeminiWire>(cfg(), &[]);
        let ended = run.finished().await;
        assert!(
            matches!(ended, Err(AppError::InvalidRequest { .. })),
            "{ended:?}"
        );
        assert_eq!(w.stub().connects.load(Ordering::SeqCst), 0);
        assert!(w.ops(run.request).await.is_empty(), "nothing was admitted");
        w.close().await;
    })
    .await;
}

#[tokio::test]
async fn client_disconnect_settles_transcription_window_on_wall_clock_seconds() {
    bounded(async {
        let w = World::open("rt_wall_clock", Setup::default(), SONIOX_MODEL, Some(CAP)).await;
        let started = tokio::time::Instant::now();
        let mut run = w.start::<SonioxWire>(cfg(), &[]);
        w.until(run.request, "window 0 armed", |r| r.len() == 1)
            .await;
        run.client.send(super::audio(1)).await;
        let deadline = tokio::time::Instant::now() + Duration::from_secs(20);
        while !w
            .stub()
            .frames()
            .iter()
            .any(|frame| frame["type"] == "input_audio_buffer.append")
        {
            assert!(
                tokio::time::Instant::now() < deadline,
                "the audio went upstream"
            );
            tokio::time::sleep(Duration::from_millis(25)).await;
        }
        run.client.disconnect();
        run.finished().await.unwrap();
        let open_seconds = window_seconds(started.elapsed());
        let rows = w.ops(run.request).await;
        assert!(rows[0].settled_as("contract_estimated"), "{rows:?}");
        assert_eq!(
            rows[0].evidence.clone().unwrap()["finding"],
            "wall_clock_seconds"
        );
        let amount = rows[0].amount.unwrap();
        assert!(
            (1..=open_seconds).any(|k| seconds_cost(SONIOX_MODEL, k).amount() == amount),
            "{amount} is a whole number of the {open_seconds} seconds the window was open"
        );
        assert!(amount <= upper_bound(&w, run.request, 0).await);
        assert!(w.stub().closed.load(Ordering::SeqCst));
        w.close().await;
    })
    .await;
}

#[tokio::test]
async fn uncapped_conversation_window_is_refused_without_a_hard_budget() {
    bounded(async {
        let w = World::open("rt_uncapped_no_budget", Setup::default(), MODEL, None).await;
        let mut run = w.start::<RealtimeEndpoint>(cfg(), &[]);
        let error = run.client.next().await;
        assert_eq!(error["error"]["code"], "cost_unbounded");
        assert!(run.finished().await.is_err());
        assert_eq!(
            w.stub().connects.load(Ordering::SeqCst),
            0,
            "nothing was connected"
        );
        w.close().await;
    })
    .await;
}

#[test]
fn conversation_window_without_usage_is_estimated_on_audio_tokens_not_seconds() {
    let conversation = TurnObservation {
        audio_in_seconds: 2,
        audio_in_tokens: 40,
        ..TurnObservation::default()
    };
    let metered = RealtimeEndpoint::turn_meter(&conversation);
    assert_eq!(metered.usage.audio_in, 40);
    assert!(
        !metered
            .usage
            .service
            .contains_key(&ServiceUnit::AudioInSeconds)
    );
    let by_the_second = TurnObservation {
        bills_audio_seconds: true,
        ..conversation
    };
    let metered = RealtimeEndpoint::turn_meter(&by_the_second);
    assert_eq!(metered.usage.audio_in, 0);
    assert_eq!(
        metered
            .usage
            .service
            .get(&ServiceUnit::AudioInSeconds)
            .map(|seconds| seconds.value()),
        Some(Decimal::from(2))
    );
}

#[tokio::test]
async fn expired_conversation_window_without_usage_settles_priced_on_audio_tokens() {
    bounded(async {
        let w = open("rt_window_audio_tokens").await;
        let mut config = cfg();
        config.limits.max_turn_window = Duration::from_millis(300);
        let mut run = w.start::<RealtimeEndpoint>(config, &[]);
        w.until(run.request, "window 0 armed", |r| r.len() == 1)
            .await;
        run.client.send(super::audio(1)).await;
        let rows = w
            .until(run.request, "window 0 expired and settled", |r| {
                r.len() >= 2 && r[0].state == "settled"
            })
            .await;
        assert!(rows[0].settled_as("contract_estimated"), "{rows:?}");
        let seconds = 48_000_u64.div_ceil(config.audio_bytes_per_second);
        let mut estimated = Usage::estimated();
        estimated.audio_in = seconds * config.audio_tokens_per_second;
        let doc = parse_document(EMBEDDED_PRICE_CATALOG).unwrap();
        let entry = doc.entry(MODEL).unwrap();
        let expected = apply(
            &entry.lowered.prices,
            &entry.lowered.adjustments,
            &estimated,
            &PricingContext {
                at: jiff::Timestamp::now(),
                explicit_cache: false,
                price_version: PriceVersion {
                    catalog: CatalogVersionId::new(Ulid::new()),
                    overrides: OverridesRevision(0),
                },
            },
        )
        .unwrap();
        assert!(
            expected.price_missing.is_empty(),
            "the estimate is fully priced"
        );
        assert!(expected.total > Money::ZERO);
        assert_eq!(rows[0].amount, Some(expected.total.amount()));
        run.client.disconnect();
        run.finished().await.unwrap();
        w.close().await;
    })
    .await;
}

/// A provider that sends audio of its own before a text turn (Nova Sonic's trigger audio)
/// declares it: every window's bound reserves it, and a window whose client started a response
/// before sending any audio, and that expired without usage, settles it as input audio.
#[tokio::test]
async fn provider_injected_audio_is_reserved_and_settled_for_a_text_turn_without_usage() {
    bounded(async {
        const INJECTED: u64 = 4;
        let w = open("rt_injected_audio").await;
        w.stub()
            .injected_audio_seconds
            .store(INJECTED, Ordering::SeqCst);
        let mut config = cfg();
        config.limits.max_turn_window = Duration::from_secs(1);
        let mut run = w.start::<RealtimeEndpoint>(config, &[]);
        w.until(run.request, "window 0 armed", |r| r.len() == 1)
            .await;
        let reserved = upper_bound(&w, run.request, 0).await;
        assert_eq!(reserved, window_bound(&config, false, INJECTED).amount());
        assert!(reserved > window_bound(&config, false, 0).amount());
        run.client.send(user_text("hi")).await;
        run.client.send(json!({"type": "response.create"})).await;
        let rows = w
            .until(run.request, "window 0 expired and settled", |r| {
                r.len() >= 2 && r[0].state == "settled"
            })
            .await;
        assert!(rows[0].settled_as("contract_estimated"), "{rows:?}");
        let mut estimated = Usage::estimated();
        estimated.audio_in = INJECTED * config.audio_tokens_per_second;
        let doc = parse_document(EMBEDDED_PRICE_CATALOG).unwrap();
        let entry = doc.entry(MODEL).unwrap();
        let expected = apply(
            &entry.lowered.prices,
            &entry.lowered.adjustments,
            &estimated,
            &PricingContext {
                at: jiff::Timestamp::now(),
                explicit_cache: false,
                price_version: PriceVersion {
                    catalog: CatalogVersionId::new(Ulid::new()),
                    overrides: OverridesRevision(0),
                },
            },
        )
        .unwrap();
        assert!(expected.total > Money::ZERO);
        assert_eq!(rows[0].amount, Some(expected.total.amount()));
        assert_eq!(
            upper_bound(&w, run.request, 1).await,
            reserved,
            "the next window reserves the injected audio again"
        );
        run.client.disconnect();
        run.finished().await.unwrap();
        w.close().await;
    })
    .await;
}
