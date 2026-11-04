//! What the pipeline records on `Metrics` for a call (plan Task 28; design §8.9): one request per
//! call whatever its attempts, with the tokens, spend and durations of what was served.
//!
//! D2 exception (plan E-T21-1 ruling): the upstream is the typed `StubChat` of `rig`; its usage
//! numbers only drive this repository's counting.

use std::sync::atomic::Ordering;

use litellm_domain::usage::Usage;
use rust_decimal::prelude::ToPrimitive;

use std::time::Duration;

use litellm_domain::admission::models::ModelGroupKind;
use litellm_domain::router::affinity::AffinityMode;
use litellm_domain::router::policy::AffinityPolicy;
use serde_json::json;

use super::rig::{Rig, STUB, Scripted, chat, closed_base, delta};
use super::stream::{all_frames, body_of, quick, streamed, stubbed};
use super::success::PRICED_MODEL;
use super::success::expected_cost;
use crate::app::admission::e2e::Setup;
use crate::support::bounded;

/// The value of the series of the rendered registry that starts with `series`.
pub(super) fn value_of(text: &str, series: &str) -> f64 {
    text.lines()
        .find_map(|line| line.strip_prefix(series))
        .and_then(|rest| rest.trim().parse().ok())
        .unwrap_or_else(|| panic!("no series {series} in:\n{text}"))
}

/// Whether the rendered registry has a series that starts with `series`.
pub(super) fn has_series(text: &str, series: &str) -> bool {
    text.lines().any(|line| line.starts_with(series))
}

/// The input tokens the pipeline counts of `usage`.
pub(super) fn input_of(usage: &Usage) -> f64 {
    (usage.input_uncached + usage.cache_read)
        .to_f64()
        .unwrap_or(f64::NAN)
}

/// The output tokens the pipeline counts of `usage`.
pub(super) fn output_of(usage: &Usage) -> f64 {
    (usage.output_text + usage.output_reasoning)
        .to_f64()
        .unwrap_or(f64::NAN)
}

pub(super) fn close(left: f64, right: f64) -> bool {
    (left - right).abs() <= 1e-9 * left.abs().max(right.abs()).max(1e-12)
}

/// The labels of a request series of `group` served by the chat stub (`org` is `global` for the
/// rig's global groups).
pub(super) fn group_labels(group: &str) -> String {
    format!(r#"model_group="{group}",org="global",protocol="chat",provider="stubchat""#)
}

/// The `litellm_tokens_total` series of one direction.
pub(super) fn tokens_series(
    direction: &str,
    group: &str,
    protocol: &str,
    provider: &str,
) -> String {
    format!(
        r#"litellm_tokens_total{{direction="{direction}",model_group="{group}",protocol="{protocol}",provider="{provider}"}}"#
    )
}

/// The labels of a series that carries no `org` or `status_class`.
pub(super) fn series_labels(group: &str) -> String {
    format!(r#"{{model_group="{group}",protocol="chat",provider="stubchat"}}"#)
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn a_served_call_counts_one_request_with_its_tokens_spend_and_durations() {
    bounded(async {
        let mut rig = Rig::open("met_ok", Setup::default()).await;
        stubbed(&mut rig, "metered").await;
        let request_id = {
            let inbound = rig.inbound(chat("metered"), &[]);
            let id = inbound.request_id;
            rig.pipeline::<litellm_app::inference::ChatEndpoint>()
                .run(inbound)
                .await
                .unwrap();
            id
        };
        let usage = rig.stub.usage.clone();
        let text = rig.metrics.render();
        let group = group_labels("metered");
        let series = series_labels("metered");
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
        let sent = value_of(
            &text,
            &tokens_series("input", "metered", "chat", "stubchat"),
        );
        assert_eq!(sent, input_of(&usage), "{text}");
        let produced = value_of(
            &text,
            &tokens_series("output", "metered", "chat", "stubchat"),
        );
        assert_eq!(produced, output_of(&usage), "{text}");
        let cost = expected_cost(&rig).amount().to_f64().unwrap();
        assert!(cost > 0.0);
        assert!(
            close(
                value_of(&text, &format!("litellm_spend_total{series}")),
                cost
            ),
            "{text}"
        );
        for histogram in [
            "litellm_request_duration_seconds",
            "litellm_upstream_duration_seconds",
            "litellm_gateway_overhead_seconds",
        ] {
            assert_eq!(
                value_of(&text, &format!("{histogram}_count{series}")),
                1.0,
                "{histogram}: {text}"
            );
        }
        assert!(!has_series(&text, "litellm_ttft_seconds_count{"), "{text}");
        assert!(!text.contains(&request_id.to_string()), "{text}");
        rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn a_stream_adds_its_first_token_time_and_counts_once() {
    bounded(async {
        let mut rig = Rig::open("met_stream", Setup::default()).await;
        stubbed(&mut rig, "metered").await;
        let response = rig.call(streamed("metered"), &[]).await.unwrap();
        all_frames(body_of(response)).await;
        let text = rig.metrics.render();
        let group = group_labels("metered");
        let series = series_labels("metered");
        assert_eq!(
            value_of(
                &text,
                &format!("litellm_requests_total{{{group},status_class=\"2xx\"}}")
            ),
            1.0,
            "{text}"
        );
        for histogram in [
            "litellm_ttft_seconds",
            "litellm_upstream_duration_seconds",
            "litellm_request_duration_seconds",
        ] {
            assert_eq!(
                value_of(&text, &format!("{histogram}_count{series}")),
                1.0,
                "{histogram}: {text}"
            );
        }
        let cost = expected_cost(&rig).amount().to_f64().unwrap();
        assert!(
            close(
                value_of(&text, &format!("litellm_spend_total{series}")),
                cost
            ),
            "{text}"
        );
        assert_eq!(rig.stub.calls.load(Ordering::SeqCst), 1);
        rig.close().await;
    })
    .await;
}

/// The rendered registry once it holds a series that starts with `series`; the stream tasks
/// record their request after the client's stream has ended.
pub(super) async fn wait_for_series(rig: &Rig, series: &str) -> String {
    for _ in 0..200 {
        let text = rig.metrics.render();
        if has_series(&text, series) {
            return text;
        }
        tokio::time::sleep(Duration::from_millis(25)).await;
    }
    rig.metrics.render()
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn a_client_that_leaves_a_stream_is_cancelled_not_failed() {
    bounded(async {
        let mut rig = Rig::open("met_stream_left", Setup::default()).await;
        stubbed(&mut rig, "metered").await;
        rig.stub.scripts.lock().unwrap().push_back(vec![
            delta(json!({"role": "assistant", "content": ""})),
            delta(json!({"content": "Hello world"})),
            Scripted::Stall,
        ]);
        let inbound = rig.inbound(streamed("metered"), &[]);
        let cancel = inbound.cancel.clone();
        let response = rig.pipe.run(inbound).await.unwrap();
        let body = body_of(response);
        cancel.cancel();
        all_frames(body).await;
        let group = group_labels("metered");
        let text = wait_for_series(
            &rig,
            &format!("litellm_requests_total{{{group},status_class=\"cancelled\"}}"),
        )
        .await;
        assert_eq!(
            value_of(
                &text,
                &format!("litellm_requests_total{{{group},status_class=\"cancelled\"}}")
            ),
            1.0,
            "{text}"
        );
        assert!(
            !has_series(&text, "litellm_request_failures_total{"),
            "{text}"
        );
        assert!(!text.contains("status_class=\"4xx\""), "{text}");
        rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn a_client_that_leaves_before_dispatch_is_cancelled_not_failed() {
    bounded(async {
        let mut rig = Rig::open("met_plain_left", Setup::default()).await;
        stubbed(&mut rig, "metered").await;
        let inbound = rig.inbound(chat("metered"), &[]);
        inbound.cancel.cancel();
        let outcome = rig.pipe.run(inbound).await;
        assert!(
            matches!(outcome, Err(litellm_app::error::AppError::Cancelled)),
            "{outcome:?}"
        );
        let text = rig.metrics.render();
        let labels = r#"model_group="metered",org="global",protocol="chat",provider="none""#;
        assert_eq!(
            value_of(
                &text,
                &format!("litellm_requests_total{{{labels},status_class=\"cancelled\"}}")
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
async fn affinity_decisions_are_counted_as_hits_and_misses() {
    bounded(async {
        let mut rig = Rig::open("met_affinity", Setup::default()).await;
        let group = rig
            .group(
                "affine",
                ModelGroupKind::Exact,
                quick(|routing| {
                    routing.affinity = Some(AffinityPolicy {
                        mode: AffinityMode::Key,
                        ttl_s: 60.try_into().unwrap(),
                        prefix_messages: 1.try_into().unwrap(),
                    });
                }),
            )
            .await;
        rig.deployment(group, STUB, closed_base(), PRICED_MODEL)
            .await;
        rig.publish().await;
        rig.call(chat("affine"), &[]).await.unwrap();
        let first = rig.metrics.render();
        let series = series_labels("affine");
        assert_eq!(
            value_of(&first, &format!("litellm_affinity_misses_total{series}")),
            1.0,
            "{first}"
        );
        assert!(
            !has_series(&first, "litellm_affinity_hits_total{"),
            "{first}"
        );
        rig.call(chat("affine"), &[]).await.unwrap();
        let second = rig.metrics.render();
        assert_eq!(
            value_of(&second, &format!("litellm_affinity_hits_total{series}")),
            1.0,
            "{second}"
        );
        assert_eq!(
            value_of(&second, &format!("litellm_affinity_misses_total{series}")),
            1.0,
            "{second}"
        );
        rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn a_cache_hit_is_counted_under_the_provider_of_its_cache_lookup() {
    bounded(async {
        let mut rig = Rig::open("met_cache_labels", Setup::default()).await;
        stubbed(&mut rig, "cached").await;
        rig.call(chat("cached"), &[]).await.unwrap();
        rig.cache_reuse
            .store(true, std::sync::atomic::Ordering::SeqCst);
        rig.call(chat("cached"), &[]).await.unwrap();
        let text = rig.metrics.render();
        let series = series_labels("cached");
        assert_eq!(
            value_of(&text, &format!("litellm_cache_hits_total{series}")),
            1.0,
            "{text}"
        );
        assert_eq!(
            value_of(
                &text,
                &format!(
                    "litellm_requests_total{{{},status_class=\"2xx\"}}",
                    group_labels("cached")
                )
            ),
            2.0,
            "both calls are requests of the provider the cache entry names: {text}"
        );
        assert!(
            !text.contains(r#"model_group="cached",org="global",protocol="chat",provider="none""#),
            "{text}"
        );
        rig.close().await;
    })
    .await;
}
