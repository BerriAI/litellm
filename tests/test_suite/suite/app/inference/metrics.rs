//! What the pipeline records on `Metrics` for a call (plan Task 28; design §8.9): one request per
//! call whatever its attempts, with the tokens, spend and durations of what was served.
//!
//! D2 exception (plan E-T21-1 ruling): the upstream is the typed `StubChat` of `rig`; its usage
//! numbers only drive this repository's counting.

use std::sync::atomic::Ordering;

use litellm_domain::usage::Usage;
use rust_decimal::prelude::ToPrimitive;

use std::time::Duration;

use litellm_domain::admission::models::{ModelGroupKind, UnknownModelPolicy, WildcardPolicy};
use litellm_domain::router::affinity::AffinityMode;
use litellm_domain::router::policy::AffinityPolicy;
use litellm_infra_telemetry::mapping::PrometheusConfig;
use serde_json::json;

use super::rig::{Rig, STUB, Scripted, chat, closed_base, default_script, delta};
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
    format!(
        r#"endpoint_family="chat",model_group="{group}",org="global",protocol="chat",provider="stubchat""#
    )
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

/// The labels of a `litellm_request_duration_seconds` series: the group labels and the endpoint
/// family.
pub(super) fn request_series_labels(group: &str) -> String {
    format!(
        r#"{{endpoint_family="chat",model_group="{group}",protocol="chat",provider="stubchat"}}"#
    )
}

#[tokio::test]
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
        assert_eq!(
            value_of(
                &text,
                &format!(
                    "litellm_request_duration_seconds_count{}",
                    request_series_labels("metered")
                )
            ),
            1.0,
            "{text}"
        );
        for histogram in [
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
        assert_eq!(
            value_of(
                &text,
                &format!(
                    "litellm_request_duration_seconds_count{}",
                    request_series_labels("metered")
                )
            ),
            1.0,
            "{text}"
        );
        for histogram in ["litellm_ttft_seconds", "litellm_upstream_duration_seconds"] {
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
        let labels =
            r#"endpoint_family="chat",model_group="metered",org="global",protocol="chat",provider="none""#;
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

fn capped(model: &str) -> serde_json::Value {
    json!({"model": model, "max_tokens": 16, "messages": [{"role": "user", "content": "hi"}]})
}

fn server_failure() -> litellm_ports::provider::UpstreamError {
    litellm_ports::provider::UpstreamError {
        class: litellm_domain::router::UpstreamErrorClass::Server,
        status: Some(500),
        provider_code: None,
        retry_after: None,
        sent: true,
    }
}

fn sum_of(text: &str, name: &str) -> f64 {
    text.lines()
        .filter(|line| line.starts_with(&format!("{name}{{")))
        .filter_map(|line| line.rsplit(' ').next()?.parse::<f64>().ok())
        .sum()
}

#[tokio::test]
async fn deployment_counters_and_latency_per_output_token_follow_attempt_settlement() {
    bounded(async {
        let mut rig = Rig::open("met_attempts", Setup::default()).await;
        let group = rig
            .group("attempted", ModelGroupKind::Exact, quick(|_| {}))
            .await;
        for _ in 0..2 {
            rig.deployment(group, STUB, closed_base(), PRICED_MODEL)
                .await;
        }
        rig.publish().await;
        let body = json!({"model": "attempted", "messages": [{"role": "user", "content": "hi"}],
                          "litellm": {"num_retries": 0, "disable_fallbacks": true}});
        *rig.stub.fail.lock().unwrap() = Some(server_failure());
        let failed = rig.call(body.clone(), &[]).await;
        assert!(
            matches!(failed, Err(litellm_app::error::AppError::Upstream(_))),
            "{failed:?}"
        );
        *rig.stub.fail.lock().unwrap() = None;
        rig.call(body, &[]).await.unwrap();
        let text = rig.metrics.render();
        assert_eq!(
            sum_of(&text, "litellm_deployment_failure_responses_total"),
            1.0,
            "{text}"
        );
        assert_eq!(
            sum_of(&text, "litellm_deployment_success_responses_total"),
            1.0,
            "{text}"
        );
        assert_eq!(
            sum_of(&text, "litellm_deployment_total_requests_total"),
            2.0,
            "{text}"
        );
        assert_eq!(
            sum_of(
                &text,
                "litellm_deployment_latency_per_output_token_seconds_count"
            ),
            1.0,
            "only the served call has output tokens: {text}"
        );
        assert_eq!(
            value_of(
                &text,
                r#"litellm_upstream_failures_total{model_group="attempted",provider="stubchat",status_class="5xx"}"#
            ),
            1.0,
            "{text}"
        );
        rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_fallback_that_serves_or_fails_is_counted_once() {
    bounded(async {
        let mut rig = Rig::open("met_fallback", Setup::default()).await;
        let served_backup = rig
            .group("served_backup", ModelGroupKind::Exact, quick(|_| {}))
            .await;
        rig.deployment(served_backup, STUB, closed_base(), PRICED_MODEL)
            .await;
        let dead_backup = rig
            .group("dead_backup", ModelGroupKind::Exact, quick(|_| {}))
            .await;
        rig.deployment(
            dead_backup,
            "mistral",
            closed_base(),
            "mistral-small-latest",
        )
        .await;
        for (name, backup) in [("recovers", served_backup), ("gives_up", dead_backup)] {
            let group = rig
                .group(
                    name,
                    ModelGroupKind::Exact,
                    quick(|routing| routing.fallbacks.generic = vec![backup]),
                )
                .await;
            rig.deployment(group, "mistral", closed_base(), "mistral-small-latest")
                .await;
        }
        rig.publish().await;
        let call = |model: &str| {
            json!({"model": model, "messages": [{"role": "user", "content": "hi"}],
                   "litellm": {"num_retries": 0}})
        };
        rig.call(call("recovers"), &[]).await.unwrap();
        let text = rig.metrics.render();
        assert_eq!(
            value_of(&text, "litellm_deployment_successful_fallbacks_total "),
            1.0,
            "{text}"
        );
        assert_eq!(
            value_of(&text, "litellm_deployment_failed_fallbacks_total "),
            0.0,
            "{text}"
        );
        assert!(rig.call(call("gives_up"), &[]).await.is_err());
        let text = rig.metrics.render();
        assert_eq!(
            value_of(&text, "litellm_deployment_failed_fallbacks_total "),
            1.0,
            "{text}"
        );
        assert_eq!(
            value_of(&text, "litellm_deployment_successful_fallbacks_total "),
            1.0,
            "{text}"
        );
        rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn zero_cost_counter_excludes_cache_hits() {
    bounded(async {
        let mut rig = Rig::open("met_zero_cost", Setup::default()).await;
        let priced = rig
            .group("priced", ModelGroupKind::Exact, quick(|_| {}))
            .await;
        rig.deployment(priced, STUB, closed_base(), PRICED_MODEL)
            .await;
        let unpriced = rig
            .wildcard(
                "any/*",
                WildcardPolicy {
                    unknown_model_policy: UnknownModelPolicy::AllowUnpriced,
                    ..WildcardPolicy::default()
                },
            )
            .await;
        rig.deployment(unpriced, STUB, closed_base(), "{capture}")
            .await;
        rig.publish().await;
        rig.call(chat("priced"), &[]).await.unwrap();
        assert!(
            !has_series(&rig.metrics.render(), "litellm_zero_cost_requests_total"),
            "a priced call is not zero cost"
        );
        rig.call(capped("any/model-nobody-prices"), &[])
            .await
            .unwrap();
        let series = r#"litellm_zero_cost_requests_total{provider="stubchat"}"#;
        assert_eq!(value_of(&rig.metrics.render(), series), 1.0);
        rig.cache_reuse
            .store(true, std::sync::atomic::Ordering::SeqCst);
        rig.call(capped("any/model-nobody-prices"), &[])
            .await
            .unwrap();
        let text = rig.metrics.render();
        assert_eq!(
            sum_of(&text, "litellm_cache_hits_total"),
            1.0,
            "the second call was a cache hit: {text}"
        );
        assert_eq!(value_of(&text, series), 1.0, "{text}");
        rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_rate_limit_refusal_is_counted_by_scope_type_and_shape() {
    bounded(async {
        let mut rig = Rig::open(
            "met_ratelimit",
            Setup {
                team_policy: Some(crate::app::admission::e2e::policy(
                    None,
                    Some(crate::app::admission::e2e::rates(Some(1), None, None)),
                )),
                ..Setup::default()
            },
        )
        .await;
        stubbed(&mut rig, "limited").await;
        rig.call(chat("limited"), &[]).await.unwrap();
        let refused = rig.call(chat("limited"), &[]).await;
        let Err(litellm_app::error::AppError::Admission(
            litellm_app::admission::AdmissionFailure::RateLimited(rejection),
        )) = refused
        else {
            panic!("expected a rate limit refusal: {refused:?}");
        };
        let text = rig.metrics.render();
        let series = format!(
            r#"litellm_ratelimit_rejections_total{{scope_type="{}",shape="call"}}"#,
            rejection.scope.kind.as_str()
        );
        assert_eq!(value_of(&text, &series), 1.0, "{text}");
        assert_eq!(
            sum_of(&text, "litellm_ratelimit_rejections_total"),
            1.0,
            "{text}"
        );
        rig.close().await;
    })
    .await;
}

async fn open_tenant_rig(case: &str, whitelist_caller: bool) -> Rig {
    let prometheus = PrometheusConfig::new(
        &["team".to_owned(), "user".to_owned(), "end_user".to_owned()],
        100,
        &std::collections::BTreeMap::new(),
    )
    .unwrap();
    Rig::open_configured(
        case,
        Setup::default(),
        false,
        Vec::new(),
        Duration::from_secs(30),
        |_| {},
        &prometheus,
        whitelist_caller,
    )
    .await
}

fn forged_end_user(model: &str) -> serde_json::Value {
    json!({"model": model, "user": "forged-end-user",
           "messages": [{"role": "user", "content": "hi"}]})
}

#[tokio::test]
async fn a_whitelisted_callers_team_and_user_label_the_request_counters_but_not_the_end_user() {
    bounded(async {
        let mut rig = open_tenant_rig("met_tenant", true).await;
        stubbed(&mut rig, "metered").await;
        rig.call(forged_end_user("metered"), &[]).await.unwrap();
        let text = rig.metrics.render();
        let series = format!(
            r#"litellm_requests_total{{end_user="none",{},status_class="2xx",team="{}",user="{}"}}"#,
            group_labels("metered"),
            rig.stack.fx.team,
            rig.stack.fx.owner
        );
        assert_eq!(value_of(&text, &series), 1.0, "{text}");
        assert!(!text.contains("forged-end-user"), "{text}");
        rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_caller_outside_the_whitelist_gets_org_private_tenant_labels() {
    bounded(async {
        let mut rig = open_tenant_rig("met_tenant_private", false).await;
        stubbed(&mut rig, "metered").await;
        rig.call(forged_end_user("metered"), &[]).await.unwrap();
        let text = rig.metrics.render();
        let series = format!(
            r#"litellm_requests_total{{end_user="org_private",{},status_class="2xx",team="org_private",user="org_private"}}"#,
            group_labels("metered")
        );
        assert_eq!(value_of(&text, &series), 1.0, "{text}");
        assert!(!text.contains(&rig.stack.fx.team.to_string()), "{text}");
        assert!(!text.contains("forged-end-user"), "{text}");
        rig.close().await;
    })
    .await;
}

const REQUEST_FAMILIES: [&str; 3] = [
    "litellm_requests_total",
    "litellm_tokens_total",
    "litellm_spend_total",
];

fn series_keys(text: &str) -> std::collections::BTreeSet<String> {
    text.lines()
        .filter(|line| {
            REQUEST_FAMILIES
                .iter()
                .any(|name| line.starts_with(&format!("{name}{{")))
        })
        .filter_map(|line| line.rsplit_once(' ').map(|(key, _)| key.to_owned()))
        .collect()
}

/// The rendered registry once the families named `name` sum to at least `want`; the stream
/// tasks record after the client's stream has ended.
async fn wait_for_sum(rig: &Rig, name: &str, want: f64) -> String {
    for _ in 0..200 {
        let text = rig.metrics.render();
        if sum_of(&text, name) >= want {
            return text;
        }
        tokio::time::sleep(Duration::from_millis(25)).await;
    }
    rig.metrics.render()
}

#[tokio::test]
async fn a_stream_and_a_plain_call_carry_the_same_tenant_labels() {
    bounded(async {
        for (case, whitelisted) in [
            ("met_tenant_same_listed", true),
            ("met_tenant_same_private", false),
        ] {
            let mut rig = open_tenant_rig(case, whitelisted).await;
            stubbed(&mut rig, "metered").await;
            rig.call(forged_end_user("metered"), &[]).await.unwrap();
            let plain = series_keys(&rig.metrics.render());
            let mut streaming = streamed("metered");
            streaming["user"] = json!("forged-end-user");
            all_frames(body_of(rig.call(streaming, &[]).await.unwrap())).await;
            let text = wait_for_sum(&rig, "litellm_requests_total", 2.0).await;
            assert_eq!(
                sum_of(&text, "litellm_requests_total"),
                2.0,
                "{whitelisted}: {text}"
            );
            assert_eq!(series_keys(&text), plain, "{whitelisted}: {text}");
            let team = if whitelisted {
                rig.stack.fx.team.to_string()
            } else {
                "org_private".to_owned()
            };
            assert!(
                text.contains(&format!(r#"team="{team}""#)),
                "{whitelisted}: {text}"
            );
            assert!(!text.contains("forged-end-user"), "{whitelisted}: {text}");
            rig.close().await;
        }
    })
    .await;
}

#[tokio::test]
async fn the_extra_token_directions_count_for_plain_calls_and_streams() {
    bounded(async {
        let mut rig = Rig::open("met_directions", Setup::default()).await;
        let usage = Usage {
            input_uncached: 10,
            cache_read: 4,
            cache_write_5m: 3,
            output_text: 20,
            output_reasoning: 5,
            ..Usage::default()
        };
        *rig.stub.reported.lock().unwrap() = Some(usage.clone());
        for name in ["plain_dir", "stream_dir"] {
            let group = rig.group(name, ModelGroupKind::Exact, quick(|_| {})).await;
            rig.deployment(group, STUB, closed_base(), PRICED_MODEL)
                .await;
        }
        rig.publish().await;
        rig.stub
            .scripts
            .lock()
            .unwrap()
            .push_back(default_script(&usage));
        rig.call(chat("plain_dir"), &[]).await.unwrap();
        all_frames(body_of(
            rig.call(streamed("stream_dir"), &[]).await.unwrap(),
        ))
        .await;
        let text = wait_for_sum(&rig, "litellm_requests_total", 2.0).await;
        for group in ["plain_dir", "stream_dir"] {
            for (direction, expected) in [
                ("input", 14.0),
                ("output", 25.0),
                ("cache_read", 4.0),
                ("cache_write", 3.0),
                ("reasoning", 5.0),
            ] {
                assert_eq!(
                    value_of(&text, &tokens_series(direction, group, "chat", "stubchat")),
                    expected,
                    "{group} {direction}: {text}"
                );
            }
            for direction in ["audio_in", "audio_out"] {
                assert!(
                    !has_series(&text, &tokens_series(direction, group, "chat", "stubchat")),
                    "{group} {direction}: {text}"
                );
            }
        }
        rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_stream_counts_latency_zero_cost_and_media_units_like_a_plain_call() {
    bounded(async {
        let mut rig = Rig::open("met_stream_service", Setup::default()).await;
        let priced = rig
            .group("priced", ModelGroupKind::Exact, quick(|_| {}))
            .await;
        rig.deployment(priced, STUB, closed_base(), PRICED_MODEL)
            .await;
        let unpriced = rig
            .wildcard(
                "any/*",
                WildcardPolicy {
                    unknown_model_policy: UnknownModelPolicy::AllowUnpriced,
                    ..WildcardPolicy::default()
                },
            )
            .await;
        rig.deployment(unpriced, STUB, closed_base(), "{capture}")
            .await;
        rig.publish().await;
        let latency = "litellm_deployment_latency_per_output_token_seconds_count";
        all_frames(body_of(rig.call(streamed("priced"), &[]).await.unwrap())).await;
        let text = wait_for_sum(&rig, latency, 1.0).await;
        assert_eq!(sum_of(&text, latency), 1.0, "{text}");
        assert!(
            !has_series(&text, "litellm_zero_cost_requests_total"),
            "{text}"
        );
        assert!(
            !has_series(&text, "litellm_images_generated_total"),
            "{text}"
        );
        let usage = Usage {
            output_text: 20,
            image_out: 2,
            ..Usage::default()
        };
        rig.stub
            .scripts
            .lock()
            .unwrap()
            .push_back(default_script(&usage));
        let mut request = capped("any/model-nobody-prices");
        request["stream"] = json!(true);
        all_frames(body_of(rig.call(request, &[]).await.unwrap())).await;
        let text = wait_for_sum(&rig, latency, 2.0).await;
        assert_eq!(sum_of(&text, latency), 2.0, "{text}");
        assert_eq!(
            value_of(
                &text,
                r#"litellm_zero_cost_requests_total{provider="stubchat"}"#
            ),
            1.0,
            "{text}"
        );
        assert_eq!(
            value_of(
                &text,
                r#"litellm_images_generated_total{provider="stubchat"}"#
            ),
            2.0,
            "{text}"
        );
        rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_tool_loop_counts_one_request_and_the_tokens_and_spend_of_every_round() {
    use litellm_app::mcp::round::{ToolLoopEntry, ToolLoopReply, ToolWire};

    use crate::app::mcp::round::{ScriptedMcp, calling_message, principal_of, service};
    use crate::app::subcall::{drained, stocked};

    bounded(async {
        let rig = stocked("met_tool_loop", Setup::default()).await;
        rig.stub
            .answers
            .lock()
            .unwrap()
            .push_back(calling_message(&["c1"]));
        let body = json!({
            "model": "chat",
            "messages": [{ "role": "user", "content": "hi" }],
            "tools": [{ "type": "mcp", "server_url": "litellm_proxy", "require_approval": "never" }],
        });
        let mcp = ScriptedMcp::new("found");
        let reply = service(&rig, &mcp)
            .serve(
                ToolWire::Chat,
                principal_of(&rig).await,
                rig.inbound(body, &[]),
            )
            .await
            .unwrap();
        assert!(matches!(reply, ToolLoopReply::Complete(_)));
        drained(&rig).await;
        assert_eq!(rig.stub.calls.load(Ordering::SeqCst), 2, "two rounds");
        let usage = rig.stub.usage.clone();
        let text = rig.metrics.render();
        assert_eq!(
            value_of(
                &text,
                &format!(
                    "litellm_requests_total{{{},status_class=\"2xx\"}}",
                    group_labels("chat")
                )
            ),
            1.0,
            "the loop is one request: {text}"
        );
        assert_eq!(
            value_of(&text, &tokens_series("input", "chat", "chat", "stubchat")),
            2.0 * input_of(&usage),
            "{text}"
        );
        assert_eq!(
            value_of(&text, &tokens_series("output", "chat", "chat", "stubchat")),
            2.0 * output_of(&usage),
            "{text}"
        );
        let cost = expected_cost(&rig).amount().to_f64().unwrap();
        assert!(
            close(
                value_of(
                    &text,
                    &format!("litellm_spend_total{}", series_labels("chat"))
                ),
                2.0 * cost
            ),
            "{text}"
        );
        assert_eq!(
            value_of(
                &text,
                &format!(
                    "litellm_request_duration_seconds_count{}",
                    request_series_labels("chat")
                )
            ),
            1.0,
            "a later round adds no duration sample: {text}"
        );
        rig.close().await;
    })
    .await;
}
