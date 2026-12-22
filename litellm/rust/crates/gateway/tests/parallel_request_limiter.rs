mod keys;
mod support;

use std::{future::Future, sync::Arc, time::Duration};

use axum::{
    Router,
    body::to_bytes,
    http::{StatusCode, header},
    response::Response,
};
use http_body_util::BodyExt;
use litellm_gateway::{
    KeyLimiter,
    parallel_request_limiter::{KeyLimits, ModelLimits},
};
use litellm_gateway_auth_core::Token;
use rstest::rstest;
use serde_json::{Value, json};
use support::{MASTER_KEY, Served, messages_body, send_as};

/// The hash a key's row is stored under, which names the key in every counter.
fn hash_token(token: &str) -> String {
    Token::new(token).hash().to_string()
}

const KEY: &str = "sk-limited";
/// What the database holds for [`KEY`]: a plain row with these limits, and whether it sets the
/// soft budget cooldown the Rust app does not serve a key for.
struct Holding {
    limits: KeyLimits,
    cooling: bool,
}

impl Holding {
    async fn stored(&self) -> keys::Held {
        let KeyLimits {
            rpm,
            tpm,
            max_parallel_requests,
            model_rpm,
            model_tpm,
        } = &self.limits;
        let columns = json!({
            "rpm_limit": rpm,
            "tpm_limit": tpm,
            "max_parallel_requests": max_parallel_requests,
            "metadata": {"model_rpm_limit": **model_rpm, "model_tpm_limit": **model_tpm},
            "soft_budget_cooldown": self.cooling,
        });
        keys::Held::holding(KEY, columns).await
    }
}

/// What `descriptor`'s token counter holds once it reads `expected`, or what it last held.
async fn settled(
    limiter: &KeyLimiter,
    descriptor: &str,
    value: &str,
    expected: f64,
) -> Option<f64> {
    for _ in 0..200 {
        if charged_to(limiter, descriptor, value) == Some(expected) {
            break;
        }
        tokio::time::sleep(Duration::from_millis(2)).await;
    }
    charged_to(limiter, descriptor, value)
}

fn complete() -> Value {
    messages_body("claude", Some(16))
}

fn streamed() -> Value {
    json!({"model": "claude", "max_tokens": 16, "stream": true,
        "messages": [{"role": "user", "content": "hi"}]})
}

fn failing() -> Value {
    messages_body("broken", Some(16))
}

async fn send(app: &Router, body: Value) -> Response {
    send_as(app, KEY, body).await
}

fn by_model(limits: &[(&str, i64)]) -> ModelLimits {
    Arc::new(
        limits
            .iter()
            .map(|(model, limit)| ((*model).to_owned(), *limit))
            .collect(),
    )
}

async fn served(limits: KeyLimits) -> Served {
    configured(limits, "").await
}

/// The gateway for a key holding `limits`, with `general_settings` set besides its master key.
async fn configured(limits: KeyLimits, general_settings: &str) -> Served {
    let holding = Holding {
        limits,
        cooling: false,
    };
    support::served(holding.stored().await, general_settings, "").await
}

fn charged_to(limiter: &KeyLimiter, descriptor: &str, value: &str) -> Option<f64> {
    limiter.local_counter_value("tokens", descriptor, value)
}

async fn json_body(response: Response) -> Value {
    serde_json::from_slice(&to_bytes(response.into_body(), usize::MAX).await.unwrap()).unwrap()
}

fn ratelimit_headers(response: &Response) -> Vec<(String, String)> {
    let mut found: Vec<(String, String)> = response
        .headers()
        .iter()
        .filter(|(name, _)| name.as_str().starts_with("x-ratelimit-api_key"))
        .map(|(name, value)| (name.to_string(), value.to_str().unwrap().to_owned()))
        .collect();
    found.sort();
    found
}

fn headers(pairs: &[(&str, &str)]) -> Vec<(String, String)> {
    pairs
        .iter()
        .map(|(name, value)| ((*name).to_owned(), (*value).to_owned()))
        .collect()
}

/// A request that goes to Python over its key is counted there, so it must count nothing here.
#[tokio::test(flavor = "multi_thread")]
async fn a_key_the_rust_app_does_not_serve_counts_nothing_against_its_limits() {
    let holding = Holding {
        limits: KeyLimits {
            rpm: Some(1),
            tpm: Some(100),
            ..KeyLimits::default()
        },
        cooling: true,
    };
    let Served {
        app,
        limiter,
        upstream,
        ..
    } = support::served(holding.stored().await, "", "").await;

    let first = send(&app, complete()).await;
    let second = send(&app, complete()).await;

    assert_eq!(
        (first.status(), second.status()),
        (StatusCode::FORBIDDEN, StatusCode::FORBIDDEN)
    );
    assert_eq!(charged_to(&limiter, "api_key", &hash_token(KEY)), None);
    assert!(upstream.received_requests().await.unwrap().is_empty());
}

#[tokio::test(flavor = "multi_thread")]
async fn a_keys_rpm_limit_counts_each_call_and_refuses_the_one_past_it() {
    let Served { app, .. } = served(KeyLimits {
        rpm: Some(2),
        ..KeyLimits::default()
    })
    .await;

    let first = send(&app, complete()).await;
    let second = send(&app, complete()).await;
    let third = send(&app, complete()).await;

    assert_eq!(
        ratelimit_headers(&first),
        headers(&[
            ("x-ratelimit-api_key-limit-requests", "2"),
            ("x-ratelimit-api_key-remaining-requests", "1"),
        ])
    );
    assert_eq!(second.status(), StatusCode::OK);
    assert_eq!(
        ratelimit_headers(&second),
        headers(&[
            ("x-ratelimit-api_key-limit-requests", "2"),
            ("x-ratelimit-api_key-remaining-requests", "0"),
        ])
    );
    assert_eq!(third.status(), StatusCode::TOO_MANY_REQUESTS);
    let refusal: Vec<(&str, &str)> = third
        .headers()
        .iter()
        .filter(|(name, _)| *name != header::CONTENT_TYPE && *name != header::CONTENT_LENGTH)
        .map(|(name, value)| (name.as_str(), value.to_str().unwrap()))
        .collect();
    assert_eq!(
        refusal.iter().map(|(name, _)| *name).collect::<Vec<_>>(),
        [
            "retry-after",
            "rate_limit_type",
            "rate_limited_by",
            "reset_at",
            "x-litellm-call-id"
        ]
    );
    assert_eq!(
        &refusal[..3],
        [
            ("retry-after", "60"),
            ("rate_limit_type", "requests"),
            ("rate_limited_by", "api_key"),
        ]
    );
    let body = json_body(third).await;
    assert_eq!(
        (&body["error"]["type"], &body["error"]["litellm_error_type"]),
        (&json!("rate_limit_error"), &json!("throttling_error"))
    );
    let message = body["error"]["message"].as_str().unwrap();
    let expected = format!(
        "Rate limit exceeded for api_key: {}. Limit type: requests. Current limit: 2, Remaining: 0. Limit resets at: ",
        hash_token(KEY)
    );
    assert!(message.starts_with(&expected), "{message}");
}

#[tokio::test(flavor = "multi_thread")]
async fn a_complete_answer_gives_its_parallel_slot_back_before_it_goes_out() {
    let Served { app, .. } = served(KeyLimits {
        max_parallel_requests: Some(1),
        ..KeyLimits::default()
    })
    .await;

    let response = send(&app, complete()).await;
    let again = send(&app, complete()).await;
    let failed = send(&app, failing()).await;
    let after_the_failure = send(&app, complete()).await;

    assert_eq!(
        (
            response.status(),
            ratelimit_headers(&response),
            again.status(),
            failed.status(),
            ratelimit_headers(&failed),
            after_the_failure.status()
        ),
        (
            StatusCode::OK,
            headers(&[
                ("x-ratelimit-api_key-limit-max_parallel_requests", "1"),
                ("x-ratelimit-api_key-remaining-max_parallel_requests", "0"),
            ]),
            StatusCode::OK,
            StatusCode::BAD_REQUEST,
            vec![],
            StatusCode::OK
        )
    );
}

async fn read_to_its_end(response: Response) {
    to_bytes(response.into_body(), usize::MAX).await.unwrap();
}

async fn dropped(response: Response) {
    drop(response);
}

async fn served_once_released(app: &Router) -> bool {
    for _ in 0..200 {
        if send(app, complete()).await.status() == StatusCode::OK {
            return true;
        }
        tokio::time::sleep(Duration::from_millis(2)).await;
    }
    false
}

#[rstest]
#[case::read(read_to_its_end)]
#[case::dropped(dropped)]
#[tokio::test(flavor = "multi_thread")]
async fn a_streamed_answer_holds_its_parallel_slot_until_its_body_is_done<F>(
    #[case] finish: fn(Response) -> F,
) where
    F: Future<Output = ()>,
{
    let Served { app, .. } = served(KeyLimits {
        max_parallel_requests: Some(1),
        ..KeyLimits::default()
    })
    .await;

    let streaming = send(&app, streamed()).await;
    let refused = send(&app, complete()).await;

    assert_eq!(
        (
            streaming.status(),
            ratelimit_headers(&streaming),
            refused.status(),
            refused
                .headers()
                .get("rate_limit_type")
                .map(|kind| kind.to_str().unwrap().to_owned())
        ),
        (
            StatusCode::OK,
            vec![],
            StatusCode::TOO_MANY_REQUESTS,
            Some("max_parallel_requests".to_owned())
        )
    );
    finish(streaming).await;
    assert!(served_once_released(&app).await);
}

#[rstest]
#[case::the_master_key(MASTER_KEY, KeyLimits { rpm: Some(0), max_parallel_requests: Some(0), ..KeyLimits::default() })]
#[case::a_key_without_limits(KEY, KeyLimits::default())]
#[tokio::test(flavor = "multi_thread")]
async fn a_caller_without_limits_of_its_own_is_never_refused(
    #[case] token: &str,
    #[case] key_limits: KeyLimits,
) {
    let Served { app, .. } = served(key_limits).await;

    let first = send_as(&app, token, complete()).await;
    let second = send_as(&app, token, complete()).await;

    assert_eq!(
        (first.status(), second.status(), ratelimit_headers(&second)),
        (StatusCode::OK, StatusCode::OK, vec![])
    );
}

#[rstest]
#[case::complete(complete())]
#[case::streamed_to_its_end(streamed())]
#[tokio::test(flavor = "multi_thread")]
async fn a_served_call_charges_its_tokens_less_the_cached_reads_to_its_key_and_model(
    #[case] body: Value,
) {
    let Served { app, limiter, .. } = served(KeyLimits {
        rpm: Some(5),
        ..KeyLimits::default()
    })
    .await;
    let hash = hash_token(KEY);

    read_to_its_end(send(&app, body).await).await;

    assert_eq!(
        (
            settled(&limiter, "api_key", &hash, 27.0).await,
            settled(&limiter, "model_per_key", &format!("{hash}:claude"), 27.0).await
        ),
        (Some(27.0), Some(27.0))
    );
}

/// A stream of a priced model whose content and final usage arrive in one chunk, which the client
/// drops once it read the content, charges the output the final usage reports, which the stream's
/// meter read with the content, not the placeholder of the events the client got to.
#[tokio::test(flavor = "multi_thread")]
async fn a_stream_dropped_after_content_that_came_with_its_final_usage_charges_that_usage() {
    let Served {
        app,
        limiter,
        upstream,
        ..
    } = served(KeyLimits {
        rpm: Some(5),
        ..KeyLimits::default()
    })
    .await;
    let one_chunk = concat!(
        "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_1\",\"type\":\"message\",\"role\":\"assistant\",\"model\":\"claude-haiku-5-5\",\"content\":[],\"usage\":{\"input_tokens\":8,\"output_tokens\":2,\"cache_read_input_tokens\":100,\"cache_creation_input_tokens\":5}}}\n\n",
        "event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"text\",\"text\":\"\"}}\n\n",
        "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"hi\"}}\n\n",
        "event: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":0}\n\n",
        "event: message_delta\ndata: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"},\"usage\":{\"output_tokens\":14}}\n\n",
        "event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n",
    );
    wiremock::Mock::given(wiremock::matchers::method("POST"))
        .and(wiremock::matchers::body_partial_json(
            json!({"stream": true, "max_tokens": 17}),
        ))
        .respond_with(
            wiremock::ResponseTemplate::new(200).set_body_raw(one_chunk, "text/event-stream"),
        )
        .with_priority(1)
        .mount(&upstream)
        .await;
    let hash = hash_token(KEY);

    let response = send(
        &app,
        json!({"model": "claude", "max_tokens": 17, "stream": true,
            "messages": [{"role": "user", "content": "hi"}]}),
    )
    .await;
    let mut body = response.into_body();
    while let Some(frame) = body.frame().await {
        let frame = frame.unwrap().into_data().unwrap_or_default();
        if String::from_utf8_lossy(&frame).contains("text_delta") {
            break;
        }
    }
    drop(body);

    assert_eq!(
        (
            settled(&limiter, "api_key", &hash, 27.0).await,
            settled(&limiter, "model_per_key", &format!("{hash}:claude"), 27.0).await
        ),
        (Some(27.0), Some(27.0))
    );
}

#[rstest]
#[case::its_key("api_key", "litellm_proxy_master_key")]
#[case::its_user("user", "default_user_id")]
#[case::its_model("model_per_key", "litellm_proxy_master_key:claude")]
#[tokio::test(flavor = "multi_thread")]
async fn the_master_key_is_charged_as_the_proxy_names_it(
    #[case] descriptor: &str,
    #[case] value: &str,
) {
    let Served { app, limiter, .. } = served(KeyLimits::default()).await;

    send_as(&app, MASTER_KEY, complete()).await;

    assert_eq!(settled(&limiter, descriptor, value, 27.0).await, Some(27.0));
}

#[tokio::test(flavor = "multi_thread")]
async fn a_failed_call_charges_nothing() {
    let Served { app, limiter, .. } = served(KeyLimits {
        rpm: Some(5),
        max_parallel_requests: Some(1),
        ..KeyLimits::default()
    })
    .await;

    drop(send(&app, failing()).await);

    assert!(served_once_released(&app).await);
    assert_eq!(
        settled(&limiter, "api_key", &hash_token(KEY), 27.0).await,
        Some(27.0),
        "the call that told no usage was charged too"
    );
}

/// A stream its client leaves before reading any of it charges the 13 tokens of its input, which
/// its first event tells, and not the 14 of its output, which its last one does.
#[tokio::test(flavor = "multi_thread")]
async fn a_stream_dropped_unread_charges_its_input() {
    let Served { app, limiter, .. } = served(KeyLimits {
        rpm: Some(5),
        max_parallel_requests: Some(1),
        ..KeyLimits::default()
    })
    .await;
    let hash = hash_token(KEY);

    drop(send(&app, streamed()).await);

    assert_eq!(settled(&limiter, "api_key", &hash, 13.0).await, Some(13.0));
    assert!(served_once_released(&app).await);
    assert_eq!(settled(&limiter, "api_key", &hash, 40.0).await, Some(40.0));
}

#[rstest]
#[case::complete(complete(), StatusCode::OK)]
#[case::streamed(streamed(), StatusCode::OK)]
#[case::failed(failing(), StatusCode::BAD_REQUEST)]
#[tokio::test(flavor = "multi_thread")]
async fn every_answer_of_the_handler_names_the_keys_rpm_limit_and_authentications_refusal_never(
    #[case] body: Value,
    #[case] status: StatusCode,
) {
    let Served { app, .. } = served(KeyLimits {
        rpm: Some(1),
        ..KeyLimits::default()
    })
    .await;
    let unlimited = served(KeyLimits::default()).await;

    let admitted = send(&app, body.clone()).await;
    let refused = send(&app, body.clone()).await;
    let without_a_limit = send(&unlimited.app, body).await;

    let named = |response: &Response| response.headers().get("x-litellm-key-rpm-limit").cloned();
    assert_eq!(
        (
            admitted.status(),
            named(&admitted),
            refused.status(),
            named(&refused),
            named(&without_a_limit)
        ),
        (
            status,
            Some("1".parse().unwrap()),
            StatusCode::TOO_MANY_REQUESTS,
            None,
            None
        )
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn a_keys_tpm_limit_reserves_what_the_body_asks_for_and_settles_what_was_used() {
    let Served { app, limiter, .. } = served(KeyLimits {
        tpm: Some(60),
        ..KeyLimits::default()
    })
    .await;
    let hash = hash_token(KEY);

    let admitted = send(&app, messages_body("claude", Some(50))).await;

    assert_eq!(admitted.status(), StatusCode::OK);
    assert_eq!(admitted.headers()["x-litellm-key-tpm-limit"], "60");
    assert_eq!(
        ratelimit_headers(&admitted),
        headers(&[
            ("x-ratelimit-api_key-limit-tokens", "60"),
            ("x-ratelimit-api_key-remaining-tokens", "9"),
        ])
    );
    assert_eq!(
        settled(&limiter, "api_key", &hash, 27.0).await,
        Some(27.0),
        "the 51 reserved were not settled to the 27 used"
    );
    let over = send(&app, messages_body("claude", Some(50))).await;
    assert_eq!(over.status(), StatusCode::TOO_MANY_REQUESTS);
    assert_eq!(over.headers()["x-litellm-key-tpm-limit"], "60");
    assert!(!over.headers().contains_key("retry-after"));
    let error = json_body(over).await["error"].clone();
    assert_eq!(error["type"], "rate_limit_error");
    assert_eq!(error.get("litellm_error_type"), None);
    assert!(
        error["message"]
            .as_str()
            .unwrap()
            .starts_with(&format!("Rate limit exceeded for api_key: {hash}. Limit type: tokens. Current limit: 60, Remaining: 33."))
    );
    assert_eq!(
        send(&app, messages_body("claude", Some(20))).await.status(),
        StatusCode::OK,
        "the refused call kept its reservation"
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn a_failed_call_gives_its_reserved_tokens_back() {
    let Served { app, .. } = served(KeyLimits {
        tpm: Some(60),
        ..KeyLimits::default()
    })
    .await;

    let failed = send(&app, messages_body("broken", Some(50))).await;
    let next = send(&app, messages_body("claude", Some(50))).await;

    assert_eq!(
        (failed.status(), next.status()),
        (StatusCode::BAD_REQUEST, StatusCode::OK)
    );
}

#[rstest]
#[case::none_sent(None, json!(25))]
#[case::one_sent(Some(50), json!(50))]
#[tokio::test(flavor = "multi_thread")]
async fn a_body_that_sets_no_output_cap_is_capped_at_a_quarter_of_the_token_limit(
    #[case] sent: Option<u64>,
    #[case] reached: Value,
) {
    let Served { app, upstream, .. } = served(KeyLimits {
        tpm: Some(100),
        rpm: Some(5),
        ..KeyLimits::default()
    })
    .await;

    send(&app, messages_body("claude", sent)).await;

    let received = upstream.received_requests().await.unwrap();
    let provider_saw: Option<Value> = received.last().map(|request| {
        serde_json::from_slice::<Value>(&request.body).unwrap()["max_tokens"].clone()
    });
    assert_eq!(provider_saw, Some(reached));
}

#[tokio::test(flavor = "multi_thread")]
async fn a_body_only_python_estimates_reserves_the_least() {
    let Served { app, .. } = served(KeyLimits {
        tpm: Some(60),
        ..KeyLimits::default()
    })
    .await;
    let body = json!({"model": "claude", "max_tokens": 1000, "messages": [{"role": "user", "content": [
        {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "AA=="}},
    ]}]});

    assert_eq!(send(&app, body).await.status(), StatusCode::OK);
}

#[rstest]
#[case::requests(
    KeyLimits { model_rpm: by_model(&[("claude", 1)]), ..KeyLimits::default() },
    "requests"
)]
#[case::tokens(
    KeyLimits { model_tpm: by_model(&[("claude", 60)]), ..KeyLimits::default() },
    "tokens"
)]
#[tokio::test(flavor = "multi_thread")]
async fn a_keys_model_limit_counts_only_the_model_it_names(
    #[case] limits: KeyLimits,
    #[case] limit_type: &str,
) {
    let Served { app, limiter, .. } = served(limits).await;

    let admitted = send(&app, messages_body("claude", Some(50))).await;
    assert_eq!(admitted.status(), StatusCode::OK);
    settled(
        &limiter,
        "model_per_key",
        &format!("{}:claude", hash_token(KEY)),
        27.0,
    )
    .await;
    let refused = send(&app, messages_body("claude", Some(50))).await;
    let other = send(&app, messages_body("gpt", Some(50))).await;

    assert_eq!(refused.status(), StatusCode::TOO_MANY_REQUESTS);
    assert!(!refused.headers().contains_key("retry-after"));
    let error = json_body(refused).await["error"].clone();
    assert_eq!(error.get("litellm_error_type"), None);
    assert!(error["message"].as_str().unwrap().starts_with(&format!(
        "Rate limit exceeded for model_per_key: {}:claude. Limit type: {limit_type}.",
        hash_token(KEY)
    )));
    assert_eq!(other.status(), StatusCode::OK);
}

#[tokio::test(flavor = "multi_thread")]
async fn a_model_limit_is_counted_under_the_models_group() {
    let Served { app, .. } = served(KeyLimits {
        model_rpm: by_model(&[("claude", 1)]),
        ..KeyLimits::default()
    })
    .await;

    let by_alias = send(&app, messages_body("sonnet", Some(50))).await;
    let by_group = send(&app, messages_body("claude", Some(50))).await;

    assert_eq!(
        (by_alias.status(), by_group.status()),
        (StatusCode::OK, StatusCode::TOO_MANY_REQUESTS)
    );
}

/// The proxy logs the group an alias names as the call's model group, so a call that reserved
/// no tokens settles under the name its model limit is counted by.
#[tokio::test(flavor = "multi_thread")]
async fn a_call_through_an_alias_is_charged_to_the_group_the_alias_names() {
    let Served { app, limiter, .. } = served(KeyLimits::default()).await;
    let hash = hash_token(KEY);

    send(&app, messages_body("sonnet", Some(50))).await;

    assert_eq!(
        (
            settled(&limiter, "model_per_key", &format!("{hash}:claude"), 27.0).await,
            charged_to(&limiter, "model_per_key", &format!("{hash}:sonnet")),
        ),
        (Some(27.0), None)
    );
}

#[rstest]
#[case::output("output", 14.0)]
#[case::input("input", 13.0)]
#[case::anything_else("tokens", 27.0)]
#[tokio::test(flavor = "multi_thread")]
async fn a_served_call_is_charged_the_tokens_the_configured_type_counts(
    #[case] token_rate_limit_type: &str,
    #[case] charged: f64,
) {
    let Served { app, limiter, .. } = configured(
        KeyLimits::default(),
        &format!("  token_rate_limit_type: {token_rate_limit_type}\n"),
    )
    .await;

    send(&app, complete()).await;

    assert_eq!(
        settled(&limiter, "api_key", &hash_token(KEY), charged).await,
        Some(charged)
    );
}
