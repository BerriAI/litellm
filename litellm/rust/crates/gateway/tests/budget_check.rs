//! A key's own budget, served natively while `general_settings.disable_budget_reservation` is on:
//! `admit` admits the key, and the read-time check refuses a call over its budget with Python's
//! budget error before anything reaches the provider. A served call charges the key the cost its
//! route settled, thinking and web search included, so the key's own calls spend it past its budget,
//! and a call to a model the route cannot price goes to Python, which prices it. A key without a
//! budget is served such a call natively.

mod keys;

use std::sync::Arc;

use axum::{
    body::{Body, to_bytes},
    http::Request,
};
use litellm_config::{Config, Environment};
use litellm_gateway::{Admit, AppState, StoredConfig};
use rstest::rstest;
use serde_json::{Value, json};
use tower::ServiceExt;
use wiremock::{Mock, MockServer, ResponseTemplate, matchers::method};

const KEY: &str = "sk-budgeted";
const PRICED: &str = "anthropic/claude-haiku-5-5";
const UNKNOWN: &str = "anthropic/claude-unlisted-9";
/// The bundled cost map's row for this model has token prices but no `search_context_cost_per_query`
/// (checked 2026-11-28), so the route prices a call to it only while the call searches nothing.
const NO_SEARCH_PRICE: &str = "anthropic/claude-haiku-4-5-20251001";

/// Who answered a request: Python, over the reason `admit` gave, or the native app.
#[derive(Debug, PartialEq)]
enum Answered {
    Python(String),
    Native(u16, String),
}

fn text() -> Value {
    json!([{"type": "text", "text": "hi"}])
}

async fn provider(content: Value, usage: Value) -> MockServer {
    let upstream = MockServer::start().await;
    Mock::given(method("POST"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "id": "msg_1", "type": "message", "role": "assistant", "model": "claude-haiku-5-5",
            "content": content, "stop_reason": "end_turn",
            "usage": usage
        })))
        .mount(&upstream)
        .await;
    upstream
}

/// A gateway in front of Python, with [`KEY`] holding `columns` in its database, serving the
/// model group named for `model` from a provider that answers `content` and reports `usage` on
/// every answer.
struct Gateway {
    _held: keys::Held,
    upstream: MockServer,
    config: Config,
    state: AppState,
    admit: Arc<Admit>,
    group: String,
}

impl Gateway {
    async fn start(columns: Value, model: &str, usage: Value, reservation_disabled: bool) -> Self {
        Self::answering(columns, model, text(), usage, reservation_disabled).await
    }

    async fn answering(
        columns: Value,
        model: &str,
        content: Value,
        usage: Value,
        reservation_disabled: bool,
    ) -> Self {
        litellm_gateway::install_crypto_provider();
        let held = keys::Held::holding(KEY, columns).await;
        let upstream = provider(content, usage).await;
        let group = model.rsplit_once('/').map_or(model, |(_, name)| name);
        let config = Config::from_yaml(&format!(
            "model_list:\n  - model_name: {group}\n    litellm_params:\n      model: {model}\n      api_base: {}\n      api_key: provider-key\ngeneral_settings:\n  master_key: gateway-key\n  database_url: {}\n  disable_budget_reservation: {reservation_disabled}\n",
            upstream.uri(),
            held.url(),
        ))
        .unwrap();
        let state = AppState::build(&config, &Environment::default())
            .await
            .unwrap();
        let admit = Arc::new(Admit::new(&config, &state, StoredConfig::Unused));
        Self {
            _held: held,
            upstream,
            config,
            state,
            admit,
            group: group.to_owned(),
        }
    }

    /// What one call from [`KEY`] gets when its body also carries each field of `extra`.
    async fn send_with(&self, extra: Value) -> Answered {
        let body = json!({"model": self.group, "max_tokens": 16, "messages": [{"role": "user", "content": "hi"}]})
            .as_object()
            .into_iter()
            .flatten()
            .chain(extra.as_object().into_iter().flatten())
            .map(|(key, value)| (key.clone(), value.clone()))
            .collect::<serde_json::Map<_, _>>();
        let request = Request::post("/v1/messages")
            .header("authorization", format!("Bearer {KEY}"))
            .header("content-type", "application/json")
            .body(Body::from(Value::Object(body).to_string()))
            .unwrap();
        match self.admit.clone().admit(request).await {
            Err((_, reason)) => Answered::Python(<&str>::from(reason.why).to_owned()),
            Ok(admitted) => {
                let response = litellm_gateway::router(self.state.clone(), &self.config)
                    .oneshot(admitted)
                    .await
                    .unwrap();
                let status = response.status().as_u16();
                let body = to_bytes(response.into_body(), usize::MAX).await.unwrap();
                Answered::Native(status, String::from_utf8(body.to_vec()).unwrap())
            }
        }
    }

    /// How many calls reached the provider, once the gateway is closed.
    async fn close(self) -> usize {
        self.state.close().await;
        self.upstream
            .received_requests()
            .await
            .unwrap_or_default()
            .len()
    }
}

/// What a call from [`KEY`], holding `columns`, to the model group named for `model` gets from a
/// gateway in front of Python, and how many calls reached the provider.
async fn answered(columns: Value, model: &str, reservation_disabled: bool) -> (Answered, usize) {
    answered_with(columns, model, reservation_disabled, json!({})).await
}

/// [`answered`] for a call whose body also carries each field of `extra`.
async fn answered_with(
    columns: Value,
    model: &str,
    reservation_disabled: bool,
    extra: Value,
) -> (Answered, usize) {
    let gateway = Gateway::start(
        columns,
        model,
        json!({"input_tokens": 1, "output_tokens": 1}),
        reservation_disabled,
    )
    .await;
    let answered = gateway.send_with(extra).await;
    (answered, gateway.close().await)
}

/// The status and `litellm_error_type` of a native answer, or `None` for an answer from Python.
fn refusal(answered: &Answered) -> Option<(u16, Option<String>)> {
    let Answered::Native(status, body) = answered else {
        return None;
    };
    let error_type = serde_json::from_str::<Value>(body).ok().and_then(|body| {
        body["error"]["litellm_error_type"]
            .as_str()
            .map(str::to_owned)
    });
    Some((*status, error_type))
}

/// The bytes of Python's `BudgetExceededError` for a key over its budget, in the error envelope
/// Python's exception handler answers `/v1/messages` with.
fn over_budget(spend: &str) -> String {
    format!(
        r#"{{"type":"error","error":{{"type":"invalid_request_error","message":"Budget has been exceeded! Key=key (sk-...-key) Current cost: {spend}, Max budget: 10.0","litellm_error_type":"budget_exceeded"}}}}"#
    )
}

#[rstest]
#[case::at_its_budget(json!({"max_budget": 10.0, "spend": 10.0}), PRICED, "10.0")]
#[case::over_its_budget(json!({"max_budget": 10.0, "spend": 12.5}), PRICED, "12.5")]
#[case::over_a_budget_that_resets(
    json!({"max_budget": 10.0, "spend": 12.5, "budget_duration": "30d", "budget_reset_at": "2100-01-01T00:00:00"}),
    PRICED,
    "12.5"
)]
#[tokio::test(flavor = "multi_thread")]
async fn a_key_at_or_over_its_budget_is_refused_natively_with_pythons_error(
    #[case] columns: Value,
    #[case] model: &str,
    #[case] spend: &str,
) {
    assert_eq!(
        answered(columns, model, true).await,
        (Answered::Native(422, over_budget(spend)), 0)
    );
}

fn web_search() -> Value {
    json!({"tools": [{"type": "web_search_20250305", "name": "web_search"}]})
}

fn thinking() -> Value {
    json!({"max_tokens": 2048, "thinking": {"type": "enabled", "budget_tokens": 1024}})
}

#[rstest]
#[case::with_a_max_budget(json!({"max_budget": 10.0, "spend": 9.5}), PRICED, json!({}))]
#[case::with_a_budget_that_resets(
    json!({"max_budget": 10.0, "spend": 9.5, "budget_duration": "30d", "budget_reset_at": "2100-01-01T00:00:00"}),
    PRICED,
    json!({})
)]
#[case::with_a_tool_it_runs_itself(
    json!({"max_budget": 10.0, "spend": 9.5}),
    PRICED,
    json!({"tools": [{"name": "get_weather", "input_schema": {"type": "object"}}]})
)]
#[case::with_a_max_budget_asking_for_thinking(json!({"max_budget": 10.0, "spend": 9.5}), PRICED, thinking())]
#[case::with_a_max_budget_asking_for_web_search(json!({"max_budget": 10.0, "spend": 9.5}), PRICED, web_search())]
#[case::without_a_budget_on_a_model_the_cost_map_does_not_name(json!({}), UNKNOWN, json!({}))]
#[case::without_a_budget_asking_for_web_search(json!({}), PRICED, web_search())]
#[case::with_a_max_budget_on_a_model_without_a_search_price(json!({"max_budget": 10.0, "spend": 9.5}), NO_SEARCH_PRICE, json!({}))]
#[case::without_a_budget_asking_a_model_without_a_search_price_for_web_search(json!({}), NO_SEARCH_PRICE, web_search())]
#[tokio::test(flavor = "multi_thread")]
async fn a_key_under_its_budget_is_served_natively(
    #[case] columns: Value,
    #[case] model: &str,
    #[case] extra: Value,
) {
    let (answered, sent) = answered_with(columns, model, true, extra).await;

    assert_eq!(
        (matches!(answered, Answered::Native(200, _)), sent),
        (true, 1),
        "{answered:?}"
    );
}

/// A budgeted key's call to a model the native route does not price would charge it nothing, so it
/// goes to Python before anything reaches the provider, whether or not the key is over its budget.
/// So does a call offering web search to a model whose row has no search price.
#[rstest]
#[case::on_a_model_the_cost_map_does_not_name(json!({"max_budget": 10.0, "spend": 9.5}), UNKNOWN, json!({}), "model")]
#[case::over_its_budget_on_a_model_the_cost_map_does_not_name(
    json!({"max_budget": 10.0, "spend": 12.5}),
    UNKNOWN,
    json!({}),
    "model"
)]
#[case::asking_a_model_without_a_search_price_for_web_search(
    json!({"max_budget": 10.0, "spend": 9.5}),
    NO_SEARCH_PRICE,
    web_search(),
    "model"
)]
#[tokio::test(flavor = "multi_thread")]
async fn a_budgeted_keys_call_the_gateway_cannot_price_goes_to_python(
    #[case] columns: Value,
    #[case] model: &str,
    #[case] extra: Value,
    #[case] reason: &str,
) {
    assert_eq!(
        answered_with(columns, model, true, extra).await,
        (Answered::Python(reason.to_owned()), 0)
    );
}

#[rstest]
#[case::under_its_budget(json!({"max_budget": 10.0, "spend": 9.5}))]
#[case::over_its_budget(json!({"max_budget": 10.0, "spend": 12.5}))]
#[tokio::test(flavor = "multi_thread")]
async fn with_the_reservation_on_a_key_with_a_budget_goes_to_python(#[case] columns: Value) {
    assert_eq!(
        answered(columns, PRICED, false).await,
        (Answered::Python("credential".to_owned()), 0)
    );
}

/// The calls a gateway serves before it answers one any other way, and that answer. The spend log
/// charges a served call after its answer is sent, so a call right behind it can still be served.
async fn served_until_refused(gateway: &Gateway, extra: &Value) -> (usize, Option<Answered>) {
    for served in 0..100 {
        let answered = gateway.send_with(extra.clone()).await;
        if !matches!(answered, Answered::Native(200, _)) {
            return (served, Some(answered));
        }
        tokio::time::sleep(std::time::Duration::from_millis(20)).await;
    }
    (100, None)
}

/// A key's own calls spend it past its budget: the spend log charges what each served call cost,
/// and a later call reads that charge and is refused before it reaches the provider.
#[tokio::test(flavor = "multi_thread")]
async fn a_key_under_its_budget_is_refused_once_its_native_calls_spend_past_it() {
    let gateway = Gateway::start(
        json!({"max_budget": 0.000001, "spend": 0.0}),
        PRICED,
        json!({"input_tokens": 100_000, "output_tokens": 100_000}),
        true,
    )
    .await;

    let (served, refused) = served_until_refused(&gateway, &json!({})).await;
    let sent = gateway.close().await;

    assert_eq!(
        (
            served >= 1,
            refused.as_ref().and_then(refusal),
            sent == served
        ),
        (true, Some((422, Some("budget_exceeded".to_owned()))), true),
        "served {served}, sent {sent}"
    );
}

/// The spend a native refusal says the key holds.
fn current_cost(answered: &Answered) -> Option<f64> {
    let Answered::Native(_, body) = answered else {
        return None;
    };
    let message: Value = serde_json::from_str(body).ok()?;
    message["error"]["message"]
        .as_str()?
        .split_once("Current cost: ")?
        .1
        .split_once(',')?
        .0
        .parse()
        .ok()
}

/// A budgeted key's call with thinking or web search stays native: each one reaches the provider
/// once and charges the key what Python charges for the same answer, so the key's own calls spend
/// it past its budget and the next one is refused before it reaches the provider. `cost` is what
/// Python's `litellm.completion_cost(completion_response=<the answer>, model="claude-haiku-5-5",
/// custom_llm_provider="anthropic", call_type="anthropic_messages")` returned on 2026-11-28 with the
/// bundled cost map.
#[rstest]
#[case::thinking_without_reported_counts(
    thinking(),
    json!([{"type": "thinking", "thinking": "Let me work this out.", "signature": "EqQBCgIYAhIM"}, {"type": "text", "text": "42"}]),
    json!({"input_tokens": 1000, "output_tokens": 100}),
    0.00015
)]
#[case::web_search(
    web_search(),
    text(),
    json!({"input_tokens": 1000, "output_tokens": 100, "server_tool_use": {"web_search_requests": 2}}),
    0.02015
)]
#[tokio::test(flavor = "multi_thread")]
async fn a_budgeted_key_is_charged_for_thinking_and_web_search_and_refused_past_its_budget(
    #[case] extra: Value,
    #[case] content: Value,
    #[case] usage: Value,
    #[case] cost: f64,
) {
    let gateway = Gateway::answering(
        json!({"max_budget": 0.000001, "spend": 0.0}),
        PRICED,
        content,
        usage,
        true,
    )
    .await;

    let (served, refused) = served_until_refused(&gateway, &extra).await;
    let sent = gateway.close().await;
    let charged = refused.as_ref().and_then(current_cost).unwrap_or(f64::NAN);

    assert_eq!(
        (
            served >= 1,
            refused.as_ref().and_then(refusal),
            sent == served,
            (charged - cost * served as f64).abs() < 1e-12,
        ),
        (
            true,
            Some((422, Some("budget_exceeded".to_owned()))),
            true,
            true
        ),
        "served {served}, sent {sent}, charged {charged}"
    );
}
