//! A key's own budget, served in Rust: `admit` admits the key, the read-time check refuses a call
//! over its budget with Python's budget error before anything reaches the provider, and with the
//! budget reservation on a call whose hold would take the key over its budget is refused too, and
//! a call that fails gives its hold back. A served call charges the key the cost its route
//! settled, thinking and web search included, so the key's own calls spend it past its budget,
//! and so does a streamed call its client drops or its provider cuts short, as Python charges it. A
//! call to a model the route cannot price goes to Python, which prices it. Beside Python, a web
//! search needs a search price whoever calls.

mod keys;

use std::sync::Arc;

use axum::{
    body::{Body, to_bytes},
    http::Request,
};
use futures_util::StreamExt;
use http_body_util::BodyExt;
use litellm_config::{Config, Environment};
use litellm_gateway::{Admit, AppState, StoredConfig};
use rstest::rstest;
use serde_json::{Value, json};
use tower::ServiceExt;
use wiremock::{Mock, MockServer, ResponseTemplate, matchers::method};

const KEY: &str = "sk-budgeted";
const PRICED: &str = "anthropic/claude-haiku-5-5";
const UNKNOWN: &str = "anthropic/claude-unlisted-9";
/// A row with token prices but no `search_context_cost_per_query`, installed into the gateway's
/// cost map, so the route prices a call to it only while the call searches nothing.
const NO_SEARCH_PRICE: &str = "anthropic/claude-gateway-no-search-price";

/// Who answered a request: Python, over the reason `admit` gave, or the Rust app.
#[derive(Clone, Debug, PartialEq)]
enum Outcome {
    Python(String),
    Rust(u16, String),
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
    held: keys::Held,
    upstream: MockServer,
    config: Config,
    state: AppState,
    admit: Arc<Admit>,
    group: String,
}

impl Gateway {
    async fn start(columns: Value, model: &str, usage: Value, reservation_disabled: bool) -> Self {
        Self::serving(columns, model, text(), usage, reservation_disabled).await
    }

    async fn serving(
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
            "model_list:\n  - model_name: {group}\n    litellm_params:\n      model: {model}\n      api_base: {}\n      api_key: provider-key\ngeneral_settings:\n  master_key: gateway-key\n  database_url: {}\n  disable_budget_reservation: {reservation_disabled}\n  pass_through_endpoints: [{{path: /external, target: https://upstream.invalid, include_subpath: true}}]\nsearch_tools: [{{search_tool_name: docs, litellm_params: {{search_provider: tavily}}}}]\n",
            upstream.uri(),
            held.url(),
        ))
        .unwrap();
        let state = AppState::build(&config, &Environment::default())
            .await
            .unwrap();
        if model == NO_SEARCH_PRICE {
            let row = json!({group: {
                "litellm_provider": "anthropic", "mode": "chat",
                "input_cost_per_token": 1e-06, "output_cost_per_token": 5e-06
            }});
            state.inference.install(
                litellm_model_catalog::CostMap::read(
                    row.to_string().as_bytes(),
                    None,
                    litellm_model_catalog::IntegrityLimits::UNCHECKED,
                )
                .unwrap(),
            );
        }
        let admit = Arc::new(Admit::new(
            &config,
            &state,
            StoredConfig::Unused,
            litellm_gateway::Companion::Python,
        ));
        Self {
            held,
            upstream,
            config,
            state,
            admit,
            group: group.to_owned(),
        }
    }

    /// What one call from [`KEY`] gets when its body also carries each field of `extra`.
    async fn send_with(&self, extra: Value) -> Outcome {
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
            Err((_, reason)) => Outcome::Python(<&str>::from(reason.why).to_owned()),
            Ok(admitted) => {
                let response = litellm_gateway::router(self.state.clone(), &self.config)
                    .oneshot(admitted)
                    .await
                    .unwrap();
                let status = response.status().as_u16();
                let body = to_bytes(response.into_body(), usize::MAX).await.unwrap();
                Outcome::Rust(status, String::from_utf8(body.to_vec()).unwrap())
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
async fn outcome_of(columns: Value, model: &str, reservation_disabled: bool) -> (Outcome, usize) {
    outcome_with(columns, model, reservation_disabled, json!({})).await
}

/// [`outcome_of`] for a call whose body also carries each field of `extra`.
async fn outcome_with(
    columns: Value,
    model: &str,
    reservation_disabled: bool,
    extra: Value,
) -> (Outcome, usize) {
    let gateway = Gateway::start(
        columns,
        model,
        json!({"input_tokens": 1, "output_tokens": 1}),
        reservation_disabled,
    )
    .await;
    let outcome = gateway.send_with(extra).await;
    (outcome, gateway.close().await)
}

/// The status and `litellm_error_type` of a Rust answer, or `None` for an answer from Python.
fn refusal(outcome: &Outcome) -> Option<(u16, Option<String>)> {
    let Outcome::Rust(status, body) = outcome else {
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
async fn a_key_at_or_over_its_budget_is_refused_in_rust_with_pythons_error(
    #[case] columns: Value,
    #[case] model: &str,
    #[case] spend: &str,
) {
    assert_eq!(
        outcome_of(columns, model, true).await,
        (Outcome::Rust(422, over_budget(spend)), 0)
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
#[tokio::test(flavor = "multi_thread")]
async fn a_key_under_its_budget_is_served_in_rust(
    #[case] columns: Value,
    #[case] model: &str,
    #[case] extra: Value,
) {
    let (outcome, sent) = outcome_with(columns, model, true, extra).await;

    assert_eq!(
        (matches!(outcome, Outcome::Rust(200, _)), sent),
        (true, 1),
        "{outcome:?}"
    );
}

#[rstest]
#[tokio::test(flavor = "multi_thread")]
async fn messages_beside_registrations_record_one_charge(
    #[values(false, true)] budgeted: bool,
    #[values(false, true)] search: bool,
) {
    let columns = if budgeted {
        json!({"max_budget": 10})
    } else {
        json!({})
    };
    let searches = if search { 2 } else { 0 };
    let gateway = Gateway::start(columns, PRICED, json!({
        "input_tokens": 3, "output_tokens": 2, "server_tool_use": {"web_search_requests": searches}
    }), true).await;
    let prices = json!({gateway.group.as_str(): {
        "litellm_provider": "anthropic", "mode": "chat",
        "input_cost_per_token": 0.125, "output_cost_per_token": 0.25,
        "search_context_cost_per_query": {"search_context_size_medium": 0.5}
    }});
    gateway.state.inference.install(
        litellm_model_catalog::CostMap::read(
            prices.to_string().as_bytes(),
            None,
            litellm_model_catalog::IntegrityLimits::UNCHECKED,
        )
        .unwrap(),
    );
    let outcome = gateway
        .send_with(if search { web_search() } else { json!({}) })
        .await;
    assert!(matches!(outcome, Outcome::Rust(200, _)), "{outcome:?}");
    gateway.state.close().await;
    assert_eq!(
        gateway.held.recorded_spend().await,
        vec![0.875 + 0.5 * f64::from(searches)]
    );
}

/// A budgeted key's call to a model the Rust route does not price would charge it nothing, so it
/// goes to Python before anything reaches the provider, whether or not the key is over its budget.
/// So does a call offering web search to a model whose row has no search price, with or without a
/// budget.
#[rstest]
#[case::no_budget_and_no_search_price(json!({}), NO_SEARCH_PRICE, web_search(), "model")]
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
async fn a_call_requiring_python_pricing_goes_to_python(
    #[case] columns: Value,
    #[case] model: &str,
    #[case] extra: Value,
    #[case] reason: &str,
) {
    assert_eq!(
        outcome_with(columns, model, true, extra).await,
        (Outcome::Python(reason.to_owned()), 0)
    );
}

/// With the reservation on, a call holds what it may cost against the key's budget before it
/// runs, up to what is left of it. A call made while that hold takes the rest is refused with
/// Python's budget error before anything reaches the provider, and once the first call settles at
/// what it cost, the next is served.
#[tokio::test(flavor = "multi_thread")]
async fn with_the_reservation_on_a_call_in_flight_holds_the_rest_of_the_budget() {
    let gateway = Gateway::start(
        json!({"max_budget": 10.0, "spend": 9.99}),
        PRICED,
        json!({"input_tokens": 1, "output_tokens": 1}),
        false,
    )
    .await;
    gateway.upstream.reset().await;
    Mock::given(method("POST"))
        .respond_with(
            ResponseTemplate::new(200)
                .set_body_json(json!({
                    "id": "msg_1", "type": "message", "role": "assistant", "model": "claude-haiku-5-5",
                    "content": text(), "stop_reason": "end_turn",
                    "usage": {"input_tokens": 1, "output_tokens": 1}
                }))
                .set_delay(std::time::Duration::from_millis(500)),
        )
        .mount(&gateway.upstream)
        .await;
    let large = json!({"max_tokens": 64000});

    let in_flight = gateway.send_with(large.clone());
    let behind = async {
        tokio::time::sleep(std::time::Duration::from_millis(200)).await;
        gateway.send_with(large.clone()).await
    };
    let (first, second) = tokio::join!(in_flight, behind);
    tokio::time::sleep(std::time::Duration::from_millis(200)).await;
    let after = gateway.send_with(large.clone()).await;
    let sent = gateway.close().await;

    assert_eq!(
        (refusal(&first), refusal(&second), refusal(&after), sent),
        (
            Some((200, None)),
            Some((422, Some("budget_exceeded".to_owned()))),
            Some((200, None)),
            2
        )
    );
}

/// A served call settles its hold at what it cost, so the key's next calls are held against its
/// spend alone, not against the holds of the calls before them.
#[tokio::test(flavor = "multi_thread")]
async fn with_the_reservation_on_a_served_call_gives_its_hold_back() {
    let gateway = Gateway::start(
        json!({"max_budget": 10.0, "spend": 9.99}),
        PRICED,
        json!({"input_tokens": 1, "output_tokens": 1}),
        false,
    )
    .await;
    let mut answers = Vec::new();
    for _ in 0..20 {
        answers.push(refusal(
            &gateway.send_with(json!({"max_tokens": 1000})).await,
        ));
        tokio::time::sleep(std::time::Duration::from_millis(20)).await;
    }
    let sent = gateway.close().await;

    assert_eq!((answers, sent), (vec![Some((200, None)); 20], 20));
}

/// A call its provider fails is released to nothing, as Python's failure hook releases it, so the
/// prompt it sent is not charged to the key. Each call's prompt costs more than the key has left,
/// so a failed call settled at its input cost would take the key over its budget and refuse the
/// next one.
#[tokio::test(flavor = "multi_thread")]
async fn with_the_reservation_on_a_call_the_provider_fails_gives_its_whole_hold_back() {
    let gateway = Gateway::start(
        json!({"max_budget": 10.0, "spend": 9.9999}),
        PRICED,
        json!({"input_tokens": 1, "output_tokens": 1}),
        false,
    )
    .await;
    gateway.upstream.reset().await;
    Mock::given(method("POST"))
        .respond_with(ResponseTemplate::new(400).set_body_json(json!({
            "type": "error",
            "error": {"type": "invalid_request_error", "message": "refused upstream"}
        })))
        .mount(&gateway.upstream)
        .await;
    let long_prompt = json!({
        "max_tokens": 1000,
        "messages": [{"role": "user", "content": "hello ".repeat(3000)}],
    });
    let mut statuses = Vec::new();
    for _ in 0..3 {
        statuses
            .push(refusal(&gateway.send_with(long_prompt.clone()).await).map(|(status, _)| status));
        tokio::time::sleep(std::time::Duration::from_millis(20)).await;
    }
    let sent = gateway.close().await;

    assert_eq!((statuses, sent), (vec![Some(400); 3], 3));
}

/// Sends a call with `extra` and leaves it once it reached the provider, before its answer.
async fn leave_before_the_answer(gateway: &Gateway, extra: Value) {
    let received = || async { gateway.upstream.received_requests().await.unwrap().len() };
    let before = received().await;
    tokio::select! {
        answered = gateway.send_with(extra) => {
            panic!("answered before the client left: {answered:?}")
        }
        () = async {
            while received().await == before {
                tokio::time::sleep(std::time::Duration::from_millis(5)).await;
            }
        } => {}
    }
}

/// A provider that answers its first `calls` calls slowly, reporting `usage`, and the others at
/// once, reporting no tokens.
async fn answers_slowly(gateway: &Gateway, calls: u64, usage: Value) {
    let answer = |usage: Value| {
        ResponseTemplate::new(200).set_body_json(json!({
            "id": "msg_1", "type": "message", "role": "assistant", "model": "claude-haiku-5-5",
            "content": text(), "stop_reason": "end_turn", "usage": usage
        }))
    };
    gateway.upstream.reset().await;
    Mock::given(method("POST"))
        .respond_with(answer(usage).set_delay(std::time::Duration::from_secs(1)))
        .up_to_n_times(calls)
        .mount(&gateway.upstream)
        .await;
    Mock::given(method("POST"))
        .respond_with(answer(json!({"input_tokens": 0, "output_tokens": 0})))
        .mount(&gateway.upstream)
        .await;
}

/// A call its client leaves before the provider answers holds its budget while it runs on, as in
/// Python, and once it is charged what it cost the rest of its hold is given back.
#[tokio::test(flavor = "multi_thread")]
async fn with_the_reservation_on_a_call_its_client_leaves_holds_its_budget_until_it_ends() {
    let usage = json!({"input_tokens": 1, "output_tokens": 1});
    let gateway = Gateway::start(
        json!({"max_budget": 10.0, "spend": 9.99}),
        PRICED,
        usage.clone(),
        false,
    )
    .await;
    answers_slowly(&gateway, 1, usage).await;
    let large = json!({"max_tokens": 64000});

    leave_before_the_answer(&gateway, large.clone()).await;
    let while_it_runs = gateway.send_with(large.clone()).await;
    let mut once_it_ended = while_it_runs.clone();
    for _ in 0..250 {
        if matches!(once_it_ended, Outcome::Rust(200, _)) {
            break;
        }
        tokio::time::sleep(std::time::Duration::from_millis(20)).await;
        once_it_ended = gateway.send_with(large.clone()).await;
    }
    gateway.close().await;

    assert!(
        matches!(while_it_runs, Outcome::Rust(422, _)),
        "{while_it_runs:?}"
    );
    assert!(
        matches!(once_it_ended, Outcome::Rust(200, _)),
        "{once_it_ended:?}"
    );
}

/// Two calls whose clients leave before the answer spend a budget of one and a half answers, so
/// a client that gives up early cannot spend past it.
#[tokio::test(flavor = "multi_thread")]
async fn with_the_reservation_on_calls_their_clients_leave_spend_the_keys_budget() {
    let usage = json!({"input_tokens": INPUT_TOKENS, "output_tokens": CUT_TEXT_TOKENS});
    let budget = 1.5 * whole_response_cost();
    let gateway = Gateway::start(
        json!({"max_budget": budget, "spend": 0.0}),
        PRICED,
        usage.clone(),
        false,
    )
    .await;
    answers_slowly(&gateway, 2, usage).await;

    for _ in 0..2 {
        leave_before_the_answer(&gateway, json!({})).await;
    }
    let spent = 2.0 * whole_response_cost();
    let charged = spend_once_charged(&gateway, &json!({}), None, spent).await;
    gateway.close().await;

    assert!((charged - spent).abs() < 1e-12, "{charged} is not {spent}");
}

/// The calls a gateway serves before it answers one any other way, and that answer. The spend log
/// charges a served call after its answer is sent, so a call right behind it can still be served.
async fn served_until_refused(gateway: &Gateway, extra: &Value) -> (usize, Option<Outcome>) {
    for served in 0..100 {
        let outcome = gateway.send_with(extra.clone()).await;
        if !matches!(outcome, Outcome::Rust(200, _)) {
            return (served, Some(outcome));
        }
        tokio::time::sleep(std::time::Duration::from_millis(20)).await;
    }
    (100, None)
}

/// A key's own calls spend it past its budget: the spend log charges what each served call cost,
/// and a later call reads that charge and is refused before it reaches the provider.
#[tokio::test(flavor = "multi_thread")]
async fn a_key_under_its_budget_is_refused_once_its_rust_calls_spend_past_it() {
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

/// A group of the priced model whose provider reports no tokens, so its calls charge nothing and
/// probing the key's budget with them leaves it as it was.
const PROBE: &str = "budget-probe";

/// The text the provider streams. Python's `litellm.token_counter(model="claude-haiku-5-5",
/// text=CUT_TEXT, count_response_tokens=True)` in Python at commit 11142e93c16 counts it as 12 tokens.
const CUT_TEXT: &str = "Hello there, this answer was cut short by the client.";
const CUT_TEXT_TOKENS: u64 = 12;
const INPUT_TOKENS: u64 = 40_000;

fn frame(event: &str, data: Value) -> String {
    format!("event: {event}\ndata: {data}\n\n")
}

fn message_start() -> String {
    started_with(INPUT_TOKENS, 2)
}

/// A `message_start` that reports `input_tokens` and `output_tokens`.
fn started_with(input_tokens: u64, output_tokens: u64) -> String {
    frame(
        "message_start",
        json!({"type": "message_start", "message": {
            "id": "msg_1", "type": "message", "role": "assistant", "model": "claude-haiku-5-5",
            "content": [], "stop_reason": null,
            "usage": {"input_tokens": input_tokens, "output_tokens": output_tokens}
        }}),
    )
}

/// Thinking whose count tells the tokenizer apart: `litellm.token_counter(text=THOUGHT,
/// count_response_tokens=True)`, which counts with no model as Python counts thinking, gives 52 and
/// the same under `model="claude-haiku-5-5"` gives 51, in Python at commit bec9523a8b1.
const THOUGHT: &str = "The quick brown fox jumps over the lazy dog. \u{dc}n\u{ef}c\u{f8}d\u{e9} and code: `fn main() { println!(\"hi\"); }` with numbers 1234567890 and JSON {\"a\": [1, 2, 3]}.";

/// A thinking block cut short in its thinking.
fn thought() -> Vec<String> {
    vec![
        message_start(),
        frame(
            "content_block_start",
            json!({"type": "content_block_start", "index": 0, "content_block": {"type": "thinking", "thinking": "", "signature": ""}}),
        ),
        frame(
            "content_block_delta",
            json!({"type": "content_block_delta", "index": 0, "delta": {"type": "thinking_delta", "thinking": THOUGHT}}),
        ),
    ]
}

/// A web search, its result and text cut short.
fn searched() -> Vec<String> {
    vec![
        message_start(),
        frame(
            "content_block_start",
            json!({"type": "content_block_start", "index": 0, "content_block": {"type": "server_tool_use", "id": "srvtoolu_01", "name": "web_search", "input": {}}}),
        ),
        frame(
            "content_block_delta",
            json!({"type": "content_block_delta", "index": 0, "delta": {"type": "input_json_delta", "partial_json": "{\"query\": \"weather in Paris\"}"}}),
        ),
        frame(
            "content_block_stop",
            json!({"type": "content_block_stop", "index": 0}),
        ),
        frame(
            "content_block_start",
            json!({"type": "content_block_start", "index": 1, "content_block": {"type": "web_search_tool_result", "tool_use_id": "srvtoolu_01", "content": [{"type": "web_search_result", "url": "https://example.com", "title": "Paris weather", "encrypted_content": "abc", "page_age": null}]}}),
        ),
        frame(
            "content_block_stop",
            json!({"type": "content_block_stop", "index": 1}),
        ),
        frame(
            "content_block_start",
            json!({"type": "content_block_start", "index": 2, "content_block": {"type": "text", "text": ""}}),
        ),
        frame(
            "content_block_delta",
            json!({"type": "content_block_delta", "index": 2, "delta": {"type": "text_delta", "text": CUT_TEXT}}),
        ),
    ]
}

fn text_block() -> Vec<String> {
    vec![
        frame(
            "content_block_start",
            json!({"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}}),
        ),
        frame(
            "content_block_delta",
            json!({"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": CUT_TEXT}}),
        ),
    ]
}

/// The end of an answer that reports `output_tokens` in its final usage.
fn response_end(output_tokens: u64) -> Vec<String> {
    vec![
        frame(
            "content_block_stop",
            json!({"type": "content_block_stop", "index": 0}),
        ),
        frame(
            "message_delta",
            json!({"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": output_tokens}}),
        ),
        frame("message_stop", json!({"type": "message_stop"})),
    ]
}

/// A whole answer: `message_start`, the text, and a final usage of `output_tokens`.
fn whole(output_tokens: u64) -> Vec<String> {
    [
        vec![message_start()],
        text_block(),
        response_end(output_tokens),
    ]
    .concat()
}

/// What a provider streams: its frames, each its own chunk, and whether it then ends or sends
/// nothing more.
#[derive(Clone, Debug)]
struct Streamed {
    frames: Vec<String>,
    stalls: bool,
}

impl Streamed {
    fn ending(frames: Vec<String>) -> Self {
        Self {
            frames,
            stalls: false,
        }
    }

    fn stalling(frames: Vec<String>) -> Self {
        Self {
            frames,
            stalls: true,
        }
    }
}

/// Serves `streamed` to every request, as a provider answers `/v1/messages` with a stream.
async fn streaming_provider(streamed: Streamed) -> String {
    let app = axum::Router::new().fallback(move || {
        let Streamed { frames, stalls } = streamed.clone();
        async move {
            let chunks = futures_util::stream::iter(frames)
                .map(|frame| Ok::<_, std::convert::Infallible>(axum::body::Bytes::from(frame)));
            let body = match stalls {
                true => Body::from_stream(chunks.chain(futures_util::stream::pending())),
                false => Body::from_stream(chunks),
            };
            axum::response::Response::builder()
                .header("content-type", "text/event-stream")
                .body(body)
                .unwrap()
        }
    });
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    tokio::spawn(async move { axum::serve(listener, app).await });
    format!("http://{address}")
}

/// How a client reads a streamed answer.
#[derive(Clone, Copy, Debug)]
enum Reading {
    ToTheEnd,
    /// It drops the answer once it read a frame holding the text.
    DroppedAfter(&'static str),
    /// It drops the call before the answer's head arrives.
    DroppedBeforeTheResponse,
}

/// What a probe of the key's budget found: Python's budget error, which names what the key was
/// charged, or a served call while the key is under its budget.
#[derive(Debug, PartialEq)]
enum Probed {
    Refused(String),
    Served,
}

/// A gateway that serves [`KEY`], under `max_budget`, the priced [`PRICED`] group from a provider
/// that streams `streamed`, and the [`PROBE`] group from a provider that streams whole answers
/// reporting no tokens. Each group retries once, so its stream is held until it sends content.
struct StreamingGateway {
    _held: keys::Held,
    config: Config,
    state: AppState,
    admit: Arc<Admit>,
}

impl StreamingGateway {
    async fn start(streamed: Streamed, max_budget: f64) -> Self {
        litellm_gateway::install_crypto_provider();
        let held = keys::Held::holding(KEY, json!({"max_budget": max_budget, "spend": 0.0})).await;
        let group = |name: &str, upstream: String| {
            format!(
                "  - model_name: {name}\n    litellm_params:\n      model: anthropic/claude-haiku-5-5\n      api_base: {upstream}\n      api_key: provider-key\n"
            )
        };
        let config = Config::from_yaml(&format!(
            "model_list:\n{}{}router_settings:\n  num_retries: 1\ngeneral_settings:\n  master_key: gateway-key\n  database_url: {}\n  disable_budget_reservation: true\n",
            group("claude-haiku-5-5", streaming_provider(streamed).await),
            group(
                PROBE,
                streaming_provider(Streamed::ending(
                    [vec![started_with(0, 0)], text_block(), response_end(0)].concat()
                ))
                .await
            ),
            held.url(),
        ))
        .unwrap();
        let state = AppState::build(&config, &Environment::default())
            .await
            .unwrap();
        let admit = Arc::new(Admit::new(
            &config,
            &state,
            StoredConfig::Unused,
            litellm_gateway::Companion::Python,
        ));
        Self {
            _held: held,
            config,
            state,
            admit,
        }
    }

    /// Sends a streamed call to `group` from [`KEY`] and reads its answer as `reading` says, or
    /// the status of an answer that is no stream.
    async fn stream(&self, group: &str, reading: Reading) -> Result<(), (u16, String)> {
        let request = Request::post("/v1/messages")
            .header("authorization", format!("Bearer {KEY}"))
            .header("content-type", "application/json")
            .body(Body::from(
                json!({"model": group, "max_tokens": 16, "stream": true, "messages": [{"role": "user", "content": "hi"}]})
                    .to_string(),
            ))
            .unwrap();
        let admitted = match self.admit.clone().admit(request).await {
            Ok(admitted) => admitted,
            Err((_, reason)) => return Err((0, <&str>::from(reason.why).to_owned())),
        };
        let outcome = litellm_gateway::router(self.state.clone(), &self.config).oneshot(admitted);
        let response = match reading {
            Reading::DroppedBeforeTheResponse => {
                let timed_out =
                    tokio::time::timeout(std::time::Duration::from_millis(300), outcome).await;
                assert!(
                    timed_out.is_err(),
                    "the answer arrived before it was dropped"
                );
                return Ok(());
            }
            Reading::ToTheEnd | Reading::DroppedAfter(_) => outcome.await.unwrap(),
        };
        let status = response.status().as_u16();
        if status != 200 {
            let body = to_bytes(response.into_body(), usize::MAX).await.unwrap();
            return Err((status, String::from_utf8(body.to_vec()).unwrap()));
        }
        let mut body = response.into_body();
        while let Some(frame) = body.frame().await {
            let frame = frame.unwrap().into_data().unwrap_or_default();
            if let Reading::DroppedAfter(text) = reading
                && String::from_utf8_lossy(&frame).contains(text)
            {
                return Ok(());
            }
        }
        Ok(())
    }

    /// Probes the key's budget with calls that charge nothing, until one is refused or the
    /// charges of the calls before had time to land.
    async fn probe(&self) -> Probed {
        for _ in 0..40 {
            tokio::time::sleep(std::time::Duration::from_millis(50)).await;
            if let Err((422, refused)) = self.stream(PROBE, Reading::ToTheEnd).await {
                return Probed::Refused(refused);
            }
        }
        Probed::Served
    }
}

/// What a key with a budget its first charge spends past was charged for one call to [`PRICED`]
/// read as `reading` from a provider that streams `streamed`.
async fn charged(streamed: Streamed, reading: Reading) -> Probed {
    let gateway = StreamingGateway::start(streamed, 1e-9).await;
    let sent = gateway.stream("claude-haiku-5-5", reading).await;
    assert_eq!(sent, Ok(()));
    let probed = gateway.probe().await;
    gateway.state.close().await;
    probed
}

/// A streamed call its client drops, or its provider ends before its final usage, charges the key
/// what Python charges for it: the whole answer once the final usage was read, `message_start`'s
/// input with no output for a stream dropped while it was held before any content, and the
/// input with the text counted for one cut short after its text. Each is held to a call whose
/// stream reports that usage itself and is read to its end.
#[rstest]
#[case::dropped_after_its_final_usage(
    Streamed::ending(whole(CUT_TEXT_TOKENS)),
    Reading::DroppedAfter("message_delta"),
    whole(CUT_TEXT_TOKENS)
)]
#[case::dropped_while_held_before_any_content(
    Streamed::stalling(vec![message_start()]),
    Reading::DroppedBeforeTheResponse,
    [vec![message_start()], response_end(0)].concat()
)]
#[case::cut_short_by_its_provider_after_its_text(
    Streamed::ending([vec![message_start()], text_block()].concat()),
    Reading::ToTheEnd,
    whole(CUT_TEXT_TOKENS)
)]
#[tokio::test(flavor = "multi_thread")]
async fn a_streamed_call_cut_short_charges_the_key_what_python_charges(
    #[case] streamed: Streamed,
    #[case] reading: Reading,
    #[case] reported: Vec<String>,
) {
    let charged_for_the_cut = charged(streamed, reading).await;
    let charged_for_the_report = charged(Streamed::ending(reported), Reading::ToTheEnd).await;

    assert!(
        matches!(charged_for_the_report, Probed::Refused(_)),
        "{charged_for_the_report:?}"
    );
    assert_eq!(charged_for_the_cut, charged_for_the_report);
}

/// What one whole answer of [`PRICED`] costs, at the bundled cost map's rates.
fn whole_response_cost() -> f64 {
    let cost_map = litellm_model_catalog::CostMap::from_bundled();
    let row = cost_map.catalog().get("claude-haiku-5-5").unwrap();
    let rate = |key: &str| row[key].as_f64().unwrap();
    INPUT_TOKENS as f64 * rate("input_cost_per_token")
        + CUT_TEXT_TOKENS as f64 * rate("output_cost_per_token")
}

/// A streamed call charges the key once however its client leaves it: after one call the key is
/// under a budget of one and a half answers, and the second call spends it past.
#[rstest]
#[case::read_to_its_end(Reading::ToTheEnd)]
#[case::dropped_after_its_final_usage(Reading::DroppedAfter("message_delta"))]
#[case::dropped_after_message_stop(Reading::DroppedAfter("message_stop"))]
#[tokio::test(flavor = "multi_thread")]
async fn a_streamed_call_charges_the_key_once_however_its_client_leaves(#[case] reading: Reading) {
    let gateway = StreamingGateway::start(
        Streamed::ending(whole(CUT_TEXT_TOKENS)),
        1.5 * whole_response_cost(),
    )
    .await;

    let first = gateway.stream("claude-haiku-5-5", reading).await;
    let after_one = gateway.probe().await;
    let second = gateway.stream("claude-haiku-5-5", reading).await;
    let after_two = gateway.probe().await;
    gateway.state.close().await;

    assert_eq!(
        (first, second, &after_one),
        (Ok(()), Ok(()), &Probed::Served)
    );
    assert!(matches!(after_two, Probed::Refused(_)), "{after_two:?}");
}

/// A call dropped before anything of its stream was read, or after its stream carried the
/// provider's error, charges nothing, as Python logs no success for either.
#[rstest]
#[case::dropped_before_anything_was_read(
    Streamed::stalling(Vec::new()),
    Reading::DroppedBeforeTheResponse
)]
#[case::dropped_after_the_providers_error(
    Streamed::stalling(
        [
            vec![message_start()],
            text_block(),
            vec![frame("error", json!({"type": "error", "error": {"type": "overloaded_error", "message": "busy"}}))],
        ]
        .concat()
    ),
    Reading::DroppedAfter("overloaded_error")
)]
#[tokio::test(flavor = "multi_thread")]
async fn a_streamed_call_dropped_before_it_was_read_or_after_its_failure_charges_nothing(
    #[case] streamed: Streamed,
    #[case] reading: Reading,
) {
    assert_eq!(charged(streamed, reading).await, Probed::Served);
}

/// A call its client leaves before the provider answers is charged what the answer costs, as
/// Python charges it, so a client that gives up early cannot spend past the key's budget.
#[rstest]
#[case::a_complete_answer(false)]
#[case::a_stream(true)]
#[tokio::test(flavor = "multi_thread")]
async fn a_call_its_client_leaves_before_the_answer_spends_the_keys_budget(#[case] stream: bool) {
    let gateway = Gateway::start(
        json!({"max_budget": 1e-9, "spend": 0.0}),
        PRICED,
        json!({"input_tokens": 1, "output_tokens": 1}),
        true,
    )
    .await;
    gateway.upstream.reset().await;
    let answer = match stream {
        true => ResponseTemplate::new(200)
            .set_body_raw(whole(CUT_TEXT_TOKENS).concat(), "text/event-stream"),
        false => ResponseTemplate::new(200).set_body_json(json!({
            "id": "msg_1", "type": "message", "role": "assistant", "model": "claude-haiku-5-5",
            "content": text(), "stop_reason": "end_turn",
            "usage": {"input_tokens": INPUT_TOKENS, "output_tokens": CUT_TEXT_TOKENS}
        })),
    };
    Mock::given(method("POST"))
        .respond_with(answer.set_delay(std::time::Duration::from_millis(500)))
        .up_to_n_times(1)
        .mount(&gateway.upstream)
        .await;
    Mock::given(method("POST"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "id": "msg_2", "type": "message", "role": "assistant", "model": "claude-haiku-5-5",
            "content": text(), "stop_reason": "end_turn",
            "usage": {"input_tokens": 0, "output_tokens": 0}
        })))
        .mount(&gateway.upstream)
        .await;

    tokio::select! {
        answered = gateway.send_with(json!({"stream": stream})) => {
            panic!("answered before the client left: {answered:?}")
        }
        () = async {
            while gateway.upstream.received_requests().await.unwrap().is_empty() {
                tokio::time::sleep(std::time::Duration::from_millis(5)).await;
            }
        } => {}
    }
    let spent = whole_response_cost();
    let charged = spend_once_charged(&gateway, &json!({}), None, spent).await;
    gateway.close().await;

    assert!((charged - spent).abs() < 1e-12, "{charged} is not {spent}");
}

/// The spend a Rust refusal says the key holds.
fn current_cost(outcome: &Outcome) -> Option<f64> {
    let Outcome::Rust(_, body) = outcome else {
        return None;
    };
    current_cost_in(body)
}

/// The spend a refusal's body says the key holds.
fn current_cost_in(body: &str) -> Option<f64> {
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

/// The spend a refusal says the key holds once it reaches `spent`, or the last one read. A served
/// call is charged after its response is sent, so the first refusal can come while the calls served
/// ahead of it are still being charged.
async fn spend_once_charged(
    gateway: &Gateway,
    extra: &Value,
    refused: Option<&Outcome>,
    spent: f64,
) -> f64 {
    let mut charged = refused.and_then(current_cost).unwrap_or(f64::NAN);
    for _ in 0..250 {
        if (charged - spent).abs() < 1e-12 {
            break;
        }
        tokio::time::sleep(std::time::Duration::from_millis(20)).await;
        charged = current_cost(&gateway.send_with(extra.clone()).await).unwrap_or(f64::NAN);
    }
    charged
}

/// A budgeted key's call with thinking or web search stays in Rust: each one reaches the provider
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
    let gateway = Gateway::serving(
        json!({"max_budget": 0.000001, "spend": 0.0}),
        PRICED,
        content,
        usage,
        true,
    )
    .await;

    let (served, refused) = served_until_refused(&gateway, &extra).await;
    let charged =
        spend_once_charged(&gateway, &extra, refused.as_ref(), cost * served as f64).await;
    let sent = gateway.close().await;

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

/// A budgeted key's stream with thinking or a web search, cut short before its final usage, charges
/// what Python charges for it, so the key's next call is refused. `cost` is what Python at commit bec9523a8b1
/// charged for the same frames on 2026-11-29 with the bundled cost map:
/// `AnthropicPassthroughLoggingHandler._compute_response_cost` of
/// `_build_streaming_response_for_logging(all_chunks=<the frames>, model="claude-haiku-5-5")`, which
/// is the input with 52 output tokens for the thinking and 46 for the search and its text.
#[rstest]
#[case::dropped_mid_thinking(
    Streamed::stalling(thought()),
    Reading::DroppedAfter("thinking_delta"),
    0.004026
)]
#[case::cut_short_by_its_provider_mid_thinking(
    Streamed::ending(thought()),
    Reading::ToTheEnd,
    0.004026
)]
#[case::cut_short_after_a_web_search_and_its_text(
    Streamed::ending(searched()),
    Reading::ToTheEnd,
    0.004023
)]
#[tokio::test(flavor = "multi_thread")]
async fn a_thinking_or_web_search_stream_cut_short_charges_what_python_charges(
    #[case] streamed: Streamed,
    #[case] reading: Reading,
    #[case] cost: f64,
) {
    let probed = charged(streamed, reading).await;

    let charged = match &probed {
        Probed::Refused(body) => current_cost_in(body),
        Probed::Served => None,
    };
    assert!(
        charged.is_some_and(|charged| (charged - cost).abs() < 1e-12),
        "{probed:?}"
    );
}
