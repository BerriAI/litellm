//! Decisions calls through the route, against a scripted upstream

use std::sync::{Arc, Mutex};
use std::time::Duration;

use futures_util::{FutureExt, future::BoxFuture};
use litellm_auth::{AuthServices, VertexParams};
use litellm_auth_gcp::{google::OnGce, vertex::VertexLoginService};
use litellm_cost::candidates::{TokenCall, TokenPricing, price_token_call};
use litellm_cost::receipt::Receipt;
use litellm_host::interceptors::{
    Cost, ExecutionFacts, Interceptors, RawResponse, RequestContext, WireRequest,
};
use litellm_http::media::MediaFetcher;
use litellm_inference::pricing::PricingIdentity;
use litellm_inference_decisions::{
    DecisionsProvider, DecisionsRoute, Error,
    credentials::{Headers, HostCredentials, UnsignedRequest},
    types::{
        CatalogFacts, DecisionsBody, DecisionsReply, DecisionsRequest, DecisionsResponseBody,
        DeploymentCapabilities,
    },
};
use litellm_inference_testing::{RecordingSecrets, http_config, provider_http, resources};
use litellm_llms::{
    ErrorDetail,
    base_llm::decisions::error::{DecisionsRefusal, RequestFault},
};
use litellm_secret_value::SecretValue;
use rstest::{fixture, rstest};
use serde_json::{Value, json};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use wiremock::{Mock, MockServer, Request, ResponseTemplate, matchers::any};

const UNREACHABLE_BASE: &str = "http://127.0.0.1:1";
const API_KEY: &str = "<API_KEY>";

fn route(secrets: RecordingSecrets) -> DecisionsRoute {
    route_with_auth(secrets, AuthServices::default())
}

fn route_with_auth(secrets: RecordingSecrets, auth: AuthServices) -> DecisionsRoute {
    let resources = resources();
    let http = provider_http(&resources, &http_config());
    DecisionsRoute::new(
        http.clone(),
        MediaFetcher::for_test(http),
        Arc::new(auth),
        Arc::new(secrets),
    )
}

async fn upstream(response: ResponseTemplate) -> MockServer {
    let server = MockServer::start().await;
    Mock::given(any())
        .respond_with(response)
        .mount(&server)
        .await;
    server
}

async fn sent(server: &MockServer) -> Vec<Request> {
    server.received_requests().await.unwrap()
}

/// The `authorization` header `key` is sent in
fn bearer(key: &str) -> String {
    format!("Bearer {key}")
}

fn systemone(body: Value) -> DecisionsBody {
    DecisionsBody::SystemOne(serde_json::from_value(body).unwrap())
}

fn openai(body: Value) -> DecisionsBody {
    DecisionsBody::OpenAi(serde_json::from_value(body).unwrap())
}

#[fixture]
fn call() -> DecisionsRequest {
    DecisionsRequest {
        body: systemone(json!({
            "model": "judge",
            "state": "the ticket",
            "questions": {"urgent": {"type": "noul", "instructions": "Is it urgent?"}},
        })),
        model: "hosted_vllm/judge-1".to_owned(),
        custom_llm_provider: None,
        api_base: Some(UNREACHABLE_BASE.to_owned()),
        api_key: Some(SecretValue::new(API_KEY)),
        extra_headers: Vec::new(),
        provider_specific_header: None,
        timeout: None,
        connect_timeout: None,
        caller_drop_params: false,
        drop_params: false,
        deployment: DeploymentCapabilities::default(),
        catalog: CatalogFacts::default(),
        vertex: VertexParams::default(),
        pricing: None,
    }
}

async fn decide(request: DecisionsRequest) -> Result<DecisionsReply, Error> {
    route(RecordingSecrets::empty())
        .execute(request, &(), None)
        .await
}

fn refusal(error: Error) -> DecisionsRefusal {
    match error {
        Error::Llm(litellm_llms::Error::InvalidRequest(ErrorDetail::Decisions(refusal))) => refusal,
        other => panic!("expected a refusal, got {other:?}"),
    }
}

fn systemone_answers(answers: Value) -> ResponseTemplate {
    ResponseTemplate::new(200).set_body_json(json!({
        "model": "judge-1",
        "answers": answers,
        "usage": {"input_tokens": 12, "output_tokens": 3},
    }))
}

#[rstest]
#[tokio::test]
async fn a_system_one_call_is_sent_on_and_answered_in_system_one(mut call: DecisionsRequest) {
    let server = upstream(systemone_answers(
        json!({"urgent": {"type": "noul", "noul": 0.9}}),
    ))
    .await;
    call.api_base = Some(format!("{}/v1", server.uri()));
    call.extra_headers = vec![("x-trace".to_owned(), " 7 ".to_owned())];

    let reply = decide(call).await.unwrap();

    let [request] = <[Request; 1]>::try_from(sent(&server).await).unwrap();
    assert_eq!(request.url.path(), "/v1/systemone");
    assert_eq!(request.headers["authorization"], bearer(API_KEY));
    assert_eq!(request.headers["x-trace"], "7");
    assert_eq!(
        serde_json::from_slice::<Value>(&request.body).unwrap(),
        json!({
            "model": "judge-1",
            "state": "the ticket",
            "questions": {"urgent": {"type": "noul", "instructions": "Is it urgent?"}},
        })
    );
    let DecisionsResponseBody::SystemOne(body) = &reply.body else {
        panic!("expected a System One response");
    };
    assert_eq!(
        serde_json::to_value(body).unwrap(),
        json!({"model": "judge-1", "answers": {"urgent": {"type": "noul", "noul": 0.9}}, "usage": {"input_tokens": 12, "output_tokens": 3}})
    );
    assert_eq!(
        (reply.custom_llm_provider, reply.model.as_str()),
        ("hosted_vllm", "judge-1")
    );
}

#[rstest]
#[tokio::test]
async fn an_openai_call_is_answered_in_the_openai_format(mut call: DecisionsRequest) {
    let server = upstream(ResponseTemplate::new(200).set_body_json(json!({
        "model": "gpt-decide",
        "answers": [{"type": "predicate", "name": null, "probability": 0.25}],
        "usage": {"input_tokens": 5, "output_tokens": 1, "total_tokens": 6},
    })))
    .await;
    call.model = "openai/gpt-decide".to_owned();
    call.api_base = Some(server.uri());
    call.body = openai(json!({
        "model": "decider",
        "input": "the ticket",
        "questions": [{"type": "predicate", "instructions": "Is it urgent?"}],
    }));

    let reply = decide(call).await.unwrap();

    let [request] = <[Request; 1]>::try_from(sent(&server).await).unwrap();
    assert_eq!(request.url.path(), "/v1/decisions");
    let DecisionsResponseBody::OpenAi(body) = &reply.body else {
        panic!("expected an OpenAI response");
    };
    assert_eq!(
        serde_json::to_value(&body.answers).unwrap()[0]["probability"],
        json!(0.25)
    );
}

#[rstest]
#[tokio::test]
async fn a_box_question_the_deployment_cannot_answer_is_refused(mut call: DecisionsRequest) {
    call.body = systemone(json!({
        "model": "judge",
        "state": "s",
        "questions": {"where": {"type": "box", "instructions": "Find the logo"}},
    }));

    let error = decide(call).await.unwrap_err();

    assert_eq!(
        refusal(error),
        DecisionsRefusal::UnsupportedParams {
            provider: "hosted_vllm".to_owned(),
            model: "hosted_vllm/judge-1".to_owned(),
            names: vec!["box questions"],
        }
    );
}

#[rstest]
#[tokio::test]
async fn with_drop_params_a_dropped_question_is_answered_with_a_refusal(
    mut call: DecisionsRequest,
) {
    let server = upstream(ResponseTemplate::new(200).set_body_json(json!({
        "model": "gpt-decide",
        "answers": [{"type": "predicate", "name": null, "probability": 0.5}],
        "usage": {"input_tokens": 5, "output_tokens": 1, "total_tokens": 6},
    })))
    .await;
    call.model = "openai/gpt-decide".to_owned();
    call.api_base = Some(server.uri());
    call.drop_params = true;
    call.body = openai(json!({
        "model": "decider",
        "input": "the ticket",
        "questions": [
            {"type": "box", "instructions": "Find the logo"},
            {"type": "predicate", "instructions": "Is it urgent?"},
        ],
    }));

    let reply = decide(call).await.unwrap();

    let [request] = <[Request; 1]>::try_from(sent(&server).await).unwrap();
    let sent_questions =
        serde_json::from_slice::<Value>(&request.body).unwrap()["questions"].clone();
    assert_eq!(
        sent_questions,
        json!([{"type": "predicate", "instructions": "Is it urgent?"}])
    );
    let DecisionsResponseBody::OpenAi(body) = &reply.body else {
        panic!("expected an OpenAI response");
    };
    let answers = serde_json::to_value(&body.answers).unwrap();
    assert_eq!(answers[0]["type"], json!("refusal"), "{answers}");
    assert_eq!(answers[1]["probability"], json!(0.5), "{answers}");
}

#[rstest]
#[tokio::test]
async fn with_drop_params_dropping_every_question_is_refused(mut call: DecisionsRequest) {
    call.drop_params = true;
    call.body = systemone(json!({
        "model": "judge",
        "state": "s",
        "questions": {"where": {"type": "box", "instructions": "Find the logo"}},
    }));

    let error = decide(call).await.unwrap_err();

    assert!(matches!(
        refusal(error),
        DecisionsRefusal::NothingLeftAfterDrop {
            missing: "questions to answer",
            ..
        }
    ));
}

#[rstest]
#[case::catalog_says_yes(None, true, true)]
#[case::deployment_says_no(Some(false), true, false)]
#[case::deployment_says_yes(Some(true), false, true)]
#[tokio::test]
async fn box_support_comes_from_the_deployment_then_the_catalog(
    mut call: DecisionsRequest,
    #[case] deployment: Option<bool>,
    #[case] catalog: bool,
    #[case] sent_on: bool,
) {
    let server = upstream(systemone_answers(json!({"where": {"type": "box", "box": {"top": 0, "bottom": 1, "left": 0, "right": 1}, "confidence": 0.5}}))).await;
    call.api_base = Some(server.uri());
    call.deployment.supports_box_questions = deployment;
    call.catalog.supports_box_questions = catalog;
    call.body = systemone(json!({
        "model": "judge",
        "state": "s",
        "questions": {"where": {"type": "box", "instructions": "Find the logo"}},
    }));

    let result = decide(call).await;

    let sent_questions: Vec<Value> = sent(&server)
        .await
        .iter()
        .map(|request| serde_json::from_slice::<Value>(&request.body).unwrap()["questions"].clone())
        .collect();
    let expected = json!({"where": {"type": "box", "instructions": "Find the logo"}});
    match sent_on {
        true => {
            assert_eq!(sent_questions, vec![expected]);
            let DecisionsResponseBody::SystemOne(body) = &result.unwrap().body else {
                panic!("expected a System One response");
            };
            assert_eq!(
                serde_json::to_value(&body.answers).unwrap()["where"]["confidence"],
                json!(0.5)
            );
        }
        false => {
            assert!(sent_questions.is_empty());
            assert!(matches!(
                refusal(result.unwrap_err()),
                DecisionsRefusal::UnsupportedParams { .. }
            ));
        }
    }
}

#[rstest]
#[tokio::test]
async fn an_invalid_header_is_refused_without_drop_params(mut call: DecisionsRequest) {
    call.extra_headers = vec![("x bad".to_owned(), "1".to_owned())];

    let error = decide(call).await.unwrap_err();

    assert_eq!(
        refusal(error),
        DecisionsRefusal::Invalid(RequestFault::Header {
            name: "x".to_owned()
        })
    );
}

#[rstest]
#[case::unknown_provider("ollama_chat/judge-1")]
#[case::no_provider("judge")]
#[tokio::test]
async fn a_provider_not_ported_is_declined(mut call: DecisionsRequest, #[case] model: &str) {
    call.model = model.to_owned();

    let error = decide(call).await.unwrap_err();

    assert!(error.as_declined().is_some(), "got {error:?}");
}

#[rstest]
#[tokio::test]
async fn the_reply_names_the_base_the_call_was_sent_to(mut call: DecisionsRequest) {
    let server = upstream(systemone_answers(
        json!({"urgent": {"type": "noul", "noul": 0.9}}),
    ))
    .await;
    call.api_base = None;

    let reply = route(RecordingSecrets::new([(
        "HOSTED_VLLM_API_BASE",
        server.uri().as_str(),
    )]))
    .execute(call, &(), None)
    .await
    .unwrap();

    assert_eq!(reply.api_base, server.uri());
}

#[rstest]
#[tokio::test]
async fn eevo_reads_its_key_and_base_from_the_environment(mut call: DecisionsRequest) {
    let server = upstream(systemone_answers(
        json!({"urgent": {"type": "noul", "noul": 0.9}}),
    ))
    .await;
    call.model = "eevo/eevo-1".to_owned();
    call.api_key = None;
    call.api_base = None;

    route(RecordingSecrets::new([
        ("EEVO_API_KEY", "env-key"),
        ("EEVO_API_BASE", server.uri().as_str()),
    ]))
    .execute(call, &(), None)
    .await
    .unwrap();

    let [request] = <[Request; 1]>::try_from(sent(&server).await).unwrap();
    assert_eq!(request.url.path(), "/v1/systemone");
    assert_eq!(request.headers["authorization"], bearer("env-key"));
}

#[rstest]
#[tokio::test]
async fn the_key_comes_from_the_environment_and_is_required(mut call: DecisionsRequest) {
    call.model = "eu_jev/judge-1".to_owned();
    call.api_key = None;

    let missing = decide(call.clone()).await.unwrap_err();
    let server = upstream(systemone_answers(
        json!({"urgent": {"type": "noul", "noul": 0.9}}),
    ))
    .await;
    call.api_base = Some(server.uri());
    let found = route(RecordingSecrets::new([("EU_JEV_API_KEY", "env-key")]))
        .execute(call, &(), None)
        .await
        .unwrap();

    assert!(matches!(
        missing,
        Error::Auth(litellm_auth::Error::MissingApiKey { .. })
    ));
    assert_eq!(found.custom_llm_provider, "eu_jev");
    let [request] = <[Request; 1]>::try_from(sent(&server).await).unwrap();
    assert_eq!(request.headers["authorization"], bearer("env-key"));
}

#[rstest]
#[tokio::test]
async fn an_upstream_failure_keeps_its_status(mut call: DecisionsRequest) {
    let server = upstream(ResponseTemplate::new(429).set_body_string("slow down")).await;
    call.api_base = Some(server.uri());

    let error = decide(call).await.unwrap_err();

    assert_eq!(error.upstream_response(), Some((429, "slow down")));
}

/// The listener takes the connection and never answers the TLS handshake, so only the limit on connecting ends the call
#[rstest]
#[tokio::test]
async fn a_connection_that_does_not_open_ends_at_the_calls_own_limit(mut call: DecisionsRequest) {
    let silent = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    call.api_base = Some(format!("https://{}", silent.local_addr().unwrap()));
    call.connect_timeout = Some(Duration::from_millis(50));
    call.timeout = Some(Duration::from_secs(3));

    let error = decide(call).await.unwrap_err();

    assert!(
        matches!(&error, Error::Http(error) if error.is_connect_timeout()),
        "got {error:?}"
    );
}

#[rstest]
#[tokio::test]
async fn a_response_missing_confidence_is_an_invalid_response(mut call: DecisionsRequest) {
    let server = upstream(systemone_answers(
        json!({"pick": {"type": "choice", "choice": "a"}}),
    ))
    .await;
    call.api_base = Some(server.uri());
    call.body = systemone(json!({
        "model": "judge",
        "state": "s",
        "questions": {"pick": {"type": "choice", "criteria": {"a": null, "b": null}}},
    }));

    let error = decide(call).await.unwrap_err();

    assert!(
        matches!(error, Error::Llm(litellm_llms::Error::InvalidResponse(_))),
        "got {error:?}"
    );
}

#[rstest]
#[tokio::test]
async fn a_remote_image_is_sent_inline_to_a_provider_that_needs_it(mut call: DecisionsRequest) {
    let server = MockServer::start().await;
    Mock::given(wiremock::matchers::path("/cat.png"))
        .respond_with(
            ResponseTemplate::new(200).set_body_raw(vec![0x89, b'P', b'N', b'G'], "image/png"),
        )
        .mount(&server)
        .await;
    Mock::given(wiremock::matchers::path("/v1/systemone"))
        .respond_with(systemone_answers(
            json!({"urgent": {"type": "noul", "noul": 0.1}}),
        ))
        .mount(&server)
        .await;
    call.api_base = Some(server.uri());
    call.body = systemone(json!({
        "model": "judge",
        "state": "s",
        "images": [format!("{}/cat.png", server.uri())],
        "questions": {"urgent": {"type": "noul", "instructions": "Is it urgent?"}},
    }));

    decide(call).await.unwrap();

    let requests = sent(&server).await;
    let decision = requests
        .iter()
        .find(|request| request.url.path() == "/v1/systemone")
        .unwrap();
    assert_eq!(
        serde_json::from_slice::<Value>(&decision.body).unwrap()["images"],
        json!(["data:image/png;base64,iVBORw=="])
    );
}

#[rstest]
#[case::not_served("", "Status code: 404, ")]
#[case::rejected(
    "user:pass@",
    "The proxy could not resolve this host or its URL policy rejected it; an admin can check the proxy log and `user_url_allowed_hosts` in litellm_settings. "
)]
#[tokio::test]
async fn an_image_that_cannot_be_fetched_is_refused_without_its_query(
    mut call: DecisionsRequest,
    #[case] userinfo: &str,
    #[case] why: &str,
) {
    let server = upstream(ResponseTemplate::new(404)).await;
    let host = server.address();
    call.api_base = Some(server.uri());
    call.body = systemone(json!({
        "model": "judge",
        "state": "s",
        "images": [format!("http://{userinfo}{host}/cat.png?signature=abc")],
        "questions": {"urgent": {"type": "noul", "instructions": "Is it urgent?"}},
    }));

    let error = decide(call).await.unwrap_err();

    assert_eq!(
        refusal(error).to_string(),
        format!("Error: Unable to fetch image from URL. {why}url=http://{host}/cat.png")
    );
}

fn call_with_image(mut call: DecisionsRequest, url: String) -> DecisionsRequest {
    call.body = systemone(json!({
        "model": "judge",
        "state": "s",
        "images": [url],
        "questions": {"urgent": {"type": "noul", "instructions": "Is it urgent?"}},
    }));
    call
}

#[rstest]
#[tokio::test]
async fn an_image_download_ends_at_the_calls_timeout(mut call: DecisionsRequest) {
    let server = upstream(ResponseTemplate::new(200).set_delay(Duration::from_secs(60))).await;
    call.timeout = Some(Duration::from_millis(50));
    let call = call_with_image(call, format!("{}/cat.png", server.uri()));

    let error = decide(call).await.unwrap_err();

    assert!(matches!(
        refusal(error),
        DecisionsRefusal::ImageFetch { .. }
    ));
}

#[rstest]
#[tokio::test]
async fn an_operator_who_turned_downloads_off_gets_none(call: DecisionsRequest) {
    let server = upstream(ResponseTemplate::new(200)).await;
    let call = call_with_image(call, format!("{}/cat.png", server.uri()));

    let error = route(RecordingSecrets::empty())
        .with_max_download_bytes(0)
        .execute(call, &(), None)
        .await
        .unwrap_err();

    assert!(matches!(
        refusal(error),
        DecisionsRefusal::ImageFetch { .. }
    ));
    assert!(sent(&server).await.is_empty());
}

/// Hangs up on the first `failures` connections and serves a PNG to the ones after
async fn flaky_image_server(failures: usize) -> String {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    tokio::spawn(async move {
        for _ in 0..failures {
            drop(listener.accept().await.unwrap());
        }
        loop {
            let (mut stream, _) = listener.accept().await.unwrap();
            let _ = stream.read(&mut [0; 4096]).await;
            stream
                .write_all(
                    b"HTTP/1.1 200 OK\r\ncontent-type: image/png\r\ncontent-length: 4\r\nconnection: close\r\n\r\n\x89PNG",
                )
                .await
                .unwrap();
        }
    });
    format!("http://{address}/cat.png")
}

#[rstest]
#[case::recovers(2, true)]
#[case::gives_up(3, false)]
#[tokio::test]
async fn a_dropped_image_download_is_tried_three_times(
    mut call: DecisionsRequest,
    #[case] failures: usize,
    #[case] fetched: bool,
) {
    let server = upstream(systemone_answers(
        json!({"urgent": {"type": "noul", "noul": 0.1}}),
    ))
    .await;
    call.api_base = Some(server.uri());
    let call = call_with_image(call, flaky_image_server(failures).await);

    assert_eq!(decide(call).await.is_ok(), fetched);
}

#[rstest]
#[tokio::test]
async fn observers_hear_the_provider_response_as_well_as_the_call_start_and_end(
    mut call: DecisionsRequest,
) {
    let server = upstream(systemone_answers(
        json!({"urgent": {"type": "noul", "noul": 0.9}}),
    ))
    .await;
    call.api_base = Some(format!("{}/v1", server.uri()));
    let (observers, mut events) =
        litellm_host::observation::observation_channel(std::num::NonZeroUsize::new(16).unwrap());

    route(RecordingSecrets::empty())
        .execute(call, &(), Some(observers))
        .await
        .unwrap();

    let mut raw = None;
    while let Ok(event) = events.try_recv() {
        if let litellm_host::lifecycle::CallEvent::Execution(
            litellm_host::lifecycle::ExecutionEvent::ProviderResponseReceived { raw: received },
        ) = event
        {
            raw = Some(received);
        }
    }
    assert!(raw.unwrap().body.contains("judge-1"));
}

/// Prices over a catalog with two hosted vLLM rows, each with a Decisions input rate over its plain one
struct CatalogPricing(litellm_model_catalog::Catalog);

impl TokenPricing for CatalogPricing {
    fn price(&self, call: TokenCall) -> Option<Receipt> {
        let context = litellm_model_catalog::PricingContext {
            rules: self.0.capability_rules().clone(),
            names: litellm_model_catalog::KnownNames {
                providers: ["hosted_vllm", "parallel_ai", "vertex_ai"]
                    .map(str::to_owned)
                    .into(),
                renamed_models: Default::default(),
            },
            config: Default::default(),
        };
        let lookup = litellm_model_catalog::CostLookup::new(&self.0, &context);
        price_token_call(
            &lookup,
            call,
            None::<fn(&str) -> litellm_model_catalog::LoweredRow>,
        )
    }
}

#[fixture]
fn catalog_pricing() -> Arc<CatalogPricing> {
    let rates = |decisions_input: f64| {
        json!({
            "litellm_provider": "hosted_vllm",
            "mode": "chat",
            "input_cost_per_token": 1e-6,
            "input_cost_per_token_decisions": decisions_input,
            "output_cost_per_token": 4e-6,
        })
    };
    let catalog = json!({"hosted_vllm/judge-1": rates(5e-7), "hosted_vllm/judge-2": rates(2e-7)});
    Arc::new(CatalogPricing(
        litellm_model_catalog::Catalog::parse(catalog.to_string().as_bytes())
            .unwrap()
            .value,
    ))
}

/// Keeps the cost each finished call settles
#[derive(Default)]
struct Settled(Mutex<Vec<Cost>>);

impl Interceptors<Error> for Settled {
    async fn result_ready(&self, facts: ExecutionFacts) -> Result<(), Error> {
        self.0.lock().unwrap().push(facts.cost);
        Ok(())
    }

    async fn before_provider_request(
        &self,
        wire: WireRequest,
        _: RequestContext,
    ) -> Result<WireRequest, Error> {
        Ok(wire)
    }

    async fn after_provider_response(&self, _: RawResponse) -> Result<(), Error> {
        Ok(())
    }
}

fn priced_total(cost: &Cost) -> Option<f64> {
    match cost {
        Cost::Priced(priced) => Some(priced.receipt.total),
        _ => None,
    }
}

const JUDGE_1: f64 = 1000.0 * 5e-7 + 20.0 * 4e-6;
const JUDGE_2: f64 = 1000.0 * 2e-7 + 20.0 * 4e-6;

#[rstest]
#[case::priced_at_the_decisions_rates("judge-1", json!("judge-1"), Some(PricingIdentity::default()), Some(JUDGE_1))]
#[case::left_to_python_without_an_identity("judge-1", json!("judge-1"), None, None)]
#[case::at_the_served_model_its_row_prices("judge-1", json!("judge-2"), Some(PricingIdentity::default()), Some(JUDGE_2))]
#[case::at_the_sent_model_when_the_served_one_has_no_row(
    "judge-1",
    json!("judge-9"),
    Some(PricingIdentity::default()),
    Some(JUDGE_1)
)]
#[case::at_the_served_model_when_the_sent_one_has_no_row(
    "judge-9",
    json!("judge-2"),
    Some(PricingIdentity::default()),
    Some(JUDGE_2)
)]
#[case::at_the_sent_model_when_the_answer_names_none(
    "judge-1",
    Value::Null,
    Some(PricingIdentity::default()),
    Some(JUDGE_1)
)]
#[tokio::test]
async fn a_finished_call_is_priced_from_its_usage_on_the_decisions_channel(
    mut call: DecisionsRequest,
    catalog_pricing: Arc<CatalogPricing>,
    #[case] sent_model: &str,
    #[case] served_model: Value,
    #[case] identity: Option<PricingIdentity>,
    #[case] expected: Option<f64>,
) {
    let server = upstream(ResponseTemplate::new(200).set_body_json(json!({
        "model": served_model,
        "answers": {"urgent": {"type": "noul", "noul": 0.9}},
        "usage": {"input_tokens": 1000, "output_tokens": 20},
    })))
    .await;
    call.model = format!("hosted_vllm/{sent_model}");
    call.api_base = Some(format!("{}/v1", server.uri()));
    call.pricing = identity;
    let settled = Settled::default();

    route(RecordingSecrets::empty())
        .with_pricing(catalog_pricing)
        .execute(call, &settled, None)
        .await
        .unwrap();

    let costs = settled.0.into_inner().unwrap();
    let [cost] = <[Cost; 1]>::try_from(costs).unwrap();
    match expected {
        Some(expected) => {
            let total = priced_total(&cost).expect("the call is priced");
            assert!((total - expected).abs() < 1e-12, "{total} vs {expected}");
        }
        None => assert_eq!(cost, Cost::Deferred),
    }
}

/// Python's cost of an answer with no usage. An OpenAI answer tells its caller zero tokens, a System One answer none
#[rstest]
#[case::system_one("hosted_vllm/judge-1", false, None)]
#[case::openai("hosted_vllm/judge-1", true, Some(0.0))]
#[case::system_one_per_query("parallel_ai/decision", false, None)]
#[case::openai_per_query("parallel_ai/decision", true, Some(0.001))]
#[tokio::test]
async fn an_answer_with_no_usage_costs_what_the_usage_it_tells_costs(
    mut call: DecisionsRequest,
    #[case] model: &str,
    #[case] answers_openai: bool,
    #[case] expected: Option<f64>,
) {
    let server = upstream(ResponseTemplate::new(200).set_body_json(json!({
        "mode": "fast",
        "answers": {"urgent": {"type": "noul", "noul": 0.9}},
    })))
    .await;
    if answers_openai {
        call.body = openai(json!({
            "model": "judge",
            "input": "the ticket",
            "questions": [{"type": "predicate", "name": "urgent", "instructions": "Is it urgent?"}],
        }));
    }
    call.model = model.to_owned();
    call.api_base = Some(server.uri());
    call.pricing = Some(PricingIdentity::default());
    let pricing = Arc::new(CatalogPricing(
        litellm_model_catalog::Catalog::parse(
            json!({
                "hosted_vllm/judge-1": {"litellm_provider": "hosted_vllm", "mode": "decisions", "input_cost_per_token": 2e-6},
                "parallel_ai/decision": {"litellm_provider": "parallel_ai", "mode": "decisions", "input_cost_per_query": 0.001},
            })
            .to_string()
            .as_bytes(),
        )
        .unwrap()
        .value,
    ));
    let settled = Settled::default();

    let reply = route(RecordingSecrets::empty())
        .with_pricing(pricing)
        .execute(call, &settled, None)
        .await
        .unwrap();

    let [cost] = <[Cost; 1]>::try_from(settled.0.into_inner().unwrap()).unwrap();
    assert_eq!(
        (priced_total(&cost), reply.usage),
        (expected, answers_openai.then(Default::default))
    );
}

#[rstest]
#[case::the_query_price_of_a_row_without_token_rates(
    json!({"input_cost_per_query": 0.001, "input_cost_per_token": 0.0, "output_cost_per_token": 0.0}),
    Some(0.001)
)]
#[case::left_to_python_when_the_row_also_bills_tokens(
    json!({"input_cost_per_query": 0.002, "input_cost_per_token": 1e-6}),
    None
)]
#[case::the_decisions_query_price_over_token_rates(
    json!({"input_cost_per_query": 0.002, "input_cost_per_token": 1e-6, "input_cost_per_query_decisions": 0.003}),
    Some(0.003)
)]
#[case::the_query_price_when_the_decisions_token_rate_is_zero(
    json!({"input_cost_per_query": 0.002, "input_cost_per_token": 1e-6, "input_cost_per_token_decisions": 0.0}),
    Some(0.002)
)]
#[tokio::test]
async fn a_parallel_call_is_priced_per_query_whatever_its_usage(
    mut call: DecisionsRequest,
    #[case] rates: Value,
    #[case] expected: Option<f64>,
) {
    let server = upstream(ResponseTemplate::new(200).set_body_json(json!({
        "mode": "fast",
        "answers": {"urgent": {"type": "noul", "noul": 0.9}},
        "usage": {"input_tokens": 1000, "output_tokens": 20},
    })))
    .await;
    let mut row = json!({"litellm_provider": "parallel_ai", "mode": "evaluation"});
    row.as_object_mut()
        .unwrap()
        .extend(rates.as_object().unwrap().clone());
    let pricing = Arc::new(CatalogPricing(
        litellm_model_catalog::Catalog::parse(
            json!({"parallel_ai/decision": row}).to_string().as_bytes(),
        )
        .unwrap()
        .value,
    ));
    call.model = "parallel_ai/decision".to_owned();
    call.api_base = Some(server.uri());
    call.pricing = Some(PricingIdentity::default());
    let settled = Settled::default();

    route(RecordingSecrets::empty())
        .with_pricing(pricing)
        .execute(call, &settled, None)
        .await
        .unwrap();

    let [cost] = <[Cost; 1]>::try_from(settled.0.into_inner().unwrap()).unwrap();
    match expected {
        Some(expected) => {
            let total = priced_total(&cost).expect("the call is priced");
            assert!((total - expected).abs() < 1e-12, "{total} vs {expected}");
        }
        None => assert_eq!(cost, Cost::Deferred),
    }
}

#[rstest]
#[case::azure_without_a_key("azure/judge", "https://example.openai.azure.com", &[])]
#[case::azure_ai_without_a_key("azure_ai/judge", "https://example.services.ai.azure.com/models", &[])]
#[case::databricks_with_oauth_client_credentials(
    "databricks/ai_decide",
    "https://example.cloud.databricks.com/serving-endpoints",
    &[("DATABRICKS_CLIENT_ID", "<CLIENT_ID>"), ("DATABRICKS_CLIENT_SECRET", "<CLIENT_SECRET>")]
)]
#[case::strands_decider_on_an_agentcore_runtime(
    "strands_decider/decider",
    "arn:aws:bedrock-agentcore:us-west-2:123456789012:runtime/fake_decider-Ab12",
    &[]
)]
#[tokio::test]
async fn a_call_only_python_can_sign_is_declined(
    mut call: DecisionsRequest,
    #[case] model: &str,
    #[case] api_base: &str,
    #[case] secrets: &[(&str, &str)],
) {
    call.model = model.to_owned();
    call.api_base = Some(api_base.to_owned());
    call.api_key = None;

    let error = route(RecordingSecrets::new(secrets.iter().copied()))
        .execute(call, &(), None)
        .await
        .unwrap_err();

    assert!(error.as_declined().is_some(), "got {error:?}");
}

/// A host that can mint for any provider, and keeps what it was asked for
#[derive(Default)]
struct RecordingHost {
    asked: Mutex<Vec<String>>,
    signed_body: Mutex<Vec<u8>>,
}

impl RecordingHost {
    fn asked(&self) -> Vec<String> {
        self.asked.lock().unwrap().clone()
    }
}

impl HostCredentials for RecordingHost {
    fn api_key<'a>(
        &'a self,
        _provider: DecisionsProvider,
        api_base: &'a str,
    ) -> BoxFuture<'a, Result<Option<SecretValue>, Error>> {
        self.asked.lock().unwrap().push(format!("key {api_base}"));
        async { Ok(None) }.boxed()
    }

    fn auth_headers(
        &self,
        _provider: DecisionsProvider,
    ) -> BoxFuture<'_, Result<Option<Headers>, Error>> {
        self.asked.lock().unwrap().push("headers".to_owned());
        async { Ok(Some(vec![("Authorization".to_owned(), bearer("minted"))])) }.boxed()
    }

    fn sign<'a>(
        &'a self,
        _provider: DecisionsProvider,
        request: UnsignedRequest<'a>,
    ) -> BoxFuture<'a, Result<Option<Headers>, Error>> {
        *self.signed_body.lock().unwrap() = request.body.to_vec();
        let headers = request
            .headers
            .iter()
            .cloned()
            .chain([("x-signed".to_owned(), request.has_api_key.to_string())])
            .collect();
        async { Ok(Some(headers)) }.boxed()
    }
}

#[rstest]
#[case::with_a_key(Some(API_KEY), API_KEY, &[])]
#[case::without_a_key(None, "minted", &["key", "headers"])]
#[tokio::test]
async fn the_host_mints_only_for_a_call_without_a_key_and_signs_the_bytes_that_are_sent(
    mut call: DecisionsRequest,
    #[case] api_key: Option<&str>,
    #[case] sent_key: &str,
    #[case] asked: &[&str],
) {
    let server = upstream(systemone_answers(
        json!({"urgent": {"type": "noul", "noul": 0.9}}),
    ))
    .await;
    call.api_base = Some(server.uri());
    call.api_key = api_key.map(SecretValue::new);
    let host = Arc::new(RecordingHost::default());

    route(RecordingSecrets::empty())
        .with_host_credentials(host.clone())
        .execute(call, &(), None)
        .await
        .unwrap();

    let [request] = <[Request; 1]>::try_from(sent(&server).await).unwrap();
    assert_eq!(request.headers["authorization"], bearer(sent_key));
    assert_eq!(request.headers["x-signed"], api_key.is_some().to_string());
    assert_eq!(request.body, *host.signed_body.lock().unwrap());
    let kinds: Vec<String> = host
        .asked()
        .iter()
        .filter_map(|asked| asked.split(' ').next().map(str::to_owned))
        .collect();
    assert_eq!(kinds, asked);
}

#[rstest]
#[tokio::test]
async fn a_base_python_reads_another_way_is_refused_before_the_host_mints(
    mut call: DecisionsRequest,
) {
    call.api_base = Some(r"http://127.0.0.1\.example.com/x".to_owned());
    call.api_key = None;
    let host = Arc::new(RecordingHost::default());

    let error = route(RecordingSecrets::empty())
        .with_host_credentials(host.clone())
        .execute(call, &(), None)
        .await
        .unwrap_err();

    assert!(matches!(
        refusal(error),
        DecisionsRefusal::Connection { .. }
    ));
    assert!(host.asked().is_empty());
}

#[rstest]
#[tokio::test]
async fn without_a_host_a_base_python_reads_another_way_is_declined(mut call: DecisionsRequest) {
    call.api_base = Some(r"http://127.0.0.1\.example.com/x".to_owned());

    let error = decide(call).await.unwrap_err();

    assert!(error.as_declined().is_some(), "got {error:?}");
}

#[rstest]
#[case::most_of_the_budget_left(3, true)]
#[case::less_than_the_image_left(20 * 1024 * 1024 - 2, false)]
#[tokio::test]
async fn gemini_fetches_an_image_only_within_what_inline_images_leave_of_its_budget(
    mut call: DecisionsRequest,
    #[case] inline_bytes: usize,
    #[case] fetched: bool,
) {
    let server = MockServer::start().await;
    Mock::given(wiremock::matchers::path("/cat.png"))
        .respond_with(
            ResponseTemplate::new(200).set_body_raw(vec![0x89, b'P', b'N', b'G'], "image/png"),
        )
        .mount(&server)
        .await;
    Mock::given(wiremock::matchers::path("/v1beta/decisions"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "answers": {"urgent": {"type": "noul", "noul": 0.1}},
        })))
        .mount(&server)
        .await;
    let inline = format!("data:image/png;base64,{}", "A".repeat(inline_bytes / 3 * 4));
    call.model = "gemini/gemini-decision-1".to_owned();
    call.api_base = Some(server.uri());
    call.body = systemone(json!({
        "model": "gemini-decision-1",
        "state": "s",
        "images": [inline, format!("{}/cat.png", server.uri())],
        "questions": {"urgent": {"type": "noul", "instructions": "Is it urgent?"}},
    }));

    let result = decide(call).await;

    match fetched {
        true => assert!(result.is_ok(), "got {result:?}"),
        false => assert!(matches!(
            refusal(result.unwrap_err()),
            DecisionsRefusal::ImageFetch { .. }
        )),
    }
}

#[rstest]
#[tokio::test]
async fn headers_forwarded_for_another_provider_are_not_sent() {
    let python = python_call("typesafe_danger_zone_forwarded");
    let mut call = request_from_kwargs("adecisions", &python["kwargs"], UNREACHABLE_BASE);
    call.provider_specific_header = Some(
        serde_json::from_value(json!({
            "custom_llm_provider": "nace",
            "extra_headers": {"typesafe-danger-zone-images": "true"},
        }))
        .unwrap(),
    );

    let error = decide(call).await.unwrap_err();

    assert_eq!(
        refusal(error),
        DecisionsRefusal::UnsupportedParams {
            provider: "typesafe".to_owned(),
            model: "typesafe/jev-latest".to_owned(),
            names: vec!["input_image"],
        }
    );
}

fn on_gce() -> AuthServices {
    AuthServices {
        vertex_login: VertexLoginService::new(Arc::new(OnGce {
            project: "login-project",
            token: "google-token",
        })),
        ..AuthServices::default()
    }
}

fn vertex_regions() -> Vec<String> {
    ["global", "us", "eu"].map(str::to_owned).into()
}

#[rstest]
#[case::in_a_single_region(Some("us-central1"), "us", 1.1e-4)]
#[case::in_a_region_the_model_is_not_served_in(Some("asia-east1"), "global", 1e-4)]
#[case::with_no_location(None, "global", 1e-4)]
#[tokio::test]
async fn a_keyless_vertex_call_signs_in_to_google_and_is_priced_where_it_is_served(
    mut call: DecisionsRequest,
    #[case] location: Option<&str>,
    #[case] served: &str,
    #[case] expected: f64,
) {
    let server = upstream(ResponseTemplate::new(200).set_body_json(json!({
        "answers": {"urgent": {"type": "noul", "noul": 0.9}},
        "usage": {"total_input_tokens": 1000, "total_output_tokens": 20},
    })))
    .await;
    call.model = "vertex_ai/gemini-decision-2".to_owned();
    call.api_base = Some(server.uri());
    call.api_key = None;
    call.catalog.supported_regions = vertex_regions();
    call.vertex.vertex_location = location.map(str::to_owned);
    call.pricing = Some(PricingIdentity::default());
    let pricing = CatalogPricing(
        litellm_model_catalog::Catalog::parse(
            json!({"vertex_ai/gemini-decision-2": {
                "litellm_provider": "vertex_ai",
                "mode": "decisions",
                "input_cost_per_token": 1e-7,
                "output_cost_per_token": 0.0,
                "regional_endpoint_uplift_multiplier": 1.1,
            }})
            .to_string()
            .as_bytes(),
        )
        .unwrap()
        .value,
    );
    let settled = Settled::default();

    route_with_auth(RecordingSecrets::empty(), on_gce())
        .with_pricing(Arc::new(pricing))
        .with_host_credentials(Arc::new(RecordingHost::default()))
        .execute(call, &settled, None)
        .await
        .unwrap();

    let [request] = <[Request; 1]>::try_from(sent(&server).await).unwrap();
    assert_eq!(
        request.url.path(),
        format!("/v1/projects/login-project/locations/{served}/decisions")
    );
    assert_eq!(request.headers["authorization"], bearer("google-token"));
    assert_eq!(request.headers["x-goog-user-project"], "login-project");
    let [cost] = <[Cost; 1]>::try_from(settled.0.into_inner().unwrap()).unwrap();
    let total = priced_total(&cost).expect("the call is priced");
    assert!((total - expected).abs() < 1e-12, "{total} vs {expected}");
}

#[rstest]
#[tokio::test]
async fn a_vertex_call_with_its_own_token_takes_the_project_of_the_default_credentials(
    mut call: DecisionsRequest,
) {
    let server = upstream(ResponseTemplate::new(200).set_body_json(json!({
        "answers": {"urgent": {"type": "noul", "noul": 0.9}},
    })))
    .await;
    call.model = "vertex_ai/gemini-decision-2".to_owned();
    call.api_base = Some(server.uri());
    call.api_key = Some(SecretValue::new("own-token"));

    route_with_auth(RecordingSecrets::empty(), on_gce())
        .execute(call, &(), None)
        .await
        .unwrap();

    let [request] = <[Request; 1]>::try_from(sent(&server).await).unwrap();
    assert_eq!(
        request.url.path(),
        "/v1/projects/login-project/locations/global/decisions"
    );
    assert_eq!(request.headers["authorization"], bearer("own-token"));
    assert_eq!(request.headers["x-goog-user-project"], "login-project");
}

#[rstest]
#[tokio::test]
async fn a_vertex_call_with_its_own_token_and_credentials_that_name_no_project_is_refused(
    mut call: DecisionsRequest,
) {
    call.model = "vertex_ai/gemini-decision-2".to_owned();
    call.api_key = Some(SecretValue::new("own-token"));
    call.vertex.vertex_credentials = Some(r#"{"type": "service_account"}"#.into());

    let error = route_with_auth(RecordingSecrets::empty(), on_gce())
        .execute(call, &(), None)
        .await
        .unwrap_err();

    assert!(matches!(
        refusal(error),
        DecisionsRefusal::Connection { reason } if reason.contains("needs a project")
    ));
}

#[rstest]
#[case::current(".")]
#[case::parent("..")]
#[tokio::test]
async fn a_vertex_project_that_would_change_the_path_is_refused(
    mut call: DecisionsRequest,
    #[case] project: &str,
) {
    let server = upstream(ResponseTemplate::new(200)).await;
    call.model = "vertex_ai/gemini-decision-2".to_owned();
    call.api_base = Some(server.uri());
    call.api_key = Some(SecretValue::new("own-token"));
    call.vertex.vertex_project = Some(project.to_owned());

    let error = decide(call).await.unwrap_err();

    assert!(matches!(
        refusal(error),
        DecisionsRefusal::Connection { reason } if reason.contains("vertex_project")
    ));
    assert_eq!(sent(&server).await.len(), 0);
}

#[rstest]
#[case::listed_with_another_mode("vertex_ai/gemini-2.5-pro", Some(false))]
#[case::unlisted("vertex_ai/other", None)]
#[tokio::test]
async fn a_vertex_model_that_does_not_decide_is_declined(
    mut call: DecisionsRequest,
    #[case] model: &str,
    #[case] decisions_mode: Option<bool>,
) {
    call.model = model.to_owned();
    call.catalog.decisions_mode = decisions_mode;

    assert!(matches!(decide(call).await, Err(Error::Declined(_))));
    assert!(!litellm_inference_decisions::serves(
        model,
        None,
        decisions_mode
    ));
}

/// A call Python made to a provider, with what it sent and answered, from
/// `fixtures/python_calls.json`
fn python_call(name: &str) -> Value {
    let calls: Value = serde_json::from_str(include_str!("fixtures/python_calls.json")).unwrap();
    calls[name].clone()
}

/// The request Python's `kwargs` make, sent to `base`
fn request_from_kwargs(route: &str, kwargs: &Value, base: &str) -> DecisionsRequest {
    let mut body: serde_json::Map<String, Value> =
        serde_json::from_str(&kwargs.to_string().replace("{base}", base)).unwrap();
    let text = |value: Option<Value>| value.and_then(|value| value.as_str().map(str::to_owned));
    let api_key = text(body.remove("api_key"));
    let api_base = text(body.remove("api_base"));
    let extra_headers = body
        .remove("extra_headers")
        .and_then(|headers| headers.as_object().cloned())
        .unwrap_or_default()
        .into_iter()
        .map(|(name, value)| (name, value.as_str().unwrap().to_owned()))
        .collect();
    let drop_params = body.remove("drop_params").is_some();
    let provider_specific_header = body
        .remove("provider_specific_header")
        .map(|headers| serde_json::from_value(headers).unwrap());
    let model = body["model"].as_str().unwrap().to_owned();
    let supports_pdf_input = model.starts_with("gemini/");
    DecisionsRequest {
        body: match route {
            "adecisions" => openai(Value::Object(body)),
            _ => systemone(Value::Object(body)),
        },
        model,
        api_base,
        api_key: api_key.map(SecretValue::new),
        extra_headers,
        provider_specific_header,
        caller_drop_params: drop_params,
        drop_params,
        catalog: CatalogFacts {
            supports_box_questions: true,
            supports_audio_input: true,
            supports_pdf_input,
            supported_regions: vertex_regions(),
            ..CatalogFacts::default()
        },
        vertex: serde_json::from_value(kwargs.clone()).unwrap(),
        ..call()
    }
}

/// The headers a provider chose, without the ones the HTTP client adds. The client version Nace
/// is told is the package's, whichever it is
fn provider_headers(request: &Request) -> Value {
    request
        .headers
        .iter()
        .filter(|(name, _)| {
            !["host", "accept", "accept-encoding", "content-length"].contains(&name.as_str())
        })
        .map(|(name, value)| {
            let value = value.to_str().unwrap();
            let value = match name.as_str() {
                "x-nace-client" if value.starts_with("litellm/") => "litellm/<version>",
                _ => value,
            };
            (name.as_str().to_owned(), Value::from(value))
        })
        .collect()
}

fn without_nulls(value: Value) -> Value {
    match value {
        Value::Object(fields) => fields
            .into_iter()
            .filter(|(_, value)| !value.is_null())
            .map(|(name, value)| (name, without_nulls(value)))
            .collect(),
        Value::Array(items) => items.into_iter().map(without_nulls).collect(),
        other => other,
    }
}

#[rstest]
#[case::typesafe_openai("typesafe_openai")]
#[case::typesafe_systemone("typesafe_systemone")]
#[case::typesafe_images_by_extra_header("typesafe_danger_zone_extra_headers")]
#[case::typesafe_images_by_forwarded_header("typesafe_danger_zone_forwarded")]
#[case::typesafe_gif_dropped("typesafe_gif_dropped")]
#[case::vercel_byok_charge_and_cached_tokens("vercel_openai")]
#[case::cloudflare_wrapped_result("cloudflare_systemone")]
#[case::fireworks_cached_tokens("fireworks_openai")]
#[case::nace_openai_image("nace_openai_image")]
#[case::nace_text_only_model_drops_images("nace_systemone_text_only_drop")]
#[case::nace_client_header_is_its_own("nace_extra_header_client")]
#[case::parallel_openai("parallel_openai")]
#[case::parallel_search_base("parallel_systemone")]
#[case::gemini_openai("gemini_openai")]
#[case::gemini_systemone("gemini_systemone")]
#[case::databricks_ai_decide("databricks_ai_decide")]
#[case::databricks_serving_endpoint("databricks_endpoint")]
#[case::databricks_openai("databricks_openai")]
#[case::azure_openai("azure_openai")]
#[case::azure_full_route_base("azure_v1_base")]
#[case::azure_ai_foundry_project_base("azure_ai_foundry")]
#[case::azure_ai_models_base("azure_ai_models_base")]
#[case::bivia_shapes_and_abstained_answers("bivia_systemone")]
#[case::bivia_openai("bivia_openai")]
#[case::vertex_ai_systemone("vertex_ai_systemone")]
#[case::vertex_ai_openai_in_us("vertex_ai_openai_in_us")]
#[case::vertex_ai_blocked("vertex_ai_blocked")]
#[case::provider_options_stay_from_a_provider_without_them("bivia_options_ignored_by_typesafe")]
#[case::provider_options_through_a_system_one_hop("bivia_options_through_a_proxy_systemone")]
#[case::provider_options_through_an_openai_hop("bivia_options_through_a_proxy_openai")]
#[case::strands_decider_with_a_key("strands_plain")]
#[case::strands_decider_without_a_key("strands_keyless")]
#[case::eevo_boxes_multi_select_and_assets("eevo_systemone")]
#[case::eevo_images_named_and_padded("eevo_images_beside_a_state")]
#[case::eevo_images_beside_an_object("eevo_images_beside_an_object")]
#[case::eevo_images_beside_a_list("eevo_images_beside_a_list")]
#[case::eevo_names_beside_the_callers_assets("eevo_names_beside_the_callers_assets")]
#[case::eevo_ten_images("eevo_ten_images")]
#[case::eevo_name_the_caller_took("eevo_taken_name")]
#[case::eevo_dropped_images_keep_their_number("eevo_dropped_images")]
#[case::eevo_openai("eevo_openai")]
#[case::eevo_openai_dropped_images("eevo_openai_dropped_images")]
#[case::typesafe_dropped_image("typesafe_dropped_image")]
#[case::nulls_for_dropped_images_through_a_system_one_hop("proxy_systemone_dropped_images")]
#[case::parts_for_dropped_images_through_an_openai_hop("proxy_openai_dropped_images")]
#[case::null_boxes_through_an_openai_hop("proxy_openai_boxes")]
#[case::gemini_pdfs_in_messages_and_beside_them("gemini_openai_pdfs")]
#[case::gemini_pdfs_beside_a_state("gemini_systemone_pdfs")]
#[case::gemini_pdf_left_by_dropped_json("gemini_pdf_survives_dropped_json")]
#[case::gemini_pdf_left_by_a_dropped_image("gemini_pdf_survives_dropped_image")]
#[case::typesafe_dropped_pdfs("typesafe_dropped_pdfs")]
#[case::bivia_pdf_documents("bivia_pdf_documents")]
#[case::bivia_documents_of_its_own_shape("bivia_own_documents")]
#[case::pdfs_through_an_openai_hop("proxy_openai_pdfs")]
#[case::pdfs_through_a_system_one_hop("proxy_systemone_pdfs")]
#[case::eevo_names_the_state_holds("eevo_names_the_state_holds")]
#[case::eevo_a_name_in_a_key_of_the_state("eevo_a_name_in_a_key_of_the_state")]
#[case::eevo_only_a_dropped_images_name_is_held("eevo_only_a_dropped_images_name_is_held")]
#[case::typesafe_names_the_text_holds("typesafe_names_the_text_holds")]
#[case::openai_longest_safety_identifier("openai_longest_safety_identifier")]
#[case::openai_dropped_safety_identifier("openai_dropped_safety_identifier")]
#[case::openai_long_safety_identifier_without_drop_params(
    "openai_long_safety_identifier_without_drop_params"
)]
#[case::proxy_openai_dropped_safety_identifier("proxy_openai_dropped_safety_identifier")]
#[tokio::test]
async fn a_provider_call_is_sent_and_answered_as_python_does(#[case] name: &str) {
    let python = python_call(name);
    let server = upstream(ResponseTemplate::new(200).set_body_json(python["reply"].clone())).await;
    let request = request_from_kwargs(
        python["route"].as_str().unwrap(),
        &python["kwargs"],
        &server.uri(),
    );

    let reply = decide(request).await.unwrap();

    let [sent] = <[Request; 1]>::try_from(sent(&server).await).unwrap();
    let path = match sent.url.query() {
        Some(query) => format!("{}?{query}", sent.url.path()),
        None => sent.url.path().to_owned(),
    };
    assert_eq!(path, python["sent"]["path"]);
    assert_eq!(provider_headers(&sent), python["sent"]["headers"]);
    assert_eq!(
        serde_json::from_slice::<Value>(&sent.body).unwrap(),
        python["sent"]["body"]
    );
    let answered = match reply.body {
        DecisionsResponseBody::SystemOne(body) => serde_json::to_value(body),
        DecisionsResponseBody::OpenAi(body) => serde_json::to_value(body),
    };
    assert_eq!(without_nulls(answered.unwrap()), python["response"]);
}
