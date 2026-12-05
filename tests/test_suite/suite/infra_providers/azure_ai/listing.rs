//! The azure_ai adapter's model listing (design §8.4.2.4, user ruling 60 of 2026-12-05): the GA
//! Foundry Models v1 "List models" operation, `GET {resource}/openai/v1/models` with no
//! `api-version` (https://learn.microsoft.com/en-us/rest/api/microsoft-foundry/azureopenai/models,
//! read 2026-12-05). The operation has no pagination: one request is the whole list. The upstream
//! is `Upstream`, a local server whose replies these tests write (narrow D2 exception); the list
//! body follows the reference's `OpenAI.ListModelsResponse`: doc example, not recorded.

use std::collections::BTreeMap;
use std::sync::Mutex;

use axum::Router;
use axum::extract::{Request, State};
use axum::response::Response;
use litellm_domain::ids::OrgId;
use litellm_ports::provider::{ListedModel, ModelListingProvider};

use super::*;

#[derive(Debug, Clone)]
struct Seen {
    method: String,
    path: String,
    query: Option<String>,
    headers: BTreeMap<String, String>,
}

struct Shared {
    seen: Mutex<Vec<Seen>>,
    reply: (u16, String),
}

struct Upstream {
    base: String,
    shared: Arc<Shared>,
    task: tokio::task::JoinHandle<()>,
}

impl Drop for Upstream {
    fn drop(&mut self) {
        self.task.abort();
    }
}

async fn answer(State(shared): State<Arc<Shared>>, request: Request) -> Response {
    shared.seen.lock().unwrap().push(Seen {
        method: request.method().to_string(),
        path: request.uri().path().to_owned(),
        query: request.uri().query().map(str::to_owned),
        headers: request
            .headers()
            .iter()
            .map(|(name, value)| {
                (
                    name.as_str().to_owned(),
                    value.to_str().unwrap_or_default().to_owned(),
                )
            })
            .collect(),
    });
    let (status, body) = shared.reply.clone();
    let mut response = Response::new(axum::body::Body::from(body));
    *response.status_mut() = axum::http::StatusCode::from_u16(status).unwrap();
    response.headers_mut().insert(
        "content-type",
        axum::http::HeaderValue::from_static("application/json"),
    );
    response
}

async fn upstream(status: u16, body: Value) -> Upstream {
    let shared = Arc::new(Shared {
        seen: Mutex::new(Vec::new()),
        reply: (status, body.to_string()),
    });
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let app = Router::new()
        .fallback(answer)
        .with_state(Arc::clone(&shared));
    let task = tokio::spawn(async move {
        if let Err(error) = axum::serve(listener, app).await {
            eprintln!("fake azure ai stopped: {error}");
        }
    });
    Upstream {
        base: format!("http://{addr}"),
        shared,
        task,
    }
}

impl Upstream {
    fn seen(&self) -> Vec<Seen> {
        self.shared.seen.lock().unwrap().clone()
    }
}

fn model_list() -> Value {
    json!({
        "object": "list",
        "data": [
            {"id": "gpt-4o", "object": "model", "created": 1_715_367_049, "owned_by": "system"},
            {"id": "DeepSeek-R1", "object": "model", "created": 1_737_590_400, "owned_by": "DeepSeek"},
        ],
        "has_more": true,
        "last_id": "DeepSeek-R1",
    })
}

async fn list(
    base: &str,
    owner: Option<OrgId>,
    credentials: &ResolvedCredentials,
) -> Result<Vec<ListedModel>, UpstreamError> {
    let mut row = deployment_row("azure_ai", base, GPT, DeploymentParams::default());
    row.owner_org = owner;
    let base = base_of(&row);
    let view = deployment_view(&row, &base);
    adapter().list_models(&view, credentials).await
}

#[tokio::test]
async fn listing_is_one_get_of_the_v1_models_route_below_the_resource_root() {
    let up = upstream(200, model_list()).await;

    let models = list(&format!("{}/models", up.base), None, &key())
        .await
        .unwrap();

    assert_eq!(
        models,
        vec![
            ListedModel {
                id: "gpt-4o".to_owned(),
                created: Some(1_715_367_049),
                owned_by: Some("system".to_owned()),
            },
            ListedModel {
                id: "DeepSeek-R1".to_owned(),
                created: Some(1_737_590_400),
                owned_by: Some("DeepSeek".to_owned()),
            },
        ]
    );
    let seen = up.seen();
    assert_eq!(seen.len(), 1, "the list has no pages: {seen:?}");
    assert_eq!(seen[0].method, "GET");
    assert_eq!(seen[0].path, "/openai/v1/models");
    assert_eq!(seen[0].query, None, "the GA v1 API takes no api-version");
    assert_eq!(seen[0].headers["accept"], "application/json");
}

#[tokio::test]
async fn an_api_key_off_an_azure_host_is_sent_as_a_bearer_token() {
    let up = upstream(200, model_list()).await;

    list(&up.base, None, &key()).await.unwrap();

    let seen = up.seen();
    assert_eq!(seen[0].headers["authorization"], format!("Bearer {KEY}"));
    assert!(!seen[0].headers.contains_key("api-key"));
}

#[tokio::test]
async fn a_bearer_credential_is_sent_as_it_is() {
    let up = upstream(200, model_list()).await;
    let bearer = ResolvedCredentials::Header {
        name: http::header::AUTHORIZATION,
        value: SecretValue::new("Bearer entra-token"),
    };

    list(&up.base, None, &bearer).await.unwrap();

    assert_eq!(up.seen()[0].headers["authorization"], "Bearer entra-token");
}

#[test]
fn an_api_key_on_an_azure_host_stays_the_api_key_header_and_an_ad_token_becomes_a_bearer() {
    let foundry = Url::parse("https://res.services.ai.azure.com/openai/v1/models").unwrap();
    // `None` is "send the credential as it is": the `api-key` header stays.
    assert!(
        chat_credentials(
            &foundry,
            &ResolvedCredentials::Header {
                name: http::HeaderName::from_static("api-key"),
                value: SecretValue::new(KEY),
            },
        )
        .is_none(),
        "an api key on an Azure host is not remapped"
    );
    let Some(ResolvedCredentials::Header { name, value }) = chat_credentials(
        &foundry,
        &ResolvedCredentials::AzureAd(SecretValue::new("ad-token")),
    ) else {
        panic!("an ad token is mapped");
    };
    assert_eq!(
        (name.as_str(), value.expose()),
        ("authorization", "Bearer ad-token")
    );
}

#[tokio::test]
async fn an_ad_token_never_goes_to_a_host_that_is_not_azure_over_https() {
    let up = upstream(200, model_list()).await;

    let error = list(
        &up.base,
        None,
        &ResolvedCredentials::AzureAd(SecretValue::new("ad-token")),
    )
    .await
    .unwrap_err();

    assert_eq!(
        (error.class, error.sent),
        (UpstreamErrorClass::Server, false)
    );
    assert!(up.seen().is_empty());
}

#[tokio::test]
async fn a_deployment_without_a_credential_is_refused_before_anything_is_sent() {
    let up = upstream(200, model_list()).await;

    let error = list(&up.base, None, &ResolvedCredentials::None)
        .await
        .unwrap_err();

    assert_eq!((error.class, error.sent), (UpstreamErrorClass::Auth, false));
    assert!(up.seen().is_empty());
}

#[tokio::test]
async fn an_organization_deployment_never_lists_a_private_address() {
    let up = upstream(200, model_list()).await;

    let error = list(&up.base, Some(OrgId::new(Ulid::new())), &key())
        .await
        .unwrap_err();

    assert!(!error.sent, "{error:?}");
    assert!(up.seen().is_empty());
}

#[tokio::test]
async fn an_upstream_refusal_is_a_sent_auth_failure_with_its_error_code() {
    let up = upstream(
        401,
        json!({"error": {"code": "401", "message": "Access denied due to invalid subscription key."}}),
    )
    .await;

    let error = list(&up.base, None, &key()).await.unwrap_err();

    assert_eq!((error.class, error.sent), (UpstreamErrorClass::Auth, true));
    assert_eq!(error.provider_code.as_deref(), Some("401"));
}

#[tokio::test]
async fn an_answer_that_is_not_a_model_list_is_a_sent_server_error() {
    for body in [json!({"object": "list"}), json!({"data": "not a list"})] {
        let up = upstream(200, body.clone()).await;

        let error = list(&up.base, None, &key()).await.unwrap_err();

        assert_eq!(
            (error.class, error.sent),
            (UpstreamErrorClass::Server, true),
            "{body}"
        );
    }
}

#[tokio::test]
async fn a_list_larger_than_the_size_cap_is_not_read() {
    let data: Vec<Value> = (0..60_000)
        .map(|n| json!({"id": format!("model-{n:08}"), "object": "model", "created": 0, "owned_by": "system"}))
        .collect();
    let up = upstream(200, json!({"object": "list", "data": data})).await;

    let error = list(&up.base, None, &key()).await.unwrap_err();

    assert!(error.sent, "{error:?}");
    assert_eq!(up.seen().len(), 1);
}

#[test]
fn the_adapter_registers_its_model_listing() {
    let ports = adapter().ports();

    let lister = ports.models.expect("azure_ai lists its models");
    assert_eq!(lister.id(), ProviderId("azure_ai".to_owned()));
}
