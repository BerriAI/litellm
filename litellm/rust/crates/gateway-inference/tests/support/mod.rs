// Shared across integration-test targets; each target uses a different subset.
#![allow(dead_code)]

use std::sync::Arc;

use axum::{
    Router,
    body::{Body, to_bytes},
    http::Request,
    response::Response,
};
use futures_util::future::BoxFuture;
use litellm_callbacks::ErasedCallback;
use litellm_gateway::{
    Callbacks, Gateway,
    host::{RustHost, RustRows},
};
use litellm_gateway_auth::Authenticated;
use litellm_gateway_auth_core::Caller;
use litellm_gateway_inference::{RouterTiers, RoutingCache, router};
use litellm_http::{HttpClientPool, HttpSettings, Resolution, media::PublicDnsResolver};
use litellm_inference::resources::CoreResources;
use litellm_inference_messages::MessagesSettings;
use litellm_model_catalog::{CostMap, IntegrityLimits};
use litellm_secret_value::SecretValue;
use litellm_secrets::source::SecretSource;

use litellm_router_core::{DeploymentSpec, RouterConfig};
use litellm_router_types::RouterSettings;
use serde_json::{Map, Value, json};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tower::ServiceExt;

pub struct NoSecrets;

impl SecretSource for NoSecrets {
    fn get_secret_str<'a>(
        &'a self,
        _: &'a str,
    ) -> BoxFuture<'a, Result<Option<SecretValue>, litellm_secrets::Error>> {
        Box::pin(async { Ok(None) })
    }
}

struct MapSecrets(std::collections::HashMap<String, String>);

impl SecretSource for MapSecrets {
    fn get_secret_str<'a>(
        &'a self,
        name: &'a str,
    ) -> BoxFuture<'a, Result<Option<SecretValue>, litellm_secrets::Error>> {
        let value = self.0.get(name).cloned().map(SecretValue::new);
        Box::pin(async move { Ok(value) })
    }
}

pub fn app(model: &str, api_base: &str) -> Router {
    configured_app(model, api_base, None)
}

pub fn app_with_secrets(
    model: &str,
    api_base: &str,
    secrets: &[(&str, &str)],
    ocr_body_fields_as_request: bool,
) -> Router {
    let pool = Arc::new(HttpClientPool::new(Arc::new(PublicDnsResolver)));
    let http = Resolution::from(&HttpSettings::default()).config;
    let secrets: Arc<dyn SecretSource> = Arc::new(MapSecrets(
        secrets
            .iter()
            .map(|(k, v)| ((*k).to_owned(), (*v).to_owned()))
            .collect(),
    ));
    let resources = CoreResources::new(pool);
    let (config, dynamic) = RouterConfig::from_settings(&RouterSettings::default()).unwrap();
    let models = litellm_router_core::Router::new(
        RouterConfig {
            model_list: public_model(
                json!({"model": model, "api_base": api_base, "timeout": 5})
                    .as_object()
                    .cloned()
                    .unwrap(),
            ),
            ..config
        },
        dynamic,
    )
    .unwrap();
    let general_settings = litellm_config::GeneralSettings {
        allow_client_side_credentials: true,
        ..Default::default()
    };
    let gateway = Gateway::new(
        resources,
        http,
        secrets,
        models,
        MessagesSettings::default(),
        RoutingCache::new(None, RouterTiers::default()),
        RustHost::default(),
    )
    .unwrap()
    .with_body_check(litellm_gateway_inference::BodyCheck::new(&general_settings))
    .with_ocr_body_fields_as_request(ocr_body_fields_as_request);
    mounted(Arc::new(gateway))
}

pub fn app_with_cache(
    model: &str,
    api_base: &str,
    cache: litellm_gateway_inference::ResponseCaching,
) -> Router {
    configured_app(model, api_base, Some(cache))
}

pub fn app_with_litellm_params(model: &str, api_base: &str, litellm_params: Value) -> Router {
    app_and_gateway(model, api_base, litellm_params).0
}

/// The app with the gateway it serves from, for a test that installs a cost map.
pub fn app_and_gateway(
    model: &str,
    api_base: &str,
    litellm_params: Value,
) -> (Router, Arc<Gateway>) {
    app_with_settings(model, api_base, litellm_params, json!({}))
}

/// The app with the gateway it serves from, under the `litellm_settings` read as `settings`.
pub fn app_with_settings(
    model: &str,
    api_base: &str,
    litellm_params: Value,
    settings: Value,
) -> (Router, Arc<Gateway>) {
    let gateway = Arc::new(hosted_gateway(
        public_model(
            test_params(model, api_base)
                .into_iter()
                .chain(litellm_params.as_object().cloned().unwrap_or_default())
                .collect(),
        ),
        serde_json::from_value(settings).unwrap(),
        None,
        RustHost::default(),
        &RouterSettings::default(),
    ));
    (mounted(gateway.clone()), gateway)
}

/// The cost map whose document is `rows`.
pub fn cost_map(rows: Value) -> CostMap {
    CostMap::read(
        rows.to_string().as_bytes(),
        None,
        IntegrityLimits::UNCHECKED,
    )
    .unwrap()
}

/// The app whose router is built from `router_settings`.
pub fn app_with_router_settings(
    model: &str,
    api_base: &str,
    litellm_params: Value,
    router_settings: Value,
) -> Router {
    mounted(Arc::new(hosted_gateway(
        public_model(
            test_params(model, api_base)
                .into_iter()
                .chain(litellm_params.as_object().cloned().unwrap_or_default())
                .collect(),
        ),
        MessagesSettings::default(),
        None,
        RustHost::default(),
        &serde_json::from_value(router_settings).unwrap(),
    )))
}

/// The app under `general_settings.forward_client_headers_to_llm_api`.
pub fn app_forwarding_client_headers(model: &str, api_base: &str, forward: bool) -> Router {
    mounted(Arc::new(
        hosted_gateway(
            public_model(test_params(model, api_base)),
            MessagesSettings::default(),
            None,
            RustHost::default(),
            &RouterSettings::default(),
        )
        .with_forward_client_headers_to_llm_api(forward),
    ))
}

/// The app with `callbacks` run around each call, in the order given.
pub fn app_with_callbacks(
    model: &str,
    api_base: &str,
    callbacks: Vec<Arc<dyn ErasedCallback>>,
) -> Router {
    app_and_gateway_with_callbacks(model, api_base, callbacks).0
}

/// The app with `callbacks` run around each call, and the gateway it serves from, for a test that
/// installs a cost map.
pub fn app_and_gateway_with_callbacks(
    model: &str,
    api_base: &str,
    callbacks: Vec<Arc<dyn ErasedCallback>>,
) -> (Router, Arc<Gateway>) {
    let gateway = Arc::new(hosted_gateway(
        public_model(test_params(model, api_base)),
        MessagesSettings::default(),
        None,
        RustHost::new(
            Arc::new(Callbacks::new(callbacks.into_iter().map(Into::into).collect()).unwrap()),
            Arc::default(),
        ),
        &RouterSettings::default(),
    ));
    (mounted(gateway.clone()), gateway)
}

fn test_params(model: &str, api_base: &str) -> Map<String, Value> {
    json!({"model": model, "api_base": api_base, "api_key": "test-key", "timeout": 5})
        .as_object()
        .cloned()
        .unwrap()
}

fn configured_app(
    model: &str,
    api_base: &str,
    cache: Option<litellm_gateway_inference::ResponseCaching>,
) -> Router {
    mounted(Arc::new(hosted_gateway(
        public_model(test_params(model, api_base)),
        MessagesSettings::default(),
        cache,
        RustHost::default(),
        &RouterSettings::default(),
    )))
}

fn mounted(gateway: Arc<Gateway>) -> Router {
    router(gateway).layer(axum::middleware::from_fn(as_the_master_key))
}

fn hosted_gateway(
    model_list: Vec<DeploymentSpec>,
    settings: MessagesSettings,
    cache: Option<litellm_gateway_inference::ResponseCaching>,
    host: RustHost,
    router_settings: &RouterSettings,
) -> Gateway {
    let pool = Arc::new(HttpClientPool::new(Arc::new(PublicDnsResolver)));
    let http = Resolution::from(&HttpSettings::default()).config;
    let secrets = Arc::new(NoSecrets);
    let resources = CoreResources::new(pool);
    let (config, dynamic) = RouterConfig::from_settings(router_settings).unwrap();
    let models = litellm_router_core::Router::new(
        RouterConfig {
            model_list,
            ..config
        },
        dynamic,
    )
    .unwrap();
    let gateway = Gateway::new(
        resources,
        http,
        secrets,
        models,
        settings,
        RoutingCache::new(None, RouterTiers::default()),
        host,
    )
    .unwrap();
    match cache {
        Some(cache) => gateway.with_cache(cache),
        None => gateway,
    }
}

/// The one deployment of `public/model`, called with `litellm_params`.
fn public_model(litellm_params: Map<String, Value>) -> Vec<DeploymentSpec> {
    vec![DeploymentSpec {
        model_name: "public/model".into(),
        litellm_params,
        ..DeploymentSpec::default()
    }]
}

/// The app whose router serves `model_list`, each entry as a config spells it, under
/// `router_settings`.
pub fn app_with_models(model_list: Value, router_settings: Value) -> Router {
    mounted(Arc::new(hosted_gateway(
        serde_json::from_value(model_list).unwrap(),
        MessagesSettings::default(),
        None,
        RustHost::default(),
        &serde_json::from_value(router_settings).unwrap(),
    )))
}

pub fn master_key() -> Authenticated<RustRows> {
    Authenticated::from(Caller::master_key(None))
}

async fn as_the_master_key(
    mut request: axum::extract::Request,
    next: axum::middleware::Next,
) -> Response {
    request.extensions_mut().insert(master_key());
    next.run(request).await
}

pub async fn post(app: Router, path: &str, body: Value) -> Response {
    app.oneshot(
        Request::post(path)
            .header("content-type", "application/json")
            .body(Body::from(body.to_string()))
            .unwrap(),
    )
    .await
    .unwrap()
}

pub async fn json(response: Response) -> Value {
    serde_json::from_slice(&to_bytes(response.into_body(), 1024 * 1024).await.unwrap()).unwrap()
}

/// Answers with the SSE head and one event, then drops the connection short of the
/// announced body length.
pub async fn truncating_upstream(first_event: &'static str) -> String {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base = format!("http://{}", listener.local_addr().unwrap());
    tokio::spawn(async move {
        let (mut socket, _) = listener.accept().await.unwrap();
        let mut request = vec![0; 4096];
        let _ = socket.read(&mut request).await;
        socket
            .write_all(
                format!(
                    "HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\ncontent-length: {}\r\n\r\n{first_event}",
                    first_event.len() * 2
                )
                .as_bytes(),
            )
            .await
            .unwrap();
    });
    base
}
