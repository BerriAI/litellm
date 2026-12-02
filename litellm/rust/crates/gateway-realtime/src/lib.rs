//! WebSocket pass-through to the providers' own realtime APIs.

mod error;
mod provider;
mod relay;

use std::{sync::Arc, time::Duration};

use axum::{
    Router,
    extract::Request,
    http::{
        HeaderMap, HeaderValue, StatusCode, Version,
        header::{
            AUTHORIZATION, CONNECTION, SEC_WEBSOCKET_ACCEPT, SEC_WEBSOCKET_KEY,
            SEC_WEBSOCKET_VERSION, UPGRADE,
        },
    },
    response::{IntoResponse, Response},
    routing::get,
};
use hyper::upgrade::OnUpgrade;
use hyper_util::rt::TokioIo;
use litellm_env::Lookup;
use litellm_http::{ClientVariant, HttpClientConfig, HttpClientPool, websocket};
use tokio_tungstenite::{
    WebSocketStream,
    tungstenite::{handshake::derive_accept_key, protocol::Role},
};

pub use error::Error;
pub use provider::Provider;

/// How long a provider has to answer the handshake.
const HANDSHAKE_TIMEOUT: Duration = Duration::from_secs(30);

/// What a session is opened with: where the providers' keys are read from and the clients that
/// reach them.
pub struct Realtime {
    pub environment: Arc<dyn Lookup + Send + Sync>,
    pub pool: Arc<HttpClientPool>,
    pub http: HttpClientConfig,
}

/// Every provider's realtime paths. The mounting server authenticates the caller.
pub fn router(realtime: Arc<Realtime>) -> Router {
    <Provider as strum::VariantArray>::VARIANTS
        .iter()
        .flat_map(|provider| provider.paths().iter().map(move |path| (*provider, *path)))
        .fold(Router::new(), |router, (provider, path)| {
            let realtime = realtime.clone();
            router.route(
                path,
                get(move |request: Request| open(realtime, provider, request)),
            )
        })
}

/// Opens the provider's socket with the provider's key and the client's query, then switches the
/// client's connection and relays between the two.
async fn open(
    realtime: Arc<Realtime>,
    provider: Provider,
    mut request: Request,
) -> Result<Response, Error> {
    let accept = accept_key(&request).ok_or(Error::NotAHandshake)?;
    let downstream = request
        .extensions_mut()
        .remove::<OnUpgrade>()
        .ok_or(Error::NotAHandshake)?;
    let environment = &*realtime.environment;
    let key = provider
        .key(environment)
        .ok_or(Error::MissingKey(provider))?;
    let authorization = provider.authorization(&key).map_err(Error::UnsendableKey)?;
    let client = realtime
        .pool
        .client(&realtime.http, ClientVariant::Provider)?;
    let upstream = websocket::connect(
        &client,
        &provider.url(environment, request.uri().query()),
        HeaderMap::from_iter([(AUTHORIZATION, authorization)]),
        Some(HANDSHAKE_TIMEOUT),
    )
    .await?;
    litellm_call_scope::spawn_in_call(async move {
        match downstream.await {
            Ok(upgraded) => {
                let client =
                    WebSocketStream::from_raw_socket(TokioIo::new(upgraded), Role::Server, None)
                        .await;
                relay::relay(client, upstream).await;
            }
            Err(_) => tracing::debug!("realtime client left before its connection switched"),
        }
    });
    tracing::debug!(provider = <&str>::from(provider), "realtime session opened");
    Ok((
        StatusCode::SWITCHING_PROTOCOLS,
        [
            (CONNECTION, HeaderValue::from_static("upgrade")),
            (UPGRADE, HeaderValue::from_static("websocket")),
            (SEC_WEBSOCKET_ACCEPT, accept),
        ],
    )
        .into_response())
}

/// The `Sec-WebSocket-Accept` that answers `request`, when it is a WebSocket handshake of the one
/// version there is.
fn accept_key(request: &Request) -> Option<HeaderValue> {
    let headers = request.headers();
    let upgrades = headers
        .get(UPGRADE)
        .is_some_and(|value| value.as_bytes().eq_ignore_ascii_case(b"websocket"))
        && headers
            .get_all(CONNECTION)
            .iter()
            .filter_map(|value| value.to_str().ok())
            .flat_map(|value| value.split(','))
            .any(|token| token.trim().eq_ignore_ascii_case("upgrade"));
    let version = headers
        .get(SEC_WEBSOCKET_VERSION)
        .is_some_and(|version| version == "13");
    if request.version() != Version::HTTP_11 || !upgrades || !version {
        return None;
    }
    let key = headers.get(SEC_WEBSOCKET_KEY)?;
    HeaderValue::try_from(derive_accept_key(key.as_bytes())).ok()
}
