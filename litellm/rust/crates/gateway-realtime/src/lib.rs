//! WebSocket pass-through to the providers' own realtime APIs.
//!
//! The handshake is answered by hand rather than through axum's `WebSocketUpgrade`, for two
//! reasons. The provider's socket is opened before the client's `101`, so a provider that refuses
//! the session is answered as an HTTP refusal with the provider's status, which an upgrade that
//! has already been accepted cannot do. And both sockets are tungstenite streams, so a frame moves
//! between them as the same `Message` with no conversion to axum's own frame type and back.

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
    /// Where each provider's key and base URL are read, on every session.
    pub environment: Arc<dyn Lookup + Send + Sync>,
    /// The clients the provider's socket is opened with.
    pub pool: Arc<HttpClientPool>,
    /// The settings a client is picked from `pool` by.
    pub http: HttpClientConfig,
}

/// Every provider's realtime paths. The mounting server authenticates the caller.
pub fn router(realtime: Arc<Realtime>) -> Router {
    <Provider as strum::VariantArray>::VARIANTS
        .iter()
        .fold(Router::new(), |router, provider| {
            router.merge(router_for(realtime.clone(), *provider))
        })
}

/// One provider's realtime paths, for a server that authenticates each provider's callers in
/// the schemes that provider's clients send. The mounting server authenticates the caller.
pub fn router_for(realtime: Arc<Realtime>, provider: Provider) -> Router {
    provider.paths().iter().fold(Router::new(), |router, path| {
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
        provider.url(environment, request.uri().query())?.as_str(),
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
/// version there is. This is what axum's `WebSocketUpgrade` does inside (the version 13 upgrade
/// check, then `derive_accept_key` as RFC 6455 section 4.2.2 sets out), done by hand because the
/// client's `101` is only sent once the provider's handshake has succeeded. The crate doc says why.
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
