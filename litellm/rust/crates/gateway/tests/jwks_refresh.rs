//! A JWT request whose client hangs up while it refreshes the expired JWKS, and the request after it.

mod jwt;

use std::{
    net::SocketAddr,
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
    time::Duration,
};

use axum::{
    Json,
    body::Body,
    extract::Request,
    http::StatusCode,
    routing::{get, post},
};
use litellm_config::{Config, Environment};
use litellm_gateway::{Admit, AppState, Companion, Resources, StoredConfig};
use litellm_license::Entitlements;
use rstest::rstest;
use serde_json::{Value, json};
use tokio::{
    io::AsyncWriteExt,
    net::{TcpListener, TcpStream},
    sync::Notify,
    time::timeout,
};

const PUBLIC_KEY_TTL_SECONDS: u64 = 2;
const WAIT: Duration = Duration::from_secs(10);

/// What the provider answers after the refresh the hung-up request started.
#[derive(Clone, Copy)]
enum Later {
    RotatedKeys,
    NotFound,
}

struct NotifyOnDrop(Arc<Notify>);

impl Drop for NotifyOnDrop {
    fn drop(&mut self) {
        self.0.notify_one();
    }
}

/// Serves the signing key on the first fetch, holds the second open until the gateway drops it, and
/// answers every later fetch with `later`.
struct Idp {
    url: String,
    fetches: Arc<AtomicUsize>,
    held: Arc<Notify>,
    abandoned: Arc<Notify>,
}

async fn idp(later: Later) -> Idp {
    let fetches = Arc::new(AtomicUsize::new(0));
    let (held, abandoned) = (Arc::new(Notify::new()), Arc::new(Notify::new()));
    let (counted, holding, dropping) = (fetches.clone(), held.clone(), abandoned.clone());
    let app = axum::Router::new().route(
        "/jwks.json",
        get(move || {
            let fetch = counted.fetch_add(1, Ordering::SeqCst);
            let (holding, dropping) = (holding.clone(), dropping.clone());
            async move {
                match (fetch, later) {
                    (0, _) => (
                        StatusCode::OK,
                        Json(json!({"keys": [jwt::public_jwk(jwt::KID)]})),
                    ),
                    (1, _) => {
                        let _abandoned = NotifyOnDrop(dropping);
                        holding.notify_one();
                        std::future::pending::<(StatusCode, Json<Value>)>().await
                    }
                    (_, Later::RotatedKeys) => (
                        StatusCode::OK,
                        Json(json!({"keys": [jwt::public_jwk("rotated")]})),
                    ),
                    (_, Later::NotFound) => (StatusCode::NOT_FOUND, Json(json!({"error": "gone"}))),
                }
            }
        }),
    );
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}/jwks.json", listener.local_addr().unwrap());
    litellm_call_scope::spawn_detached(async move {
        let _ = axum::serve(listener, app).await;
    });
    Idp {
        url,
        fetches,
        held,
        abandoned,
    }
}

async fn gateway(jwks_url: String) -> (Arc<Admit>, AppState) {
    litellm_gateway::install_crypto_provider();
    let config = Config::from_yaml(&format!(
        "model_list:
  - model_name: claude
    litellm_params:
      model: anthropic/claude-haiku-5-5
      api_key: provider-key
general_settings:
  master_key: gateway-key
  enable_jwt_auth: true
  litellm_jwtauth:
    admin_allowed_routes: [/v1/messages]
    public_key_ttl: {PUBLIC_KEY_TTL_SECONDS}
"
    ))
    .unwrap();
    let process = move |name: &str| (name == "JWT_PUBLIC_KEY_URL").then(|| jwks_url.clone());
    let resources = Resources::over(&config, Arc::new(process)).unwrap();
    let state = AppState::over(&config, &Environment::default(), &resources)
        .await
        .unwrap();
    let state = AppState {
        entitlements: Arc::new(Entitlements::ServerVerified),
        ..state
    };
    let admit = Arc::new(Admit::new(
        &config,
        &state,
        StoredConfig::Unused,
        Companion::Python,
    ));
    (admit, state)
}

async fn front_door(admit: Arc<Admit>) -> SocketAddr {
    let app = axum::Router::new().route(
        "/v1/messages",
        post(move |request: Request| {
            let admit = admit.clone();
            async move {
                match admit.admit(request).await {
                    Ok(_) => StatusCode::OK,
                    Err(_) => StatusCode::UNAUTHORIZED,
                }
            }
        }),
    );
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    litellm_call_scope::spawn_detached(async move {
        let _ = axum::serve(listener, app).await;
    });
    addr
}

fn admin_token() -> String {
    jwt::issue(
        json!({"scope": "litellm_proxy_admin"}).as_object().unwrap(),
        3600,
    )
}

fn messages_body() -> String {
    json!({"model": "claude", "max_tokens": 16, "messages": []}).to_string()
}

fn messages(token: &str) -> Request {
    Request::post("/v1/messages")
        .header("authorization", format!("Bearer {token}"))
        .header("content-type", "application/json")
        .body(Body::from(messages_body()))
        .unwrap()
}

/// Sends a request that finds the keys expired and hangs up once the refresh it started reaches
/// the provider, which drops the request in the gateway along with its fetch.
async fn hang_up_mid_refresh(front_door: SocketAddr, token: &str, idp: &Idp) {
    let body = messages_body();
    let wire = format!(
        "POST /v1/messages HTTP/1.1\r\nHost: gateway\r\nAuthorization: Bearer {token}\r\n\
         Content-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
        body.len()
    );
    let mut client = TcpStream::connect(front_door).await.unwrap();
    client.write_all(wire.as_bytes()).await.unwrap();
    timeout(WAIT, idp.held.notified())
        .await
        .expect("the expired keys were never refetched");
    drop(client);
    timeout(WAIT, idp.abandoned.notified())
        .await
        .expect("the gateway kept the refresh running after its client hung up");
}

#[rstest]
#[case::rotated_keys(Later::RotatedKeys)]
#[case::provider_refuses(Later::NotFound)]
#[tokio::test(flavor = "multi_thread")]
async fn after_a_client_hangs_up_mid_refresh_the_next_jwt_request_refetches_the_keys(
    #[case] later: Later,
) {
    let idp = idp(later).await;
    let (admit, state) = gateway(idp.url.clone()).await;
    let front_door = front_door(admit.clone()).await;
    let token = admin_token();

    let warm = admit.clone().admit(messages(&token)).await.is_ok();
    tokio::time::sleep(Duration::from_millis(PUBLIC_KEY_TTL_SECONDS * 1000 + 200)).await;
    hang_up_mid_refresh(front_door, &token, &idp).await;
    tokio::time::sleep(Duration::from_millis(200)).await;
    let fetched = idp.fetches.load(Ordering::SeqCst);
    let next = admit.clone().admit(messages(&token)).await.is_ok();
    let refetched = idp.fetches.load(Ordering::SeqCst) > fetched;
    state.close().await;

    assert_eq!((warm, next, refetched), (true, false, true));
}
