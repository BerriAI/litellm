//! The repository host and prompt service of the source tests, and the credential store they use.
//!
//! D2 exception: the peer is a local server that serves what the test chooses and records the
//! requests it receives. The paths follow the public API documents named in
//! `fixtures/prompt_sources/SOURCE.toml`; the peer lets the tests check this repository's request
//! construction, limits and error handling, never a vendor's behavior.

use std::collections::BTreeMap;
use std::net::SocketAddr;
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use axum::Router;
use axum::extract::{Request, State};
use axum::http::{HeaderMap, StatusCode, header};
use axum::response::{IntoResponse, Response};
use axum::routing::any;
use futures_util::future::BoxFuture;
use litellm_app::agents::{AgentCredentials, CredentialOwner, CredentialsUnavailable};
use litellm_domain::ids::CredentialId;
use litellm_util::secret::SecretValue;
use tokio::task::JoinHandle;

#[derive(Clone)]
pub(crate) enum Mode {
    Text(String),
    Bytes(Vec<u8>),
    Status(u16),
    Sleep(Duration),
    Redirect(String),
}

#[derive(Debug, Clone)]
pub(crate) struct Hit {
    pub(crate) uri: String,
    pub(crate) private_token: Option<String>,
    pub(crate) authorization: Option<String>,
    pub(crate) api_key: Option<String>,
}

pub(crate) struct Peer {
    addr: SocketAddr,
    hits: Arc<Mutex<Vec<Hit>>>,
    mode: Arc<Mutex<Mode>>,
    task: JoinHandle<()>,
}

#[derive(Clone)]
struct PeerState {
    hits: Arc<Mutex<Vec<Hit>>>,
    mode: Arc<Mutex<Mode>>,
}

async fn serve(State(state): State<PeerState>, request: Request) -> Response {
    let headers: &HeaderMap = request.headers();
    let text = |name: &str| {
        headers
            .get(name)
            .and_then(|value| value.to_str().ok())
            .map(str::to_owned)
    };
    state
        .hits
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .push(Hit {
            uri: request.uri().to_string(),
            private_token: text("private-token"),
            authorization: text("authorization"),
            api_key: text("x-api-key"),
        });
    let mode = state
        .mode
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .clone();
    match mode {
        Mode::Text(body) => body.into_response(),
        Mode::Bytes(body) => body.into_response(),
        Mode::Status(code) => StatusCode::from_u16(code).unwrap().into_response(),
        Mode::Sleep(wait) => {
            tokio::time::sleep(wait).await;
            "late".into_response()
        }
        Mode::Redirect(to) => (StatusCode::FOUND, [(header::LOCATION, to)]).into_response(),
    }
}

impl Peer {
    pub(crate) async fn start(mode: Mode) -> Peer {
        let listener = tokio::net::TcpListener::bind(("127.0.0.1", 0))
            .await
            .unwrap();
        let addr = listener.local_addr().unwrap();
        let hits = Arc::new(Mutex::new(Vec::new()));
        let mode = Arc::new(Mutex::new(mode));
        let app = Router::new()
            .route("/{*rest}", any(serve))
            .with_state(PeerState {
                hits: Arc::clone(&hits),
                mode: Arc::clone(&mode),
            });
        let task = tokio::spawn(async move {
            if let Err(error) = axum::serve(listener, app).await {
                eprintln!("peer stopped: {error}");
            }
        });
        Peer {
            addr,
            hits,
            mode,
            task,
        }
    }

    pub(crate) fn base(&self, path: &str) -> String {
        format!("http://127.0.0.1:{}{path}", self.addr.port())
    }

    pub(crate) fn set(&self, mode: Mode) {
        *self.mode.lock().unwrap_or_else(PoisonError::into_inner) = mode;
    }

    pub(crate) fn hits(&self) -> Vec<Hit> {
        self.hits
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }
}

impl Drop for Peer {
    fn drop(&mut self) {
        self.task.abort();
    }
}

#[derive(Default)]
pub(crate) struct Creds {
    pub(crate) rows: Mutex<BTreeMap<CredentialId, (CredentialOwner, String)>>,
}

pub(crate) struct SharedCreds(pub(crate) Arc<Creds>);

impl AgentCredentials for SharedCreds {
    fn owner(
        &self,
        id: CredentialId,
    ) -> BoxFuture<'_, Result<Option<CredentialOwner>, CredentialsUnavailable>> {
        Box::pin(async move {
            let rows = self.0.rows.lock().unwrap_or_else(PoisonError::into_inner);
            Ok(rows.get(&id).map(|(owner, _)| *owner))
        })
    }

    fn open_secret(
        &self,
        id: CredentialId,
    ) -> BoxFuture<'_, Result<SecretValue, CredentialsUnavailable>> {
        Box::pin(async move {
            let rows = self.0.rows.lock().unwrap_or_else(PoisonError::into_inner);
            rows.get(&id)
                .map(|(_, secret)| SecretValue::new(secret.clone()))
                .ok_or(CredentialsUnavailable)
        })
    }
}

pub(crate) type TestSources = litellm_app::prompts::PromptSources<
    litellm_infra_postgres::prompts::PgPromptRepo,
    litellm_infra_prompt_sources::RepositorySource<litellm_infra_http::HttpAgentOutbound>,
    SharedCreds,
    litellm_infra_prompt_sources::MiniJinjaEngine,
    litellm_app::UlidGen,
>;

/// The prompt sources over real PostgreSQL, the real outbound client and the real URL policy; the
/// loopback range is the one private network a global prompt may reach.
pub(crate) fn test_sources(
    pools: &litellm_infra_postgres::pools::PgPools,
    creds: Arc<Creds>,
    limits: litellm_ports::platform::FetchLimits,
) -> TestSources {
    let clients = Arc::new(
        litellm_infra_http::HttpClients::new(litellm_infra_http::HttpConfig::default()).unwrap(),
    );
    let outbound =
        litellm_infra_http::HttpAgentOutbound::new(clients, vec!["127.0.0.0/8".parse().unwrap()]);
    litellm_app::prompts::PromptSources::new(
        litellm_infra_postgres::prompts::PgPromptRepo::new(pools),
        litellm_infra_prompt_sources::RepositorySource::new(outbound),
        SharedCreds(creds),
        litellm_infra_prompt_sources::MiniJinjaEngine::new(
            litellm_infra_prompt_sources::EngineLimits::default(),
        ),
        litellm_app::UlidGen,
        limits,
    )
}
