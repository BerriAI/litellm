//! The HTTP passthrough over the real ledger, PostgreSQL, Redis and the pooled HTTP clients (plan
//! P4 Task 24; design §8.18.9).
//!
//! D2 exception (plan Global Constraints): the upstream is a local HTTP server that records what
//! it received and answers what the test says, and the injected credential comes from a typed
//! `PassthroughCredentials` stub that returns a fixed header value. The route table, the header
//! policy, the egress, the admission and the settlement run for real.

mod config;
mod core;
mod provider;
mod usage;
pub(crate) mod ws;

use std::net::SocketAddr;
use std::sync::{Arc, Mutex, PoisonError};
use std::time::{Duration, SystemTime};

use axum::Router;
use axum::body::Body;
use axum::extract::{Request, State};
use axum::http::{HeaderName, HeaderValue, StatusCode};
use axum::response::Response;
use bytes::Bytes;
use futures_util::StreamExt;
use futures_util::future::BoxFuture;
use litellm_app::UlidGen;
use litellm_app::auth::{Credentials, Principal};
use litellm_app::error::AppError;
use litellm_app::identity::api_auth::ApiAuthentication;
use litellm_app::passthrough::{
    Audience, Caller, Hit, PassthroughBody, PassthroughConfig, PassthroughConfigService,
    PassthroughParts, PassthroughRequest, PassthroughResponse, PassthroughService,
    PassthroughTarget, RouteTable,
};
use litellm_domain::ids::{CredentialId, DeploymentId, OrgId, RequestId};
use litellm_domain::passthrough::route::HttpMethod;
use litellm_infra_http::{ClientTimeouts, HttpClients, HttpConfig};
use litellm_infra_postgres::passthrough::PgPassthroughRepo;
use litellm_ports::config::DeploymentRow;
use litellm_ports::passthrough::{
    CredentialRefusal, EndpointAuth, EndpointDraft, PassthroughCredentials, PassthroughRepo,
};
use litellm_ports::provider::{AwsCredentials, AwsSessionKeys, ResolvedCredentials, SigningError};
use litellm_test_suite::http_fixture::StaticResolver;
use litellm_util::secret::SecretValue;
use rust_decimal::Decimal;
use tokio_util::sync::CancellationToken;
use ulid::Ulid;

pub(crate) use provider::{credential, equip};
pub(crate) use ws::{WsUpstream, sockets_for};

use super::admission::e2e::Setup;
use super::inference::rig::Rig;

pub(crate) const SECRET: &str = "gateway-held-credential-7f3a";
pub(crate) const CLIENT_KEY: &str = "client-presented-key";
pub(crate) const SIGNATURE: &str = "AWS4-HMAC-SHA256 test-signature";

#[derive(Clone)]
pub(crate) struct Seen {
    pub(crate) target: String,
    pub(crate) headers: Vec<(String, String)>,
    pub(crate) body: Vec<u8>,
}

impl Seen {
    pub(crate) fn header(&self, name: &str) -> Vec<&str> {
        self.headers
            .iter()
            .filter(|(n, _)| n.eq_ignore_ascii_case(name))
            .map(|(_, v)| v.as_str())
            .collect()
    }
}

#[derive(Clone)]
pub(crate) struct Reply {
    pub(crate) status: u16,
    pub(crate) headers: Vec<(&'static str, String)>,
    pub(crate) body: Vec<u8>,
    /// How long the upstream takes before it answers.
    pub(crate) delay: Duration,
}

impl Default for Reply {
    fn default() -> Reply {
        Reply {
            status: 200,
            headers: vec![("content-type", "application/json".to_owned())],
            body: br#"{"ok":true}"#.to_vec(),
            delay: Duration::ZERO,
        }
    }
}

#[derive(Default)]
struct CaptureState {
    seen: Mutex<Vec<Seen>>,
    reply: Mutex<Reply>,
}

/// A local server that records every request and answers with the configured reply.
pub(crate) struct Capture {
    pub(crate) addr: SocketAddr,
    state: Arc<CaptureState>,
    task: tokio::task::JoinHandle<()>,
}

async fn record(State(state): State<Arc<CaptureState>>, req: Request) -> Response {
    let (parts, body) = req.into_parts();
    let bytes = axum::body::to_bytes(body, 8 * 1024 * 1024)
        .await
        .unwrap_or_default();
    let seen = Seen {
        target: parts
            .uri
            .path_and_query()
            .map(ToString::to_string)
            .unwrap_or_default(),
        headers: parts
            .headers
            .iter()
            .map(|(n, v)| (n.to_string(), v.to_str().unwrap_or_default().to_owned()))
            .collect(),
        body: bytes.to_vec(),
    };
    state
        .seen
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .push(seen);
    let reply = state
        .reply
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .clone();
    tokio::time::sleep(reply.delay).await;
    let mut response = Response::new(Body::from(reply.body));
    *response.status_mut() = StatusCode::from_u16(reply.status).unwrap();
    for (name, value) in reply.headers {
        response.headers_mut().append(
            HeaderName::from_static(name),
            HeaderValue::from_str(&value).unwrap(),
        );
    }
    response
}

impl Capture {
    pub(crate) async fn start() -> Capture {
        let state = Arc::new(CaptureState::default());
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let app = Router::new()
            .fallback(record)
            .with_state(Arc::clone(&state));
        let task = tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });
        Capture { addr, state, task }
    }

    pub(crate) fn url(&self) -> String {
        format!("http://{}", self.addr)
    }

    pub(crate) fn seen(&self) -> Vec<Seen> {
        self.state
            .seen
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }

    pub(crate) fn reply_with(&self, reply: Reply) {
        *self
            .state
            .reply
            .lock()
            .unwrap_or_else(PoisonError::into_inner) = reply;
    }
}

impl Drop for Capture {
    fn drop(&mut self) {
        self.task.abort();
    }
}

/// The credential stub: a fixed header for the credentials that exist, and the origins it was
/// asked about. A cloud provider route's deployment credential is the kind `cloud` says, and the
/// deployments it was asked for are recorded.
pub(crate) struct Creds {
    pub(crate) origins: Mutex<Vec<String>>,
    pub(crate) owners: Mutex<Vec<(Option<OrgId>, CredentialId)>>,
    pub(crate) cloud: Mutex<CloudCred>,
    pub(crate) deployments: Mutex<Vec<(DeploymentId, Option<OrgId>, String)>>,
}

/// What the stub resolves a cloud provider route's deployment credential to.
#[derive(Clone)]
pub(crate) enum CloudCred {
    Header,
    AzureAd,
    SigV4(Arc<Signer>),
    Refused(CredentialRefusal),
}

/// A SigV4 identity that records what it signed and adds a fixed signature.
#[derive(Default)]
pub(crate) struct Signer {
    pub(crate) signed: Mutex<Vec<Signed>>,
}

#[derive(Clone, Debug)]
pub(crate) struct Signed {
    pub(crate) service: String,
    pub(crate) region: String,
    pub(crate) uri: String,
    pub(crate) headers: Vec<String>,
}

impl AwsCredentials for Signer {
    fn sign<'a>(
        &'a self,
        req: &'a mut http::Request<Bytes>,
        service: &'a str,
        region: &'a str,
        _: SystemTime,
    ) -> BoxFuture<'a, Result<(), SigningError>> {
        Box::pin(async move {
            self.signed
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .push(Signed {
                    service: service.to_owned(),
                    region: region.to_owned(),
                    uri: req.uri().to_string(),
                    headers: req
                        .headers()
                        .keys()
                        .map(|n| n.as_str().to_owned())
                        .collect(),
                });
            req.headers_mut()
                .insert("authorization", http::HeaderValue::from_static(SIGNATURE));
            req.headers_mut().insert(
                "x-amz-date",
                http::HeaderValue::from_static("20261205T000000Z"),
            );
            Ok(())
        })
    }

    fn session_keys(&self) -> BoxFuture<'_, Result<AwsSessionKeys, SigningError>> {
        Box::pin(std::future::ready(Err(SigningError(
            "the test signer only signs".to_owned(),
        ))))
    }
}

impl PassthroughCredentials for Creds {
    fn resolve<'a>(
        &'a self,
        owner: Option<OrgId>,
        credential: CredentialId,
        origin: &'a str,
    ) -> BoxFuture<'a, Result<ResolvedCredentials, CredentialRefusal>> {
        self.owners
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push((owner, credential));
        self.origins
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push(origin.to_owned());
        Box::pin(std::future::ready(Ok(ResolvedCredentials::Header {
            name: HeaderName::from_static("x-api-key"),
            value: SecretValue::new(SECRET),
        })))
    }

    fn resolve_deployment<'a>(
        &'a self,
        deployment: &'a DeploymentRow,
        origin: &'a str,
    ) -> BoxFuture<'a, Result<ResolvedCredentials, CredentialRefusal>> {
        self.deployments
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push((deployment.id, deployment.owner_org, origin.to_owned()));
        let kind = self
            .cloud
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone();
        Box::pin(std::future::ready(match kind {
            CloudCred::Header => Ok(ResolvedCredentials::Header {
                name: HeaderName::from_static("api-key"),
                value: SecretValue::new(SECRET),
            }),
            CloudCred::AzureAd => Ok(ResolvedCredentials::AzureAd(SecretValue::new(SECRET))),
            CloudCred::SigV4(signer) => Ok(ResolvedCredentials::AwsSigV4(signer)),
            CloudCred::Refused(refusal) => Err(refusal),
        }))
    }
}

pub(crate) struct World {
    pub(crate) rig: Rig,
    pub(crate) capture: Capture,
    pub(crate) repo: Arc<PgPassthroughRepo>,
    pub(crate) table: Arc<RouteTable>,
    pub(crate) config: PassthroughConfigService,
    pub(crate) service: Arc<PassthroughService>,
    pub(crate) creds: Arc<Creds>,
    pub(crate) principal: Arc<Principal>,
}

pub(crate) fn cfg() -> PassthroughConfig {
    PassthroughConfig {
        default_body_limit: 32 * 1024 * 1024,
        builtin_routes_first: false,
        acl_cache_ttl: Duration::from_millis(50),
        settle_retries: 2,
    }
}

pub(crate) async fn world(case: &str) -> World {
    world_with(case, Setup::default(), 1000).await
}

pub(crate) struct Wiring {
    pub(crate) repo: Arc<PgPassthroughRepo>,
    pub(crate) table: Arc<RouteTable>,
    pub(crate) config: PassthroughConfigService,
    pub(crate) service: Arc<PassthroughService>,
    pub(crate) creds: Arc<Creds>,
}

pub(crate) fn wire(rig: &Rig, anonymous_per_minute: u64) -> Wiring {
    let repo = Arc::new(PgPassthroughRepo::new(rig.pools()));
    let table = Arc::new(RouteTable::new(
        litellm_domain::passthrough::provider::routes().unwrap(),
        false,
    ));
    let config = PassthroughConfigService::new(
        Arc::clone(&repo) as Arc<dyn PassthroughRepo>,
        Arc::clone(&table),
        Arc::new(UlidGen),
        cfg().default_body_limit,
    );
    let creds = Arc::new(Creds {
        origins: Mutex::new(Vec::new()),
        owners: Mutex::new(Vec::new()),
        cloud: Mutex::new(CloudCred::Header),
        deployments: Mutex::new(Vec::new()),
    });
    let upstream = litellm_infra_http::passthrough::HttpPassthroughUpstream::new(
        HttpClients::with_resolver(
            HttpConfig::default(),
            Arc::new(StaticResolver::new(&[(
                "internal.example",
                &["10.0.0.9".parse::<std::net::IpAddr>().unwrap()],
            )])),
        )
        .unwrap(),
        litellm_infra_http::UrlPolicy::with_allowed(vec!["127.0.0.0/8".parse().unwrap()]),
        ClientTimeouts {
            connect: Duration::from_secs(5),
            total: Some(Duration::from_secs(30)),
        },
    );
    let services = rig.services();
    let service = Arc::new(PassthroughService::new(PassthroughParts {
        jobs: Some(Arc::clone(&services.jobs)),
        repo: Arc::clone(&repo) as Arc<dyn PassthroughRepo>,
        upstream: Arc::new(upstream),
        credentials: Arc::clone(&creds) as Arc<dyn PassthroughCredentials>,
        admission: Arc::clone(&services.admission),
        resources: Arc::clone(&services.resources),
        snapshot: services.snapshot.clone(),
        clock: Arc::clone(&services.clock),
        ids: Arc::clone(&services.ids),
        gate: Arc::new(litellm_app::passthrough::AnonymousThrottle::new(
            rig.limiter(),
            anonymous_per_minute,
        )),
        table: Arc::clone(&table),
        tasks: services.tasks.clone(),
        cfg: cfg(),
    }));
    Wiring {
        repo,
        table,
        config,
        service,
        creds,
    }
}

pub(crate) async fn world_with(case: &str, setup: Setup, anonymous_per_minute: u64) -> World {
    let rig = Rig::open_full(case, setup, false, Vec::new()).await;
    let capture = Capture::start().await;
    let Wiring {
        repo,
        table,
        config,
        service,
        creds,
    } = wire(&rig, anonymous_per_minute);
    let principal = principal_of(&rig, rig.key_secret()).await;
    World {
        rig,
        capture,
        repo,
        table,
        config,
        service,
        creds,
        principal,
    }
}

pub(crate) async fn principal_of(rig: &Rig, secret: &SecretValue) -> Arc<Principal> {
    let services = rig.services();
    services
        .auth
        .authenticate_inference(
            Some(&Credentials::Bearer(secret.clone())),
            &litellm_app::auth::RequestContext {
                peer: [127, 0, 0, 1].into(),
                client_ip: [127, 0, 0, 1].into(),
                route: "/pt".to_owned(),
                trusted_peer: false,
                identity_headers: std::collections::BTreeMap::new(),
                method: "POST".to_owned(),
                webhook_headers: std::collections::BTreeMap::new(),
            },
        )
        .await
        .expect("the key authenticates")
}

pub(crate) fn draft(path: &str, target: &str) -> EndpointDraft {
    EndpointDraft {
        org: None,
        path: path.to_owned(),
        target: target.to_owned(),
        credential: None,
        auth: EndpointAuth::Required,
        cost_per_request: Decimal::ZERO,
        max_cost_per_request: None,
        usage_parser: None,
        body_limit_bytes: None,
        allow_streaming: true,
        methods: Vec::new(),
        include_subpath: true,
        allowed_headers: Vec::new(),
    }
}

pub(crate) fn request(method: HttpMethod, path: &str, body: &[u8]) -> PassthroughRequest {
    PassthroughRequest {
        method,
        path: path.to_owned(),
        query: None,
        headers: vec![
            ("authorization".to_owned(), format!("Bearer {CLIENT_KEY}")),
            ("x-api-key".to_owned(), CLIENT_KEY.to_owned()),
            ("content-type".to_owned(), "application/json".to_owned()),
        ],
        body: Bytes::copy_from_slice(body),
        request_id: RequestId::from_ulid(Ulid::new()),
        cancel: CancellationToken::new(),
    }
}

impl World {
    /// Writes `draft` to the registry (bypassing the config checks) and reloads the table.
    pub(crate) async fn register(&self, draft: &EndpointDraft) {
        self.repo
            .write(
                litellm_domain::ids::PassthroughEndpointId::new(Ulid::new()),
                None,
                draft,
            )
            .await
            .unwrap();
        self.config.reload().await.unwrap();
    }

    pub(crate) fn target(&self, method: HttpMethod, path: &str) -> Arc<PassthroughTarget> {
        match self
            .table
            .lookup(method, path, Audience::Org(self.principal.org))
        {
            Hit::Endpoint(target) => target,
            Hit::Pass => panic!("no endpoint serves {path}"),
        }
    }

    pub(crate) async fn call(
        &self,
        method: HttpMethod,
        path: &str,
        body: &[u8],
    ) -> Result<PassthroughResponse, AppError> {
        let target = self.target(method, path);
        self.service
            .call(
                Caller::Keyed(&self.principal),
                &target,
                request(method, path, body),
            )
            .await
    }

    pub(crate) async fn close(self) {
        self.rig.close().await;
    }
}

/// The whole body of a response, consuming the stream to its end (the settlement has run then).
pub(crate) async fn read_all(
    response: PassthroughResponse,
) -> (u16, Vec<(String, String)>, Vec<u8>) {
    let body = match response.body {
        PassthroughBody::Complete(bytes) => bytes.to_vec(),
        PassthroughBody::Stream(mut stream) => {
            let mut all = Vec::new();
            while let Some(chunk) = stream.next().await {
                all.extend_from_slice(&chunk.unwrap());
            }
            all
        }
    };
    (response.status, response.headers, body)
}
