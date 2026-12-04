//! What the OpenAI, Google and Anthropic adapter tests share: a deployment on a local recording
//! server, the call around a request, and the real catalog for the cost bounds. The upstream
//! answers are written by the tests (see `litellm_test_suite::recording_server`).

use std::sync::{Arc, Mutex, OnceLock, PoisonError};
use std::time::{Duration, Instant};

use futures_util::future::BoxFuture;
use ipnet::IpNet;
use litellm_domain::cost::catalog::{CatalogDocument, CatalogEntry, parse_document};
use litellm_domain::cost::version::{OverridesRevision, PriceVersion};
use litellm_domain::ids::{CatalogVersionId, DeploymentId, ModelGroupId, OrgId};
use litellm_domain::router::Timeouts;
use litellm_domain::router::policy::{DeploymentParams, Endpoint};
use litellm_infra_http::{HttpClients, HttpConfig, UrlPolicy};
use litellm_ports::clock::{Clock, IdGen};
use litellm_ports::config::DeploymentRow;
use litellm_ports::passthrough::{FaultKind, UpstreamFault, UpstreamSocket};
use litellm_ports::provider::{Call, DeploymentView, PriceLookup, ProviderId, ResolvedCredentials};
use litellm_ports::session::{DialRequest, SocketDialer};
use litellm_util::secret::SecretValue;
use tokio_util::sync::CancellationToken;
use ulid::Ulid;
use url::Url;

pub(crate) const SECRET: &str = "sk-test-secret-value";

fn catalog() -> &'static CatalogDocument {
    static DOC: OnceLock<CatalogDocument> = OnceLock::new();
    DOC.get_or_init(|| {
        let bytes = std::fs::read(litellm_test_suite::catalog_path()).unwrap();
        parse_document(&bytes).unwrap()
    })
}

/// Prices from the real catalog JSON, the way the production `SnapshotPrices` finds a model.
pub(crate) struct RealCatalog;

impl PriceLookup for RealCatalog {
    fn model(
        &self,
        _: &PriceVersion,
        provider: &ProviderId,
        model: &str,
    ) -> Option<Arc<CatalogEntry>> {
        litellm_app::catalog::lookup(catalog(), &provider.0, model)
            .cloned()
            .map(Arc::new)
    }
}

pub(crate) struct FixedClock;

impl Clock for FixedClock {
    fn now(&self) -> jiff::Timestamp {
        "2026-11-08T09:00:00Z".parse().unwrap()
    }
}

pub(crate) struct Ulids;

impl IdGen for Ulids {
    fn ulid(&self) -> Ulid {
        Ulid::new()
    }
}

pub(crate) fn loopback() -> UrlPolicy {
    UrlPolicy::with_allowed(vec!["127.0.0.0/8".parse::<IpNet>().unwrap()])
}

pub(crate) fn http() -> HttpClients {
    HttpClients::new(HttpConfig::default()).unwrap()
}

pub(crate) fn price() -> PriceVersion {
    PriceVersion {
        catalog: CatalogVersionId::new(Ulid::new()),
        overrides: OverridesRevision(1),
    }
}

pub(crate) fn timeouts() -> Timeouts {
    Timeouts {
        connect: Duration::from_secs(2),
        ttft: Duration::from_secs(5),
        idle: Duration::from_secs(5),
        total_non_stream: Duration::from_secs(5),
    }
}

pub(crate) fn header(name: &str, value: &str) -> ResolvedCredentials {
    ResolvedCredentials::Header {
        name: http::HeaderName::from_bytes(name.as_bytes()).unwrap(),
        value: SecretValue::new(value),
    }
}

pub(crate) fn bearer() -> ResolvedCredentials {
    header("authorization", &format!("Bearer {SECRET}"))
}

/// One deployment on `base`.
pub(crate) struct Target {
    pub(crate) row: DeploymentRow,
    base: Url,
    /// The catalog's flags of the model; `None` is a model the catalog does not list.
    pub(crate) flags: Option<litellm_ports::provider::ModelFlags>,
}

impl Target {
    pub(crate) fn new(provider: &str, base: &str, model: &str) -> Target {
        Target::owned(provider, base, model, None, DeploymentParams::default())
    }

    pub(crate) fn owned(
        provider: &str,
        base: &str,
        model: &str,
        owner: Option<OrgId>,
        params: DeploymentParams,
    ) -> Target {
        let base = Url::parse(base).unwrap();
        let row = DeploymentRow {
            id: DeploymentId::new(Ulid::new()),
            model_group_id: ModelGroupId::new(Ulid::new()),
            owner_org: owner,
            provider: provider.to_owned(),
            endpoint: Endpoint::Url {
                base_url: base.clone(),
            },
            upstream_model: model.to_owned(),
            protocol: None,
            weight: 1,
            region: None,
            tags: Vec::new(),
            params,
            credential_id: None,
            enabled: true,
            version: 1,
            rpm: None,
            tpm: None,
            ptu_count: None,
            cost_per_ptu_per_hour: None,
            subscription_account: None,

            lar1_type: None,
        };
        Target {
            row,
            base,
            flags: None,
        }
    }

    pub(crate) fn view(&self) -> DeploymentView<'_> {
        DeploymentView {
            row: &self.row,
            captured_model: None,
            base_url: &self.base,
            provider_params: &self.row.params.provider,
            flags: self.flags,
        }
    }
}

pub(crate) fn call<'a, R>(
    request: R,
    deployment: &'a DeploymentView<'a>,
    credentials: &'a ResolvedCredentials,
    span: &'a tracing::Span,
) -> Call<'a, R> {
    Call {
        request,
        deployment,
        credentials,
        timeouts: timeouts(),
        request_budget: Instant::now() + Duration::from_secs(60),
        cancel: CancellationToken::new(),
        span,
        attempt_index: 0,
        session_id: None,
        client_headers: litellm_ports::provider::ClientHeaders::default(),
    }
}

/// A dialer that records the handshakes it is asked for and opens the sockets it was given.
#[derive(Default)]
pub(crate) struct ScriptedDialer {
    dialed: Mutex<Vec<DialRequest>>,
    sockets: Mutex<Vec<Result<UpstreamSocket, UpstreamFault>>>,
}

impl ScriptedDialer {
    pub(crate) fn with(socket: Result<UpstreamSocket, UpstreamFault>) -> Arc<ScriptedDialer> {
        let dialer = ScriptedDialer::default();
        dialer
            .sockets
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push(socket);
        Arc::new(dialer)
    }

    pub(crate) fn dialed(&self) -> Vec<DialRequest> {
        std::mem::take(&mut *self.dialed.lock().unwrap_or_else(PoisonError::into_inner))
    }
}

impl SocketDialer for ScriptedDialer {
    fn dial(&self, request: DialRequest) -> BoxFuture<'_, Result<UpstreamSocket, UpstreamFault>> {
        self.dialed
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push(request);
        let next = self
            .sockets
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .pop()
            .unwrap_or(Err(UpstreamFault {
                kind: FaultKind::Connect,
                sent: false,
            }));
        Box::pin(std::future::ready(next))
    }
}

pub(crate) fn openai_adapter(
    flavor: litellm_infra_providers_openai::Flavor,
    sockets: Arc<ScriptedDialer>,
) -> litellm_infra_providers_openai::OpenAiFamilies {
    litellm_infra_providers_openai::OpenAiFamilies::new(
        flavor,
        litellm_infra_providers_openai::OpenAiDeps {
            http: http(),
            global_policy: loopback(),
            sockets,
            prices: Arc::new(RealCatalog),
            clock: Arc::new(FixedClock),
            ids: Arc::new(Ulids),
        },
    )
}

/// An open upstream socket that delivers `incoming` and records what is sent to it.
pub(crate) fn socket(
    incoming: Vec<litellm_ports::passthrough::SocketMessage>,
) -> (
    UpstreamSocket,
    Arc<Mutex<Vec<litellm_ports::passthrough::SocketMessage>>>,
) {
    use futures_util::StreamExt;
    let sent = Arc::new(Mutex::new(Vec::new()));
    let record = Arc::clone(&sent);
    let sink = futures_util::sink::unfold(
        (),
        move |(), message: litellm_ports::passthrough::SocketMessage| {
            let record = Arc::clone(&record);
            async move {
                record
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner)
                    .push(message);
                Ok::<(), UpstreamFault>(())
            }
        },
    );
    let events = futures_util::stream::iter(incoming.into_iter().map(Ok)).boxed();
    (
        UpstreamSocket {
            sink: Box::pin(sink),
            events,
        },
        sent,
    )
}

/// A shipped spec's adapter wired to a deployment on a local recording server, with the key the
/// adapter resolved from the test secret. `chat_base` is the path the deployment's base URL
/// carries below the server.
pub(crate) struct ServiceRig {
    pub(crate) server: litellm_test_suite::recording_server::RecordingServer,
    pub(crate) target: Target,
    pub(crate) adapter: litellm_infra_providers_compat::adapter::CompatAdapter,
    pub(crate) creds: ResolvedCredentials,
}

impl ServiceRig {
    pub(crate) async fn new(provider: &str, chat_base: &str, model: &str) -> ServiceRig {
        let server = litellm_test_suite::recording_server::RecordingServer::start()
            .await
            .unwrap();
        let base = format!("{}{chat_base}", server.base_url());
        let text = litellm_infra_providers_compat::BUILTIN_SPECS
            .iter()
            .find(|(spec, _)| *spec == provider)
            .map(|(_, text)| *text)
            .unwrap();
        let adapter = super::p5_services::adapter(text);
        let creds = adapter
            .credentials_for(None, &SecretValue::new(SECRET))
            .unwrap();
        ServiceRig {
            target: Target::new(provider, &base, model),
            server,
            adapter,
            creds,
        }
    }
}
