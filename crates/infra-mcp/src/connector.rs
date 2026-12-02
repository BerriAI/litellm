use std::future::Future;
use std::sync::Arc;
use std::time::Duration;

use futures_util::future::BoxFuture;
use litellm_domain::ids::OrgId;
use litellm_domain::mcp::pin::ToolDef;
use litellm_domain::mcp::server::{McpServerDef, ProtocolPin, UpstreamTransport};
use litellm_domain::mcp::session::UpstreamRef;
use litellm_infra_http::{Egress, HttpClients, UrlPolicy};
use litellm_ports::mcp::{
    CallContext, ConnectError, CredentialSource, ItemPage, ResolvedCredential, ToolPage,
    ToolResume, UpstreamClient, UpstreamConnector, UpstreamError,
};
use rmcp::ServiceExt;
use rmcp::model::ClientConfig;
use rmcp::service::{RoleClient, RunningService, ServiceError};
use rmcp::transport::StreamableHttpClientTransport;
use rmcp::transport::streamable_http_client::StreamableHttpClientTransportConfig;
use serde::de::DeserializeOwned;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use tokio_util::sync::CancellationToken;

use crate::failure::{FailureClass, FailureSlot};
use crate::http::{BackendCredential, BackendLimits, GatewayHttpBackend};
use crate::sse::{LegacySseTransport, SseContext, SseError};

const CLIENT_NAME: &str = "litellm-gateway";
const FINGERPRINT_DOMAIN: &[u8] = b"litellm-mcp-upstream-credential-v1\0";

#[derive(Debug, Clone)]
pub struct ConnectorConfig {
    pub global_policy: UrlPolicy,
    pub org_policy: UrlPolicy,
    pub limits: BackendLimits,
    pub max_pooled: u64,
    pub idle_ttl: Duration,
}

#[derive(Clone, PartialEq, Eq, Hash)]
struct PooledKey {
    owner_org: Option<OrgId>,
    name: String,
    upstream_session: String,
    credential_fp: [u8; 32],
}

/// A live upstream connection. It is only ever handed to a caller presenting the credential
/// fingerprint it was opened with.
struct Pooled {
    service: RunningService<RoleClient, ClientConfig>,
    backend: Option<GatewayHttpBackend>,
    failure: FailureSlot,
    definition: [u8; 32],
    request_timeout: Duration,
}

/// Opens upstream MCP connections and keeps live ones per (server, upstream session,
/// credential fingerprint), see ruling E-T10-1.
pub struct McpUpstreamConnector {
    clients: HttpClients,
    cfg: ConnectorConfig,
    pool: moka::sync::Cache<PooledKey, Arc<Pooled>>,
}

impl McpUpstreamConnector {
    pub fn new(clients: HttpClients, cfg: ConnectorConfig) -> McpUpstreamConnector {
        let pool = moka::sync::Cache::builder()
            .max_capacity(cfg.max_pooled)
            .time_to_idle(cfg.idle_ttl)
            .build();
        McpUpstreamConnector { clients, cfg, pool }
    }

    async fn connect_inner(
        &self,
        server: &McpServerDef,
        cred: &ResolvedCredential,
        session: Option<&UpstreamRef>,
        ctx: &CallContext,
    ) -> Result<Arc<dyn UpstreamClient>, ConnectError> {
        check_credential_scope(server, cred)?;
        let credential_fp = credential_fingerprint(cred);
        let definition = definition_digest(server);
        if let Some(found) = session
            .filter(|r| r.credential_fp == credential_fp)
            .and_then(|r| {
                let key = pooled_key(server, &r.upstream_session_id, credential_fp);
                self.pool.get(&key)
            })
            .filter(|p| p.definition == definition && !p.service.is_closed())
        {
            return Ok(found);
        }
        let pooled = Arc::new(
            tokio::time::timeout(
                ctx.deadline,
                self.open(server, cred, credential_fp, definition),
            )
            .await
            .map_err(|_| ConnectError::Timeout)??,
        );
        if let Some(id) = pooled.session_id() {
            self.pool
                .insert(pooled_key(server, &id, credential_fp), Arc::clone(&pooled));
        }
        Ok(pooled)
    }

    async fn open(
        &self,
        server: &McpServerDef,
        cred: &ResolvedCredential,
        credential_fp: [u8; 32],
        definition: [u8; 32],
    ) -> Result<Pooled, ConnectError> {
        let url = server
            .url
            .as_ref()
            .ok_or_else(|| ConnectError::Protocol("server has no url".to_owned()))?;
        let policy = match server.owner_org {
            None => self.cfg.global_policy.clone(),
            Some(_) => self.cfg.org_policy.clone(),
        };
        let egress = match server.owner_org {
            None => Egress::Configured,
            Some(_) => self
                .clients
                .org_egress(url)
                .map_err(|_| ConnectError::Blocked)?,
        };
        let pool_key = (!cred.headers.is_empty()).then(|| hex_of(&credential_fp));
        let info = client_info(server.protocol)?;
        let limits = self.cfg.limits;
        match server.transport {
            UpstreamTransport::Http => {
                let backend = GatewayHttpBackend::new(
                    self.clients.clone(),
                    url,
                    policy,
                    egress,
                    BackendCredential {
                        pool_key,
                        headers: &cred.headers,
                        signer: cred.signer.clone(),
                    },
                    limits,
                )
                .map_err(|_| ConnectError::Protocol("unusable credential header".to_owned()))?;
                let failure = backend.failure_slot();
                let mut config = StreamableHttpClientTransportConfig::with_uri(url.as_str());
                config.allow_stateless = true;
                config.reinit_on_expired_session = false;
                config.max_sse_event_size = limits.max_sse_event_bytes;
                let transport = StreamableHttpClientTransport::with_client(backend.clone(), config);
                let service = serve(info, transport, &failure, limits.request_timeout).await?;
                Ok(Pooled {
                    service,
                    backend: Some(backend),
                    failure,
                    definition,
                    request_timeout: limits.request_timeout,
                })
            }
            UpstreamTransport::Sse => {
                let transport = LegacySseTransport::connect(
                    url,
                    SseContext {
                        clients: self.clients.clone(),
                        policy,
                        egress,
                        credential_pool_key: pool_key,
                        headers: cred.headers.clone(),
                        signer: cred.signer.clone(),
                        limits,
                    },
                )
                .await
                .map_err(connect_error_of_sse)?;
                let failure = transport.failure_slot();
                let service = serve(info, transport, &failure, limits.request_timeout).await?;
                Ok(Pooled {
                    service,
                    backend: None,
                    failure,
                    definition,
                    request_timeout: limits.request_timeout,
                })
            }
            UpstreamTransport::Stdio | UpstreamTransport::Openapi => Err(ConnectError::Protocol(
                "transport is served by its own connector".to_owned(),
            )),
        }
    }
}

impl UpstreamConnector for McpUpstreamConnector {
    fn connect<'a>(
        &'a self,
        server: &'a McpServerDef,
        cred: &'a ResolvedCredential,
        session: Option<&'a UpstreamRef>,
        ctx: &'a CallContext,
    ) -> BoxFuture<'a, Result<Arc<dyn UpstreamClient>, ConnectError>> {
        Box::pin(self.connect_inner(server, cred, session, ctx))
    }
}

async fn serve<T, E, A>(
    info: ClientConfig,
    transport: T,
    failure: &FailureSlot,
    timeout: Duration,
) -> Result<RunningService<RoleClient, ClientConfig>, ConnectError>
where
    T: rmcp::transport::IntoTransport<RoleClient, E, A>,
    E: std::error::Error + Send + Sync + 'static,
{
    match tokio::time::timeout(timeout, info.serve(transport)).await {
        Err(_) => Err(ConnectError::Timeout),
        Ok(Ok(service)) => Ok(service),
        Ok(Err(_)) => Err(failure
            .take()
            .map_or(ConnectError::Unavailable, FailureClass::into_connect)),
    }
}

fn connect_error_of_sse(err: SseError) -> ConnectError {
    match err {
        SseError::EndpointOriginMismatch => ConnectError::Blocked,
        SseError::EndpointMissing => ConnectError::Protocol("no endpoint event".to_owned()),
        SseError::Status(401) => ConnectError::AuthRejected,
        SseError::Status(403) => ConnectError::InsufficientScope { scope: None },
        SseError::Status(_) => ConnectError::Unavailable,
        SseError::Backend(_) => ConnectError::Protocol("unusable credential header".to_owned()),
        SseError::Http(err) => FailureClass::of_http(&err).into_connect(),
    }
}

fn client_info(pin: ProtocolPin) -> Result<ClientConfig, ConnectError> {
    let version = match pin {
        ProtocolPin::Auto => serde_json::to_value(rmcp::model::ProtocolVersion::default())
            .map_err(|_| ConnectError::Protocol("protocol version".to_owned()))?,
        ProtocolPin::Fixed(v) => Value::String(v.name().to_owned()),
    };
    serde_json::from_value(json!({
        "protocolVersion": version,
        "capabilities": {},
        "clientInfo": {"name": CLIENT_NAME, "version": env!("CARGO_PKG_VERSION")},
    }))
    .map_err(|_| ConnectError::Protocol("client info".to_owned()))
}

fn pooled_key(server: &McpServerDef, upstream_session: &str, credential_fp: [u8; 32]) -> PooledKey {
    PooledKey {
        owner_org: server.owner_org,
        name: server.name.clone(),
        upstream_session: upstream_session.to_owned(),
        credential_fp,
    }
}

/// Org-private servers never run on platform credentials, and a credential bound to one
/// organization never reaches another organization's server.
pub(crate) fn check_credential_scope(
    server: &McpServerDef,
    cred: &ResolvedCredential,
) -> Result<(), ConnectError> {
    match (server.owner_org, cred.kind) {
        (Some(_), CredentialSource::Platform) => Err(ConnectError::AuthRejected),
        (Some(owner), CredentialSource::Org(org)) if owner != org => {
            Err(ConnectError::AuthRejected)
        }
        _ => Ok(()),
    }
}

pub fn credential_fingerprint(cred: &ResolvedCredential) -> [u8; 32] {
    let mut hasher = Sha256::new();
    hasher.update(FINGERPRINT_DOMAIN);
    let source = match cred.kind {
        CredentialSource::None => "none".to_owned(),
        CredentialSource::Platform => "platform".to_owned(),
        CredentialSource::Org(org) => format!("org:{org}"),
        CredentialSource::User(user) => format!("user:{user}"),
        CredentialSource::Passthrough => "passthrough".to_owned(),
    };
    hasher.update(len_prefixed(source.as_bytes()));
    let signer = cred
        .signer
        .as_ref()
        .map(|s| s.identity())
        .unwrap_or_default();
    hasher.update(len_prefixed(signer.as_bytes()));
    let mut headers: Vec<_> = cred.headers.iter().collect();
    headers.sort_by(|a, b| a.0.cmp(b.0));
    for (name, value) in headers {
        hasher.update(len_prefixed(name.as_bytes()));
        hasher.update(len_prefixed(value.expose().as_bytes()));
    }
    hasher.finalize().into()
}

fn definition_digest(server: &McpServerDef) -> [u8; 32] {
    let text = format!(
        "{:?}",
        (
            &server.url,
            server.transport,
            server.protocol,
            &server.auth,
            &server.static_headers,
            &server.forward_headers,
        )
    );
    Sha256::digest(text.as_bytes()).into()
}

fn len_prefixed(bytes: &[u8]) -> Vec<u8> {
    let mut out = (bytes.len() as u64).to_be_bytes().to_vec();
    out.extend_from_slice(bytes);
    out
}

pub(crate) fn hex_of(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

impl Pooled {
    fn failure_or(&self, fallback: UpstreamError) -> UpstreamError {
        self.failure
            .take()
            .map_or(fallback, FailureClass::into_upstream)
    }

    fn map_service_error(&self, err: ServiceError) -> UpstreamError {
        match err {
            ServiceError::McpError(data) => UpstreamError::Rpc {
                code: i64::from(data.code.0),
                message: data.message.into_owned(),
                data: data.data,
            },
            ServiceError::Timeout { .. } => UpstreamError::Timeout,
            ServiceError::Cancelled { .. } => UpstreamError::Cancelled,
            ServiceError::TransportSend(_) | ServiceError::TransportClosed => {
                self.failure_or(UpstreamError::Unavailable)
            }
            _ => UpstreamError::Protocol("unexpected upstream response".to_owned()),
        }
    }

    async fn run<T>(
        &self,
        cancel: &CancellationToken,
        call: impl Future<Output = Result<T, ServiceError>>,
    ) -> Result<T, UpstreamError> {
        let result = tokio::select! {
            () = cancel.cancelled() => return Err(UpstreamError::Cancelled),
            r = tokio::time::timeout(self.request_timeout, call) => r,
        };
        match result {
            Err(_) => Err(UpstreamError::Timeout),
            Ok(Ok(value)) => Ok(value),
            Ok(Err(err)) => Err(self.map_service_error(err)),
        }
    }
}

fn params<T: DeserializeOwned>(value: Value) -> Result<T, UpstreamError> {
    serde_json::from_value(value)
        .map_err(|_| UpstreamError::Protocol("invalid request parameters".to_owned()))
}

fn json_of<T: serde::Serialize>(value: &T) -> Result<Value, UpstreamError> {
    serde_json::to_value(value)
        .map_err(|_| UpstreamError::Protocol("unserializable upstream result".to_owned()))
}

/// The resume fields of a `tools/call` next to its name and arguments (2026-07-28).
pub(crate) fn with_resume(mut params: Value, resume: Option<&ToolResume>) -> Value {
    if let (Some(resume), Value::Object(map)) = (resume, &mut params) {
        if let Some(state) = &resume.request_state {
            map.insert("requestState".to_owned(), Value::String(state.clone()));
        }
        if let Some(responses) = &resume.input_responses {
            map.insert("inputResponses".to_owned(), responses.clone());
        }
    }
    params
}

fn arguments_object(arguments: Option<Value>) -> Result<Option<Value>, UpstreamError> {
    match arguments {
        None | Some(Value::Object(_)) => Ok(arguments),
        Some(_) => Err(UpstreamError::Protocol(
            "arguments must be an object".to_owned(),
        )),
    }
}

fn next_cursor(value: &Value) -> Option<String> {
    value
        .get("nextCursor")
        .and_then(Value::as_str)
        .map(str::to_owned)
}

fn tool_of(value: &Value) -> Option<ToolDef> {
    Some(ToolDef {
        name: value.get("name")?.as_str()?.to_owned(),
        description: value
            .get("description")
            .and_then(Value::as_str)
            .map(str::to_owned),
        input_schema: value.get("inputSchema").cloned().unwrap_or(Value::Null),
    })
}

fn items_of(value: &Value, key: &str) -> Vec<Value> {
    value
        .get(key)
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default()
}

impl UpstreamClient for Pooled {
    fn session_id(&self) -> Option<String> {
        self.backend
            .as_ref()
            .and_then(GatewayHttpBackend::session_id)
    }

    fn list_tools<'a>(
        &'a self,
        cursor: Option<&'a str>,
        cancel: &'a CancellationToken,
    ) -> BoxFuture<'a, Result<ToolPage, UpstreamError>> {
        Box::pin(async move {
            let request = params(json!({ "cursor": cursor }))?;
            let result = self
                .run(cancel, self.service.peer().list_tools(Some(request)))
                .await?;
            let value = json_of(&result)?;
            Ok(ToolPage {
                tools: items_of(&value, "tools")
                    .iter()
                    .filter_map(tool_of)
                    .collect(),
                next_cursor: next_cursor(&value),
            })
        })
    }

    fn call_tool<'a>(
        &'a self,
        name: &'a str,
        arguments: Option<Value>,
        resume: Option<&'a ToolResume>,
        cancel: &'a CancellationToken,
    ) -> BoxFuture<'a, Result<Value, UpstreamError>> {
        Box::pin(async move {
            let request = params(with_resume(
                json!({ "name": name, "arguments": arguments_object(arguments)? }),
                resume,
            ))?;
            let result = self
                .run(cancel, self.service.peer().call_tool(request))
                .await?;
            json_of(&result)
        })
    }

    fn list_prompts<'a>(
        &'a self,
        cursor: Option<&'a str>,
        cancel: &'a CancellationToken,
    ) -> BoxFuture<'a, Result<ItemPage, UpstreamError>> {
        Box::pin(async move {
            let request = params(json!({ "cursor": cursor }))?;
            let result = self
                .run(cancel, self.service.peer().list_prompts(Some(request)))
                .await?;
            let value = json_of(&result)?;
            Ok(ItemPage {
                items: items_of(&value, "prompts"),
                next_cursor: next_cursor(&value),
            })
        })
    }

    fn get_prompt<'a>(
        &'a self,
        name: &'a str,
        arguments: Option<Value>,
        cancel: &'a CancellationToken,
    ) -> BoxFuture<'a, Result<Value, UpstreamError>> {
        Box::pin(async move {
            let request =
                params(json!({ "name": name, "arguments": arguments_object(arguments)? }))?;
            let result = self
                .run(cancel, self.service.peer().get_prompt(request))
                .await?;
            json_of(&result)
        })
    }

    fn list_resources<'a>(
        &'a self,
        cursor: Option<&'a str>,
        cancel: &'a CancellationToken,
    ) -> BoxFuture<'a, Result<ItemPage, UpstreamError>> {
        Box::pin(async move {
            let request = params(json!({ "cursor": cursor }))?;
            let result = self
                .run(cancel, self.service.peer().list_resources(Some(request)))
                .await?;
            let value = json_of(&result)?;
            Ok(ItemPage {
                items: items_of(&value, "resources"),
                next_cursor: next_cursor(&value),
            })
        })
    }

    fn list_resource_templates<'a>(
        &'a self,
        cursor: Option<&'a str>,
        cancel: &'a CancellationToken,
    ) -> BoxFuture<'a, Result<ItemPage, UpstreamError>> {
        Box::pin(async move {
            let request = params(json!({ "cursor": cursor }))?;
            let result = self
                .run(
                    cancel,
                    self.service.peer().list_resource_templates(Some(request)),
                )
                .await?;
            let value = json_of(&result)?;
            Ok(ItemPage {
                items: items_of(&value, "resourceTemplates"),
                next_cursor: next_cursor(&value),
            })
        })
    }

    fn read_resource<'a>(
        &'a self,
        uri: &'a str,
        cancel: &'a CancellationToken,
    ) -> BoxFuture<'a, Result<Value, UpstreamError>> {
        Box::pin(async move {
            let request = params(json!({ "uri": uri }))?;
            let result = self
                .run(cancel, self.service.peer().read_resource(request))
                .await?;
            json_of(&result)
        })
    }

    #[allow(
        deprecated,
        reason = "legacy protocol versions only; 2026-07-28 listens instead"
    )]
    fn subscribe<'a>(
        &'a self,
        uri: &'a str,
        cancel: &'a CancellationToken,
    ) -> BoxFuture<'a, Result<(), UpstreamError>> {
        Box::pin(async move {
            let request = params(json!({ "uri": uri }))?;
            self.run(cancel, self.service.peer().subscribe(request))
                .await
        })
    }

    fn cancel<'a>(&'a self, request_id: &'a str) -> BoxFuture<'a, Result<(), UpstreamError>> {
        Box::pin(async move {
            let id = request_id
                .parse::<i64>()
                .map_or_else(|_| json!(request_id), |n| json!(n));
            let request = params(json!({ "requestId": id }))?;
            self.run(
                &CancellationToken::new(),
                self.service.peer().notify_cancelled(request),
            )
            .await
        })
    }
}
