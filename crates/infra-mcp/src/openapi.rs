//! Spec-backed MCP servers (design §8.10.14): one tool per operation of a stored OpenAPI
//! document, executed as an HTTP call.
//!
//! The document is read from the store (never from its address: the remote fetch belongs to the
//! refresh job), parsed once per cache lifetime by the bounded parse of the domain, and its tools
//! are served from memory. A call goes through the single outbound client, so every address
//! passes the destination policy of the owner's scope.
//!
//! Credentials: the headers and the signer of the resolved credential were built for the origin
//! of the server's own `url`. They are sent only to that origin: a credentialed server without a
//! `url` is refused at connect, a redirect (not followed unless configured) to another origin
//! is made without them, and a header parameter of the document can neither replace a credential
//! header nor a reserved one.

use std::collections::BTreeSet;
use std::sync::Arc;
use std::time::Duration;

use bytes::Bytes;
use futures_util::future::BoxFuture;
use http::header::{ACCEPT, CONTENT_TYPE, LOCATION};
use http::{HeaderName, HeaderValue, Method, StatusCode};
use litellm_domain::ids::McpOpenapiSpecId;
use litellm_domain::mcp::openapi::{HttpMethod, PreparedRequest};
pub use litellm_domain::mcp::openapi::{OpenApiSpec, SpecError, SpecLimits};
use litellm_domain::mcp::server::{McpServerDef, UpstreamTransport};
use litellm_domain::mcp::session::UpstreamRef;
use litellm_infra_http::{
    ClientTimeouts, Egress, HttpClients, HttpError, OutboundResponse, PoolKey, TlsProfile,
    UrlPolicy,
};
use litellm_ports::mcp::{
    CallContext, ConnectError, ItemPage, RequestSigner, ResolvedCredential, ToolPage, ToolResume,
    UpstreamClient, UpstreamConnector, UpstreamError,
};
use litellm_ports::mcp_server_ops::{OpenApiSpecRepo, StoredOpenApiSpec};
use serde_json::{Value, json};
use tokio_util::sync::CancellationToken;
use url::Url;

use crate::connector::{check_credential_scope, credential_fingerprint, hex_of};
use crate::failure::FailureClass;

const PURPOSE: &str = "mcp_openapi";
const METHOD_NOT_FOUND: i64 = -32601;
const INVALID_PARAMS: i64 = -32602;
const TRANSPORT_RESERVED: [&str; 6] = [
    "accept",
    "connection",
    "content-length",
    "content-type",
    "host",
    "transfer-encoding",
];
const RESERVED: [&str; 10] = [
    "accept",
    "authorization",
    "connection",
    "content-length",
    "content-type",
    "cookie",
    "host",
    "proxy-authorization",
    "transfer-encoding",
    "x-litellm-api-key",
];

#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
#[error("the spec store is unavailable")]
pub struct SpecLoadError;

/// Where the stored document of a spec comes from.
pub trait OpenApiSpecSource: Send + Sync {
    fn load(
        &self,
        id: McpOpenapiSpecId,
    ) -> BoxFuture<'_, Result<Option<StoredOpenApiSpec>, SpecLoadError>>;
}

/// [`OpenApiSpecSource`] over the spec repository.
pub struct RepoSpecSource<R>(pub R);

impl<R: OpenApiSpecRepo + 'static> OpenApiSpecSource for RepoSpecSource<R> {
    fn load(
        &self,
        id: McpOpenapiSpecId,
    ) -> BoxFuture<'_, Result<Option<StoredOpenApiSpec>, SpecLoadError>> {
        Box::pin(async move {
            self.0.get(id).await.map_err(|error| {
                tracing::error!(event = "mcp_openapi_spec_load_failed", %error);
                SpecLoadError
            })
        })
    }
}

#[derive(Debug, Clone)]
pub struct OpenApiConfig {
    pub global_policy: UrlPolicy,
    pub org_policy: UrlPolicy,
    pub spec_limits: SpecLimits,
    pub max_response_bytes: usize,
    pub request_timeout: Duration,
    pub connect_timeout: Duration,
    /// Redirects followed per call; 0 (the default) follows none and returns the 3xx as an error.
    pub max_redirects: u8,
    /// How long a parsed document is served before the store is read again.
    pub spec_ttl: Duration,
    pub max_cached_specs: u64,
}

/// Opens spec-backed servers. The client it returns holds the parsed document and the
/// credential it was opened with.
pub struct OpenApiConnector {
    clients: HttpClients,
    source: Arc<dyn OpenApiSpecSource>,
    cfg: OpenApiConfig,
    parsed: moka::future::Cache<McpOpenapiSpecId, Arc<OpenApiSpec>>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LoadFailure {
    Store,
    Missing,
    Invalid,
}

impl OpenApiConnector {
    pub fn new(
        clients: HttpClients,
        source: Arc<dyn OpenApiSpecSource>,
        cfg: OpenApiConfig,
    ) -> OpenApiConnector {
        let parsed = moka::future::Cache::builder()
            .max_capacity(cfg.max_cached_specs)
            .time_to_live(cfg.spec_ttl)
            .build();
        OpenApiConnector {
            clients,
            source,
            cfg,
            parsed,
        }
    }

    async fn spec(&self, id: McpOpenapiSpecId) -> Result<Arc<OpenApiSpec>, ConnectError> {
        let limits = self.cfg.spec_limits;
        let source = Arc::clone(&self.source);
        self.parsed
            .try_get_with(id, async move {
                let stored = source
                    .load(id)
                    .await
                    .map_err(|_| LoadFailure::Store)?
                    .ok_or(LoadFailure::Missing)?;
                OpenApiSpec::parse(stored.content.as_bytes(), limits)
                    .map(Arc::new)
                    .map_err(|error| {
                        tracing::warn!(event = "mcp_openapi_spec_invalid", reason = error.reason());
                        LoadFailure::Invalid
                    })
            })
            .await
            .map_err(|failure| match *failure {
                LoadFailure::Store => ConnectError::Unavailable,
                LoadFailure::Missing => ConnectError::Protocol("the spec was not found".to_owned()),
                LoadFailure::Invalid => ConnectError::Protocol("the spec is invalid".to_owned()),
            })
    }

    async fn connect_inner(
        &self,
        server: &McpServerDef,
        cred: &ResolvedCredential,
    ) -> Result<Arc<dyn UpstreamClient>, ConnectError> {
        let (UpstreamTransport::Openapi, Some(spec_id)) = (server.transport, server.openapi_spec)
        else {
            return Err(ConnectError::Protocol(
                "not a spec-backed server".to_owned(),
            ));
        };
        check_credential_scope(server, cred)?;
        let spec = self.spec(spec_id).await?;
        let base = match &server.url {
            Some(url) => url.clone(),
            None => spec
                .server_url()
                .and_then(|raw| Url::parse(raw).ok())
                .ok_or_else(|| ConnectError::Protocol("the spec names no base url".to_owned()))?,
        };
        let credentialed = !cred.headers.is_empty() || cred.signer.is_some();
        if credentialed && server.url.is_none() {
            return Err(ConnectError::Blocked);
        }
        let (policy, egress) = match server.owner_org {
            None => (self.cfg.global_policy.clone(), Egress::Configured),
            Some(_) => (
                self.cfg.org_policy.clone(),
                self.clients
                    .org_egress(&base)
                    .map_err(|_| ConnectError::Blocked)?,
            ),
        };
        policy.check_url(&base).map_err(|_| ConnectError::Blocked)?;
        let mut credential_names = BTreeSet::new();
        let mut headers = Vec::new();
        for (name, value) in cred.headers.iter() {
            let name =
                HeaderName::from_bytes(name.as_bytes()).map_err(|_| unusable_credential())?;
            if TRANSPORT_RESERVED.contains(&name.as_str()) {
                return Err(unusable_credential());
            }
            let mut value =
                HeaderValue::from_str(value.expose()).map_err(|_| unusable_credential())?;
            value.set_sensitive(true);
            credential_names.insert(name.as_str().to_owned());
            headers.push((name, value));
        }
        Ok(Arc::new(OpenApiClient {
            clients: self.clients.clone(),
            policy,
            egress,
            origin: PoolKey::origin_of(&base).ok_or(ConnectError::Blocked)?,
            base,
            spec,
            headers,
            credential_names,
            credential_key: (!cred.headers.is_empty())
                .then(|| hex_of(&credential_fingerprint(cred))),
            signer: cred.signer.clone(),
            connect_timeout: self.cfg.connect_timeout,
            request_timeout: self.cfg.request_timeout,
            max_response_bytes: self.cfg.max_response_bytes,
            max_redirects: self.cfg.max_redirects,
        }))
    }
}

fn unusable_credential() -> ConnectError {
    ConnectError::Protocol("unusable credential header".to_owned())
}

impl UpstreamConnector for OpenApiConnector {
    fn connect<'a>(
        &'a self,
        server: &'a McpServerDef,
        cred: &'a ResolvedCredential,
        _session: Option<&'a UpstreamRef>,
        ctx: &'a CallContext,
    ) -> BoxFuture<'a, Result<Arc<dyn UpstreamClient>, ConnectError>> {
        Box::pin(async move {
            tokio::time::timeout(ctx.deadline, self.connect_inner(server, cred))
                .await
                .map_err(|_| ConnectError::Timeout)?
        })
    }
}

struct OpenApiClient {
    clients: HttpClients,
    policy: UrlPolicy,
    egress: Egress,
    base: Url,
    origin: String,
    spec: Arc<OpenApiSpec>,
    headers: Vec<(HeaderName, HeaderValue)>,
    credential_names: BTreeSet<String>,
    credential_key: Option<String>,
    signer: Option<Arc<dyn RequestSigner>>,
    connect_timeout: Duration,
    request_timeout: Duration,
    max_response_bytes: usize,
    max_redirects: u8,
}

fn http_method(method: HttpMethod) -> Method {
    match method {
        HttpMethod::Get => Method::GET,
        HttpMethod::Post => Method::POST,
        HttpMethod::Put => Method::PUT,
        HttpMethod::Patch => Method::PATCH,
        HttpMethod::Delete => Method::DELETE,
    }
}

/// A tool result that reports a failure without the upstream's words.
fn error_result(text: &str) -> Value {
    json!({"content": [{"type": "text", "text": text}], "isError": true})
}

fn is_json(content_type: Option<&str>) -> bool {
    content_type.is_some_and(|value| {
        let media = value
            .split(';')
            .next()
            .unwrap_or_default()
            .trim()
            .to_ascii_lowercase();
        media == "application/json" || media.ends_with("+json")
    })
}

fn success_result(content_type: Option<&str>, body: &[u8]) -> Value {
    let Ok(text) = std::str::from_utf8(body) else {
        return error_result("the response is not text");
    };
    if is_json(content_type)
        && let Ok(parsed) = serde_json::from_str::<Value>(text)
    {
        let mut result = json!({
            "content": [{"type": "text", "text": parsed.to_string()}],
            "isError": false,
        });
        if parsed.is_object()
            && let Some(map) = result.as_object_mut()
        {
            map.insert("structuredContent".to_owned(), parsed);
        }
        return result;
    }
    json!({"content": [{"type": "text", "text": text}], "isError": false})
}

impl OpenApiClient {
    fn declared_headers(
        &self,
        prepared: &PreparedRequest,
    ) -> Result<Vec<(HeaderName, HeaderValue)>, String> {
        prepared
            .headers
            .iter()
            .map(|(name, value)| {
                let lower = name.to_ascii_lowercase();
                if RESERVED.contains(&lower.as_str())
                    || lower.starts_with("x-litellm-")
                    || self.credential_names.contains(&lower)
                {
                    return Err(format!("header parameter `{name}` is not allowed"));
                }
                let header = HeaderName::from_bytes(lower.as_bytes())
                    .map_err(|_| format!("header parameter `{name}` is not usable"))?;
                let value = HeaderValue::from_str(value)
                    .map_err(|_| format!("header parameter `{name}` is not usable"))?;
                Ok((header, value))
            })
            .collect()
    }

    /// One request; credentials ride only when `credentialed` and the address is on the origin
    /// they were built for.
    async fn dispatch(
        &self,
        method: Method,
        url: &Url,
        declared: &[(HeaderName, HeaderValue)],
        body: Option<&Value>,
        credentialed: bool,
    ) -> Result<OutboundResponse, HttpError> {
        let origin = PoolKey::origin_of(url)
            .ok_or_else(|| HttpError::Request("upstream url has no origin".to_owned()))?;
        if credentialed && origin != self.origin {
            return Err(HttpError::OriginMismatch {
                expected: self.origin.clone(),
                actual: origin,
            });
        }
        let key = PoolKey {
            purpose: PURPOSE.to_owned(),
            origin,
            tls: TlsProfile::Default,
            credential: credentialed.then(|| self.credential_key.clone()).flatten(),
        };
        let client = self.clients.client_with(
            key,
            self.policy.clone(),
            ClientTimeouts {
                connect: self.connect_timeout,
                total: None,
            },
            self.egress,
        )?;
        let payload = match body {
            Some(value) => Bytes::from(
                serde_json::to_vec(value)
                    .map_err(|_| HttpError::Request("unserializable request body".to_owned()))?,
            ),
            None => Bytes::new(),
        };
        let mut builder = http::Request::builder()
            .method(method)
            .uri(url.as_str())
            .header(ACCEPT, "application/json, text/plain;q=0.9, */*;q=0.5");
        if body.is_some() {
            builder = builder.header(CONTENT_TYPE, "application/json");
        }
        for (name, value) in declared {
            builder = builder.header(name, value);
        }
        if credentialed {
            for (name, value) in &self.headers {
                builder = builder.header(name, value);
            }
        }
        let mut request = builder
            .body(payload)
            .map_err(|_| HttpError::Request("invalid upstream request".to_owned()))?;
        if credentialed && let Some(signer) = &self.signer {
            signer
                .sign(&mut request)
                .await
                .map_err(|_| HttpError::Request("request signing failed".to_owned()))?;
        }
        client.send(request).await
    }

    /// Sends the request and follows at most `max_redirects` redirects. A redirect to another
    /// origin is made without the credential; the declared header parameters stay.
    async fn exchange(
        &self,
        prepared: PreparedRequest,
        declared: Vec<(HeaderName, HeaderValue)>,
    ) -> Result<OutboundResponse, HttpError> {
        let mut method = http_method(prepared.method);
        let mut url = prepared.url;
        let mut body = prepared.body;
        let mut credentialed = true;
        let mut hops = 0_u8;
        loop {
            let response = self
                .dispatch(method.clone(), &url, &declared, body.as_ref(), credentialed)
                .await?;
            let status = response.status;
            let target = redirect_target(status, &response, &url);
            let Some(next) = target.filter(|_| hops < self.max_redirects) else {
                return Ok(response);
            };
            hops += 1;
            if PoolKey::origin_of(&next) != PoolKey::origin_of(&url) {
                credentialed = false;
            }
            if !matches!(
                status,
                StatusCode::TEMPORARY_REDIRECT | StatusCode::PERMANENT_REDIRECT
            ) {
                method = Method::GET;
                body = None;
            }
            url = next;
        }
    }

    async fn call(&self, name: &str, arguments: Option<Value>) -> Result<Value, UpstreamError> {
        let Some(operation) = self.spec.operation(name) else {
            return Err(UpstreamError::Rpc {
                code: INVALID_PARAMS,
                message: "unknown tool".to_owned(),
                data: None,
            });
        };
        let prepared = match self.spec.prepare(operation, &self.base, arguments.as_ref()) {
            Ok(prepared) => prepared,
            Err(error) => return Ok(error_result(&format!("Invalid arguments: {error}"))),
        };
        let declared = match self.declared_headers(&prepared) {
            Ok(declared) => declared,
            Err(message) => return Ok(error_result(&format!("Invalid arguments: {message}"))),
        };
        let response = self
            .exchange(prepared, declared)
            .await
            .map_err(|error| FailureClass::of_http(&error).into_upstream())?;
        if !response.status.is_success() {
            tracing::info!(
                event = "mcp_openapi_upstream_status",
                status = response.status.as_u16()
            );
            return Ok(error_result(&format!(
                "The upstream returned HTTP {}",
                response.status.as_u16()
            )));
        }
        let content_type = response
            .headers
            .get(CONTENT_TYPE)
            .and_then(|value| value.to_str().ok())
            .map(str::to_owned);
        let body = response
            .bytes_limited(self.max_response_bytes)
            .await
            .map_err(|error| FailureClass::of_http(&error).into_upstream())?;
        Ok(success_result(content_type.as_deref(), &body))
    }
}

fn redirect_target(status: StatusCode, response: &OutboundResponse, from: &Url) -> Option<Url> {
    matches!(
        status,
        StatusCode::MOVED_PERMANENTLY
            | StatusCode::FOUND
            | StatusCode::SEE_OTHER
            | StatusCode::TEMPORARY_REDIRECT
            | StatusCode::PERMANENT_REDIRECT
    )
    .then(|| {
        response
            .headers
            .get(LOCATION)
            .and_then(|value| value.to_str().ok())
            .and_then(|location| from.join(location).ok())
    })
    .flatten()
}

fn method_not_found() -> UpstreamError {
    UpstreamError::Rpc {
        code: METHOD_NOT_FOUND,
        message: "method not found".to_owned(),
        data: None,
    }
}

impl UpstreamClient for OpenApiClient {
    fn session_id(&self) -> Option<String> {
        None
    }

    fn list_tools<'a>(
        &'a self,
        _cursor: Option<&'a str>,
        _cancel: &'a CancellationToken,
    ) -> BoxFuture<'a, Result<ToolPage, UpstreamError>> {
        Box::pin(async move {
            Ok(ToolPage {
                tools: self.spec.tools(),
                next_cursor: None,
            })
        })
    }

    fn call_tool<'a>(
        &'a self,
        name: &'a str,
        arguments: Option<Value>,
        _resume: Option<&'a ToolResume>,
        cancel: &'a CancellationToken,
    ) -> BoxFuture<'a, Result<Value, UpstreamError>> {
        Box::pin(async move {
            tokio::select! {
                () = cancel.cancelled() => Err(UpstreamError::Cancelled),
                result = tokio::time::timeout(self.request_timeout, self.call(name, arguments)) => {
                    result.map_err(|_| UpstreamError::Timeout)?
                }
            }
        })
    }

    fn list_prompts<'a>(
        &'a self,
        _cursor: Option<&'a str>,
        _cancel: &'a CancellationToken,
    ) -> BoxFuture<'a, Result<ItemPage, UpstreamError>> {
        Box::pin(async { Ok(empty_page()) })
    }

    fn get_prompt<'a>(
        &'a self,
        _name: &'a str,
        _arguments: Option<Value>,
        _cancel: &'a CancellationToken,
    ) -> BoxFuture<'a, Result<Value, UpstreamError>> {
        Box::pin(async { Err(method_not_found()) })
    }

    fn list_resources<'a>(
        &'a self,
        _cursor: Option<&'a str>,
        _cancel: &'a CancellationToken,
    ) -> BoxFuture<'a, Result<ItemPage, UpstreamError>> {
        Box::pin(async { Ok(empty_page()) })
    }

    fn list_resource_templates<'a>(
        &'a self,
        _cursor: Option<&'a str>,
        _cancel: &'a CancellationToken,
    ) -> BoxFuture<'a, Result<ItemPage, UpstreamError>> {
        Box::pin(async { Ok(empty_page()) })
    }

    fn read_resource<'a>(
        &'a self,
        _uri: &'a str,
        _cancel: &'a CancellationToken,
    ) -> BoxFuture<'a, Result<Value, UpstreamError>> {
        Box::pin(async { Err(method_not_found()) })
    }

    fn subscribe<'a>(
        &'a self,
        _uri: &'a str,
        _cancel: &'a CancellationToken,
    ) -> BoxFuture<'a, Result<(), UpstreamError>> {
        Box::pin(async { Err(method_not_found()) })
    }

    fn cancel<'a>(&'a self, _request_id: &'a str) -> BoxFuture<'a, Result<(), UpstreamError>> {
        Box::pin(async { Ok(()) })
    }
}

fn empty_page() -> ItemPage {
    ItemPage {
        items: Vec::new(),
        next_cursor: None,
    }
}
