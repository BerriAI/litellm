use std::collections::VecDeque;
use std::pin::Pin;
use std::sync::Arc;
use std::time::Duration;

use bytes::Bytes;
use futures_util::future::BoxFuture;
use futures_util::stream::{self, BoxStream};
use futures_util::{Stream, StreamExt};
use http::header::{ACCEPT, CONTENT_TYPE, HeaderName, HeaderValue};
use ipnet::IpNet;
use litellm_domain::platform::agent::record::CARD_MAX_BYTES;
use litellm_infra_http::{
    ClientTimeouts, ConnectionReuse, Egress, HttpClients, HttpError, OutboundClient,
    OutboundResponse, PoolKey, TlsProfile, UrlPolicy,
};
use litellm_ports::a2a::{A2aClient, A2aError, AgentBackend, BridgeBackend, RpcCall, SseEvent};
use litellm_ports::platform::NetworkScope;
use litellm_ports::provider::AwsCredentials;
use litellm_util::secret::SecretValue;
use serde_json::{Value, json};
use url::Url;

use crate::sse::SseParser;

const PURPOSE: &str = "a2a";
const CARD_PATHS: [&str; 3] = [
    "/.well-known/agent-card.json",
    "/.well-known/agent.json",
    "/agentCard/v1.0",
];
const CONNECT_TIMEOUT: Duration = Duration::from_secs(10);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct A2aLimits {
    pub card_bytes: usize,
    pub response_bytes: usize,
    pub sse_event_bytes: usize,
}

impl Default for A2aLimits {
    fn default() -> Self {
        A2aLimits {
            card_bytes: CARD_MAX_BYTES,
            response_bytes: 32 * 1024 * 1024,
            sse_event_bytes: 1024 * 1024,
        }
    }
}

pub struct HttpA2aClient {
    clients: Arc<HttpClients>,
    private_networks: Vec<IpNet>,
    limits: A2aLimits,
}

impl HttpA2aClient {
    /// `private_networks` are the internal networks a `PrivateAllowed` backend may reach.
    pub fn new(
        clients: Arc<HttpClients>,
        private_networks: Vec<IpNet>,
        limits: A2aLimits,
    ) -> HttpA2aClient {
        HttpA2aClient {
            clients,
            private_networks,
            limits,
        }
    }

    fn client(
        &self,
        backend: &AgentBackend,
        timeouts: ClientTimeouts,
    ) -> Result<OutboundClient, A2aError> {
        self.client_at(&backend.url, backend.network, &backend.binding, timeouts)
    }

    /// The client for `url` under the outbound policy of `network`, pooled per origin and per
    /// agent so that no connection is shared between two agents' credentials.
    fn client_at(
        &self,
        url: &Url,
        network: NetworkScope,
        binding: &str,
        timeouts: ClientTimeouts,
    ) -> Result<OutboundClient, A2aError> {
        let origin = PoolKey::origin_of(url).ok_or(A2aError::Refused)?;
        let (policy, egress) = match network {
            NetworkScope::PublicOnly => (
                UrlPolicy::public_only(),
                self.clients
                    .org_egress(url)
                    .map_err(|_| A2aError::Refused)?,
            ),
            NetworkScope::PrivateAllowed => (
                UrlPolicy::with_allowed(self.private_networks.clone()),
                Egress::Configured,
            ),
        };
        let key = PoolKey {
            purpose: PURPOSE.to_owned(),
            origin,
            tls: TlsProfile::Default,
            credential: Some(binding.to_owned()),
        };
        self.clients
            .client_with_reuse(key, policy, timeouts, egress, ConnectionReuse::OneShot)
            .map_err(failure)
    }

    fn request(
        backend: &AgentBackend,
        method: http::Method,
        url: &Url,
        accept: &'static str,
        body: Option<Bytes>,
    ) -> Result<http::Request<Bytes>, A2aError> {
        let mut request = http::Request::builder()
            .method(method)
            .uri(url.as_str())
            .body(body.unwrap_or_default())
            .map_err(|_| A2aError::Refused)?;
        let headers = request.headers_mut();
        for (name, value) in &backend.headers {
            let name = HeaderName::from_bytes(name.as_bytes()).map_err(|_| A2aError::Refused)?;
            let mut value = HeaderValue::from_str(value.expose()).map_err(|_| A2aError::Refused)?;
            value.set_sensitive(true);
            headers.append(name, value);
        }
        headers
            .entry(ACCEPT)
            .or_insert(HeaderValue::from_static(accept));
        Ok(request)
    }

    async fn get_card(&self, backend: &AgentBackend, url: &Url) -> Result<Value, A2aError> {
        let client = self.client(backend, timeouts(backend.timeout))?;
        let request = Self::request(backend, http::Method::GET, url, "application/json", None)?;
        let response = client.send(request).await.map_err(failure)?;
        ensure_success(&response)?;
        let body = response
            .bytes_limited(self.limits.card_bytes)
            .await
            .map_err(failure)?;
        json_object(&body)
    }

    async fn post(
        &self,
        backend: &AgentBackend,
        endpoint: &Url,
        call: &RpcCall,
        accept: &'static str,
        timeouts: ClientTimeouts,
    ) -> Result<OutboundResponse, A2aError> {
        let client = self.client(backend, timeouts)?;
        let body = serde_json::to_vec(&json!({
            "jsonrpc": "2.0",
            "id": call.id,
            "method": call.method,
            "params": call.params,
        }))
        .map_err(|_| A2aError::Malformed)?;
        let mut request = Self::request(
            backend,
            http::Method::POST,
            endpoint,
            accept,
            Some(Bytes::from(body)),
        )?;
        request
            .headers_mut()
            .entry(CONTENT_TYPE)
            .or_insert(HeaderValue::from_static("application/json"));
        let response = client.send(request).await.map_err(failure)?;
        ensure_success(&response)?;
        Ok(response)
    }

    async fn rpc(
        &self,
        backend: &AgentBackend,
        endpoint: &Url,
        call: &RpcCall,
        timeout: Duration,
    ) -> Result<Value, A2aError> {
        let response = self
            .post(
                backend,
                endpoint,
                call,
                "application/json",
                timeouts(timeout),
            )
            .await?;
        let body = response
            .bytes_limited(self.limits.response_bytes)
            .await
            .map_err(failure)?;
        let answer = json_object(&body)?;
        if answer.get("jsonrpc").is_none() {
            return Err(A2aError::Malformed);
        }
        Ok(answer)
    }

    async fn fetch(&self, backend: &AgentBackend) -> Result<Value, A2aError> {
        let mut failures = Vec::new();
        for url in card_urls(&backend.url) {
            match self.get_card(backend, &url).await {
                Ok(card) => return Ok(card),
                Err(error @ (A2aError::Refused | A2aError::TooLarge)) => return Err(error),
                Err(error) => failures.push(error),
            }
        }
        let first_real = failures
            .iter()
            .find(|error| !matches!(error, A2aError::Status { status: 404 }))
            .cloned();
        Err(first_real.unwrap_or(A2aError::Status { status: 404 }))
    }

    async fn open_stream(
        &self,
        backend: &AgentBackend,
        endpoint: &Url,
        call: &RpcCall,
    ) -> Result<BoxStream<'static, Result<SseEvent, A2aError>>, A2aError> {
        let timeouts = ClientTimeouts {
            connect: CONNECT_TIMEOUT.min(backend.timeout),
            total: None,
        };
        let response = self
            .post(backend, endpoint, call, "text/event-stream", timeouts)
            .await?;
        Ok(events(
            response.into_stream(),
            self.limits.sse_event_bytes,
            backend.timeout,
        ))
    }
}

fn timeouts(total: Duration) -> ClientTimeouts {
    ClientTimeouts {
        connect: CONNECT_TIMEOUT.min(total),
        total: Some(total),
    }
}

fn failure(error: HttpError) -> A2aError {
    match error {
        HttpError::Policy(_) | HttpError::OriginMismatch { .. } => A2aError::Refused,
        HttpError::Timeout => A2aError::Timeout,
        HttpError::BodyTooLarge { .. } => A2aError::TooLarge,
        _ => A2aError::Unreachable,
    }
}

fn ensure_success(response: &OutboundResponse) -> Result<(), A2aError> {
    if response.status.is_success() {
        Ok(())
    } else {
        Err(A2aError::Status {
            status: response.status.as_u16(),
        })
    }
}

fn json_object(body: &[u8]) -> Result<Value, A2aError> {
    match serde_json::from_slice::<Value>(body) {
        Ok(value @ Value::Object(_)) => Ok(value),
        _ => Err(A2aError::Malformed),
    }
}

fn card_urls(base: &Url) -> Vec<Url> {
    let prefix = base.path().trim_end_matches('/');
    CARD_PATHS
        .iter()
        .map(|suffix| {
            let mut url = base.clone();
            url.set_query(None);
            url.set_fragment(None);
            url.set_path(&format!("{prefix}{suffix}"));
            url
        })
        .collect()
}

type Chunks = Pin<Box<dyn Stream<Item = Result<Bytes, HttpError>> + Send>>;

struct EventState {
    chunks: Chunks,
    parser: SseParser,
    queue: VecDeque<SseEvent>,
    failure: Option<A2aError>,
    finished: bool,
    idle: Duration,
}

fn events(
    chunks: impl Stream<Item = Result<Bytes, HttpError>> + Send + 'static,
    max_event: usize,
    idle: Duration,
) -> BoxStream<'static, Result<SseEvent, A2aError>> {
    let state = EventState {
        chunks: Box::pin(chunks),
        parser: SseParser::new(max_event),
        queue: VecDeque::new(),
        failure: None,
        finished: false,
        idle,
    };
    stream::unfold(state, next_event).boxed()
}

async fn next_event(mut state: EventState) -> Option<(Result<SseEvent, A2aError>, EventState)> {
    loop {
        if let Some(event) = state.queue.pop_front() {
            return Some((Ok(event), state));
        }
        if let Some(error) = state.failure.take() {
            state.finished = true;
            return Some((Err(error), state));
        }
        if state.finished {
            return None;
        }
        match tokio::time::timeout(state.idle, state.chunks.next()).await {
            Err(_) => state.failure = Some(A2aError::Timeout),
            Ok(None) => state.finished = true,
            Ok(Some(Err(error))) => state.failure = Some(failure(error)),
            Ok(Some(Ok(chunk))) => {
                let parsed = state.parser.push(&chunk);
                state.queue.extend(parsed.events);
                state.failure = parsed.error;
            }
        }
    }
}

impl A2aClient for HttpA2aClient {
    fn fetch_card<'a>(
        &'a self,
        backend: &'a AgentBackend,
    ) -> BoxFuture<'a, Result<Value, A2aError>> {
        Box::pin(self.fetch(backend))
    }

    fn send<'a>(
        &'a self,
        backend: &'a AgentBackend,
        endpoint: &'a Url,
        call: &'a RpcCall,
    ) -> BoxFuture<'a, Result<Value, A2aError>> {
        Box::pin(self.rpc(backend, endpoint, call, backend.timeout))
    }

    fn stream<'a>(
        &'a self,
        backend: &'a AgentBackend,
        endpoint: &'a Url,
        call: &'a RpcCall,
    ) -> BoxFuture<'a, Result<BoxStream<'static, Result<SseEvent, A2aError>>, A2aError>> {
        Box::pin(self.open_stream(backend, endpoint, call))
    }

    fn forward<'a>(
        &'a self,
        backend: &'a AgentBackend,
        endpoint: &'a Url,
        call: &'a RpcCall,
        timeout: Duration,
    ) -> BoxFuture<'a, Result<Value, A2aError>> {
        Box::pin(self.rpc(backend, endpoint, call, timeout))
    }
}

/// One HTTP request of a bridge to its backend. Every request of a bridge passes the same
/// outbound policy as an agent call and is pooled per agent.
pub struct BridgeHttp<'a> {
    pub method: http::Method,
    pub url: &'a Url,
    /// The headers of the request, in addition to the ones the gateway composed for the agent.
    pub headers: &'a [(String, SecretValue)],
    pub content_type: Option<&'static str>,
    pub accept: &'static str,
    pub body: Option<Bytes>,
    pub sign: Option<AwsSigning<'a>>,
    /// Whether the headers the gateway composed for the agent go with this request. A request to a
    /// host other than the agent's (a token exchange) carries only what the bridge names.
    pub agent_headers: bool,
}

/// SigV4 signing of a bridge request.
pub struct AwsSigning<'a> {
    pub signer: &'a dyn AwsCredentials,
    pub service: &'a str,
    pub region: &'a str,
}

impl HttpA2aClient {
    /// One exchange of a bridge: the body of a 2xx answer. Any other status is an
    /// [`A2aError::Status`]; a body above the limit is [`A2aError::TooLarge`].
    pub async fn exchange(
        &self,
        backend: &BridgeBackend,
        request: BridgeHttp<'_>,
    ) -> Result<Bytes, A2aError> {
        let client = self.client_at(
            request.url,
            backend.network,
            &backend.binding,
            timeouts(backend.timeout),
        )?;
        let mut built = http::Request::builder()
            .method(request.method)
            .uri(request.url.as_str())
            .body(request.body.unwrap_or_default())
            .map_err(|_| A2aError::Refused)?;
        let headers = built.headers_mut();
        let composed: &[(String, SecretValue)] = if request.agent_headers {
            &backend.headers
        } else {
            &[]
        };
        for (name, value) in composed.iter().chain(request.headers) {
            let name = HeaderName::from_bytes(name.as_bytes()).map_err(|_| A2aError::Refused)?;
            let mut value = HeaderValue::from_str(value.expose()).map_err(|_| A2aError::Refused)?;
            value.set_sensitive(true);
            headers.append(name, value);
        }
        headers.insert(ACCEPT, HeaderValue::from_static(request.accept));
        if let Some(content_type) = request.content_type {
            headers.insert(CONTENT_TYPE, HeaderValue::from_static(content_type));
        }
        if let Some(signing) = request.sign {
            signing
                .signer
                .sign(
                    &mut built,
                    signing.service,
                    signing.region,
                    std::time::SystemTime::now(),
                )
                .await
                .map_err(|error| {
                    tracing::error!(event = "bridge_signing_failed", %error);
                    A2aError::Refused
                })?;
        }
        let response = client.send(built).await.map_err(failure)?;
        ensure_success(&response)?;
        response
            .bytes_limited(self.limits.response_bytes)
            .await
            .map_err(failure)
    }
}
