use bytes::Bytes;
use futures_util::StreamExt;
use http::{Method, StatusCode, header};
use litellm_infra_http::{Egress, HttpClients, HttpError, UrlPolicy};
use std::sync::Arc;

use litellm_ports::mcp::{OutboundHeaders, RequestSigner};
use rmcp::RoleClient;
use rmcp::model::{ClientJsonRpcMessage, ServerJsonRpcMessage};
use rmcp::transport::Transport;
use tokio::sync::mpsc;
use tokio::task::JoinHandle;
use url::Url;

use crate::failure::{FailureClass, FailureSlot};
use crate::http::{BackendCredential, BackendError, BackendLimits, GatewayHttpBackend};

const EVENT_STREAM: &str = "text/event-stream";
const INBOUND_BUFFER: usize = 64;

#[derive(Debug, Clone)]
pub struct SseContext {
    pub clients: HttpClients,
    pub policy: UrlPolicy,
    pub egress: Egress,
    pub credential_pool_key: Option<String>,
    pub headers: OutboundHeaders,
    pub signer: Option<Arc<dyn RequestSigner>>,
    pub limits: BackendLimits,
}

#[derive(Debug, Clone, thiserror::Error)]
pub enum SseError {
    #[error("the endpoint event points to another origin")]
    EndpointOriginMismatch,
    #[error("the stream ended before an endpoint event")]
    EndpointMissing,
    #[error("upstream answered with status {0}")]
    Status(u16),
    #[error("{0}")]
    Backend(#[from] BackendError),
    #[error("{0}")]
    Http(#[from] HttpError),
}

/// The 2024-11-05 HTTP+SSE transport: a GET stream announces an `endpoint` event, requests are
/// POSTed there and answers arrive on the stream.
pub struct LegacySseTransport {
    backend: GatewayHttpBackend,
    endpoint: Url,
    inbound: mpsc::Receiver<ServerJsonRpcMessage>,
    reader: JoinHandle<()>,
    failure: FailureSlot,
}

impl LegacySseTransport {
    pub async fn connect(url: &Url, ctx: SseContext) -> Result<LegacySseTransport, SseError> {
        let backend = GatewayHttpBackend::new(
            ctx.clients,
            url,
            ctx.policy,
            ctx.egress,
            BackendCredential {
                pool_key: ctx.credential_pool_key,
                headers: &ctx.headers,
                signer: ctx.signer,
            },
            ctx.limits,
        )?;
        let failure = backend.failure_slot();
        let req = backend.request(
            Method::GET,
            url.as_str(),
            None,
            &Default::default(),
            EVENT_STREAM,
            Bytes::new(),
        )?;
        let response = backend.send(req).await.inspect_err(|err| {
            failure.record(FailureClass::of_http(err));
        })?;
        if let Some(err) = backend.challenge(response.status, &response.headers) {
            drop(err);
            return Err(SseError::Status(response.status.as_u16()));
        }
        let is_stream = response
            .headers
            .get(header::CONTENT_TYPE)
            .and_then(|v| v.to_str().ok())
            .is_some_and(|ct| ct.starts_with(EVENT_STREAM));
        if !response.status.is_success() || !is_stream {
            failure.record(FailureClass::Protocol);
            return Err(SseError::Status(response.status.as_u16()));
        }
        let mut events = backend.event_stream(response, ctx.limits.max_sse_event_bytes);
        let endpoint = tokio::time::timeout(ctx.limits.request_timeout, async {
            while let Some(event) = events.next().await {
                let Ok(event) = event else {
                    return None;
                };
                if event.event.as_deref() == Some("endpoint") {
                    return event.data;
                }
            }
            None
        })
        .await
        .map_err(|_| {
            failure.record(FailureClass::Timeout);
            SseError::Http(HttpError::Timeout)
        })?
        .ok_or(SseError::EndpointMissing)?;
        let endpoint = url
            .join(endpoint.trim())
            .map_err(|_| SseError::EndpointMissing)?;
        if endpoint.origin() != url.origin() {
            failure.record(FailureClass::Blocked);
            return Err(SseError::EndpointOriginMismatch);
        }
        let (tx, inbound) = mpsc::channel(INBOUND_BUFFER);
        let reader = tokio::spawn(async move {
            while let Some(Ok(event)) = events.next().await {
                if event.event.as_deref().is_some_and(|name| name != "message") {
                    continue;
                }
                let Some(data) = event.data else { continue };
                let Ok(message) = serde_json::from_str::<ServerJsonRpcMessage>(&data) else {
                    continue;
                };
                if tx.send(message).await.is_err() {
                    return;
                }
            }
        });
        Ok(LegacySseTransport {
            backend,
            endpoint,
            inbound,
            reader,
            failure,
        })
    }

    pub(crate) fn failure_slot(&self) -> FailureSlot {
        self.failure.clone()
    }
}

impl Drop for LegacySseTransport {
    fn drop(&mut self) {
        self.reader.abort();
    }
}

impl Transport<RoleClient> for LegacySseTransport {
    type Error = SseError;

    fn send(
        &mut self,
        item: ClientJsonRpcMessage,
    ) -> impl Future<Output = Result<(), SseError>> + Send + 'static {
        let backend = self.backend.clone();
        let endpoint = self.endpoint.clone();
        let failure = self.failure.clone();
        async move {
            let body = Bytes::from(serde_json::to_vec(&item).map_err(|_| {
                SseError::Http(HttpError::Request("message is not serializable".to_owned()))
            })?);
            let req = backend.request(
                Method::POST,
                endpoint.as_str(),
                None,
                &Default::default(),
                "application/json",
                body,
            )?;
            let response = backend.send(req).await.inspect_err(|err| {
                failure.record(FailureClass::of_http(err));
            })?;
            if let Some(err) = backend.challenge(response.status, &response.headers) {
                drop(err);
                return Err(SseError::Status(response.status.as_u16()));
            }
            if response.status.is_success() || response.status == StatusCode::ACCEPTED {
                return Ok(());
            }
            failure.record(FailureClass::Protocol);
            Err(SseError::Status(response.status.as_u16()))
        }
    }

    fn receive(&mut self) -> impl Future<Output = Option<ServerJsonRpcMessage>> + Send {
        self.inbound.recv()
    }

    async fn close(&mut self) -> Result<(), SseError> {
        self.reader.abort();
        Ok(())
    }
}
