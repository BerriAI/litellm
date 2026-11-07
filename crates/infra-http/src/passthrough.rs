//! The egress of the HTTP passthrough (design §8.18.9) over the pooled clients: the URL policy
//! and the address check of every resolution apply, a redirect is returned to the caller and
//! never followed, and a request that carries an injected credential may reach only its own
//! origin.

use futures_util::StreamExt;
use futures_util::future::BoxFuture;
use http::header::{HeaderName, HeaderValue};
use litellm_ports::passthrough::{
    FaultKind, PassthroughUpstream, UpstreamFault, UpstreamRequest, UpstreamResponse,
    UpstreamScope,
};

use crate::client::{ClientTimeouts, Egress, HttpClients, PoolKey, TlsProfile};
use crate::error::HttpError;
use crate::policy::UrlPolicy;

const PURPOSE: &str = "passthrough";

pub struct HttpPassthroughUpstream {
    clients: HttpClients,
    global_policy: UrlPolicy,
    timeouts: ClientTimeouts,
}

impl HttpPassthroughUpstream {
    /// `global_policy` is the allowed-networks policy of the gateway-wide endpoints; an
    /// organization's endpoint always follows the public-only policy.
    pub fn new(
        clients: HttpClients,
        global_policy: UrlPolicy,
        timeouts: ClientTimeouts,
    ) -> HttpPassthroughUpstream {
        HttpPassthroughUpstream {
            clients,
            global_policy,
            timeouts,
        }
    }
}

fn before_send(kind: FaultKind) -> UpstreamFault {
    UpstreamFault { kind, sent: false }
}

fn after_send(kind: FaultKind) -> UpstreamFault {
    UpstreamFault { kind, sent: true }
}

fn fault_of(error: &HttpError) -> UpstreamFault {
    match error {
        HttpError::Policy(_) | HttpError::OriginMismatch { .. } => before_send(FaultKind::Policy),
        HttpError::Connect(_) => before_send(FaultKind::Connect),
        HttpError::Tls(_) | HttpError::Build(_) | HttpError::Request(_) => {
            before_send(FaultKind::Request)
        }
        HttpError::Timeout => after_send(FaultKind::Timeout),
        HttpError::Transport(_) | HttpError::BodyTooLarge { .. } => {
            after_send(FaultKind::Transport)
        }
    }
}

impl HttpPassthroughUpstream {
    async fn exchange(
        &self,
        request: UpstreamRequest,
    ) -> Result<UpstreamResponse, UpstreamFault> {
        let UpstreamRequest {
            method,
            mut url,
            headers,
            credential_query,
            body,
            scope,
            bind_origin,
            endpoint,
        } = request;
        if let Some((name, value)) = &credential_query {
            url.query_pairs_mut().append_pair(name, value.expose());
        }
        let origin =
            PoolKey::origin_of(&url).ok_or_else(|| before_send(FaultKind::Request))?;
        let (policy, egress) = match scope {
            UpstreamScope::Org => (
                UrlPolicy::public_only(),
                self.clients
                    .org_egress(&url)
                    .map_err(|e| fault_of(&e))?,
            ),
            UpstreamScope::Global => (self.global_policy.clone(), Egress::Configured),
        };
        let key = PoolKey {
            purpose: PURPOSE.to_owned(),
            origin,
            tls: TlsProfile::Default,
            credential: bind_origin.then(|| endpoint.to_string()),
        };
        let client = self
            .clients
            .client_with(key, policy, self.timeouts, egress)
            .map_err(|e| fault_of(&e))?;
        let mut builder = http::Request::builder()
            .method(http::Method::from_bytes(method.name().as_bytes()).map_err(|_| {
                before_send(FaultKind::Request)
            })?)
            .uri(url.as_str());
        for (name, value) in &headers.forwarded {
            let (Ok(name), Ok(value)) = (
                HeaderName::from_bytes(name.as_bytes()),
                HeaderValue::from_str(value),
            ) else {
                return Err(before_send(FaultKind::Request));
            };
            builder = builder.header(name, value);
        }
        for (name, value) in &headers.injected {
            let (Ok(name), Ok(mut value)) = (
                HeaderName::from_bytes(name.as_bytes()),
                HeaderValue::from_str(value.expose()),
            ) else {
                return Err(before_send(FaultKind::Request));
            };
            value.set_sensitive(true);
            builder = builder.header(name, value);
        }
        let request = builder
            .body(body)
            .map_err(|_| before_send(FaultKind::Request))?;
        let response = client.send(request).await.map_err(|e| fault_of(&e))?;
        let status = response.status.as_u16();
        let headers = response
            .headers
            .iter()
            .filter_map(|(name, value)| {
                Some((name.as_str().to_owned(), value.to_str().ok()?.to_owned()))
            })
            .collect();
        let body = response
            .into_stream()
            .map(|chunk| chunk.map_err(|e| after_send(fault_of(&e).kind)))
            .boxed();
        Ok(UpstreamResponse {
            status,
            headers,
            body,
        })
    }
}

impl PassthroughUpstream for HttpPassthroughUpstream {
    fn send(
        &self,
        request: UpstreamRequest,
    ) -> BoxFuture<'_, Result<UpstreamResponse, UpstreamFault>> {
        Box::pin(self.exchange(request))
    }
}
