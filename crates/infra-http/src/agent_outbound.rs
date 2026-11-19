//! The outbound seam of the agent registry (kill switch, health check, discovery): every URL and
//! every address it resolves to passes `UrlPolicy`, a redirect is an answer and never followed,
//! and only the head of the body is read.

use std::pin::pin;
use std::sync::Arc;

use bytes::BytesMut;
use futures_util::StreamExt;
use futures_util::future::BoxFuture;
use http::header::{HeaderName, HeaderValue};
use ipnet::IpNet;
use litellm_ports::platform::{
    AgentOutbound, NetworkScope, OutboundCall, OutboundFailure, OutboundReply,
};

use crate::client::{ClientTimeouts, Egress, HttpClients, PoolKey, TlsProfile};
use crate::error::HttpError;
use crate::policy::UrlPolicy;

const PURPOSE: &str = "agent_outbound";

pub struct HttpAgentOutbound {
    clients: Arc<HttpClients>,
    private_networks: Vec<IpNet>,
}

impl HttpAgentOutbound {
    /// `private_networks` are the internal networks a `PrivateAllowed` call may reach.
    pub fn new(clients: Arc<HttpClients>, private_networks: Vec<IpNet>) -> HttpAgentOutbound {
        HttpAgentOutbound {
            clients,
            private_networks,
        }
    }

    fn policy(&self, network: NetworkScope) -> UrlPolicy {
        match network {
            NetworkScope::PublicOnly => UrlPolicy::public_only(),
            NetworkScope::PrivateAllowed => UrlPolicy::with_allowed(self.private_networks.clone()),
        }
    }

    async fn run(&self, call: &OutboundCall) -> Result<OutboundReply, OutboundFailure> {
        let policy = self.policy(call.network);
        policy
            .check_url(&call.url)
            .map_err(|_| OutboundFailure::Refused)?;
        let origin = PoolKey::origin_of(&call.url).ok_or(OutboundFailure::Refused)?;
        let timeouts = ClientTimeouts {
            connect: call.timeout,
            total: Some(call.timeout),
        };
        let client = self
            .clients
            .client_with(
                PoolKey {
                    purpose: PURPOSE.to_owned(),
                    origin,
                    tls: TlsProfile::Default,
                    credential: None,
                },
                policy,
                timeouts,
                Egress::Configured,
            )
            .map_err(failure)?;
        let mut builder = http::Request::builder()
            .method(call.method.clone())
            .uri(call.url.as_str());
        for (name, value) in &call.headers {
            let name =
                HeaderName::from_bytes(name.as_bytes()).map_err(|_| OutboundFailure::Refused)?;
            let mut value =
                HeaderValue::from_str(value.expose()).map_err(|_| OutboundFailure::Refused)?;
            value.set_sensitive(true);
            builder = builder.header(name, value);
        }
        let request = builder
            .body(call.body.clone().unwrap_or_default())
            .map_err(|_| OutboundFailure::Refused)?;
        let response = client.send(request).await.map_err(failure)?;
        let status = response.status.as_u16();
        let mut body = BytesMut::new();
        let mut chunks = pin!(response.into_stream());
        while body.len() < call.max_body_bytes {
            match chunks.next().await {
                Some(Ok(chunk)) => body.extend_from_slice(&chunk),
                Some(Err(_)) | None => break,
            }
        }
        body.truncate(call.max_body_bytes);
        Ok(OutboundReply {
            status,
            body: body.freeze(),
        })
    }
}

fn failure(error: HttpError) -> OutboundFailure {
    match error {
        HttpError::Policy(_) | HttpError::OriginMismatch { .. } => OutboundFailure::Refused,
        HttpError::Timeout => OutboundFailure::Timeout,
        _ => OutboundFailure::Unreachable,
    }
}

impl AgentOutbound for HttpAgentOutbound {
    fn send<'a>(
        &'a self,
        call: &'a OutboundCall,
    ) -> BoxFuture<'a, Result<OutboundReply, OutboundFailure>> {
        Box::pin(self.run(call))
    }
}
