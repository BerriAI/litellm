//! The egress of the UI plugin proxy (design §8.23.21) over the pooled clients: the URL policy and
//! the address check of every resolution apply, a redirect is returned and never followed, and a
//! call goes only to the origin it was bound to (the plugin's own). An answer larger than the cap
//! is refused whole.

use http::header::{HeaderName, HeaderValue};
use litellm_ports::ui_plugins::{PluginUpstream, UpstreamCall, UpstreamFault, UpstreamReply};

use crate::client::{ClientTimeouts, Egress, HttpClients, PoolKey, TlsProfile};
use crate::error::HttpError;
use crate::policy::UrlPolicy;

const PURPOSE: &str = "ui_plugin";

pub struct HttpPluginUpstream {
    clients: HttpClients,
    policy: UrlPolicy,
    timeouts: ClientTimeouts,
    max_response_bytes: usize,
}

impl HttpPluginUpstream {
    /// `policy` is the gateway-wide allowed-networks policy: a plugin on an internal network is
    /// reachable only where the platform allowed that network.
    pub fn new(
        clients: HttpClients,
        policy: UrlPolicy,
        timeouts: ClientTimeouts,
        max_response_bytes: usize,
    ) -> HttpPluginUpstream {
        HttpPluginUpstream {
            clients,
            policy,
            timeouts,
            max_response_bytes,
        }
    }
}

fn fault_of(error: &HttpError) -> UpstreamFault {
    match error {
        HttpError::Policy(_) | HttpError::OriginMismatch { .. } => UpstreamFault::Refused,
        HttpError::BodyTooLarge { .. } => UpstreamFault::TooLarge,
        _ => UpstreamFault::Failed,
    }
}

impl HttpPluginUpstream {
    async fn exchange(&self, call: UpstreamCall) -> Result<UpstreamReply, UpstreamFault> {
        let UpstreamCall {
            method,
            url,
            headers,
            bearer,
            body,
        } = call;
        let origin = PoolKey::origin_of(&url).ok_or(UpstreamFault::Refused)?;
        let key = PoolKey {
            purpose: PURPOSE.to_owned(),
            origin: origin.clone(),
            tls: TlsProfile::Default,
            credential: Some(origin),
        };
        let client = self
            .clients
            .client_with(key, self.policy.clone(), self.timeouts, Egress::Configured)
            .map_err(|e| fault_of(&e))?;
        let mut builder = http::Request::builder()
            .method(http::Method::from_bytes(method.as_bytes()).map_err(|_| UpstreamFault::Failed)?)
            .uri(url.as_str());
        for (name, value) in &headers {
            let (Ok(name), Ok(value)) = (
                HeaderName::from_bytes(name.as_bytes()),
                HeaderValue::from_str(value),
            ) else {
                return Err(UpstreamFault::Failed);
            };
            builder = builder.header(name, value);
        }
        if let Some(key) = &bearer {
            let mut value = HeaderValue::from_str(&format!("Bearer {}", key.expose()))
                .map_err(|_| UpstreamFault::Failed)?;
            value.set_sensitive(true);
            builder = builder.header(http::header::AUTHORIZATION, value);
        }
        let request = builder.body(body).map_err(|_| UpstreamFault::Failed)?;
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
            .bytes_limited(self.max_response_bytes)
            .await
            .map_err(|e| fault_of(&e))?;
        Ok(UpstreamReply {
            status,
            headers,
            body,
        })
    }
}

impl PluginUpstream for HttpPluginUpstream {
    fn call(
        &self,
        call: UpstreamCall,
    ) -> impl std::future::Future<Output = Result<UpstreamReply, UpstreamFault>> + Send {
        self.exchange(call)
    }
}
