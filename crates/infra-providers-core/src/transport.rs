//! Sending a provider request (§7.2, §8.14): the deployment's scope picks the URL policy, the
//! pooled client is bound to the deployment's origin, and failures become `UpstreamError`.

use bytes::Bytes;
use litellm_domain::router::{Timeouts, UpstreamErrorClass};
use litellm_infra_http::{
    ClientTimeouts, Egress, HttpClients, OutboundResponse, PoolKey, TlsProfile, UrlPolicy,
};
use litellm_ports::provider::{DeploymentView, UpstreamError};

use crate::error::transport_error;

const PURPOSE: &str = "provider";

/// The outbound path of one deployment. Redirects are returned to the caller, never followed.
#[derive(Debug, Clone)]
pub struct Transport {
    http: HttpClients,
    key: PoolKey,
    policy: UrlPolicy,
    egress: Egress,
}

impl Transport {
    /// `global_policy` applies to gateway-wide deployments only; an organization's deployment
    /// reaches public addresses only (E-T9-1 ⑦) and connects directly, never through the outbound
    /// proxy, so the one lookup that is checked is the one connected to (E-T5-2). The pool is per
    /// deployment and refuses any origin but the deployment's own.
    pub fn new(
        http: HttpClients,
        global_policy: UrlPolicy,
        d: &DeploymentView<'_>,
    ) -> Result<Transport, UpstreamError> {
        let origin = PoolKey::origin_of(d.base_url).ok_or(UpstreamError {
            class: UpstreamErrorClass::Server,
            status: None,
            provider_code: None,
            retry_after: None,
            sent: false,
        })?;
        let (policy, egress) = match d.row.owner_org {
            None => (global_policy, Egress::Configured),
            Some(_) => {
                let egress = http
                    .org_egress(d.base_url)
                    .map_err(|err| transport_error(&err))?;
                (UrlPolicy::public_only(), egress)
            }
        };
        let key = PoolKey {
            purpose: PURPOSE.to_owned(),
            origin,
            tls: TlsProfile::Default,
            credential: Some(d.row.id.to_string()),
        };
        Ok(Transport {
            http,
            key,
            policy,
            egress,
        })
    }

    /// Sends `req`, connecting within `timeouts.connect` and with no total limit: callers bound
    /// the attempt with `crate::deadline`. A failure to connect is `Connection, sent = false`.
    pub async fn send(
        &self,
        req: http::Request<Bytes>,
        timeouts: &Timeouts,
    ) -> Result<OutboundResponse, UpstreamError> {
        let limits = ClientTimeouts {
            connect: timeouts.connect,
            total: None,
        };
        let client = self
            .http
            .client_with(self.key.clone(), self.policy.clone(), limits, self.egress)
            .map_err(|err| transport_error(&err))?;
        client.send(req).await.map_err(|err| transport_error(&err))
    }
}
