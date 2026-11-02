//! Sending a provider request (§7.2, §8.14): the deployment's scope picks the URL policy, the
//! pooled client is bound to the deployment's origin, and failures become `UpstreamError`.

use bytes::Bytes;
use litellm_domain::router::{Timeouts, UpstreamErrorClass};
use litellm_infra_http::{
    ClientTimeouts, HttpClients, OutboundResponse, PoolKey, TlsProfile, UrlPolicy,
};
use litellm_ports::provider::{DeploymentView, UpstreamError};
use url::Url;

use crate::error::transport_error;

const PURPOSE: &str = "provider";

/// The outbound path of one deployment. Redirects are returned to the caller, never followed.
#[derive(Debug, Clone)]
pub struct Transport {
    http: HttpClients,
    key: PoolKey,
    policy: UrlPolicy,
    /// An organization's deployment: its target is resolved and checked before every send, so
    /// an outbound proxy is never the enforcement point (E-T5-1 ①).
    org: Option<Url>,
}

impl Transport {
    /// `global_policy` applies to gateway-wide deployments only; an organization's deployment
    /// reaches public addresses only, checked on every resolved address (E-T9-1 ⑦). The pool is
    /// per deployment and refuses any origin but the deployment's own.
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
        let (policy, org) = match d.row.owner_org {
            None => (global_policy, None),
            Some(_) => (UrlPolicy::public_only(), Some(d.base_url.clone())),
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
            org,
        })
    }

    /// Sends `req`, connecting within `timeouts.connect` and with no total limit: callers bound
    /// the attempt with `crate::deadline`. A failure to connect is `Connection, sent = false`.
    pub async fn send(
        &self,
        req: http::Request<Bytes>,
        timeouts: &Timeouts,
    ) -> Result<OutboundResponse, UpstreamError> {
        if let Some(target) = &self.org {
            self.http
                .check_target(target, &self.policy)
                .await
                .map_err(|err| transport_error(&err))?;
        }
        let limits = ClientTimeouts {
            connect: timeouts.connect,
            total: None,
        };
        let client = self
            .http
            .client_with_timeouts(self.key.clone(), self.policy.clone(), limits)
            .map_err(|err| transport_error(&err))?;
        client.send(req).await.map_err(|err| transport_error(&err))
    }
}
