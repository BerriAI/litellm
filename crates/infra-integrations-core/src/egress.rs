//! The egress handed to integration drivers (§8.19.5, plan D4, D20). The framework picks the
//! URL policy from the destination's scope and binds the pooled client to the destination's
//! origin and credential, so a driver can neither widen the policy nor reach another origin.

use std::sync::Arc;
use std::time::Duration;

use bytes::Bytes;
use futures_util::future::BoxFuture;
use ipnet::IpNet;
use litellm_domain::ids::CredentialId;
use litellm_domain::integrations::IntegrationScope;
use litellm_infra_http::{
    ClientTimeouts, ConnectionReuse, Egress as Route, HttpClients, HttpError, OutboundClient,
    PoolKey, TlsProfile, UrlPolicy,
};
use litellm_ports::egress::{Egress, EgressError, EgressProvider, EgressResponse, EndpointPolicy};
use url::Url;

/// The largest response body read from a destination.
pub const RESPONSE_LIMIT: usize = 1024 * 1024;

const POOL_PURPOSE: &str = "integration";
const CONNECT_TIMEOUT: Duration = Duration::from_secs(10);

#[derive(Debug, Clone)]
pub struct EgressConfig {
    /// `http.egress.allow_private_cidrs`: internal networks global destinations may reach.
    pub allow_private: Vec<IpNet>,
    /// The whole-request timeout of one send.
    pub request_timeout: Duration,
}

/// Builds the egress of a destination. Global destinations may reach the platform's allowed
/// internal networks; org, team and key destinations are always limited to public addresses. Every
/// handle connects afresh (no idle connection survives a response), so a retry or another tenant
/// never rides a connection whose address was checked for an earlier request, and a credential
/// only travels over https on the default port.
pub struct EgressFactory {
    clients: Arc<HttpClients>,
    cfg: EgressConfig,
}

impl EgressFactory {
    pub fn new(clients: Arc<HttpClients>, cfg: EgressConfig) -> Self {
        Self { clients, cfg }
    }

    fn policy_and_route(
        &self,
        scope: &IntegrationScope,
        endpoint: &Url,
    ) -> Result<(UrlPolicy, Route), EgressError> {
        match scope {
            IntegrationScope::Global => Ok((
                UrlPolicy::with_allowed(self.cfg.allow_private.clone()),
                Route::Configured,
            )),
            IntegrationScope::Org(_)
            | IntegrationScope::Team { .. }
            | IntegrationScope::Key { .. } => Ok((
                UrlPolicy::public_only(),
                self.clients.org_egress(endpoint).map_err(egress_error)?,
            )),
        }
    }

    fn checked(
        &self,
        scope: &IntegrationScope,
        endpoint: &Url,
        credential: Option<CredentialId>,
    ) -> Result<(UrlPolicy, Route), EgressError> {
        if credential.is_some() && !(endpoint.scheme() == "https" && endpoint.port().is_none()) {
            return Err(EgressError::Policy);
        }
        let (policy, route) = self.policy_and_route(scope, endpoint)?;
        policy
            .check_url(endpoint)
            .map_err(|_| EgressError::Policy)?;
        Ok((policy, route))
    }
}

impl EndpointPolicy for EgressFactory {
    fn check_endpoint(
        &self,
        scope: &IntegrationScope,
        endpoint: &Url,
        credential: Option<CredentialId>,
    ) -> Result<(), EgressError> {
        self.checked(scope, endpoint, credential).map(|_| ())
    }
}

impl EgressProvider for EgressFactory {
    fn egress_for(
        &self,
        scope: &IntegrationScope,
        endpoint: &Url,
        credential: Option<CredentialId>,
    ) -> Result<Arc<dyn Egress>, EgressError> {
        let (policy, route) = self.checked(scope, endpoint, credential)?;
        let key = PoolKey {
            purpose: POOL_PURPOSE.to_owned(),
            origin: PoolKey::origin_of(endpoint).ok_or(EgressError::Policy)?,
            tls: TlsProfile::Default,
            credential: credential.map(|id| id.to_string()),
        };
        let timeouts = ClientTimeouts {
            connect: CONNECT_TIMEOUT,
            total: Some(self.cfg.request_timeout),
        };
        let client = self
            .clients
            .client_with_reuse(key, policy, timeouts, route, ConnectionReuse::OneShot)
            .map_err(egress_error)?;
        Ok(Arc::new(HttpEgress { client }))
    }
}

struct HttpEgress {
    client: OutboundClient,
}

impl Egress for HttpEgress {
    fn send<'a>(
        &'a self,
        req: http::Request<Bytes>,
    ) -> BoxFuture<'a, Result<EgressResponse, EgressError>> {
        Box::pin(async move {
            let response = self.client.send(req).await.map_err(egress_error)?;
            let status = response.status.as_u16();
            let headers = response.headers.clone();
            let body = response
                .bytes_limited(RESPONSE_LIMIT)
                .await
                .map_err(egress_error)?;
            Ok(EgressResponse {
                status,
                headers,
                body,
            })
        })
    }
}

fn egress_error(error: HttpError) -> EgressError {
    match error {
        HttpError::Policy(_) | HttpError::OriginMismatch { .. } | HttpError::Request(_) => {
            EgressError::Policy
        }
        HttpError::Timeout => EgressError::Timeout,
        HttpError::Connect(_) | HttpError::Transport(_) | HttpError::Build(_) => {
            EgressError::Connect
        }
        HttpError::BodyTooLarge { .. } => EgressError::TooLarge,
        HttpError::Tls(_) => EgressError::Tls,
    }
}
