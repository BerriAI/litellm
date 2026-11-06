//! The outbound HTTP seam of integrations, guardrail vendors and alert channels (§8.19.5, plan
//! D4). A driver builds a request; the framework supplies a client already bound to the URL
//! policy, connection pool, body cap and timeout, so SSRF and redirect rules have one owner.

use std::sync::Arc;

use bytes::Bytes;
use futures_util::future::BoxFuture;
use litellm_domain::ids::CredentialId;
use litellm_domain::integrations::{IntegrationKind, IntegrationScope};
use url::Url;

use crate::guardrail::GuardrailDriver;
use crate::integration::{ExportDriver, IntegrationDriver};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EgressResponse {
    pub status: u16,
    pub headers: http::HeaderMap,
    pub body: Bytes,
}

/// No variant carries a URL or a credential, so an error can be logged and stored as is.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum EgressError {
    #[error("destination refused by the egress policy")]
    Policy,
    #[error("connection failed")]
    Connect,
    #[error("request timed out")]
    Timeout,
    #[error("response exceeded the size limit")]
    TooLarge,
    #[error("tls handshake failed")]
    Tls,
}

pub trait Egress: Send + Sync {
    fn send<'a>(
        &'a self,
        req: http::Request<Bytes>,
    ) -> BoxFuture<'a, Result<EgressResponse, EgressError>>;
}

pub trait EgressProvider: Send + Sync {
    fn egress_for(
        &self,
        scope: &IntegrationScope,
        endpoint: &Url,
        credential: Option<CredentialId>,
    ) -> Result<Arc<dyn Egress>, EgressError>;
}

pub trait DriverRegistry: Send + Sync {
    fn integration(&self, kind: IntegrationKind) -> Option<Arc<dyn IntegrationDriver>>;

    fn export(&self, kind: IntegrationKind) -> Option<Arc<dyn ExportDriver>>;
}

pub trait GuardrailRegistry: Send + Sync {
    fn driver(&self, id: &str) -> Option<Arc<dyn GuardrailDriver>>;
}
