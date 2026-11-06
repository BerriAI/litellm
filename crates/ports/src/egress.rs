//! The outbound HTTP seam of integrations, guardrail vendors and alert channels (§8.19.5, plan
//! D4). A driver builds a request; the framework supplies a client already bound to the URL
//! policy, connection pool, body cap and timeout, so SSRF and redirect rules have one owner.

use std::sync::Arc;

use bytes::Bytes;
use futures_util::future::BoxFuture;
use litellm_domain::guardrails::failure::DriverFailure;
use litellm_domain::ids::CredentialId;
use litellm_domain::integrations::{DeliveryError, IntegrationKind, IntegrationScope};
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

impl EgressError {
    /// How a guardrail framework counts the failure (§8.20.4): transport trouble is
    /// `Unreachable`, a refused or oversized exchange is an `Error`.
    pub fn driver_failure(self) -> DriverFailure {
        match self {
            EgressError::Connect | EgressError::Timeout | EgressError::Tls => {
                DriverFailure::Unreachable
            }
            EgressError::Policy | EgressError::TooLarge => DriverFailure::Error,
        }
    }
}

impl EgressError {
    /// How a delivery framework counts a failed exchange: a refused destination is a
    /// misconfiguration the operator has to fix, transport trouble is retried.
    pub fn delivery_error(self) -> DeliveryError {
        match self {
            EgressError::Policy | EgressError::Tls => DeliveryError::PermanentBatch {
                reason: "destination_refused",
            },
            EgressError::Connect | EgressError::Timeout | EgressError::TooLarge => {
                DeliveryError::Retryable { retry_after: None }
            }
        }
    }
}

/// Whether a destination endpoint may be configured at all: the checks `egress_for` applies to
/// the same endpoint, run without opening a connection, so a write refuses what a send would.
pub trait EndpointPolicy: Send + Sync {
    fn check_endpoint(
        &self,
        scope: &IntegrationScope,
        endpoint: &Url,
        credential: Option<CredentialId>,
    ) -> Result<(), EgressError>;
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
