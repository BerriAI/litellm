//! The real `ChannelEnv`: the egress of a channel bound to its owner's URL policy and the
//! secrets of its credential, opened only for the time of one send.

use std::sync::Arc;

use futures_util::future::BoxFuture;
use litellm_domain::ids::IntegrationId;
use litellm_domain::integrations::binding::endpoint_of;
use litellm_domain::integrations::policy::ContentMode;
use litellm_domain::integrations::{DeliveryError, IntegrationKind, IntegrationScope};
use litellm_ports::alerting::{ChannelKind, ChannelRow};
use litellm_ports::egress::{Egress, EgressError, EgressProvider, EgressResponse};
use litellm_ports::integration::IntegrationRecord;

use super::channels::{ChannelEnv, ChannelResources};
use crate::integrations::{IntegrationSecrets, SecretOpenError};

/// The egress of a channel that never sends over HTTP.
struct NoEgress;

impl Egress for NoEgress {
    fn send<'a>(
        &'a self,
        _req: http::Request<bytes::Bytes>,
    ) -> BoxFuture<'a, Result<EgressResponse, EgressError>> {
        Box::pin(async { Err(EgressError::Policy) })
    }
}

pub struct EgressChannelEnv {
    egress: Arc<dyn EgressProvider>,
    secrets: Arc<dyn IntegrationSecrets>,
}

impl EgressChannelEnv {
    pub fn new(
        egress: Arc<dyn EgressProvider>,
        secrets: Arc<dyn IntegrationSecrets>,
    ) -> EgressChannelEnv {
        EgressChannelEnv { egress, secrets }
    }
}

fn permanent(reason: &'static str) -> DeliveryError {
    DeliveryError::PermanentBatch { reason }
}

fn secret_failure(error: SecretOpenError) -> DeliveryError {
    match error {
        SecretOpenError::Unavailable => DeliveryError::Retryable { retry_after: None },
        SecretOpenError::NotFound
        | SecretOpenError::Invalid
        | SecretOpenError::ReferenceNotAllowed
        | SecretOpenError::OriginNotAllowed => permanent("secret_unavailable"),
    }
}

fn record(row: &ChannelRow, scope: IntegrationScope) -> IntegrationRecord {
    IntegrationRecord {
        id: IntegrationId::new(row.id.ulid()),
        kind: IntegrationKind::GenericApi,
        scope,
        name: String::new(),
        enabled: row.active,
        config: row.config.clone(),
        credential_id: row.credential,
        event_kinds: Vec::new(),
        suppress_inherited: false,
        content: ContentMode::None,
        version: 0,
        created_by: String::new(),
    }
}

impl ChannelEnv for EgressChannelEnv {
    fn open<'a>(
        &'a self,
        row: &'a ChannelRow,
    ) -> BoxFuture<'a, Result<ChannelResources, DeliveryError>> {
        Box::pin(async move {
            let scope = match row.owner_org {
                Some(org) => IntegrationScope::Org(org),
                None => IntegrationScope::Global,
            };
            if row.kind == ChannelKind::Smtp && row.owner_org.is_some() {
                return Err(permanent("smtp_channel_must_be_platform_level"));
            }
            let egress: Arc<dyn Egress> = match endpoint_of(&row.config) {
                Some(endpoint) => self
                    .egress
                    .egress_for(&scope, &endpoint, row.credential)
                    .map_err(EgressError::delivery_error)?,
                None => Arc::new(NoEgress),
            };
            let secrets = self
                .secrets
                .open(&record(row, scope))
                .await
                .map_err(secret_failure)?;
            Ok(ChannelResources { egress, secrets })
        })
    }
}
