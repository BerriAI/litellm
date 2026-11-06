//! Opens the secrets of a destination (plan D5): the `integration_secret` credential the
//! destination references, decrypted through the credential service and its plaintext cache.
//! The values live only as long as the caller keeps the returned map.

use std::collections::BTreeMap;
use std::sync::Arc;

use futures_util::future::BoxFuture;
use litellm_domain::credential::CredentialPayload;
use litellm_domain::ids::{CredentialId, OrgId};
use litellm_domain::integrations::IntegrationScope;
use litellm_domain::secret_ref::SecretField;
use litellm_ports::config::CredentialRow;
use litellm_ports::credentials::CredentialRepo;
use litellm_ports::integration::IntegrationRecord;
use litellm_ports::secrets::{Envelope, EnvelopeError, SecretError, SecretResolver};
use litellm_util::secret::SecretValue;

use crate::config::SnapshotHandle;
use crate::secrets::{CredentialService, CredentialServiceError};

/// Why a destination's secrets could not be opened. No variant carries credential material.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum SecretOpenError {
    #[error("the destination's credential is not in the configuration")]
    NotFound,
    #[error("the destination's credential cannot be opened")]
    Invalid,
    #[error("an external secret reference is only allowed on global destinations")]
    ReferenceNotAllowed,
    #[error("the secret backend is unavailable")]
    Unavailable,
}

/// The secrets of a destination, by name.
pub trait IntegrationSecrets: Send + Sync {
    fn open<'a>(
        &'a self,
        rec: &'a IntegrationRecord,
    ) -> BoxFuture<'a, Result<BTreeMap<String, SecretValue>, SecretOpenError>>;
}

/// Where stored credential rows are found: the gateway-wide ones for `owner = None`, the
/// organization's own otherwise.
pub trait CredentialRows: Send + Sync {
    fn row(&self, owner: Option<OrgId>, id: CredentialId) -> Option<CredentialRow>;
}

impl CredentialRows for SnapshotHandle {
    fn row(&self, owner: Option<OrgId>, id: CredentialId) -> Option<CredentialRow> {
        let snapshot = self.load();
        let rows = match owner {
            None => &snapshot.global.credentials,
            Some(org) => &snapshot.orgs.get(&org)?.credentials,
        };
        rows.iter().find(|row| row.id == id).cloned()
    }
}

pub struct SecretOpener<R: CredentialRepo, E: Envelope, S: SecretResolver, C: CredentialRows> {
    service: Arc<CredentialService<R, E>>,
    resolver: S,
    rows: C,
}

impl<R: CredentialRepo, E: Envelope, S: SecretResolver, C: CredentialRows>
    SecretOpener<R, E, S, C>
{
    pub fn new(service: Arc<CredentialService<R, E>>, resolver: S, rows: C) -> Self {
        Self {
            service,
            resolver,
            rows,
        }
    }

    async fn open_secrets(
        &self,
        rec: &IntegrationRecord,
    ) -> Result<BTreeMap<String, SecretValue>, SecretOpenError> {
        let Some(id) = rec.credential_id else {
            return Ok(BTreeMap::new());
        };
        let owner = owner_of(&rec.scope);
        let row = self.rows.row(owner, id).ok_or(SecretOpenError::NotFound)?;
        let payload = self.service.open(&row).await.map_err(service_error)?;
        let CredentialPayload::IntegrationSecret(secrets) = payload else {
            return Err(SecretOpenError::Invalid);
        };
        let mut opened = BTreeMap::new();
        for (name, field) in secrets.values {
            let value = match field {
                SecretField::Inline(value) => value,
                SecretField::Reference(_) if owner.is_some() => {
                    return Err(SecretOpenError::ReferenceNotAllowed);
                }
                SecretField::Reference(reference) => self
                    .resolver
                    .resolve(&reference)
                    .await
                    .map_err(resolve_error)?,
            };
            opened.insert(name, value);
        }
        Ok(opened)
    }
}

impl<R: CredentialRepo, E: Envelope, S: SecretResolver, C: CredentialRows> IntegrationSecrets
    for SecretOpener<R, E, S, C>
{
    fn open<'a>(
        &'a self,
        rec: &'a IntegrationRecord,
    ) -> BoxFuture<'a, Result<BTreeMap<String, SecretValue>, SecretOpenError>> {
        Box::pin(self.open_secrets(rec))
    }
}

fn owner_of(scope: &IntegrationScope) -> Option<OrgId> {
    match scope {
        IntegrationScope::Global => None,
        IntegrationScope::Org(org)
        | IntegrationScope::Team { org, .. }
        | IntegrationScope::Key { org, .. } => Some(*org),
    }
}

fn service_error(error: CredentialServiceError) -> SecretOpenError {
    match error {
        CredentialServiceError::Envelope(EnvelopeError::Resolve(SecretError::Transport(_))) => {
            SecretOpenError::Unavailable
        }
        _ => SecretOpenError::Invalid,
    }
}

fn resolve_error(error: SecretError) -> SecretOpenError {
    match error {
        SecretError::Transport(_) => SecretOpenError::Unavailable,
        _ => SecretOpenError::Invalid,
    }
}
