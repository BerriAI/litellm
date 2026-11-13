//! Opens the secrets of a destination (plan D5): the `integration_secret` credential the
//! destination references, decrypted through the credential service and its plaintext cache.
//! Before anything is decrypted the credential is bound to the destination: it must belong to
//! the destination's own scope (a platform destination uses platform credentials, an
//! organization, team or key destination its organization's) and its `allowed_origins` must
//! cover the destination's current endpoint. The values live only as long as the caller keeps
//! the returned map.

use std::collections::BTreeMap;
use std::sync::Arc;

use futures_util::future::BoxFuture;
use litellm_domain::credential::CredentialPayload;
use litellm_domain::ids::CredentialId;
use litellm_domain::integrations::binding::{
    BindingError, CredentialFacts, check_binding, endpoint_of, scope_owner,
};
use litellm_domain::secret_ref::SecretField;
use litellm_ports::config::CredentialRow;
use litellm_ports::credentials::CredentialRepo;
use litellm_ports::integration::IntegrationRecord;
use litellm_ports::secrets::{Envelope, EnvelopeError, SecretError, SecretResolver};
use litellm_util::secret::SecretValue;

use crate::config::SnapshotHandle;
use crate::secrets::{CredentialService, CredentialServiceError};

/// Why a destination's secrets could not be opened. No variant carries credential material.
/// `NotFound` covers both a missing credential and one that is not the destination's to use.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum SecretOpenError {
    #[error("the destination's credential is not available to it")]
    NotFound,
    #[error("the destination's credential cannot be opened")]
    Invalid,
    #[error("an external secret reference is only allowed on global destinations")]
    ReferenceNotAllowed,
    #[error("the destination endpoint is not an allowed origin of its credential")]
    OriginNotAllowed,
    #[error("the secret backend is unavailable")]
    Unavailable,
}

impl From<BindingError> for SecretOpenError {
    fn from(error: BindingError) -> Self {
        match error {
            BindingError::NotFound => Self::NotFound,
            BindingError::OriginNotAllowed => Self::OriginNotAllowed,
        }
    }
}

/// The secrets of a destination, by name.
pub trait IntegrationSecrets: Send + Sync {
    /// Checks, without decrypting, that the destination's credential (if any) belongs to its
    /// scope and covers its endpoint. Destination writes call it so a bad configuration is
    /// refused when it is stored; every send goes through [`IntegrationSecrets::open`], which
    /// repeats it against the current record.
    fn authorize<'a>(
        &'a self,
        rec: &'a IntegrationRecord,
    ) -> BoxFuture<'a, Result<(), SecretOpenError>>;

    fn open<'a>(
        &'a self,
        rec: &'a IntegrationRecord,
    ) -> BoxFuture<'a, Result<BTreeMap<String, SecretValue>, SecretOpenError>>;
}

/// Where stored credential rows are found, whatever their owner: the caller decides whether
/// the owner fits.
pub trait CredentialRows: Send + Sync {
    fn row(&self, id: CredentialId) -> Option<CredentialRow>;
}

impl CredentialRows for SnapshotHandle {
    fn row(&self, id: CredentialId) -> Option<CredentialRow> {
        let snapshot = self.load();
        snapshot
            .global
            .credentials
            .iter()
            .chain(
                snapshot
                    .orgs
                    .values()
                    .flat_map(|org| org.credentials.iter()),
            )
            .find(|row| row.id == id)
            .cloned()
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

    /// The destination's credential row once it is bound to the destination, `None` when the
    /// destination has no credential.
    fn bound_row(&self, rec: &IntegrationRecord) -> Result<Option<CredentialRow>, SecretOpenError> {
        let Some(id) = rec.credential_id else {
            return Ok(None);
        };
        let row = self.rows.row(id).ok_or(SecretOpenError::NotFound)?;
        check_binding(
            &rec.scope,
            endpoint_of(&rec.config).as_ref(),
            CredentialFacts {
                owner_org: row.owner_org,
                owner_user: row.owner_user_id,
                allowed_origins: &row.allowed_origins,
            },
        )?;
        Ok(Some(row))
    }

    async fn open_secrets(
        &self,
        rec: &IntegrationRecord,
    ) -> Result<BTreeMap<String, SecretValue>, SecretOpenError> {
        let Some(row) = self.bound_row(rec)? else {
            return Ok(BTreeMap::new());
        };
        let platform = scope_owner(&rec.scope).is_none();
        let payload = self.service.open(&row).await.map_err(service_error)?;
        let CredentialPayload::IntegrationSecret(secrets) = payload else {
            return Err(SecretOpenError::Invalid);
        };
        let mut opened = BTreeMap::new();
        for (name, field) in secrets.values {
            let value = match field {
                SecretField::Inline(value) => value,
                SecretField::Reference(_) if !platform => {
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
    fn authorize<'a>(
        &'a self,
        rec: &'a IntegrationRecord,
    ) -> BoxFuture<'a, Result<(), SecretOpenError>> {
        Box::pin(async move { self.bound_row(rec).map(|_| ()) })
    }

    fn open<'a>(
        &'a self,
        rec: &'a IntegrationRecord,
    ) -> BoxFuture<'a, Result<BTreeMap<String, SecretValue>, SecretOpenError>> {
        Box::pin(self.open_secrets(rec))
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
