//! Declarative seed import (design §8.12, plan D27): a TOML file of gateway-wide credentials,
//! model groups and deployments that is imported once; afterwards the database is the source of
//! truth.
//!
//! Credential payloads are secrets. They are never logged and never part of an error: errors
//! name the credential only.

use std::collections::BTreeSet;
use std::fmt;
use std::str::FromStr;

use litellm_domain::admission::models::ModelGroupKind;
use litellm_domain::admission::priority::GroupAdmission;
use litellm_domain::cache::CachePolicy;
use litellm_domain::credential::{
    CredentialError, CredentialKind, credential_aad, parse_payload, validate_scope,
};
use litellm_domain::ids::{CredentialId, DeploymentId, InstanceId, ModelGroupId};
use litellm_domain::router::policy::{
    DeploymentParams, Endpoint, PolicyError, RoutingPolicy, validate_upstream_model,
};
use litellm_ports::config::{
    ConfigScope, DeploymentRow, GroupSettings, ModelGroupRow, SeedOutcome, SeedRepo, SeedRepoError,
    SeedRows,
};
use litellm_ports::credentials::NewCredential;
use litellm_ports::secrets::{Envelope, EnvelopeError, KekId};
use litellm_util::error::value_free_de_message;
use serde::Deserialize;
use sha2::{Digest, Sha256};
use ulid::Ulid;

/// A parsed seed file.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SeedDocument {
    #[serde(default)]
    pub credentials: Vec<SeedCredential>,
    #[serde(default)]
    pub model_groups: Vec<SeedModelGroup>,
    #[serde(default)]
    pub deployments: Vec<SeedDeployment>,
}

/// A `[[credentials]]` entry. `kind` and `payload` are kept untyped until [`validate`]: a TOML
/// type error quotes the offending value, and a secret pasted into either key must not surface.
/// `Debug` omits both.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SeedCredential {
    pub name: String,
    pub kind: String,
    pub payload: toml::Value,
}

impl fmt::Debug for SeedCredential {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SeedCredential")
            .field("name", &self.name)
            .finish_non_exhaustive()
    }
}

/// A `[[model_groups]]` entry.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SeedModelGroup {
    pub name: String,
}

/// A `[[deployments]]` entry of an exact model group; `credential` refers to a seed credential
/// by name.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SeedDeployment {
    pub model_group: String,
    pub provider: String,
    pub endpoint: Endpoint,
    pub upstream_model: String,
    #[serde(default)]
    pub credential: Option<String>,
    #[serde(default = "enabled_by_default")]
    pub enabled: bool,
}

fn enabled_by_default() -> bool {
    true
}

/// Why a seed file was rejected or its import failed. No variant carries a payload value.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum SeedError {
    /// Not valid TOML, or a key or type the seed format does not allow outside credential
    /// `kind` and `payload`; the text locates it by line and never quotes the source file.
    #[error("invalid seed file: {0}")]
    Toml(String),
    #[error("seed credential `{name}`: {error}")]
    Credential {
        name: String,
        error: CredentialError,
    },
    #[error("seed {kind} `{name}` is declared more than once")]
    DuplicateName { kind: &'static str, name: String },
    #[error("seed deployment refers to an unknown {kind} `{name}`")]
    UnknownReference { kind: &'static str, name: String },
    #[error("seed deployment of model group `{model_group}`: {error}")]
    InvalidDeployment {
        model_group: String,
        error: PolicyError,
    },
    #[error("seed credential encryption failed: {0}")]
    Envelope(#[from] EnvelopeError),
    #[error("seed import failed: {0}")]
    Repo(#[from] SeedRepoError),
}

/// Parses `text`; the error never quotes the file, nor a value a type error would name.
pub fn parse_seed(text: &str) -> Result<SeedDocument, SeedError> {
    toml::from_str(text).map_err(|error| {
        let line = error
            .span()
            .and_then(|span| text.get(..span.start))
            .map_or(0, |head| head.matches('\n').count())
            .saturating_add(1);
        SeedError::Toml(format!(
            "{} (line {line})",
            value_free_de_message(error.message())
        ))
    })
}

/// The lowercase hex SHA-256 of the seed file's bytes; the key of `seed_imports`.
pub fn seed_sha256(text: &str) -> String {
    hex::encode(Sha256::digest(text.as_bytes()))
}

fn rejected(credential: &SeedCredential, reason: &str) -> SeedError {
    SeedError::Credential {
        name: credential.name.clone(),
        error: CredentialError::Json(reason.to_owned()),
    }
}

fn credential_kind(credential: &SeedCredential) -> Result<CredentialKind, SeedError> {
    CredentialKind::from_str(&credential.kind)
        .map_err(|_| rejected(credential, "`kind` is not a known credential kind"))
}

fn payload_json(credential: &SeedCredential) -> Result<Vec<u8>, SeedError> {
    if !credential.payload.is_table() {
        return Err(rejected(credential, "`payload` must be a table"));
    }
    serde_json::to_vec(&credential.payload)
        .map_err(|e| rejected(credential, &format!("{:?}", e.classify())))
}

fn unique<'a>(
    kind: &'static str,
    names: impl Iterator<Item = &'a str>,
) -> Result<BTreeSet<&'a str>, SeedError> {
    let mut seen = BTreeSet::new();
    for name in names {
        if !seen.insert(name) {
            return Err(SeedError::DuplicateName {
                kind,
                name: name.to_owned(),
            });
        }
    }
    Ok(seen)
}

fn unknown(kind: &'static str, name: &str) -> SeedError {
    SeedError::UnknownReference {
        kind,
        name: name.to_owned(),
    }
}

/// Checks payload structure and scope of every credential, unique names and every reference.
pub fn validate(doc: &SeedDocument) -> Result<(), SeedError> {
    let credentials = unique(
        "credential",
        doc.credentials.iter().map(|c| c.name.as_str()),
    )?;
    let groups = unique(
        "model_group",
        doc.model_groups.iter().map(|g| g.name.as_str()),
    )?;
    for credential in &doc.credentials {
        let reject = |error| SeedError::Credential {
            name: credential.name.clone(),
            error,
        };
        let kind = credential_kind(credential)?;
        let payload = parse_payload(kind, &payload_json(credential)?).map_err(reject)?;
        validate_scope(&payload, &ConfigScope::Global, None).map_err(reject)?;
    }
    for deployment in &doc.deployments {
        if !groups.contains(deployment.model_group.as_str()) {
            return Err(unknown("model_group", &deployment.model_group));
        }
        deployment
            .endpoint
            .validate(true)
            .and_then(|()| {
                validate_upstream_model(ModelGroupKind::Exact, &deployment.upstream_model)
            })
            .map_err(|error| SeedError::InvalidDeployment {
                model_group: deployment.model_group.clone(),
                error,
            })?;
        if let Some(name) = &deployment.credential
            && !credentials.contains(name.as_str())
        {
            return Err(unknown("credential", name));
        }
    }
    Ok(())
}

/// Validates a seed file, seals its credentials and imports it once.
pub struct SeedImporter<R: SeedRepo, E: Envelope> {
    repo: R,
    envelope: E,
}

impl<R: SeedRepo, E: Envelope> SeedImporter<R, E> {
    pub fn new(repo: R, envelope: E) -> Self {
        Self { repo, envelope }
    }

    /// Parses and validates `text`, seals every credential under `active_kek` and hands the rows
    /// to the repository, which imports them only when no seed was imported before (D27) and
    /// rejects a KEK that is no longer active (D42). Logs INFO `seed_imported` or
    /// `seed_already_imported`, or WARN `seed_ignored_db_initialized` with the two hashes.
    pub async fn import(
        &self,
        text: &str,
        active_kek: &KekId,
        instance: InstanceId,
    ) -> Result<SeedOutcome, SeedError> {
        let doc = parse_seed(text)?;
        validate(&doc)?;
        let rows = self.rows(&doc, active_kek)?;
        let sha256 = seed_sha256(text);
        let outcome = self.repo.import_once(&sha256, instance, &rows).await?;
        match &outcome {
            SeedOutcome::Imported => tracing::info!(
                seed_sha256 = %sha256,
                credentials = rows.credentials.len(),
                model_groups = rows.model_groups.len(),
                deployments = rows.deployments.len(),
                "seed_imported"
            ),
            SeedOutcome::AlreadyImported => {
                tracing::info!(seed_sha256 = %sha256, "seed_already_imported");
            }
            SeedOutcome::IgnoredDbInitialized { existing } => tracing::warn!(
                seed_sha256 = %sha256,
                existing_seed_sha256 = %existing,
                "seed_ignored_db_initialized"
            ),
        }
        Ok(outcome)
    }

    fn rows(&self, doc: &SeedDocument, active_kek: &KekId) -> Result<SeedRows, SeedError> {
        let mut credentials = Vec::with_capacity(doc.credentials.len());
        for seed in &doc.credentials {
            let id = CredentialId::new(Ulid::new());
            let sealed =
                self.envelope
                    .seal(active_kek, &credential_aad(id), &payload_json(seed)?)?;
            credentials.push(NewCredential {
                id,
                scope: ConfigScope::Global,
                owner_user: None,
                name: seed.name.clone(),
                kind: credential_kind(seed)?,
                allowed_provider: None,
                allowed_origins: Vec::new(),
                sealed,
            });
        }
        let model_groups: Vec<ModelGroupRow> = doc
            .model_groups
            .iter()
            .map(|g| ModelGroupRow {
                id: ModelGroupId::new(Ulid::new()),
                owner_org: None,
                name: g.name.clone(),
                version: 1,
                aliases: Vec::new(),
                kind: ModelGroupKind::Exact,
                router_profile_id: None,
                settings: Some(GroupSettings {
                    admission: GroupAdmission::default(),
                    routing: RoutingPolicy::default(),
                    cache: CachePolicy::default(),
                    wildcard: None,
                }),
            })
            .collect();
        let mut deployments = Vec::with_capacity(doc.deployments.len());
        for seed in &doc.deployments {
            let group = model_groups
                .iter()
                .find(|g| g.name == seed.model_group)
                .ok_or_else(|| unknown("model_group", &seed.model_group))?;
            let credential_id = match &seed.credential {
                Some(name) => Some(
                    credentials
                        .iter()
                        .find(|c| &c.name == name)
                        .map(|c| c.id)
                        .ok_or_else(|| unknown("credential", name))?,
                ),
                None => None,
            };
            deployments.push(DeploymentRow {
                id: DeploymentId::new(Ulid::new()),
                model_group_id: group.id,
                owner_org: None,
                provider: seed.provider.clone(),
                endpoint: seed.endpoint.clone(),
                upstream_model: seed.upstream_model.clone(),
                protocol: None,
                weight: 1,
                region: None,
                tags: Vec::new(),
                params: DeploymentParams::default(),
                credential_id,
                enabled: seed.enabled,
                version: 1,
                rpm: None,
                tpm: None,
                ptu_count: None,
                cost_per_ptu_per_hour: None,
                subscription_account: None,

                lar1_type: None,
            });
        }
        Ok(SeedRows {
            credentials,
            model_groups,
            deployments,
        })
    }
}
