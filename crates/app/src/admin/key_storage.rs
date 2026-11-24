//! Optional write of issued virtual keys to an external secret manager (design §16.1 #7, plan
//! Task 71, OD-12). `platform_admin` configures targets, each organization opts in, and a key
//! issued in an opted-in organization is written once its transaction has committed. A failed
//! write never touches the issue: it is audited by class and alerted. The gateway never reads a
//! stored value back, and a target's credentials are its own platform credential, never the
//! host identity.

use std::sync::Arc;

use futures_util::future::BoxFuture;
use litellm_domain::alerting::AlertType;
use litellm_domain::authz::{Action, AdminResource, Decision, Target, authorize};
use litellm_domain::ids::{CredentialId, EventId, IntegrationId, KeyStorageTargetId, OrgId};
use litellm_domain::integrations::IntegrationKind;
use litellm_domain::integrations::IntegrationScope;
use litellm_domain::integrations::binding::ENDPOINT_KEY;
use litellm_domain::integrations::policy::ContentMode;
use litellm_domain::key_storage::{BackendSettings, PathTemplate, TemplateVars};
use litellm_ports::alerting::{OpsAlert, OpsAlertWriter};
use litellm_ports::audit::{AuditEntry, AuditSink};
use litellm_ports::clock::IdGen;
use litellm_ports::integration::IntegrationRecord;
use litellm_ports::key_storage::{KeyStorageRepo, KeyStorageRepoError, TargetRow};
use litellm_ports::keys::{KeyIssue, KeyIssuedHook};
use litellm_ports::secrets::{SecretWriter, StorageTarget};
use litellm_ports::tenancy::{Actor, AuditActorKind};
use url::Url;

use super::tenancy::audit_entry;
use crate::integrations::{IntegrationSecrets, SecretOpenError};

const SYSTEM_ACTOR: &str = "key_storage";

/// The credential binding of a target is judged as that of a platform destination at the
/// target's endpoint.
fn binding_record(row: &TargetRow) -> IntegrationRecord {
    IntegrationRecord {
        id: IntegrationId::new(row.id.ulid()),
        kind: IntegrationKind::GenericApi,
        scope: IntegrationScope::Global,
        name: String::new(),
        enabled: true,
        config: serde_json::json!({ ENDPOINT_KEY: row.endpoint.as_str() }),
        credential_id: Some(row.credential),
        event_kinds: Vec::new(),
        suppress_inherited: false,
        content: ContentMode::None,
        version: 0,
        created_by: String::new(),
    }
}

/// The post-commit hook of key issuance.
pub struct KeyStorage<R> {
    repo: R,
    secrets: Arc<dyn IntegrationSecrets>,
    writer: Arc<dyn SecretWriter>,
    audit: Arc<dyn AuditSink>,
    ops: Arc<dyn OpsAlertWriter>,
    ids: Arc<dyn IdGen>,
}

impl<R: KeyStorageRepo> KeyStorage<R> {
    pub fn new(
        repo: R,
        secrets: Arc<dyn IntegrationSecrets>,
        writer: Arc<dyn SecretWriter>,
        audit: Arc<dyn AuditSink>,
        ops: Arc<dyn OpsAlertWriter>,
        ids: Arc<dyn IdGen>,
    ) -> Self {
        Self {
            repo,
            secrets,
            writer,
            audit,
            ops,
            ids,
        }
    }

    async fn store(&self, issue: &KeyIssue<'_>) {
        let row = match self.repo.target_of_org(issue.org).await {
            Ok(Some(row)) if row.enabled => row,
            Ok(_) => return,
            Err(error) => {
                tracing::error!(event = "key_storage_lookup_failed", org = %issue.org, %error);
                self.fail(issue, "unresolved", "target_lookup").await;
                return;
            }
        };
        if let Err(class) = self.write(issue, &row).await {
            self.fail(issue, &row.id.to_string(), class).await;
        }
    }

    async fn write(&self, issue: &KeyIssue<'_>, row: &TargetRow) -> Result<(), &'static str> {
        let credentials =
            self.secrets
                .open(&binding_record(row))
                .await
                .map_err(|error| match error {
                    SecretOpenError::Unavailable => "credentials_unavailable",
                    SecretOpenError::NotFound
                    | SecretOpenError::Invalid
                    | SecretOpenError::ReferenceNotAllowed
                    | SecretOpenError::OriginNotAllowed => "credentials_invalid",
                })?;
        let target = StorageTarget {
            settings: row.settings.clone(),
            endpoint: row.endpoint.clone(),
            credentials,
        };
        let path = row.path_template.render(&TemplateVars {
            org: issue.org,
            team: issue.team,
            key: issue.key,
        });
        self.writer
            .write(&target, &path, issue.secret)
            .await
            .map_err(|error| error.class())
    }

    async fn fail(&self, issue: &KeyIssue<'_>, target: &str, class: &'static str) {
        tracing::warn!(
            event = "key_storage_write_failed",
            org = %issue.org,
            key = %issue.key,
            target,
            class,
        );
        let entry = AuditEntry {
            id: EventId::new(self.ids.ulid()),
            actor_kind: AuditActorKind::System,
            actor_id: SYSTEM_ACTOR.to_owned(),
            action: "key_storage.write_failed",
            target_kind: "key_storage_target",
            target_id: target.to_owned(),
            org: Some(issue.org),
            details: serde_json::json!({ "key_id": issue.key.to_string(), "class": class }),
        };
        if let Err(error) = self.audit.record(entry).await {
            tracing::error!(event = "key_storage_audit_failed", %error);
        }
        let alert = OpsAlert {
            alert_type: AlertType::IntegrationMisconfigured,
            level: AlertType::IntegrationMisconfigured.default_level(),
            org: Some(issue.org),
            summary: "writing an issued key to its external secret manager failed".to_owned(),
            detail: serde_json::json!({ "kind": "key_storage", "target": target, "class": class }),
        };
        if let Err(error) = self.ops.emit(&alert).await {
            tracing::error!(event = "key_storage_alert_failed", %error);
        }
    }
}

impl<R: KeyStorageRepo + 'static> KeyIssuedHook for KeyStorage<R> {
    fn issued<'a>(&'a self, issue: &'a KeyIssue<'a>) -> BoxFuture<'a, ()> {
        Box::pin(self.store(issue))
    }
}

/// A target as submitted. `settings` is the raw object so an unsupported backend is refused by
/// name.
#[derive(Debug, Clone, PartialEq)]
pub struct TargetRequest {
    pub id: Option<KeyStorageTargetId>,
    pub name: String,
    pub settings: serde_json::Value,
    pub endpoint: String,
    pub credential: CredentialId,
    pub path_template: String,
    pub enabled: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum KeyStorageError {
    #[error("not permitted")]
    Forbidden,
    #[error("invalid target: {0}")]
    Invalid(String),
    #[error("a target with that name exists")]
    Conflict,
    #[error("not found")]
    NotFound,
    #[error("the store failed")]
    Store,
}

impl From<KeyStorageRepoError> for KeyStorageError {
    fn from(error: KeyStorageRepoError) -> Self {
        match error {
            KeyStorageRepoError::NotFound => Self::NotFound,
            KeyStorageRepoError::Conflict => Self::Conflict,
            KeyStorageRepoError::Corrupt(_) | KeyStorageRepoError::Db(_) => Self::Store,
        }
    }
}

fn invalid(error: impl std::fmt::Display) -> KeyStorageError {
    KeyStorageError::Invalid(error.to_string())
}

/// Configuration of targets (platform-wide `credentials:write`) and the per-organization opt-in
/// (`credentials:write` at the organization).
pub struct KeyStorageAdmin<R> {
    repo: R,
    secrets: Arc<dyn IntegrationSecrets>,
    audit: Arc<dyn AuditSink>,
    ids: Arc<dyn IdGen>,
}

impl<R: KeyStorageRepo> KeyStorageAdmin<R> {
    pub fn new(
        repo: R,
        secrets: Arc<dyn IntegrationSecrets>,
        audit: Arc<dyn AuditSink>,
        ids: Arc<dyn IdGen>,
    ) -> Self {
        Self {
            repo,
            secrets,
            audit,
            ids,
        }
    }

    /// Creates or replaces a target. The backend must be one that can store keys, the path
    /// template must render to a name that backend takes, the endpoint must be https, and the
    /// credential must be a platform credential that names the endpoint's origin.
    pub async fn put_target(
        &self,
        actor: &Actor,
        req: TargetRequest,
    ) -> Result<KeyStorageTargetId, KeyStorageError> {
        permit(actor, &Target::default())?;
        let settings = BackendSettings::parse(&req.settings).map_err(invalid)?;
        let template = PathTemplate::parse(&req.path_template).map_err(invalid)?;
        settings.check_template(&template).map_err(invalid)?;
        let endpoint = Url::parse(&req.endpoint).map_err(|_| invalid("endpoint is not a url"))?;
        if endpoint.scheme() != "https" || endpoint.host_str().is_none() {
            return Err(invalid("endpoint must be an https url"));
        }
        if req.name.trim().is_empty() {
            return Err(invalid("name is empty"));
        }
        let row = TargetRow {
            id: req
                .id
                .unwrap_or_else(|| KeyStorageTargetId::new(self.ids.ulid())),
            name: req.name,
            settings,
            endpoint,
            credential: req.credential,
            path_template: template,
            enabled: req.enabled,
        };
        self.secrets
            .authorize(&binding_record(&row))
            .await
            .map_err(|_| invalid("credential is not a platform credential for this endpoint"))?;
        self.repo.upsert_target(&row).await?;
        self.record(
            actor,
            "key_storage.target_put",
            &row.id.to_string(),
            None,
            serde_json::json!({ "backend": row.settings.name(), "enabled": row.enabled }),
        )
        .await;
        Ok(row.id)
    }

    /// Opts `org` in to `target`, which must exist and be enabled.
    pub async fn enable_org(
        &self,
        actor: &Actor,
        org: OrgId,
        target: KeyStorageTargetId,
    ) -> Result<(), KeyStorageError> {
        permit(
            actor,
            &Target {
                org: Some(org),
                ..Target::default()
            },
        )?;
        self.repo.enable_org(org, target, &actor.audit_id).await?;
        self.record(
            actor,
            "key_storage.org_enabled",
            &target.to_string(),
            Some(org),
            serde_json::json!({}),
        )
        .await;
        Ok(())
    }

    pub async fn disable_org(&self, actor: &Actor, org: OrgId) -> Result<(), KeyStorageError> {
        permit(
            actor,
            &Target {
                org: Some(org),
                ..Target::default()
            },
        )?;
        if !self.repo.disable_org(org).await? {
            return Err(KeyStorageError::NotFound);
        }
        self.record(
            actor,
            "key_storage.org_disabled",
            &org.to_string(),
            Some(org),
            serde_json::json!({}),
        )
        .await;
        Ok(())
    }

    async fn record(
        &self,
        actor: &Actor,
        action: &'static str,
        target_id: &str,
        org: Option<OrgId>,
        details: serde_json::Value,
    ) {
        let who = audit_entry(actor, EventId::new(self.ids.ulid()));
        let entry = AuditEntry {
            id: who.id,
            actor_kind: who.actor_kind,
            actor_id: who.actor_id,
            action,
            target_kind: "key_storage_target",
            target_id: target_id.to_owned(),
            org,
            details,
        };
        if let Err(error) = self.audit.record(entry).await {
            tracing::error!(event = "key_storage_audit_failed", %error);
        }
    }
}

fn permit(actor: &Actor, target: &Target) -> Result<(), KeyStorageError> {
    match authorize(
        &actor.subject,
        &Action::Write(AdminResource::Credentials),
        target,
    ) {
        Decision::Allow => Ok(()),
        Decision::Deny(_) => Err(KeyStorageError::Forbidden),
    }
}
