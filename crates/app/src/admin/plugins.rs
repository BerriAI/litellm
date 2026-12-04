//! Plugin instance configuration (design §6.2, §8.6, §8.11.4): a gateway-wide plugin is the
//! platform's, an organization's private plugin is its administrator's.
//!
//! Parameters are plain configuration: a secret is never a parameter. A plugin that needs one
//! names a credential of its own owner, and a write that puts a secret-shaped member into the
//! parameters is refused. What is stored is redacted again on every read.

use litellm_domain::admin::{VisibleScope, visible_scope};
use litellm_domain::authz::{Action, AdminResource, Decision, Target, authorize};
use litellm_domain::ids::{CredentialId, EventId, OrgId, PluginId};
use litellm_ports::clock::IdGen;
use litellm_ports::idempotency::{IdemOutcome, IdempotencyKey, IdempotencyLedger};
use litellm_ports::plugin::{PluginAdminRepo, PluginStoreError, PluginVisibility};
pub use litellm_ports::plugin::{PluginDraft, PluginRow};
use litellm_ports::tenancy::Actor;
use serde_json::{Map, Value, json};

use super::failure::{AdminFailure, FieldError};
use super::idempotent::{principal_id, request_digest};
use super::tenancy::audit_entry;

const KIND_MAX: usize = 64;
const REDACTED: &str = "***";

/// What a create answered.
#[derive(Debug, Clone, PartialEq)]
pub enum Created {
    New(PluginRow),
    /// The same request already ran: what it answered.
    Replay(Value),
}

/// The fields of a plugin a PATCH changes; the kind and the owner never change.
#[derive(Debug, Clone, Default)]
pub struct PluginPatch {
    pub enabled: Option<bool>,
    pub position: Option<u32>,
    pub params: Option<Value>,
    pub credential: Option<Option<CredentialId>>,
}

/// Whether a parameter name is shaped like a secret.
pub fn is_secret_name(name: &str) -> bool {
    let name = name.to_ascii_lowercase().replace('-', "_");
    [
        "secret",
        "password",
        "passphrase",
        "private_key",
        "api_key",
        "apikey",
    ]
    .iter()
    .any(|part| name.contains(part))
        || name == "authorization"
        || name == "bearer"
        || name == "token"
        || name.ends_with("_token")
}

/// The path of the first secret-shaped member of `params`, if any.
fn secret_member(params: &Value, at: &str) -> Option<String> {
    match params {
        Value::Object(map) => map.iter().find_map(|(name, value)| {
            let here = format!("{at}.{name}");
            if is_secret_name(name) {
                Some(here)
            } else {
                secret_member(value, &here)
            }
        }),
        Value::Array(items) => items
            .iter()
            .enumerate()
            .find_map(|(i, item)| secret_member(item, &format!("{at}[{i}]"))),
        _ => None,
    }
}

/// `params` with the value of every secret-shaped member replaced.
pub fn redacted(params: &Value) -> Value {
    match params {
        Value::Object(map) => Value::Object(
            map.iter()
                .map(|(name, value)| {
                    let shown = if is_secret_name(name) {
                        Value::String(REDACTED.to_owned())
                    } else {
                        redacted(value)
                    };
                    (name.clone(), shown)
                })
                .collect::<Map<String, Value>>(),
        ),
        Value::Array(items) => Value::Array(items.iter().map(redacted).collect()),
        other => other.clone(),
    }
}

/// A plugin as the API shows it.
pub fn plugin_json(row: &PluginRow) -> Value {
    let d = &row.draft;
    json!({
        "id": row.id,
        "owner_org": d.owner_org,
        "kind": d.kind,
        "enabled": d.enabled,
        "position": d.position,
        "params": redacted(&d.params),
        "credential_id": d.credential,
        "version": row.version,
    })
}

fn field(path: &str, reason: &str) -> AdminFailure {
    AdminFailure::Validation {
        fields: vec![FieldError {
            path: path.to_owned(),
            reason: reason.to_owned(),
        }],
    }
}

fn store_failure(error: PluginStoreError) -> AdminFailure {
    match error {
        PluginStoreError::NotFound => AdminFailure::NotFound,
        PluginStoreError::Conflict => AdminFailure::VersionConflict,
        PluginStoreError::Invalid => field("position", "a value the store refuses"),
        PluginStoreError::Db(detail) => {
            tracing::error!(%detail, "a plugin read or write failed");
            AdminFailure::Persistence
        }
    }
}

fn at(org: Option<OrgId>) -> Target {
    Target {
        org,
        ..Target::default()
    }
}

fn allowed(actor: &Actor, action: Action, org: Option<OrgId>) -> bool {
    matches!(
        authorize(&actor.subject, &action, &at(org)),
        Decision::Allow
    )
}

fn valid_kind(kind: &str) -> bool {
    let mut chars = kind.chars();
    kind.len() <= KIND_MAX
        && chars.next().is_some_and(|c| c.is_ascii_lowercase())
        && chars.all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '_')
}

/// The management use cases of plugin instances.
pub struct PluginsAdmin<R, I, G> {
    repo: R,
    idempotency: I,
    ids: G,
}

impl<R, I, G> PluginsAdmin<R, I, G>
where
    R: PluginAdminRepo,
    I: IdempotencyLedger,
    G: IdGen,
{
    pub fn new(repo: R, idempotency: I, ids: G) -> Self {
        Self {
            repo,
            idempotency,
            ids,
        }
    }

    async fn check(&self, draft: &PluginDraft) -> Result<(), AdminFailure> {
        if !valid_kind(&draft.kind) {
            return Err(field(
                "kind",
                "lowercase letters, digits and `_`, starting with a letter, at most 64 bytes",
            ));
        }
        if !draft.params.is_object() {
            return Err(field("params", "must be a JSON object"));
        }
        if let Some(path) = secret_member(&draft.params, "params") {
            return Err(field(
                &path,
                "a secret is not a parameter: attach a credential instead",
            ));
        }
        if let Some(credential) = draft.credential {
            match self
                .repo
                .credential_owner(credential)
                .await
                .map_err(store_failure)?
            {
                Some(owner) if owner == draft.owner_org => {}
                _ => {
                    return Err(field(
                        "credential_id",
                        "the credential does not exist or belongs to another owner",
                    ));
                }
            }
        }
        Ok(())
    }

    fn write_denied(actor: &Actor) -> AdminFailure {
        if allowed(actor, Action::Write(AdminResource::Plugins), None) {
            AdminFailure::NotFound
        } else {
            AdminFailure::Forbidden
        }
    }

    async fn load_for_write(&self, actor: &Actor, id: PluginId) -> Result<PluginRow, AdminFailure> {
        let row = match self.repo.get(id).await {
            Ok(row) => row,
            Err(PluginStoreError::NotFound) => return Err(Self::write_denied(actor)),
            Err(other) => return Err(store_failure(other)),
        };
        if allowed(
            actor,
            Action::Write(AdminResource::Plugins),
            row.draft.owner_org,
        ) {
            Ok(row)
        } else {
            Err(AdminFailure::Forbidden)
        }
    }

    /// The plugin `id`, if the caller may read it; a missing one and one the caller cannot see
    /// are the same `NotFound` (D3).
    pub async fn get(&self, actor: &Actor, id: PluginId) -> Result<PluginRow, AdminFailure> {
        let row = self.repo.get(id).await.map_err(store_failure)?;
        if allowed(
            actor,
            Action::Read(AdminResource::Plugins),
            row.draft.owner_org,
        ) {
            Ok(row)
        } else {
            Err(AdminFailure::NotFound)
        }
    }

    pub async fn list(
        &self,
        actor: &Actor,
        after: Option<PluginId>,
        limit: u32,
    ) -> Result<Vec<PluginRow>, AdminFailure> {
        let visible = match visible_scope(&actor.subject, AdminResource::Plugins) {
            VisibleScope::Platform => PluginVisibility::All,
            VisibleScope::Orgs(orgs) => PluginVisibility::Orgs(orgs.into_iter().collect()),
            VisibleScope::Scoped { orgs, .. } if !orgs.is_empty() => {
                PluginVisibility::Orgs(orgs.into_iter().collect())
            }
            _ => return Err(AdminFailure::Forbidden),
        };
        self.repo
            .list(&visible, after, limit)
            .await
            .map_err(store_failure)
    }

    pub async fn create(
        &self,
        actor: &Actor,
        idem_key: &str,
        draft: PluginDraft,
    ) -> Result<Created, AdminFailure> {
        if !allowed(
            actor,
            Action::Write(AdminResource::Plugins),
            draft.owner_org,
        ) {
            return Err(AdminFailure::Forbidden);
        }
        self.check(&draft).await?;
        let record = IdempotencyKey {
            principal_id: principal_id(actor),
            key: idem_key.to_owned(),
            request_sha256: request_digest(
                "plugins-create",
                None,
                &json!({
                    "owner_org": draft.owner_org,
                    "kind": draft.kind,
                    "enabled": draft.enabled,
                    "position": draft.position,
                    "params": draft.params,
                    "credential_id": draft.credential,
                }),
            ),
        };
        match self.idempotency.begin(&record).await {
            Err(error) => {
                tracing::error!(%error, "the idempotency claim of a plugin create failed");
                return Err(AdminFailure::Persistence);
            }
            Ok(IdemOutcome::Fresh) => {}
            Ok(IdemOutcome::Mismatch) => return Err(AdminFailure::IdempotencyMismatch),
            Ok(IdemOutcome::Replay { status: 0, .. }) => {
                return Err(AdminFailure::IdempotencyInProgress);
            }
            Ok(IdemOutcome::Replay {
                body: Some(body), ..
            }) => return Ok(Created::Replay(body)),
            Ok(IdemOutcome::Replay { body: None, .. }) => return Err(AdminFailure::Persistence),
        }
        let id = PluginId::new(self.ids.ulid());
        let audit = audit_entry(actor, EventId::new(self.ids.ulid()));
        match self.repo.create(&audit, id, &draft).await {
            Ok(row) => {
                if let Err(error) = self
                    .idempotency
                    .complete(&record, 201, &plugin_json(&row))
                    .await
                {
                    tracing::error!(%error, "the idempotency record of a plugin create was not completed");
                }
                Ok(Created::New(row))
            }
            Err(error) => {
                if let Err(release) = self.idempotency.abandon(&record).await {
                    tracing::error!(error = %release, "an idempotency record could not be released");
                }
                Err(store_failure(error))
            }
        }
    }

    pub async fn update(
        &self,
        actor: &Actor,
        id: PluginId,
        expected_version: u64,
        patch: PluginPatch,
    ) -> Result<PluginRow, AdminFailure> {
        let current = self.load_for_write(actor, id).await?;
        if current.version != expected_version {
            return Err(AdminFailure::VersionConflict);
        }
        let mut draft = current.draft;
        if let Some(enabled) = patch.enabled {
            draft.enabled = enabled;
        }
        if let Some(position) = patch.position {
            draft.position = position;
        }
        if let Some(params) = patch.params {
            draft.params = params;
        }
        if let Some(credential) = patch.credential {
            draft.credential = credential;
        }
        self.check(&draft).await?;
        let audit = audit_entry(actor, EventId::new(self.ids.ulid()));
        self.repo
            .update(&audit, id, expected_version, &draft)
            .await
            .map_err(store_failure)
    }

    pub async fn delete(
        &self,
        actor: &Actor,
        id: PluginId,
        expected_version: Option<u64>,
    ) -> Result<(), AdminFailure> {
        let current = self.load_for_write(actor, id).await?;
        let audit = audit_entry(actor, EventId::new(self.ids.ulid()));
        self.repo
            .delete(&audit, id, expected_version.unwrap_or(current.version))
            .await
            .map_err(store_failure)
    }
}

/// What the HTTP layer needs from the plugin use cases.
pub trait PluginFlows: Send + Sync + 'static {
    fn list(
        &self,
        actor: &Actor,
        after: Option<PluginId>,
        limit: u32,
    ) -> impl std::future::Future<Output = Result<Vec<PluginRow>, AdminFailure>> + Send;

    fn get(
        &self,
        actor: &Actor,
        id: PluginId,
    ) -> impl std::future::Future<Output = Result<PluginRow, AdminFailure>> + Send;

    fn create(
        &self,
        actor: &Actor,
        idem_key: &str,
        draft: PluginDraft,
    ) -> impl std::future::Future<Output = Result<Created, AdminFailure>> + Send;

    fn update(
        &self,
        actor: &Actor,
        id: PluginId,
        expected_version: u64,
        patch: PluginPatch,
    ) -> impl std::future::Future<Output = Result<PluginRow, AdminFailure>> + Send;

    fn delete(
        &self,
        actor: &Actor,
        id: PluginId,
        expected_version: Option<u64>,
    ) -> impl std::future::Future<Output = Result<(), AdminFailure>> + Send;
}

impl<R, I, G> PluginFlows for PluginsAdmin<R, I, G>
where
    R: PluginAdminRepo + 'static,
    I: IdempotencyLedger + 'static,
    G: IdGen + 'static,
{
    async fn list(
        &self,
        actor: &Actor,
        after: Option<PluginId>,
        limit: u32,
    ) -> Result<Vec<PluginRow>, AdminFailure> {
        PluginsAdmin::list(self, actor, after, limit).await
    }

    async fn get(&self, actor: &Actor, id: PluginId) -> Result<PluginRow, AdminFailure> {
        PluginsAdmin::get(self, actor, id).await
    }

    async fn create(
        &self,
        actor: &Actor,
        idem_key: &str,
        draft: PluginDraft,
    ) -> Result<Created, AdminFailure> {
        PluginsAdmin::create(self, actor, idem_key, draft).await
    }

    async fn update(
        &self,
        actor: &Actor,
        id: PluginId,
        expected_version: u64,
        patch: PluginPatch,
    ) -> Result<PluginRow, AdminFailure> {
        PluginsAdmin::update(self, actor, id, expected_version, patch).await
    }

    async fn delete(
        &self,
        actor: &Actor,
        id: PluginId,
        expected_version: Option<u64>,
    ) -> Result<(), AdminFailure> {
        PluginsAdmin::delete(self, actor, id, expected_version).await
    }
}
