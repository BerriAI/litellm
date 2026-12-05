//! Management use cases of integrations (design §8.22.6, §8.11.9): destinations and their
//! operations, the exports, the logging policies and the plugin consents.
//!
//! Every use case builds the authorization target from the stored rows and never from the
//! request. A row the caller cannot read is `NotFound`, exactly like one that does not exist, so
//! an id never tells another tenant that it exists. A caller that can read a row but may not
//! write it gets `Forbidden`. Nothing in an error carries more than a fixed code and the
//! writer's own field path.

use std::sync::Arc;

use futures_util::future::BoxFuture;
use litellm_domain::authz::{
    Action, AdminResource, Decision, DenyReason, Role, RoleScope, Target, authorize,
};
use litellm_domain::ids::{CredentialId, EventId, IntegrationId, OrgId};
use litellm_domain::integrations::binding::scope_owner;
use litellm_domain::integrations::consent::{ConsentTarget, DataCategory};
use litellm_domain::integrations::policy::{ContentMode, LoggingPolicy, validate};
use litellm_domain::integrations::{
    DeliveryMode, EventKind, IntegrationFamily, IntegrationKind, IntegrationScope,
};
use litellm_domain::license::feature::FeatureId;
use litellm_ports::clock::{Clock, IdGen};
use litellm_ports::idempotency::IdempotencyKey;
use litellm_ports::integration::{
    ConfigSchemas, Consent, CreateOutcome, CursorError, CursorRepo, DeliveryEntitlement, DlqEntry,
    DlqRepo, ExportCursor, ExportRun, IntegrationAdminRepo, IntegrationRecord, IntegrationRepo,
    IntegrationStatus, PolicyRef, RepoError, ScopeRef, Visibility,
};
use litellm_ports::tenancy::{Actor, AuditEntry};
use serde_json::{Map, Value, json};
use sha2::{Digest, Sha256};
use ulid::Ulid;

use super::config::{
    ConfigActor, ConfigValidator, ConnectionTester, IntegrationConfigError, TestSendError,
    TestSendServices, TestSummary,
};
use super::delivery::{DeliveryWorker, ReplayError, ReplayOutcome};
use super::entitlement::{permits, scope_key};
use super::secret_opener::{IntegrationSecrets, SecretOpenError};
use crate::admin::tenancy::audit_entry;

const NAME_MAX_CHARS: usize = 128;
const IDEMPOTENCY_KEY_MAX: usize = 255;
const FIELD_MAX_CHARS: usize = 256;
pub const PAGE_DEFAULT: u32 = 50;
pub const PAGE_MAX: u32 = 200;
pub const DLQ_PAGE_MAX: u32 = 500;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InvalidReason {
    Name,
    Kind,
    ScopeNotAllowed,
    Config,
    InlineSecret,
    SecretReference,
    EndpointMissing,
    EndpointRefused,
    HostNotAllowed,
    Credential,
    CredentialOrigin,
    EventKind,
    SuppressInheritedScope,
    IdempotencyKey,
    Policy,
    Categories,
    RewindAhead,
    Limit,
}

impl InvalidReason {
    pub fn code(self) -> &'static str {
        match self {
            InvalidReason::Name => "invalid_name",
            InvalidReason::Kind => "unknown_kind",
            InvalidReason::ScopeNotAllowed => "scope_not_allowed",
            InvalidReason::Config => "invalid_config",
            InvalidReason::InlineSecret => "inline_secret",
            InvalidReason::SecretReference => "secret_reference_not_allowed",
            InvalidReason::EndpointMissing => "endpoint_missing",
            InvalidReason::EndpointRefused => "endpoint_refused",
            InvalidReason::HostNotAllowed => "host_not_allowed",
            InvalidReason::Credential => "credential_unavailable",
            InvalidReason::CredentialOrigin => "credential_origin_not_allowed",
            InvalidReason::EventKind => "unknown_event_kind",
            InvalidReason::SuppressInheritedScope => "suppress_inherited_needs_key_scope",
            InvalidReason::IdempotencyKey => "invalid_idempotency_key",
            InvalidReason::Policy => "invalid_logging_policy",
            InvalidReason::Categories => "invalid_data_categories",
            InvalidReason::RewindAhead => "rewind_ahead_of_cursor",
            InvalidReason::Limit => "invalid_limit",
        }
    }

    pub fn message(self) -> &'static str {
        match self {
            InvalidReason::Name => "the name must be 1 to 128 printable characters",
            InvalidReason::Kind => "the integration kind is not known",
            InvalidReason::ScopeNotAllowed => {
                "this integration kind cannot be created at that scope"
            }
            InvalidReason::Config => "the configuration does not match the kind's schema",
            InvalidReason::InlineSecret => {
                "secrets belong in a credential, not in the configuration"
            }
            InvalidReason::SecretReference => "external secret references are not allowed here",
            InvalidReason::EndpointMissing => "the configuration has no valid endpoint",
            InvalidReason::EndpointRefused => "the endpoint is not allowed",
            InvalidReason::HostNotAllowed => "the endpoint host is not on the platform allow-list",
            InvalidReason::Credential => "the credential is not available to this integration",
            InvalidReason::CredentialOrigin => {
                "the endpoint is not an allowed origin of the credential"
            }
            InvalidReason::EventKind => "the event kind is not known",
            InvalidReason::SuppressInheritedScope => {
                "suppress_inherited applies to key-level integrations only"
            }
            InvalidReason::IdempotencyKey => {
                "the idempotency key must be 1 to 255 visible characters"
            }
            InvalidReason::Policy => "the logging policy is not valid",
            InvalidReason::Categories => "the data categories are not valid",
            InvalidReason::RewindAhead => "the target is ahead of the cursor",
            InvalidReason::Limit => "the page size is outside the allowed range",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ConflictReason {
    NameTaken,
    Changed,
    RewindBeyondRetention,
    NoDriver,
    NotScheduled,
    ExportRunning,
}

impl ConflictReason {
    pub fn code(self) -> &'static str {
        match self {
            ConflictReason::NameTaken => "name_taken",
            ConflictReason::Changed => "changed_concurrently",
            ConflictReason::RewindBeyondRetention => "rewind_beyond_retention",
            ConflictReason::NoDriver => "no_driver",
            ConflictReason::NotScheduled => "not_scheduled",
            ConflictReason::ExportRunning => "export_running",
        }
    }

    pub fn message(self) -> &'static str {
        match self {
            ConflictReason::NameTaken => "an integration with this name already exists",
            ConflictReason::Changed => "the integration changed while the request was handled",
            ConflictReason::RewindBeyondRetention => {
                "the target is older than the retained event log"
            }
            ConflictReason::NoDriver => "no driver serves this integration",
            ConflictReason::NotScheduled => "this integration is not a scheduled export",
            ConflictReason::ExportRunning => "an export of this integration is running",
        }
    }
}

/// Why a management call failed. Every variant maps to one fixed public code and message.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum AdminError {
    #[error("not found")]
    NotFound,
    #[error("forbidden")]
    Forbidden,
    #[error("license required")]
    LicenseRequired(FeatureId),
    #[error("invalid request")]
    Invalid {
        field: String,
        reason: InvalidReason,
    },
    #[error("conflict")]
    Conflict(ConflictReason),
    #[error("a version is required")]
    VersionRequired,
    #[error("version mismatch")]
    VersionMismatch,
    #[error("idempotency key mismatch")]
    IdempotencyMismatch,
    #[error("the destination did not take the event")]
    DestinationRejected,
    #[error("unavailable")]
    Unavailable,
}

fn invalid(field: &str, reason: InvalidReason) -> AdminError {
    AdminError::Invalid {
        field: field.chars().take(FIELD_MAX_CHARS).collect(),
        reason,
    }
}

fn store_failure(error: RepoError) -> AdminError {
    match error {
        RepoError::NotFound => AdminError::NotFound,
        RepoError::Conflict => AdminError::Conflict(ConflictReason::Changed),
        RepoError::SecretInConfig { path } => invalid(&path, InvalidReason::InlineSecret),
        RepoError::IdempotencyMismatch => AdminError::IdempotencyMismatch,
        RepoError::Db(detail) => {
            tracing::warn!(event = "integration_admin_store_failed", %detail);
            AdminError::Unavailable
        }
    }
}

fn cursor_failure(error: CursorError) -> AdminError {
    match error {
        CursorError::NotFound => AdminError::NotFound,
        CursorError::BeforeRetention { .. } => {
            AdminError::Conflict(ConflictReason::RewindBeyondRetention)
        }
        CursorError::AheadOfCursor => invalid("to_seq", InvalidReason::RewindAhead),
        CursorError::LeaseLost | CursorError::Db(_) => AdminError::Unavailable,
    }
}

/// Sends a parked event to its destination once; the delivery worker implements it.
pub trait DeadLetterReplay: Send + Sync {
    fn replay(
        &self,
        integration: IntegrationId,
        seq: u64,
    ) -> BoxFuture<'_, Result<ReplayOutcome, ReplayError>>;
}

impl<E, C, D, R> DeadLetterReplay for DeliveryWorker<E, C, D, R>
where
    E: litellm_ports::integration::EventLogRepo + 'static,
    C: CursorRepo + 'static,
    D: DlqRepo + 'static,
    R: IntegrationRepo + 'static,
{
    fn replay(
        &self,
        integration: IntegrationId,
        seq: u64,
    ) -> BoxFuture<'_, Result<ReplayOutcome, ReplayError>> {
        Box::pin(DeliveryWorker::replay(self, integration, seq))
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum ExportRunError {
    #[error("the integration is not a scheduled export")]
    NotScheduled,
    #[error("an export is running")]
    Running,
    #[error("the export store is unavailable")]
    Unavailable,
}

/// Starts the export of one scheduled integration now; the export job implements it.
pub trait ExportRunner: Send + Sync {
    fn run_now(&self, integration: IntegrationId) -> BoxFuture<'_, Result<(), ExportRunError>>;
}

pub struct AdminServices {
    pub validator: ConfigValidator,
    pub schemas: Arc<dyn ConfigSchemas>,
    pub secrets: Arc<dyn IntegrationSecrets>,
    pub entitlement: Arc<dyn DeliveryEntitlement>,
    pub replay: Arc<dyn DeadLetterReplay>,
    pub exports: Arc<dyn ExportRunner>,
    pub clock: Arc<dyn Clock>,
    pub ids: Arc<dyn IdGen>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct NewIntegration {
    pub scope: ScopeRef,
    pub kind: String,
    pub name: String,
    pub config: Value,
    pub credential_id: Option<CredentialId>,
    pub event_kinds: Vec<String>,
    pub suppress_inherited: bool,
    pub content: ContentMode,
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct IntegrationPatch {
    pub name: Option<String>,
    pub config: Option<Value>,
    pub credential_id: Option<Option<CredentialId>>,
    pub event_kinds: Option<Vec<String>>,
    pub suppress_inherited: Option<bool>,
    pub content: Option<ContentMode>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Created {
    pub record: IntegrationRecord,
    pub replayed: bool,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Page<T, C> {
    pub items: Vec<T>,
    pub next: Option<C>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct KindInfo {
    pub id: &'static str,
    pub aliases: &'static [&'static str],
    pub family: &'static str,
    pub delivery: &'static str,
    pub feature: Option<&'static str>,
    pub schema: Option<Value>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct DeadLetterView {
    pub seq: u64,
    pub entry: DlqEntry,
}

fn family_name(family: IntegrationFamily) -> &'static str {
    match family {
        IntegrationFamily::Tracing => "tracing",
        IntegrationFamily::Logs => "logs",
        IntegrationFamily::Sinks => "sinks",
        IntegrationFamily::Metrics => "metrics",
        IntegrationFamily::Finops => "finops",
    }
}

fn delivery_name(mode: DeliveryMode) -> &'static str {
    match mode {
        DeliveryMode::Event => "event",
        DeliveryMode::Scheduled => "scheduled",
    }
}

fn target_of(scope: &IntegrationScope) -> Target {
    match *scope {
        IntegrationScope::Global => Target::default(),
        IntegrationScope::Org(org) => Target {
            org: Some(org),
            ..Target::default()
        },
        IntegrationScope::Team { org, team } => Target {
            org: Some(org),
            team: Some(team),
            ..Target::default()
        },
        IntegrationScope::Key { org, team, key } => Target {
            org: Some(org),
            team: Some(team),
            key: Some(key),
            ..Target::default()
        },
    }
}

fn org_target(org: OrgId) -> Target {
    Target {
        org: Some(org),
        ..Target::default()
    }
}

fn readable(actor: &Actor, target: &Target) -> Result<(), AdminError> {
    match authorize(
        &actor.subject,
        &Action::Read(AdminResource::Integrations),
        target,
    ) {
        Decision::Allow => Ok(()),
        Decision::Deny(DenyReason::MissingKeyScope(_) | DenyReason::ClaimNotSelf) => {
            Err(AdminError::Forbidden)
        }
        Decision::Deny(DenyReason::NotPermitted) => Err(AdminError::NotFound),
    }
}

fn writable(actor: &Actor, target: &Target) -> Result<(), AdminError> {
    match authorize(
        &actor.subject,
        &Action::Write(AdminResource::Integrations),
        target,
    ) {
        Decision::Allow => Ok(()),
        Decision::Deny(_) => Err(AdminError::Forbidden),
    }
}

/// Visible, then writable: the order that keeps another tenant's rows at `NotFound`.
fn manageable(actor: &Actor, target: &Target) -> Result<(), AdminError> {
    readable(actor, target)?;
    writable(actor, target)
}

fn visibility(actor: &Actor) -> Visibility {
    actor
        .subject
        .grants
        .iter()
        .fold(Visibility::default(), |mut visible, grant| {
            match grant.scope {
                RoleScope::Platform => visible.platform = true,
                RoleScope::Org(org) => visible.orgs.push(org),
                RoleScope::Team(team) => visible.teams.push(team),
                RoleScope::Project(_) => {}
            }
            visible
        })
}

fn config_actor(actor: &Actor, scope: &IntegrationScope) -> Result<ConfigActor, AdminError> {
    let platform = actor
        .subject
        .grants
        .iter()
        .any(|grant| grant.role == Role::PlatformAdmin && grant.scope == RoleScope::Platform);
    match (platform, scope_owner(scope)) {
        (true, _) => Ok(ConfigActor::PlatformAdmin),
        (false, Some(org)) => Ok(ConfigActor::OrgAdmin(org)),
        (false, None) => Err(AdminError::Forbidden),
    }
}

fn valid_name(name: &str) -> Result<String, AdminError> {
    let name = name.trim();
    let printable = !name.chars().any(char::is_control);
    if name.is_empty() || name.chars().count() > NAME_MAX_CHARS || !printable {
        return Err(invalid("name", InvalidReason::Name));
    }
    Ok(name.to_owned())
}

fn event_kinds(names: &[String]) -> Result<Vec<EventKind>, AdminError> {
    let mut kinds = names
        .iter()
        .map(|name| {
            name.parse::<EventKind>()
                .map_err(|_| invalid("event_kinds", InvalidReason::EventKind))
        })
        .collect::<Result<Vec<_>, _>>()?;
    kinds.sort();
    kinds.dedup();
    Ok(kinds)
}

pub(crate) fn canonical(value: &Value) -> Value {
    match value {
        Value::Object(map) => {
            let sorted: std::collections::BTreeMap<_, _> = map
                .iter()
                .map(|(key, inner)| (key.clone(), canonical(inner)))
                .collect();
            Value::Object(sorted.into_iter().collect::<Map<_, _>>())
        }
        Value::Array(items) => Value::Array(items.iter().map(canonical).collect()),
        other => other.clone(),
    }
}

fn scope_json(scope: &ScopeRef) -> Value {
    match scope {
        ScopeRef::Global => json!({ "type": "global" }),
        ScopeRef::Org(org) => json!({ "type": "org", "org_id": org.to_string() }),
        ScopeRef::Team(team) => json!({ "type": "team", "team_id": team.to_string() }),
        ScopeRef::Key(key) => json!({ "type": "key", "key_id": key.to_string() }),
    }
}

fn request_digest(req: &NewIntegration) -> [u8; 32] {
    let body = canonical(&json!({
        "op": "integration.create",
        "scope": scope_json(&req.scope),
        "kind": req.kind,
        "name": req.name,
        "config": req.config,
        "credential_id": req.credential_id.map(|c| c.to_string()),
        "event_kinds": req.event_kinds,
        "suppress_inherited": req.suppress_inherited,
        "content": req.content,
    }));
    Sha256::digest(body.to_string().as_bytes()).into()
}

fn idempotency(
    actor: &Actor,
    key: Option<&str>,
    req: &NewIntegration,
) -> Result<Option<IdempotencyKey>, AdminError> {
    let Some(key) = key else {
        return Ok(None);
    };
    let visible = key.chars().all(|c| c.is_ascii_graphic());
    if key.is_empty() || key.len() > IDEMPOTENCY_KEY_MAX || !visible {
        return Err(invalid("Idempotency-Key", InvalidReason::IdempotencyKey));
    }
    Ok(Some(IdempotencyKey {
        principal_id: actor.audit_id.clone(),
        key: key.to_owned(),
        request_sha256: request_digest(req),
    }))
}

/// A change an unlicensed destination may still make: it sends less than before. Everything
/// the license gates is a widening, and so is anything this test cannot prove narrower.
fn narrows(old: &IntegrationRecord, new: &IntegrationRecord) -> bool {
    let kinds_narrow = match (old.event_kinds.is_empty(), new.event_kinds.is_empty()) {
        (_, true) => old.event_kinds.is_empty(),
        (true, false) => true,
        (false, false) => new.event_kinds.iter().all(|k| old.event_kinds.contains(k)),
    };
    new.config == old.config
        && new.credential_id == old.credential_id
        && new.suppress_inherited == old.suppress_inherited
        && new.content <= old.content
        && kinds_narrow
        && (!new.enabled || old.enabled)
}

/// The page size of a list: `PAGE_DEFAULT` when none is given, a size outside 1 to `max`
/// refused (never clamped).
fn page_limit(requested: Option<u32>, max: u32) -> Result<u32, AdminError> {
    match requested {
        None => Ok(PAGE_DEFAULT),
        Some(limit) if (1..=max).contains(&limit) => Ok(limit),
        Some(_) => Err(invalid("limit", InvalidReason::Limit)),
    }
}

/// The storage the management use cases run on: destinations, the management reads and writes,
/// cursors and dead letters.
pub trait AdminStore:
    IntegrationRepo + IntegrationAdminRepo + CursorRepo + DlqRepo + Clone + 'static
{
}

impl<T> AdminStore for T where
    T: IntegrationRepo + IntegrationAdminRepo + CursorRepo + DlqRepo + Clone + 'static
{
}

pub struct IntegrationAdmin<S> {
    store: S,
    tester: ConnectionTester<S>,
    svc: AdminServices,
}

impl<S: AdminStore> IntegrationAdmin<S> {
    pub fn new(store: S, svc: AdminServices, test: TestSendServices) -> Self {
        Self {
            tester: ConnectionTester::new(store.clone(), test),
            store,
            svc,
        }
    }

    fn audit(&self, actor: &Actor) -> AuditEntry {
        audit_entry(actor, EventId::new(self.svc.ids.ulid()))
    }

    async fn load(&self, id: IntegrationId) -> Result<IntegrationRecord, AdminError> {
        self.store
            .by_id(id)
            .await
            .map_err(store_failure)?
            .filter(|rec| rec.kind != IntegrationKind::Internal)
            .ok_or(AdminError::NotFound)
    }

    async fn visible_record(
        &self,
        actor: &Actor,
        id: IntegrationId,
    ) -> Result<IntegrationRecord, AdminError> {
        let rec = self.load(id).await?;
        readable(actor, &target_of(&rec.scope))?;
        Ok(rec)
    }

    async fn managed_record(
        &self,
        actor: &Actor,
        id: IntegrationId,
    ) -> Result<IntegrationRecord, AdminError> {
        let rec = self.load(id).await?;
        manageable(actor, &target_of(&rec.scope))?;
        Ok(rec)
    }

    fn gate(&self, kind: IntegrationKind, scope: &IntegrationScope) -> Result<(), AdminError> {
        let key = scope_key(scope);
        let scoped = matches!(
            scope,
            IntegrationScope::Team { .. } | IntegrationScope::Key { .. }
        );
        if scoped
            && !self
                .svc
                .entitlement
                .entitled(FeatureId::ScopedCallbacks, &key)
        {
            return Err(AdminError::LicenseRequired(FeatureId::ScopedCallbacks));
        }
        match kind.feature() {
            Some(feature) if !permits(self.svc.entitlement.as_ref(), kind, &key) => {
                Err(AdminError::LicenseRequired(feature))
            }
            Some(_) | None => Ok(()),
        }
    }

    async fn check_destination(
        &self,
        actor: &Actor,
        rec: &IntegrationRecord,
    ) -> Result<(), AdminError> {
        self.svc
            .validator
            .validate_integration(
                config_actor(actor, &rec.scope)?,
                &rec.scope,
                rec.kind,
                &rec.config,
                rec.credential_id,
            )
            .map_err(config_failure)?;
        self.svc
            .secrets
            .authorize(rec)
            .await
            .map_err(credential_failure)
    }

    pub async fn list(
        &self,
        actor: &Actor,
        after: Option<IntegrationId>,
        limit: Option<u32>,
    ) -> Result<Page<IntegrationRecord, IntegrationId>, AdminError> {
        let limit = page_limit(limit, PAGE_MAX)?;
        let rows = self
            .store
            .page(&visibility(actor), after, limit)
            .await
            .map_err(store_failure)?;
        let next = (rows.len() == usize::try_from(limit).unwrap_or(usize::MAX))
            .then(|| rows.last().map(|rec| rec.id))
            .flatten();
        let items = rows
            .into_iter()
            .filter(|rec| {
                rec.kind != IntegrationKind::Internal
                    && readable(actor, &target_of(&rec.scope)).is_ok()
            })
            .collect();
        Ok(Page { items, next })
    }

    pub async fn get(
        &self,
        actor: &Actor,
        id: IntegrationId,
    ) -> Result<IntegrationRecord, AdminError> {
        self.visible_record(actor, id).await
    }

    pub async fn create(
        &self,
        actor: &Actor,
        req: NewIntegration,
        idempotency_key: Option<&str>,
    ) -> Result<Created, AdminError> {
        let idem = idempotency(actor, idempotency_key, &req)?;
        let name = valid_name(&req.name)?;
        let kind = IntegrationKind::resolve(&req.kind)
            .ok_or_else(|| invalid("kind", InvalidReason::Kind))?;
        if kind == IntegrationKind::Internal {
            return Err(invalid("kind", InvalidReason::Kind));
        }
        let event_kinds = event_kinds(&req.event_kinds)?;
        let scope = self.named_scope(actor, req.scope).await?;
        if !kind.allows_scope(&scope) {
            return Err(invalid("scope", InvalidReason::ScopeNotAllowed));
        }
        if req.suppress_inherited && !matches!(scope, IntegrationScope::Key { .. }) {
            return Err(invalid(
                "suppress_inherited",
                InvalidReason::SuppressInheritedScope,
            ));
        }
        self.gate(kind, &scope)?;
        let rec = IntegrationRecord {
            id: IntegrationId::new(self.svc.ids.ulid()),
            kind,
            scope,
            name,
            enabled: true,
            config: req.config,
            credential_id: req.credential_id,
            event_kinds,
            suppress_inherited: req.suppress_inherited,
            content: req.content,
            version: 1,
            created_by: actor.audit_id.clone(),
        };
        self.check_destination(actor, &rec).await?;
        let outcome = self
            .store
            .create_audited(&self.audit(actor), &rec, idem.as_ref())
            .await
            .map_err(|error| match error {
                RepoError::Conflict => AdminError::Conflict(ConflictReason::NameTaken),
                other => store_failure(other),
            })?;
        match outcome {
            CreateOutcome::Created => Ok(Created {
                record: self.load(rec.id).await?,
                replayed: false,
            }),
            CreateOutcome::Replayed(id) => Ok(Created {
                record: self.visible_record(actor, id).await?,
                replayed: true,
            }),
        }
    }

    async fn named_scope(
        &self,
        actor: &Actor,
        named: ScopeRef,
    ) -> Result<IntegrationScope, AdminError> {
        let scope = self
            .store
            .resolve_scope(named)
            .await
            .map_err(store_failure)?
            .ok_or(AdminError::NotFound)?;
        manageable(actor, &target_of(&scope))?;
        Ok(scope)
    }

    pub async fn update(
        &self,
        actor: &Actor,
        id: IntegrationId,
        expected_version: Option<u64>,
        patch: IntegrationPatch,
    ) -> Result<IntegrationRecord, AdminError> {
        let old = self.managed_record(actor, id).await?;
        let expected = expected_version.ok_or(AdminError::VersionRequired)?;
        if expected != old.version {
            return Err(AdminError::VersionMismatch);
        }
        let new = IntegrationRecord {
            name: match patch.name {
                Some(name) => valid_name(&name)?,
                None => old.name.clone(),
            },
            config: patch.config.unwrap_or_else(|| old.config.clone()),
            credential_id: patch.credential_id.unwrap_or(old.credential_id),
            event_kinds: match patch.event_kinds {
                Some(names) => event_kinds(&names)?,
                None => old.event_kinds.clone(),
            },
            suppress_inherited: patch.suppress_inherited.unwrap_or(old.suppress_inherited),
            content: patch.content.unwrap_or(old.content),
            ..old.clone()
        };
        if new.suppress_inherited && !matches!(new.scope, IntegrationScope::Key { .. }) {
            return Err(invalid(
                "suppress_inherited",
                InvalidReason::SuppressInheritedScope,
            ));
        }
        match self.gate(new.kind, &new.scope) {
            Ok(()) => {}
            Err(denied) if !narrows(&old, &new) => return Err(denied),
            Err(_) => {}
        }
        if new.config != old.config || new.credential_id != old.credential_id {
            self.check_destination(actor, &new).await?;
        }
        self.store
            .update_audited(&self.audit(actor), &new)
            .await
            .map_err(store_failure)?;
        self.load(id).await
    }

    pub async fn delete(&self, actor: &Actor, id: IntegrationId) -> Result<(), AdminError> {
        let rec = self.managed_record(actor, id).await?;
        self.store
            .delete_audited(&self.audit(actor), &rec)
            .await
            .map_err(store_failure)
    }

    pub async fn pause(
        &self,
        actor: &Actor,
        id: IntegrationId,
    ) -> Result<IntegrationRecord, AdminError> {
        let rec = self.managed_record(actor, id).await?;
        self.store
            .set_enabled_audited(&self.audit(actor), &rec, false)
            .await
            .map_err(store_failure)?;
        self.load(id).await
    }

    pub async fn resume(
        &self,
        actor: &Actor,
        id: IntegrationId,
    ) -> Result<IntegrationRecord, AdminError> {
        let rec = self.managed_record(actor, id).await?;
        self.gate(rec.kind, &rec.scope)?;
        self.store
            .set_enabled_audited(&self.audit(actor), &rec, true)
            .await
            .map_err(store_failure)?;
        self.store
            .resume(id, self.svc.clock.now())
            .await
            .map_err(cursor_failure)?;
        self.load(id).await
    }

    pub async fn rewind(
        &self,
        actor: &Actor,
        id: IntegrationId,
        to_seq: u64,
    ) -> Result<(), AdminError> {
        let rec = self.managed_record(actor, id).await?;
        self.store
            .rewind(id, to_seq)
            .await
            .map_err(cursor_failure)?;
        self.store
            .record_audit(&self.audit(actor), "integration.rewind", &rec)
            .await
            .map_err(store_failure)
    }

    pub async fn status(
        &self,
        actor: &Actor,
        id: IntegrationId,
    ) -> Result<IntegrationStatus, AdminError> {
        self.visible_record(actor, id).await?;
        self.store
            .status(id)
            .await
            .map_err(store_failure)?
            .ok_or(AdminError::NotFound)
    }

    pub async fn test(&self, actor: &Actor, id: IntegrationId) -> Result<TestSummary, AdminError> {
        let rec = self.managed_record(actor, id).await?;
        let summary = self
            .tester
            .test_connection(id)
            .await
            .map_err(|error| test_failure(error, &rec))?;
        self.store
            .record_audit(&self.audit(actor), "integration.test", &rec)
            .await
            .map_err(store_failure)?;
        Ok(summary)
    }

    pub async fn dead_letters(
        &self,
        actor: &Actor,
        id: IntegrationId,
        limit: Option<u32>,
    ) -> Result<Vec<DeadLetterView>, AdminError> {
        self.managed_record(actor, id).await?;
        let entries = DlqRepo::list(&self.store, id, page_limit(limit, DLQ_PAGE_MAX)?)
            .await
            .map_err(store_failure)?;
        Ok(entries
            .into_iter()
            .map(|entry| DeadLetterView {
                seq: entry.event.seq,
                entry,
            })
            .collect())
    }

    pub async fn replay_dead_letter(
        &self,
        actor: &Actor,
        id: IntegrationId,
        seq: u64,
    ) -> Result<ReplayOutcome, AdminError> {
        let rec = self.managed_record(actor, id).await?;
        let outcome = self
            .svc
            .replay
            .replay(id, seq)
            .await
            .map_err(|error| replay_failure(error, &rec))?;
        self.store
            .record_audit(&self.audit(actor), "integration.dlq_replay", &rec)
            .await
            .map_err(store_failure)?;
        Ok(outcome)
    }

    pub async fn discard_dead_letter(
        &self,
        actor: &Actor,
        id: IntegrationId,
        seq: u64,
    ) -> Result<(), AdminError> {
        let rec = self.managed_record(actor, id).await?;
        DlqRepo::discard(&self.store, id, seq)
            .await
            .map_err(store_failure)?;
        self.store
            .record_audit(&self.audit(actor), "integration.dlq_discard", &rec)
            .await
            .map_err(store_failure)
    }

    pub fn kinds(&self) -> Vec<KindInfo> {
        IntegrationKind::ALL
            .iter()
            .filter(|kind| **kind != IntegrationKind::Internal)
            .map(|kind| KindInfo {
                id: kind.id(),
                aliases: kind.aliases(),
                family: family_name(kind.family()),
                delivery: delivery_name(kind.delivery()),
                feature: kind.feature().map(|feature| feature.id()),
                schema: self.svc.schemas.schema(*kind),
            })
            .collect()
    }

    pub async fn export_runs(
        &self,
        actor: &Actor,
        after: Option<ExportCursor>,
        limit: Option<u32>,
    ) -> Result<Page<ExportRun, ExportCursor>, AdminError> {
        let limit = page_limit(limit, PAGE_MAX)?;
        let rows = self
            .store
            .export_runs(&visibility(actor), after, limit)
            .await
            .map_err(store_failure)?;
        let next = (rows.len() == usize::try_from(limit).unwrap_or(usize::MAX))
            .then(|| {
                rows.last().map(|(run, _)| ExportCursor {
                    window_start: run.window_start,
                    integration_id: run.integration_id,
                })
            })
            .flatten();
        let items = rows
            .into_iter()
            .filter(|(_, scope)| readable(actor, &target_of(scope)).is_ok())
            .map(|(run, _)| run)
            .collect();
        Ok(Page { items, next })
    }

    pub async fn run_export(&self, actor: &Actor, id: IntegrationId) -> Result<(), AdminError> {
        let rec = self.managed_record(actor, id).await?;
        self.gate(rec.kind, &rec.scope)?;
        self.svc
            .exports
            .run_now(id)
            .await
            .map_err(|error| match error {
                ExportRunError::NotScheduled => AdminError::Conflict(ConflictReason::NotScheduled),
                ExportRunError::Running => AdminError::Conflict(ConflictReason::ExportRunning),
                ExportRunError::Unavailable => AdminError::Unavailable,
            })?;
        self.store
            .record_audit(&self.audit(actor), "integration.export_run", &rec)
            .await
            .map_err(store_failure)
    }

    async fn policy_target(
        &self,
        r: PolicyRef,
    ) -> Result<(Target, litellm_ports::integration::PolicyOwner), AdminError> {
        let owner = self
            .store
            .policy_owner(r)
            .await
            .map_err(store_failure)?
            .ok_or(AdminError::NotFound)?;
        let target = Target {
            org: Some(owner.org),
            team: owner.team,
            key: owner.key,
            ..Target::default()
        };
        Ok((target, owner))
    }

    pub async fn logging_policy(
        &self,
        actor: &Actor,
        r: PolicyRef,
    ) -> Result<Option<LoggingPolicy>, AdminError> {
        let (target, _) = self.policy_target(r).await?;
        readable(actor, &target)?;
        self.store
            .policy(r)
            .await
            .map_err(store_failure)?
            .ok_or(AdminError::NotFound)
    }

    pub async fn put_logging_policy(
        &self,
        actor: &Actor,
        r: PolicyRef,
        policy: Option<LoggingPolicy>,
    ) -> Result<(), AdminError> {
        let (target, owner) = self.policy_target(r).await?;
        manageable(actor, &target)?;
        if let Some(policy) = &policy {
            validate(policy).map_err(|_| invalid("policy", InvalidReason::Policy))?;
        }
        self.store
            .put_policy_audited(&self.audit(actor), r, owner, policy.as_ref())
            .await
            .map_err(store_failure)
    }

    pub async fn consents(&self, actor: &Actor) -> Result<Vec<Consent>, AdminError> {
        let rows = self
            .store
            .consents(&visibility(actor))
            .await
            .map_err(store_failure)?;
        Ok(rows
            .into_iter()
            .filter(|consent| readable(actor, &org_target(consent.org)).is_ok())
            .collect())
    }

    async fn consent_org(&self, actor: &Actor, org: OrgId) -> Result<(), AdminError> {
        self.store
            .resolve_scope(ScopeRef::Org(org))
            .await
            .map_err(store_failure)?
            .ok_or(AdminError::NotFound)?;
        manageable(actor, &org_target(org))
    }

    pub async fn put_consent(
        &self,
        actor: &Actor,
        org: OrgId,
        kind: ConsentTarget,
        target_id: Ulid,
        categories: &[String],
    ) -> Result<Consent, AdminError> {
        self.consent_org(actor, org).await?;
        let mut parsed = categories
            .iter()
            .map(|name| {
                name.parse::<DataCategory>()
                    .map_err(|_| invalid("data_categories", InvalidReason::Categories))
            })
            .collect::<Result<Vec<_>, _>>()?;
        parsed.sort();
        parsed.dedup();
        if parsed.is_empty() {
            return Err(invalid("data_categories", InvalidReason::Categories));
        }
        let facts = self
            .store
            .consent_target(kind, target_id)
            .await
            .map_err(store_failure)?;
        if !facts.is_some_and(|facts| facts.platform_level) {
            return Err(AdminError::NotFound);
        }
        let consent = Consent {
            org,
            target_kind: kind,
            target_id,
            data_categories: parsed,
            consented_at: self.svc.clock.now(),
            consented_by: actor.audit_id.clone(),
        };
        self.store
            .put_consent_audited(&self.audit(actor), &consent)
            .await
            .map_err(store_failure)?;
        Ok(consent)
    }

    pub async fn delete_consent(
        &self,
        actor: &Actor,
        org: OrgId,
        kind: ConsentTarget,
        target_id: Ulid,
    ) -> Result<(), AdminError> {
        self.consent_org(actor, org).await?;
        self.store
            .delete_consent_audited(&self.audit(actor), org, kind, target_id)
            .await
            .map_err(store_failure)
    }
}

fn config_failure(error: IntegrationConfigError) -> AdminError {
    match error {
        IntegrationConfigError::Forbidden => AdminError::Forbidden,
        IntegrationConfigError::InvalidField { path } => invalid(&path, InvalidReason::Config),
        IntegrationConfigError::InlineSecret { path } => {
            invalid(&path, InvalidReason::InlineSecret)
        }
        IntegrationConfigError::ReferenceNotAllowed => {
            invalid("config", InvalidReason::SecretReference)
        }
        IntegrationConfigError::EndpointMissing => {
            invalid("endpoint", InvalidReason::EndpointMissing)
        }
        IntegrationConfigError::UrlRefused => invalid("endpoint", InvalidReason::EndpointRefused),
        IntegrationConfigError::HostNotAllowed => {
            invalid("endpoint", InvalidReason::HostNotAllowed)
        }
    }
}

fn credential_failure(error: SecretOpenError) -> AdminError {
    match error {
        SecretOpenError::OriginNotAllowed => {
            invalid("credential_id", InvalidReason::CredentialOrigin)
        }
        SecretOpenError::Unavailable => AdminError::Unavailable,
        SecretOpenError::NotFound
        | SecretOpenError::Invalid
        | SecretOpenError::ReferenceNotAllowed => {
            invalid("credential_id", InvalidReason::Credential)
        }
    }
}

fn feature_of(rec: &IntegrationRecord) -> Option<FeatureId> {
    rec.kind.feature()
}

fn test_failure(error: TestSendError, rec: &IntegrationRecord) -> AdminError {
    match error {
        TestSendError::NotFound => AdminError::NotFound,
        TestSendError::Unlicensed => {
            feature_of(rec).map_or(AdminError::Forbidden, AdminError::LicenseRequired)
        }
        TestSendError::NoDriver => AdminError::Conflict(ConflictReason::NoDriver),
        TestSendError::EndpointMissing => invalid("endpoint", InvalidReason::EndpointMissing),
        TestSendError::CredentialUnusable => invalid("credential_id", InvalidReason::Credential),
        TestSendError::CredentialOrigin => {
            invalid("credential_id", InvalidReason::CredentialOrigin)
        }
        TestSendError::DestinationRefused => invalid("endpoint", InvalidReason::EndpointRefused),
        TestSendError::SecretBackend | TestSendError::Unavailable => AdminError::Unavailable,
    }
}

fn replay_failure(error: ReplayError, rec: &IntegrationRecord) -> AdminError {
    match error {
        ReplayError::NotFound => AdminError::NotFound,
        ReplayError::NoDriver => AdminError::Conflict(ConflictReason::NoDriver),
        ReplayError::Unlicensed => {
            feature_of(rec).map_or(AdminError::Forbidden, AdminError::LicenseRequired)
        }
        ReplayError::Delivery(_) => AdminError::DestinationRejected,
        ReplayError::Unavailable => AdminError::Unavailable,
    }
}
