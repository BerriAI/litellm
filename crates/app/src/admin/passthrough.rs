//! Management of the passthrough registry (design §8.11.4, §8.18.9): who may write which
//! endpoint, and everything an endpoint must satisfy before it is stored.
//!
//! A gateway-wide endpoint is the platform's: it is authorized against a target without an
//! organization, which no organization role reaches. An organization's endpoint requires
//! authentication, may only send to addresses the platform policy lets an organization reach, and
//! may only inject a credential of that organization.

use std::sync::Arc;

use litellm_domain::admin::{VisibleScope, visible_scope};
use litellm_domain::authz::{Action, AdminResource, Decision, Target, authorize};
use litellm_domain::ids::{CredentialId, EventId, OrgId, PassthroughEndpointId};
pub use litellm_domain::passthrough::route::HttpMethod;
use litellm_domain::passthrough::route::{PassthroughRoute, RouteError, warnings, with_registry};
use litellm_ports::clock::IdGen;
use litellm_ports::idempotency::{IdemOutcome, IdempotencyKey, IdempotencyLedger};
pub use litellm_ports::passthrough::{EndpointAuth, EndpointDraft, EndpointRow};
use litellm_ports::passthrough::{EndpointVisibility, PassthroughAdminRepo, PassthroughStoreError};
use litellm_ports::tenancy::Actor;
use rust_decimal::Decimal;
use serde_json::{Value, json};
use url::Url;

use super::failure::{AdminFailure, FieldError};
use super::idempotent::{principal_id, request_digest};
use super::tenancy::audit_entry;
use crate::passthrough::{ConfigError, validate};

/// Paths below these prefixes belong to the gateway's own surfaces; an endpoint never takes them.
const RESERVED_PREFIXES: [&str; 5] = ["/admin", "/auth", "/ui", "/scim", "/onboarding"];

/// Whether the platform lets an outbound request reach `url` (the `UrlPolicy` of the scope).
pub type TargetCheck = Arc<dyn Fn(&Url) -> bool + Send + Sync>;

/// What a create answered.
#[derive(Debug, Clone, PartialEq)]
pub enum Created {
    New(Box<EndpointRow>),
    /// The same request already ran: what it answered.
    Replay(Value),
}

/// The fields of an endpoint a PATCH changes; `None` leaves a field alone, the inner `None` of a
/// nullable field clears it. The owner never changes.
#[derive(Debug, Clone, Default)]
pub struct EndpointPatch {
    pub path: Option<String>,
    pub target: Option<String>,
    pub credential: Option<Option<CredentialId>>,
    pub auth: Option<EndpointAuth>,
    pub cost_per_request: Option<Decimal>,
    pub max_cost_per_request: Option<Option<Decimal>>,
    pub usage_parser: Option<Option<Value>>,
    pub body_limit_bytes: Option<Option<u64>>,
    pub allow_streaming: Option<bool>,
    pub methods: Option<Vec<HttpMethod>>,
    pub include_subpath: Option<bool>,
    pub allowed_headers: Option<Vec<String>>,
}

impl EndpointPatch {
    fn apply(self, mut draft: EndpointDraft) -> EndpointDraft {
        if let Some(path) = self.path {
            draft.path = path;
        }
        if let Some(target) = self.target {
            draft.target = target;
        }
        if let Some(credential) = self.credential {
            draft.credential = credential;
        }
        if let Some(auth) = self.auth {
            draft.auth = auth;
        }
        if let Some(cost) = self.cost_per_request {
            draft.cost_per_request = cost;
        }
        if let Some(max) = self.max_cost_per_request {
            draft.max_cost_per_request = max;
        }
        if let Some(parser) = self.usage_parser {
            draft.usage_parser = parser;
        }
        if let Some(limit) = self.body_limit_bytes {
            draft.body_limit_bytes = limit;
        }
        if let Some(streaming) = self.allow_streaming {
            draft.allow_streaming = streaming;
        }
        if let Some(methods) = self.methods {
            draft.methods = methods;
        }
        if let Some(sub) = self.include_subpath {
            draft.include_subpath = sub;
        }
        if let Some(headers) = self.allowed_headers {
            draft.allowed_headers = headers;
        }
        draft
    }
}

/// An endpoint as the API shows it.
pub fn endpoint_json(row: &EndpointRow) -> Value {
    let d = &row.draft;
    json!({
        "id": row.id,
        "org_id": d.org,
        "path": d.path,
        "target": d.target,
        "credential_id": d.credential,
        "auth": d.auth.name(),
        "cost_per_request": d.cost_per_request.to_string(),
        "max_cost_per_request": d.max_cost_per_request.map(|m| m.to_string()),
        "usage_parser": d.usage_parser,
        "body_limit_bytes": d.body_limit_bytes,
        "allow_streaming": d.allow_streaming,
        "methods": d.methods.iter().map(|m| m.name()).collect::<Vec<_>>(),
        "include_subpath": d.include_subpath,
        "allowed_headers": d.allowed_headers,
        "price_unstated": row.price_unstated,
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

/// The refusal of an endpoint written without a price (ruling 107): a create that omits
/// `cost_per_request`, and a patch that leaves it out while the stored price was never stated. A
/// free endpoint states 0.
pub fn cost_unstated() -> AdminFailure {
    field(
        "cost_per_request",
        "`cost_per_request` is required; state 0 for a free endpoint",
    )
}

fn route_failure(error: RouteError) -> AdminFailure {
    let path = match error {
        RouteError::NoMethod => "methods",
        RouteError::Path | RouteError::Characters | RouteError::Suffix => "path",
    };
    field(path, &error.to_string())
}

fn config_failure(error: ConfigError) -> AdminFailure {
    match error {
        ConfigError::Route(e) => route_failure(e),
        ConfigError::Target(_) => field("target", &error.to_string()),
        ConfigError::AuthNone | ConfigError::OrgEndpointNeedsAuth => {
            field("auth", &error.to_string())
        }
        ConfigError::CredentialNotOwned => field("credential_id", &error.to_string()),
        ConfigError::Cost(_) => field("cost_per_request", &error.to_string()),
        ConfigError::UsageParserUncapped => field("max_cost_per_request", &error.to_string()),
        ConfigError::HeaderName => field("allowed_headers", &error.to_string()),
        ConfigError::UsageParser(_) => field("usage_parser", &error.to_string()),
        ConfigError::PathTaken => field("path", &error.to_string()),
        ConfigError::Conflict => AdminFailure::VersionConflict,
        ConfigError::NotFound => AdminFailure::NotFound,
        ConfigError::PlatformAdminOnly => AdminFailure::Forbidden,
        ConfigError::Store(_) => AdminFailure::Persistence,
    }
}

fn store_failure(error: PassthroughStoreError) -> AdminFailure {
    config_failure(ConfigError::from(error))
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

/// The management use cases of the registry.
pub struct PassthroughAdmin<R, I, G> {
    repo: R,
    idempotency: I,
    ids: G,
    builtin: Vec<PassthroughRoute>,
    org_target: TargetCheck,
    global_target: TargetCheck,
}

impl<R, I, G> PassthroughAdmin<R, I, G>
where
    R: PassthroughAdminRepo,
    I: IdempotencyLedger,
    G: IdGen,
{
    /// `builtin` is the route table the gateway serves itself; `org_target` and `global_target`
    /// decide whether the target of an organization's or a gateway-wide endpoint may be reached.
    pub fn new(
        repo: R,
        idempotency: I,
        ids: G,
        builtin: Vec<PassthroughRoute>,
        org_target: TargetCheck,
        global_target: TargetCheck,
    ) -> Self {
        Self {
            repo,
            idempotency,
            ids,
            builtin,
            org_target,
            global_target,
        }
    }

    /// Everything an endpoint must satisfy, whoever writes it, plus the rules of its owner scope.
    async fn check(&self, draft: &EndpointDraft) -> Result<(), AdminFailure> {
        let url = validate(draft).map_err(config_failure)?;
        let route =
            PassthroughRoute::configured(&draft.path, &draft.methods, draft.include_subpath)
                .map_err(route_failure)?;
        let reserved = RESERVED_PREFIXES
            .iter()
            .any(|prefix| draft.path == *prefix || draft.path.starts_with(&format!("{prefix}/")));
        if reserved || !warnings(&with_registry(&self.builtin, &[route])).is_empty() {
            return Err(field(
                "path",
                "the path is served by the gateway itself and cannot be taken",
            ));
        }
        let reachable = match draft.org {
            Some(_) => (self.org_target)(&url),
            None => (self.global_target)(&url),
        };
        if !reachable {
            return Err(field("target", "the target address is not allowed"));
        }
        if let Some(credential) = draft.credential {
            match self
                .repo
                .credential_owner(credential)
                .await
                .map_err(store_failure)?
            {
                Some(owner) if owner == draft.org => {}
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

    /// A write to a missing endpoint and to one the caller cannot see are both refused alike,
    /// except for a caller who may write everywhere (D3).
    fn write_denied(actor: &Actor) -> AdminFailure {
        if allowed(actor, Action::Write(AdminResource::Passthrough), None) {
            AdminFailure::NotFound
        } else {
            AdminFailure::Forbidden
        }
    }

    async fn load_for_write(
        &self,
        actor: &Actor,
        id: PassthroughEndpointId,
    ) -> Result<EndpointRow, AdminFailure> {
        let row = match self.repo.get(id).await {
            Ok(row) => row,
            Err(PassthroughStoreError::NotFound) => return Err(Self::write_denied(actor)),
            Err(other) => return Err(store_failure(other)),
        };
        if allowed(
            actor,
            Action::Write(AdminResource::Passthrough),
            row.draft.org,
        ) {
            Ok(row)
        } else {
            Err(AdminFailure::Forbidden)
        }
    }

    /// The endpoint `id`, if the caller may read it; a missing one and one the caller cannot see
    /// are the same `NotFound` (D3).
    pub async fn get(
        &self,
        actor: &Actor,
        id: PassthroughEndpointId,
    ) -> Result<EndpointRow, AdminFailure> {
        let row = self.repo.get(id).await.map_err(store_failure)?;
        if allowed(
            actor,
            Action::Read(AdminResource::Passthrough),
            row.draft.org,
        ) {
            Ok(row)
        } else {
            Err(AdminFailure::NotFound)
        }
    }

    /// The endpoints the caller may read, ordered by id after `after`.
    pub async fn list(
        &self,
        actor: &Actor,
        after: Option<PassthroughEndpointId>,
        limit: u32,
    ) -> Result<Vec<EndpointRow>, AdminFailure> {
        let visible = match visible_scope(&actor.subject, AdminResource::Passthrough) {
            VisibleScope::Platform => EndpointVisibility::All,
            VisibleScope::Orgs(orgs) => EndpointVisibility::Orgs(orgs.into_iter().collect()),
            VisibleScope::Scoped { orgs, .. } if !orgs.is_empty() => {
                EndpointVisibility::Orgs(orgs.into_iter().collect())
            }
            _ => return Err(AdminFailure::Forbidden),
        };
        self.repo
            .list(&visible, after, limit)
            .await
            .map_err(store_failure)
    }

    /// Creates the endpoint `draft` describes (its `org` is the owner) under the caller's
    /// idempotency key.
    pub async fn create(
        &self,
        actor: &Actor,
        idem_key: &str,
        draft: EndpointDraft,
    ) -> Result<Created, AdminFailure> {
        if !allowed(actor, Action::Write(AdminResource::Passthrough), draft.org) {
            return Err(AdminFailure::Forbidden);
        }
        self.check(&draft).await?;
        let record = IdempotencyKey {
            principal_id: principal_id(actor),
            key: idem_key.to_owned(),
            request_sha256: request_digest(
                "passthrough-endpoints-create",
                None,
                &json!({
                    "org_id": draft.org,
                    "path": draft.path,
                    "target": draft.target,
                    "credential_id": draft.credential,
                    "auth": draft.auth.name(),
                    "cost_per_request": draft.cost_per_request.to_string(),
                    "max_cost_per_request": draft.max_cost_per_request.map(|m| m.to_string()),
                    "usage_parser": draft.usage_parser,
                    "body_limit_bytes": draft.body_limit_bytes,
                    "allow_streaming": draft.allow_streaming,
                    "methods": draft.methods.iter().map(|m| m.name()).collect::<Vec<_>>(),
                    "include_subpath": draft.include_subpath,
                    "allowed_headers": draft.allowed_headers,
                }),
            ),
        };
        match self.idempotency.begin(&record).await {
            Err(error) => {
                tracing::error!(%error, "the idempotency claim of an endpoint create failed");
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
        let id = PassthroughEndpointId::new(self.ids.ulid());
        let audit = audit_entry(actor, EventId::new(self.ids.ulid()));
        match self.repo.create(&audit, id, &draft).await {
            Ok(row) => {
                if let Err(error) = self
                    .idempotency
                    .complete(&record, 201, &endpoint_json(&row))
                    .await
                {
                    tracing::error!(%error, "the idempotency record of an endpoint create was not completed");
                }
                Ok(Created::New(Box::new(row)))
            }
            Err(error) => {
                if let Err(release) = self.idempotency.abandon(&record).await {
                    tracing::error!(error = %release, "an idempotency record could not be released");
                }
                Err(store_failure(error))
            }
        }
    }

    /// Changes the endpoint `id` at `expected_version`.
    pub async fn update(
        &self,
        actor: &Actor,
        id: PassthroughEndpointId,
        expected_version: u64,
        patch: EndpointPatch,
    ) -> Result<EndpointRow, AdminFailure> {
        let current = self.load_for_write(actor, id).await?;
        if current.version != expected_version {
            return Err(AdminFailure::VersionConflict);
        }
        if current.price_unstated && patch.cost_per_request.is_none() {
            return Err(cost_unstated());
        }
        let draft = patch.apply(current.draft);
        self.check(&draft).await?;
        let audit = audit_entry(actor, EventId::new(self.ids.ulid()));
        self.repo
            .update(&audit, id, expected_version, &draft)
            .await
            .map_err(store_failure)
    }

    /// Deletes the endpoint `id`; at `expected_version` when the caller names one.
    pub async fn delete(
        &self,
        actor: &Actor,
        id: PassthroughEndpointId,
        expected_version: Option<u64>,
    ) -> Result<(), AdminFailure> {
        let current = self.load_for_write(actor, id).await?;
        let version = expected_version.unwrap_or(current.version);
        let audit = audit_entry(actor, EventId::new(self.ids.ulid()));
        self.repo
            .delete(&audit, id, current.draft.org, version)
            .await
            .map_err(store_failure)
    }
}

/// What the HTTP layer needs from the endpoint use cases.
pub trait PassthroughFlows: Send + Sync + 'static {
    fn list(
        &self,
        actor: &Actor,
        after: Option<PassthroughEndpointId>,
        limit: u32,
    ) -> impl std::future::Future<Output = Result<Vec<EndpointRow>, AdminFailure>> + Send;

    fn get(
        &self,
        actor: &Actor,
        id: PassthroughEndpointId,
    ) -> impl std::future::Future<Output = Result<EndpointRow, AdminFailure>> + Send;

    fn create(
        &self,
        actor: &Actor,
        idem_key: &str,
        draft: EndpointDraft,
    ) -> impl std::future::Future<Output = Result<Created, AdminFailure>> + Send;

    fn update(
        &self,
        actor: &Actor,
        id: PassthroughEndpointId,
        expected_version: u64,
        patch: EndpointPatch,
    ) -> impl std::future::Future<Output = Result<EndpointRow, AdminFailure>> + Send;

    fn delete(
        &self,
        actor: &Actor,
        id: PassthroughEndpointId,
        expected_version: Option<u64>,
    ) -> impl std::future::Future<Output = Result<(), AdminFailure>> + Send;
}

impl<R, I, G> PassthroughFlows for PassthroughAdmin<R, I, G>
where
    R: PassthroughAdminRepo + 'static,
    I: IdempotencyLedger + 'static,
    G: IdGen + 'static,
{
    async fn list(
        &self,
        actor: &Actor,
        after: Option<PassthroughEndpointId>,
        limit: u32,
    ) -> Result<Vec<EndpointRow>, AdminFailure> {
        PassthroughAdmin::list(self, actor, after, limit).await
    }

    async fn get(
        &self,
        actor: &Actor,
        id: PassthroughEndpointId,
    ) -> Result<EndpointRow, AdminFailure> {
        PassthroughAdmin::get(self, actor, id).await
    }

    async fn create(
        &self,
        actor: &Actor,
        idem_key: &str,
        draft: EndpointDraft,
    ) -> Result<Created, AdminFailure> {
        PassthroughAdmin::create(self, actor, idem_key, draft).await
    }

    async fn update(
        &self,
        actor: &Actor,
        id: PassthroughEndpointId,
        expected_version: u64,
        patch: EndpointPatch,
    ) -> Result<EndpointRow, AdminFailure> {
        PassthroughAdmin::update(self, actor, id, expected_version, patch).await
    }

    async fn delete(
        &self,
        actor: &Actor,
        id: PassthroughEndpointId,
        expected_version: Option<u64>,
    ) -> Result<(), AdminFailure> {
        PassthroughAdmin::delete(self, actor, id, expected_version).await
    }
}
