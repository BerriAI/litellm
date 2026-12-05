//! Management use cases of guardrail instances (design §8.22.6): the instances, their review,
//! their mounts, a trial run of a draft and the driver listing.
//!
//! Every use case builds the authorization target from the stored row and never from the
//! request. A row the caller cannot read is `NotFound`, like one that does not exist. An instance
//! an organization administrator writes runs only after a platform administrator approved it:
//! the data plane resolves `active` instances only, and a change to what leaves the gateway (the
//! driver, its parameters or its credential) sends the instance back to review.

use std::collections::BTreeSet;
use std::str::FromStr;
use std::sync::Arc;
use std::time::{Duration, Instant};

use futures_util::future::BoxFuture;
use litellm_domain::authz::{
    Action, AdminResource, Decision, DenyReason, RoleScope, Target, authorize,
};
use litellm_domain::guardrails::cel_cost::{CelLimits, check_program};
use litellm_domain::guardrails::driver_kind::DriverKind;
use litellm_domain::guardrails::failure::{FailurePolicy, GuardrailStatus, OnFail};
use litellm_domain::guardrails::input::{GuardrailInput, RequestFacts, ScanScope};
use litellm_domain::guardrails::mounts::{
    FrozenGuardrailSet, FrozenMember, InstanceStatus, MountSource,
};
use litellm_domain::guardrails::stream::StreamPolicy;
use litellm_domain::guardrails::verdict::{Detection, Verdict};
use litellm_domain::guardrails::{Mode, driver_params, price_override, retired_driver};
use litellm_domain::ids::{CredentialId, EventId, GuardrailId, IntegrationId, ModelGroupId, OrgId};
use litellm_domain::integrations::binding::ENDPOINT_KEY;
use litellm_domain::integrations::policy::ContentMode;
use litellm_domain::integrations::{IntegrationKind, IntegrationScope};
use litellm_domain::license::feature::FeatureId;
use litellm_domain::license::gate::{GatedConfig, WriteClass};
use litellm_domain::usage::GuardrailUnitName;
use litellm_ports::clock::IdGen;
use litellm_ports::egress::GuardrailRegistry;
use litellm_ports::guardrail::{
    GuardrailCreateOutcome, GuardrailDriver, PiiVault, ResolvedGuardrail,
};
use litellm_ports::idempotency::IdempotencyKey;
use litellm_ports::integration::{IntegrationRecord, RepoError, Visibility};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

pub use litellm_ports::config::{GuardrailConfigRow, MountScope};
pub use litellm_ports::guardrail::GuardrailAdminRepo;
pub use litellm_ports::tenancy::Actor;

use super::resolver::{DriverFacts, scope_key};
use super::runner::{GuardrailInstance, GuardrailRunner, RequestModels, RunCtx};
use crate::admin::tenancy::audit_entry;
use crate::integrations::{IntegrationSecrets, SecretOpenError, canonical};
use crate::license::{Gate, GatedObject};

pub const PAGE_DEFAULT: u32 = 50;
pub const PAGE_MAX: u32 = 200;
const NAME_MAX_CHARS: usize = 128;
const FIELD_MAX_CHARS: usize = 256;
const MAX_MOUNTS: usize = 1_000;
const MAX_TRIAL_BYTES: usize = 262_144;
const IDEMPOTENCY_KEY_MAX: usize = 255;

/// Why a management call failed; every variant maps to one fixed public code.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum GuardrailAdminError {
    #[error("not found")]
    NotFound,
    #[error("forbidden")]
    Forbidden,
    #[error("license required")]
    LicenseRequired(FeatureId),
    #[error("invalid request")]
    Invalid { field: String, code: &'static str },
    #[error("conflict")]
    Conflict(&'static str),
    #[error("a version is required")]
    VersionRequired,
    #[error("version mismatch")]
    VersionMismatch,
    #[error("unavailable")]
    Unavailable,
}

pub(super) fn invalid(field: &str, code: &'static str) -> GuardrailAdminError {
    GuardrailAdminError::Invalid {
        field: field.chars().take(FIELD_MAX_CHARS).collect(),
        code,
    }
}

/// A retired legacy name is refused with a code that says so (and names its replacement), any
/// other unregistered name with `unknown_driver`.
fn unknown_driver(name: &str) -> GuardrailAdminError {
    invalid(
        "driver",
        retired_driver(name).map_or("unknown_driver", |retired| retired.code),
    )
}

pub(super) fn store_failure(error: RepoError) -> GuardrailAdminError {
    match error {
        RepoError::NotFound => GuardrailAdminError::NotFound,
        RepoError::Conflict => GuardrailAdminError::Conflict("changed_or_name_taken"),
        RepoError::SecretInConfig { path } => invalid(&path, "inline_secret"),
        RepoError::IdempotencyMismatch => GuardrailAdminError::Conflict("idempotency"),
        RepoError::Db(detail) => {
            tracing::warn!(event = "guardrail_admin_store_failed", %detail);
            GuardrailAdminError::Unavailable
        }
    }
}

/// The license check of a write, over whatever holds the license.
pub trait GuardrailWriteGate: Send + Sync {
    fn check_write<'a>(
        &'a self,
        actor: &'a Actor,
        feature: FeatureId,
        change: (Option<&'a GatedConfig>, Option<&'a GatedConfig>),
        object: &'a GatedObject,
    ) -> BoxFuture<'a, Result<WriteClass, FeatureId>>;
}

impl<R, G> GuardrailWriteGate for Gate<R, G>
where
    R: litellm_ports::license::LicenseRepo + 'static,
    G: IdGen + 'static,
{
    fn check_write<'a>(
        &'a self,
        actor: &'a Actor,
        feature: FeatureId,
        (before, after): (Option<&'a GatedConfig>, Option<&'a GatedConfig>),
        object: &'a GatedObject,
    ) -> BoxFuture<'a, Result<WriteClass, FeatureId>> {
        Box::pin(async move {
            Gate::check_write(self, actor, feature, before, after, object)
                .await
                .map_err(|_| feature)
        })
    }
}

pub struct AdminServices {
    pub registry: Arc<dyn GuardrailRegistry>,
    pub drivers: Arc<dyn DriverFacts>,
    pub secrets: Arc<dyn IntegrationSecrets>,
    pub gate: Arc<dyn GuardrailWriteGate>,
    pub runner: Arc<GuardrailRunner>,
    pub models: RequestModels,
    pub ids: Arc<dyn IdGen>,
    pub default_timeout: Duration,
}

#[derive(Debug, Clone, PartialEq)]
pub struct CreatedGuardrail {
    pub row: GuardrailConfigRow,
    pub replayed: bool,
}

fn request_digest(req: &NewGuardrail) -> [u8; 32] {
    let body = canonical(&json!({
        "op": "guardrail.create",
        "owner": req.owner.map(|o| o.to_string()),
        "name": req.name,
        "driver": req.driver,
        "group_name": req.group_name,
        "modes": req.modes,
        "params": req.params,
        "credential_id": req.credential_id.map(|c| c.to_string()),
        "default_on": req.default_on,
        "enforced": req.enforced,
        "priority": req.priority,
        "weight": req.weight,
        "run_in_parallel": req.run_in_parallel,
        "scan_raw_request": req.scan_raw_request,
        "stream_policy": req.stream_policy,
        "on_unreachable": req.on_unreachable,
        "on_error": req.on_error,
        "timeout_ms": req.timeout_ms,
        "num_retries": req.num_retries,
        "in_spend": req.in_spend,
        "logging_only": req.logging_only,
    }));
    Sha256::digest(body.to_string().as_bytes()).into()
}

fn idempotency(
    actor: &Actor,
    key: Option<&str>,
    req: &NewGuardrail,
) -> Result<Option<IdempotencyKey>, GuardrailAdminError> {
    let Some(key) = key else {
        return Ok(None);
    };
    let visible = key.chars().all(|c| c.is_ascii_graphic());
    if key.is_empty() || key.len() > IDEMPOTENCY_KEY_MAX || !visible {
        return Err(invalid("Idempotency-Key", "invalid_idempotency_key"));
    }
    Ok(Some(IdempotencyKey {
        principal_id: actor.audit_id.clone(),
        key: key.to_owned(),
        request_sha256: request_digest(req),
    }))
}

#[derive(Debug, Clone, PartialEq)]
pub struct NewGuardrail {
    pub owner: Option<OrgId>,
    pub name: String,
    pub driver: String,
    pub group_name: Option<String>,
    pub modes: Vec<String>,
    pub params: Value,
    pub credential_id: Option<CredentialId>,
    pub default_on: bool,
    pub enforced: bool,
    pub priority: i32,
    pub weight: u32,
    pub run_in_parallel: bool,
    pub scan_raw_request: bool,
    pub stream_policy: Option<String>,
    pub on_unreachable: Option<String>,
    pub on_error: Option<String>,
    pub timeout_ms: Option<u32>,
    pub num_retries: Option<u8>,
    pub in_spend: Option<bool>,
    pub logging_only: bool,
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct GuardrailPatch {
    pub name: Option<String>,
    pub driver: Option<String>,
    pub group_name: Option<Option<String>>,
    pub modes: Option<Vec<String>>,
    pub params: Option<Value>,
    pub credential_id: Option<Option<CredentialId>>,
    pub default_on: Option<bool>,
    pub enforced: Option<bool>,
    pub priority: Option<i32>,
    pub weight: Option<u32>,
    pub run_in_parallel: Option<bool>,
    pub scan_raw_request: Option<bool>,
    pub stream_policy: Option<Option<String>>,
    pub on_unreachable: Option<Option<String>>,
    pub on_error: Option<Option<String>>,
    pub timeout_ms: Option<Option<u32>>,
    pub num_retries: Option<Option<u8>>,
    pub in_spend: Option<Option<bool>>,
    pub logging_only: Option<bool>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Page<T, C> {
    pub items: Vec<T>,
    pub next: Option<C>,
}

/// What a trial run reports. Nothing of the input is kept.
#[derive(Debug, Clone, PartialEq)]
pub struct TrialOutcome {
    pub verdict: &'static str,
    pub reason: Option<String>,
    pub texts: Vec<String>,
    pub detection: Option<Detection>,
    pub took: Duration,
    /// The compile-time cost estimate of a CEL rule draft, against its `max_cost`; `None` for any
    /// other driver.
    pub cel_cost: Option<u64>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct DriverInfo {
    pub name: &'static str,
    pub registered: bool,
    pub modes: Vec<&'static str>,
    pub license_feature: Option<&'static str>,
    pub data_categories: Vec<&'static str>,
    pub request_overridable: &'static [&'static str],
    pub default_api_base: Option<&'static str>,
}

pub(super) fn target_of(owner: Option<OrgId>) -> Target {
    Target {
        org: owner,
        ..Target::default()
    }
}

pub(super) fn readable(actor: &Actor, target: &Target) -> Result<(), GuardrailAdminError> {
    match authorize(
        &actor.subject,
        &Action::Read(AdminResource::Guardrails),
        target,
    ) {
        Decision::Allow => Ok(()),
        Decision::Deny(DenyReason::MissingKeyScope(_) | DenyReason::ClaimNotSelf) => {
            Err(GuardrailAdminError::Forbidden)
        }
        Decision::Deny(DenyReason::NotPermitted) => Err(GuardrailAdminError::NotFound),
    }
}

pub(super) fn writable(actor: &Actor, target: &Target) -> Result<(), GuardrailAdminError> {
    match authorize(
        &actor.subject,
        &Action::Write(AdminResource::Guardrails),
        target,
    ) {
        Decision::Allow => Ok(()),
        Decision::Deny(_) => Err(GuardrailAdminError::Forbidden),
    }
}

pub(super) fn manageable(actor: &Actor, owner: Option<OrgId>) -> Result<(), GuardrailAdminError> {
    let target = target_of(owner);
    readable(actor, &target)?;
    writable(actor, &target)
}

/// Whether the actor writes guardrails of the whole gateway (a platform administrator).
pub(super) fn platform_wide(actor: &Actor) -> bool {
    authorize(
        &actor.subject,
        &Action::Write(AdminResource::Guardrails),
        &Target::default(),
    ) == Decision::Allow
}

pub(super) fn visibility(actor: &Actor) -> Visibility {
    actor
        .subject
        .grants
        .iter()
        .fold(Visibility::default(), |mut visible, grant| {
            match grant.scope {
                RoleScope::Platform => visible.platform = true,
                RoleScope::Org(org) => visible.orgs.push(org),
                RoleScope::Team(_) | RoleScope::Project(_) => {}
            }
            visible
        })
}

/// The page size of a list: `PAGE_DEFAULT` when none is given, a size outside 1 to `PAGE_MAX`
/// refused (never clamped).
pub fn page_limit(requested: Option<u32>) -> Result<u32, GuardrailAdminError> {
    match requested {
        None => Ok(PAGE_DEFAULT),
        Some(limit) if (1..=PAGE_MAX).contains(&limit) => Ok(limit),
        Some(_) => Err(invalid("limit", "limit")),
    }
}

pub(super) fn valid_name(name: &str) -> Result<String, GuardrailAdminError> {
    let name = name.trim();
    let plain = |c: char| c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '.');
    if name.is_empty() || name.chars().count() > NAME_MAX_CHARS || !name.chars().all(plain) {
        return Err(invalid("name", "name"));
    }
    Ok(name.to_owned())
}

fn on_fail(field: &str, name: Option<String>) -> Result<Option<OnFail>, GuardrailAdminError> {
    name.map(|name| OnFail::from_str(&name).map_err(|_| invalid(field, "on_fail")))
        .transpose()
}

fn parse_modes(names: &[String]) -> Result<Vec<Mode>, GuardrailAdminError> {
    let modes = names
        .iter()
        .map(|name| Mode::from_str(name).map_err(|_| invalid("modes", "mode")))
        .collect::<Result<BTreeSet<_>, _>>()?;
    Ok(modes.into_iter().collect())
}

fn security_fields_changed(old: &GuardrailConfigRow, new: &GuardrailConfigRow) -> bool {
    old.driver != new.driver || old.params != new.params || old.credential_id != new.credential_id
}

pub struct GuardrailAdmin<S> {
    store: S,
    svc: AdminServices,
}

impl<S: GuardrailAdminRepo> GuardrailAdmin<S> {
    pub fn new(store: S, svc: AdminServices) -> Self {
        Self { store, svc }
    }

    fn audit(&self, actor: &Actor) -> litellm_ports::tenancy::AuditEntry {
        audit_entry(actor, EventId::new(self.svc.ids.ulid()))
    }

    async fn load(&self, id: GuardrailId) -> Result<GuardrailConfigRow, GuardrailAdminError> {
        self.store
            .by_id(id)
            .await
            .map_err(store_failure)?
            .ok_or(GuardrailAdminError::NotFound)
    }

    async fn visible_row(
        &self,
        actor: &Actor,
        id: GuardrailId,
    ) -> Result<GuardrailConfigRow, GuardrailAdminError> {
        let row = self.load(id).await?;
        readable(actor, &target_of(row.owner_org))?;
        Ok(row)
    }

    async fn managed_row(
        &self,
        actor: &Actor,
        id: GuardrailId,
    ) -> Result<GuardrailConfigRow, GuardrailAdminError> {
        let row = self.load(id).await?;
        manageable(actor, row.owner_org)?;
        Ok(row)
    }

    pub async fn list(
        &self,
        actor: &Actor,
        after: Option<GuardrailId>,
        limit: Option<u32>,
    ) -> Result<Page<GuardrailConfigRow, GuardrailId>, GuardrailAdminError> {
        let limit = page_limit(limit)?;
        let rows = self
            .store
            .page(&visibility(actor), after, limit)
            .await
            .map_err(store_failure)?;
        let next = (rows.len() == usize::try_from(limit).unwrap_or(usize::MAX))
            .then(|| rows.last().map(|row| row.id))
            .flatten();
        let items = rows
            .into_iter()
            .filter(|row| readable(actor, &target_of(row.owner_org)).is_ok())
            .collect();
        Ok(Page { items, next })
    }

    pub async fn get(
        &self,
        actor: &Actor,
        id: GuardrailId,
    ) -> Result<GuardrailConfigRow, GuardrailAdminError> {
        self.visible_row(actor, id).await
    }

    fn row_of(
        &self,
        req: NewGuardrail,
        status: InstanceStatus,
    ) -> Result<GuardrailConfigRow, GuardrailAdminError> {
        Ok(GuardrailConfigRow {
            id: GuardrailId::new(self.svc.ids.ulid()),
            name: valid_name(&req.name)?,
            driver: req.driver,
            group_name: req.group_name,
            modes: parse_modes(&req.modes)?,
            params: req.params,
            credential_id: req.credential_id,
            default_on: req.default_on,
            enforced: req.enforced,
            priority: req.priority,
            weight: req.weight,
            run_in_parallel: req.run_in_parallel,
            scan_raw_request: req.scan_raw_request,
            stream_policy: req.stream_policy,
            on_unreachable: on_fail("on_unreachable", req.on_unreachable)?,
            on_error: on_fail("on_error", req.on_error)?,
            timeout_ms: req.timeout_ms,
            num_retries: req.num_retries,
            in_spend: req.in_spend,
            logging_only: req.logging_only,
            owner_org: req.owner,
            status,
            version: 1,
        })
    }

    /// `price_override` is a non-negative price for units the driver meters, nothing for a driver
    /// that costs nothing.
    fn check_price_override(
        &self,
        driver: &dyn GuardrailDriver,
        row: &GuardrailConfigRow,
    ) -> Result<(), GuardrailAdminError> {
        let prices = price_override(&row.params)
            .map_err(|_| invalid("params.price_override", "price_override"))?;
        if prices.is_empty() {
            return Ok(());
        }
        let metering = driver.metering(&ResolvedGuardrail {
            id: row.id,
            driver: row.driver.clone(),
            config: driver_params(&row.params),
            secrets: Default::default(),
        });
        let metered = |unit: &GuardrailUnitName| {
            metering
                .as_ref()
                .is_some_and(|m| m.units.iter().any(|rule| rule.unit == *unit))
        };
        if prices.keys().all(metered) {
            Ok(())
        } else {
            Err(invalid("params.price_override", "price_override_unit"))
        }
    }

    /// Everything a stored instance must satisfy; the same check serves a trial run.
    async fn check(
        &self,
        actor: &Actor,
        row: &GuardrailConfigRow,
        before: Option<&GuardrailConfigRow>,
    ) -> Result<(), GuardrailAdminError> {
        let driver = self
            .svc
            .registry
            .driver(&row.driver)
            .ok_or_else(|| unknown_driver(&row.driver))?;
        let rule = self
            .svc
            .drivers
            .rule(&row.driver)
            .ok_or_else(|| unknown_driver(&row.driver))?;
        if row.modes.is_empty() {
            return Err(invalid("modes", "mode"));
        }
        if row
            .modes
            .iter()
            .any(|mode| !driver.supported_modes().contains(*mode))
        {
            return Err(invalid("modes", "mode_unsupported"));
        }
        if row.logging_only && !driver.supported_modes().contains(Mode::LoggingOnly) {
            return Err(invalid("logging_only", "mode_unsupported"));
        }
        if !row.params.is_object() {
            return Err(invalid("params", "params"));
        }
        self.check_price_override(driver.as_ref(), row)?;
        FailurePolicy::new(
            row.on_unreachable.unwrap_or(OnFail::Closed),
            row.on_error.unwrap_or(OnFail::Closed),
            row.timeout_ms.map_or(self.svc.default_timeout, |ms| {
                Duration::from_millis(u64::from(ms))
            }),
            row.num_retries.unwrap_or(0),
        )
        .map_err(|_| invalid("timeout_ms", "failure_policy"))?;
        ScanScope::from_params(&row.params).map_err(|_| invalid("params", "scan_scope"))?;
        StreamPolicy::from_config(row.stream_policy.as_deref(), &row.params)
            .map_err(|_| invalid("stream_policy", "stream_policy"))?;
        if row
            .params
            .get("allow_insecure_http")
            .and_then(Value::as_bool)
            == Some(true)
            && !(row.owner_org.is_none() && platform_wide(actor))
        {
            return Err(invalid("params.allow_insecure_http", "platform_only"));
        }
        driver
            .validate(&ResolvedGuardrail {
                id: row.id,
                driver: row.driver.clone(),
                config: driver_params(&row.params),
                secrets: Default::default(),
            })
            .await
            .map_err(|error| match error {
                litellm_ports::integration::ConfigError::InvalidField { path }
                | litellm_ports::integration::ConfigError::Rejected { path, .. } => {
                    invalid(&path, "config_rejected")
                }
                litellm_ports::integration::ConfigError::MissingSecret { name } => {
                    invalid(&name, "missing_secret")
                }
                litellm_ports::integration::ConfigError::UnsupportedTransport
                | litellm_ports::integration::ConfigError::UrlRefused => {
                    invalid("params.api_base", "url_refused")
                }
            })?;
        self.check_credential(row).await?;
        if let Some(feature) = rule.license_feature {
            let object = GatedObject {
                kind: "guardrail",
                id: row.id.to_string(),
                org: row.owner_org,
            };
            let (previous, now) = (
                before.map(|_| GatedConfig::Enabled(true)),
                GatedConfig::Enabled(true),
            );
            self.svc
                .gate
                .check_write(actor, feature, (previous.as_ref(), Some(&now)), &object)
                .await
                .map_err(GuardrailAdminError::LicenseRequired)?;
        }
        Ok(())
    }

    async fn check_credential(&self, row: &GuardrailConfigRow) -> Result<(), GuardrailAdminError> {
        let Some(credential) = row.credential_id else {
            return Ok(());
        };
        let endpoint = match row.params.get("api_base").and_then(Value::as_str) {
            Some(base) => Some(base.to_owned()),
            None => DriverKind::from_name(&row.driver)
                .and_then(DriverKind::default_api_base)
                .map(str::to_owned),
        };
        let record = IntegrationRecord {
            id: IntegrationId::new(row.id.ulid()),
            kind: IntegrationKind::GenericApi,
            scope: row
                .owner_org
                .map_or(IntegrationScope::Global, IntegrationScope::Org),
            name: String::new(),
            enabled: true,
            config: endpoint.map_or(Value::Null, |url| serde_json::json!({ ENDPOINT_KEY: url })),
            credential_id: Some(credential),
            event_kinds: Vec::new(),
            suppress_inherited: false,
            content: ContentMode::None,
            version: 0,
            created_by: String::new(),
        };
        self.svc
            .secrets
            .authorize(&record)
            .await
            .map_err(|error| match error {
                SecretOpenError::Unavailable => GuardrailAdminError::Unavailable,
                SecretOpenError::NotFound
                | SecretOpenError::Invalid
                | SecretOpenError::ReferenceNotAllowed
                | SecretOpenError::OriginNotAllowed => invalid("credential_id", "credential"),
            })
    }

    pub async fn create(
        &self,
        actor: &Actor,
        req: NewGuardrail,
        idempotency_key: Option<&str>,
    ) -> Result<CreatedGuardrail, GuardrailAdminError> {
        let idem = idempotency(actor, idempotency_key, &req)?;
        manageable(actor, req.owner)?;
        let status = if platform_wide(actor) {
            InstanceStatus::Active
        } else {
            InstanceStatus::PendingReview
        };
        let row = self.row_of(req, status)?;
        self.check(actor, &row, None).await?;
        let outcome = self
            .store
            .create_audited(&self.audit(actor), &row, idem.as_ref())
            .await
            .map_err(store_failure)?;
        match outcome {
            GuardrailCreateOutcome::Created => Ok(CreatedGuardrail {
                row: self.load(row.id).await?,
                replayed: false,
            }),
            GuardrailCreateOutcome::Replayed(id) => Ok(CreatedGuardrail {
                row: self.managed_row(actor, id).await?,
                replayed: true,
            }),
        }
    }

    pub async fn update(
        &self,
        actor: &Actor,
        id: GuardrailId,
        expected_version: Option<u64>,
        patch: GuardrailPatch,
    ) -> Result<GuardrailConfigRow, GuardrailAdminError> {
        let old = self.managed_row(actor, id).await?;
        let expected = expected_version.ok_or(GuardrailAdminError::VersionRequired)?;
        if expected != old.version {
            return Err(GuardrailAdminError::VersionMismatch);
        }
        let mut new = GuardrailConfigRow {
            name: match patch.name {
                Some(name) => valid_name(&name)?,
                None => old.name.clone(),
            },
            driver: patch.driver.unwrap_or_else(|| old.driver.clone()),
            group_name: patch.group_name.unwrap_or_else(|| old.group_name.clone()),
            modes: match patch.modes {
                Some(names) => parse_modes(&names)?,
                None => old.modes.clone(),
            },
            params: patch.params.unwrap_or_else(|| old.params.clone()),
            credential_id: patch.credential_id.unwrap_or(old.credential_id),
            default_on: patch.default_on.unwrap_or(old.default_on),
            enforced: patch.enforced.unwrap_or(old.enforced),
            priority: patch.priority.unwrap_or(old.priority),
            weight: patch.weight.unwrap_or(old.weight),
            run_in_parallel: patch.run_in_parallel.unwrap_or(old.run_in_parallel),
            scan_raw_request: patch.scan_raw_request.unwrap_or(old.scan_raw_request),
            stream_policy: patch
                .stream_policy
                .unwrap_or_else(|| old.stream_policy.clone()),
            on_unreachable: match patch.on_unreachable {
                Some(name) => on_fail("on_unreachable", name)?,
                None => old.on_unreachable,
            },
            on_error: match patch.on_error {
                Some(name) => on_fail("on_error", name)?,
                None => old.on_error,
            },
            timeout_ms: patch.timeout_ms.unwrap_or(old.timeout_ms),
            num_retries: patch.num_retries.unwrap_or(old.num_retries),
            in_spend: patch.in_spend.unwrap_or(old.in_spend),
            logging_only: patch.logging_only.unwrap_or(old.logging_only),
            ..old.clone()
        };
        if !platform_wide(actor) && security_fields_changed(&old, &new) {
            new.status = InstanceStatus::PendingReview;
        }
        self.check(actor, &new, Some(&old)).await?;
        self.store
            .update_audited(&self.audit(actor), "guardrail.update", &new)
            .await
            .map_err(store_failure)?;
        self.load(id).await
    }

    pub async fn delete(&self, actor: &Actor, id: GuardrailId) -> Result<(), GuardrailAdminError> {
        let row = self.managed_row(actor, id).await?;
        self.store
            .delete_audited(&self.audit(actor), &row)
            .await
            .map_err(store_failure)
    }

    /// Approval and rejection are the platform's: an instance of an organization reaches
    /// third-party endpoints with its credential only once the platform allowed it.
    pub async fn review(
        &self,
        actor: &Actor,
        id: GuardrailId,
        approve: bool,
    ) -> Result<GuardrailConfigRow, GuardrailAdminError> {
        let mut row = self.visible_row(actor, id).await?;
        let allowed = authorize(
            &actor.subject,
            &Action::ReviewGuardrail,
            &target_of(row.owner_org),
        );
        if allowed != Decision::Allow {
            return Err(GuardrailAdminError::Forbidden);
        }
        if row.status != InstanceStatus::PendingReview {
            return Err(GuardrailAdminError::Conflict("not_pending_review"));
        }
        row.status = if approve {
            InstanceStatus::Active
        } else {
            InstanceStatus::Rejected
        };
        let action = if approve {
            "guardrail.approve"
        } else {
            "guardrail.reject"
        };
        self.store
            .update_audited(&self.audit(actor), action, &row)
            .await
            .map_err(store_failure)?;
        self.load(id).await
    }

    pub async fn mounts(
        &self,
        actor: &Actor,
        id: GuardrailId,
    ) -> Result<Vec<MountScope>, GuardrailAdminError> {
        self.visible_row(actor, id).await?;
        self.store.mounts(id).await.map_err(store_failure)
    }

    /// Replaces the entities the instance is mounted on. An organization's instance mounts only
    /// on that organization's entities. Mounts on a team, project or key are the
    /// `scoped_guardrails` feature: without the license they cannot be created or widened.
    pub async fn replace_mounts(
        &self,
        actor: &Actor,
        id: GuardrailId,
        scopes: Vec<MountScope>,
    ) -> Result<Vec<MountScope>, GuardrailAdminError> {
        let row = self.managed_row(actor, id).await?;
        let scopes: Vec<MountScope> = scopes
            .into_iter()
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect();
        if scopes.len() > MAX_MOUNTS {
            return Err(invalid("scopes", "too_many"));
        }
        for scope in &scopes {
            let owner = self
                .store
                .mount_owner(*scope)
                .await
                .map_err(store_failure)?
                .ok_or_else(|| invalid("scopes", "unknown_entity"))?;
            if row.owner_org.is_some() && owner != row.owner_org {
                return Err(invalid("scopes", "foreign_entity"));
            }
        }
        let old = self.store.mounts(id).await.map_err(store_failure)?;
        let (before, after) = (scoped(&old), scoped(&scopes));
        if !before.is_empty() || !after.is_empty() {
            let (before, after) = (GatedConfig::Mounts(before), GatedConfig::Mounts(after));
            let object = GatedObject {
                kind: "guardrail",
                id: id.to_string(),
                org: row.owner_org,
            };
            self.svc
                .gate
                .check_write(
                    actor,
                    FeatureId::ScopedGuardrails,
                    (Some(&before), Some(&after)),
                    &object,
                )
                .await
                .map_err(GuardrailAdminError::LicenseRequired)?;
        }
        self.store
            .replace_mounts_audited(&self.audit(actor), &row, &scopes)
            .await
            .map_err(store_failure)?;
        self.store.mounts(id).await.map_err(store_failure)
    }

    /// Runs a draft once on `texts`: no admission, no billing, nothing stored. The draft passes
    /// the checks a stored instance does, so a trial cannot reach an endpoint or a credential a
    /// write would refuse.
    pub async fn trial(
        &self,
        actor: &Actor,
        draft: NewGuardrail,
        (mode, texts): (&str, Vec<String>),
    ) -> Result<TrialOutcome, GuardrailAdminError> {
        manageable(actor, draft.owner)?;
        let mode = Mode::from_str(mode).map_err(|_| invalid("mode", "mode"))?;
        if texts.is_empty() || texts.iter().map(String::len).sum::<usize>() > MAX_TRIAL_BYTES {
            return Err(invalid("texts", "texts"));
        }
        let row = self.row_of(draft, InstanceStatus::Active)?;
        if !row.modes.contains(&mode) {
            return Err(invalid("mode", "mode_unsupported"));
        }
        self.check(actor, &row, None).await?;
        let cel_cost = cel_cost_estimate(&row)?;
        let input = trial_input(&texts, mode, row.id);
        let instance = self.trial_instance(&row);
        let set = FrozenGuardrailSet::single(FrozenMember {
            guardrail: row.id,
            sources: vec![MountSource::Request],
            priority: row.priority,
            run_in_parallel: false,
            scan_raw_request: false,
        });
        let instances = std::collections::BTreeMap::from([(row.id, instance)]);
        let started = Instant::now();
        let outcome = self
            .svc
            .runner
            .run(
                &set,
                mode,
                &input,
                &RunCtx {
                    instances: &instances,
                    streaming: false,
                },
            )
            .await;
        let took = started.elapsed();
        let detection = outcome.results.iter().find_map(|r| r.detection.clone());
        let flagged = outcome
            .results
            .iter()
            .any(|result| result.status == GuardrailStatus::Flagged);
        let edits = outcome.edits.as_ref();
        let (verdict, reason) = match outcome.verdict {
            Err(_) => ("unavailable", None),
            Ok(Verdict::Block(blocked)) => ("block", Some(blocked.reason)),
            Ok(Verdict::Route(_)) => ("unavailable", None),
            Ok(Verdict::Modify(_)) => ("modify", None),
            Ok(Verdict::Flag(_)) => ("flag", None),
            Ok(Verdict::Allow) if edits.is_some_and(|e| !e.texts.is_empty()) => ("modify", None),
            Ok(Verdict::Allow) if flagged => ("flag", None),
            Ok(Verdict::Allow) => ("allow", None),
        };
        let texts = input
            .texts
            .iter()
            .map(|original| {
                edits
                    .and_then(|e| e.texts.iter().find(|t| t.path == original.path))
                    .map_or_else(|| original.text.clone(), |edited| edited.text.clone())
            })
            .collect();
        Ok(TrialOutcome {
            verdict,
            reason,
            texts,
            detection,
            took,
            cel_cost,
        })
    }

    fn trial_instance(&self, row: &GuardrailConfigRow) -> GuardrailInstance {
        GuardrailInstance {
            cfg: ResolvedGuardrail {
                id: row.id,
                driver: row.driver.clone(),
                config: driver_params(&row.params),
                secrets: Default::default(),
            },
            scope: row
                .owner_org
                .map_or(IntegrationScope::Global, IntegrationScope::Org),
            endpoint: row
                .params
                .get("api_base")
                .and_then(Value::as_str)
                .and_then(|base| url::Url::parse(base).ok()),
            credential: row.credential_id,
            failure: FailurePolicy::new(
                row.on_unreachable.unwrap_or(OnFail::Closed),
                row.on_error.unwrap_or(OnFail::Closed),
                row.timeout_ms.map_or(self.svc.default_timeout, |ms| {
                    Duration::from_millis(u64::from(ms))
                }),
                row.num_retries.unwrap_or(0),
            )
            .unwrap_or_default(),
            scan: ScanScope::from_params(&row.params).unwrap_or_default(),
            models: self.svc.models.clone(),
            request: RequestFacts {
                org: row.owner_org,
                ..RequestFacts::default()
            },
            vault: PiiVault::default(),
        }
    }

    /// Every registered driver name with what the manifest and the registry say of it.
    pub fn drivers(&self) -> Vec<DriverInfo> {
        DriverKind::ALL
            .into_iter()
            .map(|kind| {
                let driver = self.svc.registry.driver(kind.name());
                DriverInfo {
                    name: kind.name(),
                    registered: driver.is_some(),
                    modes: driver.map_or_else(Vec::new, |d| {
                        Mode::ALL
                            .into_iter()
                            .filter(|mode| d.supported_modes().contains(*mode))
                            .map(|mode| mode.name())
                            .collect()
                    }),
                    license_feature: kind.license_feature().map(|feature| feature.id()),
                    data_categories: kind
                        .data_categories()
                        .iter()
                        .map(|category| category.as_str())
                        .collect(),
                    request_overridable: kind.request_overridable(),
                    default_api_base: kind.default_api_base(),
                }
            })
            .collect()
    }
}

fn scoped(scopes: &[MountScope]) -> BTreeSet<String> {
    scopes
        .iter()
        .filter(|scope| {
            matches!(
                scope,
                MountScope::Team(_) | MountScope::Project(_) | MountScope::Key(_)
            )
        })
        .map(scope_key)
        .collect()
}

/// The static cost of a CEL rule draft: the program, or every `when` of its rules added up (the
/// worst case of one evaluation), measured by the same check the driver applies when it compiles
/// the draft, against the draft's own `max_cost` (at most the platform limit). A draft the check
/// refuses is `Invalid` on the field that holds the source.
fn cel_cost_estimate(row: &GuardrailConfigRow) -> Result<Option<u64>, GuardrailAdminError> {
    if DriverKind::from_name(&row.driver) != Some(DriverKind::CelRule) {
        return Ok(None);
    }
    let mut limits = CelLimits::default();
    if let Some(max_cost) = row.params.get("max_cost").and_then(Value::as_u64) {
        if max_cost == 0 || max_cost > limits.max_cost {
            return Err(invalid("max_cost", "cel_max_cost"));
        }
        limits.max_cost = max_cost;
    }
    let (field, sources): (&str, Vec<&str>) = match (
        row.params.get("program").and_then(Value::as_str),
        row.params.get("rules").and_then(Value::as_array),
    ) {
        (Some(program), None) => ("program", vec![program]),
        (None, Some(rules)) => (
            "rules",
            rules
                .iter()
                .map(|rule| rule.get("when").and_then(Value::as_str).unwrap_or_default())
                .collect(),
        ),
        _ => return Err(invalid("program", "cel_program")),
    };
    let mut total: u64 = 0;
    for source in sources {
        let info = check_program(source, &limits).map_err(|_| invalid(field, "cel_program"))?;
        total = total.saturating_add(info.cost);
    }
    Ok(Some(total))
}

pub(crate) fn trial_input(texts: &[String], mode: Mode, id: GuardrailId) -> GuardrailInput {
    use litellm_domain::guardrails::input::{Direction, TextPath, TextRef};
    GuardrailInput {
        direction: if matches!(mode, Mode::PostCall | Mode::PostMcpCall) {
            Direction::Response
        } else {
            Direction::Request
        },
        texts: texts
            .iter()
            .enumerate()
            .map(|(index, text)| TextRef {
                path: TextPath::new(format!("/texts/{index}")),
                text: text.clone(),
            })
            .collect(),
        images: Vec::new(),
        unscannable: Vec::new(),
        tools: Vec::new(),
        tool_calls: Vec::new(),
        structured_messages: None,
        mcp: None,
        model: ModelGroupId::new(id.ulid()),
        stream_holdback_chars: None,
    }
}
