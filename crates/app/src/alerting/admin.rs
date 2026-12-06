//! Management use cases of alert channels, routes and silences (design §8.22.6, §8.11.9).
//!
//! The authorization target of every use case is built from the stored rows, never from the
//! request. A row the caller cannot read is `NotFound`, exactly like one that does not exist.
//! A channel only ever carries the id of its credential, so neither a response nor an audit
//! record can hold a secret. A global route reaches platform channels only and an organization
//! route reaches its own channels or the platform's, so no alert crosses to another tenant.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use futures_util::future::BoxFuture;
use jiff::Timestamp;
use litellm_domain::alerting::{
    AlertPattern, AlertRoute, AlertType, BucketState, Level, RouteActor, RouteScope, Silence,
    TokenBucket, may_route, take,
};
use litellm_domain::authz::{
    Action, AdminResource, Decision, DenyReason, Role, RoleScope, Target, authorize,
};
use litellm_domain::ids::{ChannelId, CredentialId, EventId, OrgId};
use litellm_domain::integrations::DeliveryError;
use litellm_domain::integrations::binding::inline_secret_path;
use litellm_domain::license::feature::FeatureId;
use litellm_ports::alerting::{
    AlertAdminExtraRepo, AlertAdminRepo, AlertFilter, AlertRepo, ChannelKind, ChannelRow,
    DetectorSetting, EmailEventRow, HistoryRow, RenderedAlert, StoredRoute, StoredSilence,
};
use litellm_ports::clock::Clock;
use litellm_ports::clock::IdGen;
use litellm_ports::integration::RepoError;
use litellm_ports::platform::AdminReach;
use litellm_ports::tenancy::Actor;
use serde_json::Value;
use ulid::Ulid;

use super::email_events::channel_feature;
use crate::admin::tenancy::audit_entry;
use crate::license::{RuntimeDecision, RuntimeGate};
use crate::platform::admin_reach;

const REASON_MAX_CHARS: usize = 500;
const DIGEST_MAX: Duration = Duration::from_secs(7 * 24 * 3600);
const SILENCE_MAX: Duration = Duration::from_secs(366 * 24 * 3600);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InvalidReason {
    Config,
    InlineSecret,
    SmtpNeedsPlatform,
    Channel,
    Filter,
    Digest,
    Window,
    Reason,
    Detector,
    DetectorSetting,
    EmailEvent,
    Template,
    Limit,
}

impl InvalidReason {
    pub fn code(self) -> &'static str {
        match self {
            InvalidReason::Config => "invalid_config",
            InvalidReason::InlineSecret => "inline_secret",
            InvalidReason::SmtpNeedsPlatform => "smtp_channel_must_be_platform_level",
            InvalidReason::Channel => "unknown_channel",
            InvalidReason::Filter => "invalid_filter",
            InvalidReason::Digest => "invalid_digest_interval",
            InvalidReason::Window => "invalid_silence_window",
            InvalidReason::Reason => "invalid_reason",
            InvalidReason::Detector => "unknown_detector",
            InvalidReason::DetectorSetting => "invalid_detector_setting",
            InvalidReason::EmailEvent => "unknown_email_event",
            InvalidReason::Template => "invalid_template",
            InvalidReason::Limit => "invalid_limit",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum AlertAdminError {
    #[error("not found")]
    NotFound,
    #[error("forbidden")]
    Forbidden,
    #[error("license required")]
    LicenseRequired(FeatureId),
    #[error("invalid request")]
    Invalid {
        field: &'static str,
        reason: InvalidReason,
    },
    #[error("rate limited")]
    RateLimited,
    #[error("unavailable")]
    Unavailable,
}

fn invalid(field: &'static str, reason: InvalidReason) -> AlertAdminError {
    AlertAdminError::Invalid { field, reason }
}

fn store_failure(error: RepoError) -> AlertAdminError {
    match error {
        RepoError::NotFound => AlertAdminError::NotFound,
        other => {
            tracing::warn!(event = "alert_admin_store_failed", %other);
            AlertAdminError::Unavailable
        }
    }
}

#[derive(Debug, Clone)]
pub struct NewChannel {
    pub kind: ChannelKind,
    pub owner_org: Option<OrgId>,
    pub config: Value,
    pub credential: Option<CredentialId>,
}

#[derive(Debug, Clone)]
pub struct NewSilence {
    pub pattern: AlertPattern,
    pub scope: RouteScope,
    pub filter: Option<String>,
    pub starts_at: Timestamp,
    pub ends_at: Timestamp,
    pub reason: Option<String>,
}

/// Sends one synthetic alert to a stored channel through the same environment and driver as a
/// real delivery: one attempt, no breaker, no delivery log.
pub trait ChannelTester: Send + Sync {
    fn send_test<'a>(
        &'a self,
        row: &'a ChannelRow,
        msg: &'a RenderedAlert,
    ) -> BoxFuture<'a, Result<(), DeliveryError>>;
}

/// What an `AlertAdmin` is built from.
pub struct AlertAdminParts {
    pub repo: Arc<dyn AlertAdminRepo>,
    pub extra: Arc<dyn AlertAdminExtraRepo>,
    pub alerts: Arc<dyn AlertRepo>,
    pub filter: Arc<dyn AlertFilter>,
    pub gate: Arc<dyn RuntimeGate>,
    pub tester: Arc<dyn ChannelTester>,
    pub clock: Arc<dyn Clock>,
    pub ids: Arc<dyn IdGen>,
}

pub struct AlertAdmin {
    repo: Arc<dyn AlertAdminRepo>,
    extra: Arc<dyn AlertAdminExtraRepo>,
    alerts: Arc<dyn AlertRepo>,
    filter: Arc<dyn AlertFilter>,
    gate: Arc<dyn RuntimeGate>,
    tester: Arc<dyn ChannelTester>,
    clock: Arc<dyn Clock>,
    ids: Arc<dyn IdGen>,
    test_buckets: Mutex<HashMap<ChannelId, BucketState>>,
}

fn org_target(org: Option<OrgId>) -> Target {
    Target {
        org,
        ..Target::default()
    }
}

fn scope_org(scope: &RouteScope) -> Option<OrgId> {
    match scope {
        RouteScope::Global => None,
        RouteScope::Org(org) | RouteScope::Team { org, .. } => Some(*org),
    }
}

fn readable(actor: &Actor, org: Option<OrgId>) -> Result<(), AlertAdminError> {
    match authorize(
        &actor.subject,
        &Action::Read(AdminResource::Alerts),
        &org_target(org),
    ) {
        Decision::Allow => Ok(()),
        Decision::Deny(DenyReason::MissingKeyScope(_) | DenyReason::ClaimNotSelf) => {
            Err(AlertAdminError::Forbidden)
        }
        Decision::Deny(DenyReason::NotPermitted) => Err(AlertAdminError::NotFound),
    }
}

fn writable(actor: &Actor, org: Option<OrgId>) -> Result<(), AlertAdminError> {
    match authorize(
        &actor.subject,
        &Action::Write(AdminResource::Alerts),
        &org_target(org),
    ) {
        Decision::Allow => Ok(()),
        Decision::Deny(_) => Err(AlertAdminError::Forbidden),
    }
}

/// Visible, then writable: the order that keeps another tenant's rows at `NotFound`.
fn manageable(actor: &Actor, org: Option<OrgId>) -> Result<(), AlertAdminError> {
    readable(actor, org)?;
    writable(actor, org)
}

/// The visible scope of alerting rows (`admin_reach`, the rules `authorize` applies), bound into
/// every list query; `None` reads nothing. The per-row `readable` check stays as defence.
fn alerts_reach(actor: &Actor) -> Option<AdminReach> {
    admin_reach(actor, AdminResource::Alerts)
}

fn route_actor(actor: &Actor) -> Result<RouteActor, AlertAdminError> {
    let grants = &actor.subject.grants;
    if grants
        .iter()
        .any(|g| g.role == Role::PlatformAdmin && g.scope == RoleScope::Platform)
    {
        return Ok(RouteActor::PlatformAdmin);
    }
    grants
        .iter()
        .find_map(|g| match (g.role, g.scope) {
            (Role::OrgAdmin, RoleScope::Org(org)) => Some(RouteActor::OrgAdmin(org)),
            _ => None,
        })
        .ok_or(AlertAdminError::Forbidden)
}

impl AlertAdmin {
    pub fn new(parts: AlertAdminParts) -> AlertAdmin {
        AlertAdmin {
            repo: parts.repo,
            extra: parts.extra,
            alerts: parts.alerts,
            filter: parts.filter,
            gate: parts.gate,
            tester: parts.tester,
            clock: parts.clock,
            ids: parts.ids,
            test_buckets: Mutex::new(HashMap::new()),
        }
    }

    fn audit(&self, actor: &Actor) -> litellm_ports::tenancy::AuditEntry {
        audit_entry(actor, EventId::new(self.ids.ulid()))
    }

    fn check_filter(&self, filter: Option<&str>) -> Result<(), AlertAdminError> {
        match filter {
            Some(source) => self
                .filter
                .check(source)
                .map_err(|_| invalid("filter", InvalidReason::Filter)),
            None => Ok(()),
        }
    }

    pub async fn create_channel(
        &self,
        actor: &Actor,
        new: NewChannel,
    ) -> Result<ChannelRow, AlertAdminError> {
        writable(actor, new.owner_org)?;
        if new.kind == ChannelKind::Smtp && new.owner_org.is_some() {
            return Err(invalid("kind", InvalidReason::SmtpNeedsPlatform));
        }
        self.check_channel_config(new.kind, &new.config, new.owner_org)?;
        let row = ChannelRow {
            id: ChannelId::new(self.ids.ulid()),
            kind: new.kind,
            owner_org: new.owner_org,
            config: new.config,
            credential: new.credential,
            active: true,
        };
        self.repo
            .create_channel(&self.audit(actor), &row)
            .await
            .map_err(store_failure)?;
        Ok(row)
    }

    pub async fn channels(&self, actor: &Actor) -> Result<Vec<ChannelRow>, AlertAdminError> {
        let Some(reach) = alerts_reach(actor) else {
            return Ok(Vec::new());
        };
        Ok(self
            .repo
            .channels(&reach)
            .await
            .map_err(store_failure)?
            .into_iter()
            .filter(|row| readable(actor, row.owner_org).is_ok())
            .collect())
    }

    pub async fn delete_channel(
        &self,
        actor: &Actor,
        id: ChannelId,
    ) -> Result<(), AlertAdminError> {
        let row = self
            .alerts
            .channel(id)
            .await
            .map_err(store_failure)?
            .ok_or(AlertAdminError::NotFound)?;
        manageable(actor, row.owner_org)?;
        self.repo
            .delete_channel(&self.audit(actor), &row)
            .await
            .map_err(store_failure)
    }

    pub async fn create_route(
        &self,
        actor: &Actor,
        route: AlertRoute,
    ) -> Result<StoredRoute, AlertAdminError> {
        writable(actor, scope_org(&route.scope))?;
        may_route(route_actor(actor)?, &route).map_err(|_| AlertAdminError::Forbidden)?;
        let channel = self
            .alerts
            .channel(route.channel)
            .await
            .map_err(store_failure)?
            .filter(|channel| readable(actor, channel.owner_org).is_ok())
            .ok_or_else(|| invalid("channel", InvalidReason::Channel))?;
        if channel.owner_org.is_some() && channel.owner_org != scope_org(&route.scope) {
            return Err(invalid("channel", InvalidReason::Channel));
        }
        self.check_filter(route.filter.as_deref())?;
        if route
            .digest_interval
            .is_some_and(|d| d.is_zero() || d > DIGEST_MAX)
        {
            return Err(invalid("digest_interval", InvalidReason::Digest));
        }
        let stored = StoredRoute {
            id: self.ids.ulid(),
            route,
        };
        self.repo
            .create_route(&self.audit(actor), &stored)
            .await
            .map_err(store_failure)?;
        Ok(stored)
    }

    pub async fn routes(&self, actor: &Actor) -> Result<Vec<StoredRoute>, AlertAdminError> {
        let Some(reach) = alerts_reach(actor) else {
            return Ok(Vec::new());
        };
        Ok(self
            .repo
            .stored_routes(&reach)
            .await
            .map_err(store_failure)?
            .into_iter()
            .filter(|stored| readable(actor, scope_org(&stored.route.scope)).is_ok())
            .collect())
    }

    pub async fn delete_route(&self, actor: &Actor, id: Ulid) -> Result<(), AlertAdminError> {
        let stored = self
            .repo
            .stored_routes(&AdminReach::All)
            .await
            .map_err(store_failure)?
            .into_iter()
            .find(|stored| stored.id == id)
            .ok_or(AlertAdminError::NotFound)?;
        manageable(actor, scope_org(&stored.route.scope))?;
        self.repo
            .delete_route(&self.audit(actor), &stored)
            .await
            .map_err(store_failure)
    }

    pub async fn create_silence(
        &self,
        actor: &Actor,
        new: NewSilence,
    ) -> Result<StoredSilence, AlertAdminError> {
        writable(actor, scope_org(&new.scope))?;
        let as_route = AlertRoute {
            pattern: new.pattern,
            scope: new.scope,
            min_level: Level::Low,
            channel: ChannelId::new(Ulid::nil()),
            filter: None,
            enabled: true,
            digest_interval: None,
        };
        may_route(route_actor(actor)?, &as_route).map_err(|_| AlertAdminError::Forbidden)?;
        self.check_filter(new.filter.as_deref())?;
        let span = new.starts_at.duration_until(new.ends_at);
        let longest = jiff::SignedDuration::try_from(SILENCE_MAX).unwrap_or_default();
        if span <= jiff::SignedDuration::ZERO || span > longest {
            return Err(invalid("ends_at", InvalidReason::Window));
        }
        if new
            .reason
            .as_ref()
            .is_some_and(|reason| reason.chars().count() > REASON_MAX_CHARS)
        {
            return Err(invalid("reason", InvalidReason::Reason));
        }
        let stored = StoredSilence {
            id: self.ids.ulid(),
            silence: Silence {
                pattern: new.pattern,
                scope: new.scope,
                filter: new.filter,
                starts_at: new.starts_at,
                ends_at: new.ends_at,
            },
            created_by: actor.audit_id.clone(),
            reason: new.reason,
        };
        self.repo
            .create_silence(&self.audit(actor), &stored)
            .await
            .map_err(store_failure)?;
        Ok(stored)
    }

    pub async fn silences(&self, actor: &Actor) -> Result<Vec<StoredSilence>, AlertAdminError> {
        let Some(reach) = alerts_reach(actor) else {
            return Ok(Vec::new());
        };
        Ok(self
            .repo
            .stored_silences(&reach)
            .await
            .map_err(store_failure)?
            .into_iter()
            .filter(|stored| readable(actor, scope_org(&stored.silence.scope)).is_ok())
            .collect())
    }

    pub async fn delete_silence(&self, actor: &Actor, id: Ulid) -> Result<(), AlertAdminError> {
        let stored = self
            .repo
            .stored_silences(&AdminReach::All)
            .await
            .map_err(store_failure)?
            .into_iter()
            .find(|stored| stored.id == id)
            .ok_or(AlertAdminError::NotFound)?;
        manageable(actor, scope_org(&stored.silence.scope))?;
        self.repo
            .delete_silence(&self.audit(actor), &stored)
            .await
            .map_err(store_failure)
    }
}

const TEST_BUCKET: TokenBucket = TokenBucket {
    capacity: 3,
    refill_per_s: 1.0 / 30.0,
};
const HISTORY_DEFAULT: u32 = 50;
const HISTORY_MAX: u32 = 200;
const TEMPLATE_MAX_CHARS: usize = 64;
const EVENTS: [&str; 4] = [
    super::email_events::USER_INVITED,
    super::email_events::KEY_CREATED,
    super::email_events::BUDGET_ALERTS,
    super::email_events::KEY_ROTATED,
];

/// How a channel test ended; the code is all a caller learns.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TestResult {
    Delivered,
    Failed,
}

impl TestResult {
    pub fn code(self) -> &'static str {
        match self {
            TestResult::Delivered => "delivered",
            TestResult::Failed => "failed",
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct ChannelPatch {
    pub config: Option<Value>,
    pub credential: Option<Option<CredentialId>>,
    pub active: Option<bool>,
}

fn seconds_in(value: &Value, key: &str, low: u64, high: u64) -> bool {
    value
        .get(key)
        .and_then(Value::as_u64)
        .is_some_and(|n| (low..=high).contains(&n))
}

fn thresholds_ok(value: &Value) -> bool {
    let Some(list) = value.get("thresholds_pct").and_then(Value::as_array) else {
        return false;
    };
    let pcts: Vec<u64> = list.iter().filter_map(Value::as_u64).collect();
    pcts.len() == list.len()
        && (1..=8).contains(&pcts.len())
        && pcts.iter().all(|p| (1..=100).contains(p))
        && pcts.windows(2).all(|w| matches!(w, [a, b] if a < b))
}

/// The detector names and what each accepts; `org_scoped` detectors may be set per organization.
fn detector_valid(detector: &str, settings: &Value) -> Result<bool, AlertAdminError> {
    let keys = settings.as_object().map_or(0, serde_json::Map::len);
    let (ok, org_scoped, expected) = match detector {
        "outage" | "slow" => (seconds_in(settings, "every_s", 5, 3600), false, 1),
        "hanging" => (
            seconds_in(settings, "every_s", 5, 3600) && seconds_in(settings, "after_s", 30, 86_400),
            false,
            2,
        ),
        "budget_alerts" => (thresholds_ok(settings), true, 1),
        _ => return Err(invalid("detector", InvalidReason::Detector)),
    };
    if ok && keys == expected {
        Ok(org_scoped)
    } else {
        Err(invalid("settings", InvalidReason::DetectorSetting))
    }
}

impl AlertAdmin {
    fn check_channel_config(
        &self,
        kind: ChannelKind,
        config: &Value,
        org: Option<OrgId>,
    ) -> Result<(), AlertAdminError> {
        if !config.is_object() {
            return Err(invalid("config", InvalidReason::Config));
        }
        if inline_secret_path(config).is_some() {
            return Err(invalid("config", InvalidReason::InlineSecret));
        }
        if let Some(feature) = channel_feature(kind) {
            let scope = org.map_or_else(|| "platform".to_owned(), |org| org.to_string());
            if self.gate.runtime(feature, &scope) != RuntimeDecision::Allowed {
                return Err(AlertAdminError::LicenseRequired(feature));
            }
        }
        Ok(())
    }

    async fn channel_of(
        &self,
        actor: &Actor,
        id: ChannelId,
    ) -> Result<ChannelRow, AlertAdminError> {
        let row = self
            .alerts
            .channel(id)
            .await
            .map_err(store_failure)?
            .ok_or(AlertAdminError::NotFound)?;
        manageable(actor, row.owner_org)?;
        Ok(row)
    }

    /// One channel the caller may read; one it may not read is `NotFound`.
    pub async fn channel(
        &self,
        actor: &Actor,
        id: ChannelId,
    ) -> Result<ChannelRow, AlertAdminError> {
        let row = self
            .alerts
            .channel(id)
            .await
            .map_err(store_failure)?
            .ok_or(AlertAdminError::NotFound)?;
        readable(actor, row.owner_org)?;
        Ok(row)
    }

    pub async fn update_channel(
        &self,
        actor: &Actor,
        id: ChannelId,
        patch: ChannelPatch,
    ) -> Result<ChannelRow, AlertAdminError> {
        let mut row = self.channel_of(actor, id).await?;
        if let Some(config) = patch.config {
            row.config = config;
        }
        if let Some(credential) = patch.credential {
            row.credential = credential;
        }
        if let Some(active) = patch.active {
            row.active = active;
        }
        self.check_channel_config(row.kind, &row.config, row.owner_org)?;
        self.extra
            .update_channel(&self.audit(actor), &row)
            .await
            .map_err(store_failure)?;
        Ok(row)
    }

    fn take_test_token(&self, channel: ChannelId) -> bool {
        let now = self.clock.now();
        let mut buckets = self
            .test_buckets
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let state = buckets
            .entry(channel)
            .or_insert_with(|| BucketState::full(&TEST_BUCKET, now));
        let (next, taken) = take(&TEST_BUCKET, *state, now);
        *state = next;
        taken
    }

    /// Sends one clearly marked synthetic alert to the stored channel. The channel is read from
    /// the store, never from the request; the attempt is counted against the rate limit whether
    /// it succeeds or not, and the call is audited with its result and nothing else.
    pub async fn test_channel(
        &self,
        actor: &Actor,
        id: ChannelId,
    ) -> Result<TestResult, AlertAdminError> {
        let row = self.channel_of(actor, id).await?;
        let audit = self.audit(actor);
        if !self.take_test_token(id) {
            self.extra
                .audit_channel_test(&audit, &row, "rate_limited")
                .await
                .map_err(store_failure)?;
            return Err(AlertAdminError::RateLimited);
        }
        if let Some(feature) = channel_feature(row.kind) {
            let scope = row
                .owner_org
                .map_or_else(|| "platform".to_owned(), |org| org.to_string());
            if self.gate.runtime(feature, &scope) != RuntimeDecision::Allowed {
                self.extra
                    .audit_channel_test(&audit, &row, "license_required")
                    .await
                    .map_err(store_failure)?;
                return Err(AlertAdminError::LicenseRequired(feature));
            }
        }
        let msg = RenderedAlert {
            alert_type: AlertType::OpsAlertChannelDown,
            level: Level::Low,
            title: "[TEST] alert channel test".to_owned(),
            body: "This is a test alert sent by an administrator. No action is needed.".to_owned(),
            dedup_key: format!("test:{}:{}", row.id, self.ids.ulid()),
            count: 1,
            resolved: false,
            budget_scope: None,
            key: None,
        };
        let result = match self.tester.send_test(&row, &msg).await {
            Ok(()) => TestResult::Delivered,
            Err(_) => TestResult::Failed,
        };
        self.extra
            .audit_channel_test(&audit, &row, result.code())
            .await
            .map_err(store_failure)?;
        Ok(result)
    }

    /// The newest deliveries, never a body or a recipient, to the channels of the caller's visible
    /// scope (`admin_reach(Alerts)`): every channel for a platform reader, the channels of each
    /// organization it reads otherwise. A caller that reads no alerts is refused.
    pub async fn history(
        &self,
        actor: &Actor,
        limit: Option<u32>,
    ) -> Result<Vec<HistoryRow>, AlertAdminError> {
        let reach = alerts_reach(actor).ok_or(AlertAdminError::Forbidden)?;
        let limit = match limit {
            None => HISTORY_DEFAULT,
            Some(limit) if (1..=HISTORY_MAX).contains(&limit) => limit,
            Some(_) => return Err(invalid("limit", InvalidReason::Limit)),
        };
        self.extra
            .history(&reach, limit)
            .await
            .map_err(store_failure)
    }

    pub async fn detector_settings(
        &self,
        actor: &Actor,
    ) -> Result<Vec<DetectorSetting>, AlertAdminError> {
        let Some(reach) = alerts_reach(actor) else {
            return Ok(Vec::new());
        };
        Ok(self
            .extra
            .detector_settings(&reach)
            .await
            .map_err(store_failure)?
            .into_iter()
            .filter(|setting| readable(actor, setting.org).is_ok())
            .collect())
    }

    /// Platform detectors are set by a platform admin; an organization admin may only set the
    /// budget thresholds of its own organization.
    pub async fn set_detector_setting(
        &self,
        actor: &Actor,
        detector: &str,
        org: Option<OrgId>,
        settings: Value,
    ) -> Result<DetectorSetting, AlertAdminError> {
        writable(actor, org)?;
        let org_scoped = detector_valid(detector, &settings)?;
        if org.is_some() && !org_scoped {
            return Err(AlertAdminError::Forbidden);
        }
        let setting = DetectorSetting {
            detector: detector.to_owned(),
            org,
            settings,
        };
        self.extra
            .set_detector_setting(&self.audit(actor), &setting)
            .await
            .map_err(store_failure)?;
        Ok(setting)
    }

    pub async fn email_event_settings(
        &self,
        actor: &Actor,
        org: Option<OrgId>,
    ) -> Result<Vec<EmailEventRow>, AlertAdminError> {
        readable(actor, org)?;
        self.extra.email_events(org).await.map_err(store_failure)
    }

    /// Switches an event mail on or off. A custom template is branding and needs its license.
    pub async fn set_email_event(
        &self,
        actor: &Actor,
        org: Option<OrgId>,
        event: &str,
        enabled: bool,
        template: Option<String>,
    ) -> Result<EmailEventRow, AlertAdminError> {
        writable(actor, org)?;
        if !EVENTS.contains(&event) {
            return Err(invalid("event", InvalidReason::EmailEvent));
        }
        if let Some(name) = &template {
            let plain =
                |c: char| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '_' || c == '-';
            if name.is_empty()
                || name.chars().count() > TEMPLATE_MAX_CHARS
                || !name.chars().all(plain)
            {
                return Err(invalid("template", InvalidReason::Template));
            }
            let scope = org.map_or_else(|| "platform".to_owned(), |org| org.to_string());
            if self.gate.runtime(FeatureId::EmailBranding, &scope) != RuntimeDecision::Allowed {
                return Err(AlertAdminError::LicenseRequired(FeatureId::EmailBranding));
            }
        }
        let row = EmailEventRow {
            event: event.to_owned(),
            enabled,
            template,
        };
        self.extra
            .set_email_event(&self.audit(actor), org, &row)
            .await
            .map_err(store_failure)?;
        Ok(row)
    }

    pub async fn reset_email_events(
        &self,
        actor: &Actor,
        org: Option<OrgId>,
    ) -> Result<(), AlertAdminError> {
        writable(actor, org)?;
        self.extra
            .reset_email_events(&self.audit(actor), org)
            .await
            .map_err(store_failure)
    }
}
