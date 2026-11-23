//! Management use cases of alert channels, routes and silences (design §8.22.6, §8.11.9).
//!
//! The authorization target of every use case is built from the stored rows, never from the
//! request. A row the caller cannot read is `NotFound`, exactly like one that does not exist.
//! A channel only ever carries the id of its credential, so neither a response nor an audit
//! record can hold a secret. A global route reaches platform channels only and an organization
//! route reaches its own channels or the platform's, so no alert crosses to another tenant.

use std::sync::Arc;
use std::time::Duration;

use jiff::Timestamp;
use litellm_domain::alerting::{
    AlertPattern, AlertRoute, Level, RouteActor, RouteScope, Silence, may_route,
};
use litellm_domain::authz::{
    Action, AdminResource, Decision, DenyReason, Role, RoleScope, Target, authorize,
};
use litellm_domain::ids::{ChannelId, CredentialId, EventId, OrgId};
use litellm_domain::integrations::binding::inline_secret_path;
use litellm_domain::license::feature::FeatureId;
use litellm_ports::alerting::{
    AlertAdminRepo, AlertFilter, AlertRepo, ChannelKind, ChannelRow, StoredRoute, StoredSilence,
};
use litellm_ports::clock::IdGen;
use litellm_ports::integration::RepoError;
use litellm_ports::tenancy::Actor;
use serde_json::Value;
use ulid::Ulid;

use super::email_events::channel_feature;
use crate::admin::tenancy::audit_entry;
use crate::license::{RuntimeDecision, RuntimeGate};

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

pub struct AlertAdmin {
    repo: Arc<dyn AlertAdminRepo>,
    alerts: Arc<dyn AlertRepo>,
    filter: Arc<dyn AlertFilter>,
    gate: Arc<dyn RuntimeGate>,
    ids: Arc<dyn IdGen>,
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
    pub fn new(
        repo: Arc<dyn AlertAdminRepo>,
        alerts: Arc<dyn AlertRepo>,
        filter: Arc<dyn AlertFilter>,
        gate: Arc<dyn RuntimeGate>,
        ids: Arc<dyn IdGen>,
    ) -> AlertAdmin {
        AlertAdmin {
            repo,
            alerts,
            filter,
            gate,
            ids,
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
        if !new.config.is_object() {
            return Err(invalid("config", InvalidReason::Config));
        }
        if inline_secret_path(&new.config).is_some() {
            return Err(invalid("config", InvalidReason::InlineSecret));
        }
        if let Some(feature) = channel_feature(new.kind) {
            let scope = new
                .owner_org
                .map_or_else(|| "platform".to_owned(), |org| org.to_string());
            if self.gate.runtime(feature, &scope) != RuntimeDecision::Allowed {
                return Err(AlertAdminError::LicenseRequired(feature));
            }
        }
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
        Ok(self
            .repo
            .channels()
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
        Ok(self
            .repo
            .stored_routes()
            .await
            .map_err(store_failure)?
            .into_iter()
            .filter(|stored| readable(actor, scope_org(&stored.route.scope)).is_ok())
            .collect())
    }

    pub async fn delete_route(&self, actor: &Actor, id: Ulid) -> Result<(), AlertAdminError> {
        let stored = self
            .repo
            .stored_routes()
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
        Ok(self
            .repo
            .stored_silences()
            .await
            .map_err(store_failure)?
            .into_iter()
            .filter(|stored| readable(actor, scope_org(&stored.silence.scope)).is_ok())
            .collect())
    }

    pub async fn delete_silence(&self, actor: &Actor, id: Ulid) -> Result<(), AlertAdminError> {
        let stored = self
            .repo
            .stored_silences()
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
