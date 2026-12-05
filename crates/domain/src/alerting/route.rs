//! Route selection and authorization (§8.22.3): which channels an alert goes to and who may
//! configure a route for which alert type.

use std::time::Duration;

use crate::alerting::types::{AlertType, Level};
use crate::ids::{ChannelId, OrgId, TeamId};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AlertPattern {
    Any,
    Type(AlertType),
}

impl AlertPattern {
    pub(crate) fn covers(&self, t: AlertType) -> bool {
        match self {
            AlertPattern::Any => true,
            AlertPattern::Type(want) => *want == t,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RouteScope {
    Global,
    Org(OrgId),
    Team { org: OrgId, team: TeamId },
}

/// An alert as the router sees it: its type, level and owning organization and team.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Alert {
    pub alert_type: AlertType,
    pub level: Level,
    pub org: Option<OrgId>,
    pub team: Option<TeamId>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AlertRoute {
    pub pattern: AlertPattern,
    pub scope: RouteScope,
    pub min_level: Level,
    pub channel: ChannelId,
    /// CEL source; evaluated by the caller through the `filter_ok` hook.
    pub filter: Option<String>,
    pub enabled: bool,
    /// Alerts of one type and owner inside this interval collapse into one summary.
    pub digest_interval: Option<Duration>,
}

impl RouteScope {
    pub(crate) fn covers(&self, a: &Alert) -> bool {
        match self {
            RouteScope::Global => true,
            RouteScope::Org(org) => a.org == Some(*org),
            RouteScope::Team { org, team } => a.org == Some(*org) && a.team == Some(*team),
        }
    }
}

/// An enabled route matches when type, scope, minimum level and the CEL filter all agree.
pub fn matches(r: &AlertRoute, a: &Alert, filter_ok: &dyn Fn(&str, &Alert) -> bool) -> bool {
    r.enabled
        && r.pattern.covers(a.alert_type)
        && r.scope.covers(a)
        && a.level >= r.min_level
        && r.filter.as_deref().is_none_or(|f| filter_ok(f, a))
}

/// The channels to deliver to, in route order; a channel hit by several routes appears once.
pub fn select(
    routes: &[AlertRoute],
    a: &Alert,
    filter_ok: &dyn Fn(&str, &Alert) -> bool,
) -> Vec<ChannelId> {
    routes
        .iter()
        .filter(|r| matches(r, a, filter_ok))
        .fold(Vec::new(), |mut channels, r| {
            if !channels.contains(&r.channel) {
                channels.push(r.channel);
            }
            channels
        })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RouteActor {
    PlatformAdmin,
    OrgAdmin(OrgId),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum RouteForbidden {
    #[error("only a platform admin may configure routes for {0:?} alerts")]
    PlatformAlert(AlertType),
    #[error("an org admin may not configure a wildcard route")]
    WildcardNotAllowed,
    #[error("an org admin may only configure routes scoped to their own organization")]
    ForeignScope,
}

/// Alerts an organization owns: its budgets, its key, team and user changes and the outages,
/// errors and cooldowns of its private deployments. Everything else is platform level.
fn org_configurable(t: AlertType) -> bool {
    matches!(
        t,
        AlertType::BudgetAlerts
            | AlertType::UserSpendThresholds
            | AlertType::UserSpendAnomalies
            | AlertType::LlmExceptions
            | AlertType::LlmTooSlow
            | AlertType::LlmRequestsHanging
            | AlertType::CooldownDeployment
            | AlertType::OutageAlerts
            | AlertType::RegionOutageAlerts
            | AlertType::NewVirtualKeyCreated
            | AlertType::VirtualKeyUpdated
            | AlertType::VirtualKeyDeleted
            | AlertType::KeyRotated
            | AlertType::NewTeamCreated
            | AlertType::TeamUpdated
            | AlertType::TeamDeleted
            | AlertType::NewInternalUserCreated
            | AlertType::InternalUserUpdated
            | AlertType::InternalUserDeleted
    )
}

pub fn may_route(actor: RouteActor, r: &AlertRoute) -> Result<(), RouteForbidden> {
    let RouteActor::OrgAdmin(own) = actor else {
        return Ok(());
    };
    match r.pattern {
        AlertPattern::Any => return Err(RouteForbidden::WildcardNotAllowed),
        AlertPattern::Type(t) if !org_configurable(t) => {
            return Err(RouteForbidden::PlatformAlert(t));
        }
        AlertPattern::Type(_) => {}
    }
    match r.scope {
        RouteScope::Org(org) | RouteScope::Team { org, .. } if org == own => Ok(()),
        RouteScope::Global | RouteScope::Org(_) | RouteScope::Team { .. } => {
            Err(RouteForbidden::ForeignScope)
        }
    }
}
