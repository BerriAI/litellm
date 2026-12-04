//! Which events a destination of a given scope may receive (§8.19.3).

use crate::ids::{ApiKeyId, OrgId, TeamId};
use crate::integrations::event::IntegrationEvent;
use crate::integrations::kind_gen::{IntegrationKind, ScopeLevel};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum IntegrationScope {
    Global,
    Org(OrgId),
    Team {
        org: OrgId,
        team: TeamId,
    },
    Key {
        org: OrgId,
        team: TeamId,
        key: ApiKeyId,
    },
}

/// Global destinations receive events of consenting organizations plus platform events that
/// carry no organization; every narrower scope receives only its own organization's stream.
pub fn delivers_to(
    scope: &IntegrationScope,
    ev: &IntegrationEvent,
    consented: &dyn Fn(OrgId) -> bool,
) -> bool {
    match (scope, ev.org) {
        (IntegrationScope::Global, None) => true,
        (IntegrationScope::Global, Some(org)) => consented(org),
        (_, None) => false,
        (IntegrationScope::Org(want), Some(org)) => *want == org,
        (IntegrationScope::Team { org: want, team }, Some(org)) => {
            *want == org && ev.team == Some(*team)
        }
        (IntegrationScope::Key { org: want, key, .. }, Some(org)) => {
            *want == org && ev.key == Some(*key)
        }
    }
}

impl IntegrationScope {
    pub fn level(&self) -> ScopeLevel {
        match self {
            IntegrationScope::Global => ScopeLevel::Global,
            IntegrationScope::Org(_) => ScopeLevel::Org,
            IntegrationScope::Team { .. } => ScopeLevel::Team,
            IntegrationScope::Key { .. } => ScopeLevel::Key,
        }
    }
}

impl IntegrationKind {
    /// Whether the manifest lets a destination of this kind live at `scope`'s level.
    pub fn allows_scope(self, scope: &IntegrationScope) -> bool {
        self.scopes().contains(&scope.level())
    }
}
