//! Which agents a caller may reach (§8.23.7). Composition has no fail-open branch: a grant that
//! could not be read is `Unavailable` and denies everything.

use std::collections::BTreeSet;

use crate::ids::AgentId;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Restriction {
    Unrestricted,
    Restricted(BTreeSet<AgentId>),
    Unavailable,
}

impl Restriction {
    pub fn intersect(self, other: Restriction) -> Restriction {
        match (self, other) {
            (Restriction::Unavailable, _) | (_, Restriction::Unavailable) => {
                Restriction::Restricted(BTreeSet::new())
            }
            (Restriction::Unrestricted, other) | (other, Restriction::Unrestricted) => other,
            (Restriction::Restricted(a), Restriction::Restricted(b)) => {
                Restriction::Restricted(a.intersection(&b).copied().collect())
            }
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AccessSet {
    All,
    Only(BTreeSet<AgentId>),
}

impl AccessSet {
    pub fn allows(&self, agent: &AgentId) -> bool {
        match self {
            AccessSet::All => true,
            AccessSet::Only(ids) => ids.contains(agent),
        }
    }
}

/// The restrictions of the user and team an agent key echoes back as its invoking caller, `None`
/// for a header that was not echoed. They are intersected in, so they can only narrow.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct NarrowHeaders {
    pub user: Option<Restriction>,
    pub team: Option<Restriction>,
}

/// Key and team grants intersect, `default_deny` turns an unrestricted result into deny-all, and
/// the echoed caller then narrows what is left.
pub fn agent_access(
    key: Restriction,
    team: Restriction,
    default_deny: bool,
    agent_key_headers: &NarrowHeaders,
) -> AccessSet {
    let own = match key.intersect(team) {
        Restriction::Unrestricted if default_deny => Restriction::Restricted(BTreeSet::new()),
        own => own,
    };
    let narrowed = [&agent_key_headers.user, &agent_key_headers.team]
        .into_iter()
        .flatten()
        .fold(own, |acc, caller| acc.intersect(caller.clone()));
    match narrowed {
        Restriction::Unrestricted => AccessSet::All,
        Restriction::Restricted(ids) => AccessSet::Only(ids),
        Restriction::Unavailable => AccessSet::Only(BTreeSet::new()),
    }
}

/// What a managed agent's identity currently allows.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AgentIdentityStatus {
    pub active: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ManagedAgent {
    pub id: AgentId,
    pub enabled: bool,
}

/// A managed agent is reachable only when it is enabled, has an active identity and the caller
/// holds an explicit grant on it. Missing data denies.
pub fn managed_agent_allowed(
    agent: &ManagedAgent,
    identity: Option<&AgentIdentityStatus>,
    grants: &BTreeSet<AgentId>,
) -> bool {
    agent.enabled && identity.is_some_and(|identity| identity.active) && grants.contains(&agent.id)
}
