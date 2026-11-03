//! Numeric license limits and their enforcement points (§8.17.9); `None` means unlimited.

use std::collections::BTreeMap;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Limits {
    pub max_users: Option<u64>,
    pub max_orgs: Option<u64>,
    pub max_teams: Option<u64>,
    pub max_idp_users: Option<u64>,
}

impl Limits {
    pub const MAX_USERS: &str = "max_users";
    pub const MAX_ORGS: &str = "max_orgs";
    pub const MAX_TEAMS: &str = "max_teams";
    pub const MAX_IDP_USERS: &str = "max_idp_users";
    pub const NAMES: [&str; 4] = [
        Self::MAX_USERS,
        Self::MAX_ORGS,
        Self::MAX_TEAMS,
        Self::MAX_IDP_USERS,
    ];

    fn cap(&self, counter: &LimitCounter) -> Option<u64> {
        match counter {
            LimitCounter::Users => self.max_users,
            LimitCounter::Orgs => self.max_orgs,
            LimitCounter::Teams => self.max_teams,
            LimitCounter::IdpUsers => self.max_idp_users,
            LimitCounter::AutoRouter(_) => None,
        }
    }
}

/// A `license_usage` row.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum LimitCounter {
    Users,
    Orgs,
    Teams,
    IdpUsers,
    AutoRouter(String),
}

impl LimitCounter {
    pub fn name(&self) -> String {
        match self {
            Self::Users => "users".to_owned(),
            Self::Orgs => "orgs".to_owned(),
            Self::Teams => "teams".to_owned(),
            Self::IdpUsers => "idp_users".to_owned(),
            Self::AutoRouter(capability) => format!("auto_router:{capability}"),
        }
    }
}

/// The write transactions that bump a usage counter (§8.17.9 table).
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum LimitPoint {
    ScimProvision,
    ScimReactivate,
    ScimBulk,
    ControlledJit,
    JwtUpsert,
    NewControlledLink,
    AdminCreateUser,
    InviteUser,
    PlatformOidcJit,
    CreateOrg,
    CreateTeamAdmin,
    CreateTeamScim,
    AutoRouterCreate { capability: String },
}

impl LimitPoint {
    /// Controlled channels refuse to cross a limit; core channels cross it and enter `over_limit`.
    fn hard(&self) -> bool {
        match self {
            Self::ScimProvision
            | Self::ScimReactivate
            | Self::ScimBulk
            | Self::ControlledJit
            | Self::JwtUpsert
            | Self::NewControlledLink
            | Self::CreateTeamScim
            | Self::AutoRouterCreate { .. } => true,
            Self::AdminCreateUser
            | Self::InviteUser
            | Self::PlatformOidcJit
            | Self::CreateOrg
            | Self::CreateTeamAdmin => false,
        }
    }
}

pub fn counters_for(point: &LimitPoint) -> Vec<LimitCounter> {
    match point {
        LimitPoint::ScimProvision
        | LimitPoint::ScimReactivate
        | LimitPoint::ScimBulk
        | LimitPoint::ControlledJit
        | LimitPoint::JwtUpsert => vec![LimitCounter::Users, LimitCounter::IdpUsers],
        LimitPoint::NewControlledLink => vec![LimitCounter::IdpUsers],
        LimitPoint::AdminCreateUser | LimitPoint::InviteUser | LimitPoint::PlatformOidcJit => {
            vec![LimitCounter::Users]
        }
        LimitPoint::CreateOrg => vec![LimitCounter::Orgs],
        LimitPoint::CreateTeamAdmin | LimitPoint::CreateTeamScim => vec![LimitCounter::Teams],
        LimitPoint::AutoRouterCreate { capability } => {
            vec![LimitCounter::AutoRouter(capability.clone())]
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LimitOutcome {
    Allow,
    AllowOverLimit { counter: LimitCounter },
    Reject { counter: LimitCounter },
}

/// Without an `auto_router` entitlement each capability may be held by one auto router.
const UNLICENSED_AUTO_ROUTER_CAP: u64 = 1;

/// Counter values after the write's increment. The four core rows always exist in
/// `license_usage`, so they are required fields; an auto-router capability missing from
/// the map fails closed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UsageAfter {
    pub users: u64,
    pub orgs: u64,
    pub teams: u64,
    pub idp_users: u64,
    pub auto_router: BTreeMap<String, u64>,
}

impl UsageAfter {
    fn value(&self, counter: &LimitCounter) -> Option<u64> {
        match counter {
            LimitCounter::Users => Some(self.users),
            LimitCounter::Orgs => Some(self.orgs),
            LimitCounter::Teams => Some(self.teams),
            LimitCounter::IdpUsers => Some(self.idp_users),
            LimitCounter::AutoRouter(capability) => self.auto_router.get(capability).copied(),
        }
    }
}

/// The most `counter` may reach; `None` is unlimited.
pub fn counter_cap(
    counter: &LimitCounter,
    limits: Option<&Limits>,
    auto_router_entitled: bool,
) -> Option<u64> {
    match counter {
        LimitCounter::AutoRouter(_) => {
            (!auto_router_entitled).then_some(UNLICENSED_AUTO_ROUTER_CAP)
        }
        _ => limits.and_then(|l| l.cap(counter)),
    }
}

/// `limits = None` is community: no limits apply except the unlicensed auto-router cap.
pub fn limit_outcome(
    point: &LimitPoint,
    after: &UsageAfter,
    limits: Option<&Limits>,
    auto_router_entitled: bool,
) -> LimitOutcome {
    let exceeded = counters_for(point).into_iter().find(|c| {
        counter_cap(c, limits, auto_router_entitled)
            .is_some_and(|cap| after.value(c).is_none_or(|v| v > cap))
    });
    match exceeded {
        None => LimitOutcome::Allow,
        Some(counter) if point.hard() => LimitOutcome::Reject { counter },
        Some(counter) => LimitOutcome::AllowOverLimit { counter },
    }
}

/// Whether any core counter (`users`, `orgs`, `teams`) is above its limit (`over_limit_since`).
pub fn over_limit(after: &UsageAfter, limits: &Limits) -> bool {
    [
        (after.users, limits.max_users),
        (after.orgs, limits.max_orgs),
        (after.teams, limits.max_teams),
    ]
    .into_iter()
    .any(|(value, cap)| cap.is_some_and(|cap| value > cap))
}
