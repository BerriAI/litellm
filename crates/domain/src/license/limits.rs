//! Numeric license limits (§8.17.9); `None` means unlimited for that counter.

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Limits {
    pub max_users: Option<u64>,
    pub max_orgs: Option<u64>,
    pub max_teams: Option<u64>,
    pub max_idp_users: Option<u64>,
}
