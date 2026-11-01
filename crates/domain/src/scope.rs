//! Scope shared by configuration revisions and credentials (design §7.3.5, §8.13).

use crate::ids::OrgId;

/// Where a configuration revision or a credential applies: the whole gateway or one organization.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ConfigScope {
    Global,
    Org(OrgId),
}
