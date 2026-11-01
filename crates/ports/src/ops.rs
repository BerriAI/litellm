//! Process roles: which planes and background jobs an instance runs.

use std::str::FromStr;

use litellm_domain::UnknownVariant;
use serde::{Deserialize, Serialize};

/// The role an instance is started with.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum Role {
    All,
    DataPlane,
    Admin,
}

impl Role {
    pub fn name(&self) -> &'static str {
        match self {
            Self::All => "all",
            Self::DataPlane => "data-plane",
            Self::Admin => "admin",
        }
    }

    /// Whether this role elects and runs admin-only background jobs.
    pub fn runs_admin_jobs(&self) -> bool {
        matches!(self, Self::All | Self::Admin)
    }
}

impl FromStr for Role {
    type Err = UnknownVariant;

    fn from_str(s: &str) -> Result<Role, UnknownVariant> {
        [Self::All, Self::DataPlane, Self::Admin]
            .into_iter()
            .find(|role| role.name() == s)
            .ok_or_else(|| UnknownVariant(s.to_owned()))
    }
}
