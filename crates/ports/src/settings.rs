//! Typed settings rows and the console's branding images (design §8.11.9; plan P10 Task 33, D18).

use std::future::Future;

use litellm_domain::admin::settings::OrgBounds;
use litellm_domain::ids::{OrgId, TeamId};

use crate::tenancy::{AuditEntry, TenancyError};

/// A settings row: its JSON value and version.
#[derive(Debug, Clone, PartialEq)]
pub struct StoredSetting {
    pub value: serde_json::Value,
    pub version: u64,
}

/// One branding image.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StoredAsset {
    pub content_type: String,
    pub bytes: Vec<u8>,
    pub etag: String,
}

/// Which image: the console's logo or its favicon.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AssetKind {
    Logo,
    Favicon,
}

impl AssetKind {
    pub fn name(self) -> &'static str {
        match self {
            AssetKind::Logo => "logo",
            AssetKind::Favicon => "favicon",
        }
    }
}

pub trait SettingsRepo: Send + Sync {
    /// The row of `(namespace, org, team)`, if any; global rows have neither.
    fn get(
        &self,
        namespace: &str,
        org: Option<OrgId>,
        team: Option<TeamId>,
    ) -> impl Future<Output = Result<Option<StoredSetting>, TenancyError>> + Send;

    /// Creates the row (`expected_version = None`, `Conflict` if it exists) or replaces its value
    /// at `expected_version`; audits the write; bumps the configuration revision of its scope when
    /// `affects_requests` (the global row for a global setting, the organization's otherwise).
    /// Returns the new version.
    #[allow(clippy::too_many_arguments)] // the audit entry, the row key (3), the value, its version and the revision flag
    fn put(
        &self,
        audit: &AuditEntry,
        namespace: &str,
        org: Option<OrgId>,
        team: Option<TeamId>,
        value: &serde_json::Value,
        expected_version: Option<u64>,
        affects_requests: bool,
    ) -> impl Future<Output = Result<u64, TenancyError>> + Send;

    /// The ceilings of a live organization (its limit policy and model allowlist); `NotFound` if
    /// it is missing or deleted.
    fn org_bounds(
        &self,
        org: OrgId,
    ) -> impl Future<Output = Result<OrgBounds, TenancyError>> + Send;

    /// The organization of the live team `team`; `None` when there is no such team.
    fn team_org(
        &self,
        team: TeamId,
    ) -> impl Future<Output = Result<Option<OrgId>, TenancyError>> + Send;

    fn asset(
        &self,
        kind: AssetKind,
    ) -> impl Future<Output = Result<Option<StoredAsset>, TenancyError>> + Send;

    /// Replaces the image (audited); the one place a logo or favicon lives.
    fn put_asset(
        &self,
        audit: &AuditEntry,
        kind: AssetKind,
        asset: &StoredAsset,
    ) -> impl Future<Output = Result<(), TenancyError>> + Send;
}
