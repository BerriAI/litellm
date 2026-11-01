//! ApiKey lifecycle (§6.1, §6.6). `Blocked` carries a non-empty set of reasons:
//! a key is blocked iff the set is non-empty, and each reason is removed
//! independently (restoring a user must not lift an admin block).

use std::collections::BTreeSet;
use std::str::FromStr;

use serde::{Deserialize, Serialize};

use super::InvalidTransition;
use crate::UnknownVariant;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BlockReason {
    Admin,
    OwnerDisabled,
}

impl BlockReason {
    pub fn name(&self) -> &'static str {
        match self {
            Self::Admin => "admin",
            Self::OwnerDisabled => "owner_disabled",
        }
    }
}

impl FromStr for BlockReason {
    type Err = UnknownVariant;

    fn from_str(s: &str) -> Result<BlockReason, UnknownVariant> {
        [Self::Admin, Self::OwnerDisabled]
            .into_iter()
            .find(|reason| reason.name() == s)
            .ok_or_else(|| UnknownVariant(s.to_owned()))
    }
}

/// Rejected when deserializing an empty reason set.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
#[error("block reasons must not be empty")]
pub struct EmptyBlockReasons;

/// Non-empty set of block reasons.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(try_from = "Vec<BlockReason>", into = "Vec<BlockReason>")]
pub struct BlockReasons(BTreeSet<BlockReason>);

impl BlockReasons {
    pub fn single(reason: BlockReason) -> Self {
        Self(BTreeSet::from([reason]))
    }

    pub fn contains(&self, reason: BlockReason) -> bool {
        self.0.contains(&reason)
    }

    pub fn iter(&self) -> impl Iterator<Item = &BlockReason> {
        self.0.iter()
    }

    /// The set plus `reason` (unchanged if already present).
    pub fn with(&self, reason: BlockReason) -> Self {
        let mut set = self.0.clone();
        set.insert(reason);
        Self(set)
    }

    /// The set minus `reason`; `None` when nothing remains.
    pub fn without(&self, reason: BlockReason) -> Option<Self> {
        let mut set = self.0.clone();
        set.remove(&reason);
        (!set.is_empty()).then_some(Self(set))
    }
}

impl TryFrom<Vec<BlockReason>> for BlockReasons {
    type Error = EmptyBlockReasons;

    fn try_from(reasons: Vec<BlockReason>) -> Result<Self, Self::Error> {
        if reasons.is_empty() {
            return Err(EmptyBlockReasons);
        }
        Ok(Self(reasons.into_iter().collect()))
    }
}

impl From<BlockReasons> for Vec<BlockReason> {
    fn from(reasons: BlockReasons) -> Self {
        reasons.0.into_iter().collect()
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ApiKeyState {
    PendingClaim,
    Active,
    Rotating,
    Blocked(BlockReasons),
    Expired,
    Revoked,
}

/// The `state` column of a persisted key; block reasons live in their own column.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ApiKeyStatus {
    PendingClaim,
    Active,
    Rotating,
    Blocked,
    Expired,
    Revoked,
}

impl ApiKeyStatus {
    pub fn name(&self) -> &'static str {
        match self {
            Self::PendingClaim => "pending_claim",
            Self::Active => "active",
            Self::Rotating => "rotating",
            Self::Blocked => "blocked",
            Self::Expired => "expired",
            Self::Revoked => "revoked",
        }
    }
}

impl FromStr for ApiKeyStatus {
    type Err = UnknownVariant;

    fn from_str(s: &str) -> Result<ApiKeyStatus, UnknownVariant> {
        [
            Self::PendingClaim,
            Self::Active,
            Self::Rotating,
            Self::Blocked,
            Self::Expired,
            Self::Revoked,
        ]
        .into_iter()
        .find(|status| status.name() == s)
        .ok_or_else(|| UnknownVariant(s.to_owned()))
    }
}

/// A status and reason list that do not describe one `ApiKeyState`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum ApiKeyPartsError {
    #[error("blocked key has no block reasons")]
    BlockedWithoutReasons,
    #[error("block reasons on a key that is not blocked")]
    ReasonsOnNonBlocked,
}

impl ApiKeyState {
    pub fn can_authenticate(&self) -> bool {
        matches!(self, Self::Active | Self::Rotating)
    }

    pub fn is_terminal(&self) -> bool {
        matches!(self, Self::Expired | Self::Revoked)
    }

    pub fn name(&self) -> &'static str {
        match self {
            Self::PendingClaim => "pending_claim",
            Self::Active => "active",
            Self::Rotating => "rotating",
            Self::Blocked(_) => "blocked",
            Self::Expired => "expired",
            Self::Revoked => "revoked",
        }
    }

    /// The `state` column value and the sorted `block_reasons` column.
    pub fn to_parts(&self) -> (ApiKeyStatus, Vec<BlockReason>) {
        match self {
            Self::PendingClaim => (ApiKeyStatus::PendingClaim, Vec::new()),
            Self::Active => (ApiKeyStatus::Active, Vec::new()),
            Self::Rotating => (ApiKeyStatus::Rotating, Vec::new()),
            Self::Blocked(reasons) => (ApiKeyStatus::Blocked, reasons.iter().copied().collect()),
            Self::Expired => (ApiKeyStatus::Expired, Vec::new()),
            Self::Revoked => (ApiKeyStatus::Revoked, Vec::new()),
        }
    }

    /// `Blocked` needs a non-empty reason list; every other status needs none.
    pub fn from_parts(
        status: ApiKeyStatus,
        reasons: Vec<BlockReason>,
    ) -> Result<ApiKeyState, ApiKeyPartsError> {
        match (status, reasons.is_empty()) {
            (ApiKeyStatus::Blocked, _) => BlockReasons::try_from(reasons)
                .map(Self::Blocked)
                .map_err(|_| ApiKeyPartsError::BlockedWithoutReasons),
            (_, false) => Err(ApiKeyPartsError::ReasonsOnNonBlocked),
            (ApiKeyStatus::PendingClaim, true) => Ok(Self::PendingClaim),
            (ApiKeyStatus::Active, true) => Ok(Self::Active),
            (ApiKeyStatus::Rotating, true) => Ok(Self::Rotating),
            (ApiKeyStatus::Expired, true) => Ok(Self::Expired),
            (ApiKeyStatus::Revoked, true) => Ok(Self::Revoked),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ApiKeyEvent {
    Claim,
    ClaimExpired,
    CancelClaim,
    Rotate,
    GraceElapsed,
    Revoke,
    Block(BlockReason),
    Unblock(BlockReason),
    Expire,
}

impl ApiKeyEvent {
    pub fn name(&self) -> &'static str {
        match self {
            Self::Claim => "claim",
            Self::ClaimExpired => "claim_expired",
            Self::CancelClaim => "cancel_claim",
            Self::Rotate => "rotate",
            Self::GraceElapsed => "grace_elapsed",
            Self::Revoke => "revoke",
            Self::Block(_) => "block",
            Self::Unblock(_) => "unblock",
            Self::Expire => "expire",
        }
    }
}

/// Why a lifecycle cascade (§6.1) touches a live key.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KeyCascade {
    /// Team deletion with `cascade=revoke`, member removal, organization deletion.
    Revoke,
    /// The key's owner user is disabled.
    OwnerDisabled,
}

impl KeyCascade {
    /// The event this cascade applies to a key in `from`. A pending claim is cancelled (it
    /// never authenticates and has no secret yet); any other key is revoked, or blocked with
    /// `owner_disabled` (which [`transition`] turns into a revocation for a rotating key).
    pub fn event(&self, from: &ApiKeyState) -> ApiKeyEvent {
        match (self, from) {
            (_, ApiKeyState::PendingClaim) => ApiKeyEvent::CancelClaim,
            (KeyCascade::Revoke, _) => ApiKeyEvent::Revoke,
            (KeyCascade::OwnerDisabled, _) => ApiKeyEvent::Block(BlockReason::OwnerDisabled),
        }
    }
}

pub fn transition(
    from: &ApiKeyState,
    event: &ApiKeyEvent,
) -> Result<ApiKeyState, InvalidTransition> {
    use ApiKeyEvent as E;
    use ApiKeyState as S;
    match (from, event) {
        (S::PendingClaim, E::Claim) => Ok(S::Active),
        (S::PendingClaim, E::ClaimExpired) => Ok(S::Expired),
        (S::PendingClaim, E::CancelClaim) => Ok(S::Revoked),
        (S::Active, E::Rotate) => Ok(S::Rotating),
        (S::Active | S::Rotating | S::Blocked(_), E::Revoke) => Ok(S::Revoked),
        (S::Active | S::Blocked(_), E::Expire) => Ok(S::Expired),
        (S::Rotating, E::GraceElapsed) => Ok(S::Expired),
        (S::Active, E::Block(r)) => Ok(S::Blocked(BlockReasons::single(*r))),
        (S::Blocked(rs), E::Block(r)) => Ok(S::Blocked(rs.with(*r))),
        // A rotating predecessor is already superseded: a block revokes it outright
        // so it cannot keep authenticating through the grace period (§6.6).
        (S::Rotating, E::Block(_)) => Ok(S::Revoked),
        (S::Blocked(rs), E::Unblock(r)) if rs.contains(*r) => {
            Ok(rs.without(*r).map_or(S::Active, S::Blocked))
        }
        _ => Err(InvalidTransition {
            from: from.name(),
            event: event.name(),
        }),
    }
}
