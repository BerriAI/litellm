//! The Redis session summary (design §8.26.3): a bounded, content-free tally of one client
//! session, written after settlement and read back by the session's owner only.

use futures_util::future::BoxFuture;
use litellm_domain::ids::{ApiKeyId, TeamId, UserId};
use rust_decimal::Decimal;
use rust_decimal::prelude::ToPrimitive;
use sha2::{Digest, Sha256};

/// Longest accepted session id, in characters.
pub const MAX_SESSION_ID_CHARS: usize = 256;
/// Longest stored model group name, in characters.
pub const MAX_SERVED_MODEL_CHARS: usize = 128;
/// How long a summary lives after its last write.
pub const SESSION_SUMMARY_TTL_SECONDS: u64 = 24 * 60 * 60;
/// Decimal places kept by the integer cost tally.
pub const COST_SCALE: u32 = 12;
const MAX_COST_UNITS_PER_WRITE: i64 = 1_000_000_000_000_000;
const DIGEST_BYTES: usize = 16;
const KEY_DOMAIN: &[u8] = b"litellm.session_summary.v1";

/// Who a session belongs to: the owner user of the calling key, or the key itself when it has
/// no owner user (a service account).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SessionOwner {
    User(UserId),
    Key(ApiKeyId),
}

impl SessionOwner {
    fn tag(&self) -> String {
        match self {
            SessionOwner::User(user) => format!("user:{user}"),
            SessionOwner::Key(key) => format!("key:{key}"),
        }
    }
}

/// Where a summary lives. The owner is part of the key, so a session id sent by one principal
/// can never address or overwrite a summary of another.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SessionKey {
    team: TeamId,
    owner: SessionOwner,
    session_id: String,
}

impl SessionKey {
    /// `None` for an empty or over-long session id.
    pub fn new(team: TeamId, owner: SessionOwner, session_id: &str) -> Option<SessionKey> {
        let chars = session_id.chars().count();
        (chars > 0 && chars <= MAX_SESSION_ID_CHARS).then(|| SessionKey {
            team,
            owner,
            session_id: session_id.to_owned(),
        })
    }

    pub fn team(&self) -> TeamId {
        self.team
    }

    pub fn session_id(&self) -> &str {
        &self.session_id
    }

    pub fn owner(&self) -> SessionOwner {
        self.owner
    }

    /// Lowercase hex of the first 16 bytes of the SHA-256 over the owner and the session id,
    /// each length-prefixed so that no two pairs share an encoding.
    pub fn digest_hex(&self) -> String {
        let owner = self.owner.tag();
        let mut hasher = Sha256::new();
        for part in [KEY_DOMAIN, owner.as_bytes(), self.session_id.as_bytes()] {
            hasher.update(u64::try_from(part.len()).unwrap_or(u64::MAX).to_be_bytes());
            hasher.update(part);
        }
        let digest = hasher.finalize();
        hex::encode(
            digest
                .iter()
                .copied()
                .take(DIGEST_BYTES)
                .collect::<Vec<u8>>(),
        )
    }
}

/// What one served request adds to a summary.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SessionDelta {
    cost_units: i64,
    served_model: String,
}

impl SessionDelta {
    /// A negative cost counts as zero; the cost is rounded to [`COST_SCALE`] places and the
    /// model group name is cut to [`MAX_SERVED_MODEL_CHARS`] characters.
    pub fn new(cost: Decimal, served_model: &str) -> SessionDelta {
        let units = cost
            .max(Decimal::ZERO)
            .round_dp(COST_SCALE)
            .checked_mul(Decimal::from(10_u64.pow(COST_SCALE)))
            .and_then(|scaled| scaled.to_i64())
            .unwrap_or(MAX_COST_UNITS_PER_WRITE)
            .min(MAX_COST_UNITS_PER_WRITE);
        SessionDelta {
            cost_units: units,
            served_model: served_model.chars().take(MAX_SERVED_MODEL_CHARS).collect(),
        }
    }

    pub fn cost_units(&self) -> i64 {
        self.cost_units
    }

    pub fn served_model(&self) -> &str {
        &self.served_model
    }
}

/// The summary of one session as served to its owner.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
pub struct SessionSummary {
    pub session_id: String,
    pub requests: u64,
    pub cost_display: String,
    pub last_served_model: String,
}

impl SessionSummary {
    /// The summary of `requests` served calls that cost `cost_units` in total.
    pub fn from_tally(
        session_id: &str,
        requests: u64,
        cost_units: i64,
        last_served_model: String,
    ) -> SessionSummary {
        let cost = Decimal::new(cost_units, COST_SCALE).normalize();
        SessionSummary {
            session_id: session_id.to_owned(),
            requests,
            cost_display: cost.to_string(),
            last_served_model,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum SessionSummaryError {
    #[error("session summary store unavailable")]
    Unavailable,
    #[error("session summary store failed")]
    Backend,
    #[error("stored session summary is corrupt")]
    Corrupt,
}

pub trait SessionSummaryStore: Send + Sync {
    /// Adds `d` to the summary at `k` and refreshes its lifetime to
    /// [`SESSION_SUMMARY_TTL_SECONDS`], in one step.
    fn record<'a>(
        &'a self,
        k: &'a SessionKey,
        d: &'a SessionDelta,
    ) -> BoxFuture<'a, Result<(), SessionSummaryError>>;

    /// The summary at `k`; an absent or expired one is `None`.
    fn get<'a>(
        &'a self,
        k: &'a SessionKey,
    ) -> BoxFuture<'a, Result<Option<SessionSummary>, SessionSummaryError>>;
}

/// Where a summary the store lost is rebuilt from (the request log, §8.26).
pub trait SessionSummaryFallback: Send + Sync {
    fn rebuild<'a>(&'a self, k: &'a SessionKey) -> BoxFuture<'a, Option<SessionSummary>>;
}

/// The fallback of a process without a request log: nothing is rebuilt.
#[derive(Debug, Clone, Copy, Default)]
pub struct NoSessionFallback;

impl SessionSummaryFallback for NoSessionFallback {
    fn rebuild<'a>(&'a self, _k: &'a SessionKey) -> BoxFuture<'a, Option<SessionSummary>> {
        Box::pin(std::future::ready(None))
    }
}
