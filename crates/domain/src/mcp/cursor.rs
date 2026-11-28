//! Sealed pagination cursors for the aggregated catalog (design §8.10.6).

use std::collections::BTreeSet;
use std::time::Duration;

use jiff::{SignedDuration, Timestamp};
use serde::{Deserialize, Serialize};

use crate::ids::McpServerId;

pub const CURSOR_TTL: Duration = Duration::from_secs(600);
pub const DEFAULT_PAGE_CAP: u32 = 100;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CursorBody {
    pub principal_digest: [u8; 32],
    pub scope_digest: [u8; 32],
    pub server_seq: Vec<McpServerId>,
    pub upstream_cursor: Option<String>,
    pub upstream_revision: Option<String>,
    pub issued_at: Timestamp,
}

impl CursorBody {
    /// The next page keeps `issued_at` of the first page: paging never extends the lifetime.
    pub fn next_page(
        &self,
        server_seq: Vec<McpServerId>,
        upstream_cursor: Option<String>,
        upstream_revision: Option<String>,
    ) -> CursorBody {
        CursorBody {
            server_seq,
            upstream_cursor,
            upstream_revision,
            ..self.clone()
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CursorExpect {
    pub principal_digest: [u8; 32],
    pub scope_digest: [u8; 32],
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum CursorInvalid {
    #[error("the cursor belongs to another principal")]
    Principal,
    #[error("the cursor belongs to another scope")]
    Scope,
    #[error("the cursor has expired")]
    Expired,
}

pub fn check(
    body: &CursorBody,
    expected: &CursorExpect,
    now: Timestamp,
    ttl: Duration,
) -> Result<(), CursorInvalid> {
    if body.principal_digest != expected.principal_digest {
        return Err(CursorInvalid::Principal);
    }
    if body.scope_digest != expected.scope_digest {
        return Err(CursorInvalid::Scope);
    }
    let ttl = SignedDuration::try_from(ttl).map_err(|_| CursorInvalid::Expired)?;
    let deadline = body
        .issued_at
        .checked_add(ttl)
        .map_err(|_| CursorInvalid::Expired)?;
    if now >= deadline {
        return Err(CursorInvalid::Expired);
    }
    Ok(())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PageCap(pub u32);

impl Default for PageCap {
    fn default() -> PageCap {
        PageCap(DEFAULT_PAGE_CAP)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum PageError {
    #[error("the upstream returned a cursor it already returned")]
    RepeatedCursor,
    #[error("the upstream listing exceeds the page limit")]
    PageCapExceeded,
}

/// Walks one upstream's pages: a repeated cursor or too many pages is an error, never a silently
/// truncated catalog.
#[derive(Debug, Clone)]
pub struct LoopGuard {
    cap: PageCap,
    pages: u32,
    seen: BTreeSet<String>,
}

impl LoopGuard {
    pub fn new(cap: PageCap) -> LoopGuard {
        LoopGuard {
            cap,
            pages: 0,
            seen: BTreeSet::new(),
        }
    }

    /// Records one fetched page and the cursor it returned (`None` ends the listing).
    pub fn observe(&mut self, next_cursor: Option<&str>) -> Result<(), PageError> {
        self.pages = self.pages.saturating_add(1);
        let Some(cursor) = next_cursor else {
            return Ok(());
        };
        if self.pages >= self.cap.0 {
            return Err(PageError::PageCapExceeded);
        }
        if !self.seen.insert(cursor.to_owned()) {
            return Err(PageError::RepeatedCursor);
        }
        Ok(())
    }
}
