//! Management of live downstream sessions (design §8.10.5 session management API). Only the
//! management plane sees a whole session id, and only for the organization it is allowed to
//! manage. A selector that names more than one session terminates none of them.

use std::collections::BTreeMap;
use std::future::Future;

use litellm_domain::authz::{Action, AdminResource};
use litellm_domain::ids::{OrgId, UserId};
use litellm_domain::mcp::session::SessionId;
pub use litellm_ports::mcp::SessionSummary;
use litellm_ports::mcp::{IdentifiedSession, McpSessionStore, McpStoreError};
use litellm_ports::tenancy::Actor;

use crate::platform::allowed;

/// The shortest `session_id_prefix` that selects sessions: the shown prefix is 8 characters, so a
/// shorter one would be a guess.
pub const MIN_PREFIX_LEN: usize = 8;
const PAGE: usize = 200;
const MAX_SCAN_PAGES: usize = 50;

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum SessionAdminError {
    #[error("not permitted")]
    Forbidden,
    #[error("at least one selector is required")]
    SelectorRequired,
    #[error("the session id prefix is too short")]
    PrefixTooShort,
    #[error("the selector names more than one session")]
    Ambiguous,
    #[error("the session store is unavailable")]
    Unavailable,
}

impl From<McpStoreError> for SessionAdminError {
    fn from(error: McpStoreError) -> SessionAdminError {
        tracing::error!(%error, "mcp_session_admin_store_failed");
        SessionAdminError::Unavailable
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SessionSelector {
    pub session_id_prefix: Option<String>,
    pub user: Option<UserId>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct SessionListing {
    pub sessions: Vec<SessionSummary>,
    pub next: Option<String>,
    pub by_client: BTreeMap<String, usize>,
    pub by_user: BTreeMap<String, usize>,
}

pub trait SessionAdminFlows: Send + Sync + 'static {
    fn list(
        &self,
        actor: &Actor,
        org: OrgId,
        cursor: Option<&str>,
        limit: usize,
    ) -> impl Future<Output = Result<SessionListing, SessionAdminError>> + Send;

    /// Ends the selected sessions of `org` and returns what was ended.
    fn terminate(
        &self,
        actor: &Actor,
        org: OrgId,
        selector: &SessionSelector,
    ) -> impl Future<Output = Result<Vec<SessionSummary>, SessionAdminError>> + Send;
}

pub struct SessionAdminService<S> {
    store: S,
}

impl<S: McpSessionStore> SessionAdminService<S> {
    pub fn new(store: S) -> SessionAdminService<S> {
        SessionAdminService { store }
    }

    async fn matching(
        &self,
        org: OrgId,
        selector: &SessionSelector,
    ) -> Result<Vec<IdentifiedSession>, SessionAdminError> {
        let mut found = Vec::new();
        let mut cursor: Option<String> = None;
        for _ in 0..MAX_SCAN_PAGES {
            let page = self
                .store
                .list_identified_by_org(org, cursor.as_deref(), PAGE)
                .await?;
            found.extend(page.items.into_iter().filter(|entry| {
                selector
                    .session_id_prefix
                    .as_deref()
                    .is_none_or(|prefix| entry.sid.as_str().starts_with(prefix))
                    && selector
                        .user
                        .is_none_or(|user| entry.summary.user == Some(user))
            }));
            match page.next {
                Some(next) => cursor = Some(next),
                None => return Ok(found),
            }
        }
        // More sessions than the scan covers: a selector that cannot be resolved completely is
        // not acted on.
        Err(SessionAdminError::Ambiguous)
    }
}

impl<S: McpSessionStore + 'static> SessionAdminFlows for SessionAdminService<S> {
    async fn list(
        &self,
        actor: &Actor,
        org: OrgId,
        cursor: Option<&str>,
        limit: usize,
    ) -> Result<SessionListing, SessionAdminError> {
        if !allowed(actor, Action::Read(AdminResource::McpSessions), Some(org)) {
            return Err(SessionAdminError::Forbidden);
        }
        let page = self.store.list_by_org(org, cursor, limit.min(PAGE)).await?;
        let mut by_client = BTreeMap::new();
        let mut by_user = BTreeMap::new();
        for session in &page.items {
            let client = session
                .client_name
                .clone()
                .unwrap_or_else(|| "unknown".to_owned());
            *by_client.entry(client).or_insert(0) += 1;
            if let Some(user) = session.user {
                *by_user.entry(user.to_string()).or_insert(0) += 1;
            }
        }
        Ok(SessionListing {
            sessions: page.items,
            next: page.next,
            by_client,
            by_user,
        })
    }

    async fn terminate(
        &self,
        actor: &Actor,
        org: OrgId,
        selector: &SessionSelector,
    ) -> Result<Vec<SessionSummary>, SessionAdminError> {
        if !allowed(actor, Action::McpTerminateSession, Some(org)) {
            return Err(SessionAdminError::Forbidden);
        }
        if selector.session_id_prefix.is_none() && selector.user.is_none() {
            return Err(SessionAdminError::SelectorRequired);
        }
        if selector
            .session_id_prefix
            .as_deref()
            .is_some_and(|prefix| prefix.len() < MIN_PREFIX_LEN)
        {
            return Err(SessionAdminError::PrefixTooShort);
        }
        let selected = self.matching(org, selector).await?;
        // A prefix names one session; a prefix that fits several is refused whole.
        if selector.session_id_prefix.is_some() && selector.user.is_none() && selected.len() > 1 {
            return Err(SessionAdminError::Ambiguous);
        }
        let mut ended = Vec::new();
        for entry in selected {
            let sid: SessionId = entry.sid;
            self.store.terminate(&sid).await?;
            tracing::info!(
                event = "mcp_session_terminated",
                session = %entry.summary.sid_prefix,
                audit_id = %actor.audit_id,
                "an administrator ended a gateway session"
            );
            ended.push(entry.summary);
        }
        Ok(ended)
    }
}
