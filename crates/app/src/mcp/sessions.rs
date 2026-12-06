//! Management of live downstream sessions (design §8.10.5 session management API). Only the
//! management plane sees a whole session id, and only for the organization it is allowed to
//! manage. A selector that names more than one session terminates none of them.
//!
//! Who may see or end a session is decided per session: an organization administrator reaches the
//! sessions of users whose roles lie in that organization only (`authz::owner_reach`, from the
//! roles the user holds now). A session no user owns (a key's) belongs to the organization it was
//! opened under.

use std::collections::{BTreeMap, BTreeSet};
use std::future::Future;
use std::sync::Arc;

use litellm_domain::authz::{
    Action, AdminResource, Decision, OwnerReach, Target, authorize, owner_reach,
};
use litellm_domain::ids::{EventId, OrgId, UserId};
use litellm_domain::mcp::session::SessionId;
use litellm_ports::audit::{AuditEntry, AuditSink};
pub use litellm_ports::mcp::SessionSummary;
use litellm_ports::mcp::{
    IdentifiedSession, McpSessionStore, McpStoreError, SessionRevoker, UserRoles,
};
use litellm_ports::platform::AdminReach;
use litellm_ports::tenancy::Actor;
use serde_json::json;

use crate::admin::tenancy::audit_entry;
use crate::platform::admin_reach;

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
    #[error("`limit` must be a number from 1 to {PAGE}")]
    LimitOutOfRange,
    #[error("the session store is unavailable")]
    Unavailable,
    /// No organization was named and the caller's visible scope is not exactly one.
    #[error("`org_id` is required")]
    OrgRequired,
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
    /// One page of the sessions of `org`; with no organization named, of the one organization the
    /// caller's visible scope of sessions holds (`admin_reach`).
    fn list(
        &self,
        actor: &Actor,
        org: Option<OrgId>,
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

pub struct SessionAdminService<S, R, A> {
    store: S,
    roles: R,
    revoker: Option<Arc<dyn SessionRevoker>>,
    audit: A,
}

fn permitted(
    actor: &Actor,
    action: Action,
    org: OrgId,
    user: Option<UserId>,
    reach: OwnerReach,
) -> bool {
    let target = Target {
        org: Some(org),
        owner_user: user,
        owner_reach: Some(reach),
        ..Target::default()
    };
    matches!(authorize(&actor.subject, &action, &target), Decision::Allow)
}

impl<S: McpSessionStore, R: UserRoles, A: AuditSink> SessionAdminService<S, R, A> {
    pub fn new(store: S, roles: R, audit: A) -> SessionAdminService<S, R, A> {
        SessionAdminService {
            store,
            roles,
            revoker: None,
            audit,
        }
    }

    /// Closes the streams of a terminated session on the instance that holds them at once.
    pub fn with_revoker(
        mut self,
        revoker: Arc<dyn SessionRevoker>,
    ) -> SessionAdminService<S, R, A> {
        self.revoker = Some(revoker);
        self
    }

    /// The reach of each session owner into `org`. A user whose roles cannot be read is outside
    /// the organization, so only an actor whose role does not depend on reach acts on it.
    async fn reaches(
        &self,
        org: OrgId,
        users: impl Iterator<Item = UserId>,
    ) -> Result<BTreeMap<UserId, OwnerReach>, SessionAdminError> {
        let wanted: Vec<UserId> = users.collect::<BTreeSet<_>>().into_iter().collect();
        if wanted.is_empty() {
            return Ok(BTreeMap::new());
        }
        let held = self.roles.held(&wanted).await.map_err(|error| {
            tracing::error!(%error, "mcp_session_admin_roles_failed");
            SessionAdminError::Unavailable
        })?;
        Ok(wanted
            .into_iter()
            .map(|user| {
                let reach = held
                    .get(&user)
                    .map_or(OwnerReach::NotInOrg, |grants| owner_reach(grants, org));
                (user, reach)
            })
            .collect())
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

impl<S: McpSessionStore + 'static, R: UserRoles + 'static, A: AuditSink + 'static> SessionAdminFlows
    for SessionAdminService<S, R, A>
{
    async fn list(
        &self,
        actor: &Actor,
        org: Option<OrgId>,
        cursor: Option<&str>,
        limit: usize,
    ) -> Result<SessionListing, SessionAdminError> {
        let read = Action::Read(AdminResource::McpSessions);
        let org = match org {
            Some(org) => org,
            None => match admin_reach(actor, AdminResource::McpSessions) {
                None => return Err(SessionAdminError::Forbidden),
                Some(AdminReach::Orgs(orgs)) if orgs.len() == 1 => orgs[0],
                Some(AdminReach::Orgs(_) | AdminReach::All) => {
                    return Err(SessionAdminError::OrgRequired);
                }
            },
        };
        if !permitted(actor, read, org, None, OwnerReach::OrgOnly) {
            return Err(SessionAdminError::Forbidden);
        }
        if !(1..=PAGE).contains(&limit) {
            return Err(SessionAdminError::LimitOutOfRange);
        }
        let page = self.store.list_by_org(org, cursor, limit).await?;
        let reach = self
            .reaches(org, page.items.iter().filter_map(|session| session.user))
            .await?;
        let sessions: Vec<SessionSummary> = page
            .items
            .into_iter()
            .filter(|session| {
                let owner_reach = session.user.map_or(OwnerReach::OrgOnly, |user| {
                    reach.get(&user).copied().unwrap_or(OwnerReach::NotInOrg)
                });
                permitted(actor, read, org, session.user, owner_reach)
            })
            .collect();
        let mut by_client = BTreeMap::new();
        let mut by_user = BTreeMap::new();
        for session in &sessions {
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
            sessions,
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
        if !permitted(
            actor,
            Action::McpTerminateSession,
            org,
            None,
            OwnerReach::OrgOnly,
        ) {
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
        let reach = self
            .reaches(org, selected.iter().filter_map(|entry| entry.summary.user))
            .await?;
        // Every selected session must be the actor's to end before any is ended.
        let all_reachable = selected.iter().all(|entry| {
            let owner_reach = entry.summary.user.map_or(OwnerReach::OrgOnly, |user| {
                reach.get(&user).copied().unwrap_or(OwnerReach::NotInOrg)
            });
            permitted(
                actor,
                Action::McpTerminateSession,
                org,
                entry.summary.user,
                owner_reach,
            )
        });
        if !all_reachable {
            return Err(SessionAdminError::Forbidden);
        }
        let mut ended = Vec::new();
        for entry in selected {
            let sid: SessionId = entry.sid;
            // The holder is found through the record, which terminate deletes: revoke first.
            if let Some(revoker) = &self.revoker {
                revoker.revoke(&sid).await;
            }
            self.store.terminate(&sid).await?;
            tracing::info!(
                event = "mcp_session_terminated",
                session = %entry.summary.sid_prefix,
                audit_id = %actor.audit_id,
                "an administrator ended a gateway session"
            );
            ended.push(entry.summary);
        }
        // One row per request (design §8.9): what the selector ended, which may be nothing.
        let base = audit_entry(actor, EventId::new(ulid::Ulid::new()));
        let entry = AuditEntry {
            id: base.id,
            actor_kind: base.actor_kind,
            actor_id: base.actor_id,
            action: "mcp_session.terminate",
            target_kind: "mcp_session",
            target_id: org.to_string(),
            org: Some(org),
            details: json!({
                "ended": ended.iter().map(|session| session.sid_prefix.clone()).collect::<Vec<_>>(),
                "user": selector.user.map(|user| user.to_string()),
            }),
        };
        if self.audit.record(entry).await.is_err() {
            tracing::error!(event = "mcp_session_terminate_audit_failed", org = %org);
        }
        Ok(ended)
    }
}
