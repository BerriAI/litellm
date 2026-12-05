//! Spend queries (design §8.11 `spend`, `spend/events`; plan P10 Task 24): the rollups and the
//! events a caller may see, never wider than its `spend:read` grants. A scope the caller may not
//! read looks like one that does not exist (404); a caller whose roles read no spend at all is
//! refused (403).

use std::collections::BTreeMap;

use litellm_domain::admin::{VisibleScope, visible_scope};
use litellm_domain::authz::{Action, AdminResource, Decision, Subject, Target, authorize};
use litellm_domain::ids::{
    AgentId, ApiKeyId, EndUserId, MembershipId, OrgId, ProjectId, RequestId, TagId, TeamId, UserId,
};
use litellm_ports::spend::{
    AgentSpendQuery, Granularity, RollupGroup, SpendKey, SpendQuery, SpendReadRepo, SpendRow,
};
use litellm_ports::tenancy::{Actor, LimitTarget, TenancyRepo};
use serde::{Deserialize, Serialize};

pub use litellm_ports::spend::SpendEventRow;

use super::failure::{AdminFailure, FieldError};
use super::scope::{TargetLoader, failure};

/// The longest span of one query.
pub const MAX_SPAN_DAYS: i32 = 366;
const DEFAULT_LIMIT: usize = 50;
const MAX_LIMIT: usize = 200;

/// `GET /spend` as the caller sent it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpendRequest {
    pub scope_type: Option<String>,
    pub scope_id: Option<String>,
    pub from: Option<String>,
    pub to: Option<String>,
    pub granularity: Option<String>,
    pub group_by: Option<String>,
    pub cursor: Option<String>,
    pub limit: Option<usize>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct SpendItem {
    pub row: SpendRow,
    /// The member a `group_by=user` row belongs to.
    pub user: Option<UserId>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct SpendPage {
    pub items: Vec<SpendItem>,
    pub next_cursor: Option<String>,
}

#[derive(Serialize, Deserialize)]
struct CursorWire {
    s: String,
    p: String,
    a: String,
    b: String,
}

fn encode_cursor(key: &SpendKey) -> Result<String, AdminFailure> {
    let wire = CursorWire {
        s: key.scope_id.clone(),
        p: key.period_start.clone(),
        a: key.a.clone(),
        b: key.b.clone(),
    };
    serde_json::to_vec(&wire)
        .map(hex::encode)
        .map_err(|_| AdminFailure::Persistence)
}

fn decode_cursor(text: &str) -> Result<SpendKey, AdminFailure> {
    let bad = || AdminFailure::InvalidRequest {
        reason: "`cursor` is not valid".to_owned(),
    };
    let bytes = hex::decode(text).map_err(|_| bad())?;
    let wire: CursorWire = serde_json::from_slice(&bytes).map_err(|_| bad())?;
    Ok(SpendKey {
        scope_id: wire.s,
        period_start: wire.p,
        a: wire.a,
        b: wire.b,
    })
}

fn invalid(path: &str, reason: &str) -> AdminFailure {
    AdminFailure::Validation {
        fields: vec![FieldError {
            path: path.to_owned(),
            reason: reason.to_owned(),
        }],
    }
}

/// A `YYYY-MM-DD` day.
pub(crate) fn parse_day(
    field: &str,
    text: Option<&str>,
) -> Result<jiff::civil::Date, AdminFailure> {
    let text = text.ok_or_else(|| invalid(field, "is required"))?;
    text.parse::<jiff::civil::Date>()
        .map_err(|_| invalid(field, "must be a day as YYYY-MM-DD"))
}

/// The page size of a list: `DEFAULT_LIMIT` when none is given, a size outside 1 to `MAX_LIMIT`
/// refused (never clamped).
pub(crate) fn page_limit(limit: Option<usize>) -> Result<usize, AdminFailure> {
    match limit {
        None => Ok(DEFAULT_LIMIT),
        Some(limit) if (1..=MAX_LIMIT).contains(&limit) => Ok(limit),
        Some(_) => Err(AdminFailure::InvalidRequest {
            reason: format!("`limit` must be a number from 1 to {MAX_LIMIT}"),
        }),
    }
}

/// A window `[from, to)` of whole UTC days no longer than `max_days`.
pub(crate) fn window(
    from: Option<&str>,
    to: Option<&str>,
    max_days: i32,
) -> Result<(jiff::civil::Date, jiff::civil::Date), AdminFailure> {
    let from = parse_day("from", from)?;
    let to = parse_day("to", to)?;
    if to <= from {
        return Err(invalid("to", "must be after `from`"));
    }
    let days = from
        .until(to)
        .map_err(|_| invalid("to", "is out of range"))?
        .get_days();
    if days > max_days {
        return Err(invalid(
            "to",
            &format!("the window may span at most {max_days} days"),
        ));
    }
    Ok((from, to))
}

/// Which rows a request reads and how they are grouped.
struct Plan {
    scope_type: &'static str,
    scope_ids: Vec<String>,
    members: BTreeMap<String, UserId>,
    group: RollupGroup,
}

pub struct SpendAdmin<S, R> {
    reads: S,
    loader: TargetLoader<R>,
    tenancy: R,
}

impl<S: SpendReadRepo, R: TenancyRepo + Clone> SpendAdmin<S, R> {
    pub fn new(reads: S, tenancy: R) -> Self {
        SpendAdmin {
            reads,
            loader: TargetLoader::new(tenancy.clone()),
            tenancy,
        }
    }

    fn may_read(subject: &Subject, target: &Target) -> bool {
        authorize(subject, &Action::Read(AdminResource::Spend), target) == Decision::Allow
    }

    /// 403 for a caller whose roles read no spend, so that 404 never tells a roleless caller
    /// anything.
    fn require_any(subject: &Subject) -> Result<(), AdminFailure> {
        match visible_scope(subject, AdminResource::Spend) {
            VisibleScope::Nothing => Err(AdminFailure::Forbidden),
            _ => Ok(()),
        }
    }

    /// The target of the owner of a rollup scope, from its rows.
    async fn target_of(&self, scope_type: &str, id: &str) -> Result<Target, AdminFailure> {
        let missing = || AdminFailure::NotFound;
        let owner = match scope_type {
            "org" => LimitTarget::Org(id.parse::<OrgId>().map_err(|_| missing())?),
            "team" => LimitTarget::Team(id.parse::<TeamId>().map_err(|_| missing())?),
            "project" => LimitTarget::Project(id.parse::<ProjectId>().map_err(|_| missing())?),
            "key" => LimitTarget::Key(id.parse::<ApiKeyId>().map_err(|_| missing())?),
            "membership" => {
                LimitTarget::Membership(id.parse::<MembershipId>().map_err(|_| missing())?)
            }
            "end_user" => LimitTarget::EndUser(id.parse::<EndUserId>().map_err(|_| missing())?),
            "tag" => LimitTarget::Tag(id.parse::<TagId>().map_err(|_| missing())?),
            _ => return Err(missing()),
        };
        let mut target = self.loader.target_of(owner).await?;
        if let LimitTarget::Membership(membership) = owner {
            target.owner_user = Some(
                self.tenancy
                    .membership_user(membership)
                    .await
                    .map_err(failure)?,
            );
        }
        Ok(target)
    }

    async fn plan(
        &self,
        actor: &Actor,
        scope_type: &str,
        scope_id: &str,
        group_by: Option<&str>,
    ) -> Result<Plan, AdminFailure> {
        let subject = &actor.subject;
        let group = match group_by {
            None | Some("resource") => RollupGroup::Resource,
            Some("provider") => RollupGroup::Provider,
            Some("tag") if scope_type == "tag" => RollupGroup::Resource,
            Some("user") if scope_type == "team" => RollupGroup::Resource,
            Some("tag" | "user") => {
                return Err(invalid(
                    "group_by",
                    "is not available for this scope type (rollups carry no such dimension)",
                ));
            }
            Some(_) => return Err(invalid("group_by", "is resource, provider, user or tag")),
        };
        match scope_type {
            "user" => self.user_plan(actor, scope_id, group).await,
            "org" | "team" | "project" | "key" | "membership" | "end_user" | "tag" => {
                Self::require_any(subject)?;
                let target = self.target_of(scope_type, scope_id).await;
                match target {
                    Ok(target) if Self::may_read(subject, &target) => {}
                    Ok(_) | Err(AdminFailure::NotFound) => return Err(AdminFailure::NotFound),
                    Err(other) => return Err(other),
                }
                if group_by == Some("user") {
                    let team: TeamId = scope_id.parse().map_err(|_| AdminFailure::NotFound)?;
                    let members = self.reads.team_memberships(team).await.map_err(failure)?;
                    return Ok(Plan {
                        scope_type: "membership",
                        scope_ids: members.iter().map(|(m, _)| m.to_string()).collect(),
                        members: members
                            .into_iter()
                            .map(|(m, u)| (m.to_string(), u))
                            .collect(),
                        group,
                    });
                }
                Ok(Plan {
                    scope_type: rollup_scope(scope_type),
                    scope_ids: vec![scope_id.to_owned()],
                    members: BTreeMap::new(),
                    group,
                })
            }
            _ => Err(invalid(
                "scope_type",
                "is user, team, org, key, project, end_user, agent, tag or membership",
            )),
        }
    }

    /// A user's spend is the spend of its memberships the caller may read.
    async fn user_plan(
        &self,
        actor: &Actor,
        scope_id: &str,
        group: RollupGroup,
    ) -> Result<Plan, AdminFailure> {
        let subject = &actor.subject;
        Self::require_any(subject)?;
        let user = if scope_id == "me" {
            super::budgets::acting_user(actor)?
        } else {
            scope_id
                .parse::<UserId>()
                .map_err(|_| AdminFailure::NotFound)?
        };
        let memberships = self
            .reads
            .memberships_of_user(user)
            .await
            .map_err(failure)?;
        let scope_ids: Vec<String> = memberships
            .iter()
            .filter(|m| {
                Self::may_read(
                    subject,
                    &Target {
                        org: Some(m.org),
                        team: m.team,
                        project: m.project,
                        owner_user: Some(user),
                        ..Target::default()
                    },
                )
            })
            .map(|m| m.id.to_string())
            .collect();
        if scope_ids.is_empty() {
            return Err(AdminFailure::NotFound);
        }
        Ok(Plan {
            scope_type: "membership",
            scope_ids,
            members: BTreeMap::new(),
            group,
        })
    }

    /// One page of rollup rows.
    pub async fn query(&self, actor: &Actor, req: SpendRequest) -> Result<SpendPage, AdminFailure> {
        let scope_type = req
            .scope_type
            .as_deref()
            .ok_or_else(|| invalid("scope_type", "is required"))?;
        let scope_id = req
            .scope_id
            .as_deref()
            .ok_or_else(|| invalid("scope_id", "is required"))?;
        let (from, to) = window(req.from.as_deref(), req.to.as_deref(), MAX_SPAN_DAYS)?;
        let granularity = match req.granularity.as_deref() {
            None | Some("day") => Granularity::Day,
            Some("month") => Granularity::Month,
            Some(_) => return Err(invalid("granularity", "is day or month")),
        };
        let limit = page_limit(req.limit)?;
        let after = req.cursor.as_deref().map(decode_cursor).transpose()?;
        if scope_type == "agent" {
            let window = AgentWindow {
                from: from.to_string(),
                to: to.to_string(),
                granularity,
                after,
                limit,
            };
            return self
                .agent_page(actor, scope_id, req.group_by.as_deref(), window)
                .await;
        }
        let plan = self
            .plan(actor, scope_type, scope_id, req.group_by.as_deref())
            .await?;
        if plan.scope_ids.is_empty() {
            return Ok(SpendPage {
                items: Vec::new(),
                next_cursor: None,
            });
        }
        let query = SpendQuery {
            scope_type: plan.scope_type,
            scope_ids: plan.scope_ids,
            from: from.to_string(),
            to: to.to_string(),
            granularity,
            group: plan.group,
            after,
            limit: u32::try_from(limit + 1).unwrap_or(u32::MAX),
        };
        let rows = self.reads.rollups(&query).await.map_err(failure)?;
        page_of(rows, limit, plan.group, &plan.members)
    }

    /// One page of the spend of the calls an agent served (design §8.11, §8.23.7). The agent is
    /// read as its owner's: a caller who may not read the owner's spend finds no such agent.
    async fn agent_page(
        &self,
        actor: &Actor,
        scope_id: &str,
        group_by: Option<&str>,
        window: AgentWindow,
    ) -> Result<SpendPage, AdminFailure> {
        if !matches!(group_by, None | Some("resource")) {
            return Err(invalid("group_by", "is resource for an agent"));
        }
        Self::require_any(&actor.subject)?;
        let agent: AgentId = scope_id.parse().map_err(|_| AdminFailure::NotFound)?;
        let owner = self
            .reads
            .agent_owner(agent)
            .await
            .map_err(failure)?
            .ok_or(AdminFailure::NotFound)?;
        let target = Target {
            org: owner,
            ..Target::default()
        };
        if !Self::may_read(&actor.subject, &target) {
            return Err(AdminFailure::NotFound);
        }
        let rows = self
            .reads
            .agent_rollups(&AgentSpendQuery {
                agent,
                from: window.from,
                to: window.to,
                granularity: window.granularity,
                after: window.after,
                limit: u32::try_from(window.limit + 1).unwrap_or(u32::MAX),
            })
            .await
            .map_err(failure)?;
        page_of(rows, window.limit, RollupGroup::Resource, &BTreeMap::new())
    }

    /// The events of one request the caller may read; none readable is a 404.
    pub async fn events(
        &self,
        actor: &Actor,
        request_id: &str,
    ) -> Result<Vec<SpendEventRow>, AdminFailure> {
        Self::require_any(&actor.subject)?;
        let request: RequestId = request_id.parse().map_err(|_| AdminFailure::NotFound)?;
        let rows = self
            .reads
            .events_by_request(request)
            .await
            .map_err(failure)?;
        let visible: Vec<SpendEventRow> = rows
            .into_iter()
            .filter(|e| {
                Self::may_read(
                    &actor.subject,
                    &Target {
                        org: Some(e.org),
                        team: Some(e.team),
                        project: e.project,
                        owner_user: e.user,
                        key: e.key,
                        ..Target::default()
                    },
                )
            })
            .collect();
        if visible.is_empty() {
            return Err(AdminFailure::NotFound);
        }
        Ok(visible)
    }
}

/// What an agent query reads: the window, the granularity and where the page starts.
struct AgentWindow {
    from: String,
    to: String,
    granularity: Granularity,
    after: Option<SpendKey>,
    limit: usize,
}

/// A page of the `limit + 1` rows a query fetched: the extra row only says there is a next page.
fn page_of(
    mut rows: Vec<SpendRow>,
    limit: usize,
    group: RollupGroup,
    members: &BTreeMap<String, UserId>,
) -> Result<SpendPage, AdminFailure> {
    let more = rows.len() > limit;
    rows.truncate(limit);
    let next_cursor = match (more, rows.last()) {
        (true, Some(last)) => Some(encode_cursor(&last.key(group))?),
        _ => None,
    };
    let items = rows
        .into_iter()
        .map(|row| SpendItem {
            user: members.get(&row.scope_id).copied(),
            row,
        })
        .collect();
    Ok(SpendPage { items, next_cursor })
}

fn rollup_scope(scope_type: &str) -> &'static str {
    match scope_type {
        "org" => "org",
        "team" => "team",
        "project" => "project",
        "key" => "key",
        "end_user" => "end_user",
        "tag" => "tag",
        _ => "membership",
    }
}

/// What the HTTP layer needs from spend queries.
pub trait SpendFlows: Send + Sync + 'static {
    fn query(
        &self,
        actor: &Actor,
        req: SpendRequest,
    ) -> impl std::future::Future<Output = Result<SpendPage, AdminFailure>> + Send;

    fn events(
        &self,
        actor: &Actor,
        request_id: &str,
    ) -> impl std::future::Future<Output = Result<Vec<SpendEventRow>, AdminFailure>> + Send;
}

impl<S, R> SpendFlows for SpendAdmin<S, R>
where
    S: SpendReadRepo + 'static,
    R: TenancyRepo + Clone + 'static,
{
    async fn query(&self, actor: &Actor, req: SpendRequest) -> Result<SpendPage, AdminFailure> {
        SpendAdmin::query(self, actor, req).await
    }

    async fn events(
        &self,
        actor: &Actor,
        request_id: &str,
    ) -> Result<Vec<SpendEventRow>, AdminFailure> {
        SpendAdmin::events(self, actor, request_id).await
    }
}
